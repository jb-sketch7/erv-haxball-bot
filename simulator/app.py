from __future__ import annotations

import copy
import json
import os
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical
from fastapi import FastAPI, Header, HTTPException
from haxballgym import (
    BLUE, RED, CombinedReward, DiscreteAction, Env, GoalCondition,
    GoalReward, KickoffMutator, SharedObs, TimeoutCondition,
    TransitionEngine, VelocityBallToGoal, VelocityPlayerToBall,
    MultiSetter, RandomStateMutator, ScenarioMutator,
)
from haxballgym.reward import (
    CurriculumReward, TouchReward, LiuDistanceBallToGoal, TeamSpiritReward,
    CrowdingPenalty, AlignBallGoal, PowerShotReward, BreakawayReward,
)

torch.set_num_threads(1)
DEVICE = torch.device("cpu")
BOT_API = os.getenv("ERV_BOT_API_URL", "https://erv-haxball-bot.onrender.com").rstrip("/")
PUSH_TOKEN = os.getenv("ERV_SIM_PUSH_TOKEN", "")
CONTROL_TOKEN = os.getenv("ERV_SIM_CONTROL_TOKEN", "")
N_ENVS = int(os.getenv("ERV_SIM_ENVS", "16"))
ROLLOUT = int(os.getenv("ERV_PPO_ROLLOUT", "64"))
TICK_SKIP = 8
HIDDEN = 256
EPOCHS = int(os.getenv("ERV_PPO_EPOCHS", "5"))
MINIBATCHES = int(os.getenv("ERV_PPO_MINIBATCHES", "8"))
MAX_ITERATIONS = int(os.getenv("ERV_MAX_ITERATIONS", "0"))
EVAL_EVERY = int(os.getenv("ERV_EVAL_EVERY", "50"))
GITHUB_TRAIN = os.getenv("ERV_GITHUB_TRAIN", "0") == "1"
LR = 1.5e-4
GAMMA = 0.9817
GAE_LAMBDA = 0.95
CLIP = 0.2

app = FastAPI(title="ERV HaxBall Real-Physics Simulator", version="1.0.0")
stop_event = threading.Event()
worker: threading.Thread | None = None
state_lock = threading.Lock()
status: dict[str, Any] = {
    "state": "idle", "iteration": 0, "focus": "control", "format": "4v4", "best_score": None, "last_score": None,
    "red_goals": 0, "blue_goals": 0, "message": "Ready",
    "physics": "HaxballGym Rust physics core", "team_size": "1v1–4v4 self-play",
    "policy": "42-feature shared-nearest; deployable to 1v1–4v4",
    "started_at": None, "updated_at": time.time(),
    "evaluation_by_format": {}, "deployment_gate_passed": False,
}


def update_status(**values: Any) -> None:
    with state_lock:
        status.update(values)
        status["updated_at"] = time.time()


class OffBallSupportReward:
    """Reward non-carriers for moving into a usable, non-blocking support position.

    The nearest teammate to the ball is treated as the carrier. Other teammates are
    rewarded for staying at a playable distance and offering a lateral passing angle,
    rather than standing directly in the carrier's path or crowding the ball.
    """
    def reset(self, state):
        pass

    def get_rewards(self, state, prev, terminated, truncated):
        n, p = state.n_envs, state.n_players
        if p < 2:
            return np.zeros((n, p), dtype=np.float32)
        d_ball = np.linalg.norm(state.ball_pos[:, None, :] - state.player_pos, axis=-1)
        same = state.team[:, :, None] == state.team[:, None, :]
        own_d = np.where(same, d_ball[:, None, :], np.inf)
        carrier_idx = own_d.argmin(axis=-1)  # carrier for each player's team
        rows = np.arange(n)[:, None]
        carrier = state.player_pos[rows, carrier_idx]
        carrier_ball_dist = d_ball[rows, carrier_idx]
        is_carrier = carrier_idx == np.arange(p)[None, :]
        offset = state.player_pos - carrier
        dist = np.linalg.norm(offset, axis=-1)
        attack = state.goal_center(attacked=True) - state.ball_pos[:, None, :]
        attack_norm = np.maximum(np.linalg.norm(attack, axis=-1, keepdims=True), 1e-8)
        direction = attack / attack_norm
        lateral = np.abs(direction[..., 0] * offset[..., 1] - direction[..., 1] * offset[..., 0])
        # Best support is neither on top of the carrier nor far away, with a clear
        # lateral angle so the carrier has a passing option instead of a teammate blocking.
        distance_score = np.exp(-np.abs(dist - 190.0) / 150.0)
        angle_score = np.clip(lateral / 105.0, 0.0, 1.0)
        forward_block = (np.sum(offset * direction, axis=-1) > 35.0) & (lateral < 55.0)
        score = distance_score * (0.35 + 0.65 * angle_score)
        score = np.where(forward_block, score * 0.20, score)
        # Only activate when a teammate is genuinely carrying/controlling near the ball.
        controlled = carrier_ball_dist < 42.0
        score = np.where(controlled & ~is_carrier, score, 0.0)
        return score.astype(np.float32)



class PassCompletionReward:
    """Small event reward when control moves from one teammate to another after
    the ball has travelled, encouraging completed passes rather than blind kicks."""
    def reset(self, state):
        pass

    def get_rewards(self, state, prev, terminated, truncated):
        out = np.zeros((state.n_envs, state.n_players), dtype=np.float32)
        if prev is None or state.n_players < 2:
            return out
        before = np.linalg.norm(prev.ball_pos[:, None, :] - prev.player_pos, axis=-1)
        after = np.linalg.norm(state.ball_pos[:, None, :] - state.player_pos, axis=-1)
        passer = before.argmin(axis=-1)
        receiver = after.argmin(axis=-1)
        rows = np.arange(state.n_envs)
        same_team = state.team[rows, passer] == state.team[rows, receiver]
        changed = passer != receiver
        controlled = (before[rows, passer] < 36.0) & (after[rows, receiver] < 36.0)
        travelled = np.linalg.norm(state.ball_pos - prev.ball_pos, axis=-1) > 24.0
        valid = same_team & changed & controlled & travelled
        out[rows[valid], receiver[valid]] = 1.0
        out[rows[valid], passer[valid]] = 0.35
        return out


class ControlledReleaseReward:
    """Reward a kick only when the same team regains control after the ball travels."""
    def __init__(self, release_dist: float = 42.0, regain_dist: float = 31.0,
                 min_travel: float = 52.0, max_age: int = 30):
        self.release_dist = release_dist
        self.regain_dist = regain_dist
        self.min_travel = min_travel
        self.max_age = max_age
        self.pending_team = None
        self.pending_carrier = None
        self.pending_start = None
        self.pending_peak = None
        self.pending_age = None

    def reset(self, state):
        n = state.n_envs
        self.pending_team = np.full(n, -1, dtype=np.int64)
        self.pending_carrier = np.full(n, -1, dtype=np.int64)
        self.pending_start = np.zeros((n, 2), dtype=np.float64)
        self.pending_peak = np.zeros(n, dtype=np.float64)
        self.pending_age = np.zeros(n, dtype=np.int64)

    def get_rewards(self, state, prev, terminated, truncated):
        out = np.zeros((state.n_envs, state.n_players), dtype=np.float32)
        if prev is None:
            return out
        if self.pending_team is None or len(self.pending_team) != state.n_envs:
            self.reset(state)
        rows = np.arange(state.n_envs)
        before = np.linalg.norm(prev.ball_pos[:, None, :] - prev.player_pos, axis=-1)
        after = np.linalg.norm(state.ball_pos[:, None, :] - state.player_pos, axis=-1)
        before_owner = before.argmin(axis=1)
        after_owner = after.argmin(axis=1)
        before_gap = before[rows, before_owner]
        after_gap = after[rows, after_owner]
        ball_step = np.linalg.norm(state.ball_pos - prev.ball_pos, axis=-1)
        pending = self.pending_team >= 0
        self.pending_age[pending] += 1
        current_carrier_gap = after[rows, np.clip(self.pending_carrier, 0, state.n_players - 1)]
        launched = (before_gap < 32.0) & (current_carrier_gap > self.release_dist) & (ball_step > 24.0)
        if np.any(launched):
            idx = rows[launched]
            self.pending_team[launched] = prev.team[idx, before_owner[launched]]
            self.pending_carrier[launched] = before_owner[launched]
            self.pending_start[launched] = prev.ball_pos[launched]
            self.pending_peak[launched] = ball_step[launched]
            self.pending_age[launched] = 0
        pending = self.pending_team >= 0
        displacement = np.linalg.norm(state.ball_pos - self.pending_start, axis=-1)
        self.pending_peak[pending] = np.maximum(self.pending_peak[pending], displacement[pending])
        owner_team = state.team[rows, after_owner]
        controlled = after_gap < self.regain_dist
        regained = (pending & controlled & (owner_team == self.pending_team)
                    & (self.pending_peak >= self.min_travel))
        if np.any(regained):
            idx = rows[regained]
            receiver = after_owner[regained]
            passer = self.pending_carrier[regained]
            out[idx, receiver] += 1.1
            different_player = receiver != passer
            if np.any(different_player):
                out[idx[different_player], passer[different_player]] += 0.35
        lost = pending & controlled & (owner_team != self.pending_team)
        expired = pending & (self.pending_age > self.max_age)
        scored = state.scored != -1
        clear = regained | lost | expired | scored
        self.pending_team[clear] = -1
        self.pending_carrier[clear] = -1
        self.pending_peak[clear] = 0.0
        self.pending_age[clear] = 0
        return out


class BallRetentionReward:
    """Targeted ERV 5,000-iteration curriculum: close control and fast loose-ball recovery.

    Shape close control and quick recovery after the ball gets away.

    Rewards the nearest teammate for improving its distance to the ball, with a
    small sustained-control bonus inside a realistic touch radius. The potential
    difference is bounded so this does not overpower passing or shooting rewards.
    """
    def reset(self, state):
        pass

    def get_rewards(self, state, prev, terminated, truncated):
        out = np.zeros((state.n_envs, state.n_players), dtype=np.float32)
        if prev is None:
            return out
        now = np.linalg.norm(state.ball_pos[:, None, :] - state.player_pos, axis=-1)
        before = np.linalg.norm(prev.ball_pos[:, None, :] - prev.player_pos, axis=-1)
        same = state.team[:, :, None] == state.team[:, None, :]
        rows = np.arange(state.n_envs)
        for team in (RED, BLUE):
            team_mask = state.team == team
            distances = np.where(team_mask, now, np.inf)
            old_distances = np.where(prev.team == team, before, np.inf)
            nearest = distances.argmin(axis=1)
            old_nearest = old_distances.argmin(axis=1)
            current_gap = distances[rows, nearest]
            previous_gap = old_distances[rows, old_nearest]
            # Potential-based shaping: approach a loose ball, then keep it within
            # touch range. Clipping prevents one unusual bounce dominating PPO.
            old_potential = np.exp(-previous_gap / 72.0)
            new_potential = np.exp(-current_gap / 72.0)
            approach = np.clip(new_potential - old_potential, -0.12, 0.12)
            controlled = (current_gap >= 9.0) & (current_gap <= 34.0)
            lost_control = (previous_gap < 34.0) & (current_gap > 48.0)
            recovered = (previous_gap > 48.0) & (current_gap < 34.0)
            reward = (0.42 * approach + controlled.astype(np.float32) * 0.022
                      - lost_control.astype(np.float32) * 0.035
                      + recovered.astype(np.float32) * 0.045)
            out[rows, nearest] += reward.astype(np.float32)
        return out


class CornerAttackReward:
    """Reward the carrier for controlled forward/inward movement from an attacking corner."""
    def reset(self, state):
        pass

    def get_rewards(self, state, prev, terminated, truncated):
        n, p = state.n_envs, state.n_players
        hx, hy = 420.0, 187.0
        walls = getattr(state, "walls", None)
        if walls is not None and len(walls):
            points = np.asarray(walls, dtype=np.float64).reshape(-1, 2)
            points = points[np.isfinite(points).all(axis=1)]
            real = points[np.max(np.abs(points), axis=1) < 1500.0] if len(points) else points
            if len(real):
                bounds = np.max(np.abs(real), axis=0)
                hx, hy = float(bounds[0]), float(bounds[1])
        d_ball = np.linalg.norm(state.ball_pos[:, None, :] - state.player_pos, axis=-1)
        same = state.team[:, :, None] == state.team[:, None, :]
        own_dist = np.where(same, d_ball[:, None, :], np.inf)
        carrier = own_dist.argmin(axis=-1)
        is_carrier = carrier == np.arange(p)[None, :]
        attacked = state.goal_center(attacked=True)
        goal_gap = np.linalg.norm(attacked - state.ball_pos[:, None, :], axis=-1)
        attack_sign = np.sign(attacked[..., 0] - state.ball_pos[:, None, 0])
        near_side = np.abs(state.ball_pos[:, 1])[:, None] > hy * 0.62
        advanced = goal_gap < hx * 0.58
        goalward = state.ball_vel[:, 0, None] * attack_sign
        inward = -np.sign(state.ball_pos[:, 1, None]) * state.ball_vel[:, 1, None]
        scale = max(float(getattr(state, "player_max_speed", 0.0)), 1.0)
        movement = (0.7 * np.clip(goalward / scale, 0.0, 1.2)
                    + 0.3 * np.clip(inward / scale, 0.0, 1.0))
        controlled = d_ball < 31.0
        active = (is_carrier & controlled & near_side & advanced).astype(np.float32)
        return active * movement.astype(np.float32)


class PressureReward:
    """Train defenders to close space, sustain pressure and recover possession."""
    def reset(self, state):
        pass

    def get_rewards(self, state, prev, terminated, truncated):
        n, p = state.n_envs, state.n_players
        out = np.zeros((n, p), dtype=np.float32)
        if prev is None or p < 2:
            return out
        rows = np.arange(n)
        now = np.linalg.norm(state.ball_pos[:, None, :] - state.player_pos, axis=-1)
        before = np.linalg.norm(prev.ball_pos[:, None, :] - prev.player_pos, axis=-1)
        for team in (RED, BLUE):
            own = state.team == team
            opp = state.team != team
            own_now = np.where(own, now, np.inf)
            opp_now = np.where(opp, now, np.inf)
            own_old = np.where(prev.team == team, before, np.inf)
            own_idx = own_now.argmin(axis=1)
            own_gap = own_now[rows, own_idx]
            opp_gap = opp_now.min(axis=1)
            old_gap = own_old.min(axis=1)
            threatened = (opp_gap < 82.0) & (opp_gap < own_gap + 22.0)
            progress = np.clip((old_gap - own_gap) / 55.0, -1.0, 1.0)
            close = np.exp(-own_gap / 95.0)
            reward = threatened * (0.012 * close + 0.024 * progress)
            old_opp_gap = np.where(prev.team != team, before, np.inf).min(axis=1)
            recovered = (old_opp_gap < 36.0) & (own_gap < 34.0) & (own_gap < opp_gap)
            reward += recovered.astype(np.float32) * 0.12
            out[rows, own_idx] += reward.astype(np.float32)
        return out


class BallPredictionReward:
    """Reward moving toward a short-horizon predicted ball intercept, not its old position."""
    def reset(self, state):
        pass

    def get_rewards(self, state, prev, terminated, truncated):
        n, p = state.n_envs, state.n_players
        out = np.zeros((n, p), dtype=np.float32)
        if prev is None:
            return out
        ball_v = np.asarray(state.ball_vel).reshape(n, -1, 2)[:, 0, :]
        old_v = np.asarray(prev.ball_vel).reshape(n, -1, 2)[:, 0, :]
        predicted = state.ball_pos + 2.5 * ball_v
        old_predicted = prev.ball_pos + 2.5 * old_v
        now = np.linalg.norm(predicted[:, None, :] - state.player_pos, axis=-1)
        before = np.linalg.norm(old_predicted[:, None, :] - prev.player_pos, axis=-1)
        rows = np.arange(n)
        moving = np.linalg.norm(ball_v, axis=-1) > 0.45
        for team in (RED, BLUE):
            mask = state.team == team
            current = np.where(mask, now, np.inf)
            previous = np.where(prev.team == team, before, np.inf)
            idx = current.argmin(axis=1)
            gap = current[rows, idx]
            old_gap = previous.min(axis=1)
            progress = np.clip((old_gap - gap) / 65.0, -0.10, 0.10)
            quality = np.exp(-gap / 115.0)
            reward = moving * (0.035 * progress + 0.004 * quality)
            out[rows, idx] += reward.astype(np.float32)
        return out


class MotionControlReward:
    """Discourage sideways drift and overshooting near the ball; favor controlled braking."""
    def reset(self, state):
        pass

    def get_rewards(self, state, prev, terminated, truncated):
        n, p = state.n_envs, state.n_players
        out = np.zeros((n, p), dtype=np.float32)
        if p == 0:
            return out
        delta = state.ball_pos[:, None, :] - state.player_pos
        distances = np.linalg.norm(delta, axis=-1)
        rows = np.arange(n)
        speed_cap = max(float(getattr(state, "player_max_speed", 5.0)), 1.0)
        for team in (RED, BLUE):
            mask = state.team == team
            own_dist = np.where(mask, distances, np.inf)
            idx = own_dist.argmin(axis=1)
            gap = own_dist[rows, idx]
            direction = delta[rows, idx] / np.maximum(gap[:, None], 1e-6)
            velocity = state.player_vel[rows, idx]
            radial = np.sum(velocity * direction, axis=-1)
            tangent = np.linalg.norm(velocity - radial[:, None] * direction, axis=-1)
            desired_radial = np.clip((gap - 18.0) / 65.0, 0.0, 1.0) * speed_cap * 0.72
            radial_error = np.abs(radial - desired_radial) / speed_cap
            near_factor = np.clip((88.0 - gap) / 58.0, 0.0, 1.0)
            drift_error = (tangent / speed_cap) * near_factor
            quality = np.clip(1.0 - 0.65 * radial_error - 0.45 * drift_error, 0.0, 1.0)
            active = gap < 100.0
            out[rows, idx] += (active * quality * 0.018).astype(np.float32)
        return out


class SkillTracker:
    """Measures concrete weak points on every training step and picks the weakest
    skill for the next curriculum block. It returns zero reward: metrics never
    distort PPO's objective."""
    def __init__(self):
        self.enabled = True
        self.alpha = 0.06
        self.scores = {
            "control": 0.0, "attack": 0.0, "defense": 0.0,
            "positioning": 0.0, "passing": 0.0, "spacing": 0.0,
            "pressure": 0.0, "prediction": 0.0, "stability": 0.0,
        }
        self.samples = {key: 0 for key in self.scores}
        self.touch = TouchReward()
        self.support = OffBallSupportReward()
        self.passes = PassCompletionReward()
        self.power = PowerShotReward()
        self.breakaway = BreakawayReward()
        self.align = AlignBallGoal(defense=1.0, offense=0.0)
        self.crowding = CrowdingPenalty(crowd_dist=95.0)
        self.goals = GoalReward()
        self.pressure = PressureReward()
        self.prediction = BallPredictionReward()
        self.motion = MotionControlReward()

    def reset(self, state):
        # CurriculumReward resets every tier; metrics persist across episode resets.
        pass

    def reset_metrics(self):
        for key in self.scores:
            self.scores[key] = 0.0
            self.samples[key] = 0

    def _red_mean(self, values, mask):
        selected = values[mask]
        return float(selected.mean()) if selected.size else 0.0

    def get_rewards(self, state, prev, terminated, truncated):
        zeros = np.zeros((state.n_envs, state.n_players), dtype=np.float32)
        if not self.enabled:
            return zeros
        red = state.team == RED

        touch = self._red_mean(self.touch.get_rewards(state, prev, terminated, truncated), red)
        support_values = self.support.get_rewards(state, prev, terminated, truncated)[red]
        active_support = support_values[support_values > 0]
        support = float(active_support.mean()) if active_support.size else 0.0

        pass_values = self.passes.get_rewards(state, prev, terminated, truncated)
        pass_rate = float(pass_values[red].sum()) / max(1, state.n_envs)

        power = self._red_mean(self.power.get_rewards(state, prev, terminated, truncated), red)
        breakaway = self._red_mean(self.breakaway.get_rewards(state, prev, terminated, truncated), red)
        goal = self._red_mean(np.maximum(self.goals.get_rewards(state, prev, terminated, truncated), 0.0), red)
        alignment = self._red_mean(self.align.get_rewards(state, prev, terminated, truncated), red)
        crowd_penalty = self._red_mean(self.crowding.get_rewards(state, prev, terminated, truncated), red)
        pressure = self._red_mean(self.pressure.get_rewards(state, prev, terminated, truncated), red)
        prediction = self._red_mean(self.prediction.get_rewards(state, prev, terminated, truncated), red)
        stability = self._red_mean(self.motion.get_rewards(state, prev, terminated, truncated), red)

        current = {
            "control": min(1.0, touch / 0.055),
            "attack": min(1.0, power / 0.12 + breakaway / 0.55 + goal * 3.0),
            "defense": float(np.clip((alignment + 1.0) * 0.5, 0.0, 1.0)),
            "positioning": min(1.0, support / 0.62),
            "passing": min(1.0, pass_rate / 0.075),
            "spacing": float(np.clip(1.0 + crowd_penalty / 1.5, 0.0, 1.0)),
            "pressure": float(np.clip(pressure / 0.025, 0.0, 1.0)),
            "prediction": float(np.clip(prediction / 0.012, 0.0, 1.0)),
            "stability": float(np.clip(stability / 0.018, 0.0, 1.0)),
        }
        for key, value in current.items():
            self.scores[key] = (1.0 - self.alpha) * self.scores[key] + self.alpha * value
            self.samples[key] += 1
        return zeros

    def weakest_focus(self) -> tuple[int, str]:
        # The first four iterations deliberately sample every focus once. After
        # that, revisit the skill with the lowest measured mastery.
        skill = min(self.scores, key=lambda key: self.scores[key])
        focus = {
            "control": 0,
            "attack": 1,
            "defense": 2,
            "positioning": 3,
            "passing": 3,
            "spacing": 3,
            "pressure": 2,
            "prediction": 2,
            "stability": 0,
        }[skill]
        return focus, skill


skill_tracker = SkillTracker()


class DuelTechniqueReward:
    """1v1 shaping for controlled dribbling, evasive cuts and self-pass recovery."""
    def __init__(self):
        self.pending = None

    def reset(self, state):
        self.pending = None

    def get_rewards(self, state, prev, terminated, truncated):
        out = np.zeros((state.n_envs, state.n_players), dtype=np.float32)
        if state.n_players != 2 or prev is None:
            self.pending = None
            return out
        red = np.flatnonzero(state.team[0] == RED)
        blue = np.flatnonzero(state.team[0] == BLUE)
        if len(red) != 1 or len(blue) != 1:
            return out
        r, b = int(red[0]), int(blue[0])
        ball_gap = np.linalg.norm(state.ball_pos - state.player_pos[:, r], axis=-1)
        old_gap = np.linalg.norm(prev.ball_pos - prev.player_pos[:, r], axis=-1)
        rival_gap = np.linalg.norm(state.player_pos[:, r] - state.player_pos[:, b], axis=-1)
        old_rival_gap = np.linalg.norm(prev.player_pos[:, r] - prev.player_pos[:, b], axis=-1)
        controlled = ball_gap < 34.0
        threatened = (rival_gap < 125.0) & controlled
        attack = state.goal_center(attacked=True)[:, r, :] - state.ball_pos
        attack_norm = np.maximum(np.linalg.norm(attack, axis=-1), 1e-6)
        direction = attack / attack_norm[:, None]
        ball_velocity = np.asarray(state.ball_vel).reshape(state.n_envs, -1, 2)[:, 0, :]
        ball_forward = np.sum(ball_velocity * direction, axis=-1)
        player_forward = np.sum(state.player_vel[:, r, :] * direction, axis=-1)
        dribble_lane = (ball_gap > 9.0) & (ball_gap < 38.0)
        out[:, r] += (controlled & dribble_lane).astype(np.float32) * np.clip(ball_forward / 5.0, 0.0, 0.035)
        out[:, r] += (threatened & (rival_gap > old_rival_gap + 0.15)).astype(np.float32) * 0.025
        lateral = np.abs(state.player_vel[:, r, 0] * direction[:, 1] - state.player_vel[:, r, 1] * direction[:, 0])
        cutting = threatened & (lateral > 0.7) & (player_forward > 0.25) & ((rival_gap > old_rival_gap + 0.1) | (ball_forward > 0.3))
        out[:, r] += cutting.astype(np.float32) * 0.018
        if self.pending is None or len(self.pending["age"]) != state.n_envs:
            self.pending = {"active": np.zeros(state.n_envs, dtype=bool),
                            "age": np.zeros(state.n_envs, dtype=np.int32),
                            "start": np.zeros((state.n_envs, 2), dtype=np.float32)}
        p = self.pending
        p["age"][p["active"]] += 1
        released = (old_gap < 32.0) & (ball_gap > 48.0) & (np.linalg.norm(state.ball_pos - prev.ball_pos, axis=-1) > 1.5)
        p["active"][released] = True
        p["age"][released] = 0
        p["start"][released] = prev.ball_pos[released]
        travel = np.linalg.norm(state.ball_pos - p["start"], axis=-1)
        recovered = p["active"] & (ball_gap < 33.0) & (travel > 42.0) & (p["age"] <= 24)
        out[recovered, r] += 0.16
        expired = p["active"] & ((p["age"] > 24) | (rival_gap < ball_gap))
        clear = recovered | expired | terminated | truncated
        p["active"][clear] = False
        p["age"][clear] = 0
        return out


FOCUS_STAGES = [
    ("control", [
        (skill_tracker, 0.0),
        (DuelTechniqueReward(), 0.45),
        (TeamSpiritReward(CombinedReward(
            (TouchReward(), 1.0), (VelocityPlayerToBall(), 0.75),
            (BallRetentionReward(), 0.55),
            (AlignBallGoal(defense=0.35, offense=0.35), 0.35),
        ), selflessness=0.35), 1.0),
        (CrowdingPenalty(crowd_dist=95.0), 0.10),
        (OffBallSupportReward(), 0.20),
        (PassCompletionReward(), 0.45),
        (MotionControlReward(), 0.45),
        (BallPredictionReward(), 0.30),
    ]),
    ("attack", [
        (skill_tracker, 0.0),
        (DuelTechniqueReward(), 0.35),
        (TeamSpiritReward(CombinedReward(
            (VelocityBallToGoal(), 1.8), (LiuDistanceBallToGoal(), 0.8),
            (GoalReward(), 5.0), (PowerShotReward(), 0.45),
            (BreakawayReward(), 0.35),
        ), selflessness=0.55), 1.0),
        (CrowdingPenalty(crowd_dist=95.0), 0.10),
        (OffBallSupportReward(), 0.30),
        (PassCompletionReward(), 0.75),
        (ControlledReleaseReward(), 0.28),
        (CornerAttackReward(), 0.10),
        (BallPredictionReward(), 0.25),
    ]),
    ("defense", [
        (skill_tracker, 0.0),
        (TeamSpiritReward(CombinedReward(
            (VelocityPlayerToBall(), 0.85), (TouchReward(), 0.75),
            (AlignBallGoal(defense=1.0, offense=0.0), 0.8),
            (VelocityBallToGoal(attacked=False), -0.8), (GoalReward(), 5.0),
            (PressureReward(), 0.70), (BallPredictionReward(), 0.55),
        ), selflessness=0.60), 1.0),
        (CrowdingPenalty(crowd_dist=95.0), 0.10),
        (OffBallSupportReward(), 0.20),
        (MotionControlReward(), 0.30),
    ]),
    ("complete-play", [
        (skill_tracker, 0.0),
        (DuelTechniqueReward(), 0.30),
        (TeamSpiritReward(CombinedReward(
            (VelocityPlayerToBall(), 0.8), (VelocityBallToGoal(), 1.0),
            (TouchReward(), 0.5), (BallRetentionReward(), 0.35),
            (GoalReward(), 5.0),
            (PowerShotReward(), 0.30), (BreakawayReward(), 0.25),
            (AlignBallGoal(), 0.25),
            (PressureReward(), 0.45), (BallPredictionReward(), 0.40),
        ), selflessness=0.70), 1.0),
        (CrowdingPenalty(crowd_dist=95.0), 0.12),
        (OffBallSupportReward(), 0.35),
        (PassCompletionReward(), 0.60),
        (ControlledReleaseReward(), 0.32),
        (CornerAttackReward(), 0.12),
        (MotionControlReward(), 0.40),
    ]),
]



class ERVTacticalScenarioMutator(ScenarioMutator):
    """Mixed skill drills with rotating player roles and real team spacing.

    Each reset randomizes who starts as carrier/support/cover, so a fixed player
    index never becomes permanently tied to one position. The scenario distribution
    includes finishing, breakaways, wall rebounds/rockets, dribbling, defending,
    and receiving/support situations.
    """
    def __init__(self, rng=17):
        super().__init__(
            scenarios=("shoot", "breakaway", "rebound", "dribble", "defend", "pass", "wall-self-pass"),
            rng=rng,
        )

    def _drill(self, name: str, k: int, xh: float, yh: float):
        R = self.rng
        uy = lambda: R.uniform(-yh * 0.65, yh * 0.65, k)
        z = np.zeros((k, 2))
        if name == "pass":
            rx, ry = R.uniform(-0.38 * xh, 0.08 * xh, k), uy()
            ra = np.stack([rx, ry], -1)
            ball = np.stack([rx + R.uniform(8, 20, k), ry + R.uniform(-5, 5, k)], -1)
            ba = np.stack([rx + R.uniform(65, 120, k), ry + R.uniform(-45, 45, k)], -1)
            bv = np.stack([R.uniform(0, 2, k), R.uniform(-1, 1, k)], -1)
            return ra, ba, ball, bv
        if name == "wall-self-pass":
            wall = np.where(R.random(k) < 0.5, -1.0, 1.0)
            bx = R.uniform(-0.25 * xh, 0.35 * xh, k)
            by = wall * (yh - R.uniform(3, 12, k))
            ball = np.stack([bx, by], -1)
            ra = np.stack([bx - R.uniform(22, 48, k), by - wall * R.uniform(10, 28, k)], -1)
            ba = np.stack([bx + R.uniform(45, 110, k), uy()], -1)
            bv = np.stack([R.uniform(-2, 2, k), wall * R.uniform(1, 3, k)], -1)
            return ra, ba, ball, bv
        return super()._drill(name, k, xh, yh)

    def sample(self, engine: TransitionEngine, n: int):
        bp, bv, pp, pv = super().sample(engine, n)
        teams = np.asarray(engine._teams)
        teams = teams[0] if teams.ndim == 2 else teams
        red = np.flatnonzero(teams == RED)
        blue = np.flatnonzero(teams == BLUE)
        xh, yh = self._bounds(engine)
        xh, yh = max(xh - self.pad, 1.0), max(yh - self.pad, 1.0)

        for env_i in range(n):
            ball = bp[env_i]
            red_near = np.min(np.linalg.norm(pp[env_i, red] - ball, axis=-1))
            blue_near = np.min(np.linalg.norm(pp[env_i, blue] - ball, axis=-1))
            attacking = red if red_near <= blue_near else blue
            defending = blue if red_near <= blue_near else red
            attack_sign = 1.0 if attacking is red else -1.0

            # Randomize the identity assigned to each tactical role on every reset.
            attack_slots = self.rng.permutation(attacking)
            defend_slots = self.rng.permutation(defending)
            carrier = attack_slots[0]
            pp[env_i, carrier] = ball - np.array([attack_sign * 19.0, 0.0])
            support_offsets = (
                (attack_sign * 54.0, -min(100.0, yh * 0.62)),
                (-attack_sign * 62.0, min(100.0, yh * 0.62)),
                (attack_sign * 132.0, min(75.0, yh * 0.45)),
            )
            for j, slot in enumerate(attack_slots[1:]):
                ox, oy = support_offsets[min(j, len(support_offsets) - 1)]
                pp[env_i, slot] = ball + np.array([ox, oy]) + self.rng.uniform(-12, 12, 2)

            # Defenders rotate between goal cover, lane cover and pressure positions.
            own_goal_side = attack_sign
            defend_offsets = (
                (own_goal_side * 82.0, 0.0),
                (own_goal_side * 38.0, -min(78.0, yh * 0.48)),
                (own_goal_side * 38.0, min(78.0, yh * 0.48)),
                (own_goal_side * 145.0, 0.0),
            )
            for j, slot in enumerate(defend_slots):
                ox, oy = defend_offsets[min(j, len(defend_offsets) - 1)]
                pp[env_i, slot] = ball + np.array([ox, oy]) + self.rng.uniform(-10, 10, 2)

        np.clip(pp[..., 0], -xh, xh, out=pp[..., 0])
        np.clip(pp[..., 1], -yh, yh, out=pp[..., 1])
        np.clip(bp[..., 0], -xh, xh, out=bp[..., 0])
        np.clip(bp[..., 1], -yh, yh, out=bp[..., 1])
        return bp, bv, pp, pv



# Only classic-family layouts plus the available futsal layout.
# Rounded and hockey geometries are intentionally excluded from training.
STADIUMS = ("classic", "futsal-classic")


_ENV_SEED_COUNTER = int(time.time_ns() % 2_000_000_000)


def make_env(
    n_envs: int, n_red: int = 4, n_blue: int = 4,
    stadium: str = "classic",
) -> Env:
    global _ENV_SEED_COUNTER
    _ENV_SEED_COUNTER = (_ENV_SEED_COUNTER + 104729) % 2_000_000_000
    seed = _ENV_SEED_COUNTER
    engine = TransitionEngine(
        n_envs, n_red, n_blue, step_limit=2400, tick_skip=TICK_SKIP, stadium=stadium
    )
    obs_builder = SharedObs(k_team=3, k_opp=3, pos_coef="auto")
    curriculum = CurriculumReward([terms for _, terms in FOCUS_STAGES])
    drill_mutator = ERVTacticalScenarioMutator(rng=seed)
    random_mutator = RandomStateMutator(rng=seed + 1009)
    state_mutator = MultiSetter(
        [random_mutator, drill_mutator],
        weights=[0.25, 0.75],
        rng=seed + 2017,
    )
    return Env(
        engine=engine,
        obs_builder=obs_builder,
        action_parser=DiscreteAction(kick_values=3),
        reward_fn=curriculum,
        termination_cond=GoalCondition(),
        truncation_cond=TimeoutCondition(2400),
        state_mutator=state_mutator,
    )


class Policy(nn.Module):
    def __init__(self, obs_dim: int = 42):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(obs_dim, HIDDEN), nn.Tanh(),
            nn.Linear(HIDDEN, HIDDEN), nn.Tanh(),
        )
        self.head_x = nn.Linear(HIDDEN, 3)
        self.head_y = nn.Linear(HIDDEN, 3)
        self.head_k = nn.Linear(HIDDEN, 3)
        self.value = nn.Linear(HIDDEN, 1)

    def forward(self, obs: torch.Tensor):
        h = self.trunk(obs)
        return self.head_x(h), self.head_y(h), self.head_k(h), self.value(h).squeeze(-1)

    def act(self, obs: torch.Tensor):
        lx, ly, lk, value = self(obs)
        dx, dy, dk = Categorical(logits=lx), Categorical(logits=ly), Categorical(logits=lk)
        bins = torch.stack([dx.sample(), dy.sample(), dk.sample()], dim=-1)
        logp = dx.log_prob(bins[:, 0]) + dy.log_prob(bins[:, 1]) + dk.log_prob(bins[:, 2])
        return bins, logp, value

    def deterministic(self, obs: torch.Tensor) -> np.ndarray:
        with torch.no_grad():
            lx, ly, lk, _ = self(obs)
            return torch.stack([lx.argmax(-1), ly.argmax(-1), lk.argmax(-1)], -1).cpu().numpy()

    def evaluate(self, obs: torch.Tensor, bins: torch.Tensor):
        lx, ly, lk, value = self(obs)
        dx, dy, dk = Categorical(logits=lx), Categorical(logits=ly), Categorical(logits=lk)
        logp = dx.log_prob(bins[:, 0]) + dy.log_prob(bins[:, 1]) + dk.log_prob(bins[:, 2])
        entropy = dx.entropy() + dy.entropy() + dk.entropy()
        return logp, entropy, value


def layer_from_policy(layer: nn.Linear, source: dict[str, Any]) -> None:
    with torch.no_grad():
        layer.weight.copy_(torch.tensor(source["w"], dtype=torch.float32))
        layer.bias.copy_(torch.tensor(source["b"], dtype=torch.float32))


def load_seed_policy(model: Policy) -> bool:
    try:
        policy = None
        if GITHUB_TRAIN:
            candidates = [
                Path(os.getenv("ERV_LIVE_POLICY_PATH", "simulator/live-policy.json")),
                Path("public/erv-policy.json"),
            ]
            for candidate in candidates:
                if candidate.exists():
                    try:
                        policy = json.loads(candidate.read_text())
                        if policy.get("deployment_gate_passed") is True:
                            break
                    except Exception:
                        policy = None
        if policy is None:
            request = urllib.request.Request(BOT_API + "/api/training/policy", headers={"User-Agent": "ERV-simulator"})
            with urllib.request.urlopen(request, timeout=12) as response:
                policy = json.loads(response.read().decode("utf-8"))
        if (policy.get("obs_dim") != 42 or policy.get("obs_type") != "shared-nearest"
                or policy.get("deployment_gate_passed") is not True):
            return False
        layer_from_policy(model.trunk[0], policy["trunk0"])
        layer_from_policy(model.trunk[2], policy["trunk2"])
        layer_from_policy(model.head_x, policy["head_x"])
        layer_from_policy(model.head_y, policy["head_y"])
        saved_kick = policy["head_k"]
        if len(saved_kick["b"]) == 2:
            with torch.no_grad():
                model.head_k.weight[:2].copy_(torch.tensor(saved_kick["w"], dtype=torch.float32))
                model.head_k.bias[:2].copy_(torch.tensor(saved_kick["b"], dtype=torch.float32))
                model.head_k.weight[2].zero_()
                model.head_k.bias[2].fill_(-1.25)
        else:
            layer_from_policy(model.head_k, saved_kick)
        return True
    except Exception as exc:
        update_status(message=f"Starting from fresh weights (seed policy unavailable: {exc})")
        return False


def pretrain_from_replay(model: Policy) -> dict[str, float]:
    dataset_path = Path(os.getenv("ERV_REPLAY_DATASET", "simulator/data/kiko-replay-dataset.npz"))
    if not dataset_path.exists():
        raise RuntimeError(f"K.I.K.O. replay dataset is missing: {dataset_path}")
    data = np.load(dataset_path)
    observations = np.asarray(data["observations"], dtype=np.float32)
    actions = np.asarray(data["actions"], dtype=np.int64)
    if observations.ndim != 2 or observations.shape[1] != 42 or actions.shape != (len(observations), 3):
        raise RuntimeError(f"Invalid replay dataset shapes: obs={observations.shape}, actions={actions.shape}")
    if len(observations) < 128 or not np.isfinite(observations).all():
        raise RuntimeError(f"Replay dataset is too small or invalid: {len(observations)}")
    if np.any(actions < 0) or np.any(actions[:, 0:2] > 2) or np.any(actions[:, 2] > 2):
        raise RuntimeError("Replay dataset contains action bins outside the 3x3x3 action space")

    rng = np.random.default_rng(20261227)
    order = rng.permutation(len(observations))
    split = max(1, int(len(order) * 0.9))
    train_idx, val_idx = order[:split], order[split:]
    x = torch.as_tensor(observations, dtype=torch.float32, device=DEVICE)
    y = torch.as_tensor(actions, dtype=torch.long, device=DEVICE)
    class_weights = []
    for head in range(3):
        counts = torch.bincount(y[train_idx, head], minlength=3).float().clamp_min(1)
        weights = (counts.sum() / counts).pow(0.25)
        class_weights.append(weights / weights.mean())
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-5)
    best_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    best_accuracy = [0.0, 0.0, 0.0]
    stale = 0

    for epoch in range(60):
        rng.shuffle(train_idx)
        model.train()
        for start in range(0, len(train_idx), 256):
            idx = torch.as_tensor(train_idx[start:start + 256], dtype=torch.long, device=DEVICE)
            lx, ly, lk, _ = model(x[idx])
            loss = (
                nn.functional.cross_entropy(lx, y[idx, 0], weight=class_weights[0])
                + nn.functional.cross_entropy(ly, y[idx, 1], weight=class_weights[1])
                + nn.functional.cross_entropy(lk, y[idx, 2], weight=class_weights[2])
            )
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        model.eval()
        with torch.no_grad():
            idx = torch.as_tensor(val_idx, dtype=torch.long, device=DEVICE)
            lx, ly, lk, _ = model(x[idx])
            val_loss = float((
                nn.functional.cross_entropy(lx, y[idx, 0])
                + nn.functional.cross_entropy(ly, y[idx, 1])
                + nn.functional.cross_entropy(lk, y[idx, 2])
            ).item())
            logits = (lx, ly, lk)
            accuracies = [
                float((logits[h].argmax(-1) == y[idx, h]).float().mean().item())
                for h in range(3)
            ]
        if val_loss < best_loss - 1e-4:
            best_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            best_accuracy = accuracies
            stale = 0
        else:
            stale += 1
            if stale >= 10:
                break

    model.load_state_dict(best_state)
    result = {
        "samples": float(len(observations)),
        "epochs": float(epoch + 1),
        "validation_loss": float(best_loss),
        "move_x_accuracy": best_accuracy[0],
        "move_y_accuracy": best_accuracy[1],
        "kick_mode_accuracy": best_accuracy[2],
    }
    update_status(message=(
        f"K.I.K.O. replay imitation complete: {len(observations)} states, "
        f"{epoch + 1} epochs, kick-mode validation accuracy {best_accuracy[2]:.1%}."
    ))
    print("KIKO_REPLAY_PRETRAIN", json.dumps(result))
    return result


def export_policy(
    model: Policy, env: Env, iteration: int,
    evaluation: dict[str, dict[str, int]] | None = None,
) -> dict[str, Any]:
    engine = env.engine
    goal_x = float(max(
        np.abs(engine._goal_p0[:, 0]).max(),
        np.abs(engine._goal_p1[:, 0]).max(),
    ))
    pos_coef = [float(x) for x in env.obs_builder.pos_coef]

    def layer(value: nn.Linear) -> dict[str, Any]:
        return {
            "w": value.weight.detach().cpu().tolist(),
            "b": value.bias.detach().cpu().tolist(),
        }

    return {
        "obs_dim": 42,
        "name": f"ERV-Shared-SelfPlay-{iteration}",
        "stadium_name": "classic",
        "obs_type": "shared-nearest",
        "team_slots": 3,
        "opponent_slots": 3,
        "pos_coef": pos_coef,
        "goal_x": goal_x,
        "stadium_hbs": None,
        "trunk0": layer(model.trunk[0]),
        "trunk2": layer(model.trunk[2]),
        "head_x": layer(model.head_x),
        "head_y": layer(model.head_y),
        "head_k": layer(model.head_k),
        "deployment_gate_passed": evaluation is not None,
        "evaluation": evaluation,
    }


def push_policy(policy: dict[str, Any]) -> None:
    if policy.get("deployment_gate_passed") is not True or not policy.get("evaluation"):
        raise RuntimeError("Refusing to publish a policy without a passing cross-format evaluation.")
    if GITHUB_TRAIN:
        out = Path("public/erv-policy.json")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(policy, separators=(",", ":")))
        update_status(message=f"Approved {policy.get('name', 'ERV')} policy written for automatic bot deployment.")
        return
    if not PUSH_TOKEN:
        raise RuntimeError("ERV_SIM_PUSH_TOKEN is not configured")
    payload = json.dumps({"policy": policy}, separators=(",", ":")).encode("utf-8")
    request = urllib.request.Request(
        BOT_API + "/api/training/policy",
        data=payload,
        headers={"Content-Type": "application/json", "x-erv-sim-token": PUSH_TOKEN},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=20) as response:
        if response.status < 200 or response.status >= 300:
            raise RuntimeError(f"Policy upload returned HTTP {response.status}")


def chase_actions(state, blue_slots: np.ndarray, n_envs: int) -> np.ndarray:
    delta = state.ball_pos[:, None, :] - state.player_pos[:, blue_slots, :]
    dx = -np.sign(delta[..., 0]).astype(np.int64) + 1  # Env mirrors blue-team x actions before stepping
    dy = np.sign(delta[..., 1]).astype(np.int64) + 1
    kick = (np.linalg.norm(delta, axis=-1) < 31.0).astype(np.int64)
    return np.stack([dx, dy, kick], axis=-1)


@torch.no_grad()
def evaluate(
    model: Policy, opponent: Policy, n_envs: int = 8, decisions: int = 360
) -> dict[str, dict[str, Any]]:
    """Compare against the frozen incumbent. Test 1v1 on every map and all team formats."""
    was_enabled = skill_tracker.enabled
    skill_tracker.enabled = False
    metrics: dict[str, dict[str, Any]] = {}
    try:
        for n_red, n_blue in ((1, 1), (2, 2), (3, 3), (4, 4)):
            n_players = n_red + n_blue
            maps = STADIUMS
            map_nets: dict[str, int] = {}
            total_candidate = total_opponent = 0
            for stadium in maps:
                update_status(
                    message=f"H2H evaluation {n_red}v{n_blue}: testing stadium {stadium}.",
                )
                candidate_goals = opponent_goals = 0
                for candidate_team in (RED, BLUE):
                    env = make_env(n_envs, n_red, n_blue, stadium=stadium)
                    obs = env.reset()
                    env.reward_fn.set_level(len(FOCUS_STAGES) - 1)
                    teams = env.engine._teams.reshape(-1)
                    red_idx = np.flatnonzero(teams == RED)
                    blue_idx = np.flatnonzero(teams == BLUE)
                    candidate_idx = red_idx if candidate_team == RED else blue_idx
                    opponent_idx = blue_idx if candidate_team == RED else red_idx
                    conceded_by_opponent = BLUE if candidate_team == RED else RED
                    for _ in range(decisions):
                        flat = obs.reshape(n_envs * n_players, 42)
                        tensor = torch.as_tensor(flat, dtype=torch.float32, device=DEVICE)
                        candidate_actions = model.deterministic(tensor[candidate_idx])
                        opponent_actions = opponent.deterministic(tensor[opponent_idx])
                        actions = np.zeros((n_envs * n_players, 3), dtype=np.int64)
                        actions[candidate_idx] = candidate_actions
                        actions[opponent_idx] = opponent_actions
                        obs, _, _, _ = env.step(actions.reshape(n_envs, n_players, 3))
                        scored = env.prev_state.scored
                        candidate_goals += int(np.count_nonzero(scored == conceded_by_opponent))
                        opponent_goals += int(np.count_nonzero(scored == candidate_team))
                total_candidate += candidate_goals
                total_opponent += opponent_goals
                map_nets[stadium] = candidate_goals - opponent_goals
            row: dict[str, Any] = {
                "candidate_goals": total_candidate,
                "opponent_goals": total_opponent,
                "net": total_candidate - total_opponent,
            }
            if (n_red, n_blue) == (1, 1):
                row["map_nets"] = map_nets
                row["map_floor_net"] = min(map_nets.values())
            metrics[f"{n_red}v{n_blue}"] = row
    finally:
        skill_tracker.enabled = was_enabled
    return metrics


def evaluation_rank(results: dict[str, dict[str, Any]] | None) -> tuple[int, ...]:
    """Rank validated checkpoints by total H2H first, then prioritize 1v1."""
    if not results:
        return (0, 0, 0, 0, 0)
    keys = ("1v1", "2v2", "3v3", "4v4")
    values = tuple(int(results.get(key, {}).get("net", -10**9)) for key in keys)
    map_floor = int(results.get("1v1", {}).get("map_floor_net", -10**9))
    return (sum(values), values[0], map_floor, *values[1:])


def evaluation_passes_gate(results: dict[str, dict[str, int]]) -> bool:
    """A deployable policy must not regress 1v1 and must remain viable in every format."""
    keys = ("1v1", "2v2", "3v3", "4v4")
    try:
        scores = [int(results[key]["net"]) for key in keys]
    except (KeyError, TypeError, ValueError):
        return False
    map_floor = int(results["1v1"].get("map_floor_net", -10**9))
    return min(scores) >= 0 and scores[0] >= 0 and map_floor >= 0 and sum(scores) >= 2


def checkpoint_file() -> Path:
    return Path("simulator/checkpoints/latest.pt")


def persist_checkpoint_branch() -> None:
    worktree = os.getenv("ERV_CHECKPOINT_WORKTREE")
    if not worktree:
        return
    target = Path(worktree) / "simulator" / "checkpoints" / "latest.pt"
    target.parent.mkdir(parents=True, exist_ok=True)
    source = checkpoint_file()
    subprocess.run(["git", "-C", worktree, "fetch", "origin", "refs/heads/erv-training-checkpoints"], check=True)
    subprocess.run(["git", "-C", worktree, "reset", "--hard", "FETCH_HEAD"], check=True)
    if source.exists():
        shutil.copy2(source, target)
    subprocess.run(["git", "-C", worktree, "add", "-A", "simulator/checkpoints/latest.pt"], check=True)
    diff = subprocess.run(["git", "-C", worktree, "diff", "--cached", "--quiet"])
    if diff.returncode == 1:
        subprocess.run(["git", "-C", worktree, "commit", "-m", "Save resumable ERV training checkpoint"], check=True)
        subprocess.run(["git", "-C", worktree, "push", "origin", "HEAD:refs/heads/erv-training-checkpoints"], check=True)
    elif diff.returncode != 0:
        raise RuntimeError("Could not inspect checkpoint branch changes")


def save_training_checkpoint(model: Policy, iteration: int) -> None:
    """Persist resumable weights locally; GitHub mode mirrors every 50 iterations to a side branch."""
    if GITHUB_TRAIN:
        target = checkpoint_file()
        target.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"iteration": int(iteration), "weights": model.state_dict()}, target)
        if iteration > 0 and iteration % 250 == 0:
            persist_checkpoint_branch()
        return
    if not PUSH_TOKEN:
        raise RuntimeError("ERV_SIM_PUSH_TOKEN is not configured")
    weights = {key: value.detach().cpu().tolist() for key, value in model.state_dict().items()}
    payload = json.dumps({"checkpoint": {"iteration": int(iteration), "weights": weights}}, separators=(",", ":")).encode("utf-8")
    request = urllib.request.Request(
        BOT_API + "/api/training/checkpoint",
        data=payload,
        headers={"Content-Type": "application/json", "x-erv-sim-token": PUSH_TOKEN},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=45) as response:
        if response.status < 200 or response.status >= 300:
            raise RuntimeError(f"Checkpoint upload returned HTTP {response.status}")


def load_training_checkpoint(model: Policy) -> int:
    """Resume the most recent practice weights without changing the approved policy."""
    if GITHUB_TRAIN:
        target = checkpoint_file()
        if not target.exists():
            return 0
        try:
            saved = torch.load(target, map_location=DEVICE, weights_only=True)
            model.load_state_dict(saved["weights"], strict=True)
            return max(0, int(saved.get("iteration", 0)))
        except Exception as exc:
            update_status(message=f"Saved GitHub checkpoint was incompatible; restarting from approved policy: {exc}")
            return 0
    try:
        request = urllib.request.Request(BOT_API + "/api/training/checkpoint", headers={"User-Agent": "ERV-simulator"})
        with urllib.request.urlopen(request, timeout=15) as response:
            saved = json.loads(response.read().decode("utf-8")).get("checkpoint")
        if not isinstance(saved, dict) or not isinstance(saved.get("weights"), dict):
            return 0
        current = model.state_dict()
        restored = {}
        for key, target in current.items():
            raw = saved["weights"].get(key)
            if raw is None:
                return 0
            tensor = torch.as_tensor(raw, dtype=target.dtype)
            if tensor.shape != target.shape:
                return 0
            restored[key] = tensor
        model.load_state_dict(restored, strict=True)
        return max(0, int(saved.get("iteration", 0)))
    except Exception as exc:
        update_status(message=f"No resumable practice checkpoint found: {exc}")
        return 0


def clear_training_checkpoint() -> None:
    if GITHUB_TRAIN:
        target = checkpoint_file()
        if target.exists():
            target.unlink()
        worktree = os.getenv("ERV_CHECKPOINT_WORKTREE")
        if worktree:
            subprocess.run(["git", "-C", worktree, "fetch", "origin", "refs/heads/erv-training-checkpoints"], check=True)
            subprocess.run(["git", "-C", worktree, "reset", "--hard", "FETCH_HEAD"], check=True)
            branch_file = Path(worktree) / "simulator" / "checkpoints" / "latest.pt"
            if branch_file.exists():
                branch_file.unlink()
                subprocess.run(["git", "-C", worktree, "add", "-A", "simulator/checkpoints/latest.pt"], check=True)
                diff = subprocess.run(["git", "-C", worktree, "diff", "--cached", "--quiet"])
                if diff.returncode == 1:
                    subprocess.run(["git", "-C", worktree, "commit", "-m", "Clear completed ERV training checkpoint"], check=True)
                    subprocess.run(["git", "-C", worktree, "push", "origin", "HEAD:refs/heads/erv-training-checkpoints"], check=True)
        return
    if not PUSH_TOKEN:
        return
    try:
        payload = json.dumps({"clear": True}).encode("utf-8")
        request = urllib.request.Request(
            BOT_API + "/api/training/checkpoint",
            data=payload,
            headers={"Content-Type": "application/json", "x-erv-sim-token": PUSH_TOKEN},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=20) as response:
            response.read()
    except Exception as exc:
        update_status(message=f"Approved policy saved; checkpoint cleanup will retry later: {exc}")


def train_loop() -> None:
    global worker
    training_seed = int(os.getenv("ERV_TRAIN_SEED", str(time.time_ns() % 2_000_000_000)))
    torch.manual_seed(training_seed)
    rng = np.random.default_rng(training_seed)

    # Balanced 1v1–4v4 rotation: no format is left as a minor afterthought.
    formats = [(1, 1)] * 125 + [(2, 2)] * 125 + [(3, 3)] * 125 + [(4, 4)] * 125
    format_focus = {
        1: ["duel-control", "finishing", "interception", "complete-play"],
        2: ["ball-control", "attack-support", "cover-and-intercept", "team-play"],
        3: ["ball-control", "attacking-shape", "defensive-shape", "team-play"],
        4: ["ball-control", "attacking-shape", "defensive-shape", "team-play"],
    }

    skill_tracker.reset_metrics()
    skill_tracker.enabled = True
    seed_env = make_env(N_ENVS, 4, 4)
    seed_obs = seed_env.reset()
    obs_dim = seed_env.obs_dim
    if obs_dim != 42:
        raise RuntimeError(f"Expected 42 shared-nearest features, got {obs_dim}")

    model = Policy(obs_dim).to(DEVICE)
    seeded = load_seed_policy(model)
    # Keep the approved policy as the immutable comparison baseline. In-progress
    # practice is restored separately and can never replace this baseline by itself.
    incumbent_state = copy.deepcopy(model.state_dict())
    resumed_iteration = load_training_checkpoint(model)
    if GITHUB_TRAIN and resumed_iteration == 0 and os.getenv("ERV_PRETRAIN_REPLAY", "1") == "1":
        pretrain_from_replay(model)
    elif GITHUB_TRAIN and resumed_iteration == 0:
        update_status(message="Starting from the approved policy; optional replay pretraining is disabled for this specialist run.")
    opponent = Policy(obs_dim).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    # The loaded incumbent is the baseline. A passing candidate must BEAT it;
    # merely passing the minimum gate is never enough to replace the best weights.
    best_net = 0
    best_state = copy.deepcopy(incumbent_state)
    best_evaluation: dict[str, dict[str, int]] | None = None
    has_evaluated_checkpoint = False
    update_status(message=(
        "Loaded the current saved ERV policy; new weights will not be published until cross-format evaluation passes."
        if seeded else
        "No compatible saved policy was found; training a fresh candidate without replacing the live policy."
    ))

    pool: list[dict[str, torch.Tensor]] = []
    iteration = resumed_iteration
    if resumed_iteration:
        update_status(
            iteration=iteration,
            message=f"Resuming saved practice from iteration {iteration}; approved live policy remains protected.",
        )
    env = seed_env

    while not stop_event.is_set() and (MAX_ITERATIONS <= 0 or iteration < MAX_ITERATIONS):
        iteration += 1
        format_index = ((iteration - 1) // len(FOCUS_STAGES)) % len(formats)
        n_red, n_blue = formats[format_index]
        n_players = n_red + n_blue
        if iteration <= len(FOCUS_STAGES):
            focus_index = (iteration - 1) % len(FOCUS_STAGES)
            weakest_skill = "initial-rotation"
        else:
            focus_index, weakest_skill = skill_tracker.weakest_focus()
        focus_name = format_focus[n_red][focus_index]

        # A fresh match batch per iteration guarantees that the format changes
        # instead of merely changing a label in the dashboard.
        # Rotate only Classic and Futsal throughout the full curriculum.
        stadium = STADIUMS[((iteration - 1) // len(FOCUS_STAGES)) % len(STADIUMS)]
        env = make_env(N_ENVS, n_red, n_blue, stadium=stadium)
        obs = env.reset()
        env.reward_fn.set_level(focus_index)

        teams = env.engine._teams.reshape(-1)
        red_idx = np.flatnonzero(teams == RED)
        blue_idx = np.flatnonzero(teams == BLUE)
        # Alternate the trainable side each iteration so both RED and BLUE
        # supply on-policy PPO samples; the observation encoder is team-relative.
        train_red = (iteration % 2) == 1
        train_idx = red_idx if train_red else blue_idx
        opponent_idx = blue_idx if train_red else red_idx
        train_t = torch.as_tensor(train_idx, dtype=torch.long)
        opponent_t = torch.as_tensor(opponent_idx, dtype=torch.long)
        training_side = "RED" if train_red else "BLUE"
        batch_players = len(train_idx)

        update_status(
            iteration=iteration,
            focus=focus_name,
            format=f"{n_red}v{n_blue}",
            skill_scores=dict(skill_tracker.scores),
            weakest_skill=weakest_skill,
            message=f"{n_red}v{n_blue} self-play · training side: {training_side} · map: {stadium} · focus: {focus_name} · weakest skill: {weakest_skill}",
        )

        opponent.load_state_dict(
            pool[int(rng.integers(len(pool)))] if pool and rng.random() < 0.2
            else {k: v.detach().clone() for k, v in model.state_dict().items()}
        )

        S = {
            "obs": torch.zeros(ROLLOUT, batch_players, obs_dim),
            "bins": torch.zeros(ROLLOUT, batch_players, 3, dtype=torch.long),
            "logp": torch.zeros(ROLLOUT, batch_players),
            "value": torch.zeros(ROLLOUT, batch_players),
            "reward": torch.zeros(ROLLOUT, batch_players),
            "done": torch.zeros(ROLLOUT, batch_players),
        }

        for t in range(ROLLOUT):
            if stop_event.is_set():
                break
            flat = obs.reshape(N_ENVS * n_players, obs_dim)
            tensor_obs = torch.as_tensor(flat, dtype=torch.float32, device=DEVICE)
            with torch.no_grad():
                bins, logp, value = model.act(tensor_obs[train_t])
                opponent_bins = opponent.act(tensor_obs[opponent_t])[0]
            S["obs"][t] = tensor_obs[train_t].cpu()
            S["bins"][t] = bins.cpu()
            S["logp"][t] = logp.cpu()
            S["value"][t] = value.cpu()

            acts = np.zeros((N_ENVS * n_players, 3), dtype=np.int64)
            acts[train_idx] = bins.cpu().numpy()
            acts[opponent_idx] = opponent_bins.cpu().numpy()
            obs, rewards, terminated, truncated = env.step(acts.reshape(N_ENVS, n_players, 3))
            S["reward"][t] = torch.as_tensor(rewards.reshape(-1)[train_idx], dtype=torch.float32)
            dones = np.repeat((terminated | truncated).astype(np.float32), n_players)[train_idx]
            S["done"][t] = torch.as_tensor(dones, dtype=torch.float32)

        if stop_event.is_set():
            break

        with torch.no_grad():
            flat = obs.reshape(N_ENVS * n_players, obs_dim)
            last_value = model(torch.as_tensor(flat, dtype=torch.float32)[train_t])[3].cpu()

        advantages = torch.zeros_like(S["reward"])
        last = torch.zeros(batch_players)
        for t in reversed(range(ROLLOUT)):
            nonterminal = 1.0 - S["done"][t]
            next_value = last_value if t == ROLLOUT - 1 else S["value"][t + 1]
            delta = S["reward"][t] + GAMMA * next_value * nonterminal - S["value"][t]
            last = delta + GAMMA * GAE_LAMBDA * nonterminal * last
            advantages[t] = last
        returns = advantages + S["value"]

        batch_obs = S["obs"].reshape(ROLLOUT * batch_players, obs_dim)
        batch_bins = S["bins"].reshape(ROLLOUT * batch_players, 3)
        old_logp = S["logp"].reshape(-1)
        adv = advantages.reshape(-1)
        target_returns = returns.reshape(-1)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        indices = np.arange(ROLLOUT * batch_players)
        mb = max(1, len(indices) // MINIBATCHES)

        for _ in range(EPOCHS):
            rng.shuffle(indices)
            for batch_start in range(0, len(indices), mb):
                idx = torch.as_tensor(indices[batch_start:batch_start + mb], dtype=torch.long)
                logp, entropy, value = model.evaluate(batch_obs[idx], batch_bins[idx])
                ratio = (logp - old_logp[idx]).exp()
                policy_loss = -torch.minimum(
                    ratio * adv[idx],
                    torch.clamp(ratio, 1 - CLIP, 1 + CLIP) * adv[idx],
                ).mean()
                value_loss = 0.5 * (value - target_returns[idx]).pow(2).mean()
                loss = policy_loss + 0.5 * value_loss - 0.01 * entropy.mean()
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                optimizer.step()

        try:
            save_training_checkpoint(model, iteration)
            checkpoint_message = f"Practice checkpoint saved at iteration {iteration}"
        except Exception as exc:
            checkpoint_message = f"Checkpoint save failed at iteration {iteration}: {exc}"
        update_status(
            iteration=iteration,
            checkpoint_saved=checkpoint_message.startswith("Practice checkpoint saved"),
            message=checkpoint_message,
        )

        if iteration >= 20 and iteration % EVAL_EVERY == 0:
            # Compare against the current best saved weights, never against a
            # weak chase-only opponent or an arbitrarily selected older snapshot.
            incumbent = Policy(obs_dim).to(DEVICE)
            incumbent.load_state_dict(best_state)
            update_status(
                iteration=iteration,
                message=f"Iteration {iteration}: evaluating the candidate against the approved checkpoint across the supported maps and formats.",
            )
            format_results = evaluate(
                model, incumbent,
                n_envs=int(os.getenv("ERV_EVAL_ENVS", "4")),
                decisions=int(os.getenv("ERV_EVAL_DECISIONS", "180")),
            )
            net = sum(item["net"] for item in format_results.values())
            candidate_goals = sum(item["candidate_goals"] for item in format_results.values())
            incumbent_goals = sum(item["opponent_goals"] for item in format_results.values())
            format_floor = min(item["net"] for item in format_results.values())
            gate_passed = evaluation_passes_gate(format_results)
            improves_incumbent = evaluation_rank(format_results) > evaluation_rank(best_evaluation)
            publish_message = "candidate rejected; incumbent policy kept"
            if gate_passed and improves_incumbent:
                best_net = net
                best_state = copy.deepcopy(model.state_dict())
                best_evaluation = format_results
                has_evaluated_checkpoint = True
                best_model = Policy(obs_dim).to(DEVICE)
                best_model.load_state_dict(best_state)
                try:
                    push_policy(export_policy(best_model, seed_env, iteration, best_evaluation))
                    clear_training_checkpoint()
                    publish_message = "candidate passed H2H on Classic/Futsal in 1v1–4v4 and was prepared for deployment"
                except Exception as exc:
                    publish_message = f"candidate passed H2H; upload retry on STOP: {exc}"
            elif gate_passed:
                summary = ", ".join(f"{mode} {result['net']:+d}" for mode, result in format_results.items())
                publish_message = f"passed the minimum gate but did not beat the best checkpoint (total {net:+d}; formats: {summary}); incumbent kept"
            else:
                summary = ", ".join(f"{mode} {result['net']:+d}" for mode, result in format_results.items())
                publish_message = f"rejected by H2H gate (total {net:+d}; formats: {summary})"

            pool.append({k: v.detach().clone() for k, v in model.state_dict().items()})
            if len(pool) > 12:
                pool.pop(0)
            update_status(
                iteration=iteration, best_score=best_net if has_evaluated_checkpoint else None,
                last_score=net, red_goals=candidate_goals, blue_goals=incumbent_goals,
                evaluation_by_format=format_results,
                deployment_gate_passed=gate_passed,
                format=f"{n_red}v{n_blue}", focus=focus_name,
                skill_scores=dict(skill_tracker.scores),
                weakest_skill=weakest_skill,
                message=f"H2H candidate vs saved ERV · total {net:+d} · weakest: {weakest_skill} · {publish_message}",
            )

    # A resumed run may already be at its target iteration. Re-evaluate the
    # saved final checkpoint against the immutable approved policy before deciding
    # whether it is safe to publish; reaching the iteration count alone is not approval.
    if not has_evaluated_checkpoint and iteration > resumed_iteration:
        final_incumbent = Policy(obs_dim).to(DEVICE)
        final_incumbent.load_state_dict(incumbent_state)
        final_results = evaluate(
            model, final_incumbent,
            n_envs=int(os.getenv("ERV_EVAL_ENVS", "4")),
            decisions=int(os.getenv("ERV_EVAL_DECISIONS", "180")),
        )
        final_gate = evaluation_passes_gate(final_results)
        if final_gate and evaluation_rank(final_results) > evaluation_rank(best_evaluation):
            best_state = copy.deepcopy(model.state_dict())
            best_evaluation = final_results
            has_evaluated_checkpoint = True
            net = sum(item["net"] for item in final_results.values())
            update_status(
                iteration=iteration, deployment_gate_passed=True,
                evaluation_by_format=final_results, last_score=net,
                message=f"Resumed final checkpoint passed no-regression H2H gate (total {net:+d}); preparing deployment.",
            )
        else:
            update_status(
                iteration=iteration, deployment_gate_passed=False,
                evaluation_by_format=final_results,
                message="Resumed final checkpoint did not pass the no-regression H2H gate; live policy remains unchanged.",
            )

    # Always publish the best fully evaluated checkpoint on a manual stop.
    if has_evaluated_checkpoint:
        final_model = Policy(obs_dim).to(DEVICE)
        final_model.load_state_dict(best_state)
        try:
            if best_evaluation is None:
                raise RuntimeError("No passing evaluation is attached to the selected checkpoint.")
            push_policy(export_policy(final_model, seed_env, iteration, best_evaluation))
            clear_training_checkpoint()
        except Exception as exc:
            update_status(message=f"Stopped; best evaluated policy upload failed: {exc}")
    else:
        update_status(message="Stopped before a full evaluation; the live saved policy was left unchanged.")
    update_status(
        state="stopped",
        message=status.get("message", "Training stopped. Normal matches remain read-only."),
        iteration=iteration,
        target_iterations=MAX_ITERATIONS or None,
        completed_target=(MAX_ITERATIONS > 0 and iteration >= MAX_ITERATIONS),
    )


@app.get("/health")
def health():
    return {"ok": True, "service": "ERV real-physics simulator", "physics": status["physics"]}


@app.get("/status")
def get_status():
    with state_lock:
        return dict(status)


def check_control(token: str | None) -> None:
    if not CONTROL_TOKEN or token != CONTROL_TOKEN:
        raise HTTPException(status_code=401, detail="Unauthorized")


@app.post("/start")
def start_training(x_erv_control_token: str | None = Header(default=None)):
    global worker
    check_control(x_erv_control_token)
    if worker and worker.is_alive():
        return {"ok": True, "status": "already_running", **get_status()}
    stop_event.clear()
    update_status(state="starting", iteration=0, started_at=time.time(), message="Starting real-physics self-play")
    worker = threading.Thread(target=run_guarded, daemon=True)
    worker.start()
    return {"ok": True, "status": "starting"}


def run_guarded() -> None:
    try:
        update_status(state="running", message="Building rotating 1v1–4v4 HaxBall physics environments")
        train_loop()
    except Exception as exc:
        update_status(state="error", message=f"{type(exc).__name__}: {exc}")


@app.on_event("startup")
def auto_start_training() -> None:
    """Optional one-shot boot trigger for the dedicated simulator service."""
    global worker
    if os.getenv("ERV_AUTO_TRAIN", "0") != "1":
        return
    if worker and worker.is_alive():
        return
    stop_event.clear()
    update_status(
        state="starting", iteration=0, started_at=time.time(),
        message="Auto-starting multi-stadium 1v1-first training",
    )
    worker = threading.Thread(target=run_guarded, daemon=True)
    worker.start()


@app.post("/stop")
def stop_training(x_erv_control_token: str | None = Header(default=None)):
    check_control(x_erv_control_token)
    stop_event.set()
    update_status(message="Stop requested; finishing the current PPO update")
    return {"ok": True, "status": "stopping"}
