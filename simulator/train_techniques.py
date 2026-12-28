from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

import app as base


class WallTechniqueScenarioMutator(base.ERVTacticalScenarioMutator):
    """Bias resets toward wall-side 1v1 technique situations."""
    def sample(self, engine, n: int):
        bp, bv, pp, pv = super().sample(engine, n)
        teams = np.asarray(engine._teams)
        teams = teams[0] if teams.ndim == 2 else teams
        red = np.flatnonzero(teams == base.RED)
        blue = np.flatnonzero(teams == base.BLUE)
        if len(red) == 0 or len(blue) == 0:
            return bp, bv, pp, pv
        xh, yh = self._bounds(engine)
        xh, yh = max(xh - self.pad, 20.0), max(yh - self.pad, 20.0)
        for i in range(n):
            # Rotate upper/lower walls and both attacking directions.
            side = -1.0 if self.rng.random() < 0.5 else 1.0
            attack = -1.0 if self.rng.random() < 0.5 else 1.0
            x = self.rng.uniform(-0.30 * xh, 0.35 * xh)
            y = side * (yh - self.rng.uniform(5.0, 16.0))
            bp[i] = (x, y)
            bv[i] = (self.rng.uniform(-0.8, 0.8), -side * self.rng.uniform(0.0, 1.2))
            carrier = int(self.rng.choice(red))
            defender = int(self.rng.choice(blue))
            pp[i, carrier] = (x - attack * self.rng.uniform(13.0, 24.0), y - side * self.rng.uniform(1.0, 8.0))
            pp[i, defender] = (x + attack * self.rng.uniform(28.0, 58.0), y - side * self.rng.uniform(4.0, 22.0))
            for slot in red:
                if slot != carrier:
                    pp[i, slot] = (x - attack * self.rng.uniform(70.0, 150.0), self.rng.uniform(-0.45 * yh, 0.45 * yh))
            for slot in blue:
                if slot != defender:
                    pp[i, slot] = (x + attack * self.rng.uniform(80.0, 170.0), self.rng.uniform(-0.45 * yh, 0.45 * yh))
        np.clip(pp[..., 0], -xh, xh, out=pp[..., 0])
        np.clip(pp[..., 1], -yh, yh, out=pp[..., 1])
        np.clip(bp[..., 0], -xh, xh, out=bp[..., 0])
        np.clip(bp[..., 1], -yh, yh, out=bp[..., 1])
        return bp, bv, pp, pv


class FocusedTechniqueReward:
    """Reward observable outcomes for corner play, RF-style releases, wall rebounds and retention."""
    def reset(self, state):
        self.pending = None

    def get_rewards(self, state, prev, terminated, truncated):
        n, p = state.n_envs, state.n_players
        out = np.zeros((n, p), dtype=np.float32)
        if prev is None or p < 2:
            return out
        teams = np.asarray(state.team)
        red_mask = teams == base.RED
        blue_mask = teams == base.BLUE
        d_ball = np.linalg.norm(state.ball_pos[:, None, :] - state.player_pos, axis=-1)
        red_dist = np.where(red_mask, d_ball, np.inf)
        blue_dist = np.where(blue_mask, d_ball, np.inf)
        carrier = red_dist.argmin(axis=1)
        rival = blue_dist.argmin(axis=1)
        rows = np.arange(n)
        gap = red_dist[rows, carrier]
        rival_gap = blue_dist[rows, rival]
        old_red = np.linalg.norm(prev.ball_pos[:, None, :] - prev.player_pos, axis=-1)
        old_blue = np.linalg.norm(prev.ball_pos[:, None, :] - prev.player_pos, axis=-1)
        old_red = np.where(prev.team == base.RED, old_red, np.inf)
        old_blue = np.where(prev.team == base.BLUE, old_blue, np.inf)
        old_carrier = old_red.argmin(axis=1)
        old_rival = old_blue.argmin(axis=1)
        old_gap = old_red[rows, old_carrier]
        old_rival_gap = old_blue[rows, old_rival]
        ball_step = np.linalg.norm(state.ball_pos - prev.ball_pos, axis=-1)
        velocity = np.asarray(state.ball_vel).reshape(n, -1, 2)[:, 0, :]
        old_velocity = np.asarray(prev.ball_vel).reshape(n, -1, 2)[:, 0, :]
        speed_change = np.linalg.norm(velocity - old_velocity, axis=-1)

        # 1) Keep the ball close; punish losing control and reward regaining it.
        controlled = (gap >= 8.0) & (gap < 34.0)
        retention = controlled.astype(np.float32) * 0.035
        retention -= ((old_gap < 34.0) & (gap > 52.0)).astype(np.float32) * 0.055
        retention += ((old_gap > 48.0) & (gap < 32.0)).astype(np.float32) * 0.075
        out[rows, carrier] += retention

        # 2) Cornering: exploit the wall while carrying, evade a nearby defender,
        # then progress inward/forward instead of blindly pushing into the wall.
        hx, hy = 420.0, 187.0
        walls = getattr(state, "walls", None)
        if walls is not None and len(walls):
            points = np.asarray(walls, dtype=np.float64).reshape(-1, 2)
            points = points[np.isfinite(points).all(axis=1)]
            if len(points):
                bounds = np.max(np.abs(points), axis=0)
                hx, hy = max(float(bounds[0]), 1.0), max(float(bounds[1]), 1.0)
        near_wall = np.abs(state.ball_pos[:, 1]) > hy * 0.70
        threatened = rival_gap < 125.0
        attacked = state.goal_center(attacked=True)
        attack_vec = attacked[rows, carrier] - state.ball_pos
        attack_dir = attack_vec / np.maximum(np.linalg.norm(attack_vec, axis=-1, keepdims=True), 1e-6)
        forward = np.sum(velocity * attack_dir, axis=-1)
        inward = -np.sign(state.ball_pos[:, 1]) * velocity[:, 1]
        corner_escape = (controlled & near_wall & threatened &
                         ((rival_gap > old_rival_gap + 0.15) | (forward > 0.25) | (inward > 0.25)))
        out[rows[corner_escape], carrier[corner_escape]] += (
            0.045 + 0.012 * np.clip(forward[corner_escape], 0.0, 2.0)
            + 0.012 * np.clip(inward[corner_escape], 0.0, 2.0)
        )

        # 3) RF-style controlled release: a sharp ball acceleration away from the
        # carrier followed by same-team recovery. This scores successful sequences,
        # not raw kick-button spam.
        if self.pending is None or len(self.pending["age"]) != n:
            self.pending = {
                "active": np.zeros(n, dtype=bool),
                "age": np.zeros(n, dtype=np.int32),
                "start": np.zeros((n, 2), dtype=np.float32),
                "player": np.zeros(n, dtype=np.int64),
            }
        pending = self.pending
        pending["age"][pending["active"]] += 1
        release = (old_gap < 33.0) & (gap > 47.0) & (speed_change > 0.55) & (ball_step > 2.0)
        pending["active"][release] = True
        pending["age"][release] = 0
        pending["start"][release] = prev.ball_pos[release]
        pending["player"][release] = old_carrier[release]
        travel = np.linalg.norm(state.ball_pos - pending["start"], axis=-1)
        regained = pending["active"] & (gap < 35.0) & (travel > 28.0) & (pending["age"] <= 18)
        if np.any(regained):
            out[rows[regained], carrier[regained]] += 0.12
            pending["active"][regained] = False
        lost = pending["active"] & (rival_gap < gap)
        expired = pending["active"] & (pending["age"] > 18)
        pending["active"][lost | expired | terminated | truncated] = False

        # 4) Bunny-jump proxy: close player/ball alignment at the wall and a
        # wall-induced vertical velocity reversal, followed by controlled recovery.
        wall_contact = np.abs(state.ball_pos[:, 1]) > hy * 0.88
        rebound = (velocity[:, 1] * old_velocity[:, 1] < -0.05) & (np.abs(old_velocity[:, 1]) > 0.15)
        player = state.player_pos[rows, carrier]
        above_ball_proxy = (np.abs(player[:, 0] - state.ball_pos[:, 0]) < 22.0) & (
            np.abs(player[:, 1] - state.ball_pos[:, 1]) < 30.0)
        wall_technique = wall_contact & rebound & above_ball_proxy & (gap < 38.0)
        out[rows[wall_technique], carrier[wall_technique]] += 0.10
        return out


# One and only one reward stage: no general attack, passing, defence or team-play curriculum.
base.FOCUS_STAGES = [
    ("wall-techniques", [
        (base.skill_tracker, 0.0),
        (FocusedTechniqueReward(), 1.0),
    ])
]
base.ERVTacticalScenarioMutator = WallTechniqueScenarioMutator
base.skill_tracker.enabled = False
base.skill_tracker.weakest_focus = lambda: (0, 'focused-wall-techniques')

# Always start from the currently approved policy; do not resume a general-play checkpoint.
base.load_training_checkpoint = lambda model: 0
base.pretrain_from_replay = lambda model: None
base.clear_training_checkpoint = lambda: None

# Keep any passing technique candidate separate from the live website policy.
def save_candidate(policy):
    if policy.get("deployment_gate_passed") is not True or not policy.get("evaluation"):
        raise RuntimeError("Technique candidate did not pass the evaluation gate.")
    target = Path("artifacts/erv-technique-candidate.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(policy, separators=(",", ":")))
    base.update_status(message=f"Technique candidate saved separately: {target}")

base.push_policy = save_candidate

if __name__ == "__main__":
    if os.getenv("ERV_MAX_ITERATIONS") != "500":
        raise SystemExit("This workflow must run exactly 500 iterations.")
    base.train_loop()
    if base.status.get("iteration") != 500:
        raise SystemExit(f"Training stopped at {base.status.get('iteration')}, expected 500")
    print("ERV_TECHNIQUE_TRAINING_RESULT", json.dumps(base.status))
