from __future__ import annotations

import json
import os
import threading
import time
from datetime import datetime, timezone

import numpy as np
import app as base


def _map_bounds(state, default_x=420.0, default_y=187.0):
    walls = getattr(state, "walls", None)
    if walls is not None:
        try:
            points = np.asarray(walls, dtype=np.float64).reshape(-1, 2)
            points = points[np.isfinite(points).all(axis=1)]
            points = points[np.max(np.abs(points), axis=1) < 1500.0]
            if len(points):
                bounds = np.max(np.abs(points), axis=0)
                if bounds[0] > 100 and bounds[1] > 50:
                    return float(bounds[0]), float(bounds[1])
        except Exception:
            pass
    return default_x, default_y


class FourCornerScenarioMutator(base.ERVTacticalScenarioMutator):
    """Deliberately rotates all four corners and both attacking team colours."""

    def sample(self, engine, n: int):
        ball_pos, ball_vel, player_pos, player_vel = super().sample(engine, n)
        teams = np.asarray(engine._teams)
        teams = teams[0] if teams.ndim == 2 else teams
        red = np.flatnonzero(teams == base.RED)
        blue = np.flatnonzero(teams == base.BLUE)
        xh, yh = self._bounds(engine)
        xh, yh = max(xh - self.pad, 12.0), max(yh - self.pad, 12.0)

        for env_i in range(n):
            # Retain ordinary match states too; corner situations are frequent,
            # not the only thing the policy learns.
            if self.rng.random() > 0.58:
                continue

            if not len(red) or not len(blue):
                continue

            attacking = red if self.rng.random() < 0.5 else blue
            defending = blue if attacking is red else red
            attack_sign = 1.0 if attacking is red else -1.0
            side = float(self.rng.choice((-1.0, 1.0)))

            # attack_sign chooses left/right attacking half; side chooses top/bottom.
            ball = np.array([
                attack_sign * (xh - self.rng.uniform(18.0, 55.0)),
                side * (yh - self.rng.uniform(9.0, 28.0)),
            ], dtype=np.float64)
            ball_pos[env_i] = ball
            ball_vel[env_i] = np.array([
                attack_sign * self.rng.uniform(0.05, 0.42),
                -side * self.rng.uniform(0.06, 0.36),
            ])

            # Randomize the carrier and defender every reset.
            carrier = int(self.rng.choice(attacking))
            pressure = int(self.rng.choice(defending))
            player_vel[env_i] = self.rng.uniform(-0.22, 0.22, player_vel[env_i].shape)

            player_pos[env_i, carrier] = ball + np.array([
                -attack_sign * self.rng.uniform(12.0, 25.0),
                -side * self.rng.uniform(2.0, 17.0),
            ])
            player_pos[env_i, pressure] = ball + np.array([
                attack_sign * self.rng.uniform(35.0, 68.0),
                -side * self.rng.uniform(4.0, 32.0),
            ])

            attackers = [int(v) for v in attacking if int(v) != carrier]
            for j, slot in enumerate(attackers):
                offsets = (
                    (-attack_sign * 68.0, -side * 65.0),
                    (attack_sign * 92.0, -side * 48.0),
                    (-attack_sign * 130.0, side * 45.0),
                )
                ox, oy = offsets[min(j, len(offsets) - 1)]
                player_pos[env_i, slot] = ball + np.array([
                    ox + self.rng.uniform(-18.0, 18.0),
                    oy + self.rng.uniform(-15.0, 15.0),
                ])

            defenders = [int(v) for v in defending if int(v) != pressure]
            for j, slot in enumerate(defenders):
                offsets = (
                    (-attack_sign * 105.0, side * 5.0),
                    (-attack_sign * 75.0, -side * 85.0),
                    (-attack_sign * 165.0, side * 80.0),
                )
                ox, oy = offsets[min(j, len(offsets) - 1)]
                player_pos[env_i, slot] = ball + np.array([
                    ox + self.rng.uniform(-20.0, 20.0),
                    oy + self.rng.uniform(-18.0, 18.0),
                ])

        np.clip(player_pos[..., 0], -xh, xh, out=player_pos[..., 0])
        np.clip(player_pos[..., 1], -yh, yh, out=player_pos[..., 1])
        np.clip(ball_pos[..., 0], -xh, xh, out=ball_pos[..., 0])
        np.clip(ball_pos[..., 1], -yh, yh, out=ball_pos[..., 1])
        return ball_pos, ball_vel, player_pos, player_vel


class AntiSlipRecoveryReward:
    """Rewards controlled approach and penalizes drifting away from a slow ball."""

    def reset(self, state):
        pass

    def get_rewards(self, state, prev, terminated, truncated):
        n, p = state.n_envs, state.n_players
        out = np.zeros((n, p), dtype=np.float32)
        if p == 0:
            return out
        rows = np.arange(n)
        speed_cap = max(float(getattr(state, "player_max_speed", 5.0)), 1.0)
        ball_speed = np.linalg.norm(np.asarray(state.ball_vel).reshape(n, -1, 2)[:, 0, :], axis=-1)
        distances = np.linalg.norm(state.ball_pos[:, None, :] - state.player_pos, axis=-1)

        for team in (base.RED, base.BLUE):
            own = state.team == team
            own_dist = np.where(own, distances, np.inf)
            idx = own_dist.argmin(axis=1)
            gap = own_dist[rows, idx]
            direction = (state.ball_pos - state.player_pos[rows, idx]) / np.maximum(gap[:, None], 1e-6)
            velocity = state.player_vel[rows, idx]
            radial = np.sum(velocity * direction, axis=-1)
            tangent = np.linalg.norm(velocity - radial[:, None] * direction, axis=-1)
            desired = np.clip((gap - 15.0) / 62.0, 0.0, 1.0) * speed_cap * 0.64
            radial_error = np.abs(radial - desired) / speed_cap
            tangent_error = tangent / speed_cap
            close = np.clip((78.0 - gap) / 58.0, 0.0, 1.0)
            quality = np.clip(1.0 - 0.55 * radial_error - 0.32 * tangent_error * close, 0.0, 1.0)
            # Only call it a slip when the player moves away while the ball is
            # almost stationary; do not punish a legitimate release or a turn.
            slipping = (gap < 48.0) & (radial < -0.18) & (ball_speed < 0.85) & (np.linalg.norm(velocity, axis=-1) > 0.8)
            out[rows, idx] += (0.022 * quality - 0.028 * slipping.astype(np.float32)).astype(np.float32)
        return out


class FourCornerRfsChainReward:
    """Rewards a controlled corner release, same-player recovery, then another clean chain."""

    def __init__(self):
        self.active = None

    def reset(self, state):
        n = state.n_envs
        self.active = np.zeros((n, 2), dtype=bool)
        self.age = np.zeros((n, 2), dtype=np.int16)
        self.release_pos = np.zeros((n, 2, 2), dtype=np.float32)
        self.release_player = np.full((n, 2), -1, dtype=np.int64)
        self.release_corner = np.full((n, 2), -1, dtype=np.int8)
        self.chain_count = np.zeros((n, 2), dtype=np.int8)
        self.last_corner = np.full((n, 2), -1, dtype=np.int8)

    def get_rewards(self, state, prev, terminated, truncated):
        n, p = state.n_envs, state.n_players
        out = np.zeros((n, p), dtype=np.float32)
        if prev is None or p == 0:
            return out
        if self.active is None or self.active.shape[0] != n:
            self.reset(state)

        rows = np.arange(n)
        xh, yh = _map_bounds(state)
        old_distances = np.linalg.norm(prev.ball_pos[:, None, :] - prev.player_pos, axis=-1)
        new_distances = np.linalg.norm(state.ball_pos[:, None, :] - state.player_pos, axis=-1)
        ball_step = np.linalg.norm(state.ball_pos - prev.ball_pos, axis=-1)
        near_corner = (
            (np.abs(prev.ball_pos[:, 0]) > xh * 0.60)
            & (np.abs(prev.ball_pos[:, 1]) > yh * 0.53)
        )
        corner_code = (
            (prev.ball_pos[:, 0] >= 0).astype(np.int8)
            + 2 * (prev.ball_pos[:, 1] >= 0).astype(np.int8)
        )

        for side_index, team in enumerate((base.RED, base.BLUE)):
            old_near = np.where(prev.team == team, old_distances, np.inf)
            new_near = np.where(state.team == team, new_distances, np.inf)
            old_idx = old_near.argmin(axis=1)
            new_idx = new_near.argmin(axis=1)
            old_gap = old_near[rows, old_idx]
            new_gap = new_near[rows, new_idx]

            self.age[:, side_index] = np.where(
                self.active[:, side_index],
                self.age[:, side_index] + 1,
                0,
            )

            travel = np.linalg.norm(state.ball_pos - self.release_pos[:, side_index, :], axis=-1)
            same_player = new_idx == self.release_player[:, side_index]
            recovered = (
                self.active[:, side_index]
                & (self.age[:, side_index] <= 24)
                & (new_gap < 36.0)
                & (travel > 25.0)
                & same_player
            )

            if np.any(recovered):
                recovered_corner = self.release_corner[recovered, side_index]
                previous_corner = self.last_corner[recovered, side_index]
                previous_chain = self.chain_count[recovered, side_index]
                next_chain = np.where(
                    recovered_corner == previous_corner,
                    np.minimum(previous_chain + 1, 3),
                    1,
                ).astype(np.int8)
                reward = 0.085 + 0.028 * (next_chain.astype(np.float32) - 1.0)
                out[rows[recovered], new_idx[recovered]] += reward
                self.chain_count[recovered, side_index] = next_chain
                self.last_corner[recovered, side_index] = recovered_corner
                self.active[recovered, side_index] = False
                self.age[recovered, side_index] = 0

            opponent_distances = np.where(state.team != team, new_distances, np.inf)
            opponent_gap = opponent_distances.min(axis=1)
            lost = self.active[:, side_index] & (opponent_gap < 34.0) & (opponent_gap < new_gap)
            expired = self.active[:, side_index] & (self.age[:, side_index] > 24)
            failed = lost | expired
            self.active[failed, side_index] = False
            self.chain_count[failed, side_index] = 0
            self.last_corner[failed, side_index] = -1

            released = (
                ~self.active[:, side_index]
                & (old_gap < 35.0)
                & (new_gap > 46.0)
                & (ball_step > 6.0)
                & near_corner
            )
            if np.any(released):
                self.active[released, side_index] = True
                self.age[released, side_index] = 0
                self.release_pos[released, side_index, :] = prev.ball_pos[released]
                self.release_player[released, side_index] = old_idx[released]
                self.release_corner[released, side_index] = corner_code[released]

        return out


class UnmarkedLaneReward:
    """Rewards controlled forward progress through an opponent-light corridor."""

    def reset(self, state):
        pass

    def get_rewards(self, state, prev, terminated, truncated):
        n, p = state.n_envs, state.n_players
        out = np.zeros((n, p), dtype=np.float32)
        if prev is None or p == 0:
            return out

        rows = np.arange(n)
        ball_vel = np.asarray(state.ball_vel).reshape(n, -1, 2)[:, 0, :]
        speed_cap = max(float(getattr(state, "player_max_speed", 5.0)), 1.0)
        distances = np.linalg.norm(state.ball_pos[:, None, :] - state.player_pos, axis=-1)
        old_distances = np.linalg.norm(prev.ball_pos[:, None, :] - prev.player_pos, axis=-1)

        for team in (base.RED, base.BLUE):
            own = state.team == team
            opp = ~own
            own_dist = np.where(own, distances, np.inf)
            idx = own_dist.argmin(axis=1)
            gap = own_dist[rows, idx]

            goal_field = np.asarray(state.goal_center(attacked=True))
            if goal_field.ndim == 3 and goal_field.shape[1] > 1:
                goal = goal_field[rows, idx]
            elif goal_field.ndim == 3:
                goal = goal_field[:, 0, :]
            else:
                goal = goal_field.reshape(n, 2)
            to_goal = goal - state.ball_pos
            goal_gap = np.linalg.norm(to_goal, axis=-1)
            direction = to_goal / np.maximum(goal_gap[:, None], 1e-6)
            forward_speed = np.sum(ball_vel * direction, axis=-1) / speed_cap

            relative = state.player_pos - state.ball_pos[:, None, :]
            along = np.sum(relative * direction[:, None, :], axis=-1)
            lateral = np.abs(
                relative[..., 0] * direction[:, None, 1]
                - relative[..., 1] * direction[:, None, 0]
            )
            blockers = opp & (along > 0.0) & (along < goal_gap[:, None]) & (lateral < 56.0)
            nearest_clearance = np.min(np.where(blockers, lateral, np.inf), axis=1)
            lane_open = np.where(
                np.isfinite(nearest_clearance),
                np.clip((nearest_clearance - 24.0) / 90.0, 0.0, 1.0),
                1.0,
            )
            rival_gap = np.min(np.where(opp, distances, np.inf), axis=1)
            open_space = np.clip((rival_gap - 42.0) / 125.0, 0.0, 1.0)
            old_goal_field = np.asarray(prev.goal_center(attacked=True))
            if old_goal_field.ndim == 3 and old_goal_field.shape[1] > 1:
                old_goal = old_goal_field[rows, idx]
            elif old_goal_field.ndim == 3:
                old_goal = old_goal_field[:, 0, :]
            else:
                old_goal = old_goal_field.reshape(n, 2)
            old_goal_gap = np.linalg.norm(old_goal - prev.ball_pos, axis=-1)
            progress = np.clip((old_goal_gap - goal_gap) / 42.0, -0.15, 0.15)

            controlled = gap < 39.0
            positive_speed = np.clip(forward_speed, 0.0, 1.25)
            reward = (
                0.014 * np.maximum(progress, 0.0) / 0.15
                + 0.010 * lane_open * positive_speed
                + 0.006 * open_space * positive_speed
            )
            out[rows, idx] += (controlled * reward).astype(np.float32)
        return out


class DefensiveCoverReward:
    """Rewards a staggered defender covering the goal-ball corridor behind pressure."""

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
        slots = np.arange(p)[None, :]

        for team in (base.RED, base.BLUE):
            own = state.team == team
            opp = ~own
            opp_gap = np.min(np.where(opp, now, np.inf), axis=1)
            pressure_dist = np.where(own, now, np.inf)
            pressure_idx = pressure_dist.argmin(axis=1)

            own_goal = state.goal_center(attacked=False)
            target = own_goal + 0.56 * (state.ball_pos[:, None, :] - own_goal)
            target_dist = np.linalg.norm(target - state.player_pos, axis=-1)

            old_goal = prev.goal_center(attacked=False)
            old_target = old_goal + 0.56 * (prev.ball_pos[:, None, :] - old_goal)
            old_target_dist = np.linalg.norm(old_target - prev.player_pos, axis=-1)
            improvement = np.clip((old_target_dist - target_dist) / 70.0, -0.5, 0.5)
            cover_quality = np.exp(-target_dist / 125.0)
            cover_players = own & (slots != pressure_idx[:, None])
            danger = np.clip((155.0 - opp_gap) / 100.0, 0.0, 1.0)
            reward = danger[:, None] * (
                0.007 * cover_quality + 0.009 * improvement
            )
            out += (cover_players * reward).astype(np.float32)
        return out


def install_specialist_curriculum() -> None:
    base.ERVTacticalScenarioMutator = FourCornerScenarioMutator
    base.FOCUS_STAGES = [
        ("close-control-and-recovery", [
            (base.skill_tracker, 0.0),
            (base.TeamSpiritReward(base.CombinedReward(
                (base.TouchReward(), 1.0),
                (base.VelocityPlayerToBall(), 0.65),
                (base.BallRetentionReward(), 0.65),
                (base.AlignBallGoal(), 0.25),
            ), selflessness=0.42), 1.0),
            (AntiSlipRecoveryReward(), 0.58),
            (base.MotionControlReward(), 0.42),
            (base.BallPredictionReward(), 0.35),
            (base.DuelTechniqueReward(), 0.32),
            (base.CrowdingPenalty(crowd_dist=95.0), 0.10),
        ]),
        ("four-corner-rfs-chains", [
            (base.skill_tracker, 0.0),
            (base.TeamSpiritReward(base.CombinedReward(
                (base.VelocityBallToGoal(), 1.0),
                (base.GoalReward(), 4.5),
                (base.PowerShotReward(), 0.48),
                (base.BreakawayReward(), 0.32),
            ), selflessness=0.45), 1.0),
            (base.CornerAttackReward(), 0.34),
            (base.ControlledReleaseReward(), 0.28),
            (FourCornerRfsChainReward(), 0.62),
            (base.DuelTechniqueReward(), 0.36),
            (base.BallPredictionReward(), 0.25),
            (base.MotionControlReward(), 0.20),
        ]),
        ("defensive-shape-and-cover", [
            (base.skill_tracker, 0.0),
            (base.TeamSpiritReward(base.CombinedReward(
                (base.VelocityPlayerToBall(), 0.72),
                (base.TouchReward(), 0.52),
                (base.AlignBallGoal(defense=1.0, offense=0.0), 0.92),
                (base.VelocityBallToGoal(attacked=False), -0.72),
                (base.GoalReward(), 4.0),
            ), selflessness=0.62), 1.0),
            (base.PressureReward(), 0.48),
            (DefensiveCoverReward(), 0.62),
            (base.BallPredictionReward(), 0.48),
            (base.CrowdingPenalty(crowd_dist=100.0), 0.16),
            (AntiSlipRecoveryReward(), 0.20),
        ]),
        ("unmarked-space-and-original-angles", [
            (base.skill_tracker, 0.0),
            (base.TeamSpiritReward(base.CombinedReward(
                (base.VelocityBallToGoal(), 1.45),
                (base.LiuDistanceBallToGoal(), 0.62),
                (base.GoalReward(), 5.0),
                (base.PowerShotReward(), 0.38),
                (base.BreakawayReward(), 0.42),
            ), selflessness=0.48), 1.0),
            (UnmarkedLaneReward(), 0.62),
            (base.OffBallSupportReward(), 0.40),
            (base.PassCompletionReward(), 0.50),
            (FourCornerRfsChainReward(), 0.24),
            (base.ControlledReleaseReward(), 0.22),
            (base.BallPredictionReward(), 0.26),
            (base.MotionControlReward(), 0.28),
        ]),
    ]


def _seconds_until_cutoff() -> float:
    raw = os.getenv("ERV_STOP_AT_UTC", "2026-12-29T12:00:00+00:00")
    cutoff = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    if cutoff.tzinfo is None:
        cutoff = cutoff.replace(tzinfo=timezone.utc)
    return (cutoff - datetime.now(timezone.utc)).total_seconds()


def main() -> None:
    if os.getenv("ERV_OVERNIGHT_TRAIN") != "1":
        raise SystemExit("Set ERV_OVERNIGHT_TRAIN=1 to run the bounded overnight curriculum.")
    if base.MAX_ITERATIONS != 0:
        raise SystemExit("Overnight mode requires ERV_MAX_ITERATIONS=0; the timer controls the stop.")

    install_specialist_curriculum()
    segment_limit = int(os.getenv("ERV_SEGMENT_SECONDS", "20400"))
    safety_margin = int(os.getenv("ERV_STOP_MARGIN_SECONDS", "240"))
    seconds = min(float(segment_limit), _seconds_until_cutoff() - safety_margin)
    if seconds < 120:
        raise SystemExit("The 09:00 Argentina deadline has passed or there is not enough time to finish safely.")

    seed = int(time.time_ns() % 2_000_000_000)
    os.environ["ERV_TRAIN_SEED"] = str(seed)
    base.stop_event.clear()
    stop_at = datetime.now(timezone.utc).timestamp() + seconds
    timer = threading.Timer(seconds, base.stop_event.set)
    timer.daemon = True
    timer.start()
    print(json.dumps({
        "event": "overnight_segment_started",
        "seconds": int(seconds),
        "seed": seed,
        "stop_at_utc": datetime.fromtimestamp(stop_at, timezone.utc).isoformat(),
        "deadline_utc": os.getenv("ERV_STOP_AT_UTC"),
        "curriculum": [
            "controlled approach, ball retention, anti-slip and recovery",
            "all four corners, both attacking colours, repeated release-recovery RFS chains",
            "defensive pressure, staggered goal cover and lane protection",
            "open-lane exploitation, changing angles, support and finishing",
            "balanced 1v1, 2v2, 3v3 and 4v4 self-play on Classic and Futsal",
        ],
    }, indent=2))
    try:
        base.train_loop()
    finally:
        timer.cancel()
    print("ERV_OVERNIGHT_RESULT", json.dumps(base.status, sort_keys=True))


if __name__ == "__main__":
    main()
