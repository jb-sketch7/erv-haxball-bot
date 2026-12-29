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
            # Keep most resets in the normal mixed-play distribution. Wall/corner
            # scenarios are a minority drill, never the whole match curriculum.
            if self.rng.random() >= 0.35:
                continue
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
    """Symmetric, outcome-based wall technique rewards for both teams."""
    def reset(self, state):
        self.pending = None

    def get_rewards(self, state, prev, terminated, truncated):
        n, p = state.n_envs, state.n_players
        out = np.zeros((n, p), dtype=np.float32)
        if prev is None or p < 2:
            return out
        d_ball = np.linalg.norm(state.ball_pos[:, None, :] - state.player_pos, axis=-1)
        old_d_ball = np.linalg.norm(prev.ball_pos[:, None, :] - prev.player_pos, axis=-1)
        ball_step = np.linalg.norm(state.ball_pos - prev.ball_pos, axis=-1)
        velocity = np.asarray(state.ball_vel).reshape(n, -1, 2)[:, 0, :]
        old_velocity = np.asarray(prev.ball_vel).reshape(n, -1, 2)[:, 0, :]
        speed_change = np.linalg.norm(velocity - old_velocity, axis=-1)
        hx, hy = 420.0, 187.0
        walls = getattr(state, "walls", None)
        if walls is not None and len(walls):
            points = np.asarray(walls, dtype=np.float64).reshape(-1, 2)
            points = points[np.isfinite(points).all(axis=1)]
            if len(points):
                bounds = np.max(np.abs(points), axis=0)
                hx, hy = max(float(bounds[0]), 1.0), max(float(bounds[1]), 1.0)

        if self.pending is None or self.pending["age"].shape != (n, 2):
            self.pending = {
                "active": np.zeros((n, 2), dtype=bool),
                "age": np.zeros((n, 2), dtype=np.int32),
                "start": np.zeros((n, 2, 2), dtype=np.float32),
            }
        pending = self.pending
        pending["age"][pending["active"]] += 1
        rows = np.arange(n)

        for team_index, team in enumerate((base.RED, base.BLUE)):
            own = np.asarray(state.team) == team
            rival = ~own
            own_now = np.where(own, d_ball, np.inf)
            rival_now = np.where(rival, d_ball, np.inf)
            own_old = np.where(np.asarray(prev.team) == team, old_d_ball, np.inf)
            rival_old = np.where(np.asarray(prev.team) != team, old_d_ball, np.inf)
            carrier = own_now.argmin(axis=1)
            rival_idx = rival_now.argmin(axis=1)
            gap = own_now[rows, carrier]
            rival_gap = rival_now[rows, rival_idx]
            old_gap = own_old[rows, own_old.argmin(axis=1)]
            old_rival_gap = rival_old[rows, rival_old.argmin(axis=1)]

            controlled = (gap >= 8.0) & (gap < 34.0)
            retention = controlled.astype(np.float32) * 0.025
            retention -= ((old_gap < 34.0) & (gap > 52.0)).astype(np.float32) * 0.045
            retention += ((old_gap > 48.0) & (gap < 32.0)).astype(np.float32) * 0.055
            out[rows, carrier] += retention

            near_wall = np.abs(state.ball_pos[:, 1]) > hy * 0.70
            attacked = state.goal_center(attacked=True)
            attack_vec = attacked[rows, carrier] - state.ball_pos
            attack_dir = attack_vec / np.maximum(np.linalg.norm(attack_vec, axis=-1, keepdims=True), 1e-6)
            forward = np.sum(velocity * attack_dir, axis=-1)
            inward = -np.sign(state.ball_pos[:, 1]) * velocity[:, 1]
            escape = controlled & near_wall & (rival_gap < 125.0) & (
                (rival_gap > old_rival_gap + 0.15) | (forward > 0.25) | (inward > 0.25)
            )
            out[rows[escape], carrier[escape]] += (
                0.035 + 0.010 * np.clip(forward[escape], 0.0, 2.0)
                + 0.010 * np.clip(inward[escape], 0.0, 2.0)
            )

            slot = pending["active"][:, team_index]
            release = (old_gap < 33.0) & (gap > 47.0) & (speed_change > 0.55) & (ball_step > 2.0)
            pending["active"][release, team_index] = True
            pending["age"][release, team_index] = 0
            pending["start"][release, team_index] = prev.ball_pos[release]
            travel = np.linalg.norm(state.ball_pos - pending["start"][:, team_index], axis=-1)
            regained = pending["active"][:, team_index] & (gap < 35.0) & (travel > 28.0) & (
                pending["age"][:, team_index] <= 18
            )
            out[rows[regained], carrier[regained]] += 0.10
            lost = pending["active"][:, team_index] & (rival_gap < gap)
            expired = pending["active"][:, team_index] & (pending["age"][:, team_index] > 18)
            pending["active"][regained | lost | expired | terminated | truncated, team_index] = False

            wall_contact = np.abs(state.ball_pos[:, 1]) > hy * 0.88
            rebound = (velocity[:, 1] * old_velocity[:, 1] < -0.05) & (np.abs(old_velocity[:, 1]) > 0.15)
            player = state.player_pos[rows, carrier]
            aligned = (np.abs(player[:, 0] - state.ball_pos[:, 0]) < 22.0) & (
                np.abs(player[:, 1] - state.ball_pos[:, 1]) < 30.0
            )
            bunny_proxy = wall_contact & rebound & aligned & (gap < 38.0)
            out[rows[bunny_proxy], carrier[bunny_proxy]] += 0.07
        return out


# Keep ERV's full adaptive curriculum (control, attack, defence, positioning and
# team play). Add a small wall-technique reward to every stage; wall situations
# are sampled in only 35% of resets so the agent cannot learn to camp corners.
base.FOCUS_STAGES = [
    (name, terms + [(FocusedTechniqueReward(), 0.18)])
    for name, terms in base.FOCUS_STAGES
]
base.ERVTacticalScenarioMutator = WallTechniqueScenarioMutator
base.skill_tracker.enabled = True

# Start from the approved incumbent, then apply replay imitation pretraining
# and PPO. Candidate stays separate until it beats the incumbent in all formats.
base.load_training_checkpoint = lambda model: 0

def save_candidate(policy):
    if policy.get("deployment_gate_passed") is not True or not policy.get("evaluation"):
        raise RuntimeError("Technique candidate did not pass the evaluation gate.")
    target = Path("simulator/artifacts/erv-technique-candidate.json")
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
