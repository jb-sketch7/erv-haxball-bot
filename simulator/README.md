# ERV real-physics self-play simulator

This service uses the published `haxballgym==1.0.1` package and its native Rust
`haxball_core` engine. It is not a hand-written approximation of HaxBall movement.

## Physics source and verification

- The simulator project documents its Rust core as a port of HaxBall's disc movement,
  collision resolution, curved stadium segments, goal posts, kick mechanics and kick-rate
  handling.
- Its architecture documents replay checks against trajectories captured from the real
  HaxBall engine through node-haxball, plus numerical checks against the NumPy reference.
- The project's fidelity suite reports 1e-9 agreement for its collision primitive tests;
  its real-engine replay suite is the more relevant end-to-end check.
- The simulator is independent and is not affiliated with HaxBall.

Upstream: https://github.com/HaxballGym/HaxballGym
Package: https://pypi.org/project/haxballgym/
Physics core: https://pypi.org/project/haxball-core/

## Training

- Rotates 1v1, 2v2, 3v3 and 4v4, changing the focus each iteration: control,
  attack/finishing, defense/interception and complete team play.
- Uses mixed tactical reset drills: passing/support, dribbling, breakaways, wall rebounds,
  wall self-passes, power shots and defensive recovery. Player IDs are randomized across
  carrier, support and cover starting positions on every drill reset.
- A zero-weight skill monitor measures control, finishing/technique, defense, positioning,
  pass completion and teammate crowding. After an initial sampling cycle, the next focus is
  selected from the weakest measured skill instead of blindly following a fixed rotation.
- The action space includes the third rapid-fire kick action so the policy can practice
  timing it in wall/shot drills.
- The 42-feature `SharedObs` representation is padded for every team size.
- PPO uses the current candidate against a pool of earlier ERV policies; only the trained
  side contributes gradients in each rollout.
- Candidates are evaluated across all four formats before publication. An untested or
  unevaluated candidate never overwrites the saved live policy.
- PPO runs in a background thread. `POST /stop` requests a safe stop.
- Normal live matches do not write training events or update model weights.

The live room controller uses the tactical planner for movement. Its support behavior now
prefers lateral/off-ball lanes over standing directly in front of the carrier, and it has an
explicit reachable incoming-pass reception decision. The PPO artifact remains a separately
evaluated candidate; it is not silently substituted for the live tactical controller.

## Run locally

Python 3.12+:

```bash
pip install -r requirements.txt
uvicorn app:app --host 0.0.0.0 --port 8000
```

Set `ERV_BOT_API_URL`, `ERV_SIM_PUSH_TOKEN` and `ERV_SIM_CONTROL_TOKEN`.
