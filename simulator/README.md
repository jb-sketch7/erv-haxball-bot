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

- 4v4 self-play with a 42-feature `SharedObs` representation.
- The same observation width is padded for fewer players, so the exported policy is
  structurally compatible with 1v1, 2v2, 3v3 and 4v4.
- PPO training runs in a background thread. `POST /stop` requests a safe stop.
- Only evaluated best policies are uploaded to ERV's Neon policy-artifact table.
- Normal live matches do not write training events or update model weights.

## Run locally

Python 3.12+:

```bash
pip install -r requirements.txt
uvicorn app:app --host 0.0.0.0 --port 8000
```

Set `ERV_BOT_API_URL`, `ERV_SIM_PUSH_TOKEN` and `ERV_SIM_CONTROL_TOKEN`.
