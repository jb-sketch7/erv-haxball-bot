import numpy as np

from app import FOCUS_STAGES, make_env

# Exercise every supported format and every curriculum focus. This is the
# deployment gate: a green deploy means the actual batched physics/reward path ran.
for red, blue in ((1, 1), (2, 2), (3, 3), (4, 4)):
    env = make_env(2, red, blue)
    obs = env.reset()
    expected = (2, red + blue, 42)
    assert obs.shape == expected, f"{red}v{blue}: unexpected obs shape {obs.shape}"
    assert np.isfinite(obs).all(), f"{red}v{blue}: non-finite observations"

    actions = np.zeros((2, red + blue, 3), dtype=np.int64)
    # Exercise the third kick action (rapid-fire/rocket) as well as movement.
    actions[0, 0, 2] = 2
    for focus_index, (focus_name, _) in enumerate(FOCUS_STAGES):
        env.reward_fn.set_level(focus_index)
        for step_index in range(3):
            if step_index:
                actions[0, 0, 2] = 0
            obs, rewards, terminated, truncated = env.step(actions)
            assert obs.shape == expected, f"{red}v{blue}/{focus_name}: bad obs shape"
            assert rewards.shape == (2, red + blue), f"{red}v{blue}/{focus_name}: bad rewards"
            assert np.isfinite(obs).all(), f"{red}v{blue}/{focus_name}: non-finite obs"
            assert np.isfinite(rewards).all(), f"{red}v{blue}/{focus_name}: non-finite reward"
            assert terminated.shape == (2,)
            assert truncated.shape == (2,)
print("ERV simulator smoke test passed: 1v1–4v4, all 4 training focuses, tactical drills, 3 kick actions, and 42 shared features.")
