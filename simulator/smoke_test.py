import numpy as np

from app import make_env

env = make_env(2, 4, 4)
obs = env.reset()
assert obs.shape == (2, 8, 42), f"unexpected observation shape: {obs.shape}"
actions = np.zeros((2, 8, 3), dtype=np.int64)
next_obs, rewards, terminated, truncated = env.step(actions)
assert next_obs.shape == (2, 8, 42)
assert rewards.shape == (2, 8)
assert terminated.shape == (2,)
assert truncated.shape == (2,)
print("ERV simulator smoke test passed: 2 parallel 4v4 matches, 42 shared features.")
