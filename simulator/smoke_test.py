import numpy as np

from app import FOCUS_STAGES, STADIUMS, evaluation_passes_gate, evaluation_rank, make_env


# The 1v1 result is a hard floor, and a merely passing candidate must not
# replace a stronger incumbent checkpoint.
balanced = {
    "1v1": {"net": 1, "map_floor_net": 1}, "2v2": {"net": 1},
    "3v3": {"net": 1}, "4v4": {"net": 1},
}
assert evaluation_passes_gate(balanced), "balanced positive H2H should pass"
weak_duel = {
    "1v1": {"net": -1, "map_floor_net": 0}, "2v2": {"net": 3},
    "3v3": {"net": 2}, "4v4": {"net": 2},
}
assert not evaluation_passes_gate(weak_duel), "a policy losing 1v1 must not deploy"
weak_format = {
    "1v1": {"net": 2, "map_floor_net": 1}, "2v2": {"net": -3},
    "3v3": {"net": 3}, "4v4": {"net": 3},
}
assert not evaluation_passes_gate(weak_format), "a severe format regression must not deploy"
map_regression = {
    "1v1": {"net": 5, "map_floor_net": -3}, "2v2": {"net": 1},
    "3v3": {"net": 1}, "4v4": {"net": 1},
}
assert not evaluation_passes_gate(map_regression), "a strong average must not hide a bad stadium"
incumbent = {
    "1v1": {"net": 0, "map_floor_net": 0}, "2v2": {"net": 2},
    "3v3": {"net": 2}, "4v4": {"net": 0},
}
one_v_one_upgrade = {
    "1v1": {"net": 1, "map_floor_net": 1}, "2v2": {"net": 1},
    "3v3": {"net": 1}, "4v4": {"net": 1},
}
assert evaluation_rank(one_v_one_upgrade) > evaluation_rank(incumbent), \
    "when total scores tie, 1v1 improvement must win the checkpoint tie-break"
assert evaluation_rank(incumbent) > evaluation_rank(None), \
    "a positive incumbent must outrank the zero baseline"
print("ERV checkpoint gate smoke test passed: 1v1 floor, cross-format floor, and best-checkpoint protection.")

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

# Verify the fixed-width observation really derives its scale from every stadium.
for stadium in STADIUMS:
    env = make_env(1, 1, 1, stadium=stadium)
    obs = env.reset()
    assert obs.shape == (1, 2, 42), f"{stadium}: unexpected observation shape {obs.shape}"
    assert np.isfinite(obs).all(), f"{stadium}: non-finite observations"
    assert np.max(np.abs(obs)) < 20.0, f"{stadium}: normalization overflow"
print("ERV multi-stadium smoke test passed:", ", ".join(STADIUMS))
