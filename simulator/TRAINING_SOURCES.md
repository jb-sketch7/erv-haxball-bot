# External HaxBall learning references used by ERV

ERV uses the following projects as method and implementation references. Their trained
weights are not copied into the live browser bot because their observation/action
representations are incompatible with ERV's 42-feature, three-head controller.

## HaxBall Chameleon
Source: https://github.com/harishkrupo/cs7632-haxball-ai

The repository demonstrates behavioral cloning: parse player inputs from match replays,
build observations around the controlled player, and train a classifier to imitate those
inputs. Its current LGBM example is a 1v1 model with stacked frames and an 18-class
direction/kick action encoding.

ERV applies the compatible idea through `simulator/replay_pretrain.py`: reconstruct
verified HBR2 replay frames with HaxBallGym physics, pair 42-feature SharedObs states
with the recorded movement/kick/RFS actions, and run supervised pretraining before PPO.
The resulting imitation dataset is validated before training. Chameleon's joblib weights
are not loaded directly because the feature count, frame stack, and action classes differ.

## Haxball Bots (jafkc2)
Source: https://github.com/jafkc2/haxball-bots

The repository demonstrates PPO self-play through a Gymnasium environment connected to
Node-HaxBall over WebSockets, parallel agents, action repetition, and checkpoints.

ERV uses the same PPO/self-play training family with its HaxBallGym Rust physics engine,
parallel vectorized environments, a 42-feature shared-nearest observation, and three
categorical action heads (horizontal, vertical, and kick mode including rapid-fire).
The jafkc2 model is not imported directly: its environment has a 24-value observation
and a 10-class discrete action space, so its saved weights cannot control ERV without a
different network and observation adapter.

## ERV training safeguards

- Human replay imitation is followed by balanced PPO, not used as a replacement for it.
- Wall/corner situations are a minority (35%) of randomized resets, not the whole curriculum.
- General control, attack, defense, positioning, passing, spacing, pressure and prediction
  rewards remain active alongside a small wall-technique reward.
- The trained candidate is compared against the approved incumbent in 1v1, 2v2, 3v3 and 4v4
  on Classic and Futsal. A failed evaluation never replaces the live policy.
- RFS and bunny-jump rewards are outcome proxies in the simulator; they do not claim that a
  model has mastered a technique until the evaluation and real-room replay confirm it.
