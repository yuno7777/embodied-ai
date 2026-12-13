# Learning from public navigation demonstrations

Use [native setup](native-training.md) with the ML dependency and a rebuilt extension. The default task is a single key and exit with terrain physics.

```sh
embodied imitate train trail.pt
embodied imitate evaluate trail.pt --count 64
```

Training uses the existing map planner for action labels on seeds 0–511 by default. Each example stores the sensor frame, action mask, directional memory features and selected slot before stepping. Failed episodes are included. The dataset is held in CPU memory. Use fewer worlds on memory-constrained machines. The command saves a weights-only policy artifact with training metadata and epoch losses.

At evaluation, the agent starts each world with empty memory. It updates its map from public observations and confirmed cell crossings. A shared neural network scores the four directions using engineered features including visible hazards, visit counts, momentum, landmark bearing and nearby unexplored areas. A second network scores interactions from key possession. The policy chooses the highest-scoring valid action. It does not call the teacher's route search, see seed IDs or read evaluator snapshots. This is supervised imitation with hand-designed spatial memory.

## Compare with a single frame and initialize RL

```sh
embodied imitate train dqn.pt --kind dqn
embodied imitate evaluate dqn.pt --count 64
embodied train dqn --physics --init-clone dqn.pt --steps 32768 --checkpoint rl.pt
embodied evaluate-native rl.pt --count 64
```

Use `ppo` in both training commands for PPO. These clones use the native 368-value observation and match their respective network shapes. Imitation supervises action logits only. The PPO value head starts untrained and the cloned DQN logits are not calibrated Q-values. Compare validation results before and after fine-tuning. A fresh run resets the optimizer, replay, exploration schedule and counters. DQN copies the initial policy into the target network. Use `--resume rl.pt` for later restarts. The trail policy has a different architecture and cannot initialize these trainers.

## Fixed CPU experiment

Default training used seed 7, 512 training worlds, 47,570 transitions, 12 epochs and batches of 512. Validation used seeds 8000–8063. The separate test used seeds 9000–9999. Run the final comparison only after fixing model settings.

```sh
embodied imitate evaluate trail.pt --partition test --count 1000
embodied imitate evaluate dqn.pt --partition test --count 1000
```

| Policy | Validation escapes | Test escapes |
| --- | ---: | ---: |
| Single-frame DQN architecture before RL | 35/64 | 648/1000 |
| Trail memory policy | 60/64 | 959/1000 |
| Map planner | 61/64 | 980/1000 |

The planner baseline uses the same public observations and seeds through `evaluate-native` with a physics checkpoint. Both learned policies use greedy evaluation. The comparison changes architecture and feature engineering together. It cannot isolate the effect of memory alone. These results cover one training seed and one generator configuration. Multi-key tasks and new generator distributions require separate evaluation.
