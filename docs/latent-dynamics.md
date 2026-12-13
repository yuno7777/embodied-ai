# Forecasts and optional lookahead for the physics GRU

Use the [recurrent setup](recurrent-physics.md) with a trained GRU checkpoint. The frozen policy always takes the real observations. Lookahead runs only in the paired comparison command.

```sh
embodied dynamics train actor.pt model.pt --seed 7
embodied dynamics forecast actor.pt model.pt --count 16 --horizon 4
embodied dynamics compare actor.pt model.pt --count 64 --patience 12
```

The dynamics file records the SHA-256 digest of the actor file. Keep the pair together. A different GRU may represent the same observations with different hidden units. Training uses CPU by default. The optional `--device cuda` runs parameter updates on a GPU. Data collection, forecasting and control evaluation run on CPU.

## What the model learns

The state has 123 values. It combines the frozen GRU's 96 hidden activations with health, energy, hydration, 15 motion features and the nine public action flags. The model also receives a one-hot action. It predicts the next hidden state, physical sensors, crossing direction (including no crossing), action availability, clipped integer reward and probability of termination or truncation. Rewards are clipped to the range −10 through 10 for prediction. Episode totals use the actual reward.

Training mixes greedy decisions and uniformly sampled legal actions. Random action probabilities cycle through 0, 0.1, 0.3 and 0.6 across seeds and layouts. The defaults collect seeds 512–639 across all four configurations. Every sample uses the actual successor, including the terminal observation. The trainer does not access the teacher, world snapshot or future environmental state.

The forecast command starts each prediction from a real state and applies recorded controls to the model's own predictions. A rollout stops at the recorded episode boundary. It never continues into a reset. At each depth, compare crossing accuracy against keeping the current crossing direction or predicting no movement. Compare reward error against predicting the usual −1 step cost. Each depth uses all available starting points with enough real steps left.

## Control experiment

After 12 ticks without visiting a new cell or interacting with a key or door, the optional controller considers each currently legal movement. It follows the frozen policy on predicted states for the remaining horizon, using predicted masks and always allowing wait. Candidate scores combine the starting policy logit, expected movement into less visited cells, predicted reward and a discount for predicted termination. Only the first action is executed. Real crossings update the visit counts. The controller never branches the live simulator. The comparison measures this entire intervention, including the added visit memory.

For the paired CPU benchmark, use the original GRU trained with seed 7 and repeat the following command with dynamics seeds 7, 17 and 27. Keep the same GRU file for every comparison.

```sh
embodied dynamics compare actor.pt model.pt --partition test --offset 256 --count 256 --horizon 4 --patience 12
```

Each run uses seeds 9256–9511, separate from the earlier GRU comparison, with four layouts per seed. The 95% paired bootstrap interval resamples seed numbers 2,000 times, keeping all four layouts together. Repeating the experiment with another dynamics seed reuses the same test worlds.

## Prediction results

Three models trained on the same 60,753 transitions for 16 epochs. These are mean results on validation seeds 8000–8015 across the four layouts.

| Forecast depth | Crossing accuracy | All mask bits correct | Clipped reward MAE | Constant −1 MAE |
| --- | ---: | ---: | ---: | ---: |
| 1 | 98.0% | 83.2% | 0.063 | 0.248 |
| 2 | 88.3% | 67.5% | 0.089 | 0.250 |
| 3 | 83.1% | 58.2% | 0.100 | 0.252 |
| 4 | 80.2% | 51.5% | 0.110 | 0.248 |

## Paired escape results

| Dynamics seed | GRU | Lookahead | Gained | Lost | Difference in percentage points (95% interval) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 7 | 952 | 957 | 13 | 8 | +0.49 (−0.59 to +1.46) |
| 17 | 952 | 954 | 10 | 8 | +0.20 (−0.78 to +1.17) |
| 27 | 952 | 955 | 11 | 8 | +0.29 (−0.68 to +1.27) |

Each row covers the same 1,024 paired worlds. Every interval includes zero. The default remains the greedy GRU. Before changing that default, compare the controller with a visits-only heuristic and evaluate the cost of planning on fresh worlds. The four-step drop in action availability accuracy also warrants testing multi-step training.

## Multi-step training and adaptive search

```sh
embodied dynamics train actor.pt multi.pt --seed 7 --horizon 4
embodied dynamics forecast actor.pt multi.pt --count 16 --horizon 4
embodied dynamics compare actor.pt multi.pt --partition test --offset 512 --count 256 --min-confidence 0.8
```

Training defaults to one step. With a higher cap (up to eight), epoch one uses a single step and each epoch adds one step until the cap. Each update starts from real states, replays recorded actions on predicted states and drops trajectories immediately after scoring their terminal target. Discrete crossings and action masks use hard predictions with straight-through gradients. Multi-step training holds the transition table on the selected device and performs more work per update.

Search defaults to a fixed horizon. A positive minimum confidence stops all candidates before the first step where any candidate's most likely crossing class has probability below the threshold. A rejected first step keeps the GRU action. The per-episode depths histogram counts accepted steps per search, including zero for fallback. These probabilities are uncalibrated and cover crossing direction only. A rejected prediction still costs a model call.

For seed 7, using the same 60,753 transitions and 16 epochs, four-step validation crossing accuracy rose from 80.4% to 87.4%, exact mask accuracy from 49.5% to 58.8%, and clipped reward MAE fell from 0.125 to 0.069. On 256 validation worlds, greedy, fixed and adaptive search respectively produced 233, 231 and 236 escapes. We froze the threshold at 0.8 before testing on seeds 9512–9767.

| Controller | Escapes / 1,024 | Changes to GRU actions | Difference vs GRU in percentage points (95% interval) |
| --- | ---: | ---: | ---: |
| GRU | 960 | 0 | Reference |
| Fixed depth 4 | 951 | 428 | −0.88 (−2.05 to +0.20) |
| Adaptive up to 4 | 959 | 184 | −0.10 (−0.98 to +0.78) |

The adaptive controller fell back immediately in 551 of 2,065 searches. Neither controller demonstrated an improvement over the GRU. These are paired observations from one model seed. Keep both options experimental.

## Batched comparison

Rebuild the native extension with `python bootstrap.py --native --ml`, then use the same actor and dynamics files for both runs.

```sh
embodied dynamics compare actor.pt model-7.pt --count 64 --min-confidence 0.8 --lanes 1
embodied dynamics compare actor.pt model-7.pt --count 64 --min-confidence 0.8 --lanes 32
```

The default single lane retains the scalar reference. With 2–256 lanes the comparison batches the frozen GRU and native environment steps on CPU. Search runs only for stalled worlds, with a separate visit history and depth counts for each episode. Refilled slots start with empty recurrent state and the new episode's own position history. Output remains in seed order. The same options apply to fixed-depth search. Near-ties in floating point scores can change decisions across devices or batch sizes, so check the paired reports for each new checkpoint.

On validation seeds 8000–8063 with all four layouts, the seed 7 GRU and multi-step model produced identical paired reports across three alternating CPU runs. Median comparison time excluding checkpoint loading was 8.06 s at one lane and 1.53 s at 32 lanes (5.25×). The adaptive trace check matched all 22,678 actions and depth histograms covering 554 searches. This measures both controllers together with one Torch thread and six Rayon workers.
