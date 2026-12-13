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
