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

## Forecast calibration

Reproduce the comparison using the same frozen seed 7 actor for all six models. The seed below controls the dynamics initialization. Use the default 16 epochs, 512-row batches and training seeds 512–639.

```sh
for seed in 7 17 27; do
  for steps in 1 4; do
    path="world-$seed-$steps.pt"
    embodied dynamics train actor.pt "$path" --seed "$seed" --horizon "$steps"
    embodied dynamics forecast actor.pt "$path" --count 16 --horizon 4 > "$path.forecast.json"
    embodied dynamics compare actor.pt "$path" --count 128 --offset 320 --lanes 32 --horizon 4 --min-confidence 0.8 > "$path.search.json"
  done
done
```

Forecasts replay identical recorded actions on validation seeds 8000–8015. There were 7,535 one-step starts and 7,343 four-step starts. The reliability report compares the probability of the most likely crossing class against its correctness. Expected calibration error (ECE) is the sample-weighted mean absolute gap across ten equal-width bins, including probability one in the last bin. Coverage counts the share with confidence at least 0.8. It describes individual predictions, while the controller requires all candidate actions to clear the threshold.

Mask ECE pools predicted action availability against observed legality. The mask Brier score averages squared probability error across these same entries. Both exclude terminal successors and the forced wait action. Null indicates an empty subset. Lower values are better for both errors. The existing exact-mask metric continues to include every action and terminal row.

| Seed | Training steps per rollout | Depth 4 accuracy | Mean confidence | ECE | Coverage | Accuracy within coverage | Mask Brier | Mask ECE |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 7 | 1 | 80.40% | 95.48% | .1508 | 90.89% | 83.31% | .0693 | .0555 |
| 7 | 4 | 87.42% | 91.66% | .0426 | 83.47% | 93.88% | .0462 | .0053 |
| 17 | 1 | 79.69% | 95.16% | .1546 | 90.39% | 82.57% | .0660 | .0503 |
| 17 | 4 | 88.33% | 91.67% | .0335 | 83.58% | 94.12% | .0523 | .0135 |
| 27 | 1 | 80.54% | 95.75% | .1537 | 91.62% | 82.91% | .0640 | .0479 |
| 27 | 4 | 88.03% | 90.99% | .0296 | 82.39% | 93.70% | .0464 | .0088 |

Four-step training reduced fourth-step overconfidence for every initialization. The first-step tradeoff went the other way. Accuracy fell from 97.70–98.26% to 97.07–97.45%, and ECE rose from .0013–.0051 to .0191–.0202.

### Does calibration improve adaptive control?

On 512 familiar validation worlds (8320–8447), the frozen greedy actor escaped 481 times. Pair the two search reports by level and seed, then compare their lookahead episodes with `recurrent_physics.paired_summary`. The first number in each pair uses one-step training, the second uses four-step training. Both controllers can search up to four steps.

| Dynamics seed | Escapes | Changes to GRU actions | Changes on 31 greedy failures | Gained / lost vs one-step | Paired escape change, 95% interval (pp) |
| ---: | --- | --- | --- | --- | --- |
| 7 | 483 → 483 | 175 → 116 | 102 → 65 | 3 / 3 | −0.98 to +0.98 |
| 17 | 482 → 482 | 183 → 108 | 96 → 57 | 4 / 4 | −1.17 to +1.17 |
| 27 | 482 → 481 | 215 → 107 | 129 → 70 | 4 / 5 | −1.37 to +0.98 |

Changes count decisions where the search overrode the actor in its current state. The failure subset is defined by the original greedy outcome. The controller intervened less often after four-step training, with no clear escape improvement. Keep the default greedy policy. The shared worlds and repeated actor limit generalization. Check calibration specifically at stalled states before using a different search threshold.

## Forecasts when exploration stalls

```sh
embodied dynamics forecast actor.pt world-7-4.pt --offset 320 --count 64 --horizon 4 --stall-patience 12
```

Repeat for all six checkpoints in the calibration table. With `--stall-patience`, collection follows the greedy actor without exploration noise. It reconstructs public odometry and visits separately for each episode. A start is eligible when the stall count has reached the selected patience and the chosen action is neither open nor pickup. This is the same test as the live search controller. The forecast retains the classification of the starting decision at every depth. Empty groups contain only a zero sample count. Without the flag the original mixed-action forecasts remain available.

Validation seeds 8320–8383 across four layouts produced 22,828 decisions. Of those, 829 met the search condition and 804 had at least four remaining transitions. The other group had 21,256 four-step starts. The table reports fourth-step crossing accuracy and calibration error, and the action-mask Brier score for eligible starts.

| Seed | Training horizon | Eligible accuracy | Other accuracy | Eligible ECE | Other ECE | Eligible mask Brier |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 7 | 1 | 71.8% | 80.3% | .212 | .145 | .068 |
| 7 | 4 | 85.6% | 89.6% | .053 | .045 | .039 |
| 17 | 1 | 70.5% | 79.5% | .229 | .156 | .062 |
| 17 | 4 | 87.8% | 91.4% | .019 | .023 | .035 |
| 27 | 1 | 72.0% | 80.9% | .219 | .152 | .061 |
| 27 | 4 | 88.6% | 91.0% | .012 | .024 | .032 |

The gap between eligible and other starts narrowed with multistep training. Forecasts use recorded actions, so these scores cannot establish how well the model ranks alternative actions. Adjacent starts overlap and the checkpoints share trajectories. Keep search settings unchanged and test candidate rankings against replayed simulator outcomes.

### Replaying the first search decision

```sh
embodied search-replay actor.pt world-7-4.pt --offset 320 --count 64 --patience 12 --confidence 0.8 --horizon 4
```

This validation-only diagnostic selects an action before inspecting any replay outcome. At the first eligible decision, it replays the real prefix for each legal movement and the greedy action, checks that public features and masks match, clones the recurrent state, and follows the greedy policy after one forced choice. Later searches are disabled. A recoverable failure means at least one such alternative escaped. This estimates the opportunity at a single decision, not an upper bound for a controller that replans throughout an episode.

Across 256 familiar validation worlds the first search triggered in 56 episodes, including all 14 greedy failures. Five were recoverable. All six models saw identical candidate outcomes. The greedy branches matched the separate evaluation on all 256 worlds.

| Dynamics seed | Training horizon | Changed | Rescued | Lost | Escapes |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 7 | 1 | 8 | 2 | 1 | 243 |
| 7 | 4 | 10 | 2 | 1 | 243 |
| 17 | 1 | 15 | 2 | 0 | 244 |
| 17 | 4 | 7 | 2 | 1 | 243 |
| 27 | 1 | 12 | 0 | 1 | 241 |
| 27 | 4 | 6 | 0 | 1 | 241 |

Every rescue was on seed 8357 in vault or cycling. All three four-step models rejected the first predicted step on seed 8333 in those two layouts. Some one-step models searched there and still failed. This small set does not support lowering the confidence threshold. Test later triggers and different seeds before tuning the controller.

### Comparing later triggers

```sh
embodied search-replay actor.pt world-7-4.pt --offset 448 --count 128 --triggers 1 2 4 8
```

Triggers count eligible decisions on the original greedy route, starting at one. Each comparison allows only one changed action. A separate simulator replays alternatives, so an earlier result cannot change the observations or recurrent state for a later comparison. A world that never reaches a requested trigger keeps its greedy result. Without the option, the command retains the original first-decision output.

On validation seeds 8448–8575, the greedy actor escaped 483 of 512 worlds. The seed 7 four-step model used patience 12, confidence 0.8 and a four-step search cap.

| Trigger | Reached | Action changed | Recoverable failures | Rescued | Lost | Escapes |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 97 | 11 | 7 | 1 | 2 | 482 |
| 2 | 84 | 9 | 3 | 1 | 0 | 484 |
| 4 | 74 | 13 | 7 | 1 | 1 | 483 |
| 8 | 56 | 15 | 4 | 3 | 1 | 485 |

The second and fourth triggers rescued the same world. Two of the eighth trigger's three rescues came from the same seed across different layouts. This small difference does not justify changing when the live policy searches.

All 2,048 episode records matched four independent replay runs, including every candidate outcome and completion tick. In a separate timing check, load the pair once and call `search_replay.compare` with `count=8, offset=448`. Compare four singleton trigger lists with one combined list. After a combined warmup, alternate order for four pairs with one CPU Torch thread, excluding checkpoint loading. Median elapsed time fell from 3.44 s to 1.21 s (2.85×) on this host. The combined run was faster in all four pairs.

## Grouping simultaneous search decisions

```sh
embodied dynamics compare actor.pt model.pt --count 64 --offset 448 --lanes 32 --patience 4 --min-confidence 0.8 --group-search --device auto
embodied benchmark-recurrent actor.pt --search-model model.pt --count 32 --lanes 16 --repeats 5 --device auto
```

Use the original seed 7 GRU and its one-step seed 7 dynamics checkpoint. Grouping batches legal movement candidates across episodes ready to search on the same tick. The lowest confidence among an episode's candidates controls only that episode's scoring depth. Zero reliable steps preserve the GRU action. Visit counts and positions follow episodes across lane refills. CPU search can stop once all groups are uncertain and uses per-lane search when only one episode is ready.

CPU remains the default. With grouping enabled, auto selects CUDA if available and CPU otherwise. Explicit CUDA requires grouping and an available device. The GRU and dynamics network run on the selected device. On CUDA the model computes the bounded horizon before moving packed directions, rewards, termination probabilities and optional confidence to the CPU. Scoring ignores steps past each cutoff. The simulator, map and novelty scoring stay on the CPU. At most four roots per lane and eight steps contribute predictions. Hardware transfers and unused steps can outweigh batching gains.

The benchmark compares per-lane CPU planning against grouped planning at the same lane count, horizon four, patience four and confidence 0.8. It checks traces, depth histograms, outcomes and intervention counts at warmup and on every alternating repeat. Use `--min-speedup` only on a calibrated host. With 128 validation worlds starting at seed 8000, both arms took 11,424 actions, searched 1,013 times and escaped 118 times. Median throughput on Linux x86-64, Python 3.12.16 and Torch 2.9.1 CPU with one thread rose from 13,043 to 14,939 ticks/s (1.15×). Auto selected CPU. CUDA parity and speed remain unverified.

For a wider check, call `batch_rollout` on each familiar layout with 64 validation seeds starting at offset 448, 32 lanes, horizon four, `device="auto"` and `trace=True`. Toggle `group_search` for each patience and confidence pair (4, 0), (4, 0.8), (12, 0.8). All 768 episode records matched across 70,052 decisions and 5,838 searches. Different matrix sizes or hardware can change borderline decisions. Keep grouping optional and repeat the trace check on each deployment host.
