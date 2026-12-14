# Survival and resource sensitivity

Rebuild the native extension with `python bootstrap.py --native --ml`. Activate the environment and use a frozen [physics GRU](recurrent-physics.md). The command compares the standard simulator with a controlled change to the hydration budget.

```sh
embodied survival actor.pt --offset 64 --count 256 --refill 50
embodied survival actor.pt --offset 64 --count 256 --refill 99 --holdout
```

Run both doses with and without `--holdout` to reproduce the seed 7 comparisons below. Each pair uses the same layout and validation seed. Immediately after the policy selects action 100, the experimental lane adds the chosen number of hydration units, capped at 100, then runs the usual step. The normal drain, damage, motion, time limits and rewards remain in effect. A reset or trace replay applies the intervention on the same tick. All standard training and evaluation commands retain the original budget.

The report rejects different action prefixes through decision 100. Later observations and actions can differ because the policy sees its resources. This measures the effect of a simulator change with fixed weights. It cannot predict how well a policy would locate or use water on its own. The restricted policy has no item-use action.

## Reading the report

- Each episode includes terminal resources, outcome, truncation, ticks of confirmed pickups and door openings, and the number of dehydration damage events. Event information is read only after termination.
- Movement counters use public sensors at decision time and therefore exclude the final transition. Idle ticks have no crossing or open/pickup attempt. A loop is three consecutive repetitions of a two-, four- or six-cell sequence between interaction attempts. Counting restarts after detection. This narrow definition misses longer detours.
- Paired intervals resample 256 seed blocks 2,000 times with all layouts in each block. Each training seed reuses the evaluation worlds. Outcomes are conditional on that checkpoint.

## CPU measurements

Validation seeds 8064–8319, 32 lanes, uniform training. Familiar rows cover four layouts. Larger rows cover the [two held-out families](spatial-evaluation.md). The last two columns count outcomes in the modified simulator.

| Training seed | Layouts | Units | Standard escapes | With refill | Deaths | Timeouts |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 7 | Familiar | 50 | 956 / 1,024 | 976 | 41 | 7 |
| 7 | Familiar | 99 | 956 / 1,024 | 984 | 15 | 25 |
| 7 | Larger | 50 | 84 / 512 | 307 | 205 | 0 |
| 7 | Larger | 99 | 84 / 512 | 448 | 64 | 0 |
| 17 | Larger | 99 | 31 / 512 | 394 | 118 | 0 |
| 27 | Larger | 99 | 32 / 512 | 343 | 169 | 0 |

On larger layouts the seed 7 change with 99 units was +71.09 percentage points (95% interval +66.99 to +75.20). The original 428 deaths included 213 with two pickups and two doors open, and 182 with three pickups and two doors open. Only one of the 512 original episodes met the short-loop criterion. The median second opening among agents that reached it happened at tick 83 for deaths and 61.5 for escapes. This association motivates testing earlier navigation decisions under the unchanged budget.

## Collecting water under normal resource rules

```sh
embodied survival actor.pt --water --offset 640 --count 256
embodied survival actor.pt --water --offset 640 --count 256 --holdout
```

The optional controller picks up the public water flask when the policy reaches its cell. It drinks once hydration is at most 80. It does not route toward water. Both actions use normal time, inventory and motion rules. Drinking restores 20 units before the normal tick drain. The simulator rejects combining this experiment with a free refill.

Only the optional controller sees the extra availability bit in slot 8. The frozen GRU sees the original mask and receives the executed previous action including slot 8. The intervention can affect subsequent decisions through inventory, motion and recurrent state. The paired check requires matching actions before the first intervention. The output separates water actions, confirmed flask pickups and drinks from key pickups. Each lane starts with fresh intervention state.

The following validation results use seeds 8640–8895, 32 lanes, and uniform GRUs trained with seeds 7, 17 and 27. These worlds are separate from the refill comparison. Gained and lost count paired escape changes. The interval is for the change in escape percentage points relative to the original restricted GRU.

| Seed | Family | Baseline | Water | Drank | Gained | Lost | 95% interval |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 7 | Familiar | 928 / 1,024 | 951 | 874 | 35 | 12 | +0.88 to +3.71 |
| 17 | Familiar | 928 / 1,024 | 945 | 908 | 31 | 14 | +0.20 to +3.03 |
| 27 | Familiar | 915 / 1,024 | 928 | 906 | 33 | 20 | −0.29 to +2.83 |
| 7 | Larger | 77 / 512 | 137 | 379 | 70 | 10 | +8.20 to +15.43 |
| 17 | Larger | 29 / 512 | 71 | 361 | 47 | 5 | +5.47 to +11.14 |
| 27 | Larger | 35 / 512 | 74 | 359 | 41 | 2 | +5.08 to +10.16 |

This tests a hand-written controller with an expanded action interface. The policy weights are unchanged. Gains are consistent on larger layouts, but each seed also loses some previously successful episodes. Keep water optional for comparable benchmarks.

## Does drink timing matter?

Repeat the larger-layout comparison above with the same three actors. The pickup-only control spends the pickup tick and carries the flask. It isolates the additional effect of drinking, including its tick cost and subsequent changes in policy state. A threshold of zero waits for depletion. Thresholds above 80 could waste part of the refill and are excluded.

```sh
embodied survival actor.pt --water --holdout --offset 640 --count 256 --pickup-only
for h in 0 20 50 80; do
  embodied survival actor.pt --water --holdout --offset 640 --count 256 --drink-at "$h" > "water-$h.json"
done
```

Escapes per 512 matched worlds on validation seeds 8640–8895 follow. The final columns compare zero against 80, counting changes in both directions.

| Training seed | No water | Pickup only | At 0 | At 20 | At 50 | At 80 | Gained | Lost | 95% interval (pp) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 7 | 77 | 74 | 138 | 132 | 138 | 137 | 15 | 14 | −1.76 to +2.15 |
| 17 | 29 | 30 | 72 | 71 | 73 | 71 | 10 | 9 | −1.37 to +1.76 |
| 27 | 35 | 40 | 75 | 73 | 71 | 74 | 11 | 10 | −1.56 to +2.15 |

Pair reports by level and seed, checking baseline equality. For each pair pass the two extended rows to `recurrent_physics.paired_summary` with the 80 arm first. All nine paired 95% intervals comparing lower thresholds with 80 include zero. Drinking at 80 added 63, 41 and 34 escapes over pickup alone. Keep 80 for the optional controller. The repeated worlds make these exploratory comparisons.

Of the 17 baseline escapes lost with water at 80 across larger layouts, 14 ended in death with two doors open and three with three open. On familiar layouts, 45 of 46 losses were deaths and one was a timeout. A timing change alone has little support. Next, compare routes before and after pickup to identify where the agent loses progress.

## Short detours toward visible water

```sh
embodied survival actor.pt --water --detour --offset 640 --count 256 --holdout
embodied survival actor.pt --water --detour --offset 640 --count 256
```

With `--detour`, the baseline collects water on its existing path. The extended arm may redirect movement toward a flask on a visible adjacent cell up to three times per episode. Both arms use the selected drinking rule. The controller checks the movement mask and the public item's ID, preserves key and door interactions and stops redirecting after the first water action. It uses no generator coordinates. The cap limits direct overrides, not the time to return to a route.

Each extended row lists one-based `detour_ticks`. Before the first override, both arms must have identical action traces. Without any override, the entire trace must agree. On validation seeds 8640–8895 the results for the default threshold of 80 were as follows. Redirected counts episodes with at least one changed movement decision. Intervals describe the paired change in escape percentage points.

| Seed | Layouts | On path | With detour | Redirected | Gained | Lost | 95% interval |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 7 | Larger | 137 / 512 | 145 | 84 | 13 | 5 | +0.20 to +3.12 |
| 17 | Larger | 71 / 512 | 79 | 121 | 11 | 3 | +0.20 to +2.93 |
| 27 | Larger | 74 / 512 | 82 | 94 | 9 | 1 | +0.39 to +2.93 |
| 7 | Familiar | 951 / 1,024 | 944 | 154 | 2 | 9 | −1.37 to −0.10 |
| 17 | Familiar | 945 / 1,024 | 932 | 238 | 6 | 19 | −2.34 to −0.20 |
| 27 | Familiar | 928 / 1,024 | 916 | 217 | 7 | 19 | −2.44 to 0.00 |

Each training seed gained eight escapes on larger layouts. The familiar layouts lost seven to thirteen escapes per seed. These are repeated validation worlds. Keep detours experimental and test whether the time remaining and confirmed door progress can predict when a detour is worthwhile.

Grouping by the number of confirmed openings before the first redirection exposed a risk. After two openings, larger worlds gained 13 escapes and lost zero across the three actors, while familiar worlds gained two and lost 17. This grouping uses the original comparisons and does not simulate a policy that delays its first redirect. Door count alone may miss differences in path length. Use public crossings and hydration to estimate remaining travel cost, then validate prospectively.

## Visible key priority

```sh
embodied survival actor.pt --keys --offset 640 --count 256 --holdout
embodied survival actor.pt --keys --water --offset 640 --count 256 --holdout
```

Omit `--holdout` for familiar layouts. Repeat with the uniform actors from [matched curriculum training](recurrent-curriculum.md), seeds 7, 17 and 27. Both arms run on the same validation worlds (8640–8895). The optional controller uses up to 12 action changes to pick up keys underfoot or move toward adjacent visible keys. It checks the legal movement mask and public item ID and preserves open, pickup and drink actions. It does not see hidden keys or change the training data. With `--water`, both arms collect water on their path. No arm receives free resources.

The first pair of columns after the layout describes the training seed and whether both arms use water. Changes are paired escape counts and intervals are in percentage points.

| Layout | Seed | Water | Baseline | Keys | Gained | Lost | 95% interval |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| Larger | 7 | Off | 77/512 | 111 | 37 | 3 | +4.30 to +9.18 |
| Larger | 17 | Off | 29/512 | 50 | 23 | 2 | +2.15 to +6.06 |
| Larger | 27 | Off | 35/512 | 48 | 15 | 2 | +1.17 to +4.10 |
| Larger | 7 | On | 137/512 | 182 | 50 | 5 | +5.86 to +11.91 |
| Larger | 17 | On | 71/512 | 110 | 48 | 9 | +4.69 to +10.55 |
| Larger | 27 | On | 74/512 | 98 | 31 | 7 | +2.54 to +7.03 |
| Familiar | 7 | Off | 928/1024 | 979 | 54 | 3 | +3.42 to +6.64 |
| Familiar | 17 | Off | 928/1024 | 959 | 39 | 8 | +1.56 to +4.59 |
| Familiar | 27 | Off | 915/1024 | 945 | 37 | 7 | +1.56 to +4.30 |
| Familiar | 7 | On | 951/1024 | 993 | 46 | 4 | +2.64 to +5.76 |
| Familiar | 17 | On | 945/1024 | 982 | 43 | 6 | +2.05 to +5.18 |
| Familiar | 27 | On | 928/1024 | 971 | 44 | 1 | +2.83 to +5.66 |

On larger worlds without water, the second door opened in 487→508, 465→504 and 443→485 episodes respectively. Among episodes reaching it in both arms, 98/487, 126/464 and 109/436 got there earlier, while 23, 40 and 37 got there later. The median paired change was zero in all three comparisons. The first pickup was earlier in 94, 151 and 161 matched episodes and later in none. The report counts confirmed events, excludes flask pickups and excludes unmatched milestones from timing comparisons.

Keep the controller optional. These validation layouts have been used repeatedly and the intervention sometimes loses a previously successful episode. Separate the effect of stepping toward a key from picking it up before testing a frozen controller.

### Movement versus pickup

Repeat the six no-water comparisons with two restrictions on `toward_key`. For pickup only, return the original slot whenever `x[rp.DIM + 7]` is zero. For movement only, return it whenever the same mask entry is nonzero. Keep the 12-change cap and interactions unchanged. On validation seeds 8640–8895, pickup alone made zero changes in 4,608 actor-world pairs. Movement alone reproduced all reported episode outcomes, ticks and confirmed milestones of the combined controller. These actors already collected keys underfoot. This finding need not hold for other checkpoints.

## Survival performance checks

```sh
embodied benchmark-recurrent uniform-7.pt --survival keys-water --count 32 --lanes 16 --device auto --repeats 5 --min-speedup 1.5
```

Select `standard`, `keys`, `water`, `keys-water` or `detour`. Each mode runs the chosen controller on both larger validation layouts beginning at seed 8000, without a free refill. The reference runs the same controller on one CPU lane. The benchmark checks full action traces and episode metrics before timing and on every repeat, alternating order. A difference causes a nonzero exit. Use a throughput threshold only on a stable runner. Stage profiling remains separate. Auto selected CPU here. CUDA inference still needs validation on hardware.

With the uniform seed 7 actor, release extension, Linux, Python 3.12 and one PyTorch 2.9.1 CPU thread, the command above measured 4,445 vs 19,688 ticks/s (4.43×). The arms matched on all 10,159 decisions and 22 escapes across 64 worlds. This measures batching.

### Cost of survival tracking

The public controller now records its own previous executed action per episode and avoids slicing two unused tensors per decision. To isolate that change, compare `survival.run_arm` from c381fd4 with the current implementation using the same actor and extension. For each row pass `actor, "wide", 128, 640, 32, 0` followed by the options below. Warm both once, alternate order for ten pairs and verify exact equality of all returned rows after every call. These runs used CPU affinity 0–3, six Rayon workers and one Torch thread. Times include simulation, inference and tracking. They exclude loading the checkpoint.

| Options | Decisions | Previous median (ms) | New median (ms) | Faster pairs |
| --- | ---: | ---: | ---: | ---: |
| Defaults | 18,841 | 675 | 600 | 10/10 |
| water=True, keys=True | 20,033 | 777 | 652 | 9/10 |
| water=True, detour=True | 20,480 | 722 | 658 | 8/10 |

All decisions, resource readings and confirmed events matched. These local timings vary with host load.

## Timing the first key redirect

In the six no-water [key comparisons](#visible-key-priority), compare the first entry of `key_changes` with the first `opens` tick. Of the previously successful worlds lost with priority, 6/7 larger and 17/18 familiar had their first redirect before opening a door. So did 48/75 larger and 67/130 familiar gains.

To repeat the delayed ablation, set an episode flag in `Progress.observe` when the previous executed slot is 6. Until that flag is set, return the original slot from `toward_key`. Keep all other settings and seeds unchanged. Counts below are escapes.

| Actor | Layouts | Baseline | Immediate | Delayed | Delayed gains / losses vs baseline |
| ---: | --- | ---: | ---: | ---: | ---: |
| 7 | Larger | 77 | 111 | 90 | 14 / 1 |
| 7 | Familiar | 928 | 979 | 962 | 35 / 1 |
| 17 | Larger | 29 | 50 | 44 | 15 / 0 |
| 17 | Familiar | 928 | 959 | 949 | 21 / 0 |
| 27 | Larger | 35 | 48 | 40 | 5 / 0 |
| 27 | Familiar | 915 | 945 | 938 | 24 / 1 |

Across 4,608 actor and world pairs, delaying lost only three previous successes versus 25 for immediate priority. It also reduced total escapes from 3,092 to 3,023. Retain immediate priority as an option. These paired runs reuse the same validation worlds across actors.

## Direction of the first key redirect

Repeat the [visible key comparisons](#visible-key-priority) with and without water. Sum the `redirects` entries across the three training seeds and both layout groups for each water setting. Each changed episode contributes once. The report compares the first movement override to the proposed action. A reversal points opposite the proposal and a turn is perpendicular. A start replaces a nonmovement proposal. Momentum is the sign of public velocity projected onto the new direction. Zero can include sideways motion. Pickup overrides have no direction. Unchanged episodes have a null `first_redirect`.

Each cell gives redirected episodes / escapes gained / escapes lost relative to the paired baseline. There were no first overrides against momentum, starts or pickups in these runs. All 9,216 episode pairs matched the previous reports after removing the new metadata.

| Before first open | Change | Momentum | No water | Water |
| --- | --- | --- | ---: | ---: |
| Yes | Reverse | Zero | 121 / 21 / 9 | 123 / 21 / 8 |
| Yes | Turn | Zero | 755 / 88 / 14 | 765 / 117 / 20 |
| Yes | Turn | With | 116 / 6 / 0 | 104 / 5 / 1 |
| No | Reverse | Zero | 96 / 17 / 0 | 100 / 27 / 1 |
| No | Turn | Zero | 438 / 61 / 2 | 466 / 84 / 2 |
| No | Turn | With | 96 / 12 / 0 | 84 / 8 / 0 |

Early reversals account for nine of 25 no-water losses, but also 21 gains. The first action alone cannot explain later outcomes. To test suppression, repeat the delayed ablation above, skipping only movement overrides opposite the proposed movement before the first open. Do not charge skipped proposals against the override budget. Larger escape counts for actors 7, 17 and 27 were 109, 48 and 45. Familiar counts were 975, 959 and 945. Relative to immediate priority this recovered eight escapes and lost 19, leaving 3,081 escapes. Keep the current option unchanged.

## Delaying water detours

Repeat the [detour comparisons](#short-detours-toward-visible-water) with `--offset 896 --count 104` on seeds 8896–8999. For the gated variant increment an episode counter for every previous executed slot 6 in `Progress.observe`. In `toward_water` return the original action until this counter reaches two and `round(float(x[2]) * 100) <= 50`. Keep on-path collection and drinking enabled throughout. Check that the second opening precedes every gated detour and that episodes without gated detours match on-path collection.

| Actor | Layouts | On path | Unrestricted | Gated | Gated redirects | Gated gains / losses vs on path |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 7 | Larger | 61 | 64 | 62 | 13 | 1 / 0 |
| 17 | Larger | 27 | 34 | 28 | 13 | 1 / 0 |
| 27 | Larger | 27 | 30 | 27 | 10 | 0 / 0 |
| 7 | Familiar | 393 | 392 | 391 | 14 | 0 / 2 |
| 17 | Familiar | 386 | 381 | 385 | 18 | 0 / 1 |
| 27 | Familiar | 382 | 375 | 381 | 14 | 0 / 1 |

Unrestricted detours gained 13 net escapes on larger layouts and lost 13 on familiar layouts. The gate reduced these changes to +2 and −4. Only six paired outcomes changed with gating and the actors share validation seeds. Keep both detour rules experimental.

## Where water detours lose time

Use the unrestricted [detour commands](#short-detours-toward-visible-water) at offsets 640 and 896 with counts 256 and 104 respectively. The `detour_outcomes` section includes only episodes with a changed action. For each layout group and offset, concatenate the three actors' `pairs` lists and pass them to `embodied_ai.survival.detour_summary` to reproduce the pooled counts and medians.

Delays start at the first redirected movement. Each pickup or drink contributes only its first subsequent confirmed event. The next door is the first opening after redirect, matched by ordinal to the on-path arm. Both arms must agree on all earlier openings. Timing deltas subtract the on-path tick from the detour tick and require both arms to reach that milestone. A missing median is null. Escape gains and losses include unmatched outcomes.

| Seeds | Layouts | Redirects | Pickups | Drinks | Next door on path / detour | Matched doors / median delta | Matched escapes / median delta |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8640–8895 | Larger | 299 | 296 | 296 | 207 / 228 | 206 / +4.5 | 19 / +2 |
| 8640–8895 | Familiar | 609 | 609 | 608 | 567 / 535 | 524 / +2 | 520 / +1 |
| 8896–8999 | Larger | 125 | 125 | 123 | 93 / 97 | 93 / +3 | 14 / −5.5 |
| 8896–8999 | Familiar | 253 | 253 | 253 | 246 / 237 | 234 / +3 | 224 / +1 |

All four groups had a median delay of two ticks to pickup and three to drinking. Collection failures were rare. Despite similar pickup times, familiar worlds reached fewer subsequent doors with detours in both seed ranges. The small number of paired larger escapes limits conclusions about speed. Check where the route first diverges after drinking before attributing the losses to travel time alone.

## Routes from key pickup to door opening

```sh
embodied survival uniform-7.pt --audit-routes --keys --holdout --offset 640 --count 256
embodied survival uniform-7.pt --audit-routes --keys --water --holdout --offset 640 --count 256
```

Repeat with training seeds 17 and 27. Drop `--holdout` to include familiar layouts. Across all 9,216 pairs the previous episode metrics were unchanged. The audit stores public positions before each decision, then reports only segment statistics. Each segment starts at the decision after a confirmed key pickup and ends at the next door-opening decision. Waiting adds elapsed time without adding crossings. A revisit returns to any previously seen cell in this segment. A backtrack returns to the cell from two crossings ago. Water pickups are excluded. Without a subsequent opening, the segment ends at the last decision and has null elapsed time. No motion after the terminal action is inferred.

Pool the three actors' `pairs` lists per condition and call `survival.route_summary`. The following counts describe larger layouts only. Each row matches by pickup ordinal. Only pairs that opened the subsequent door in both arms contribute to crossing deltas. Fewer and more refer to key priority relative to its control.

| Water | Pickup | Completed control / priority | Matched | Fewer / more crossings | Fewer / more backtracks |
| --- | ---: | ---: | ---: | ---: | ---: |
| Off | 1 | 1,524 / 1,536 | 1,524 | 101 / 169 | 20 / 11 |
| Off | 2 | 1,395 / 1,497 | 1,387 | 70 / 150 | 18 / 12 |
| Off | 3 | 155 / 230 | 144 | 1 / 8 | 0 / 2 |
| On | 1 | 1,523 / 1,536 | 1,523 | 107 / 160 | 19 / 12 |
| On | 2 | 1,426 / 1,507 | 1,420 | 71 / 150 | 15 / 15 |
| On | 3 | 306 / 421 | 286 | 7 / 21 | 3 / 3 |

All six matched median crossing deltas were zero. Without water, only 54 of 603 incomplete priority routes from the third key included a backtrack. With water this was 38 of 584. Incomplete paths may have less opportunity to backtrack. For pairs with a third pickup in both arms, compare `pickups[2]` directly. Priority reached it earlier / later in 152 / 38 of 627 pairs without water and 193 / 50 of 791 with water. Earlier pickups look promising. These paired observations cannot isolate which action caused an escape.
