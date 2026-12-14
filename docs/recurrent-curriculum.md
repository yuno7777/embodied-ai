# Matched curriculum experiment

Use the [recurrent physics installation](recurrent-physics.md). Train one pair per initialization seed. The commands below use seed 7. Repeat with 17 and 27 using distinct checkpoint names.

```sh
embodied recurrent train uniform-7.pt --seed 7
embodied recurrent train staged-7.pt --seed 7 --curriculum-epochs 4
embodied recurrent compare uniform-7.pt staged-7.pt --offset 320 --count 256 > familiar-7.json
embodied recurrent compare uniform-7.pt staged-7.pt --offset 320 --count 256 --holdout > holdout-7.json
```

The baseline shuffles all demonstrations every epoch. During the first four staged epochs the trainer groups each shuffled permutation by layout in the order default, service, vault, cycling. Within each group it preserves the randomized relative order. After warmup the remaining epochs use uniform shuffles. Zero curriculum epochs is the default. The optional later DAgger phase always shuffles uniformly.

Both arms use the same 1,024 demonstrations from seeds 0–255, with 86,598 valid steps per epoch. Each model sees 16 epochs and 512 optimizer updates. Batches contain 32 episodes. Padding is excluded from the loss. The layout order introduces longer key chains and then cycling hazards. It does not assume individual trajectories increase monotonically in difficulty.

The comparison uses validation seeds 8320–8575. Familiar evaluation covers four layouts. The two [larger layout families](spatial-evaluation.md) never enter training. Each report records the checkpoint hashes, per-world outcomes, terminal resources, paired gains and losses, and a 95% interval from 2,000 bootstrap draws over seed blocks. Different training seeds reuse the same evaluation worlds. The intervals describe world variation conditional on a model pair.

## CPU results

Counts are escapes out of 1,024 familiar or 512 held-out worlds. Gained and lost count paired outcomes relative to uniform training.

| Seed | Family | Uniform | Staged | Gained | Lost | Change in percentage points (95% interval) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 7 | familiar | 964 | 943 | 20 | 41 | -2.05 (-3.61 to -0.58) |
| 7 | holdout | 89 | 73 | 27 | 43 | -3.12 (-6.45 to +0.00) |
| 17 | familiar | 943 | 938 | 45 | 50 | -0.49 (-2.54 to +1.56) |
| 17 | holdout | 31 | 61 | 41 | 11 | +5.86 (+3.12 to +8.79) |
| 27 | familiar | 912 | 932 | 60 | 40 | +1.95 (-0.20 to +4.10) |
| 27 | holdout | 31 | 31 | 19 | 19 | +0.00 (-2.54 to +2.54) |

The seed 7 uniform run reproduced the original GRU weights exactly. On the larger layouts, staging lost 16 escapes for seed 7, gained 30 for seed 17 and broke even for seed 27. Keep uniform sampling as the default. One favorable initialization does not establish a reliable training benefit. These runs reused the same demonstration arrays, collected in eight consecutive chunks of 32 training seeds.

## Public planner audit

```sh
embodied planner-audit --training --count 256 > demonstrations.json
embodied planner-audit --actor uniform-7.pt --holdout --offset 64 --count 128 > planner-7.json
```

The first command replays the public teacher on training seeds 0–255. It checks the legal action mask and reads confirmed interactions only at termination. No new training takes place. The audit reproduced every action label in the 1,024 original trajectories (86,598 steps). All five failures occurred on the default layout after one key pickup and before opening a door. They account for 745 steps (0.86% of all steps), including actions taken before the failure.

| Layout | Escapes | Total steps | Steps in failed episodes |
| --- | ---: | ---: | ---: |
| Default | 251/256 | 24,580 | 745 |
| Service | 256/256 | 20,542 | 0 |
| Vault | 256/256 | 20,697 | 0 |
| Cycling | 256/256 | 20,779 | 0 |

The second command pairs the public planner with the frozen GRU on validation seeds 8064–8191. Repeat with uniform actors 17 and 27. The audit never uses test seeds. Training mode rejects held-out layouts and actor comparisons. All controllers operate under normal resource rules without a refill or extra item actions.

| Controller | Wide | Five-room | Gained vs planner | Lost vs planner | Paired change in pp (95% interval) |
| --- | ---: | ---: | ---: | ---: | --- |
| Planner | 8/128 | 7/128 | | | |
| GRU 7 | 17/128 | 21/128 | 30 | 7 | +8.98 (+4.69 to +13.28) |
| GRU 17 | 5/128 | 6/128 | 10 | 14 | −1.56 (−5.47 to +2.34) |
| GRU 27 | 4/128 | 4/128 | 8 | 15 | −2.73 (−6.25 to +0.78) |

The 241 failed planner runs all incurred dehydration damage and ended after two confirmed door openings. In 127 episodes the planner picked up two keys, in 114 it picked up three. Compare the third-key search and final approach separately. High demonstration success on familiar layouts does not establish that a planner is a reliable reference on larger ones. Keep uniform training unchanged. The three actor comparisons share worlds.

### Time after the second door

Each entry is the median in ticks, followed by the number of episodes that completed that segment. The final column includes escapes only. Failed episodes do not contribute a guessed completion time. The subsets differ across controllers, so these medians describe observed routes and do not estimate a causal effect.

| Layout | Controller | Start to second door | Second door to third pickup | Third pickup to escape |
| --- | --- | ---: | ---: | ---: |
| Wide | Planner | 86.5 (128) | 41 (52) | 42.5 (8) |
| Wide | GRU 7 | 90 (123) | 36 (63) | 18 (17) |
| Five-room | Planner | 63.5 (128) | 50 (77) | 37 (7) |
| Five-room | GRU 7 | 72 (124) | 46.5 (72) | 27 (21) |

### Matched third-key search

On the same 8320–8575 validation worlds as the curriculum comparison, call `survival.run_arm(actor, level, 256, 320, 32, 0, audit_routes=True)` for each larger layout with each uniform and staged checkpoint. Match by layout and seed. The original 1,536 world pairs reproduced ticks, rewards, resources and outcomes. For episodes with three pickups, subtract `opens[1]` from `pickups[2]` in each arm. Compare these durations only when both controllers reached the third key.

| Training seed | Second door uniform / staged | Third pickup uniform / staged | Matched | Staged faster / slower | Median delta in ticks |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 7 | 487 / 480 | 271 / 251 | 221 | 55 / 35 | 0 |
| 17 | 458 / 467 | 199 / 251 | 178 | 52 / 29 | 0 |
| 27 | 452 / 452 | 194 / 191 | 149 | 28 / 44 | 0 |

Seed 17 gained 52 third pickups while seeds 7 and 27 lost 20 and three. Matching on success omits the worlds where only one controller located the key. Keep uniform training and inspect first visibility and collection separately before changing the training weights.

### Exit key visibility

```sh
embodied survival uniform-7.pt --holdout --keys --audit-exit --offset 320 --count 256
```

Use the baseline arm of this command to measure the frozen actor without added water or a free refill. Repeat with both checkpoint types and all three training seeds. Equivalently, concatenate `survival.run_arm(actor, level, 256, 320, 32, 0, audit_exit=True)` over the two holdouts and call `survival.exit_summary`. This audit relies on the three-key sequence in these layouts. It checks public item IDs when the item grid is nonempty and records the one-based decision and Manhattan distance of the first visible exit key. It never gives this label to the actor. An exit key can be visible before the second door opens.

Each row covers 512 actor-world pairs. The last column counts misses with at least ten subsequent decisions after first sight. It is a descriptive threshold, not an estimate of reachability.

| Actor | Seen | Picked | Seen but missed | Missed with ten ticks |
| --- | ---: | ---: | ---: | ---: |
| Uniform 7 | 313 | 271 | 42 | 28 |
| Staged 7 | 290 | 251 | 39 | 26 |
| Uniform 17 | 240 | 199 | 41 | 24 |
| Staged 17 | 283 | 251 | 32 | 15 |
| Uniform 27 | 219 | 194 | 25 | 13 |
| Staged 27 | 227 | 191 | 36 | 20 |

Median sight-to-collection time among successful pickups was three ticks in every row. Uniform actors never saw the key in 764 of 1,536 runs. Of those, 627 opened the second door and 414 made at least 40 further decisions. Count rows with null `exit_seen`, two openings and `ticks - opens[1] >= 40`. Reaching a view of the key deserves separate study from the movement needed to collect it.

### Extending the visible-key rule

As a separate pilot, repeat the [key priority comparisons](survival.md#visible-key-priority) at offset 640 and count 256 against the adjacent-key controller. After two open actions, if the adjacent rule leaves a proposed move unchanged, inspect the public exit key at Manhattan distance two. Keep any move reducing this distance. Otherwise take the first legal distance-reducing move in north, south, east, west order. Preserve nonmovement actions and the shared cap of 12 overrides.

| Layouts | Water | Net escapes for actors 7 / 17 / 27 | Net third pickups |
| --- | --- | --- | ---: |
| Larger | Off | +2 / +1 / 0 | +11 |
| Larger | On | +4 / −1 / −1 | +11 |
| Familiar | Off | 0 / +2 / +2 | +4 |
| Familiar | On | 0 / 0 / 0 | 0 |

Across the larger worlds this gained eight escapes and lost three. Two actors regressed with water. Keep the adjacent rule optional and leave the distance-two variant out of the controller.

### Exploring by visit counts after door two

Use the three uniform actors on the same 512 larger validation worlds each, without key or water assistance. Maintain `SearchMemory` per episode from reset. Update visits and stall count using public crossings and the previous executed action. After the second open action and before the first exit key sighting, intervene only on movement proposals when stalled for at least the specified patience. If a legal neighbor has strictly fewer visits than the proposed destination, take the least visited one, breaking ties in north, south, east, west order. Allow up to eight changes per episode. Count each changed episode once.

| Patience | Changed episodes | Exit key seen | Picked | Escaped | Gained / lost |
| --- | ---: | ---: | ---: | ---: | ---: |
| No overrides | 0 | 772 | 664 | 151 | 0 / 0 |
| 4 | 274 | 740 | 638 | 139 | 1 / 13 |
| 8 | 184 | 757 | 648 | 148 | 0 / 3 |
| 12 | 93 | 758 | 653 | 149 | 0 / 2 |

None of these rules increased visibility or escapes. A local preference for less visited cells may disrupt necessary returns through a corridor. Check whether the return leads to unexplored floor before testing more interventions.
