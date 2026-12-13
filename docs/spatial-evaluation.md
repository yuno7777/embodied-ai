# Spatial memory under terrain physics

Use the [recurrent setup](recurrent-physics.md) and one frozen actor. Run from a native installation with the ML extra.

```sh
embodied spatial actor.pt --count 256 --offset 64 > familiar.json
embodied spatial actor.pt --count 256 --offset 64 --holdout > holdout.json
```

These commands use validation seeds 8064–8319, 32 lanes and a patience of 12 ticks. Every controller receives the same worlds. The JSON includes the actor digest, paired episodes, terminal health, energy and hydration, outcome transitions and 95% bootstrap intervals over seed blocks. The reported changes count actions overridden by a controller.

The greedy GRU always takes its highest-scoring legal action. After a stall the visits controller adds a novelty bonus to movement logits scaled by 0.07. It estimates the destination as the neighboring cell. Both controllers with memory track actual movement through public cell crossings. They preserve the GRU's open and pickup actions.

The spatial controller also retains a map across observations within one episode. It searches known floor for a confirmed key, then an unvisited item, then an unvisited cell. It falls back to visit counts if none is reachable. The public sensor grid does not distinguish distant keys from other items. The pickup flag identifies keys underfoot. The movement mask resolves ambiguity between adjacent closed containers and locked doors. Memory is indexed by episode so lane refills never share a map.

## Paired validation

The seed 7 GRU had SHA-256 `327a19112f00894454c9d774f3f640afe2ea4c894ac2134cc3bd997974d1dc59`. Each row contains escapes out of 256 worlds.

| Layout | Greedy | Visits | Spatial |
| --- | ---: | ---: | ---: |
| Default | 222 | 221 | 223 |
| Service | 243 | 243 | 246 |
| Vault | 246 | 250 | 251 |
| Cycling | 245 | 251 | 252 |
| Wide | 43 | 43 | 44 |
| Five-room | 41 | 39 | 42 |

Across familiar layouts the map gained 23 escapes and lost seven versus greedy, a change of +1.56 percentage points (95% interval +0.39 to +2.83). The interval against visits alone included zero. The two held-out layout families use cycling hazards, four or five rooms, width 19–23 and height 11–13. They stay outside the training level list. The generator checks structural solvability. That check does not guarantee survival under momentum and resource depletion.

Across the larger layouts, spatial gained four escapes and lost two versus greedy (+0.39 points, interval −0.59 to +1.37). All 426 spatial deaths occurred at zero hydration, 401 on tick 149. The terminal reading cannot establish the sole cause of death. This is one actor and a validation comparison. Keep the default GRU unchanged.

## Contact recovery

```sh
embodied spatial uniform-7.pt --audit-contacts --offset 640 --count 256 --lanes 32 > familiar-contacts.json
embodied spatial uniform-7.pt --audit-contacts --offset 640 --count 256 --lanes 32 --holdout > larger-contacts.json
```

The audit records relative positions before decisions and replays episodes with a nonterminal contact in a fresh simulator lane. It checks the encoded motion features against public JSON crossings and contact flags, including the last decision position. Contact ticks start at one. Recovery means the first later cell crossing, including a crossing on the final action. A null delay means the episode ended first. Terminal contacts have no subsequent decision and are excluded. Repeated contacts can share a recovery crossing.

With the uniform seed 7 actor on validation worlds 8640–8895, removing the audit fields reproduced every episode metric and paired comparison from both commands without the flag.

| Layouts | Controller | Episodes with contact | Escaped among these | Contacts | Decisions checked |
| --- | --- | ---: | ---: | ---: | ---: |
| Familiar | Greedy | 36 | 24 | 37 | 3,888 |
| Familiar | Visits | 33 | 26 | 33 | 3,404 |
| Familiar | Spatial | 30 | 26 | 31 | 3,036 |
| Larger | Greedy | 11 | 1 | 11 | 1,639 |
| Larger | Visits | 12 | 1 | 12 | 1,785 |
| Larger | Spatial | 12 | 1 | 12 | 1,788 |

All 136 contacts preceded a crossing within three ticks. All 15,540 positions agreed. This measures consistency between two public representations and cannot rule out shared simulator errors. Contact was rare and the controllers shared worlds. A crossing can also lead away from a goal. Keep the current recovery behavior.
