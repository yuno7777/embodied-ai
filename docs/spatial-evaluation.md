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
