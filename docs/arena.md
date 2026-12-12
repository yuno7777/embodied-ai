# Two-agent arena and navigation recovery

Follow [native setup](native-training.md#install-and-train). Rebuild the extension after upgrading so Python can import PyArena. No model download or API key is required for arena matches.

```sh
cd rust/crates/sim-py
maturin develop --locked --release
cd ../../..
python -m embodied_ai.arena --seed 43 --level cycling --mode both --output data/exports/arena.html
```

Open the resulting HTML locally. Choose Cooperate or Race, press Play, drag to orbit and scroll to zoom. Use the slider or arrow keys to inspect individual actions. The viewer projects a 3D scene from recorded Rust states. Playback controls change the view and time only. The underlying motion and action rules remain grid based.

## Match rules

Two map planners start from the same spawn with different preferences for breaking route ties. Both submit an action before the simulator advances. Each has its own Rust environment, body, energy and health. They can occupy the same cell. The renderer offsets them slightly for readability.

- **Team** shares the keyring and unlocked doors after both transitions, and exchanges public map discoveries. Both agents must escape.
- **Race** keeps maps, inventories and doors separate. The first escape wins. Equal escape times draw. The replay continues until both agents finish.

Pass `--memory-dir data/arena-memory` to persist discovered cells and landmarks for subsequent matches. Memory is scoped by player, mode and world hash. It excludes current hazards, unlocked state, inventory and health. Arena seeds are restricted to 0–7999. Held-out evaluation never loads these files. In 64 cycling layouts (seeds 0–63), both agents escaped in each mode. Mean team completion time decreased from 33.3 to 28.3 ticks on the second visit with memory. This measures repeat visits to familiar maps.

## Recovery and curriculum

```sh
python -m embodied_ai.eval_navigation --checkpoint data/checkpoints/nav.pt --level cycling --output data/exports/recovery.json
python -m embodied_ai.finetune_navigation --checkpoint data/checkpoints/nav.pt --output data/checkpoints/auto.pt --level auto --episodes 64 --dashboard
```

The evaluator reports the standalone recurrent policy separately. Recovery takes eight map-planned steps when six recent positions cover at most two cells or twelve steps pass without discoveries or key interactions. The recurrent state continues updating during interventions. Each episode records the number of interventions.

| Validation seeds 8064–8191 | Recurrent escapes | Recovery escapes | Episodes using recovery |
| --- | ---: | ---: | ---: |
| Default | 126 | 128 | 15 |
| Service | 122 | 128 | 13 |
| Vault | 111 | 128 | 34 |
| Cycling | 111 | 128 | 33 |

These comparisons use the original frozen navigation checkpoint with the same seeds for each level. Automatic PPO advances from default to service, vault and cycling after at least ten training episodes per level and at least eight escapes in the last ten. It never reads validation or test results. The output checkpoint records the actual stages and escape counts. A CPU trial with seeds 1000–1063 escaped 63 of 64 training episodes. Evaluate a new checkpoint separately before adopting it.

## GPU measurement

Run `python -m scripts.benchmark_gpu` on a CUDA-enabled host. It warms up each configuration then compares three equal-size runs per algorithm using CPU, full-precision CUDA and automatic mixed precision. Each run uses 128 environments, minibatches of 128 and 65,536 steps. The JSON includes device identity, throughput and peak allocated memory. No RTX 4060 measurements are available from the CPU host.
