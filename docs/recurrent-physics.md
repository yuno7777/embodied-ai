# Recurrent navigation with terrain physics

Rebuild the native extension with `python bootstrap.py --native --ml` and activate the environment. The first command trains a single policy across four layouts. The next two commands compare normal evaluation with clearing the recurrent state before every action.

```sh
embodied recurrent train gru.pt
embodied recurrent evaluate gru.pt --count 64
embodied recurrent evaluate gru.pt --count 64 --reset-memory
```

Use `--level default`, `service`, `vault` or `cycling` to evaluate just one layout. The default is all four. Each level reuses the same seed range. The JSON records episode outcomes, ticks, accumulated reward, consecutive action repeats and aggregate action counts. Repeated thrust can be useful under momentum, so a repeat alone does not establish a loop.

## Observations and control

The network consumes 368 public sensor values, nine availability flags and nine previous-action indicators. A linear encoder feeds a 96-unit GRU and a shared action head. At inference it receives no planner labels, seed, absolute position, evaluator snapshot or external map. The hidden state and previous action start empty each episode. The reset comparison retains the previous action and clears only the GRU state.

The recurrent task uses a restricted navigation interface. Slot 6 targets an adjacent unopened gate when the matching key is held. Slot 7 picks up a key underfoot. Item use is disabled. The rules rely on generated-world names and public inventory. This restriction removes an ambiguity where a supply case could receive the open command intended for a door. It simplifies interaction selection. Generic native environments and existing imitation commands preserve their original defaults.

For a comparable run with a [trail checkpoint](physics-imitation.md), use the same action interface.

```sh
embodied imitate evaluate trail.pt --level vault --key-actions --count 64
```

## Demonstrations and dataset aggregation

The map planner labels training trajectories. Training uses whole episodes with padded time steps excluded from the loss. The default uses 256 seeds per layout from 0 through 255, 16 epochs, 32 episodes per batch and initialization seed 7. CPU is the default. Use `--device cuda` for GPU parameter updates. Collection and evaluation run on CPU.

```sh
embodied recurrent train dagger.pt --dagger-worlds 48 --dagger-epochs 4
embodied recurrent evaluate dagger.pt --count 64
```

This optional DAgger round lets the initial policy act on the next 48 training seeds per layout. The teacher labels each visited state. The next input carries the executed action. Four more epochs fit the combined dataset with a fresh optimizer and a lower learning rate. The command saves the resulting policy separately when given a new filename.

For matched layout ordering experiments and per-seed checkpoint comparisons, see the [curriculum experiment](recurrent-curriculum.md).

## CPU benchmark

One training run used 86,598 demonstration steps. The table reports escapes on the same 64 validation seeds per layout (8000–8063). The trail baseline was previously trained only on default worlds with engineered spatial memory.

| Policy | Default | Service | Vault | Cycling | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| Trail, original actions | 60 | 50 | 35 | 35 | 180/256 |
| Trail, key actions | 60 | 64 | 61 | 61 | 246/256 |
| GRU, state cleared each step | 9 | 19 | 31 | 31 | 90/256 |
| GRU, state retained | 50 | 62 | 61 | 60 | 233/256 |
| GRU after one DAgger round | 50 | 60 | 61 | 61 | 232/256 |

The one-episode difference offers little evidence for preferring either training procedure. The simpler GRU was selected for the test run.

```sh
embodied recurrent evaluate gru.pt --partition test --count 256
```

| Layout | Escapes | Rate |
| --- | ---: | ---: |
| Default | 229/256 | 89.5% |
| Service | 247/256 | 96.5% |
| Vault | 238/256 | 93.0% |
| Cycling hazards | 233/256 | 91.0% |
| Combined | 947/1024 | 92.5% |

Test seeds 9000–9255 were excluded from training. The default subset overlaps the previous trail benchmark. Layouts are drawn from the same generators used in training. The total counts episodes across four configurations, with 256 distinct seed numbers. These results do not establish performance on unseen generator families, arbitrary action interfaces or other initialization seeds.

On this same test subset with key actions, the earlier trail policy escaped 251, 251, 256 and 255 times respectively (1013/1024). It remains the stronger measured choice for these generated levels. The recurrent policy tests how much can be learned without its explicit map.

## Parallel policy evaluation

```sh
embodied recurrent evaluate gru.pt --lanes 32 --count 64
embodied benchmark-recurrent gru.pt --lanes 32 --count 64 --repeats 5
```

Each simulator runs on CPU. One batched GRU call handles all active worlds per tick, with a separate memory and previous action per world. Completed worlds release their slots for new seeds. When no seeds remain, the batch shrinks. Results stay in seed order. Evaluation defaults to one CPU lane. Choose 1–256 lanes, with at most one lane per seed in each layout.

Both commands accept `--device auto` for CUDA inference when available and CPU otherwise. Explicit `--device cuda` requires CUDA. Transfers and synchronization can outweigh the benefit of GPU inference on small batches. Floating point differences can flip close decisions, so check parity with the benchmark first.

The benchmark checks every action against one CPU lane on validation worlds before timing. It alternates execution order and checks the aggregate and episode reports on every repeat. Times include environment creation, stepping and inference. Checkpoint loading and the full warmup are excluded. Use `--min-speedup 2` on a consistent host to fail below a 2× median throughput ratio. Omit that option on shared CI machines.

On Linux x86-64 with Python 3.12.16, PyTorch 2.9.1 CPU and one Torch thread, the seed 7 policy completed 22,664 ticks across 256 worlds with 233 escapes. Five repeats produced a median 6,070 ticks/s on one lane and 37,129 ticks/s with 32 lanes (6.12×). All validation actions matched. This measures recurrent evaluation only. CUDA throughput is unverified.

### Native batch stepping and stage timings

Rebuild with `python bootstrap.py --native --ml` after updating. The evaluator now submits one action array for all active worlds. It refills finished slots before removing terminal lanes in order. Batches of up to 64 active worlds step serially inside Rust to avoid worker dispatch overhead. Larger batches use Rayon when more than one worker is available. Other simulator callers keep the existing threading default.

```sh
embodied benchmark-recurrent actor.pt --lanes 32 --count 64 --repeats 3 --profile
embodied benchmark-recurrent actor.pt --lanes 32 --count 64 --repeats 3 --dynamics model-7.pt
```

Profiling adds a separate untimed-for-throughput pass. Simulation covers environment steps. Inference includes dispatch and fetching the actions. Other time includes resets, input preparation and accounting. The second command also measures the CPU adaptive controller at depth 4, patience 12 and confidence 0.8, including the time spent scoring candidate moves. It runs one world at a time and may take different actions. Linux and macOS report peak resident bytes across the entire process, including earlier benchmark passes.

On the same 256 validation worlds with the seed 7 actor, 32 lanes and six Rayon workers, five alternating CPU runs gave a median 0.552 s on the previous Python stepping loop and 0.452 s with native batching. All 22,664 actions matched in the trace check. A separate three-repeat run measured 6,983 scalar and 48,103 batched ticks/s. These are local measurements and depend on host load.

In a separate instrumented pass, batched inference took 0.344 s and simulation 0.209 s. Adaptive evaluation took 5.03 s including 3.62 s for inference and 0.38 s for 554 searches. Peak process RSS was 237 MiB.

### Serial and parallel native stepping

```sh
for workers in 1 2; do
  RAYON_NUM_THREADS=$workers python -m embodied_ai.benchmark_stepping --lanes 8 32 128 --ticks 96 --repeats 6
done
```

The benchmark replays wait actions on wide worlds starting at seed 8000, checks every encoded row for equality, then alternates serial and parallel requests. Each JSON line includes the raw nanosecond samples. Reset, inference and the parity check are outside the timed region. Median speedup is the median of paired serial times divided by corresponding parallel-request times. Values above one favor requesting parallel execution. Native stepping may still run serially below eight lanes or with one worker.

On Linux with nine visible AMD EPYC 9V74 CPUs, Python 3.12 and release wheels, run the same harness against the previous extension (945d7f7) and the new extension in old, new, new, old order. The table gives median milliseconds for 96 steps across 12 samples per cell. Each ratio compares against forced serial within that build.

| Workers | Lanes | Old parallel request (ms) | New parallel request (ms) | Old ratio | New ratio |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 8 | 6.54 | 3.96 | 0.61 | 1.00 |
| 1 | 32 | 21.05 | 18.57 | 0.78 | 1.04 |
| 1 | 128 | 80.67 | 84.54 | 1.01 | 1.03 |
| 2 | 8 | 6.79 | 10.20 | 0.73 | 0.42 |
| 2 | 32 | 20.61 | 14.76 | 0.85 | 0.95 |
| 2 | 128 | 61.71 | 58.83 | 1.27 | 1.36 |

With one worker, stepping directly avoids dispatch when no concurrent work is possible. The benefit was clearest for small batches. The absolute time at 128 lanes rose slightly and the two-worker samples varied substantially even though dispatch still used Rayon. Keep the evaluator's existing 64-lane cutoff. Repeat with learned policy traces on isolated CPUs before adjusting multi-worker behavior. These are stepping measurements only.

For a movement check, add `--movement`, use eight repeats and run with 1, 2 and 4 workers. This cycles through four directions, holding each for four ticks and waiting when blocked. The 8, 32 and 128 lane traces contained 665, 2,774 and 11,262 movement actions respectively. Encoded observations matched at every tick. At 128 lanes the median speedup was 1.68× with two workers and 1.51× with four. At 32 lanes it was 0.66× and 0.64×. The single-worker control used identical paths but still ranged from 0.85× to 1.01×, illustrating host noise.
