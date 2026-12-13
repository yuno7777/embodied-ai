# Native training and replay storage

## Install and train

Start at the repository root in an activated Python 3.12 virtual environment with stable Rust and a C++ linker available. On Windows use the MSVC toolchain. For GPU training, install a CUDA-enabled PyTorch build compatible with your driver in that environment first.

```sh
python -m pip install -e ".[native,ml]"
cd rust/crates/sim-py
maturin develop --release --locked
cd ../../..
python -m embodied_ai.train_native dqn --device auto --steps 8192 --checkpoint data/checkpoints/dqn.pt --save-every 2048
python -m embodied_ai.train_native ppo --device auto --steps 8192 --checkpoint data/checkpoints/ppo.pt --save-every 2048
```

The trainer runs generated worlds in process, using normal public observations and training seeds 0 through 7999. Rust steps lanes in parallel and returns a NumPy matrix containing 353 features, the action mask, reward and two end flags. A single policy call serves the batch. Double DQN overlaps a simulation step with learning from earlier transitions in a uniform CPU replay ring. The separate NumPy prioritized replay buffer uses a sum tree for large buffers. PPO keeps the final observation for time-limit bootstrapping and stops the advantage trace across resets.

The default is 32 environments. DQN step counts must be positive multiples of `--envs`. For PPO use multiples of `--envs` times `--horizon` (default 32). A DQN run needs more transitions than the minibatch size to update its weights. Check `optim_steps` in the JSON result.

### Physics training and held-out evaluation

Rebuild the native extension after upgrading. With an activated environment, run the following commands.

```sh
embodied train dqn --physics --steps 131072 --seed 7 --checkpoint data/checkpoints/terrain-dqn.pt
embodied train ppo --physics --steps 131072 --seed 7 --checkpoint data/checkpoints/terrain-ppo.pt
embodied tune ppo --physics --envs 32 --steps 8192 --batches 64 128 256
embodied evaluate-native data/checkpoints/terrain-ppo.pt --count 64
```

Physics uses the [arena motion rules](arena.md#terrain-and-motion) in normal observation mode. The input retains the original 353 values and appends 15 public sensors. These are x/y offsets and velocities in cells, one-hot stone/mud/ice, contact, north/south/east/west crossing flags, rain, night and sight radius divided by two. Nine action slots remain unchanged. Wait can coast across a cell boundary. Local, spawned and Gloo workers replay the original action indices to recover the body, lighting and weather.

Repeat `--physics` on resume. Older checkpoints without this field are treated as grid checkpoints. Switching movement modes requires a fresh model. The existing `embodied evaluate` navigation comparison uses grid worlds only.

`evaluate-native` reads the movement mode from a trusted checkpoint. It runs CPU float32 greedy inference, a seeded uniform random policy over allowed actions and a fresh map planner on identical worlds. The planner consumes structured public observations and maintains a map, while the learned policy consumes one numeric frame. The JSON includes the SHA-256 digest, returns, tick counts, outcomes and escape rates. Validation starts at seed 8000. Reserve `--partition test` (starting at 9000) for final evaluation. Each partition supports up to 1000 worlds.

A CPU smoke experiment with the commands above, 32 environments and validation seeds 8000 through 8063 produced 0 escapes for both learned policies and random play. The map planner escaped 61 times. These are short, single-seed training runs. Higher reward alone does not establish successful navigation.

### Choose a training batch

```sh
embodied tune dqn --device cpu --envs 32 --steps 8192 --batches 32 64 128 --repeats 3
embodied tune ppo --device cuda --amp auto --envs 128 --steps 65536 --batches 128 256 512 1024
```

Each candidate gets a warmup and fresh, equally seeded training runs. JSON includes median throughput, peak allocated GPU memory, optimizer updates, individual losses and any CUDA out-of-memory skips. Use the reported `fastest_batch` with `embodied train ... --batch N` for a follow-up evaluation. The tuner leaves defaults and checkpoints unchanged. Larger batches can mean fewer PPO updates or a longer DQN warmup. Compare held-out returns before adopting a candidate.

The training CLI uses one PyTorch thread for the small networks unless `OMP_NUM_THREADS` or `MKL_NUM_THREADS` is already set. Override with `--threads N`. The tuner defaults to one thread, so pass matching overrides to both commands. The Python training API leaves thread settings to the caller. New CPU checkpoints record thread count and require it to match on resume because parallel reductions can change weights. For older checkpoints specify the original count manually.

### Resume

```sh
python -m embodied_ai.train_native dqn --device auto --steps 4096 --resume data/checkpoints/dqn.pt --checkpoint data/checkpoints/dqn.pt
```

Use matching algorithm, configuration, workers, device and precision. Steps are additional. Periodic saves occur at the next complete update boundary and the final save replaces the checkpoint atomically. Restart from the last completed save after an interruption. The version 1 PyTorch checkpoint includes the model, optimizer, scaling and random states, seed/action histories and any target network and replay data. Use trusted checkpoints from the same code version. Existing NumPy JSON policies have a separate format. CPU tests compare resumed and uninterrupted weights exactly. Reproducibility across hardware, CUDA kernels or library versions is unverified.

### Worker choices

Start with one process. Set `OMP_NUM_THREADS=1` for small CPU networks and tune `RAYON_NUM_THREADS` per process to avoid oversubscribing cores. Use `--workers 2` for two spawned simulation processes. Worker count must divide the number of environments. For Gloo on a trusted network, rank zero learns and each remaining rank owns one shard. Run this single-host example on Linux.

```sh
torchrun --standalone --nproc-per-node=3 -m embodied_ai.train_native dqn --distributed --envs 8 --steps 1024
```

### Measure CUDA throughput

```sh
python -c "import torch; print(torch.cuda.get_device_name(0))"
python -m embodied_ai.train_native dqn --device cuda --amp auto --batch 0 --envs 128 --steps 65536
python -m embodied_ai.train_native ppo --device cuda --amp auto --batch 0 --envs 128 --steps 65536
```

Explicit CUDA mode fails if the device is unavailable. Automatic precision uses BF16 where supported and scaled FP16 otherwise. The automatic CUDA batch size estimates headroom from free VRAM and caps the minibatch at 1024. It cannot guarantee a fit. Reduce the batch, environment count or PPO horizon if memory is tight. For a controlled comparison, repeat with a fixed `--batch 128` on both CPU and GPU and compare `--amp none` with `--amp auto`. Record median steps per second, optimizer steps, mean loss and peak allocated PyTorch memory in MiB. No GPU was available for the measurements below.

## CPU measurements

Run `python -m scripts.bench_native` with `RAYON_NUM_THREADS=6`. The table shows median environment steps per second over three trials of 128 ticks after five warm-up ticks. Both paths use the same generated worlds and wait actions. The reference includes Python observation encoding and mask stacking. The benchmark checks aggregate rewards and completions. Separate parity tests compare features, masks, transitions and end flags across seven observation modes.

| Environments | JSON and Python encoding | Rust and NumPy | Speedup |
| ---: | ---: | ---: | ---: |
| 1 | 13,696 | 20,612 | 1.51x |
| 8 | 15,252 | 40,892 | 2.68x |
| 16 | 15,253 | 85,523 | 5.61x |
| 32 | 13,935 | 130,215 | 9.34x |
| 64 | 13,537 | 191,861 | 14.17x |
| 128 | 12,834 | 251,597 | 19.60x |

These figures cover rollout and input preparation only. The host exposed nine AMD EPYC 9V74 vCPUs on Linux, with Python 3.12, NumPy 2.5.5 and CPU PyTorch 2.9.1. A separate 8,192-step training smoke run with 32 environments, two local workers, four Rayon threads per worker, one OpenMP thread and checkpointing every 4,096 steps recorded 10,998 steps/s for Double DQN and 7,925 for PPO. These short runs measure execution speed only. Evaluate held-out rewards before choosing an algorithm.

## Optional HTTP server settings

The standalone trainer does not need the server. To reduce replay rewrites in server sessions, set `SIM_PERSIST_MODE=journal` before starting sim-server. The first checkpoint uses the regular replay format. Later updates append to a per-run `.delta.jsonl` file. Keep the files together and use the replay endpoint to read the reconstructed history. An incomplete final line is ignored. Completion writes a full replay and removes the journal. A completed snapshot takes precedence over any leftover journal. This recovers recorded history after process interruption and does not guarantee power-loss durability.

Set `SIM_MAX_COMPLETED_RUNS` to a nonnegative integer to limit completed worlds in RAM. Active runs stay resident. Zero evicts immediately after completion. Persisted replays remain readable from disk, while `SIM_PERSIST_MODE=none` leaves no disk fallback. This setting does not delete archives or limit the size of an active history. By default the server keeps all worlds and writes full replays.
