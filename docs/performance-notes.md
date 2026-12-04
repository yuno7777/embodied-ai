# Local performance notes

These are observations from one local Windows development machine, not portable capacity claims. Repeat the command on the target machine before making a performance decision.

## 2026-09-13: initial parallel smoke measurement

Command:

```powershell
python -m embodied_ai.cli benchmark-scale --provider scripted --runs 8 --workers 1,8 --server-url http://127.0.0.1:8080
```

The authoritative Rust server ran as a separate local process. The benchmark used eight catalog `survival_room` episodes at each level.

| Workers | Simulation steps/sec | Mean control elapsed ms | Mean step latency ms |
| ---: | ---: | ---: | ---: |
| 1 | 8602.52 | 1163.5 | 24.16 |
| 8 | 8381.88 | 7056.0 | 105.81 |

Simulation throughput stayed broadly flat while control latency increased substantially at eight workers. This points to Python/HTTP/control-path contention in this small run; it does not establish a Rust-core scaling limit. The 32- and 64-worker levels have not yet been measured on this machine.

## 2026-12-04 (V2.2): `EmbodiedEnv` / `VecEmbodiedEnv` live HTTP throughput (`bench_throughput.py`)

Command (against a freshly compiled local `debug` `sim-server.exe` on `127.0.0.1:8098`, `sim_py` wheel not installed locally):

```powershell
$env:PYTHONPATH = (Get-Location).Path
python scripts/bench_throughput.py --server-url http://127.0.0.1:8098 --steps 256 --num-envs 4
```

| Path | Env count | Steps | Elapsed (s) | Throughput (steps/sec) |
| --- | ---: | ---: | ---: | ---: |
| `EmbodiedEnv` (HTTP single) | 1 | 256 | 45.7765 | 5.59 |
| `VecEmbodiedEnv` (HTTP parallel) | 4 | 256 | 57.2134 | 4.47 |
| `FastEmbodiedEnv` / `FastVecEnv` (`sim_py`) | — | — | — | Not measured (`sim_py_available: false`; build via `maturin develop --release -m rust/crates/sim-py/Cargo.toml`) |

### Takeaway
With the unoptimized `debug` `sim-server` binary persisting synchronous JSON replay files on every step (and holding store write locks across concurrent HTTP workers on Windows), multi-env HTTP throughput (`4.47 steps/sec` across 4 workers) is slightly slower than single-env HTTP (`5.59 steps/sec`). For high-throughput RL training, either (1) build the in-process PyO3 crate (`rust/crates/sim-py`) for zero-HTTP stepping via `FastEmbodiedEnv` / `FastVecEnv`, or (2) add a `release` build + opt-in headless/in-memory replay mode to `sim-server`.

