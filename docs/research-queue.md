# Physics research queue

## Current evidence

[Multi-step forecasts and adaptive search](latent-dynamics.md) improve four-step prediction in one training run. Neither search controller beat the frozen GRU on seeds 9512–9767. Keep the policy default unchanged. Reserve test seeds 9768–9999 for a frozen comparison. Use validation seeds 8000–8999 for development.

## Next experiments

1. Batch GRU inference across active environments. Verify per-seed action and outcome parity against single-lane evaluation, including uneven terminal times. Measure CPU ticks per second and peak memory.
2. Add a repeatable performance benchmark with warmup, medians, environment metadata and optional regression thresholds. Separate simulation, policy inference and planning cost.
3. Add optional CUDA policy batches with CPU fallback. Check memory bounds, transfers and CPU parity on supported hardware.
4. Compare episode-local persistent spatial memory with visit counts alone. Check memory resets, odometry errors, and whether search helps beyond memory.
5. Evaluate crossing confidence calibration, mask uncertainty and action changes on failures. Repeat with independent training seeds.
6. Build reproducible unseen layout families with solvability checks. Separate training layouts from held-out generators.
7. Train a navigation curriculum across terrain difficulty and key chains. Compare against uniform sampling at equal simulator steps.
8. Extend survival evaluation to longer horizons. Report truncation separately from death, success, resource depletion and loops.

After each measured batch, record the evidence, retire completed items and reprioritize the next experiments from observed failures.
