# Physics research queue

## Current evidence

[Multi-step forecasts and adaptive search](latent-dynamics.md) improve four-step prediction in one training run. Neither search controller beat the frozen GRU on seeds 9512–9767. Keep the policy default unchanged. Reserve test seeds 9768–9999 for a frozen comparison. Use validation seeds 8000–8999 for development.

## Next experiments

1. Profile peak memory and per-stage costs for [batched GRU evaluation](recurrent-physics.md#parallel-policy-evaluation). The CPU benchmark reached 6.12× scalar throughput with matching actions.
2. Extend the existing end-to-end regression benchmark to separate simulation, inference and planning cost.
3. Validate the optional CUDA inference path on hardware. Measure transfers, memory bounds and action parity. Investigate native batched stepping.
4. Compare episode-local persistent spatial memory with visit counts alone. Check memory resets, odometry errors, and whether search helps beyond memory.
5. Evaluate crossing confidence calibration, mask uncertainty and action changes on failures. Repeat with independent training seeds.
6. Build reproducible unseen layout families with solvability checks. Separate training layouts from held-out generators.
7. Train a navigation curriculum across terrain difficulty and key chains. Compare against uniform sampling at equal simulator steps.
8. Extend survival evaluation to longer horizons. Report truncation separately from death, success, resource depletion and loops.

After each measured batch, record the evidence, retire completed items and reprioritize the next experiments from observed failures.
