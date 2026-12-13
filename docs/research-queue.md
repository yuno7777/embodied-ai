# Physics research queue

## Current evidence

[Multi-step forecasts and adaptive search](latent-dynamics.md) improve four-step prediction in one training run. Neither search controller beat the frozen GRU on seeds 9512–9767. Keep the policy default unchanged. Reserve test seeds 9768–9999 for a frozen comparison. Use validation seeds 8000–8999 for development.

## Next experiments

1. Batch the GRU during adaptive search. [Stage measurements](recurrent-physics.md#native-batch-stepping-and-stage-timings) put 3.62 of 5.03 seconds in inference. Require action and search depth parity.
2. Compare serial and parallel stepping across lane counts and CPU sizes. Native batching reduced median elapsed time by 18% against the prior 32-lane evaluator on one host.
3. Validate the optional CUDA inference path on hardware. Measure transfers, memory bounds and action parity.
4. Compare episode-local persistent spatial memory with visit counts alone. Check memory resets, odometry errors, and whether search helps beyond memory.
5. Evaluate crossing confidence calibration, mask uncertainty and action changes on failures. Repeat with independent training seeds.
6. Build reproducible unseen layout families with solvability checks. Separate training layouts from held-out generators.
7. Train a navigation curriculum across terrain difficulty and key chains. Compare against uniform sampling at equal simulator steps.
8. Extend survival evaluation to longer horizons. Report truncation separately from death, success, resource depletion and loops.

After each measured batch, record the evidence, retire completed items and reprioritize the next experiments from observed failures.
