# Physics research queue

## Current evidence

[Multi-step forecasts and adaptive search](latent-dynamics.md) improved four-step crossing accuracy across three dynamics initializations. Neither search controller beat the frozen GRU on seeds 9512–9767. Keep the policy default unchanged. Reserve test seeds 9768–9999 for a frozen comparison. Use validation seeds 8000–8999 for development.

## Next experiments

1. [Resource sensitivity](survival.md) identified a strong hydration constraint. [Visible key priority](survival.md#visible-key-priority) improved escapes on validation worlds. Movement alone reproduced the gains. [Delaying priority](survival.md#timing-the-first-key-redirect) cost 69 net escapes. [Suppressing early reversals](survival.md#direction-of-the-first-key-redirect) cost 11. [Matched routes](survival.md#routes-from-key-pickup-to-door-opening) showed earlier pickups with unchanged median crossing counts. Measure time to first visibility of the third key.
2. [Paired stepping](recurrent-physics.md#serial-and-parallel-native-stepping) found single-worker dispatch overhead. [Survival tracking](survival.md#survival-performance-checks) now has paired trace and performance checks. Repeat on additional host sizes before changing multi-worker dispatch.
3. [Grouped search](latent-dynamics.md#grouping-simultaneous-search-decisions) matched 70,052 CPU decisions. Run the search benchmark with explicit CUDA on hardware, measuring transfers, peak device memory and trace parity before changing defaults.
4. [Contact replay](spatial-evaluation.md#contact-recovery) found no drift and rapid recovery. Only 54 of 603 incomplete third-key routes included backtracking without water. Compare time remaining at pickup to the next door distance.
5. [Calibration](latent-dynamics.md#forecast-calibration) improved at depth four, but control did not. [Stalled forecasts](latent-dynamics.md#forecasts-when-exploration-stalls) still trail other starts. [First-search replay](latent-dynamics.md#replaying-the-first-search-decision) rescued at most two of five recoverable failures on a single seed. [Later trigger comparisons](latent-dynamics.md#comparing-later-triggers) found few rescues. Test whether the planner favors novelty over progress toward known keys.
6. Keep wide and five-room generators outside training. The [public planner](recurrent-curriculum.md#public-planner-audit) escaped 15/256. [Third-key timing](recurrent-curriculum.md#time-after-the-second-door) suggests testing shorter final approaches on the same worlds.
7. [Matched curriculum training](recurrent-curriculum.md) gave mixed results across three initializations. Only 5/1,024 demonstrations failed. [Third-key search](recurrent-curriculum.md#matched-third-key-search) was mixed. Compare visibility-to-pickup delays between uniform and staged actors.
8. [On-path water collection](survival.md#collecting-water-under-normal-resource-rules) gained 39–60 escapes per 512 larger worlds. [Drink timing](survival.md#does-drink-timing-matter) showed no clear winner. [Short detours](survival.md#short-detours-toward-visible-water) helped larger layouts but hurt familiar ones. [Gating on hydration and door progress](survival.md#delaying-water-detours) still lost familiar escapes. [Matched detours](survival.md#where-water-detours-lose-time) usually led to a drink. Measure return to the original route and repeated cells after drinking.

After each measured batch, record the evidence, retire completed items and reprioritize the next experiments from observed failures.
