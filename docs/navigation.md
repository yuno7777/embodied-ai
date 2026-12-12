# Recurrent navigation on generated worlds

Follow the [native installation steps](native-training.md#install-and-train) first. Run these commands from the project root with the virtual environment active. The Rust extension runs locally without a server or API key.

For multi-key levels, cycling hazards and the live PPO terminal dashboard see [key chains](#key-chains-dynamic-hazards-and-ppo).

## Train or evaluate

```sh
python -m embodied_ai.train_navigation --device cpu --checkpoint data/checkpoints/nav.pt
python -m embodied_ai.eval_navigation --checkpoint data/checkpoints/nav.pt --output data/exports/validation.json
```

With a trusted pretrained navigation checkpoint, skip training and pass its path directly to the evaluator. Add `--native dqn.pt --native ppo.pt` for comparisons with native trainer checkpoints. Evaluation uses CPU and never updates weights. Use validation during development. Freeze the checkpoint before measuring the test partition.

```sh
python -m embodied_ai.eval_navigation --checkpoint data/checkpoints/nav.pt --partition test --count 128 --output data/exports/test.json
```

The default run uses seed 42, 192 training worlds per stage, 10 epochs per stage and batches of 16 episodes. The fixed sequence starts with two rooms on 9×6 maps, expands to two rooms up to 13×9, then uses the default generator. Training is restricted to seeds 0–7999. Each completed stage saves model weights, optimizer state, settings and stage history. Add `--resume` with matching settings to restart from the last completed stage. A partially trained checkpoint only represents the stages in its history.

## How decisions work

The planner tracks visible cells, hazards, visits, the exit key and the exit in coordinates relative to spawn. It plans a low-cost route toward a known goal or a boundary of unexplored space. It uses public observations and movement feedback. Seeds, private state and evaluator metrics stay outside the policy.

The CNN-GRU learns by imitating successful planner trajectories. Its inputs include remembered visits and goal locations. It predicts a value, an action distribution, and for each action a scaled reward and the next action mask. Training supervises the outcome predictions for demonstrated actions only. Recurrent evaluation uses the masked policy directly without route search. The hybrid uses predictions to rank similar routes while keeping key and door interactions under planner control. Episode resets clear the map and recurrent state.

## CPU results

One frozen checkpoint, normal observations, default generated single-key layouts. The 576 demonstrations contained 19,914 steps. Validation used seeds 8000–8063 and testing used 9000–9127. The original Double DQN and PPO checkpoints each trained for 65,536 steps with 128 environments and minibatches of 128. They used different supervision and training budgets. The fixed script is designed for the survival room and serves as a transfer baseline.

| Policy | Validation escapes | Test escapes | Mean test steps | Test wait rate |
| --- | ---: | ---: | ---: | ---: |
| Random masked | 1/64 | 0/128 | 153.2 | 17.8% |
| Fixed script | 0/64 | 0/128 | 148.8 | 0% |
| Double DQN | 0/64 | 0/128 | 149.2 | 65.5% |
| PPO | 0/64 | 0/128 | 148.9 | 98.0% |
| Map planner | 64/64 | 128/128 | 53.7 | 0% |
| CNN-GRU | 61/64 | 127/128 | 57.8 | 0% |
| Hybrid | 64/64 | 128/128 | 53.6 | 0% |

The map planner averaged 0.14 ms per decision, compared with 0.53 ms for the hybrid on this CPU. Prefer the map planner for these layouts when latency matters. The learned policy still produced 1.65% invalid actions on the test split. This experiment does not establish generalization to multi-key worlds, shifted sensors or other generators. Reports include per-episode outcomes, Wilson intervals, action counts and SHA-256 fingerprints.

## Key chains, dynamic hazards and PPO

Rebuild the native extension after upgrading. From the repository root run the following in the activated environment.

```sh
cd rust/crates/sim-py
maturin develop --locked --release
cd ../../..
python -m embodied_ai.eval_navigation --checkpoint data/checkpoints/nav.pt --level service --output data/exports/service.json
python -m embodied_ai.eval_navigation --checkpoint data/checkpoints/nav.pt --level vault --output data/exports/vault.json
python -m embodied_ai.eval_navigation --checkpoint data/checkpoints/nav.pt --level cycling --output data/exports/cycling.json
```

The default task uses one key. Service adds a locked service door. Vault adds a third key and a vault door. Cycling uses the vault layout and switches the hazard back on eight steps after its initial cooldown, alternating every eight steps afterward. All three harder tasks sample electrical, fire and toxic gas hazards. The navigator reads the public goal and tracks landmarks, inventory and open doors to determine the next lock. It restricts interactions to the current key and the correct adjacent door. This rule is specific to generated key puzzles. The generic action resolver and the original DQN and PPO policies remain unchanged.

### Frozen checkpoint comparison after adding interaction guards

The earlier table records the original policy before interaction guards. This run reused its weights and the same 128 seed numbers per configuration (9000–9127). Default is a regression check. The vault and cycling runs share layouts. These are related trials, not independent samples of 512 distinct maps.

| Configuration | Guarded CNN-GRU | Map planner | Hybrid | Hybrid mean steps |
| --- | ---: | ---: | ---: | ---: |
| Default | 128/128 | 128/128 | 128/128 | 53.6 |
| Service | 120/128 | 128/128 | 128/128 | 44.0 |
| Vault | 120/128 | 128/128 | 128/128 | 42.3 |
| Cycling | 120/128 | 128/128 | 128/128 | 42.0 |

### Optional PPO fine-tuning

```sh
python -m embodied_ai.finetune_navigation --checkpoint data/checkpoints/nav.pt --output data/checkpoints/tuned.pt --level vault --episodes 64 --dashboard
python -m embodied_ai.eval_navigation --checkpoint data/checkpoints/tuned.pt --level vault --output data/exports/tuned-vault.json
```

The live terminal display shows episode progress, escapes, loss, throughput and estimated time remaining on stderr. The final JSON includes peak memory and the parent checkpoint hash. Each run starts a fresh optimizer, samples only training seeds, scales rewards by 1/100 and makes three clipped PPO passes per episode. Keep the parent checkpoint for comparison. A CPU run on training seeds 1000–1063 changed validation escapes on default, service and vault from 62, 61 and 60 to 61, 62 and 60 out of 64 respectively. This gave no aggregate improvement. Use the original weights unless separate validation supports switching.
