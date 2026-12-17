# Racing project cleanup

Work in order within each section. Keep behavioral fixes separate from performance
work and package moves so that each change can be checked against a known result.
Mark items complete when their checks pass.

The review baseline is `d12a935`. It has 40,001 Python lines under `src/`, 9,251
under `scripts/`, and 16,457 under `tests/`. Track source size separately from
tests and assets. Revisit the proposed 38–42k source and script line range after
identifying the workflows that still need support.

## First pass

The source tree now contains 39,887 Python lines, down 114. The scripts are
unchanged. The regression coverage adds 198 lines under `tests/`.
Across the focused runs, 637 distinct tests passed. One existing legacy vehicle
test skips lateral velocity because that model only projects longitudinal
velocity. The full suite is still pending.

- The three-episode PPO run now completes all three races with two selection
  races. Recovery from step four reaches step eight with both new and simulated
  legacy budgets. Standalone selection reproduces all 80 P1 seed and map pairs.
- The fixed-action comparison matched 504 reset and step digests. P0 used eight
  slots and 32 steps each. P1 used two slots, 40 maps and two steps per map.
  All 60 generated maps matched the Python safe parser and prior provenance.

| Scenario | Transform builds before → after | Unique transform storage before → after | Task setup before → after |
| --- | ---: | ---: | ---: |
| P0, eight slots | 8 → 1 | 244.1 → 30.5 MiB | 2.59 → 1.09 s |
| P1, two slots | 82 → 40 | 885.4 → 442.7 MiB | 0.18 → 0.08 s |

Storage counts each distinct distance array seen after reset once per process.
P1 includes two initial builds in the original build count. Setup excludes the
map cycle. These local timings are single samples. Collecting provenance over
the 60 generated maps took 8.49 s before and 2.41 s after the change.

| Grouped CPU run | Worker startup before → after | Highest worker peak RSS before → after | Steady decisions/s before → after |
| --- | ---: | ---: | ---: |
| PPO | 7.54 → 5.85 s | 1,517 → 1,214 MiB | 681 → 662 |
| MAPPO | 8.20 → 5.67 s | 1,543 → 1,213 MiB | 261 → 265 |

Each run used two workers with four environments each and 512 frames per
batch. Final actor and critic weights matched exactly for both algorithms.
One warm comparison per algorithm showed lower startup time and peak memory.
The steady rates moved in different directions. Repeat on the training host
before drawing conclusions about throughput.

To repeat the grouped CPU comparison, use the same command for each checkout
with a fresh output directory. Run once to warm the compilation caches, then
use the second run for comparison. For MAPPO, change the algorithm to
`mappo` and the step budget to `6144`. The benchmark sets seed 42 and excludes
one warmup update from the steady rate.

```bash
python3 scripts/benchmark_collection.py --matrix final --algorithm ppo \
  --learner-device cpu --layout 2x4x512 --total-steps 12288 --repetitions 1 \
  --source-root "$CHECKOUT" --output-root "$OUTPUT"
```

## 1. Correct training and evaluation

- [x] Reproduce the asynchronous PPO budget bug with three training episodes
  and two selection episodes. Check the run summary and saved training budget.
- [x] Keep the training budget independent of selection. Interrupt a step-based
  run at an update boundary, resume it, and verify the configured step target.
- [x] Handle old step-based snapshots that stored the selection count in
  `n_episodes`. Keep rejecting real changes to the budget or experiment.
- [x] Share the application of fixed selection and final protocols between
  `training/selection.py` and `application/evaluate.py`. Preserve custom
  evaluation and the map overrides used by continual learning probes.
- [x] Compare ordered seed and map pairs for all 80 P1 selection episodes
  with a short horizon. Check that training still shuffles and that per-map
  final evaluation still visits the requested test maps.

## 2. Reduce map startup time and memory

- [x] Give bundle lookup and relative YAML naming one implementation shared
  by the loader, scenario splitter and provenance code. Preserve lookup order.
- [x] Remove the scheduler's redundant map cache. Check revisits after changes
  to YAML, images, centerlines and walls, including same-path replacements.
- [x] Share read-only occupancy data and LiDAR distance transforms across
  environments in one worker. Keep random streams, spawns, schedules, mutable
  metadata and simulator state independent. Release unused assets.
- [x] Verify threshold, inversion, image identity and resolution changes cannot
  reuse stale transforms. Compare seeded P0 and P1 snapshots and task steps.
- [x] Use PyYAML's C safe loader when available with a safe Python fallback.
  Compare parsed data and provenance across all 60 generated maps.
- [x] Measure transform counts and retained bytes for eight P0 slots and a
  full P1 map cycle. Record setup time separately from steady-state throughput.
- [x] Benchmark grouped PPO and MAPPO collection with identical seeds, workers,
  slots, devices and warmup. Compare peak worker memory and steps per second
  using `scripts/benchmark_collection.py`.

## 3. Remove duplication and unused code

- [x] Trace reward rings, heatmaps, overlays, metrics and ticker calls. The
  `RaceEnv` methods populate `RenderRuntimeState`. The adapter forwards them
  to seven empty methods in `render/renderer.py`. No in-tree scenarios or
  training callers use these methods.
- [ ] Check for external callers before retiring any public renderer API.
  Preserve `update_obs`, relative observations, callbacks and the separate
  `add_extension` path for `RewardRingExtension` and `RewardHeatmap`.
- [ ] Remove unused payload construction and compatibility stubs together.
  Check headless startup, RGB frame output, human rendering and callbacks.
- [ ] Replace wildcard physics exports. Keep the package-level `Simulator`
  and `Integrator` imports used by `RaceEnv`. Rename `physics/simulaton.py`
  to `simulation.py` with a migration path for old imports. Update the two
  physics benchmarks, replay validator and geometry, LiDAR and collision tests.
- [ ] Make `pyproject.toml` the single source for local installation pins.
  Check editable installs and CPU/CUDA variants. Keep the HPC lockfile.
- [ ] Consolidate identical file hashing, JSON digest and atomic writing
  functions. Test byte-for-byte digests, failed writes and exclusive creation
  of frozen artifacts. Retain distinct formats where existing hashes differ.
- [ ] Remove stale comments and references to retired APIs as modules change.

## 4. Simplify the trainer

- [ ] Extract profiling state, timers, MPC and hybrid statistics from
  `OnPolicyTrainer`. Let workers use them directly without constructing a
  trainer or a dummy learner. Compare profile keys, enabled and disabled runs,
  action sequences, optimizer state and RNG state.
- [ ] Move serial, process and centralized collector construction and shutdown
  into one resource owner. Keep policy version checks, synchronization, worker
  seeding, thread restoration and failure cleanup.
- [ ] Unify rollout assembly for ordinary updates and the final partial batch.
  Check trajectory boundaries, inactive agents, fixed-only continuation,
  truncation, GAE and distributed ranks with no local samples.
- [ ] Separate logging hooks from recovery and evaluation checkpoint logic.
  Preserve serialized hook names, async queue recovery, best-model scoring
  and the distinction between `latest.pt`, `best.pt` and `final.pt`.
- [ ] Extract training setup, provenance and hook construction from
  `application/train.py`. Keep update cadence and stop decisions in the trainer.
  Exercise scratch, transfer, resume, continual and distributed runs.

## 5. Consolidate configuration, environment and reports

- [ ] Resolve a typed collection configuration once after Hydra and CLI
  overrides. Derive worker counts, slots, devices and batch rounding from it
  in the launcher, trainer and provenance. Check frozen configurations too.
- [ ] Consolidate profiling defaults and validation. Keep task validation
  independent of learner eligibility. Compare resolved PPO and MAPPO scenarios.
- [ ] Move rendering and lifecycle bookkeeping out of `env/RaceEnv.py` into
  existing helpers. Preserve collision, finish and truncation ordering, stable
  snapshots, terminal observations and action ownership.
- [ ] Share per-map grouping and common summaries between checkpoint and
  standalone evaluation. Preserve the different PPO and MAPPO completion
  rules, reward visibility and existing report keys.
- [ ] Separate hierarchical statistics from SVG/CSV generation and multi-seed
  reporting. Compare reports with fixed inputs and retain numerical precision.

## 6. Simplify experiments and imports

- [ ] Inventory Ray Tune, PPO to MAPPO, P1 sweeps, factorial, Phase 2, Unified
  V2 and historical benchmarks. Record active commands, inputs, outputs and
  dependencies. Retire obsolete workflows only after checking replay needs.
- [ ] Move shared completion checks, source identity, stage selection, bank
  parity and scoring into importable modules. Remove imports of executable
  scripts from `src/unified_v2/`. Keep the host scheduler standard-library only.
- [ ] Separate Ray trial execution, recovery and artifact validation. Exercise
  dry runs, failed-trial recovery, manifest validation and Slurm mocks.
- [ ] Leave thin CLI entry points. Verify imports in a fresh interpreter without
  adding `scripts/` to the import path. Preserve pinned execution checkouts.
- [ ] After dependencies stabilize, move related packages under `marl_race`
  incrementally. Check editable installation, CLI, spawned workers, checkpoint
  loading and existing launch commands at each move.

## 7. Make verification cheaper throughout

- [ ] Move shared task doubles, agent constructors, rollouts and checkpoint
  fixtures out of test modules into `tests/support/` or scoped fixtures.
  Replace direct calls between tests with shared helpers.
- [ ] Mark slow training, multiprocessing, GPU and compilation tests. Document
  the fast local command and keep the unfiltered suite available.
- [ ] Compare deterministic traces with `scripts/compare_environment_parity.py`,
  `scripts/compare_gae_parity.py` and `scripts/compare_ppo_optimization_parity.py`
  before changing simulation, returns or optimization.
- [ ] Run the full test suite and record platform-specific skips, performance
  results, remaining risks and source size after each major refactor.
