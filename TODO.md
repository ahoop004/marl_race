# Racing project cleanup

Work in order within each section. Keep behavioral fixes separate from performance
work and package moves so that each change can be checked against a known result.
Mark items complete when their checks pass.

## Scope and order

Simplify training logs and checkpoint writes in Phase 4, separate selection
from final evaluation in Phase 5, and move optional analysis offline in Phase 6.
Run focused correctness checks as each change lands. Defer performance
measurements to Phase 7 and use `8823ca1` as the pre-refactor reference if
quantifying savings. Record the plan and results here.

- Use small local fixtures and read-only samples of existing results. Do not
  submit HPC jobs, run large training experiments or start a new campaign.
  Leave historical artifacts, checkpoints, frozen configurations and pinned
  checkouts untouched. Preserve scheduling, preemption and recovery.
- Keep physics, observations, rewards, policy execution, random streams and
  learning behavior unchanged. Support solo and multi-agent racing, hierarchical
  policies, composition, continual learning and specialist adaptation.
- Derive agents, teams, race formats, maps, geometry labels, specialist banks,
  architectures, algorithms, splits and identifiers from configuration or data.
  Keep experiment-specific analysis outside simulation and training. Reuse
  existing modules, configuration and tests before adding dependencies or tools.

The review baseline is `d12a935`. It has 40,001 Python lines under `src/`, 9,251
under `scripts/`, and 16,457 under `tests/`. Track source size separately from
tests and assets. Revisit the proposed 38–42k source and script line range after
identifying the workflows that still need support.

## First pass

At `0b7c02c` the source tree contained 39,887 Python lines, down 114. The scripts
were unchanged. The regression coverage added 198 lines under `tests/`.
Across the focused runs, 637 distinct tests passed. One existing legacy vehicle
test skips lateral velocity because that model only projects longitudinal
velocity.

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

## Second pass

Phase 3 removed 744 Python lines across `src/` and `scripts/` relative to
`0b7c02c`. The totals are 39,178 in `src/`, 9,216 in `scripts/` and 16,794 in
`tests/`. Only whitespace changed in the moved simulator implementation.

- The full suite ran in seven groups. Of 1,499 cases, 1,492 passed and seven
  skipped. Five require a second GPU, one requires Ray Tune and one covers
  lateral velocity on the longitudinal-only legacy time-to-collision model.
- All six physics benchmark digests matched. Replaying 24 steps each on
  `circle_map` and `Budapest_map` matched the original task outputs and vehicle
  states exactly. The B4 and B5 collision checks matched too.
- Headless training startup left pyglet unloaded. Human mode ran with a hidden
  window. RGB rendering now processes resize events before camera tracking,
  fixing a blank first frame. Later frames matched the original. Both modes
  exercised callbacks, a reward ring and a heatmap with a test reward function.
- The editable install used the local CUDA build of Torch. The CPU build was
  checked against the package metadata. The HPC lockfile stayed unchanged.
- File hashes, JSON identities and atomic writes now share `utils.artifacts`.
  Offline P1 analysis imports with only the standard library and project code.
- The 15 launcher and sweep failures reproduced on `0b7c02c`. Updated the
  fixtures for Slurm resources, preflight reports, job dependencies, timing
  and Git status. Slurm commands were simulated locally.

## Third pass

Phase 4 started with [training log profiles](README.md#training-logs). The
first slice adds 168 Python lines in `src/` and 122 in `tests/` relative to
`8823ca1`. No throughput, memory or storage comparison was run.

- Across focused runs, 639 distinct tests passed and five needed a second GPU.
  Short seeded PPO runs produced identical model, optimizer, scheduler, RNG
  and progress state across all profiles and logging off.
- CPU 2v2 MAPPO runs with process and centralized collection each finished
  six races over three updates. At a two-update interval, the two rows covered
  four and two races. Standard mode wrote no individual episode files.
  Two-rank PPO and MAPPO checks covered one writer and checkpoint recovery.
- CSV, console and a test W&B logger received the same interval record.
  The follow-up checks below cover collection, external logging and recovery.

The [output inventory](reports/training_outputs.md) traces all four paths.
All 71 focused checks passed. A short CPU PPO fixture stopped at step four,
resumed to eight and wrote two updates covering two races each. The async
winner matched the journal at update two with seeds 10042–10043. A standalone
final run loaded that winner by directory, verified its hash and reported
20 races with seeds 20042–20061. The two-step horizon checks data flow only.

The next 114 focused logging, routing, hierarchy and adaptation checks passed.
An interrupted interval restored the update and episode counters without
replaying buffered samples. The next record reached CSV, console and a mock
offline W&B client once. Two-slot Unified CPU runs matched the earlier model,
optimizer, scheduler, RNG, worker streams, exposure and progress in standard,
detailed and off modes and after a stop halfway through training. Both
two-rank collector backends and a short V2 recovery run passed. No uploads
or performance measurements were made.

Logging hooks now live in `loggers/training.py`. The original imports and
serialized recovery and selection hook names remain available. Unified kept
its default preemption cadence. Both uninterrupted and resumed fixtures
wrote latest at updates zero, one and two, with no redundant exit write.
Queue and curriculum changes can still save at the same update. A distributed
test exposed a stale summary on the second rank. Both backends passed after
adding a final writer synchronization. The rerun passed 39 tests with one
CUDA-only skip.

The checkpoint, LoRA, bank and evaluation run passed 163 tests.
The PPO actor export and verified reference each reproduced the original
20 final race records apart from the checked file hash. MAPPO checks covered
shared and independent actors, shared and per-agent LoRA, expanded inputs,
and missing or modified dependencies. A bank using a reference and an
adapter loaded its backbone once and reproduced the original actions.

The trainer comparison against `8823ca1` matched 57 performance keys with
profiling off and 890 with it on. The nine-step CPU fixture matched actions,
actor, critic, optimizer, RNG and progress. MPC and hybrid instrumentation
both counted four warmup and five steady decisions. The collector and learner
run passed 177 tests with 37 CUDA skips. Separate checks verified worker
counter resets, cleanup on startup and shutdown failures, thread restoration
and identical reconstruction for full and partial updates.

A short LoRA transfer stopped after the first four-step task and resumed
through all five. Its source digest, optimizer progress and final checkpoint
matched the curriculum state. A profiled Unified run and a resumed run both
matched the earlier two-slot fixture. Test totals above are per run and
overlap.

The final two disjoint checks passed 222 tests with 12 CUDA skips, including
both distributed backends, asynchronous selection and V2 recovery in a new
attempt. Relative to `8823ca1`, Phase 4 adds 740 Python lines in `src/`
and 569 in `tests/`, with no net change in `scripts/`. The current totals
are 39,918 source, 17,363 test and 9,216 script lines. Performance comparisons
remain scheduled for Phase 7.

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

- [x] Trace reward rings, heatmaps, overlays, metrics and ticker calls.
  The adapter forwarded cached payloads to seven empty renderer methods.
- [x] Check the repository and available remote branches for callers. None
  used the retired APIs. Private callers may need the README migration notes.
  Preserve `update_obs`, relative observations, callbacks and the separate
  `add_extension` path for `RewardRingExtension` and `RewardHeatmap`.
- [x] Remove unused payload construction and compatibility stubs together.
  Check headless startup, RGB frame output, human rendering and callbacks.
- [x] Replace wildcard physics exports. Keep the package-level `Simulator`
  and `Integrator` imports used by `RaceEnv`. Rename `physics/simulaton.py`
  to `simulation.py` with a migration path for old imports. Update the two
  physics benchmarks, replay validator and geometry, LiDAR and collision tests.
- [x] Make `pyproject.toml` the single source for local installation pins.
  Check editable installs and CPU/CUDA variants. Keep the HPC lockfile.
- [x] Consolidate identical file hashing, JSON digest and atomic writing
  functions. Test byte-for-byte digests, failed writes and exclusive creation
  of frozen artifacts. Retain distinct formats where existing hashes differ.
- [x] Remove stale comments and references to retired APIs as modules change.

## 4. Simplify the trainer, logging and checkpoints

### Review logging and evaluation paths

The previous campaign suggests where to look first. Its evaluation histories
occupied about 1,415 MB, or 42 MB with aggregate records alone. Two overlapping
analysis directories contributed to about 721 MB of reports. Standalone
segments accounted for 39,772 of 51,972 trials. Comparing all 61 policies
produced 1,830 pairs per metric. Treat these as historical estimates.

- [x] Trace one update, selection, recovery save and final evaluation from
  producers to files and readers. Inventory duplicate outputs, required fields,
  retention and write frequency. Include `training/hooks.py`, `loggers/`,
  `training/selection.py`, `hierarchical/` and `unified_v2/`.

### Logging and metrics

- [x] Resolve one logging profile through existing Hydra and CLI settings.
  Extend `loggers/metric_policy.py` beyond dashboard filtering. Support minimal
  for sweeps, standard by default, detailed for selected analysis and debug for
  troubleshooting. Allow independent group overrides and logging off. Preserve
  existing `wandb.logging` options, explicit overrides and frozen profiles.
- [x] Gate collection in `RaceTrainingReports`, worker reports and hooks before
  building records or moving tensors to the CPU. By default skip individual
  episode, step and environment histories, reward breakdowns, observation
  vectors, activations, physics histories, detailed worker telemetry, coefficient
  histories, covariance, coactivation and geometry diagnostics. Keep facts
  required by learning, stopping, evaluation gates and recovery.
- [x] Share metric definitions in `metrics/`. Stream counts, sums and valid
  denominators across slots, workers and ranks with bounded memory. Have one
  writer emit a record at a configurable rollout or optimizer-update interval.
  Cover uneven batches, empty ranks and the last partial interval. Avoid
  per-minibatch logs and averaging worker averages.
- [x] Include environment steps, episodes, optimizer updates, mean reward,
  completion, normalized progress, successful lap time, mean speed, collision
  rate, termination counts, wall time and throughput in standard aggregates.
  Include policy/value losses, entropy, KL divergence and clip fraction when
  the learner provides them.
- [x] Enable relevant groups independently for specialist usage, switch frequency,
  decision duration, routing entropy, composition, agent and team performance,
  curriculum, adaptation and learning-rate schedules.
- [x] Send the same aggregate record to console, CSV and W&B. Batch related
  values in one call per destination at the requested cadence. Keep metric
  names stable across workers, environments, episodes and checkpoints. Skip
  external serialization when disabled. Keep offline mode and optional sync,
  with model, artifact and media uploads opt-in.

### Checkpoint storage and recovery

- [x] Separate logging hooks from recovery and evaluation checkpoint logic.
  Keep serialized hook names, async queue recovery and scoring. Use `best.pt`
  for the selected policy, `latest.pt` for recovery and `final.pt` for the final
  training state. Keep selection and recovery independent of log frequency.
- [x] Review `configs/training/unified.yaml`, `CheckpointHook` and exit paths in
  `application/train.py` for repeated writes at the same update. Make step or
  update cadence and milestone retention configurable. Use one distributed
  writer and atomic recovery replacement. Preserve required preemption saves,
  optimizer, scheduler, RNG, progress, hook state and pending evaluations.
- [x] Reuse verified references to frozen backbones and policy checkpoints in
  evaluation and analysis. Support shared and independently trained policies,
  lightweight inference exports and adapter-only exports where applicable.
  Check identity, compatibility and missing or altered dependencies before
  loading. Keep existing checkpoints readable and leave all prior files intact.

### Trainer internals

- [x] Extract profiling state, timers, MPC and hybrid statistics from
  `OnPolicyTrainer`. Let workers use them directly without constructing a
  trainer or a dummy learner. Preserve per-phase decision counts from
  `RaceTrainingReports.decision` and per-batch resets in `worker_collection_report`.
  Compare profile keys, enabled and disabled runs, action sequences, optimizer
  state and RNG state.
- [x] Move serial, process and centralized collector construction and shutdown
  into one resource owner. Keep policy version checks, synchronization, worker
  seeding, thread restoration and failure cleanup.
- [x] Unify rollout assembly for ordinary updates and the final partial batch.
  Check trajectory boundaries, inactive agents, fixed-only continuation,
  truncation, GAE and distributed ranks with no local samples.
- [x] Extract training setup, provenance and hook construction from
  `application/train.py`. Keep update cadence and stop decisions in the trainer.
  Exercise scratch, transfer, resume, continual and distributed runs.

## 5. Consolidate configuration, evaluation and diagnostics

Section 5 removed 147 net Python lines from the Section 4 working tree.
Focused local checks covered frozen PPO and MAPPO, terminal observations,
checkpoint publication and replay, P1 and Ray ranking, and both report formats.
Two three-step CPU races shared a compressed trace file and retained separate
records. The compact winner matched the journal. No campaign or benchmark ran.
Distributed execution, parallel trace publication and the full V2 pipeline
remain untested in this pass.

### Shared configuration and environment

- [x] Resolve a typed collection configuration once after Hydra and CLI
  overrides. Derive worker counts, slots, devices and batch rounding from it
  in the launcher, trainer and provenance. Check frozen configurations too.
- [x] Consolidate profiling defaults and validation. Keep task validation
  independent of learner eligibility. Compare resolved PPO and MAPPO scenarios.
- [x] Move rendering and lifecycle bookkeeping out of `env/RaceEnv.py` into
  existing helpers. Preserve collision, finish and truncation ordering, stable
  snapshots, terminal observations and action ownership.

### Lightweight checkpoint selection

- [x] Share per-map grouping and common summaries between checkpoint and
  standalone evaluation. Preserve the different PPO and MAPPO completion
  rules, reward visibility and existing report keys.
- [x] Extend `training/evaluation_config.py` so selection cadence, trial count,
  maps, starts, opponents, seeds, workers, timeout and checkpoint criterion
  can vary independently. Keep conditions deterministic and representative,
  enforce required map coverage and keep final-test seeds separate.
- [x] Assess an optional V2 setting of 32 trials every 1,228,800 steps against
  80 every 614,400. Check map balance, existing 20-trial overrides, gates and
  budget boundaries first. Keep the proposal local to that experiment and
  preserve the original protocol for frozen runs.
- [x] Update readers before changing writes. `training/selection.py` checks
  seed order, map membership and the winning record against `best.pt`.
  `unified_v2/artifacts.py` derives termination counts from agents. Retain
  the ordered seed and map assignments and aggregate termination counts.
  Test old and new formats with continual probes, P1 scoring, Ray sweeps
  and V2 analysis.
- [x] In `EvaluationCheckpointHook`, persist aggregate and per-map metrics,
  protocol, actual coverage, termination counts, timings, score, policy version
  and snapshot identity. Keep nested `episode_results` transient when needed
  for aggregation or ranking. Omit them from standard `evaluation_history.jsonl`
  and winning metadata. Verify synchronous and async gates, journal replay,
  interrupted publication and resume with the same evaluation inputs.

For a new V2 comparison only, set both the trial count and cadence for the
80-trial families to 32 and 1,228,800. Eight validation maps get four trials
each. Across 12,288,000 steps the initial and budget evaluations bring the
total to 11 × 32 = 352 races, down from 21 × 80 = 1,680. The wider cadence
means fewer chances to select a winner. Keep the 20-trial backbone, LoRA
and full-transfer overrides at 614,400 steps. The 0.95 gates still require
19 of 20. No defaults or frozen protocols changed.

### Final races and optional segments

- [x] Configure final evaluation independently in `application/evaluate.py`
  and the existing protocol resolver. Support checkpoint and opponent choices,
  team compositions, agent counts, map datasets, starts, seeds, trial counts
  and evaluation modes. Prevent final outcomes from influencing selection.
- [x] Store one compact episode record with experiment, scenario, map, seed,
  trial, initial-condition and lineup identifiers, duration, termination reason
  and race outcome. Link it to the agent and team configuration once.
- [x] Link each agent row to its episode. Include agent, optional team, policy
  and checkpoint identity, starting and finishing position, completion,
  normalized progress, lap time, mean speed, collision, track-limit violation
  and timeout. Allow scenario-specific metrics such as overtakes, relative
  progress, win rates and team outcomes without requiring them for solo runs.
- [x] Adapt final report consumers in `scripts/ppo_mappo_pipeline.py`,
  `unified_v2/heldout.py`, `hierarchical/reporting.py` and the V2 upload tool.
  Verify completeness and checkpoint identity for both legacy nested results
  and linked records using local fixtures.
- [x] Make standalone segments opt-in for new general racing evaluations.
  Keep approach, traversal, conditional success, post-exit clearance, isolated
  times, severity comparisons and segment statistics available for targeted
  tests. Derive naturally encountered maneuvers offline from race events or
  traces when available. Report those outcomes separately from trials that
  started at a chosen segment.

Selection and final testing accept separate `spawn`, `map_bundles`,
`opponents` and `no_progress` settings. Under `evaluation.final_test`,
`lineup` replaces fixed vehicles, `agent_teams` assigns teams and
`completion` selects `race` or `policy`. Checkpoint contracts still apply.
Use `utils.artifacts.evaluation_rows` to read either report format.

### Selective traces and geometry

- [x] Keep routine training traces off. Extend `training/evaluation.py` and
  `training/routing_export.py` with independent trajectory, control, routing,
  geometry, interaction, event and physics switches. Make sampling intervals
  configurable for positions, steering, acceleration, velocity and relative
  positions. Record decisions, section entries, contacts, overtakes, switches
  and terminations when they occur. Make per-physics-step capture opt-in.
- [x] Buffer trace writes across episodes into bounded, worker-safe files.
  Reuse compressed Parquet when available and `jsonl.gz` otherwise. Write
  static metadata once and preserve run, trial, episode, agent and time keys
  for joins. Update readers to support both grouped and legacy per-episode data.
- [x] Review `utils/characteristics.py`, `metrics/routing.py` and hierarchical
  reports for fixed label lists and assumptions about specialist names.
  Discover labels from metadata, retain valid annotations, support overlaps
  and new labels, and tolerate absent categories or sidecars. Preserve existing
  policy inputs and keep diagnostic labels out of observations by default.
- [x] Reuse static track metadata and indexes across steps and episodes.
  Invalidate cached entries when the map or annotations change. Skip diagnostic
  lookups when disabled while preserving explicitly configured policy features.

For selective capture set `diagnostics.evaluation_traces` to a mapping
of boolean switches named above. Its optional `intervals` mapping accepts
`position`, `velocity`, `steering`, `acceleration` and `relative_position`
in decisions. Read grouped and legacy files with `training.routing_export.read_traces`.

## 6. Simplify experiments, offline analysis and imports

- [x] Inventory Ray Tune, PPO to MAPPO, P1 sweeps, factorial, Phase 2, Unified
  V2 and historical benchmarks. Record active commands, inputs, outputs and
  dependencies. Retire obsolete workflows only after checking replay needs.

### Offline analysis and comparisons

- [x] Consolidate overlapping `hierarchical/` and `unified_v2/` reports.
  Keep the run manifest, configuration, state, provenance, training aggregates,
  evaluation outcomes and optional traces separate from derived performance,
  compute and parameter-cost summaries and requested statistical comparisons.
  Choose compact formats by volume. Reuse each calculation across outputs.
- [x] Separate hierarchical statistics from SVG/CSV generation and multi-seed
  reporting. Generate figures, heatmaps, trajectory plots, utilization tables,
  geometry analyses, statistical reports and LaTeX tables offline on request.
  Avoid automatic PNG, SVG, HTML and redundant CSV batches. Rebuild reports
  from stored results alone and compare fixed inputs at full precision.
- [x] Replace automatic all-pairs comparisons with requested groups, reference
  policies or explicit pairs. Match seeds and initial conditions. Aggregate by
  map, scenario, agent, team and independent training seed. Preserve within-race
  dependence when estimating uncertainty for agents sharing a race.
- [x] Report paired differences, sample sizes, matched coverage and configurable
  confidence intervals. Offer bootstrap and multiple-comparison corrections
  offline on request. For matched successful lap times, show the eligible
  denominator and retain failed trials in overall outcome rates.

### Workflows and imports

- [x] Move shared completion checks, source identity, stage selection, bank
  parity and scoring into importable modules. Remove imports of executable
  scripts from `src/unified_v2/`. Keep the host scheduler standard-library only.
- [x] Separate Ray trial execution, recovery and artifact validation. Exercise
  dry runs, failed-trial recovery, manifest validation and Slurm mocks.
- [x] Leave thin CLI entry points. Verify imports in a fresh interpreter without
  adding `scripts/` to the import path. Preserve pinned execution checkouts.
- [x] After dependencies stabilize, move related packages under `marl_race`
  incrementally. Check editable installation, CLI, spawned workers, checkpoint
  loading and existing launch commands at each move.


### Section 6 implementation

The [workflow inventory](reports/training_outputs.md#experiment-and-replay-inventory)
lists commands, inputs, dependencies and outputs. Keep all seven workflow
families for replay. The existing CLI paths load `marl_race.experiments`
and the standard-library V2 host. The scheduler policy tracks the extracted
host CLI. Frozen source checks and recorded execution revisions still apply.

[Offline reports](reports/training_outputs.md#offline-reports) share statistics
and export code. V2 writes a compressed summary or held-out source index.
Use `--tables`, `--figures` and `--latex` for additional exports. Supply
`--reference`, `--group` or repeated `--pair` for inference. Matched coverage
and eligible sample counts are separate. Confidence intervals use independent
training seeds where available and otherwise maps, with a single observation
per team and race. Optional Bonferroni correction covers requested pairs per
metric and stratum. Resampling uses the same independent units.

An isolated editable install loaded all ten entry points without adding
`scripts/` to the search path. The host CLI loaded with site packages disabled.
Six stored shards produced 45 held-out metric comparisons for three requested
policy pairs and a LaTeX export. Fixed multi-seed inputs checked incomplete
matches, unequal success counts and both interval methods. Ray and Slurm
verification uses mocks. No live cluster, job submission or campaign was used.

## 7. Make verification cheaper throughout

- [x] Reuse short seeded fixtures across logging off and all four profiles.
  Compare actions, observations, rewards, RNG, optimizer state and final
  weights. Check streaming metrics against detailed records, including
  unsuccessful trials. Assert disabled diagnostics never collect or serialize
  payloads and each distributed interval produces one aggregate.
- [x] Exercise selection, final reports and recovery with old and compact
  records. Check identical winners and gates for fixed inputs, checkpoint
  identity, async interruption and resume. Verify episode-to-agent joins
  for solo, 1v1 and 2v2, plus hierarchical, continual and adaptation cases.
- [x] Toggle each trace category independently. Check sampling, event counts,
  parallel joins and file ownership. Exercise new, overlapping and missing
  labels, changed annotations and expanded specialist banks. Verify offline
  analysis on historical and compact fixtures without simulation or training.
- [x] When profiling is useful, use small seeded runs to rank repeated
  reductions, device transfers and synchronization, tensor/NumPy/Python
  conversions, deep copies, serialization, growing histories, metadata reads,
  small files, flushes and duplicate writes across workers.
- [x] Before reporting savings, compare a separate checkout of `8823ca1` with
  the revised code using identical seeds, work, warmup, worker layout and
  hardware. Tabulate training decisions/s, evaluation episodes/s,
  peak memory, logging time, checkpoint writes per update, checkpoint bytes,
  file count and total output bytes before and after. Report savings from
  evaluating less often separately from changes in evaluation throughput.
- [x] Move shared task doubles, agent constructors, rollouts and checkpoint
  fixtures out of test modules into `tests/support/` or scoped fixtures.
  Replace direct calls between tests with shared helpers.
- [x] Mark slow training, multiprocessing, GPU and compilation tests. Document
  the fast local command and keep the unfiltered suite available.
- [x] Compare deterministic traces with `scripts/compare_environment_parity.py`,
  `scripts/compare_gae_parity.py` and `scripts/compare_ppo_optimization_parity.py`
  before changing simulation, returns or optimization.
- [x] Run the full test suite and record platform-specific skips, performance
  results, remaining risks and source size after each major refactor.

### Section 7 verification notes

Use `python3 -m pytest -q -m 'not slow and not multiprocessing and not gpu and not compilation'`
for a local pass. Run `python3 -m pytest -q -rs` for all cases. The five logging
settings share one fixture. Existing recovery, distributed and trace fixtures
cover durability and aggregation. Shared constructors and doubles now live in
`tests/support/`. The O7 benchmark retains a fallback for historical checkouts.

The three parity scripts used historical revision `71a3e0f` without modifying
it. The GAE probe now observes grouped tensors before optimizer-only filtering.
All nine CPU and CUDA cases stayed within tolerance, with maximum absolute
error 1.38e-6 or less and 409,600 unique ordered samples. CPU PPO minibatch
order matched, Adam state restored exactly and the largest post-update
parameter difference was 7.46e-9 or less. The historical environment diverged
at decision zero on all three traces, with 16 reward-probe differences,
10 configuration differences and no lap-probe differences. Replaying the
same inputs at `8823ca1` gave exact trace, observation-contract, reward and
lap-probe agreement with the revised code. Only the logging and checkpoint
configuration sections differed after normalizing checkout paths.

### Matched local measurement

Compared a detached `8823ca1` checkout with the Section 6 code on the same
Ryzen 5 5600G core, Python 3.12, one CPU thread, one collector and one
environment. Each fresh process warmed up for 64 decisions before a separate
192-decision run of `ppo_lap_completion_pretrain.yaml`. Both used seed 42,
64 frames and steps per update, batch size 32, one epoch, 8-unit actor and
critic hidden layers, training horizon 8 and evaluation horizon 4. Recovery
and selection ran every 64 decisions with evaluation seeds 10042 and 10043.
Stage and service timers were on, W&B off and local logging at each revision's
defaults. Reported decisions/s includes evaluation and checkpoint services.
Evaluation episodes/s uses only the evaluation service timer.

| Measurement | `8823ca1` | Revised |
| --- | ---: | ---: |
| Training decisions/s | 271.37 | 260.24 |
| Evaluation episodes/s | 149.06 | 135.68 |
| Process peak RSS including warmup, KiB | 1,334,156 | 1,335,492 |
| Logging time, ms | 9.06 | 2.19 |
| Checkpoint time, ms | 26.12 | 29.87 |
| Checkpoint writes per update | 5/3 | 5/3 |
| Checkpoint bytes written including replacements | 341,948 | 341,564 |
| Checkpoint bytes retained | 172,396 | 171,244 |
| Files retained | 11 | 8 |
| Total output bytes | 284,946 | 264,044 |

All three selection scores, per-map outcomes and winning update 1 matched
at full precision. So did the final model, optimizer, scheduler, RNG and
progress state in `latest.pt`. Both ran six evaluation episodes, giving zero
savings from reduced evaluation frequency. Logging time fell 75.8% and output
bytes fell 7.3%. Training and evaluation rates were 4.1% and 9.0% lower in
this sample. Both timed runs took under a second. Treat the rates as noisy
local observations and leave cluster scaling and long-run memory open.

A CPU profile of the warmup put recursive deep copies first among the
inspected operations (16.42 to 16.10 ms self time), ahead of writes
(2.38 to 1.39 ms), sums (1.09 to 1.19 ms), means (0.51 to 0.40 ms) and
tensor-to-NumPy calls (0.34 ms each run). Flushes fell from 22 to 20.
CUDA synchronization and multi-worker contention were outside this timing
fixture. The selection journal shrank from 23,626 to 14,347 bytes.

### Verification and size

One unfiltered run collected 1,529 cases in 22 minutes. It passed 1,514,
skipped seven and flagged eight failures. All eight passed on focused reruns,
including the report readers loaded during the refactor. Three additional
V2 extension and source-drift checks passed. Five skips require a second
CUDA device, one requires Ray Tune, and the legacy longitudinal TTC model
does not support the remaining geometry case. Live Ray, Slurm and multi-GPU
operation remain unverified. The pin check reads the Git objects for
`096f3b3`, whose seven file hashes still match the original approval digest.
Use a checkout containing that history when running the suite.

Count Python lines under each directory, including package moves and test
support. The production column combines source and scripts.

| Revision | Source | Scripts | Production | Tests |
| --- | ---: | ---: | ---: | ---: |
| Pre-refactor `8823ca1` | 39,178 | 9,216 | 48,394 | 16,794 |
| Section 4 `350ece2` | 39,918 | 9,216 | 49,134 | 17,363 |
| Section 5 `58a4857` | 39,765 | 9,218 | 48,983 | 17,364 |
| Sections 6 and 7 | 44,728 | 4,030 | 48,758 | 17,585 |

These sections removed 225 production lines and added 221 test lines.
Production remains 364 lines above the pre-refactor checkout and above the
proposed 38–42k range. Retain the replay and recovery workflows until an
independent retirement decision is made.
