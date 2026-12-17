# Simplify the repo for new racing experiments

**Goal** — Change datasets, specialists, seeds, evaluation protocols and compute
profiles through configuration. Keep one supported implementation for each
workflow and remove obsolete code as its callers move over.

## How to verify changes

- Use existing tests and fixtures. Update or parameterize a shared check when
  behavior varies by configuration. Avoid a new test file, fixture or snapshot
  for every experiment.
- Check general rules such as complete dependencies, disjoint held-out splits
  and matching checkpoint identities. Keep study-specific counts in the preset.
- Delete tests that only exercise removed behavior. If a test also checks a
  current guarantee, retain that part. Add a new test only for an important
  gap that an existing check cannot reasonably cover.
- Use local plan generation and existing CPU smoke runs for one-off variations.
  Run the relevant tests after each change and the fast suite before merging.

## 1. Retire obsolete interfaces first

- [x] Remove the misspelled simulator import and migrate callers to
  `physics.simulation`. Use the installed Unified V2 CLI in the Stage A check.
- [x] Require explicit agent ownership and nested `environment.spawn` settings.
  Use `network.actor_hidden_dims` and `network.critic_hidden_dims` for separate
  widths. All 45 scenario files resolved to the same roles and environment
  constructor arguments before and after migration.
- [x] Default missing logging profiles to `standard`. Send race events once
  per worker batch and remove the per-transition transport and its tests.
- [x] Require current optimizer, scheduler, budget, behavior and map metadata
  for recovery. Make per-map evaluation explicit. Document the supported
  settings and the pre-cleanup checkout in `README.md`.
- [x] Review the bundled models. All nine use combined-slip physics and five
  specialists use MLP LoRA. Retain the MLP layout, the historical PPO study
  and the separate vehicle model used for physics comparisons. The bundled
  circle recovery checkpoint already predates the current LiDAR version.
- [x] Retire PPO-to-MAPPO pipeline schema 1 and reconstruction of missing
  launch manifests. Keep fixed allocation checks for the separate HPC matrix.
- [ ] Check remaining offline report readers before retiring historical
  report formats. Make these changes alongside the reporting work in Phase 3.
- [ ] Remove obsolete launch scripts, configurations and their dedicated tests
  as each runner migrates in Phase 6. Leave historical data untouched.

Phase 1 verification on 2026-12-17 used the existing fast suite in groups
(1,279 passed, 2 skipped after rerunning the corrected Stage A group).
Four additional recovery checks passed, including a multiprocessing restart.
The 33 launcher and matrix checks passed again after the manifest cleanup.

## 1a. Keep experimental choices configurable

Retain both vehicle models, LoRA and scratch training. Remove compatibility
code only after checking whether a supported experiment still uses it.

- [x] Select actor observations and longitudinal actions through shared presets.
  Keep the existing scenario defaults and validate controls against the vehicle.
- [x] Select MAPPO critic features independently of the actor and rewards.
  Check layout identity on restore, including equal-width layouts.
- [x] Sweep the three groups using the existing runner and shared checks.
  See [the CPU grid](scripts/sweeps/mappo_ablations_cpu.yaml).
- [x] Separate chassis parameters from dynamics and compare models with
  matched mass, geometry, initial conditions and equivalent speed commands.
- [x] Split ego features from track preview for finer observation comparisons.
  Keep both selectable with LiDAR and optional neighbors.
- [ ] Add steering-rate control if a study requires it.
- [ ] Run multi-seed comparisons at a training budget sufficient for evaluation.
  Keep maps, opponents and evaluation seeds fixed across conditions.

## 2. Make datasets and specialist banks configurable

- [x] Move split sizes, family names, curriculum order and circle-only rules
  out of `src/core/map_selection.py` into dataset and study presets. Keep
  manifest hashes, file checks, unique IDs and split validation shared.
- [x] Select maps by manifest metadata in `src/unified_v2/plan.py`. Derive
  training pairs, bank dependencies and adapter order from one ordered list
  of specialists. Remove filename matching and fixed five-skill loops.
- [x] Update the existing `test_matrix` in `tests/test_unified_v2.py` to
  compare bank dependencies with the planned LoRA jobs. Dry-run three and
  six specialists to confirm planning succeeds and the bank waits for all jobs.

The default plan retains five specialists. Local three- and six-specialist
plans produced 99 and 111 jobs. Both temporary banks passed one-hot parity
and completed a simulation step with each of the six adaptive policies.
The sixth family used relabeled rows in a temporary manifest to check that
membership follows metadata regardless of filename.

## 3. Derive evaluation and reporting from the frozen plan

- [ ] In `src/marl_race/experiments/ppo_mappo_pipeline.py`, derive trial counts,
  network labels, source identities, actor IDs and comparison groups from the
  plan and checkpoint metadata. Remove fixed seed and baseline paths.
- [ ] Validate seeds, maps, episode counts, laps and horizons against each
  planned evaluation. Reject missing or duplicate results. Keep final tests
  separate from checkpoint selection.
- [ ] Move shared curve scoring from `p1_sweep_analysis.py` into
  `src/marl_race/analysis/`. Remove duplicated scoring and fixed coverage
  assumptions from report readers.

## 4. Separate training behavior from study names

- [ ] Replace checks for `ppo-unified-v1`, `phase2` and `pipeline` in shared
  training code with explicit recovery, seeding, collection, curriculum,
  numerical validation and telemetry settings. Migrate active presets together
  and delete the old dispatch branches.
- [ ] Move P0 naming and source eligibility into study validation. Keep
  checkpoint identity, action and observation checks shared. Use existing
  resume checks to verify worker state and random streams.

## 5. Define experiments and compute profiles in configuration

- [ ] Move Unified V2 stages, methods, selectors, durations and evaluation groups
  into a study preset. Expand jobs deterministically and validate dependencies,
  source identities, cycles and matched comparisons before submission.
- [ ] Separate local and Slurm execution profiles from study settings. Replace
  global 192-slot and 64-environment requirements with resource and batch
  alignment checks. Keep exact values in studies that require them.
- [ ] Compare the current plan with a smaller local variation using two training
  seeds and fewer specialists. Check that changing placement alone preserves
  study settings and flags incompatible resume conditions.

## 6. Consolidate runners and delete superseded paths

- [ ] Compare Phase 1, Phase 2, PPO-to-MAPPO, Ray and Unified V2 workflows.
  Move shared planning, artifact verification, retries and recovery into one
  implementation. Keep backend-specific launch details isolated.
- [ ] Migrate one workflow at a time. Remove replaced runners, CLI wrappers,
  duplicate analysis code and redundant tests in the same change. Update
  launch examples and HPC scripts to use the supported commands.
- [ ] Document one end-to-end example in `README.md` showing how to adapt a
  study through configuration and inspect the resolved plan.

## 7. Extend only when a study needs it

- [ ] Consolidate PPO and MAPPO policy, learner and evaluator selection when
  adding another algorithm would otherwise duplicate dispatch logic.
- [ ] For a new team format, define scoring, termination and reward attribution
  together. Keep 2v2 restrictions on rewards that require those semantics.

## Done when

- [ ] A smaller study can run locally through training, resume, evaluation and
  reporting using only configuration changes and existing verification tools.
- [ ] Retired workflows have no remaining callers, aliases, documentation or
  dedicated tests. The retained tests cover supported behavior.
- [x] Run the repository’s fast suite and record any remaining failures.
  After the chassis and observation changes, 1,282 passed and 2 skipped
  across groups. Five additional physics parity checks passed. All 45
  scenarios retained their roles and environment arguments. A local 16-way
  grid varied chassis, LiDAR with ego or preview, critic state and actions.
  Preflight used the Ray test stand-in. Each trial trained on CPU for eight
  steps and saved checkpoints.
