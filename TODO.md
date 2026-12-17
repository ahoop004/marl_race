# Simplify experiment setup and parallel deployment

A new experiment using supported components should need only configuration.
Keep one workflow from planning through reporting. Remove old experiment code
as soon as its last caller moves over. Preserve historical data and checkpoints.

## Target workflow for a new experiment

1. Start from a minimal example. Choose a scenario, dataset, parameters to vary,
   seeds, budgets, dependencies and evaluation settings.
2. Select an execution profile. Preview the expanded trials, dependencies,
   output paths, resources per job and maximum concurrency.
3. Validate and freeze the plan. Run a small local check in a separate output
   directory before submitting the full plan.
4. Launch locally or on Slurm. Monitor queued, blocked, running, failed and
   completed jobs. Resume unfinished work from the same plan.
5. Verify evaluation coverage and generate one report from the completed jobs.

## 1. Consolidate configuration and execution

- [x] Retire Unified V2, numbered study runners, dedicated wrappers and presets.
  Keep reusable launch and scheduling code in `src/marl_race/execution/`.
- [x] Centralize scenario and sweep YAML under `configs/`. Resolve generated
  map families from the dataset manifest. Use named training and curriculum
  presets for worker recovery, rehearsal and progression.
- [x] Keep the PPO-to-MAPPO workflow in its existing script with stage
  settings under `configs/`. Share trial keys and dependency validation.
- [x] Replace the lettered composition sweeps with one grid over Hydra
  distributions and schedules. Remove study-specific Ray flags and ID parsing.
- [x] Remove the historical parity, replay and optimization audit scripts.
  Retain shared physics instrumentation tests and the serial benchmark.
- [x] Use the shared Slurm launcher for circle pretraining. Remove hardcoded
  W&B entities, partitions, accounts and QoS from shared presets and jobs.
- [x] Move collection layouts and HPC suite definitions into configs. Drop
  historical checkout comparisons, profile aliases and the shell wrapper.
- [x] Share workload counter and timing readers across benchmark reports.
  Remove the chart that selected profiles by historical experiment names.
- [x] Centralize runtime selection and optional site modules in the shared
  runtime launcher. Preserve native, CRUN and Apptainer execution.
- [x] Verify matrix and transfer results against frozen trial identities,
  rejecting missing, duplicate, unexpected or misattributed trial outputs.
- [x] Apply the same coverage checks to standalone Ray reports and keep
  held-out evaluation separate from checkpoint selection.

## 2. Deploy jobs in parallel

- [x] Preview independent work queues, CPU capacity and output paths. Support
  concurrent local CPU tasks and multiple queued items per Slurm CPU node.
- [x] Define local and Slurm profiles with CPU, GPU and memory requirements
  per job, allocation limits and a concurrency cap. Account for collector and
  evaluation workers. Report how many jobs fit and why a job cannot fit.
- [x] Separate CPU task counts from collector layout. Keep scenario evaluation
  settings and use CPU capacity and batch alignment for automatic sizing.
- [x] Share resource accounting between Ray and the native launcher, including
  per-worker threads, evaluation services and CPU reservations.
- [x] Claim ready jobs across local or Slurm tasks. Verify parent artifacts,
  block failed branches and publish one training summary per successful run.
- [x] Reconcile active scheduler jobs and unify retry behavior with Ray.
  Isolate logs and checkpoints by attempt.
- [x] Allow compatible changes to placement and concurrency on resume. Preserve
  trial identity and reject changes that invalidate rollout sizes, batch
  semantics, worker state or random streams.

## 3. Verify and document the workflow

- [x] Run two local CPU jobs in parallel. Interrupt one after a checkpoint,
  resume with one task and verify the other job stays complete.
- [x] Extend the local check to a dependent job. Verify it waits for both
  artifacts and each expected result appears exactly once.
- [x] Run the README example in a clean local copy. Simulate two Slurm ranks
  and check preview keys, launch counts and dependency order.
- [ ] Verify resource limits, submission, monitoring and recovery with a
  small multi-node Slurm run.
- [x] Document one config-driven example for preview, launch and resume.
- [x] Search for retired commands, imports and keys. Extend existing tests where
  possible and run the fast suite before merging.
