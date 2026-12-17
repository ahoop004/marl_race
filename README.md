# MARL racing

Reinforcement learning experiments for racing.

Start with [the parallel example](#launch-experiments-locally-or-on-slurm).
Copy [its scenario](configs/scenarios/parallel_example.yaml) into
`configs/scenarios/`, choose a base scenario in `defaults`, and set the
budget and jobs. Shared Hydra groups live in `configs/`. Ray search spaces
live in `configs/sweeps/`. Use the original checkout for historical plans
that reference retired commands or configuration paths.

For fast local feedback, use the first command. The second runs the full suite.

```bash
python3 -m pytest -q -m 'not slow and not multiprocessing and not gpu and not compilation'
python3 -m pytest -q -rs
```

Physics baseline for the F0–F2 geometry correction: `origin/multiNode` at
`7d65c76fadff9081ce59c4a42c7400b892adc92e`. The default
`combined_slip_st` v2 / MF6.1 vehicle uses RK4 with 0.0025 s maximum substeps
and a 0.05 s simulation step (0.01 s in the standalone simulator). The 3.47 kg
chassis measures 0.50 × 0.27 m, with axles at +0.15875 / −0.17145 m and a wheel
radius of 0.058 m. The legacy preset keeps its 0.32 × 0.225 m footprint and v1
dynamics. Run provenance records the geometry and collision version (2) and
map LiDAR version (4) separately.

## Local installation

From the repository root in a Python 3.12+ environment, run
`python -m pip install -r requirements.txt` for an editable install with tests.
`pyproject.toml` pins the dependencies. The Torch pin accepts CPU and CUDA
builds of the same release. The HPC container uses its own lockfile.

Import `Simulator` and `Integrator` from `physics`. The simulator module is
`physics.simulation`. Import lower-level helpers directly from
their defining modules, such as `physics.collision_models`.

## Scenario settings

Set `trainable: true` for each learner and `trainable: false` for each fixed
controller, including replacement opponents. Use `network.actor_hidden_dims`
and `network.critic_hidden_dims` for separate layer widths.

Keep starting conditions under `environment.spawn`. For example, this team
configuration samples named points without assigning the same point twice.

```yaml
environment:
  spawn:
    enabled: true
    allow_reuse: false
```

For centerline starts, see [the solo preset](configs/scenario/solo_lap_completion.yaml).
Use `spawn.points` for named positions or `spawn.start_poses` for coordinates.
A final evaluation runs the configured episode count across all maps by
default. Set `evaluation.final_test.per_map=true` to run that count on each map.

## Observation, state and action ablations

Use one Hydra override per variable. This example removes neighbor observations
from the MAPPO actors, removes centerline features from the critic and commands
wheel speed directly. Drop any override to retain that scenario default.

```bash
python3 run.py --scenario configs/scenarios/mappo_2v2_completion_scratch.yaml \
  --set observation=solo --set state=no_centerline --set action=wheel_speed \
  --resolve-config
```

- **Actor observations** — `lidar` has 108 inputs, `vehicle_track` has 50,
  `solo` combines both (158) and `team` adds neighbors for 2v2 (192).
  To isolate the two parts of `vehicle_track`, use `lidar_ego` (118) or
  `lidar_preview` (148). Ego includes heading error and lateral offset along
  with vehicle and control state. Preview contains upcoming curvature and
  width. To keep neighbors, select `observation=team` and add
  `--set ++observation.observation.frenet_vehicle_track.features=ego` or
  change `ego` to `preview`. The CNN needs LiDAR and at least one Frenet
  block. For LoRA transfer, match the source actor's driving inputs and actions.
- **MAPPO critic state** — `full` includes physical, lifecycle and centerline
  features (68 values for four cars). Use `no_lifecycle` or `no_centerline`
  for 48 values, or `physical` for 28. These settings leave rewards, masks,
  actor observations and simulation unchanged. PPO uses a local critic.
- **Actions** — Steering remains an angle. With `vehicle=combined_slip`,
  use `action=wheel_acceleration` to change the wheel speed target at up to
  100 rad/s² or `action=wheel_speed` to set it directly in rad/s.
  With `vehicle=default` (legacy single-track), use `action=direct` for a
  speed target in m/s or `action=acceleration` to change it at up to 9.51 m/s².
  Set `environment.friction=null` for this model and use `observation=lidar`
  or set `observation.observation.frenet_vehicle_track.wheel_speed_source=rolling_estimate`
  for observations with vehicle features.

### Compare dynamics on the same chassis

| Chassis | Mass | Length × width | Default for |
|---|---|---|---|
| `f1tenth` | 3.47 kg | 0.50 × 0.27 m | `vehicle=combined_slip` |
| `compact` | 3.74 kg | 0.32 × 0.225 m | `vehicle=default` |

Both chassis also specify yaw inertia, axle distances and center-of-mass
height. Pin `chassis` when switching dynamics. For example, resolve both
models with the same footprint, LiDAR inputs, nominal grip and seed.

```bash
python3 run.py --scenario configs/scenarios/ppo_serial_profile.yaml --resolve-config \
  --set chassis=f1tenth --set observation=lidar --set environment.friction=null \
  --set experiment.seed=42 --set vehicle=combined_slip --set action=wheel_speed
python3 run.py --scenario configs/scenarios/ppo_serial_profile.yaml --resolve-config \
  --set chassis=f1tenth --set observation=lidar --set environment.friction=null \
  --set experiment.seed=42 --set vehicle=default --set action=direct
```

Steering limits, actuators and tire forces still depend on the dynamics.
For a matched open-loop comparison, send the same steering angle within
both limits and convert the target speed in m/s to wheel rad/s by dividing
by `wheel_actuators.wheel_radius`. Identical normalized actions can produce
different targets. Older legacy checkpoints may lack required physics metadata.

Use `compose_vehicle("combined_slip", chassis="compact")` from
`core.configuration` for standalone simulation. Vehicle YAML files now
require Hydra composition. Ray grids can also vary `chassis` as a choice
alongside `observation`, `state` and `action`.

With Ray installed, validate the [eight-trial CPU grid](configs/sweeps/mappo_ablations_cpu.yaml)
before training. Its eight steps per trial and single seed only check execution.

```bash
python3 scripts/ray_tune_trials.py --sweep-spec configs/sweeps/mappo_ablations_cpu.yaml --preflight-only
```

## Local PPO and MAPPO

Run these commands from the repository in the project’s Python environment.
Add `--set execution.params.device=cpu` for CPU learning, or
`--set execution.params.device=cuda` for GPU learning. Add `--resolve-config`
to inspect a scenario and its overrides before training.

```bash
# Solo PPO pretraining
python run.py --scenario configs/scenarios/ppo_lap_completion_pretrain.yaml \
  --output-dir outputs/pretrain

# PPO full fine-tuning on the transfer map set
python run.py --scenario configs/scenarios/ppo_lap_completion_transfer.yaml \
  --checkpoint outputs/pretrain/best.pt --output-dir outputs/transfer

# MAPPO from scratch
python run.py --scenario configs/scenarios/mappo_2v2_completion_scratch.yaml \
  --output-dir outputs/mappo_scratch

# MAPPO transfer with per-agent LoRA
python run.py --scenario configs/scenarios/mappo_2v2_completion_lora.yaml \
  --pretrained-actor outputs/pretrain/best.pt --output-dir outputs/mappo_lora
```

Use `ppo_lap_completion_transfer_3lap.yaml` for the three-lap transfer preset.
Use `mappo_2v2_completion_pretrained.yaml` or
`mappo_2v2_completion_pretrained_shared.yaml` with `--pretrained-actor` to
fine-tune independent actors or a shared actor. The historical PPO baseline
uses `ppo_historical_reproduction.yaml` and stops after 12.288M decisions on
the original 120M-decision learning-rate schedule.

Use `--resume RUN_DIR` to continue from `latest.pt` with the same budget and
behavior versions. Map LiDAR v4 interpolates beam directions across the full
circle. Hybrid traffic braking v2 scales the extra clearance buffer at low
relative speeds. To reuse weights from an earlier behavior version, start a
new transfer run with a separate output directory. Recovery requires matching scenario settings,
behavior versions, map asset hashes, budget, optimizer contract and scheduler
state. To resume a run that saved flat spawn fields or older recovery metadata,
use its original checkout. Revision `641a6d4` is the last revision before
this configuration cleanup. Keep the run's original artifacts intact.

For checkpoint evaluation,
pass `--eval --eval-protocol final --checkpoint RUN_DIR` with the training
scenario and its task overrides. Evaluation prefers `best.pt` and falls back
to `final.pt` for completed runs without a selection checkpoint. The selection
and final protocols use the scenario’s configured maps and seeds.

### Checkpoints and evaluation exports

`latest.pt` holds restart state, `best.pt` holds the policy selected on
validation races and `final.pt` holds the policy at the end of training.
Use `checkpoint.every_steps` or `checkpoint.every_updates` to set the recovery
interval. Set either to `null` to disable that trigger. The recoverable PPO preset saves every
update by default. Logging frequency has no effect on these saves.

Use `--set 'checkpoint.milestones=[10000,20000]'` to retain two additional
restart files, or `--set 'checkpoint.milestones=[]'` to retain none. The first
completed update reaching each threshold saves `step_<threshold>.pt` with
the actual progress. Multiple triggers share one replacement of `latest.pt`.
Queue changes, curriculum transitions and a controlled stop can require
additional saves. Changing the list leaves existing files in place.

To create an evaluation export, choose a new output path and run one of
these commands from the repository root.

```bash
PYTHONPATH=src python -m application.checkpoints RUN_DIR actor.pt
PYTHONPATH=src python -m application.checkpoints RUN_DIR policy_ref.pt --kind reference
PYTHONPATH=src python -m application.checkpoints LORA_RUN_DIR adapter.pt --kind adapter
```

Pass the new file to `--eval --checkpoint` with the matching scenario.
An actor export includes the trained actor and its routing and model contracts.
A reference points to the full policy checkpoint. A LoRA adapter export
includes the learned changes and references the original PPO backbone.
Use `--backbone PATH` at export time if that checkpoint moved. Referenced
files must remain at their relative paths and match their saved SHA-256
hashes. Keep the original training files for resume and transfer.

### Training logs

New runs use `logging.profile=standard` and write `update_metrics.csv` once
per training update. To log every fifth update, append
`--set logging.every_updates=5` to a training command. To keep individual
race records, add `--set logging.profile=detailed`.

| Profile | Default training output |
| --- | --- |
| `off` | No routine training metrics or W&B session |
| `minimal` | Progress counters, elapsed time and throughput |
| `standard` | Minimal output plus learner statistics and completed-race aggregates |
| `detailed` | Standard output plus individual episode records |
| `debug` | Detailed output plus available physics data and telemetry by worker and rank |

Each interval combines completed races across workers and ranks. Reward is
averaged per race, speed per valid learner sample and lap time per valid lap.
Progress is the fraction of the configured lap target earned by each learner,
clipped to the range from zero to one. Completion includes only learners
eligible to finish.
Learner statistics describe the last update in the interval. Normal shutdown
writes a final partial interval. An abrupt stop can lose buffered metrics.

Set `logging.episodes`, `logging.physics_episodes` or `logging.telemetry`
to `true` or `false` to override an enabled profile. Use `null` for its default.
Explicit W&B episode metrics can request episode details independently of
local files. Set `logging.episodes=false` to suppress both. Omitting the profile
selects `standard`. The configuration snapshot, run
summary, evaluation schedule and recovery checkpoints remain available with
logging off.

To report switch frequency without individual race files, add
`--set logging.groups.switches=true` to a standard run. The other optional
aggregate groups are `specialists`, `duration`, `routing_entropy`, `composition`,
`geometry`, `agents` and `team`. Debug enables all of them. Scenarios with
`diagnostics.training_aggregates=true` also enable applicable routing and
geometry groups in standard and detailed runs. Each group accepts an explicit
`false`. Use `curriculum`, `adaptation` and `learning_rate` under the same
prefix to control progress and dashboard metrics. Curriculum gates and
selection records still retain the data needed to verify results.

Use `--set wandb.mode=offline` with W&B enabled to keep a run local. Sync a
chosen run later with `wandb sync <offline-run-directory>`. Training sends
scalar updates through the configured W&B filters. Uploads of checkpoints,
artifacts and media require a separate action.

### Hierarchical policies

Start with [the hierarchical scenario](configs/scenarios/ppo_hierarchical.yaml)
or [the composition scenario](configs/scenarios/ppo_hierarchical_composition.yaml).
The [hierarchical configuration group](configs/hierarchical/) defines the skill
bank and selector. The [composition sweep](configs/sweeps/hierarchical_composition.yaml)
crosses four distributions with two schedules. Each schedule sets the decision
interval, collector layout and batch sizes. Adjust the choice lists to narrow
the grid. For a small CPU example use [the smoke sweep](configs/sweeps/hierarchical_ray_smoke.yaml).

Set model options in the sweep's `fixed_overrides`. For example, to learn
decision durations with a per-decision cost, use the following settings.

```yaml
fixed_overrides:
  - ++hierarchical.duration_mode=learned
  - ++hierarchical.regularization.decision_cost=0.0005
```

Use a distinct `experiment_id` for each new sweep and follow the
[Ray launcher instructions](#ray-tune-sweeps).

## Ray Tune sweeps

Run from a clean, reviewed checkout with Ray 2.60.1 (`ray[tune,default]`) in the
project’s Python environment. Add `--preflight-only` to validate the sweep on
CPU without starting Ray or training. A local cluster starts automatically. Set
`RAY_ADDRESS` to connect to an existing cluster with the same checkout,
environment, and shared output paths on its workers.

```bash
# Local CPU-only smoke sweep (two CPUs per trial)
CUDA_VISIBLE_DEVICES='' python scripts/ray_tune_trials.py \
  --sweep-spec configs/sweeps/architectures_cpu_smoke.yaml

# Local GPU sweep (use 0 for one GPU, or 0,1 for two)
CUDA_VISIBLE_DEVICES=0,1 python scripts/ray_tune_trials.py \
  --sweep-spec configs/sweeps/ppo_lr_smoke.yaml
```

Submit one Slurm task per node and set the CPUs available to each Ray node
with `--cpus-per-task`. Use a per-node GPU request such as `--gres=gpu:2`, or
omit the GPU request for a CPU-only sweep. These examples use the same
sweep as the local GPU example. Choose the partition, account and matching QoS
at submission. The examples use `SLURM_ACCOUNT`, `SINGLE_PARTITION` and
`SINGLE_QOS` from your shell. Set `VENV` for a shared Python environment and `CRUN` when using a
container wrapper. See [runtime selection](#runtime-selection) for site setup.

```bash
# One node, two GPUs on the reserved partition
sbatch --partition=${SINGLE_PARTITION} --account=${SLURM_ACCOUNT} --qos=${SINGLE_QOS} --time=01:00:00 \
  --nodes=1 --ntasks-per-node=1 --cpus-per-task=16 --gres=gpu:2 \
  scripts/hpc/ray_tune.sbatch --sweep-spec configs/sweeps/ppo_lr_smoke.yaml

# Two nodes, one GPU per node on the public partition
sbatch --partition=gpu --account=${SLURM_ACCOUNT} --qos=normal --time=01:00:00 \
  --nodes=2 --ntasks-per-node=1 --cpus-per-task=8 --gres=gpu:1 \
  scripts/hpc/ray_tune.sbatch --sweep-spec configs/sweeps/ppo_lr_smoke.yaml
```

Tune schedules each trial on one node, up to the sweep’s `max_concurrent_trials`.
A sweep can use `deployment: local` or another [deployment profile](configs/deployment/)
in place of both `max_concurrent_trials` and `resources_per_trial`. For explicit
resources, use e.g. `resources_per_trial: {cpu: 2, gpu: 0, memory_mib: 4096}`.
The available resources on each Ray node can further limit concurrency.

For the GPU example, one GPU runs trials sequentially and two GPUs can run two
trials at once when each has six CPUs available. Use `--trial-timeout 0` for
long runs that need to disable the per-attempt timeout. Slurm nodes must have
matching usable CPU and GPU counts. `attempts/<job-id>/allocation.tsv` records the
discovered layout and `gpu_*.csv` captures GPU utilization where available.
The profiling matrix requires its specified layouts.

To recover an interrupted sweep, repeat the command with `--restore`, the same
sweep and experiment ID, the original checkout revision, and the original
absolute output root (`--root` if customized). For Slurm, the `sbatch` resource
options can change as long as one node can fit a trial and any fixed layout is
satisfied. Resume uses the frozen trial configurations, checkpoints, and W&B IDs.

## PPO → MAPPO pipeline

Stage templates, checkpoint frequency and evaluation settings live in
[configs/ppo_mappo.yaml](configs/ppo_mappo.yaml).

Create the pipeline once from a clean checkout. Creation freezes the PPO and
MAPPO sweeps and verifies the PPO configuration. These commands use the project’s
Python environment from the repository.

```bash
PIPELINE="$PWD/outputs/ppo_mappo_pipeline/matched-run"
python scripts/ppo_mappo_pipeline.py --create --pipeline-id matched-run --root "$PIPELINE"

# Run locally or against an existing Ray cluster selected with RAY_ADDRESS.
python scripts/ppo_mappo_pipeline.py --run --root "$PIPELINE" --stage ppo
python scripts/ppo_mappo_pipeline.py --run --root "$PIPELINE" --stage mappo
```

Omit `--stage` to run all remaining stages locally. PPO needs 20 CPUs and one
GPU per trial. MAPPO needs 10 CPUs and one GPU per trial, and can run up to four
trials concurrently. Four trials on one node need at least 40 usable CPUs and
four GPUs. On one GPU, MAPPO runs its six trials in sequence. Each stage checks
its upstream artifacts before running.

For a Slurm dependency chain, set the resource options independently for each
stage. Use `--dry-run` in place of `--submit` to preview. Add `--stage ppo` or
`--stage mappo` to submit just that stage after its dependencies are verified.
For a containerized preview use
`bash scripts/hpc/runtime.sh python scripts/ppo_mappo_pipeline.py --dry-run`.

```bash
python scripts/ppo_mappo_pipeline.py --submit --root "$PIPELINE" \
  --sbatch-option ppo=--partition=${SINGLE_PARTITION} --sbatch-option ppo=--account=${SLURM_ACCOUNT} \
  --sbatch-option ppo=--qos=${SINGLE_QOS} --sbatch-option ppo=--cpus-per-task=24 \
  --sbatch-option mappo=--partition=gpu --sbatch-option mappo=--account=${SLURM_ACCOUNT} \
  --sbatch-option mappo=--qos=normal --sbatch-option mappo=--nodes=2 \
  --sbatch-option mappo=--cpus-per-task=24 --sbatch-option mappo=--gres=gpu:2

# After terminal failure, resume just MAPPO on one GPU.
python scripts/ppo_mappo_pipeline.py --submit --resume "$PIPELINE" --stage mappo \
  --sbatch-option mappo=--partition=gpu --sbatch-option mappo=--account=${SLURM_ACCOUNT} \
  --sbatch-option mappo=--qos=normal --sbatch-option mappo=--time=08:00:00

# After training and any previous evaluation jobs have exited, run finals locally.
python scripts/ppo_mappo_pipeline.py --run --stage team --root "$PIPELINE" --eval-device cpu
python scripts/ppo_mappo_pipeline.py --run --stage solo --root "$PIPELINE" --eval-device cpu
```

For local recovery, repeat the original `--run` command with the same root.
For a Slurm chain recovery, omit `--stage` and supply options for the remaining
stages. Final evaluation defaults to a visible CUDA device or CPU and uses the frozen
checkpoints, seeds, and protocols on either device.

The root, checkout revision, scientific settings, sources, trial identities,
and W&B IDs stay fixed. Partition, account, QoS, nodes, available CPUs and GPUs,
walltime, and effective concurrency can change between compatible attempts.
Keep the frozen absolute paths accessible on every host. Historical version 1
manifests require their original revision and fixed Slurm layout.

The pipeline publishes one verified PPO source. MAPPO evaluation directories
use the frozen trial key, with the actor ID appended for solo runs. Use the
report paths in `summary.json` to find results. Seed variation is grouped by
network and adaptation method. Use the original checkout for older runs.

`summary.json` links per-attempt resource records, including Slurm
`allocation.tsv` and `allocation_timing.tsv`. Cumulative trainer time, Slurm
allocation and batch wall time, and queue delay are reported separately where available.

## Launch experiments locally or on Slurm

Define a named list of Hydra overrides for each training job under
`launch.work_items`. For a local smoke check, run the following commands in
Bash from the repository root. The first two jobs can run together. The
third waits for both to finish and starts from its own scenario settings.

```bash
ROOT="$PWD/outputs/local-smoke"
args=(--scenario configs/scenarios/parallel_example.yaml --root "$ROOT" --deployment local)

python3 scripts/launch_experiment.py "${args[@]}" --plan
python3 scripts/launch_experiment.py "${args[@]}"
python3 scripts/launch_experiment.py --root "$ROOT" --status
python3 scripts/launch_experiment.py --root "$ROOT" --resume --deployment local --tasks 1
```

Use a fresh root for a new experiment. The [local profile](configs/deployment/local.yaml)
allows two concurrent jobs, each with two CPUs and 4096 MiB of memory.
The launcher uses available RAM to decide how many jobs fit. It does not
enforce a per-process memory limit. On resume, you can change profiles or
task counts if each task can still run the frozen configuration.

Preview shows trial keys, dependencies
or fixed work queues, output directories, CPU capacity and worker counts
without writing files. Compare each job's `required_cpus` with `cpus_per_task`.
Each collector process needs `experiment.torch_threads` CPUs. The reservation
covers the learner and any background evaluation coordinator. Parallel
evaluation workers need additional CPUs. Serial collection shares the learner.
Linux `taskset` divides local CPUs among concurrent tasks.
Use `--plan --tasks N --plan-cpus C` to preview N Slurm tasks with C CPUs each.
On Slurm, omit `--tasks` and request the task count with `sbatch --ntasks`.

Omit `launch.depends` for independent jobs assigned in rank order. With
dependencies, any available task can claim a ready job. Each prerequisite
gates execution on the verified hashes of its final checkpoint and training
summary. Weight transfer still requires an explicit source. A failed job
blocks its descendants while other branches continue. Resume rechecks
completed jobs and keeps the frozen collector settings.

Use `--max-failures 1` to retry a failed or incomplete training job once.
The default is zero retries. Recovery uses `latest.pt` when available and
otherwise restarts from the frozen initialization. Each job keeps
`attempts/<id>/attempt.json`, `train.log` and a snapshot of the latest
checkpoint when available. The job directory holds `run_summary.json`,
`final.pt` and `completed.json`. Use `--status` to inspect job states and log
paths. The launcher checks local locks and queries the recorded Slurm job
when `squeue` is available. Dependency runs record job outcomes in
`.dispatch/<attempt>/` and print the path to `_summary.json` on success.
This report combines training metrics. The smoke scenario disables evaluation.
The launcher checks trial keys against the frozen settings and dependencies
on resume. Changes to the number of concurrent tasks preserve these keys.
A preview with a missing source checkpoint cannot include its content hash.
Preview again once the checkpoint is available to see the final trial keys.

### Slurm allocation

Scenarios own budgets, task choices, and ordered `launch.work_items` (output names
mapped to Hydra override lists). `configs/` owns reusable algorithm, adaptation,
reward, checkpoint, and execution profiles. Slurm owns hardware allocation.
Submit from the checkout root or set `REPO_DIR`. Set `SCENARIO` on new
submissions. Resume reads the existing manifest from `RUN_ROOT`. Supply
site-specific options with `sbatch` and set `WANDB_ENTITY` for your workspace.
Use `scripts/hpc/experiment.sbatch` for GPU jobs and
`scripts/hpc/experiment_cpu.sbatch` for multi-node CPU jobs.

Preview a profile to get the matching `sbatch` flags. The `slurm_cpu`
profile runs one task per node on up to two nodes. The `slurm_gpu` profile
fits four tasks on one node, each with one GPU, 16 CPUs and 32768 MiB.

```bash
export SCENARIO=configs/scenarios/parallel_example.yaml
export RUN_ROOT="$PWD/outputs/slurm-example"
python3 scripts/launch_experiment.py --scenario "$SCENARIO" --root "$RUN_ROOT" \
  --deployment slurm_cpu --plan
sbatch --nodes=2 --ntasks=2 --cpus-per-task=32 --mem=32768M \
  scripts/hpc/experiment_cpu.sbatch --deployment slurm_cpu --max-failures 1
python3 scripts/launch_experiment.py --root "$RUN_ROOT" --status
```

Status becomes available after the allocation creates `launch_manifest.yaml`.
Slurm requeues reuse that manifest. For a manual resubmission, set `RESUME=1`
and keep the original `RUN_ROOT`. Unset `RUN_ROOT` before starting a new run.

`configs/scenarios/ppo_lora_families.yaml` retains **30,000 episodes** per family,
with no-progress termination disabled. Continual learning defaults
to the pilot profile with independent full-fine-tuning and LoRA conditions;
`--set continual=full` selects the full scenario budget. Stage transitions, evaluations,
and metrics remain owned by `src/training/continual.py`.

The `single_node_gpu` profile reserves four affinity CPUs per learner and
defaults to four environments per worker. It chooses the largest worker count
that fits CPU affinity and divides the scenario’s PPO batches exactly. Set
`WORKERS`, `ENVS_PER_WORKER`, or `RESERVED_CPUS` to specify the layout.

Examples for a GPU allocation

```bash
export SCENARIO=configs/scenarios/ppo_lora_families.yaml
# Four GPUs, 64 CPUs: straight then s_curve on rank 0; one family on each other rank.
REPO_DIR="$PWD" sbatch --ntasks=4 --cpus-per-task=16 --gpus-per-task=1 \
  scripts/hpc/experiment.sbatch

# Five GPUs, 160 CPUs: one concurrent independent family per task.
REPO_DIR="$PWD" sbatch --ntasks=5 --cpus-per-task=32 --gpus-per-task=1 \
  scripts/hpc/experiment.sbatch

# Two independent continual pilot conditions, each with one GPU and 16 CPUs.
REPO_DIR="$PWD" SCENARIO=configs/scenarios/ppo_continual.yaml sbatch --ntasks=2 --cpus-per-task=16 \
  scripts/hpc/experiment.sbatch

# Resume with fewer GPU tasks; keep enough CPUs/task for each frozen collector.
REPO_DIR="$PWD" RUN_ROOT="$PWD/outputs/ORIGINAL_RUN" RESUME=1 \
  sbatch --ntasks=2 --cpus-per-task=32 scripts/hpc/experiment.sbatch

# Circle pretraining. The selected checkpoint stays in RUN_ROOT/train/best.pt.
REPO_DIR="$PWD" SCENARIO=configs/scenarios/ppo_circle_pretrain_20k.yaml \
  sbatch --ntasks=1 --cpus-per-task=16 scripts/hpc/experiment.sbatch \
  --set execution=single_node_gpu
```

The launcher freezes each configuration, trial key, source hash and W&B
identity in `launch_manifest.yaml`. Set the training budget before launch.
The budget stays fixed on resume.
`RESUME=1` reuses the original root and resumes unfinished items from
`latest.pt`, or from the frozen source if an item has no checkpoint.
Ensure the allocation fits each frozen collector. Recovery requires the
original manifest and its `source_code_sha256`. Review any source changes
before using `--allow-code-change`. Use the original checkout for runs without
frozen trial keys. The separate PPO-to-MAPPO launcher reads schema 2
of `pipeline.json`.

`--prepare-only` freezes a real run root without training. Pass repeatable
`--set` flags after the batch script name to override settings on a fresh run.

## Datasets and specialist banks

Use `maps=manifest` to read `manifest.json` from `maps.root` in manifest order.
For example, inspect the existing straight specialist without copying map paths.

```bash
python3 run.py --scenario configs/scenarios/ppo_multitask.yaml --resolve-config \
  --set maps.family=straight
```

Omit `maps.family` for the full dataset. Each accepted row needs a unique
`slot_id`, a map file under the dataset root, a `split` (train, validation or
test), and a `generation_mode`. Specialist rows use `target_family`. The
resolved configuration records the map paths, dataset ID and manifest SHA-256.

For multitask PPO, copy [the dataset preset](configs/dataset/generated.yaml)
under `configs/dataset/` and choose it with `--set dataset=<name>`. Set
`maps.root` to the new dataset directory. Match the split counts to the
manifest. For curricula, list families in teaching order including `null`
for composite maps. The [shared circle preset](configs/dataset/circle.yaml)
explicitly allows training and validation on the same map.

### Reusable PPO presets

Use `configs/scenarios/ppo_multitask.yaml` for shuffled training or
`configs/scenarios/ppo_recoverable_circle.yaml` for a single map. Both
use `configs/training/recoverable_ppo.yaml` for worker recovery. For transfer,
add `--set adaptation=ppo_lora` or `--set adaptation=full_finetune` and
supply the source checkpoint with the experiment launcher's `--source`.

The curriculum scenario defaults to gated progression. Choose
`continual=sequential` for a fixed budget per map or `continual=strict`
to require mastery before advancing.

```bash
python3 run.py --scenario configs/scenarios/ppo_curriculum.yaml --resolve-config \
  --set continual=strict --set continual.rehearsal=0.2
```

## Solo PPO adaptation on generated maps

`configs/scenarios/ppo_generated_lora.yaml` trains one shared actor-head adapter against
an immutable PPO base. Hidden linear layers receive low-rank residuals; the
base head and driving encoder stay frozen. The local critic is initialized from
the source and fully trained. Exploration (`log_std`) is trainable by default;
set `adaptation.lora.train_log_std=false` to freeze it. Rank and alpha default to 4.
The existing MAPPO per-agent LoRA preset remains separate.

```bash
# One independent adapter run for each map family, using the same base checkpoint.
for family in straight sweeper hairpin chicane s_curve; do
  python run.py --scenario configs/scenarios/ppo_generated_lora.yaml \
    --checkpoint /absolute/path/to/pretrained/best.pt \
    --set maps.family=${family} \
    --output-dir outputs/ppo_lora_${family}
done

# Full fine-tuning control across all generated training maps.
python run.py --scenario configs/scenarios/ppo_generated_finetune.yaml \
  --checkpoint /absolute/path/to/pretrained/best.pt \
  --output-dir outputs/ppo_generated_finetune
```

`maps=manifest` retains the frozen 40/8/12 train/validation/test split.
Each selected family uses four training maps, one validation map, and one test
map. Training cycles round-robin through training maps; checkpoint selection
uses validation maps. Match the map preset, seeds, budget, and task settings
between adaptation methods. Scenarios default to 4,096,000 decisions, constant
learning rate 0.0001, five target laps, and W&B disabled. These are starting
settings, not tuned budgets.

For background checkpoint selection in a new PPO family run, add the following
flags after `scripts/hpc/experiment.sbatch` or to the `run.py` command.

```bash
--set evaluation.enabled=true --set experiment.async_evaluation=true
```

Each learner uses one background process to evaluate a fixed checkpoint
while training continues. One extra snapshot can wait in the queue. A full queue
pauses training at the next scheduled evaluation until a slot opens. Results are
applied in policy order, and normal shutdown drains the queue. Recovery restores
pending snapshots from `latest.pt`. `best.pt` contains the evaluated weights and
`final.pt` contains the final learner state. The local evaluation journal and CSV
record results against the steps of the evaluated policy.

Policy inference defaults to CPU. Add `--set experiment.async_evaluation_device=cuda:0`
to use the GPU assigned to each task by the standard Slurm launcher. With direct
`run.py` launches that expose multiple GPUs to the process, set
`execution.params.device=cuda:0` for the learner and `experiment.async_evaluation_device=cuda:1`
for evaluation on the second visible GPU. The simulator runs on CPU in either case.

The CPU launcher runs one task per node and defaults to one node with
32 CPUs. Use matching `--nodes=2 --ntasks=2` for two concurrent jobs.
Collector settings come from the scenario and the CPU allocation. For
automatic sizing, set `execution.collector.workers` to `null`.

```bash
export SCENARIO=configs/scenarios/ppo_lora_families.yaml
sinfo -N -o '%N %c %m %t'
sacctmgr -n -P show assoc where user="$USER" format=Account,Partition,QOS,DefaultQOS
sbatch --test-only scripts/hpc/experiment_cpu.sbatch
REPO_DIR="$PWD" PREFLIGHT_ONLY=1 sbatch scripts/hpc/experiment_cpu.sbatch
REPO_DIR="$PWD" sbatch --nodes=2 --ntasks=2 scripts/hpc/experiment_cpu.sbatch
REPO_DIR="$PWD" RESUME=1 RUN_ROOT="$PWD/outputs/ppo_lora_families_JOBID" \
  sbatch scripts/hpc/experiment_cpu.sbatch
```

The allocation preflight checks the shared run directory, source SHA-256, map
assets, CPU affinity and family assignment on every node. Production retains the
30,000-episode budget and the existing validation interval. A work item completes
after training reaches its budget and its validation-selected `best.pt` passes
verification.

To compare 16 and 24 workers, run three PPO updates for the straight
family with each layout. Each submission gets a separate run directory.

```bash
for workers in 16 24; do
  REPO_DIR="$PWD" WORKERS="$workers" sbatch --nodes=1 --ntasks=1 scripts/hpc/experiment_cpu.sbatch \
    --set experiment.total_steps=202752 --set evaluation.every_steps=67584 \
    --set experiment.measure_stages=true --set wandb.enabled=false \
    --set '~launch.work_items.sweeper' --set '~launch.work_items.hairpin' \
    --set '~launch.work_items.chicane' --set '~launch.work_items.s_curve'
done
```

Saved LoRA checkpoints include the base actor, adapters, critic, and source
identity. Evaluation reconstructs the adapter from checkpoint metadata; the
original source file is not needed to evaluate or resume. Automatic switching
between family adapters and adapter-only exports are not implemented.

```bash
python run.py --scenario configs/scenarios/ppo_generated_lora.yaml \
  --set maps.family=straight --resume outputs/ppo_lora_straight

python run.py --scenario configs/scenarios/ppo_generated_lora.yaml \
  --set maps.family=straight --eval --eval-protocol final \
  --checkpoint outputs/ppo_lora_straight \
  --output-dir outputs/ppo_lora_straight_test
```

## Controller rendering and profiling

Use `RaceEnv.add_render_callback` for per-frame updates. A callback receives
the renderer after it has processed the observations. Register visualizations
such as `RewardRingExtension` and `RewardHeatmap` once with
`EnvRenderer.add_extension`. These replace the retired no-op metrics, ticker,
reward marker and overlay methods. `RaceEnv.configure_reward_ring` still
controls the relative-position fields in render observations.

The MAPPO completion and serial profiling presets use hybrid PP/FTG opponents.
Select Racing MPC with `--set controllers=racing_mpc`. Use the same controller
and overrides across comparison arms.

```bash
python run.py --scenario configs/scenarios/render/hybrid_pp_ftg.yaml
python run.py --scenario configs/scenarios/render/racing_mpc.yaml

PYTHONPATH=src PYGLET_HEADLESS=true python -m application.benchmark_controllers \
  --controllers hybrid_pp_ftg racing_mpc --maps circle_map --seeds 42 \
  --cases solo traffic --max-steps 256 --max-speed 5 --output outputs/controller_throughput.json
```

The controller benchmark reports completion, collisions, and per-controller
and environment timings. For matched comparisons, use the same maps, seeds,
speed limits, and warm-up. The 256-decision example measures throughput.
Earlier quality and timing results are recorded in the Git history of this README.

For a CPU/CUDA throughput comparison, run each device sequentially with detailed
stage and controller timing disabled. These commands use matching settings within
each pair: seed 42, one CPU thread, and 16,384 environment decisions. MAPPO uses
two learners and the shared hybrid opponents. Use fresh output directories for
each repetition.

```bash
for device in cpu cuda; do
  python3 run.py --scenario configs/scenarios/ppo_serial_profile.yaml \
    --set execution.params.device="$device" \
    --set execution.experiment.measure_stages=false \
    --seed 42 --torch-threads 1 --total-steps 16384 \
    --output-dir "outputs/profiling/ppo_${device}_throughput" --quiet
done

for device in cpu cuda; do
  python3 run.py --scenario configs/scenarios/mappo_hybrid_serial_profile.yaml \
    --set execution.params.device="$device" \
    --set execution.experiment.measure_stages=false \
    --set experiment.measure_hybrid=false \
    --seed 42 --torch-threads 1 --total-steps 16384 \
    --output-dir "outputs/profiling/mappo_hybrid_${device}_throughput" --quiet
done

python3 scripts/compare_profile_runs.py \
  --pair PPO outputs/profiling/ppo_cpu_throughput outputs/profiling/ppo_cuda_throughput \
  --pair MAPPO_hybrid outputs/profiling/mappo_hybrid_cpu_throughput outputs/profiling/mappo_hybrid_cuda_throughput \
  --output outputs/profiling/throughput_comparison
```

`compare_profile_runs.py` checks matching workloads and actual devices. It
reads `run_summary.json`, `update_metrics.csv`, and `config_snapshot.json`
and writes paired throughput and workload comparisons as CSV and JSON.

For detailed hybrid timing, run `configs/scenarios/mappo_hybrid_serial_profile.yaml`.
For detailed MPC timing, use the serial MAPPO preset with the MPC controller.

```bash
python run.py --scenario configs/scenarios/mappo_serial_profile.yaml \
  --set controllers=racing_mpc --set experiment.measure_mpc=true \
  --set execution.experiment.measure_stages=true \
  --output-dir outputs/mappo_mpc_profile
```

`run_summary.json` and `update_metrics.csv` record stage and controller timing.
Keep workloads, devices, and warm-up settings fixed when measuring profiler
overhead. See the [P1](reports/physics_p1.md) and [P2](reports/physics_p2.md)
reports for physics and collection benchmarks and reproduction commands.

## HPC benchmarks

Use [the collection matrix](configs/collection_matrix.json) to compare layouts
on one host. Each layout specifies workers, environments per worker and frames
per batch. Use [the HPC matrix](configs/hpc_matrix.json) to plan independent
trials across nodes. Both commands accept `--config` for a different matrix.

```bash
python3 scripts/benchmark_collection.py --matrix layouts --algorithm ppo --dry-run
python3 scripts/hpc/submit_ppo_matrix.py --suite smoke --plan-only --tag example
```

The first command prints trainer commands. The second writes a plan under
`outputs/hpc_profile_matrix/example/`. Use a fresh tag for each plan.
Select a single profile by its generated name, such as `--profile strong_n2`.


Slurm starts one Ray node per allocated host. Tune places independent trials on
those nodes. Each trial owns a native PPO or MAPPO learner and its TorchRL
collectors. A CUDA trial uses one GPU. Serial PPO runs collection and learning
in one trainer process on one CPU thread, with CPU collection in both device
arms. Multi-node strong scaling measures a fixed ensemble of six seeded
trials. Weak scaling adds one trial per node with nested seeds. The six-node
measurement serves both series.

### Runtime selection

The matrix planner and Slurm jobs use `scripts/hpc/runtime.sh`. Run
`bash scripts/hpc/runtime.sh --resolve` to see which runtime the current
environment selects. In automatic mode, `MARL_SIF` selects Apptainer,
then `CRUN` or a discoverable `crun.python3` selects the Python container
wrapper. Otherwise jobs use native Python.

Export `MARL_RUNTIME=native`, `crun` or `apptainer` to pin a runtime.
Set `VENV` to a shared environment for native or CRUN jobs. Both default
to the active environment or the checkout's `.venv` if present. Native
jobs can also run with system Python. Set `CRUN` to your wrapper path
if it is outside `PATH`.

Load site modules before submission or export a space-separated list in
`MARL_MODULES` if the `module` command is available in batch shells.
The two-GPU DDP validation job also needs pytest in the selected runtime.

### Build and verify the image

Build from the reviewed commit that will launch the jobs. The image pins
CPython 3.13.5, PyTorch 2.14.1+cu126 (CUDA 12.6), TorchRL 0.14.1,
TensorDict 0.14.3 and Ray 2.60.1 with Tune/dashboard. The installed dependency
inventory is in `/opt/marl/inventory/`.

```bash
REV=$(git rev-parse HEAD)
IMAGE="marl-race:$REV"
ARTIFACTS="$PWD/outputs/containers"
mkdir -p "$ARTIFACTS"
git archive "$REV" Dockerfile .dockerignore README.md LICENSE run.py configs scenarios scripts src |
  docker buildx build --platform linux/amd64 --build-arg "REVISION=$REV" --load -t "$IMAGE" -
docker image inspect --format '{{.Id}} {{.Architecture}} {{index .Config.Labels "org.opencontainers.image.revision"}}' "$IMAGE"
docker save -o "$ARTIFACTS/marl-race-$REV.tar" "$IMAGE"
sha256sum "$ARTIFACTS/marl-race-$REV.tar"
apptainer build "$ARTIFACTS/marl-race-$REV.sif" "docker-archive://$ARTIFACTS/marl-race-$REV.tar"
export MARL_SIF="$ARTIFACTS/marl-race-$REV.sif"
sha256sum "$MARL_SIF" > "$MARL_SIF.sha256"
sha256sum -c "$MARL_SIF.sha256"
export MARL_CONTAINER_DIGEST="sha256:$(cut -d' ' -f1 "$MARL_SIF.sha256")"
apptainer exec "$MARL_SIF" cat /opt/marl/.marl-revision
```

For a registry image use its recorded `repository@sha256:…` manifest reference
with `apptainer build IMAGE.sif docker://repository@sha256:…`. The local
Docker image ID is a config digest. Archive and SIF checksums verify those
specific files. Reproducibility is defined by the pinned build inputs.

Bind `maps`, `maps_generated` and `pretrained_models` read-only at their
matching paths under `/opt/marl`. Bind `outputs` read-write for checkpoints,
matrix specs, results and W&B runs. `runtime.sh` also binds the host paths so
frozen absolute paths remain valid across nodes. Set `MARL_SHARED_ROOTS` to a
colon-separated list of extra absolute shared directories containing specs,
inputs or results. Native and CRUN use the checkout's data directories.
Apptainer accepts `MARL_MAPS`, `MARL_GENERATED_MAPS` and `MARL_PRETRAINED` to
select alternative host mounts. Use real map data and existing checkpoint
files if the checkout uses Git LFS. Use `--source` for a checkpoint outside the default checkout path.

```bash
mkdir -p outputs
mounts=(--mount "type=bind,src=$PWD/maps,dst=/opt/marl/maps,readonly"
        --mount "type=bind,src=$PWD/outputs,dst=/opt/marl/outputs")
docker run --rm --read-only --user "$(id -u):$(id -g)" --shm-size=2g --tmpfs /tmp:exec,mode=1777 \
  "${mounts[@]}" "$IMAGE" python run.py --scenario configs/scenarios/ppo_serial_profile.yaml \
  --total-steps 512 --no-wandb --output-dir outputs/docker-cpu-smoke
docker run --rm --gpus all --read-only --user "$(id -u):$(id -g)" --shm-size=2g --tmpfs /tmp:exec,mode=1777 \
  "${mounts[@]}" "$IMAGE" python -c 'import torch; print(torch.cuda.get_device_name(0))'

MARL_RUNTIME=native VENV="$PWD/.venv" bash scripts/hpc/runtime.sh python run.py --help
MARL_RUNTIME=crun CRUN="$(command -v crun.python3)" \
  VENV="$PWD/.venv" bash scripts/hpc/runtime.sh python run.py --help
MARL_RUNTIME=apptainer bash scripts/hpc/runtime.sh python run.py --help
```

Apptainer uses the allocation's NVIDIA devices and host driver via `--nv`.
For an interactive GPU check outside Slurm, set `MARL_APPTAINER_NV=1` and
`CUDA_VISIBLE_DEVICES` to the assigned GPU. Ray, Numba, Torch and W&B caches
use private node-local `MARL_SCRATCH` (defaults to a short job-specific path
under `/tmp`). Persistent W&B data stays with each benchmark trial. Set
`--wandb-mode offline` and later run
`find outputs/hpc_profile_matrix -type d -name 'offline-run-*' -exec wandb sync {} +`.

### Verify a Slurm allocation

Set the site flags for the selected cluster. Check current eligibility with
`sinfo -o '%P %a %D %c %m %G'` and use the appropriate account and QoS.

```bash
export MARL_RUNTIME=apptainer
SITE=(--cpu-partition main --gpu-partition gpu --single-partition ${SINGLE_PARTITION}
      --account ${SLURM_ACCOUNT} --gpu-qos normal --single-qos ${SINGLE_QOS} --mem 48G)
bash scripts/hpc/runtime.sh python scripts/hpc/validate_cluster.py --local "$PWD/outputs/hardware-local.json"
MARL_VALIDATE_ONLY=1 MARL_VALIDATION_ROOT="$PWD/outputs/cluster-validation" \
  MARL_HOMOGENEOUS_GPUS=1 MARL_RAY_TRANSFERS=5 MARL_RAY_OBJECT_MIB=512 \
  sbatch --partition=gpu --account=${SLURM_ACCOUNT} --qos=normal --mem=16G --time=00:20:00 \
  --nodes=2 --ntasks=2 --ntasks-per-node=1 --cpus-per-task=8 --gres=gpu:1 scripts/hpc/ray_tune.sbatch
```

For CPU-only validation use a CPU partition and omit `--gres`. The launcher
validates the scheduler and cgroup memory limits and available `/dev/shm`
before Ray starts. Use `MARL_RAY_OBJECT_MIB` and `MARL_RAY_SYSTEM_MIB` to tune
the object-store allocation and system reserve. Keep spare shared memory
for TorchRL collectors. Ray spills to node-local scratch. Set
`MARL_RAY_PORT_BASE` and `MARL_RAY_WORKER_PORTS` for a suitable cluster port
range when necessary. Per-node JSON, allocation TSV, transfer CSV/JSON and
usage samples are in each run's `attempts/<jobid>/`. Transfers time fresh
objects between explicitly placed Ray nodes, including task dispatch and
verification. For optional local NCCL testing, run a site-provided
`all_reduce_perf -b 8M -e 256M -f 2 -g 2` within a two-GPU Slurm step.

### Preflight and run the suites

`--dry-run` validates all selected native configurations. `--plan-only`
generates the manifest and specs without importing the training stack.
Only `--submit` enqueues jobs. Use distinct tags for each command.

```bash
for suite in smoke core full; do
  python3 scripts/hpc/submit_ppo_matrix.py --suite "$suite" --dry-run --tag "$suite-preflight" "${SITE[@]}"
done

# Submit each level when ready.
python3 scripts/hpc/submit_ppo_matrix.py --suite smoke --submit --tag smoke-run --walltime 00:30:00 "${SITE[@]}"
python3 scripts/hpc/submit_ppo_matrix.py --suite core  --submit --tag core-run  "${SITE[@]}"
python3 scripts/hpc/submit_ppo_matrix.py --suite full  --submit --tag full-run  "${SITE[@]}"

# Run strong and weak scaling alone, with six seeds and a shared six-node point.
python3 scripts/hpc/submit_ppo_matrix.py --suite core --mode strong --mode weak \
  --nodes 1,2,3,6 --tag ppo-scaling --submit "${SITE[@]}"
```

Start with the cluster and smoke checks, then collect the core results.
Use `--independent-jobs` if site policy allows allocations to queue
independently. Core compares serial CPU/CUDA, collectors, strong and weak
scaling, pretrained 2v2 MAPPO and PPO LoRA versus full fine-tuning. The
paired CPU/CUDA arms request the same host class and the CPU learner uses
zero GPUs. `--learner cpu` selects CPU-only allocations. Full adds environment
density, 1/2/4-GPU trial concurrency, transfer tests, runtime overhead and
three repetitions. Use `--mode`, `--profile`, `--steps`, `--repetitions`,
`--seeds`, `--cpus-per-node`, `--workers` and the other options in `--help`
to fit site limits. Keep `--profiling light` for throughput. Run a separate
`--profiling stages` or `--profiling cuda-sync` allocation for GAE,
optimization, synchronization, transfer and environment/controller timing.

### Monitor, recover and aggregate

```bash
MANIFEST="$PWD/outputs/hpc_profile_matrix/core-run/jobs.tsv"
ids=$(awk -F '\t' 'NR>1 && $3 ~ /^[0-9]+$/ {print $3}' "$MANIFEST" | paste -sd, -)
squeue --jobs "$ids"
sacct -X -j "$ids" --format=JobID,State,Elapsed,AllocCPUS,AllocTRES,ExitCode
tail -F ray-tune-JOBID.log
python3 scripts/hpc/summarize_ppo_matrix.py "$MANIFEST" --figures
```

The summary checks completed trials against the frozen `experiment.json`
and each output's `ray_trial.json`. Missing, duplicate or unexpected trials
exclude an allocation from throughput comparisons. Keep the original run
directory and manifest together for reporting.

For Ray recovery, rerun the failed row's `sbatch` command in `jobs.tsv` from
the same reviewed checkout and SIF with the same `--root` and spec. Set
`RESTORE=1` (or append `--restore`) and omit any old dependency. A smoke
recovery exercise can use the native trainer's update boundary to save and
resume a short CPU run without interrupting a Slurm job manually.

```bash
RECOVERY="$PWD/outputs/recovery-smoke"
common=(run.py --scenario configs/scenarios/ppo_serial_profile.yaml --no-wandb --total-steps 1024
  --set algorithm.params.n_steps=512 --set algorithm.params.frames_per_batch=256
  --set algorithm.params.batch_size=128 --set checkpoint.every_steps=512 --output-dir "$RECOVERY")
bash scripts/hpc/runtime.sh python "${common[@]}" --set ++experiment.stop_after_steps=512
test -s "$RECOVERY/latest.pt"
bash scripts/hpc/runtime.sh python "${common[@]}" --resume "$RECOVERY"
test -s "$RECOVERY/final.pt"
```

The summarizer writes allocation, trial and repetition tables, JSON and
optional PNG figures. Allocations are the independent units for uncertainty.
It reports queue time, allocation wall time, Tune ensemble makespan and
native steady-state time separately. Workload and GPU identity mismatches
remain visible, and recovered runs are excluded from scaling. W&B must use
the same logging mode across each comparison. Container overhead requires
matching software and hardware, and unavailable environments remain in
the manifest with their reason. GPU capability, SIF execution, multi-node
validation and cluster throughput must be verified on the target systems.
