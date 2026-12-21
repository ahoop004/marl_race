# Parallel jobs and HPC

Use `run.py` for one learner. The native launcher adds placement, retries
and dependencies for multiple runs. The Ray driver handles parameter sweeps.
All commands below run from the checkout root.

## Native work queues

[The parallel example](../configs/scenarios/parallel_example.yaml) schedules
three short CPU runs. Two start independently and the third waits for both.
Copy the scenario and change `launch.work_items` and `launch.depends` to
define another queue. Dependencies enforce completion. Transfer weights
through an explicit checkpoint path.

```bash
ROOT="$PWD/outputs/local-smoke"
args=(--scenario configs/scenarios/parallel_example.yaml --root "$ROOT" --deployment local)
python3 scripts/launch_experiment.py "${args[@]}" --plan
python3 scripts/launch_experiment.py "${args[@]}"
python3 scripts/launch_experiment.py --root "$ROOT" --status
python3 scripts/launch_experiment.py --root "$ROOT" --resume --deployment local --tasks 1
```

Preview prints job order, directories and CPU needs without creating a run.
Local parallel tasks use Linux CPU affinity. Allow for the learner, each
collector's threads and background evaluators. Use `--workers` and
`--envs-per-worker` to change collection, or `--tasks` to change local job
concurrency. The [deployment profiles](../configs/deployment/) set resource
limits. The local profile reserves two CPUs per job. To preview two
collectors and a learner with more CPU capacity, omit the deployment
profile and use `--plan --plan-cpus 4 --workers 2 --envs-per-worker 2`.
A retry starts from the last recovery boundary when available.

The launcher records job settings in `launch_manifest.yaml`. Keep it with
the root for queue recovery. Jobs reuse their saved settings and skip
completed items. New jobs read a specified pretrained file directly, so
keep it accessible and stable for all workers and retries. Older plans can
still refer to a saved `source.pt`. A single training run can resume directly
from its own directory with `run.py --scenario ... --resume RUN_DIR`.

## Slurm

```bash
export SCENARIO=configs/scenarios/parallel_example.yaml
export RUN_ROOT="$PWD/outputs/slurm-example"
python3 scripts/launch_experiment.py --scenario "$SCENARIO" --root "$RUN_ROOT" \
  --deployment slurm_cpu --plan
sbatch --nodes=2 --ntasks=2 --cpus-per-task=32 --mem=32768M \
  scripts/hpc/experiment_cpu.sbatch --deployment slurm_cpu --max-failures 1
```

For CPU jobs request one task per node. For independent GPU jobs use
`scripts/hpc/experiment.sbatch` on one node with one GPU per task. Choose
site, partition, time and account using `sbatch` options. The scripts accept
`--set` overrides after the filename. Use `PREFLIGHT_ONLY=1` for an allocation
check. Use `RESUME=1` with the original `RUN_ROOT` after the old allocation
exits. Unset `RUN_ROOT` or choose a fresh directory for the next experiment.

The runtime uses Apptainer when `MARL_SIF` is set, then CRUN if available,
then native Python. Run `bash scripts/hpc/runtime.sh --resolve` to inspect it.
Set `MARL_RUNTIME` explicitly to choose `native`, `crun` or `apptainer`.
Set `VENV` for a shared environment, `MARL_MODULES` for site modules and
`MARL_SHARED_ROOTS` for additional bind mounts. Keep paths visible on all nodes.
The container builds with `docker build --platform linux/amd64 -t marl-race .`.
An optional `--build-arg REVISION=...` labels the image.

## Behavioral V4 on Wahab

Run from the checkout root with W&B authenticated on the compute nodes.
The [submission script](../scripts/hpc/submit_behavioral.sh) prints Slurm IDs
and uses `afterok` dependencies for the entire experiment.

```bash
export MARL_RUNTIME=crun VENV="$HOME/envs/marl-race"
bash scripts/hpc/submit_behavioral.sh 42
```

For independent replications, run the same command with 43 or 44. Each seed
writes to `outputs/ppo-behavioral-v4/seed-<seed>` and logs to
`marl-behavioral-v4`. Training uses one GPU and 30 CPUs with 24 workers
and eight environments per worker.

1. P0, P1 and P2 start independently and each train for 6,144,000 decisions.
   P0 and P1 retain `train/step_1843200.pt` for the short evaluations and banks.
2. Each family waits for its backbone job to finish. Five independent LoRA jobs
   load only that milestone. The [allocation](../configs/training/behavioral.yaml)
   caps A/B/S/T/R at 10/10/4/14/6 updates of 61,440 decisions.
   [Early stopping](../configs/scenarios/ppo_behavioral_section.yaml) requires
   three consecutive handoff rates of at least 95%. Once the evaluated policy
   has trained for at least half its allocation, stop if the best traversal time
   in that window improved by less than 1% over the first. Set
   `evaluation.early_stopping.enabled=false` on specialist jobs to disable it.
3. Each bank assembles after its five jobs. Its H1 job gets 1,597,440 decisions
   plus all unspent specialist steps in that family. Collection stops if a
   full batch could exceed the remaining budget, leaving at most 1,919
   decisions unused. Resume from `latest.pt` as described above.
4. After P2 and both H1 jobs, the CPU evaluation runs A (handoffs), B (pairs),
   C (flat policies) and D (routing) on the matched panels. Aggregation writes
   `analysis/*.csv` and uploads the summary to W&B. In `comparisons.csv`,
   filter to `b=P2`. Positive `improvement_vs_p2_pct` means faster laps over
   `paired_successes` mutually successful starts. In `cost.csv`, `steps` counts
   executed decisions and `cumulative_seconds` sums training time across
   dependencies, even when specialist jobs overlap.

To combine completed seeds on an allocated CPU node, run
`bash scripts/hpc/runtime.sh python scripts/behavioral.py aggregate --seeds 42 43 44 --wandb`.

### Matched PPO and V4 replications on Wahab

From the checkout with completed seed 42 (including group E), use the same
runtime and W&B setup as above. Run `bash scripts/hpc/submit_behavioral.sh paper`
once, before starting seeds 43 or 44. The plan uses up to three GPUs at a
time. Submitted IDs are saved under
`outputs/ppo-behavioral-v4/paper-submission/jobs.txt`. Check this file and
Slurm before retrying a partial submission. Existing seed directories for
43 and 44 or a previous submission marker prevent duplicate launches.

Group F runs P0-matched (circle), P1-matched (balanced) and P2-matched
(target domain) on the group C starts. These are exact 2,703,360-decision
snapshots, not validation-selected checkpoints. This matches the allocated
backbone plus tight-cornering specialist budget (1,843,200 + 860,160).
Check actual specialist costs for early stops. The distributions differ.
For seed 42 only, missing milestones trigger fresh training under
`P0-matched`, `P1-matched` and `P2-matched`. Seeds 43 and 44 save milestones
during their full PPO jobs and run all groups A–F.

The last CPU job writes per-seed and pooled tables in
`outputs/ppo-behavioral-v4/paper-42-43-44/`, including `laps_by_seed.csv`.
Map bootstrap intervals describe map variation. Use `seed_sd_pp` for
between-seed variation in paired completion differences. To regenerate
only the CSVs on a CPU allocation after evaluations finish, run
`bash scripts/hpc/runtime.sh python scripts/behavioral.py paper-report --seeds 42 43 44`.

### Independent full-lap adapters on a completed V4 seed

With the same runtime and working directory, run
`bash scripts/hpc/submit_behavioral_adapters.sh 42`. Two CPU jobs reuse
the frozen P0 and P1 banks and the group C starts. Each runs L1–L5
(acceleration, braking, sustained cornering, tight cornering, reversal)
deterministically for entire laps. Group E writes resumable
`evaluation/E-P0.jsonl` and `evaluation/E-P1.jsonl` under the seed.
Resubmit after interrupted jobs have stopped to skip verified rows.

After both succeed, `adapter-report` joins C, D and E in a separate
`adapter-analysis/` directory. See `laps.csv`, `by_map.csv` and
`comparisons.csv`. For example, filter the latter to a=H1-P1 and b=L5-P1.
Positive difference_pp favors H1 on completion. Negative relative_time_pct
means H1 was faster on starts both finished cleanly. The original training,
evaluation and aggregation jobs do not require E.

## Ray and benchmark tools

```bash
python3 -m pip install -e '.[hpc]'
SPEC=configs/sweeps/architectures_cpu_smoke.yaml
python3 scripts/ray_tune_trials.py --sweep-spec "$SPEC" --preflight-only
python3 scripts/ray_tune_trials.py --sweep-spec "$SPEC"
```

Use a fresh experiment ID per sweep. Set `RAY_ADDRESS` to connect to a cluster
or submit `scripts/hpc/ray_tune.sbatch --sweep-spec "$SPEC"` with one task per
node. Use `--restore` with the original experiment ID, root and sweep. Restore
uses the saved trial plan. For MAPPO sweeps with several pretraining seeds,
[the source list](../configs/sweeps/ppo_sources.template.yaml) maps network
and seed pairs to checkpoints. A single transfer needs only a checkpoint.

| Task | Command or configuration |
| --- | --- |
| PPO followed by matched MAPPO comparisons | `python3 scripts/ppo_mappo_pipeline.py --help` and [stage settings](../configs/ppo_mappo.yaml) |
| Compare local collection layouts | `python3 scripts/benchmark_collection.py --matrix layouts --algorithm ppo --dry-run` |
| Plan scaling jobs without submitting | `python3 scripts/hpc/submit_ppo_matrix.py --suite smoke --plan-only --tag example` |
| Inspect hardware and shared memory | `python3 scripts/hpc/validate_cluster.py --help` |
| Summarize a matrix | `python3 scripts/hpc/summarize_ppo_matrix.py PATH/TO/jobs.tsv --figures` |

The benchmark and matched comparison tools retain trial plans, result checks
and allocation records. Only use the matrix submitter with `--submit` when
ready to enqueue jobs. Keep existing output directories and job IDs together.
