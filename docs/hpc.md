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

## Behavioral v3 on Wahab

Use Bash from the repository root. Set `seed` to 42, 43 or 44 before defining
`root`. Each command submits one independent job. Run each block only after
its input runs finish. P2 can start alongside the backbones.

```bash
export MARL_RUNTIME=crun VENV="$HOME/envs/marl-race"
unset RESUME SOURCE_CHECKPOINT WORKERS ENVS_PER_WORKER RESERVED_CPUS EVALUATION_WORKERS PREFLIGHT_ONLY
seed=42
root="$PWD/outputs/ppo-behavioral-v3/seed-$seed"
mkdir -p "$root/logs"
gpu=(--partition=reserved-q1wang --account=q1wang --qos=q1wang --nodes=1 --ntasks=1
     --cpus-per-task=30 --gpus-per-task=1 --time=48:00:00 --output="$root/logs/%x-%j.out")
batch=scripts/hpc/experiment.sbatch
for id in P0 P1 P2; do
  SEED="$seed" RUN_ROOT="$root/$id" SCENARIO="configs/scenarios/ppo_behavioral_${id,,}.yaml" \
    sbatch "${gpu[@]}" -J "$id-s$seed" "$batch"
done
```

P3 uses P1's `train/best.pt`. Each specialist uses its own backbone's
`train/best.pt` and trains independently.

```bash
SEED="$seed" RUN_ROOT="$root/P3" SCENARIO=configs/scenarios/ppo_behavioral_p3.yaml \
  sbatch "${gpu[@]}" -J "P3-s$seed" "$batch"
skills=(A B S T R)
for b in P0 P1; do
  for i in "${!skills[@]}"; do
    id="L$((i+1))-$b"
    SEED="$seed" RUN_ROOT="$root/$id" SCENARIO=configs/scenarios/ppo_behavioral_section.yaml \
      sbatch "${gpu[@]}" -J "$id-s$seed" "$batch" --set experiment.backbone="$b" \
        --set environment.section.skill="${skills[i]}"
  done
done
```

Run assembly and evaluation on an allocated CPU node. Assembly checks each
frozen actor against its selected checkpoint before H1 training.

```bash
for b in P0 P1; do
  bash scripts/hpc/runtime.sh python scripts/behavioral.py assemble --seed "$seed" --backbone "$b" &&
    SEED="$seed" RUN_ROOT="$root/H1-$b" SCENARIO=configs/scenarios/ppo_behavioral_h1.yaml \
      sbatch "${gpu[@]}" -J "H1-$b-s$seed" "$batch" --set experiment.backbone="$b"
done
```

After training, evaluate sections (A), flat policies (C), and selectors
(D) on matched starts. Add B for optional paired maneuvers. The CSV summaries
in `$root/analysis` count F110 Single decisions as target-domain experience.

```bash
bash scripts/hpc/runtime.sh python scripts/behavioral.py evaluate --seed "$seed" --group A C D
bash scripts/hpc/runtime.sh python scripts/behavioral.py aggregate --seed "$seed"
```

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
