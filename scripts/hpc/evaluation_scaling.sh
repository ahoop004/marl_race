#!/usr/bin/env bash
# One exclusive main node per checkpoint and worker count.
set -euo pipefail
export MARL_THREADS=1 CUDA_VISIBLE_DEVICES="" WANDB_MODE=disabled
runtime=(bash scripts/hpc/runtime.sh python scripts/evaluation_scaling.py)
if [[ ${1:-} == --task ]]; then
    shift
    module load container_env/0.1 python3/2025.1-py312
    export MARL_RUNTIME=crun VENV="${VENV:-$HOME/envs/marl-race}"
    exec srun --nodes=1 --ntasks=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" --cpu-bind=cores \
        "${runtime[@]}" run --index "$SLURM_ARRAY_TASK_ID" "$@"
fi
cd "$(dirname "$0")/../.."
root=$(realpath "${BENCH_ROOT:-outputs/evaluation-scaling-v1}")
dry=0
args=(--root "$root")
for arg; do
    case "$arg" in
        --dry-run) dry=1 ;;
        --resume) args+=(--resume) ;;
        *) echo 'Expected --dry-run or --resume' >&2; exit 2 ;;
    esac
done
count=$("${runtime[@]}" validate --root "$root" --cpus "${CPUS:-18}")
cpus=${CPUS:-18}
limit=${CONCURRENCY:-3}
[[ $cpus =~ ^[1-9][0-9]*$ && $limit =~ ^[1-9][0-9]*$ ]] && ((cpus <= 40 && limit * 40 <= 768)) ||
    { echo 'Invalid CPU or exclusive node concurrency request' >&2; exit 2; }
cmd=(sbatch --parsable --partition=main --account=odu --qos=normal --exclusive --nodes=1 --ntasks=1
     --cpus-per-task="$cpus" --time="${WALLTIME:-04:00:00}" --array="${INDICES:-0-$((count-1))}%$limit"
     --chdir="$PWD" --job-name=eval-scale --output="$root/slurm-%A_%a-%j.log" --open-mode=append
     scripts/hpc/evaluation_scaling.sh --task "${args[@]}")
if ((dry)); then printf '%q ' "${cmd[@]}"; printf '\n'; else "${cmd[@]}"; fi
