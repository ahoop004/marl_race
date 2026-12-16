#!/usr/bin/env bash
# Compose inside the container. Keep Slurm commands on the host.
set -euo pipefail
export MARL_THREADS=1 WEIGHT_SYNC_TIMEOUT="${WEIGHT_SYNC_TIMEOUT:-900}"
runtime=(bash scripts/hpc/runtime.sh python scripts/p1_factorial.py)
if [[ ${1:-} == --task ]]; then
    shift
    if [[ $SLURM_JOB_PARTITION == main ]]; then export CUDA_VISIBLE_DEVICES=""; fi
    exec srun --nodes=1 --ntasks=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" --cpu-bind=cores \
        "${runtime[@]}" run "$@" --subset "$SLURM_ARRAY_TASK_ID"
fi
cd "$(dirname "$0")/../.."
case ${1:-} in
    --dry-run|--submit) mode=$1; shift ;;
    *) echo "Specify --dry-run or --submit followed by --stage and --profile" >&2; exit 2 ;;
esac
options=$("${runtime[@]}" array "$@")
if [[ -z $options ]]; then echo "No pending trials on this partition"; exit 0; fi
mapfile -t args <<< "$options"
if [[ $mode == --dry-run ]]; then
    printf '%q ' sbatch "${args[@]}"; printf '\n'
else
    sbatch "${args[@]}"
fi
