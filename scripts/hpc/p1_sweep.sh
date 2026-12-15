#!/usr/bin/env bash
# Run from the checkout. Each array element owns one node allocation and one trial.
set -euo pipefail
export MARL_THREADS=1 WEIGHT_SYNC_TIMEOUT="${WEIGHT_SYNC_TIMEOUT:-900}"
runtime=(bash scripts/hpc/runtime.sh python scripts/p1_sweep.py)
if [[ ${1:-} == --task ]]; then
    shift
    if [[ $SLURM_JOB_PARTITION == main ]]; then export CUDA_VISIBLE_DEVICES=""; fi
    exec srun --nodes=1 --ntasks=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" --cpu-bind=cores \
        "${runtime[@]}" run "$@" --subset "$SLURM_ARRAY_TASK_ID"
fi
cd "$(dirname "$0")/../.."
dry=0
resume=()
for arg; do
    case "$arg" in
        --dry-run) dry=1 ;;
        --resume) resume=(--resume) ;;
        *) echo "Expected --dry-run or --resume" >&2; exit 2 ;;
    esac
done
case "${PARTITION:-main}" in
    main) profile=main; cpus=38; gpus=0; limit=11 ;;
    gpu) profile=gpu; cpus=30; gpus=1; limit=7 ;;
    *) echo "Use PARTITION=main or gpu" >&2; exit 2 ;;
esac
root=$(realpath -m "${SWEEP_ROOT:-outputs/p1-hparam-sweep-v1}")
stage=${STAGE:-A}
cpus=${CPUS_PER_TRIAL:-$cpus}
nodes=${NODES:-$limit}
limit=${MAX_CONCURRENT:-$limit}
[[ $nodes =~ ^[1-9][0-9]*$ && $limit =~ ^[1-9][0-9]*$ && ${GPUS_PER_TRIAL:-$gpus} == "$gpus" ]] ||
    { echo "Check node and concurrency limits. main requires zero GPUs, gpu requires one." >&2; exit 2; }
if ((nodes < limit)); then limit=$nodes; fi
args=(--root "$root" --stage "$stage" --profile "$profile" --cpus "$cpus"
      --workers "${COLLECTORS:-24}" --envs "${ENVS_PER_COLLECTOR:-8}")
if [[ -n ${EVALUATION_WORKERS:-} ]]; then args+=(--evaluation-workers "$EVALUATION_WORKERS"); fi
subset=()
if [[ -n ${TRIALS:-} ]]; then subset=(--subset "$TRIALS"); fi
indices=$("${runtime[@]}" indices "${args[@]}" "${subset[@]}" "${resume[@]}")
cmd=(sbatch --parsable --partition="$profile" --account="${ACCOUNT:-odu}" --qos="${QOS:-normal}"
     --time="${WALLTIME:-24:00:00}" --nodes=1 --ntasks=1 --cpus-per-task="$cpus"
     --array="$indices%$limit" --job-name="p1hp-$stage-$profile" --chdir="$PWD"
     --output="$root/$stage/slurm-%A_%a.log")
if ((gpus)); then cmd+=(--gres="gpu:${GPU_MODEL:-v100}:$gpus"); fi
cmd+=(scripts/hpc/p1_sweep.sh --task "${args[@]}" "${resume[@]}")
if ((dry)); then printf '%q ' "${cmd[@]}"; printf '\n'; else "${cmd[@]}"; fi
