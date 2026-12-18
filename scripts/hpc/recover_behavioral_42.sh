#!/usr/bin/env bash
# Run from the original marl_race root. This script lives in the extracted patch.
set -euo pipefail
export REPO_DIR="$PWD" MARL_RUNTIME=crun MARL_THREADS=1 WEIGHT_SYNC_TIMEOUT=900
export VENV="$HOME/envs/marl-race" WANDB_PROJECT=marl-behavioral-v2
export PYTHONPATH="$PWD/src"
unset RESUME SOURCE_CHECKPOINT SEED WORKERS ENVS_PER_WORKER RESERVED_CPUS EVALUATION_WORKERS
unset PREFLIGHT_ONLY WANDB_RUN_ID WANDB_RESUME SCENARIO RUN_ROOT
base="$PWD/outputs/ppo-behavioral-v2"
root="$base/seed-42"
rt=(bash scripts/hpc/runtime.sh python)
if [[ $(git rev-parse HEAD) != 4a4faa792e099f9c30a2ff265663fa0d5aa1dc80 ]]; then
    echo "Run from frozen commit 4a4faa7" >&2
    exit 1
fi

# Slurm runs a spooled copy of this script. Pass the reader path explicitly.
case ${1:-submit} in
    bank)
        "${rt[@]}" "$2" preflight
        if [[ ! -e "$root/bank/manifest.json" ]]; then
            "${rt[@]}" "$2" assemble
        fi
        "${rt[@]}" "$2" validate
        "${rt[@]}" scripts/launch_experiment.py --scenario configs/scenarios/ppo_behavioral_h1.yaml \
            --seed 42 --root "$root/H1" --plan --plan-cpus 30
        exit 0 ;;
    evaluate)
        exec "${rt[@]}" "$2" evaluate --group "$3" --traces ;;
    results)
        exec "${rt[@]}" scripts/behavioral.py --base "$base" --seed 42 aggregate --wandb ;;
    submit) ;;
    *) exit 2 ;;
esac

self=$(realpath "$0")
reader=$(realpath "$(dirname "$self")/../recover_behavioral_42.py")
record="$base/seed-42-recovery.jobs"
[[ -f "$base/protocol.json" && -f "$root/P0.json" && -f "$reader" ]] || {
    echo "Missing original protocol, pin or readers" >&2; exit 1;
}
if [[ -e "$root/H1" || -e "$root/evaluation" || -e "$record" ]]; then
    echo "Existing H1, evaluation or recovery submission. Review before retrying." >&2
    if [[ -f "$record" ]]; then cat "$record"; fi
    exit 1
fi
mkdir -p "$base/logs"
site=(--parsable --partition=reserved-q1wang --account=q1wang --qos=q1wang --nodes=1 --ntasks=1
      --chdir="$PWD" --kill-on-invalid-dep=yes --output="$base/logs/%x-%j.out" --error="$base/logs/%x-%j.err")
cpu=("${site[@]}" --cpus-per-task=2 --mem=12G --time=24:00:00)
gpu=("${site[@]}" --cpus-per-task=30 --gpus-per-task=1 --time=48:00:00)
( set -C; : > "$record" )
submit_job() {
    local label=$1 result
    shift
    result=$(sbatch -J "$label-s42" "$@") || return 1
    job=${result%%;*}
    [[ "$job" =~ ^[0-9]+$ ]] || { echo "Unexpected sbatch response $result" >&2; return 1; }
    printf '%s %s\n' "$label" "$job" | tee -a "$record"
}
submit_job bank-recovery "${cpu[@]}" "$self" bank "$reader"
bank=$job
SEED=42 SCENARIO=configs/scenarios/ppo_behavioral_h1.yaml RUN_ROOT="$root/H1" \
    submit_job H1-v2 "${gpu[@]}" --dependency="afterok:$bank" scripts/hpc/experiment.sbatch
h1=$job
deps=afterok
for group in A B C D; do
    parent=$bank
    if [[ $group == D ]]; then parent=$h1; fi
    submit_job "eval-$group" "${cpu[@]}" --dependency="afterok:$parent" "$self" evaluate "$reader" "$group"
    deps="$deps:$job"
done
submit_job results "${cpu[@]}" --dependency="$deps" "$self" results
