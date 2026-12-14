#!/usr/bin/env bash
# One queued allocation per ID. PHASE2_ROOT owns the pin and all run directories.
set -euo pipefail
export REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_DIR"
export MARL_RUNTIME=${MARL_RUNTIME:-crun} VENV=${VENV:-$HOME/envs/marl-race} MARL_THREADS=1 RESUME=0
unset PROFILE STEPS_PER_TASK WORKERS ENVS_PER_WORKER RESERVED_CPUS PREFLIGHT_ONLY SEED
if [[ -n ${P0_PIN:-} && -z ${PHASE2_ROOT:-} ]]; then
    PHASE2_ROOT=${P0_PIN%/source/p0.pt}
fi
root=$(realpath -m "${PHASE2_ROOT:-$PWD/outputs/ppo-unified-v1-phase2}")
export SOURCE_CHECKPOINT=${P0_PIN:-$root/source/p0.pt}
export SEED=${PHASE2_SEED:-42}
dry=0
jobs=()
extra=()
for arg; do
    case "$arg" in
        --dry-run) dry=1 ;;
        --resume) RESUME=1 ;;
        --extend) RESUME=1; extra=(--extend-specialist) ;;
        lora) jobs+=(L{1..5}) ;;
        full) jobs+=(F{1..5}) ;;
        generalized) jobs+=(P{5..8}) ;;
        all) jobs+=(L{1..5} F{1..5} P{5..8}) ;;
        [LF][1-5]|P[5-8]) jobs+=("$arg") ;;
        *) echo "Unknown argument $arg" >&2; exit 2 ;;
    esac
done
if ((! ${#jobs[@]})); then jobs=(L{1..5} F{1..5} P{5..8}); fi
if [[ "$SOURCE_CHECKPOINT" != "$root/source/p0.pt" ]] ||
   { (( !dry )) && [[ ! -r "$SOURCE_CHECKPOINT" || ! -r "$root/source/p0.json" ]]; }; then
    echo "Pin P0 under $root/source before submission" >&2; exit 2
fi
if (( ${#extra[@]} )) && [[ " ${jobs[*]}" == *" P"* ]]; then
    echo "Extension applies only to specialists" >&2; exit 2
fi
declare -A seen
for id in "${jobs[@]}"; do
    [[ ! ${seen[$id]+yes} ]] || continue
    seen[$id]=1
    export SCENARIO="scenarios/ppo_${id,,}.yaml" RUN_ROOT="$root/$id"
    cmd=(sbatch --parsable --partition=reserved-q1wang --account=q1wang --qos="${QOS:-q1wang}"
        --nodes=1 --ntasks=1 --cpus-per-task=30 --gpus-per-task=1 --time="${WALLTIME:-48:00:00}"
        --job-name="phase2-$id" --output="$root/$id-%j.out" --error="$root/$id-%j.err")
    if [[ -n ${NODELIST:-} ]]; then cmd+=(--nodelist="$NODELIST"); fi
    cmd+=(scripts/hpc/experiment.sbatch "${extra[@]}")
    if ((dry)); then
        printf 'SCENARIO=%q RUN_ROOT=%q SOURCE_CHECKPOINT=%q RESUME=%q ' "$SCENARIO" "$RUN_ROOT" "$SOURCE_CHECKPOINT" "$RESUME"
        printf '%q ' "${cmd[@]}"
        printf '\n'
        continue
    fi
    if ((RESUME)); then
        [[ -f "$RUN_ROOT/launch_manifest.yaml" ]] || { echo "Missing manifest $RUN_ROOT" >&2; exit 2; }
    else
        mkdir "$RUN_ROOT" || { echo "Use --resume or a new PHASE2_ROOT" >&2; exit 2; }
    fi
    if ! job=$("${cmd[@]}"); then
        if ((!RESUME)); then rmdir "$RUN_ROOT"; fi
        exit 1
    fi
    printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$id" "$job" "$SCENARIO" "$RUN_ROOT" "$RESUME" "${extra[*]}" | tee -a "$root/jobs.tsv"
done
