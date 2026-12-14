#!/usr/bin/env bash
# bash scripts/hpc/unified.sh [--dry-run] [--resume] [P0 ... P4 | P9 | P10]
set -euo pipefail
export REPO_DIR=${REPO_DIR:-$HOME/marl_race} VENV=${VENV:-$HOME/envs/marl-race}
export MARL_RUNTIME=${MARL_RUNTIME:-crun} MARL_THREADS=1 RESUME=0
cd "$REPO_DIR"
root=${UNIFIED_ROOT:-$PWD/outputs/ppo-unified-v1}
dry=0
jobs=()
for arg; do
    case "$arg" in
        --dry-run) dry=1 ;;
        --resume) RESUME=1 ;;
        P[0-4]|P9|P10) jobs+=("$arg") ;;
        *) echo "Unknown argument $arg" >&2; exit 2 ;;
    esac
done
if ((! ${#jobs[@]})); then jobs=(P0 P1 P2 P3 P4); fi
unset SOURCE_CHECKPOINT PROFILE SEED STEPS_PER_TASK WORKERS ENVS_PER_WORKER RESERVED_CPUS PREFLIGHT_ONLY
for id in "${jobs[@]}"; do
    export SCENARIO="scenarios/ppo_${id,,}.yaml" RUN_ROOT="$root/$id"
    cmd=(sbatch --parsable --partition=reserved-q1wang --account=q1wang --nodes=1 --ntasks=1
        --cpus-per-task=30 --gpus-per-task=1 --time="${WALLTIME:-24:00:00}" --job-name="unified-$id"
        --output="$root/$id-%j.out" --error="$root/$id-%j.err")
    if [[ -n ${QOS:-} ]]; then cmd+=(--qos="$QOS"); fi
    if [[ -n ${NODELIST:-} ]]; then cmd+=(--nodelist="$NODELIST"); fi
    cmd+=(scripts/hpc/experiment.sbatch)
    if ((dry)); then
        printf 'SCENARIO=%q RUN_ROOT=%q RESUME=%q ' "$SCENARIO" "$RUN_ROOT" "$RESUME"
        printf '%q ' "${cmd[@]}"
        printf '\n'
        continue
    fi
    mkdir -p "$root"
    if ((RESUME)); then
        [[ -f "$RUN_ROOT/launch_manifest.yaml" ]] || { echo "Missing manifest $RUN_ROOT" >&2; exit 2; }
    else
        mkdir "$RUN_ROOT" || { echo "Use --resume or a new UNIFIED_ROOT" >&2; exit 2; }
    fi
    if ! job=$("${cmd[@]}"); then
        if ((!RESUME)); then rmdir "$RUN_ROOT"; fi
        exit 1
    fi
    printf '%s\t%s\t%s\t%s\t%s\n' "$id" "$job" "$SCENARIO" "$RUN_ROOT" "$RESUME" | tee -a "$root/jobs.tsv"
done
