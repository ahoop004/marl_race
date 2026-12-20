#!/usr/bin/env bash
# Submit one Behavioral V4 seed on Wahab, from the checkout root.
set -euo pipefail
export SEED=${1:-42}
[[ $SEED =~ ^4[234]$ ]] || { echo "Usage: $0 [42|43|44]" >&2; exit 2; }
unset RESUME SOURCE_CHECKPOINT WORKERS ENVS_PER_WORKER RESERVED_CPUS EVALUATION_WORKERS PREFLIGHT_ONLY
root="$PWD/outputs/ppo-behavioral-v4/seed-$SEED"
mkdir -p "$root/logs"
common=(--parsable --partition=reserved-q1wang --account=q1wang --qos=q1wang
        --nodes=1 --ntasks=1 --time=48:00:00 --output="$root/logs/%x-%j.out" --error="$root/logs/%x-%j.err")
cpu=(--cpus-per-task=1)
gpu=(--cpus-per-task=30 --gpus-per-task=1)
batch=scripts/hpc/experiment.sbatch
tool="bash scripts/hpc/runtime.sh python scripts/behavioral.py"
submit_behavioral() {
    local name=$1 job
    shift
    job=$(sbatch "${common[@]}" -J "$name-s$SEED" "$@") || return 1
    job=${job%%;*}
    echo "$name-s$SEED $job" >&2
    echo "$job"
}

declare -A jobs
for id in P0 P1 P2; do
    jobs[$id]=$(RUN_ROOT="$root/$id" SCENARIO="configs/scenarios/ppo_behavioral_${id,,}.yaml" \
        submit_behavioral "$id" "${gpu[@]}" "$batch")
done

skills=(A B S T R)
for b in P0 P1; do
    deps=afterok
    for i in "${!skills[@]}"; do
        id="L$((i+1))-$b"
        job=$(RUN_ROOT="$root/$id" SCENARIO=configs/scenarios/ppo_behavioral_section.yaml \
            submit_behavioral "$id" "${gpu[@]}" --dependency="afterok:${jobs[$b]}" "$batch" \
            --set experiment.backbone="$b" --set environment.section.skill="${skills[i]}")
        deps+=":$job"
    done
    bank=$(submit_behavioral "bank-$b" "${cpu[@]}" --dependency="$deps" \
        --wrap="$tool assemble --seed $SEED --backbone $b")
    jobs[H1-$b]=$(RUN_ROOT="$root/H1-$b" SCENARIO=configs/scenarios/ppo_behavioral_h1.yaml \
        submit_behavioral "H1-$b" "${gpu[@]}" --dependency="afterok:$bank" "$batch" \
        --set experiment.backbone="$b")
done

evaluation=$(submit_behavioral evaluate "${cpu[@]}" \
    --dependency="afterok:${jobs[P2]}:${jobs[H1-P0]}:${jobs[H1-P1]}" \
    --wrap="$tool evaluate --seed $SEED --group A B C D")
submit_behavioral aggregate "${cpu[@]}" --dependency="afterok:$evaluation" \
    --wrap="$tool aggregate --seed $SEED --wandb"
