#!/usr/bin/env bash
# Submit one standard V4 seed or the paper plan, from the checkout root.
set -euo pipefail
mode=${1:-42}
[[ $mode =~ ^(4[234]|paper)$ ]] || { echo "Usage: $0 [42|43|44|paper]" >&2; exit 2; }
unset RESUME SOURCE_CHECKPOINT WORKERS ENVS_PER_WORKER RESERVED_CPUS EVALUATION_WORKERS PREFLIGHT_ONLY
base="$PWD/outputs/ppo-behavioral-v4"
batch=scripts/hpc/experiment.sbatch
tool="bash scripts/hpc/runtime.sh python scripts/behavioral.py"
common=(--parsable --partition=reserved-q1wang --account=q1wang --qos=q1wang
        --nodes=1 --ntasks=1 --time=48:00:00)
declare -A jobs
lanes=("" "" "")
slot=0

select_seed() {
    export SEED=$1
    root="$base/seed-$SEED"
    mkdir -p "$root/logs"
    jobs=()
}

submit_behavioral() {
    local name=$1 deps=$2 job
    shift 2
    local options=()
    if [[ -n $deps ]]; then options+=(--dependency="afterok:$deps"); fi
    job=$(sbatch "${common[@]}" -J "$name-s$SEED" --output="$root/logs/%x-%j.out" \
        --error="$root/logs/%x-%j.err" "${options[@]}" "$@")
    job=${job%%;*}
    [[ $job =~ ^[0-9]+$ ]] || { echo "Unexpected sbatch response: $job" >&2; exit 1; }
    jobs[$name]=$job
    echo "$name-s$SEED $job"
    if [[ $mode == paper ]]; then echo "$name-s$SEED $job" >>"$base/paper-submission/jobs.txt"; fi
}

train_behavioral() {
    local name=$1 scenario=$2 deps=$3
    shift 3
    # Keep three GPU chains across the entire paper submission.
    if [[ $mode == paper && -n ${lanes[slot]} && :$deps: != *":${lanes[slot]}:"* ]]; then
        deps="${deps:+$deps:}${lanes[slot]}"
    fi
    RUN_ROOT="$root/$name" SCENARIO="configs/scenarios/ppo_behavioral_$scenario.yaml" \
        submit_behavioral "$name" "$deps" --cpus-per-task=30 --gpus-per-task=1 "$batch" "$@"
    lanes[slot]=${jobs[$name]}
    slot=$(((slot+1)%3))
}

cpu_behavioral() {
    submit_behavioral "$1" "$2" --cpus-per-task=1 --wrap="$tool $3"
}

full_seed() {
    local id b i deps
    local skills=(A B S T R) extra=()
    for id in P0 P1 P2; do
        if [[ $mode == paper ]]; then
            extra=(--set 'checkpoint.milestones=[1843200,2703360]')
            if [[ $id == P2 ]]; then extra=(--set 'checkpoint.milestones=[2703360]'); fi
        fi
        train_behavioral "$id" "${id,,}" "" "${extra[@]}"
    done
    for b in P0 P1; do
        deps=""
        for i in "${!skills[@]}"; do
            id="L$((i+1))-$b"
            train_behavioral "$id" section "${jobs[$b]}" \
                --set experiment.backbone="$b" --set environment.section.skill="${skills[i]}"
            deps="${deps:+$deps:}${jobs[$id]}"
        done
        cpu_behavioral "bank-$b" "$deps" "assemble --seed $SEED --backbone $b"
        train_behavioral "H1-$b" h1 "${jobs[bank-$b]}" --set experiment.backbone="$b"
    done
    cpu_behavioral evaluate "${jobs[P2]}:${jobs[H1-P0]}:${jobs[H1-P1]}" "evaluate --seed $SEED --group A B C D"
    cpu_behavioral aggregate "${jobs[evaluate]}" "aggregate --seed $SEED --wandb"
}

if [[ $mode != paper ]]; then
    select_seed "$mode"
    full_seed
    exit 0
fi

# Check the completed seed before submitting any work. Never overwrite a prior launch.
for file in "$base"/seed-42/{bank-P{0,1}/manifest.json,evaluation/{A-P0,A-P1,B-P0,B-P1,C,D-P0,D-P1,E-P0,E-P1}.{json,jsonl}}; do
    [[ -s $file ]] || { echo "Missing V4 input: $file" >&2; exit 1; }
done
for dir in "$base"/seed-{43,44} "$base"/seed-42/P{0,1,2}-matched; do
    [[ ! -e $dir ]] || { echo "Existing run directory: $dir" >&2; exit 1; }
done
mkdir "$base/paper-submission" || { echo "Check prior paper submission before retrying" >&2; exit 1; }
select_seed 42
deps=""
for id in P0 P1 P2; do
    if [[ ! -s "$root/$id/train/step_2703360.pt" ]]; then
        train_behavioral "$id-matched" "${id,,}" "" --set behavioral.total_steps=2703360 \
            --set 'checkpoint.milestones=[2703360]' --set "experiment.name=$id-matched-s42"
        deps="${deps:+$deps:}${jobs[$id-matched]}"
    fi
done
cpu_behavioral F "$deps" "evaluate --seed 42 --group F"
reports=${jobs[F]}
for seed in 43 44; do
    select_seed "$seed"
    full_seed
    for b in P0 P1; do
        cpu_behavioral "E-$b" "${jobs[evaluate]}" "evaluate --seed $seed --group E --backbone $b"
    done
    cpu_behavioral F "${jobs[evaluate]}" "evaluate --seed $seed --group F"
    reports+=":${jobs[E-P0]}:${jobs[E-P1]}:${jobs[F]}"
done
cpu_behavioral paper-report "$reports" "paper-report --seeds 42 43 44"
