#!/usr/bin/env bash
# CPU integration fixture. One temporary root, no scheduler or tracking service.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
base=$(mktemp -d -t behavioral-smoke-XXXXXXXX)
root=$base/seed-42
echo "$base"
stage() { python3 scripts/behavioral.py "$@" --base "$base" --smoke; }
train() {
    local name=$1 scenario=$2 budget=$3
    shift 3
    python3 run.py --scenario "configs/scenarios/ppo_behavioral_$scenario.yaml" --output-dir "$root/$name/train" \
        --set paths.output_root="$base" --set wandb.enabled=false --set execution.params.device=cpu --set experiment.parallel_envs=1 \
        --set experiment.envs_per_worker=2 --set experiment.async_evaluation=false --set experiment.total_steps="$budget" \
        --set algorithm.params.n_steps=16 --set algorithm.params.frames_per_batch=8 --set algorithm.params.batch_size=8 \
        --set algorithm.params.n_epochs=1 --set evaluation.every_steps=16 --set evaluation.episodes=1 \
        --set environment.max_steps=7 --set checkpoint.every_updates=1 "$@"
}
train P0 p0 16
panel='evaluation.map_bundles=[speed/practice_speed_01/practice_speed_01.yaml]'
train P1 p1 16 --set "$panel"
single='++evaluation.map_bundles=[circle_02/circle_02.yaml]'
train P2 p2 16 --set "$single"
train P3 p3 16 --set "$single"
skills=(A B S T R)
for backbone in P0 P1; do
    for i in "${!skills[@]}"; do
        train "L$((i+1))-$backbone" section 16 --set experiment.backbone="$backbone" \
            --set environment.section.skill="${skills[i]}"
    done
    stage assemble --backbone "$backbone"
    stage validate --backbone "$backbone"
    h1=(--set experiment.backbone="$backbone" --set hierarchical.rollout_ll_steps=32
        --set algorithm.params.minibatches=2 --set "$single" --set experiment.async_evaluation=true)
    train "H1-$backbone" h1 80 "${h1[@]}" --set ++experiment.stop_after_steps=32
    train "H1-$backbone" h1 80 "${h1[@]}" --resume "$root/H1-$backbone/train/latest.pt"
done
stage evaluate --group A B C D
stage evaluate --group D
stage aggregate
stage status
