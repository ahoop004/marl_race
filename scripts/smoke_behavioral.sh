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
        --set wandb.enabled=false --set execution.params.device=cpu --set experiment.parallel_envs=1 \
        --set experiment.envs_per_worker=2 --set experiment.async_evaluation=false --set experiment.total_steps="$budget" \
        --set algorithm.params.n_steps=16 --set algorithm.params.frames_per_batch=8 --set algorithm.params.batch_size=8 \
        --set algorithm.params.n_epochs=1 --set evaluation.every_steps=16 --set evaluation.episodes=1 \
        --set environment.max_steps=7 --set checkpoint.every_updates=1 "$@"
}
stage freeze
train P0 p0 16
python3 -m application.behavioral "$root/P0/train" "$root/P0.pt"
panel='evaluation.map_bundles=[speed/practice_speed_01/practice_speed_01.yaml]'
train P1 p1 32 --set 'checkpoint.milestones=[16]' --set "$panel"
pin="paths.pretrained_checkpoint=$root/P0.pt"
python3 run.py --scenario configs/scenarios/ppo_behavioral_section.yaml --eval --eval-protocol selection \
    --checkpoint "$root/P0.pt" --set "$pin" --set evaluation.episodes=1 --set execution.params.device=cpu \
    --output-dir "$root/calibration/A"
skills=(A B S T R)
for i in "${!skills[@]}"; do
    train "L$((i+1))" section 16 --set "$pin" --set environment.section.skill="${skills[i]}"
done
stage assemble
stage validate
h1=(--set hierarchical.behavioral_manifest="$root/bank/manifest.json" --set hierarchical.rollout_ll_steps=32
    --set algorithm.params.minibatches=2 --set "$panel" --set experiment.async_evaluation=true)
train H1 h1 80 "${h1[@]}" --set ++experiment.stop_after_steps=32
train H1 h1 80 "${h1[@]}" --resume "$root/H1/train/latest.pt"
stage validate
for group in A B C D; do stage evaluate --group "$group" --traces; done
stage evaluate --group D --traces
stage aggregate
stage status
