#!/usr/bin/env bash
# Run from the V4 checkout containing the completed seed.
set -euo pipefail
seed=${1:-42}
[[ $seed =~ ^[0-9]+$ ]] || { echo "Expected numeric seed" >&2; exit 2; }
root="$PWD/outputs/ppo-behavioral-v4/seed-$seed"
for file in "$root"/bank-P{0,1}/manifest.json "$root"/evaluation/{C,D-P0,D-P1}.{json,jsonl}; do
    [[ -s $file ]] || { echo "Missing V4 input: $file" >&2; exit 1; }
done
mkdir -p "$root/logs"
common=(--parsable --partition=reserved-q1wang --account=q1wang --qos=q1wang
        --nodes=1 --ntasks=1 --cpus-per-task=1 --time=48:00:00
        --output="$root/logs/%x-%j.out" --error="$root/logs/%x-%j.err")
tool="bash scripts/hpc/runtime.sh python scripts/behavioral.py"
deps=afterok
for bank in P0 P1; do
    job=$(sbatch "${common[@]}" -J "E-$bank-s$seed" \
        --wrap="$tool evaluate --group E --backbone $bank --seed $seed")
    echo "E-$bank $job"
    deps+=":${job%%;*}"
done
report=$(sbatch "${common[@]}" -J "adapter-report-s$seed" --dependency="$deps" \
    --wrap="$tool adapter-report --seed $seed")
echo "adapter-report $report"
echo "Results: $root/adapter-analysis"
