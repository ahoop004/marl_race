#!/usr/bin/env bash
#SBATCH --job-name=frozen
#SBATCH --partition=main
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --output=frozen-%A_%a.out
set -euo pipefail
cd "${REPO_DIR:-$HOME/marl_race}"
if command -v module >/dev/null 2>&1 && module is-avail container_env/0.1; then
  module load container_env/0.1 python3/2025.1-py312
fi
export CUDA_VISIBLE_DEVICES=""
export MARL_THREADS=1 PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
# Use a zero-based, contiguous array. One inference process per CPU.
exec bash scripts/hpc/runtime.sh python -m hierarchical.benchmark "$@" \
  --shards "${SLURM_ARRAY_TASK_COUNT:-1}" --shard "${SLURM_ARRAY_TASK_ID:-0}" \
  --workers "${SLURM_CPUS_PER_TASK:-1}" --resume
