#!/usr/bin/env bash
#SBATCH --job-name=race-experiment
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-task=1
#SBATCH --time=4-00:00:00
#SBATCH --output=race-experiment-%j.out
#SBATCH --error=race-experiment-%j.err
# Override hardware with sbatch options; pass Python options after this filename.
CPU_INDEPENDENT=0
REPO_DIR=${REPO_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}
source "$REPO_DIR/scripts/hpc/launch_independent.sh" "$@"
