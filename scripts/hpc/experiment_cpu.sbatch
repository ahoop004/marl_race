#!/usr/bin/env bash
#SBATCH --job-name=race-cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --output=race-cpu-%j.out
#SBATCH --error=race-cpu-%j.err

# Account, QoS, memory and time come from the selected partition or sbatch flags.
CPU_INDEPENDENT=1
REPO_DIR=${REPO_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}
source "$REPO_DIR/scripts/hpc/launch_independent.sh" "$@"
