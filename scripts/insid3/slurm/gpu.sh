#!/bin/bash
#SBATCH --job-name=insid3-gpu
#SBATCH --partition=boost_usr_prod
#SBATCH --account=tesi_cmininno
#SBATCH --gres=gpu:1
#SBATCH --constraint="gpu_L40S_45G"   # the GPU model of the runs: INSID3 output depends on it
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=/homes/cmininno/tesi/logs/%x_%j.out
#
# One Python script in the INSID3 environment on the GPU model of the runs.
#   sbatch --job-name=insid3-clusterceiling-dsad-test scripts/insid3/slurm/gpu.sh scripts/insid3/diagnostics/clustering_ceiling.py ARGS
set -eo pipefail
SCRIPT=${SLURM_JOB_ID:+$(scontrol show job "$SLURM_JOB_ID" | sed -n 's/^ *Command=\([^ ]*\).*/\1/p')}; SCRIPT=${SCRIPT:-$0}
source "$(dirname "$SCRIPT")/env.sh"
use_insid3
bound_malloc
$PY "$@"
