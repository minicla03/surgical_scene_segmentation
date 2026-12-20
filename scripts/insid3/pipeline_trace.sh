#!/bin/bash
#SBATCH --job-name=insid3-trace
#SBATCH --partition=boost_usr_prod
#SBATCH --account=tesi_cmininno
#SBATCH --gres=gpu:1
#SBATCH --constraint="gpu_L40S_45G"   # the GPU model of the runs: the traced maps must match the stored ones
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=/homes/cmininno/tesi/logs/insid3_trace_%j.out
#SBATCH --error=/homes/cmininno/tesi/logs/insid3_trace_%j.err
#
# Stage-by-stage INSID3 trace for notebooks/insid3_pipeline_analysis.ipynb.
#   sbatch --job-name=insid3-trace-<what> scripts/insid3/pipeline_trace.sh --runs RUN ... --out DIR
set -eo pipefail
SCRIPT=${SLURM_JOB_ID:+$(scontrol show job "$SLURM_JOB_ID" | sed -n 's/^ *Command=\([^ ]*\).*/\1/p')}; SCRIPT=${SCRIPT:-$0}
source "$(dirname "$SCRIPT")/slurm/env.sh"
use_insid3
$PY scripts/insid3/pipeline_trace.py "$@"
