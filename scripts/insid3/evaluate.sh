#!/bin/bash
#SBATCH --job-name=insid3-eval
#SBATCH --partition=boost_usr_prod     # all_serial caps at 4 h and ~64 GB per user: too tight for SAR-RARP50
#SBATCH --gres=gpu:1                   # boost_usr_prod only takes GPU jobs; the evaluation itself runs on CPU
#SBATCH --constraint="gpu_A40_45G|gpu_L40S_45G"
#SBATCH --account=tesi_cmininno
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00                # full grid: ~2.5 h for 1040 frames (CholecSeg8k fold0 val, job 252432)
#SBATCH --output=/homes/cmininno/tesi/logs/insid3_eval_%j.out
#SBATCH --error=/homes/cmininno/tesi/logs/insid3_eval_%j.err
#
# Evaluation of a complete INSID3 run directory, on CPU (integer counts, deterministic metrics).
#   sbatch --job-name=insid3-eval-<dataset>-<split>[-<tag>] scripts/insid3/evaluate.sh RUN_DIR [--no-wandb] [--with-distance]
# Rerunning resumes the W&B logging (runs already complete are skipped).
set -eo pipefail
SCRIPT=${SLURM_JOB_ID:+$(scontrol show job "$SLURM_JOB_ID" | sed -n 's/^ *Command=\([^ ]*\).*/\1/p')}; SCRIPT=${SCRIPT:-$0}
source "$(dirname "$SCRIPT")/slurm/env.sh"
use_insid3
bound_malloc
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
$PY scripts/insid3/evaluate.py "$@" --device cpu
