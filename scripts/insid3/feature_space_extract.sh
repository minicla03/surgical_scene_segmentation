#!/bin/bash
#SBATCH --job-name=insid3-features
#SBATCH --partition=boost_usr_prod
#SBATCH --account=tesi_cmininno
#SBATCH --gres=gpu:1
#SBATCH --constraint="gpu_A40_45G|gpu_L40S_45G"
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/homes/cmininno/tesi/logs/insid3_features_%j.out
#SBATCH --error=/homes/cmininno/tesi/logs/insid3_features_%j.err
#
# DINOv3 feature space samples for notebooks/dinov3_feature_space.ipynb.
#   sbatch --job-name=insid3-features-<what> scripts/insid3/feature_space_extract.sh --datasets NAME:SPLIT ... --split val --out DIR
set -eo pipefail
SCRIPT=${SLURM_JOB_ID:+$(scontrol show job "$SLURM_JOB_ID" | sed -n 's/^ *Command=\([^ ]*\).*/\1/p')}; SCRIPT=${SCRIPT:-$0}
source "$(dirname "$SCRIPT")/slurm/env.sh"
use_insid3
$PY scripts/insid3/feature_space_extract.py "$@"
