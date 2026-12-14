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
ulimit -c 0
PY=/work/tesi_cmininno/envs/insid3/bin/python
unset VIRTUAL_ENV
export PATH=/work/tesi_cmininno/envs/insid3/bin:$PATH
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONUNBUFFERED=1
cd /homes/cmininno/tesi/sss-insid3
$PY scripts/insid3/feature_space_extract.py "$@"
