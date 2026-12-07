#!/bin/bash
#SBATCH --job-name=insid3-fasteq
#SBATCH --partition=all_usr_prod
#SBATCH --account=tesi_cmininno
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --constraint="gpu_L40S_45G|gpu_A40_45G|gpu_RTXPro6000B_96G|gpu_RTX_A5000_24G"  # Ampere+ only: bf16/tf32 native
#SBATCH --output=/homes/cmininno/tesi/logs/insid3_fasteq_%j.out
#SBATCH --error=/homes/cmininno/tesi/logs/insid3_fasteq_%j.err

# Equivalence of the fast INSID3 path (src/insid3/fast.py) with the official predict_mask.
set -eo pipefail
ulimit -c 0
PY=/work/tesi_cmininno/envs/insid3/bin/python   # explicit: the login profile puts tesi_venv first on PATH
unset VIRTUAL_ENV
export PATH=/work/tesi_cmininno/envs/insid3/bin:$PATH
cd /homes/cmininno/tesi/sss-insid3
nvidia-smi -L
$PY scripts/insid3/check_fast_equivalence.py --out /homes/cmininno/tesi/logs/insid3_fasteq_${SLURM_JOB_ID}.json
