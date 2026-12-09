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
ulimit -c 0
PY=/work/tesi_cmininno/envs/insid3/bin/python   # explicit: the login profile puts tesi_venv first on PATH
unset VIRTUAL_ENV
export PATH=/work/tesi_cmininno/envs/insid3/bin:$PATH
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
# glibc keeps the freed per-frame temporaries (full-resolution one-hot maps, 150 cell x method per frame)
# instead of returning them: RSS grew past 48 GB before frame 200 (job 252248; malloc_trim drops 25 GB to
# 1 GB). A fixed mmap threshold returns them: 5.7 GB peak on the same run (job 252432).
export MALLOC_MMAP_THRESHOLD_=1048576
export MALLOC_TRIM_THRESHOLD_=16777216
cd /homes/cmininno/tesi/sss-insid3
$PY scripts/insid3/evaluate.py "$@" --device cpu
