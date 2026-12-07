#!/bin/bash
#SBATCH --job-name=insid3-eval
#SBATCH --partition=all_serial
#SBATCH --account=tesi_cmininno
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=/homes/cmininno/tesi/logs/insid3_eval_%j.out
#SBATCH --error=/homes/cmininno/tesi/logs/insid3_eval_%j.err
#
# Evaluation of a complete INSID3 run directory, on CPU (integer counts, deterministic metrics).
#   sbatch scripts/insid3/evaluate.sh RUN_DIR [--no-wandb] [--with-distance]
# Rerunning resumes the W&B logging (runs already complete are skipped).
set -eo pipefail
ulimit -c 0
PY=/work/tesi_cmininno/envs/insid3/bin/python   # explicit: the login profile puts tesi_venv first on PATH
unset VIRTUAL_ENV
export PATH=/work/tesi_cmininno/envs/insid3/bin:$PATH
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
cd /homes/cmininno/tesi/sss-insid3
$PY scripts/insid3/evaluate.py "$@" --device cpu
