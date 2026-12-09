#!/bin/bash
#SBATCH --job-name=insid3-encchk
#SBATCH --partition=boost_usr_prod
#SBATCH --account=tesi_cmininno
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --constraint="gpu_L40S_45G"  # the campaign GPU model
#SBATCH --output=/homes/cmininno/tesi/logs/insid3_encoders/encchk_%j.out
#SBATCH --error=/homes/cmininno/tesi/logs/insid3_encoders/encchk_%j.err

# GPU checks of the encoder study's encoders (scripts/insid3/check_encoders.py).
set -eo pipefail
ulimit -c 0
PY=/work/tesi_cmininno/envs/insid3/bin/python   # explicit: the login profile puts tesi_venv first on PATH
unset VIRTUAL_ENV
export PATH=/work/tesi_cmininno/envs/insid3/bin:$PATH
cd /homes/cmininno/tesi/sss-insid3
nvidia-smi -L
$PY scripts/insid3/check_encoders.py --out /homes/cmininno/tesi/logs/insid3_encoders/encchk_${SLURM_JOB_ID}.json
