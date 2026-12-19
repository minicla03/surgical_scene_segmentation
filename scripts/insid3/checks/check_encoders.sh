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

# GPU checks of the encoder study's encoders (check_encoders.py).
set -eo pipefail
SCRIPT=${SLURM_JOB_ID:+$(scontrol show job "$SLURM_JOB_ID" | sed -n 's/^ *Command=\([^ ]*\).*/\1/p')}; SCRIPT=${SCRIPT:-$0}
source "$(dirname "$SCRIPT")/../slurm/env.sh"
use_insid3
nvidia-smi -L
$PY scripts/insid3/checks/check_encoders.py --out /homes/cmininno/tesi/logs/insid3_encoders/encchk_${SLURM_JOB_ID}.json
