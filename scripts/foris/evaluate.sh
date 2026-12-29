#!/bin/bash
#SBATCH --job-name=foris-eval
#SBATCH --partition=all_serial
#SBATCH --account=tesi_cmininno
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=/homes/cmininno/tesi/logs/%x_%j.out
#
# Tables and W&B run of FoRIS against INSID3 on one dataset (all its runs must be finished).
#   sbatch --job-name=foris-eval-dsad-test scripts/foris/evaluate.sh --dataset dsad
set -eo pipefail
SCRIPT=${SLURM_JOB_ID:+$(scontrol show job "$SLURM_JOB_ID" | sed -n 's/^ *Command=\([^ ]*\).*/\1/p')}; SCRIPT=${SCRIPT:-$0}
source "$(dirname "$SCRIPT")/../insid3/slurm/env.sh"
use_insid3
export WANDB_DATA_DIR=$INSID3_WORK/../cache/wandb_data WANDB_DIR=$INSID3_WORK/foris
$PY scripts/foris/evaluate.py "$@"
