#!/bin/bash
#SBATCH --job-name=insid3-notebook
#SBATCH --partition=all_serial
#SBATCH --account=tesi_cmininno
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=/homes/cmininno/tesi/logs/insid3_notebook_%j.out
#SBATCH --error=/homes/cmininno/tesi/logs/insid3_notebook_%j.err
#
# Executes a notebook in place with the tesi_venv kernel (CPU only).
#   sbatch --job-name=insid3-notebook-<what> scripts/insid3/execute_notebook.sh NOTEBOOK [OUTPUT]
set -eo pipefail
SCRIPT=${SLURM_JOB_ID:+$(scontrol show job "$SLURM_JOB_ID" | sed -n 's/^ *Command=\([^ ]*\).*/\1/p')}; SCRIPT=${SCRIPT:-$0}
source "$(dirname "$SCRIPT")/slurm/env.sh"
source "$TESI_VENV/bin/activate"
NB="$1"; OUT="${2:-$1}"
jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=3000 --ExecutePreprocessor.kernel_name=python3 \
    --output "$(basename "$OUT")" --output-dir "$(dirname "$OUT")" "$NB"
