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
source /homes/cmininno/tesi/tesi_venv/bin/activate
cd /homes/cmininno/tesi/sss-insid3
NB="$1"; OUT="${2:-$1}"
jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=3000 --ExecutePreprocessor.kernel_name=python3 \
    --output "$(basename "$OUT")" --output-dir "$(dirname "$OUT")" "$NB"
