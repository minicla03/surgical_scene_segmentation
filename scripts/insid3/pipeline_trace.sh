#!/bin/bash
#SBATCH --job-name=insid3-trace
#SBATCH --partition=boost_usr_prod
#SBATCH --account=tesi_cmininno
#SBATCH --gres=gpu:1
#SBATCH --constraint="gpu_L40S_45G"   # the GPU model of the runs: the traced maps must match the stored ones
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=/homes/cmininno/tesi/logs/insid3_trace_%j.out
#SBATCH --error=/homes/cmininno/tesi/logs/insid3_trace_%j.err
#
# Stage-by-stage INSID3 trace for notebooks/insid3_pipeline_analysis.ipynb.
#   sbatch --job-name=insid3-trace-<what> scripts/insid3/pipeline_trace.sh --runs RUN ... --out DIR
set -eo pipefail
ulimit -c 0
PY=/work/tesi_cmininno/envs/insid3/bin/python
unset VIRTUAL_ENV
export PATH=/work/tesi_cmininno/envs/insid3/bin:$PATH
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONUNBUFFERED=1
cd /homes/cmininno/tesi/sss-insid3
$PY scripts/insid3/pipeline_trace.py "$@"
