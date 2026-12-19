#!/bin/bash
#SBATCH --job-name=insid3-run
#SBATCH --partition=boost_usr_prod
#SBATCH --account=tesi_cmininno
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --signal=B:USR1@600
#SBATCH --constraint="gpu_L40S_45G"  # one GPU model for the whole campaign: INSID3 output depends on it (design doc 9.2)
#SBATCH --output=/homes/cmininno/tesi/logs/insid3_run_%j.out
#SBATCH --error=/homes/cmininno/tesi/logs/insid3_run_%j.err
#
# INSID3 experiment, one (dataset, split, evaluated set) per job (design doc section 9.1).
#   sbatch scripts/insid3/run_experiment.sh dataset=dsad split=official eval_split=test
# Arguments are passed to insid3_experiment.py. Rerunning the same command resumes the run.
# At the walltime it stops cleanly and resubmits itself (slurm/env.sh, run_resumable).
set -eo pipefail
SCRIPT=${SLURM_JOB_ID:+$(scontrol show job "$SLURM_JOB_ID" | sed -n 's/^ *Command=\([^ ]*\).*/\1/p')}; SCRIPT=${SCRIPT:-$0}
source "$(dirname "$SCRIPT")/slurm/env.sh"
use_insid3
run_resumable insid3_experiment.py "$@"
