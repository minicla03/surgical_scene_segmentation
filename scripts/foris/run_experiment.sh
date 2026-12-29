#!/bin/bash
#SBATCH --job-name=foris-run-cholec-test
#SBATCH --partition=boost_usr_prod
#SBATCH --account=tesi_cmininno
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --signal=B:USR1@600
#SBATCH --constraint="gpu_L40S_45G"  # the GPU model of the INSID3 runs
#SBATCH --output=/homes/cmininno/tesi/logs/%x_%j.out
#
# FoRIS on the test frames of one video (docs/foris/design.md); resumes and resubmits itself as the INSID3 runs.
#   sbatch --job-name=foris-run-cholec-fold0-test-video18 scripts/foris/run_experiment.sh split=fold0 group=video18
set -eo pipefail
SCRIPT=${SLURM_JOB_ID:+$(scontrol show job "$SLURM_JOB_ID" | sed -n 's/^ *Command=\([^ ]*\).*/\1/p')}; SCRIPT=${SCRIPT:-$0}
source "$(dirname "$SCRIPT")/../insid3/slurm/env.sh"
use_insid3
run_resumable foris_experiment.py "$@"
