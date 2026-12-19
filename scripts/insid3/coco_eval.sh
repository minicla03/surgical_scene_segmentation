#!/bin/bash
#SBATCH --job-name=insid3-eval-coco-val
#SBATCH --partition=boost_usr_prod
#SBATCH --account=tesi_cmininno
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --signal=B:USR1@600
#SBATCH --constraint="gpu_L40S_45G"  # one GPU model for the whole campaign: INSID3 output depends on it (design doc 9.2)
#SBATCH --output=/homes/cmininno/tesi/logs/insid3_cocoval_%j.out
#SBATCH --error=/homes/cmininno/tesi/logs/insid3_cocoval_%j.err
#
# INSID3 COCO-20i benchmark (val, 4 folds x 1000 official episodes), one encoder per job: Tab. 8 of the paper.
#   sbatch scripts/insid3/coco_eval.sh encoder=surgenetxl_b
# Arguments are passed to insid3_coco_eval.py. Rerunning the same command resumes the run.
# At the walltime it stops cleanly and resubmits itself (slurm/env.sh, run_resumable).
set -eo pipefail
SCRIPT=${SLURM_JOB_ID:+$(scontrol show job "$SLURM_JOB_ID" | sed -n 's/^ *Command=\([^ ]*\).*/\1/p')}; SCRIPT=${SCRIPT:-$0}
source "$(dirname "$SCRIPT")/slurm/env.sh"
use_insid3
run_resumable insid3_coco_eval.py "$@"
