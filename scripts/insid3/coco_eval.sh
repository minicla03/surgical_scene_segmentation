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
# Ten minutes before the walltime Slurm sends USR1 to this shell, which forwards it to the runner:
# the evaluation finishes the current fold and exits with 3 (stopped after new targets) or 4 (stopped
# with no new target). On 3 the job resubmits itself with the same arguments, at most MAX_RESUBMIT
# times (RESUBMIT_COUNT is carried in the environment). On 4, or past the cap, it stops with an error.
set -o pipefail
ulimit -c 0
PY=/work/tesi_cmininno/envs/insid3/bin/python   # explicit: the login profile puts tesi_venv first on PATH
unset VIRTUAL_ENV
export PATH=/work/tesi_cmininno/envs/insid3/bin:$PATH
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONUNBUFFERED=1
REPO=/homes/cmininno/tesi/sss-insid3
cd "$REPO"
MAX_RESUBMIT=${MAX_RESUBMIT:-5}
RESUBMIT_COUNT=${RESUBMIT_COUNT:-0}
nvidia-smi -L
echo "args: $* | resubmit ${RESUBMIT_COUNT}/${MAX_RESUBMIT} | commit $($PY -c "import sys; sys.path.insert(0, '$REPO'); from src.insid3.runner import git_commit; print(git_commit('$REPO'))")"

$PY insid3_coco_eval.py "$@" &
CHILD=$!
trap 'echo "USR1 received: forwarding to the runner"; kill -USR1 $CHILD' USR1
wait $CHILD; CODE=$?
# a trapped signal interrupts wait (code > 128): keep waiting for the runner to finish its target
while kill -0 $CHILD 2>/dev/null; do wait $CHILD; CODE=$?; done
echo "runner exit $CODE"

if [ $CODE -eq 3 ]; then
    if [ "$RESUBMIT_COUNT" -ge "$MAX_RESUBMIT" ]; then
        echo "ERROR: still incomplete after $MAX_RESUBMIT resubmissions: not resubmitting"; exit 1
    fi
    NEXT=$((RESUBMIT_COUNT + 1))
    sbatch --job-name="$SLURM_JOB_NAME" --export=ALL,RESUBMIT_COUNT=$NEXT,MAX_RESUBMIT=$MAX_RESUBMIT "$REPO/scripts/insid3/coco_eval.sh" "$@"
    echo "resubmitted ($NEXT/$MAX_RESUBMIT)"; exit 0
fi
if [ $CODE -eq 4 ]; then echo "ERROR: stopped without progress: inspect before resuming"; exit 1; fi
exit $CODE
