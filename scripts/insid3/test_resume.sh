#!/bin/bash
#SBATCH --job-name=insid3-resume-test
#SBATCH --partition=boost_usr_prod
#SBATCH --account=tesi_cmininno
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --constraint="gpu_L40S_45G"  # one GPU model for the whole campaign: INSID3 output depends on it (design doc 9.2)
#SBATCH --output=/homes/cmininno/tesi/logs/insid3_resume_test_%j.out
#SBATCH --error=/homes/cmininno/tesi/logs/insid3_resume_test_%j.err
#
# Resume test of the INSID3 runner (design doc 9.1), on a few DSAD validation frames:
#  A: stopped after 2 targets (stop_after), then resumed to the end;
#  B: uninterrupted;
#  C: stopped by a real SIGUSR1, then resumed;
#  A, B, C must hold identical arrays; a target file with another fingerprint must be refused.
set -o pipefail
ulimit -c 0
PY=/work/tesi_cmininno/envs/insid3/bin/python
unset VIRTUAL_ENV
export PATH=/work/tesi_cmininno/envs/insid3/bin:$PATH
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONUNBUFFERED=1
cd /homes/cmininno/tesi/sss-insid3
nvidia-smi -L
ROOT=/work/tesi_cmininno/insid3/test_runs/$SLURM_JOB_ID
ARGS="dataset=dsad split=official eval_split=val limit_targets=5 draws=2 n_list=[1,4] tag=resumetest wandb.enabled=false"
FAIL=0
check() { if [ "$1" -ne "$2" ]; then echo "FAIL: $3 (exit $1, expected $2)"; FAIL=1; else echo "ok: $3"; fi; }

$PY insid3_experiment.py $ARGS out_root=$ROOT/A stop_after=2; check $? 3 "A stopped after 2 targets"
$PY insid3_experiment.py $ARGS out_root=$ROOT/A; check $? 0 "A resumed to the end"
$PY insid3_experiment.py $ARGS out_root=$ROOT/A; check $? 0 "A rerun with nothing to do"
$PY insid3_experiment.py $ARGS out_root=$ROOT/B; check $? 0 "B uninterrupted"

LOG=$ROOT/C.log; mkdir -p $ROOT
$PY insid3_experiment.py $ARGS out_root=$ROOT/C > $LOG 2>&1 &
PID=$!
until grep -q '^\[runner\] .*: [0-9.]*s$' $LOG 2>/dev/null || ! kill -0 $PID 2>/dev/null; do sleep 5; done
kill -USR1 $PID; wait $PID; CODE=$?; cat $LOG
check $CODE 3 "C stopped by SIGUSR1"
$PY insid3_experiment.py $ARGS out_root=$ROOT/C; check $? 0 "C resumed"

RA=$(ls -d $ROOT/A/*/*); RB=$(ls -d $ROOT/B/*/*); RC=$(ls -d $ROOT/C/*/*)
echo "run dirs: $RA $RB $RC"
$PY scripts/insid3/compare_runs.py $RA $RB; check $? 0 "A == B"
$PY scripts/insid3/compare_runs.py $RA $RC; check $? 0 "A == C"

# a target file written by another configuration must stop the run
F=$(ls $RA/targets/*.npz | head -1); rm "$F"
$PY - "$F" "$(ls $RA/targets/*.npz | head -1)" <<'EOF'
import sys, numpy as np
src = dict(np.load(sys.argv[2])); src["fingerprint_id"] = np.array("other")
np.savez_compressed(sys.argv[1], **src)
EOF
$PY insid3_experiment.py $ARGS out_root=$ROOT/A > $ROOT/refuse.log 2>&1; CODE=$?
grep -q "another configuration" $ROOT/refuse.log && [ $CODE -ne 0 ]; check $? 0 "foreign fingerprint refused"

# W&B monitoring run (offline, nothing uploaded): stopped then resumed with the same run id
export WANDB_DIR=$ROOT/wandb; mkdir -p $WANDB_DIR
WARGS="dataset=dsad split=official eval_split=val limit_targets=3 draws=1 n_list=[1] tag=wandbtest wandb.mode=offline"
$PY insid3_experiment.py $WARGS out_root=$ROOT/W stop_after=1; check $? 3 "W&B run stopped"
$PY insid3_experiment.py $WARGS out_root=$ROOT/W; check $? 0 "W&B run resumed"
ls -d $WANDB_DIR/wandb/offline-run-* 2>/dev/null

echo; [ $FAIL -eq 0 ] && echo "RESUME TEST PASSED" || echo "RESUME TEST FAILED"
exit $FAIL
