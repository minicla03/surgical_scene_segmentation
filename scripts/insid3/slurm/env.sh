# Common part of the INSID3 job scripts; not a job itself. Slurm runs a copy of the job script from its spool
# directory, so a script finds this file through the path it was submitted with:
#
#   SCRIPT=${SLURM_JOB_ID:+$(scontrol show job "$SLURM_JOB_ID" | sed -n 's/^ *Command=\([^ ]*\).*/\1/p')}; SCRIPT=${SCRIPT:-$0}
#   source "$(dirname "$SCRIPT")/slurm/env.sh"
#
# The job then runs the code of the worktree that holds the script (REPO, also the working directory).
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
INSID3_ENV=${INSID3_ENV:-/work/tesi_cmininno/envs/insid3}
TESI_VENV=${TESI_VENV:-/homes/cmininno/tesi/tesi_venv}
UMAMBA_ENV=${UMAMBA_ENV:-/work/tesi_cmininno/envs/umamba}
INSID3_WORK=${INSID3_WORK:-/work/tesi_cmininno/insid3}      # as WORK in src/insid3/paths.py
LOGS=${LOGS:-/homes/cmininno/tesi/logs}
PY=$INSID3_ENV/bin/python                # explicit: the login profile puts tesi_venv first on PATH
ulimit -c 0
cd "$REPO" || exit 1
echo "repo $REPO | script $SCRIPT"

use_insid3() {        # the INSID3 environment, with deterministic cuBLAS
    unset VIRTUAL_ENV
    export PATH=$INSID3_ENV/bin:$PATH
    export CUBLAS_WORKSPACE_CONFIG=:4096:8
    export PYTHONUNBUFFERED=1
}

bound_malloc() {
    # glibc keeps the freed per-frame temporaries of the evaluation (full-resolution one-hot maps, 150 cell x method
    # per frame) instead of returning them: RSS grew past 48 GB before frame 200 (job 252248; malloc_trim drops 25 GB
    # to 1 GB). A fixed mmap threshold returns them: 5.7 GB peak on the same run (job 252432).
    export MALLOC_MMAP_THRESHOLD_=1048576
    export MALLOC_TRIM_THRESHOLD_=16777216
}

run_resumable() {     # run_resumable ENTRY_POINT.py ARGS...: a job that survives its walltime
    # Ten minutes before the walltime Slurm sends USR1 to this shell (#SBATCH --signal=B:USR1@600), which forwards it
    # to the tool: the tool finishes its current unit of work and exits with 3 (stopped after progress) or 4 (stopped
    # without). On 3 the job resubmits itself with the same arguments, at most MAX_RESUBMIT times (RESUBMIT_COUNT is
    # carried in the environment). On 4, or past the cap, it stops with an error.
    local tool=$1 child code next; shift
    MAX_RESUBMIT=${MAX_RESUBMIT:-5}
    RESUBMIT_COUNT=${RESUBMIT_COUNT:-0}
    nvidia-smi -L
    echo "args: $* | resubmit ${RESUBMIT_COUNT}/${MAX_RESUBMIT} | commit $($PY -c "from src.insid3.bookkeeping import git_commit; print(git_commit('$REPO'))")"   # no git on the nodes
    $PY "$tool" "$@" &
    child=$!
    trap "echo 'USR1 received: forwarding to the tool'; kill -USR1 $child" USR1
    code=0; wait $child || code=$?
    # a trapped signal interrupts wait (code > 128): keep waiting for the tool to finish its unit
    while kill -0 $child 2>/dev/null; do code=0; wait $child || code=$?; done
    echo "runner exit $code"
    if [ $code -eq 3 ]; then
        if [ "$RESUBMIT_COUNT" -ge "$MAX_RESUBMIT" ]; then
            echo "ERROR: still incomplete after $MAX_RESUBMIT resubmissions: not resubmitting"; return 1
        fi
        next=$((RESUBMIT_COUNT + 1))
        sbatch --job-name="$SLURM_JOB_NAME" --export=ALL,RESUBMIT_COUNT=$next,MAX_RESUBMIT="$MAX_RESUBMIT" "$SCRIPT" "$@"
        echo "resubmitted ($next/$MAX_RESUBMIT)"; return 0
    fi
    if [ $code -eq 4 ]; then echo "ERROR: stopped without progress: inspect before resuming"; return 1; fi
    return $code
}
