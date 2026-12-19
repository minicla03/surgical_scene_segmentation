#!/bin/bash
#SBATCH --job-name=insid3-golden
#SBATCH --partition=boost_usr_prod
#SBATCH --account=tesi_cmininno
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --constraint="gpu_L40S_45G"  # INSID3 output depends on the GPU model: the two sides must share it
#SBATCH --output=/homes/cmininno/tesi/logs/insid3_golden_%j.out
#SBATCH --error=/homes/cmininno/tesi/logs/insid3_golden_%j.err
#
# Golden outputs of the INSID3 pipeline, to prove that a code change leaves the results identical.
# Run it on the old and on the new code, then compare the two output trees with checks/compare_golden.py.
#   sbatch scripts/insid3/checks/golden.sh REPO OUT PART      (PART: dsad | cholec | sar | coco | latency)
set -eo pipefail
REPO=$1; OUT=$2; PART=$3
PY=/work/tesi_cmininno/envs/insid3/bin/python
unset VIRTUAL_ENV
export PATH=/work/tesi_cmininno/envs/insid3/bin:$PATH
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONUNBUFFERED=1
export MALLOC_MMAP_THRESHOLD_=1048576 MALLOC_TRIM_THRESHOLD_=16777216
cd "$REPO"
nvidia-smi -L
MANIFESTS=/work/tesi_cmininno/insid3/manifests_n5

run() {   # runner on 8 targets, then its evaluation
    $PY insid3_experiment.py out_root="$OUT/runs" manifest_dir=$MANIFESTS limit_targets=8 draws=2 "n_list=[1,5,16]" \
        wandb.enabled=false eval_split=test "$@"
}
case $PART in
dsad)
    run dataset=dsad split=official
    run dataset=dsad split=official encoder=surgenetxl_s
    run dataset=dsad split=official encoder=lemonfm_s4 ;;
cholec) run dataset=cholec_seg8k split=fold0 ;;
sar)    run dataset=sarrarp50 split=official ;;
coco)
    for enc in dinov3_l surgenetxl_s lemonfm_s4; do
        $PY insid3_calibrate.py encoder=$enc limit=100 check_official=5 tag=golden out_root="$OUT/calibration"
    done
    for enc in dinov3_l surgenetxl_s; do    # one fold of four: no summary, exit 0
        $PY insid3_coco_eval.py encoder=$enc "folds=[0]" episodes=100 check_official=5 out_root="$OUT/coco_val"
    done ;;
latency)    # pipelines compared with Runner.process_target; the times themselves are not comparable
    $PY benchmark_insid3.py run_dir="$OUT/latency" n_frames=4 n_warmup=1 n_iters=4 "n_list=[1,4]" \
        "encoders=[dinov3_s]" wandb.enabled=false
    $PY benchmark_insid3.py run_dir="$OUT/latency_official" n_frames=4 n_warmup=1 n_iters=4 "n_list=[4]" \
        wandb.enabled=false ;;
*) echo "unknown part $PART"; exit 2 ;;
esac
if [ -d "$OUT/runs" ] && [[ $PART == dsad || $PART == cholec || $PART == sar ]]; then
    case $PART in dsad) P="dsad_*";; cholec) P="cholec_*";; sar) P="sarrarp50_*";; esac
    for d in "$OUT"/runs/$P/*/; do
        $PY scripts/insid3/evaluate.py "$d" --no-wandb --manifest-dir $MANIFESTS --device cpu
    done
fi
echo GOLDEN_OK
