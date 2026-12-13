#!/bin/bash
#SBATCH --job-name=insid3-check-encpath-dsad-test
#SBATCH --partition=boost_usr_prod
#SBATCH --account=tesi_cmininno
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --constraint="gpu_L40S_45G"  # the reference run is on L40S: INSID3 output depends on the GPU model
#SBATCH --output=/homes/cmininno/tesi/logs/insid3_check_encpath_%j.out
#SBATCH --error=/homes/cmininno/tesi/logs/insid3_check_encpath_%j.err
#
# Equivalence check of the encoder-study path (design doc 11.3): encoder=dinov3_l with the paper values must
# reproduce the existing DSAD test run (official hub model) bit for bit on the first K targets.
#   sbatch scripts/insid3/check_encoder_path.sh [K]
set -o pipefail
ulimit -c 0
PY=/work/tesi_cmininno/envs/insid3/bin/python
unset VIRTUAL_ENV
export PATH=/work/tesi_cmininno/envs/insid3/bin:$PATH
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONUNBUFFERED=1
REPO=/homes/cmininno/tesi/sss-insid3
cd "$REPO"
K=${1:-8}
OUT=${OUT:-/work/tesi_cmininno/insid3/runs_check/encoder_path}
REF=/work/tesi_cmininno/insid3/runs/dsad_official_test/3a905a327d0333c9
nvidia-smi -L

# the calibration and the COCO benchmark must debias with the same DINOv3-L basis as the official model
$PY - <<'EOF' || exit 1
import torch
from src.insid3 import calibration as C
from src.insid3 import fast
torch.manual_seed(0)
off = fast.build_official_model(model_size="large", image_size=1024, mask_refiner="bilinear").positional_basis
ours = C.build_model("dinov3_l").positional_basis[:, :off.shape[1]]
same = torch.equal(off, ours)
print(f"calibration basis identical to the official one: {same} (max diff {(off - ours).abs().max().item():.2e})")
raise SystemExit(0 if same else 1)
EOF

$PY insid3_experiment.py dataset=dsad split=official eval_split=test encoder=dinov3_l limit_targets=$K \
    out_root=$OUT wandb.enabled=false || exit 1
RUN=$(ls -d $OUT/dsad_official_test_dinov3_l/*/ | head -1)
[ "$(ls -d $OUT/dsad_official_test_dinov3_l/*/ | wc -l)" -eq 1 ] || { echo "ERROR: more than one check run dir"; exit 1; }
$PY scripts/insid3/check_encoder_path.py "$RUN" "$REF"
