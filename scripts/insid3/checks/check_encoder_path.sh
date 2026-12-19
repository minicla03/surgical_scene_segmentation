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
#   sbatch scripts/insid3/checks/check_encoder_path.sh [K]
set -eo pipefail
SCRIPT=${SLURM_JOB_ID:+$(scontrol show job "$SLURM_JOB_ID" | sed -n 's/^ *Command=\([^ ]*\).*/\1/p')}; SCRIPT=${SCRIPT:-$0}
source "$(dirname "$SCRIPT")/../slurm/env.sh"
use_insid3
K=${1:-8}
OUT=${OUT:-/work/tesi_cmininno/insid3/runs_check/encoder_path}
REF=${REF:-/work/tesi_cmininno/insid3/runs/dsad_official_test/3a905a327d0333c9}
nvidia-smi -L

# the calibration and the COCO benchmark must debias with the same DINOv3-L basis as the official model
$PY - <<'EOF'
import torch
from src.insid3.model_factory import build_calibration_model, build_model
torch.manual_seed(0)
off = build_model(mask_refiner="bilinear").positional_basis
ours = build_calibration_model("dinov3_l").positional_basis[:, :off.shape[1]]
same = torch.equal(off, ours)
print(f"calibration basis identical to the official one: {same} (max diff {(off - ours).abs().max().item():.2e})")
raise SystemExit(0 if same else 1)
EOF

$PY insid3_experiment.py dataset=dsad split=official eval_split=test encoder=dinov3_l limit_targets=$K \
    out_root=$OUT wandb.enabled=false
RUNS=("$OUT"/dsad_official_test_dinov3_l/*/)
[ ${#RUNS[@]} -eq 1 ] || { echo "ERROR: more than one check run dir"; exit 1; }
$PY scripts/insid3/checks/compare_runs.py "${RUNS[0]}" "$REF" --subset
