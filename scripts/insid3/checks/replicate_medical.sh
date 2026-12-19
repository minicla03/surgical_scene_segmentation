#!/bin/bash
#SBATCH --job-name=insid3-repl
#SBATCH --partition=all_usr_prod
#SBATCH --account=tesi_cmininno
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --constraint="gpu_L40S_45G|gpu_A40_45G|gpu_RTXPro6000B_96G|gpu_RTX_A5000_24G"  # Ampere+ only: bf16/tf32 native
#SBATCH --output=/homes/cmininno/tesi/logs/insid3_repl_%j.out
#SBATCH --error=/homes/cmininno/tesi/logs/insid3_repl_%j.err

# Sanity replication of INSID3 (arXiv:2603.28480, Table 1, one-shot) on its medical datasets,
# using the official code in /homes/cmininno/tesi/INSID3 (independent of this repo's pipeline).
# Paper targets (mIoU): ISIC 54.4, Chest X-Ray (lung) 78.8.
# Runs both without and with CRF refinement (paper: bilinear upsampling + CRF).
# CRF built from github.com/netw0rkf10w/CRF @13a123f into the insid3 env (CUDA 12.6), with two local fixes:
# setup.py archs sm_80/86/89 (+PTX), and linking with the system ld (the conda compiler_compat ld 2.44
# corrupts the .nv_fatbin section -> 'device kernel image is invalid').
set -eo pipefail
SCRIPT=${SLURM_JOB_ID:+$(scontrol show job "$SLURM_JOB_ID" | sed -n 's/^ *Command=\([^ ]*\).*/\1/p')}; SCRIPT=${SCRIPT:-$0}
source "$(dirname "$SCRIPT")/../slurm/env.sh"
INSID3=$($PY -c "from src.insid3.paths import INSID3_ROOT; print(INSID3_ROOT)")
ISIC_IN=$INSID3/data/ISIC/ISIC2018_Task1-2_Training_Input

# 1) ISIC DR-Adapter split (resize to 512x512 into class folders 1/2/3); needs pandas -> tesi_venv.
cd $INSID3/data/ISIC
$TESI_VENV/bin/python ISIC_Split.py
for d in 1 2 3; do echo "ISIC fold $d: $(ls $ISIC_IN/$d | wc -l)"; done
echo "(expected 208 / 1867 / 519)"

# 2) INSID3 inference in the repo's conda env. Call its python explicitly: the login profile
#    activates tesi_venv, which would otherwise shadow the conda env on PATH.
use_insid3
cd $INSID3
nvidia-smi -L
$PY -c "import torch, CRF; import torchvision; from torchvision.ops import nms; print('torch', torch.__version__, 'tv', torchvision.__version__, 'cuda', torch.cuda.is_available(), 'CRF ok')"
# VARIANTS selects the runs, e.g. sbatch --export=ALL,VARIANTS=crf to rerun only the CRF runs.
VARIANTS=${VARIANTS:-"nocrf crf"}
for ds in isic lung; do
  for tag in $VARIANTS; do
    crf=$([ "$tag" = crf ] && echo "--crf-mask-refinement" || echo "")
    $PY inference_segmentation.py --dataset $ds --exp-name repl-$ds-$tag --output-dir output $crf \
      || echo "FAILED $ds $tag"
  done
done
