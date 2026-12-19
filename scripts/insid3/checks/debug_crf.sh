#!/bin/bash
#SBATCH --job-name=insid3-crfdbg
#SBATCH --partition=all_usr_prod
#SBATCH --account=tesi_cmininno
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --constraint="gpu_L40S_45G|gpu_A40_45G|gpu_RTX_A5000_24G"
#SBATCH --output=/homes/cmininno/tesi/logs/insid3_crfdbg_%j.out
#SBATCH --error=/homes/cmininno/tesi/logs/insid3_crfdbg_%j.out
nvidia-smi --query-gpu=name,driver_version,compute_cap --format=csv,noheader
SCRIPT=${SLURM_JOB_ID:+$(scontrol show job "$SLURM_JOB_ID" | sed -n 's/^ *Command=\([^ ]*\).*/\1/p')}; SCRIPT=${SCRIPT:-$0}
source "$(dirname "$SCRIPT")/../slurm/env.sh"
use_insid3
export CUDA_HOME=/homes/admin/spack/opt/spack/linux-x86_64_v2/cuda-12.6.3-5bnsoh34idtrmyuv5yipqwwk5p22eidf
export PATH=$INSID3_ENV/bin:$CUDA_HOME/bin:/homes/admin/spack/opt/spack/linux-x86_64_v2/ninja-1.13.2-7be22eyiza56ugkeahp74mfsioycovzh/bin:$PATH CUDA_LAUNCH_BLOCKING=1 CUDA_MODULE_LOADING=EAGER
export EXTDIR=$(mktemp -d /tmp/trivext.XXXX)
$PY -c "import torch; print('torch', torch.__version__, torch.version.cuda); import ctypes; v=ctypes.c_int(); ctypes.CDLL('libcudart.so.12').cudaRuntimeGetVersion(ctypes.byref(v)); print('cudart', v.value)"
$PY scripts/insid3/checks/debug_crf.py
