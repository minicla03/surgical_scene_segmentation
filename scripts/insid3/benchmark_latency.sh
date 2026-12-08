#!/bin/bash
#SBATCH --job-name=latency-insid3
#SBATCH --partition=boost_usr_prod
#SBATCH --constraint=gpu_L40S_45G      # same GPU model as the baseline benchmark (job 229895) and the INSID3 campaign
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4              # as the baseline benchmark: INSID3's clustering runs on the CPU
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --account=tesi_cmininno
#SBATCH --output=/homes/cmininno/tesi/logs/latency-insid3_%j.out
#SBATCH --error=/homes/cmininno/tesi/logs/latency-insid3_%j.err
#
# Inference latency of INSID3 (DINOv3-L) and of the linear probe, and (by default) of the baselines
# again, in ONE job on ONE L40S, writing ONE table and ONE W&B run (latency_<jobid>):
#   1. tesi_venv     U-Net, Mask2Former Swin-B, Mask2Former R50   (benchmark_inference.py)
#   2. conda umamba  U-Mamba                                      (benchmark_inference.py)
#   3. conda insid3  INSID3 + linear probe                        (benchmark_insid3.py)
# Rerunning the baselines on the same node is what makes the rows directly comparable.
#
#   sbatch scripts/insid3/benchmark_latency.sh                         # everything
#   BASELINES=0 sbatch scripts/insid3/benchmark_latency.sh             # INSID3 only
#   sbatch scripts/insid3/benchmark_latency.sh n_iters=20 n_list=[4]   # overrides of latency_insid3.yaml (phase 3)
#   WANDB=0 sbatch ...                                                 # no W&B
#
# Results: sss-insid3/docs/benchmark/latency_<jobid>/results{,_insid3}.{csv,md}, results.json

set -e
REPO=/homes/cmininno/tesi/sss-insid3
cd "$REPO"
RUN_DIR="docs/benchmark/latency_${SLURM_JOB_ID:-local}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export PYTHONUNBUFFERED=1
WB=()
[[ "${WANDB:-1}" == "0" ]] && WB=(wandb.enabled=false)

echo "Job ${SLURM_JOB_ID} on ${SLURMD_NODENAME} | run dir ${RUN_DIR} | start $(date)"
nvidia-smi
echo "Other jobs on this node:"; squeue -w "${SLURMD_NODENAME}" -h -o "%i %u %j %C %b" || true

if [[ "${BASELINES:-1}" == "1" ]]; then
    echo "===== Phase 1: tesi_venv (U-Net, Mask2Former) ====="
    (
        source /homes/cmininno/tesi/tesi_venv/bin/activate
        python benchmark_inference.py "models_only=[unet,mask2former_swin,mask2former_r50]" env_tag=tesi_venv \
            run_dir="${RUN_DIR}" "${WB[@]}"
    )
    echo "===== Phase 2: conda umamba (U-Mamba) ====="
    (
        module load anaconda3
        module unload cuda/default
        module load cuda/11.8
        source "$(conda info --base)/etc/profile.d/conda.sh"
        unset VIRTUAL_ENV PYTHONHOME PYTHONPATH
        conda activate /work/tesi_cmininno/envs/umamba
        /work/tesi_cmininno/envs/umamba/bin/python benchmark_inference.py "models_only=[u_mamba]" env_tag=umamba \
            run_dir="${RUN_DIR}" "${WB[@]}"
    )
fi

echo "===== Phase 3: conda insid3 (INSID3, linear probe) ====="
(
    unset VIRTUAL_ENV
    export PATH=/work/tesi_cmininno/envs/insid3/bin:$PATH   # the login profile puts tesi_venv first
    export CUBLAS_WORKSPACE_CONFIG=:4096:8                    # as the INSID3 runner
    /work/tesi_cmininno/envs/insid3/bin/python benchmark_insid3.py run_dir="${RUN_DIR}" "${WB[@]}" "$@"
)
echo "End: $(date)"
