# INSID3: replication of the paper's medical results

Date: 2026-12-06. Status: **done, replication successful.**

## Purpose

Before INSID3 is run on our surgical datasets, we check that our setup reproduces the numbers in the paper. If it does,
a low score on surgical data can be put down to the domain and not to a bug in our setup.

Scope: the two medical datasets in the paper's main table, ISIC 2018 and Chest X-ray. The other benchmarks (COCO-20i,
LVIS, iSAID, SUIM, PASCAL-Part, PACO-Part, PerMIS) and the baselines (Matcher, GF-SAM) were left out on purpose: they
say nothing about whether our setup is correct.

## Results

One-shot mIoU (%). Paper values are from Table 1 of Cuttano et al., *INSID3: Training-Free In-Context Segmentation
with DINOv3*, CVPR 2026, [arXiv:2603.28480](https://arxiv.org/abs/2603.28480).

| Dataset     | Paper | Ours, with CRF | Difference | Ours, without CRF |
|-------------|------:|---------------:|-----------:|------------------:|
| ISIC 2018   |  54.4 |       **55.8** |       +1.4 |              55.5 |
| Chest X-ray |  78.8 |       **79.0** |       +0.2 |              77.6 |

The runs with CRF follow the paper (bilinear upsampling, then CRF), so they are the ones to compare with the paper.
Both are within 1.5 points of the paper. CRF adds 0.3 points on ISIC and 1.4 on Chest X-ray.

The episodes (a random reference/target pair per episode, 600 per dataset) are drawn with `np.random` and seed 0. They
are not the episodes used in the paper, so a gap of about one point is expected. We ran a single seed, so there is no
estimate of the spread between runs.

## Setup

| Item | Value |
|---|---|
| Code | Official repository [visinf/INSID3](https://github.com/visinf/INSID3), commit `0c165a1`, in `tesi/INSID3`, used unchanged |
| Backbone | DINOv3 ViT-L/16, `dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth` |
| Hyperparameters | Repository defaults, which are the paper's: image size 1024, `svd_comps` 500, `tau` 0.6, `merge_thresh` 0.2, `crf_size` 640 |
| Protocol | 1-shot, 600 episodes per dataset, seed 0 |
| ISIC data | ISIC 2018 Task 1 training set (2594 images), split into classes 1/2/3 with the DR-Adapter script (208 / 1867 / 519 images, as expected) |
| Chest X-ray data | Kaggle "chest-xray-masks-and-labels" (800 images, 704 masks) |
| Hardware | NVIDIA L40S, driver 615.71, CUDA 12.6 |
| Software | torch 2.14.1+cu126, torchvision 0.29.1+cu126, CRF from netw0rkf10w/CRF @ `13a123f` (built locally, see below) |
| Slurm jobs | 247078 (without CRF), 247801 (with CRF) |
| Run outputs | `tesi/INSID3/output/repl-{isic,lung}-{nocrf,crf}_1206_*/log.txt` |
| Inference time | About 368 s for ISIC and 792 s for Chest X-ray, with CRF |

## Reproducing

```bash
# from the sss-insid3 worktree
sbatch scripts/insid3/checks/replicate_medical.sh                              # all runs, with and without CRF
sbatch --export=ALL,VARIANTS=crf scripts/insid3/checks/replicate_medical.sh    # only the runs with CRF
```

The data is in `/work/tesi_cmininno/insid3_data`, linked as `tesi/INSID3/data`, and the weights are linked into
`tesi/INSID3/pretrain/`. `scripts/insid3/checks/debug_crf.sh` checks that the CRF extension runs on the GPU.

## Environment issues found and fixed

The conda environment `/work/tesi_cmininno/envs/insid3` needed four fixes before the replication would run:

1. **Python on PATH.** The login profile activates `tesi_venv`, which stays ahead of the conda environment on `PATH`
   even after `conda activate`. The job script calls `envs/insid3/bin/python` explicitly.
2. **torchvision.** It had been installed as `0.29.2+cu132`, which does not match torch `+cu126`. Its C operators did
   not load (`operator torchvision::nms does not exist`). We replaced it with `0.29.1+cu126` (0.29.2 does not exist
   for cu126) and left torch untouched.
3. **CRF build.** The library is optional in the INSID3 repository. Two problems had to be fixed:
   - The library's `setup.py` targets only sm_70. It was patched locally to build for sm_80, sm_86 and sm_89, plus PTX.
     The clone is in `/work/tesi_cmininno/src/CRF`.
   - When setuptools runs under conda it links with the conda linker (`compiler_compat/ld`, binutils 2.44). That
     linker corrupts the `.nv_fatbin` section of the shared library, and every kernel launch then fails with
     `device kernel image is invalid`. Linking with the system linker fixes it:
     `LDSHARED`/`LDCXXSHARED="/usr/bin/g++ -pthread -shared"`. Any other CUDA extension built in this environment
     will hit the same problem.
4. **Torch dependencies outside the environment.** `typing_extensions`, `filelock` and `fsspec` are loaded from
   `~/.local/lib/python3.10`, not from the environment. This works, but the environment does not stand on its own.

The job runs only on Ampere or newer GPUs (L40S, A40, RTX A5000, RTX Pro 6000). The repository runs inference in
bf16/tf32, which Turing GPUs such as the RTX 6000 do not support natively.

## Conclusion

Our INSID3 setup reproduces the paper's medical results to within 1.5 points of mIoU. It can be used as is on the
surgical datasets. The next step is the integration design: reference selection (see
`docs/insid3_reference_extraction_design.md`) and evaluation on CholecSeg8k, SAR-RARP50 and DSAD.
