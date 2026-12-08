# DSAD evaluation with the protocol of Jenke et al.

Our DSAD models re-evaluated with the Dice / IoU convention of Jenke et al. (IJCARS 2024, arXiv 2402.19340), so they
can be compared with the published multi-organ results. This is a **secondary** evaluation: the thesis metrics are
those of [metrics_convention.md](metrics_convention.md).

## 1. Protocol

Jenke et al.: "the dice is calculated per image and averaged subsequently over all images".

| Aspect | Jenke protocol (here) | Our convention (`dice`) |
|---|---|---|
| Per-image value of a class absent from both GT and prediction | **1** | N/A (NaN), left out |
| Per-image value of a class absent from the GT but predicted | 0 | N/A (NaN), left out |
| Per-class value | mean over **all** images | mean over the images with the class in the GT |
| Overall score | mean of the per-class values | mean over the classes of each image, then over images |
| Background | reported with and without | included |

- A class absent from the GT of every image of the set (spleen) is left out of the overall score.
- IoU is computed with the same convention (Jenke et al. report no IoU).
- Values are computed at the DSAD input resolution (384 × 480), on exactly the class maps our metrics see (same
  transforms, same crop, same argmax): the script hooks `MetricManager.update`. Our standard metrics are recomputed in
  the same pass as a sanity check against W&B.

## 2. Runs and execution

For every DSAD run of the three seeds (42, 43, 44), both `best` and `last` checkpoints, on validation and test. One
learning rate per model: 1e-4 for U-Net and the Mask2Former models, 1e-3 for U-Mamba.

```bash
cd /homes/cmininno/tesi/training_script/baseline
sbatch eval_jenke.sh venv   --out docs/jenke_protocol/venv.json   <run dir>:<lr> ...   # U-Net, Mask2Former
sbatch eval_jenke.sh umamba --out docs/jenke_protocol/umamba.json <run dir>:<lr> ...   # U-Mamba
```

The job runs in `surgical_scene_segmentation/` (`--chdir`), so `--out` is relative to it; `<run dir>` is a checkpoint
folder, e.g. `/work/tesi_cmininno/checkpoint/dsad/U-Net/seed42:1e-4`.

Script: `scripts/eval_jenke_protocol.py`. Nothing is written to W&B. Outputs in
[docs/jenke_protocol/](jenke_protocol/): `venv.json` (U-Net, Mask2Former), `umamba.json` (U-Mamba), and the job logs.
Each JSON has, per run (`<run dir>:<lr>`), the W&B run id and for `best` / `last`: epoch and, for `val` / `test`,
the number of images, per-class Dice / IoU, `mean_{dice,iou}_{with,no}_bg` and our metrics (`ours`).

## 3. Results (test set, 365 images)

Mean ± standard deviation over the 3 seeds (ddof = 1).

| Model | LR | Weights | Dice (with bg) | IoU (with bg) | Dice (no bg) | IoU (no bg) |
|---|---|---|---|---|---|---|
| U-Net | 1e-4 | best | 0.601 ± 0.031 | 0.558 ± 0.030 | 0.541 ± 0.036 | 0.497 ± 0.035 |
| U-Net | 1e-4 | last | 0.595 ± 0.033 | 0.553 ± 0.032 | 0.534 ± 0.038 | 0.491 ± 0.038 |
| U-Mamba | 1e-3 | best | 0.589 ± 0.075 | 0.547 ± 0.075 | 0.526 ± 0.087 | 0.483 ± 0.088 |
| U-Mamba | 1e-3 | last | 0.630 ± 0.042 | 0.590 ± 0.043 | 0.574 ± 0.048 | 0.533 ± 0.050 |
| Mask2Former Swin-B (scratch) | 1e-4 | best | 0.749 ± 0.010 | 0.706 ± 0.011 | 0.715 ± 0.012 | 0.671 ± 0.012 |
| Mask2Former Swin-B (scratch) | 1e-4 | last | 0.756 ± 0.011 | 0.715 ± 0.011 | 0.722 ± 0.013 | 0.680 ± 0.012 |
| Mask2Former Swin-B (ADE20k) | 1e-4 | best | 0.821 ± 0.035 | 0.790 ± 0.037 | 0.796 ± 0.041 | 0.764 ± 0.043 |
| Mask2Former Swin-B (ADE20k) | 1e-4 | last | 0.837 ± 0.002 | 0.807 ± 0.002 | 0.814 ± 0.002 | 0.784 ± 0.002 |
| Mask2Former Swin-B (ImageNet backbone) | 1e-4 | best | 0.820 ± 0.021 | 0.786 ± 0.021 | 0.794 ± 0.024 | 0.759 ± 0.024 |
| Mask2Former Swin-B (ImageNet backbone) | 1e-4 | last | 0.839 ± 0.006 | 0.807 ± 0.007 | 0.817 ± 0.006 | 0.782 ± 0.007 |

### Checkpoint chosen on validation with the Jenke protocol

Per seed, the weights (`best` or `last`) with the higher **validation** Dice (with bg, Jenke protocol); then the test
values of those weights, mean ± SD over the 3 seeds. These are the values on the presentation slides. Test data are not
used for the choice.

| Model | LR | Weights chosen (seed 42 / 43 / 44) | Test Dice (with bg) |
|---|---|---|---|
| U-Net | 1e-4 | best / best / best | 0.601 ± 0.031 |
| U-Mamba | 1e-3 | last / last / last | 0.630 ± 0.042 |
| Mask2Former Swin-B (scratch) | 1e-4 | last / best / best | 0.752 ± 0.015 |
| Mask2Former Swin-B (ADE20k) | 1e-4 | best / best / last | 0.840 ± 0.005 |
| Mask2Former Swin-B (ImageNet backbone) | 1e-4 | last / last / last | 0.839 ± 0.006 |

## 4. Reading the numbers

- Jenke scores are much higher than our `dice_acc` for the same weights (e.g. U-Net seed 42, best: 0.579 vs 0.436),
  because images where a class is correctly absent score 1 and false positives on images without the class are not
  penalised beyond a 0 for that image.
- The convention matters most for rare organs: a class present in few test images is dominated by the "empty = 1"
  images.
- The DSAD test set is small (5 surgeries); `best` and `last` differ by up to 0.09 within one seed (U-Mamba seed 42).
