# Segmentation metrics convention

Applies to **every model** (U-Net, U-Mamba, Mask2Former Swin-B, Mask2Former R50) and every dataset: evaluation always
goes through `MetricManager` ([src/metrics/metric_manager.py](../src/metrics/metric_manager.py)), configured by the
training configs (`evaluation.metrics`). No model computes its own metrics.

## 1. Evaluation pipeline

1. The model produces class scores at the **input resolution** (Mask2Former brings them back to the input with
   bilinear interpolation; U-Net and U-Mamba already work at that resolution).
2. `argmax` over the classes, then one-hot. The target is the class mask at the same resolution.
3. **Resolution of the metrics** (`evaluation.native_resolution`):
   - `true` — **CholecSeg8k, every run except the de Jong recipe**: metrics are computed against the **native
     annotation (480×854)**. The class scores are cropped of any padding, upsampled bilinearly to the native size
     (`src/engine/trainer.py::to_native_resolution`) and compared with the original mask, which is kept aside before
     preprocessing (`KeepNativeMaskd`). HD95 and ASSD are in native pixels. Models with different input sizes
     (240×432, 512×512) are therefore compared on the same pixels. The loss stays at the input resolution.
   - `false` — **DSAD, SAR-RARP50 and the CholecSeg8k de Jong runs**: metrics at the **preprocessing resolution**
     (384×480 for DSAD; 384×672 for SAR-RARP50, 16:9 like the original frames; 512×512 for de Jong, as the paper
     presumably did). Distances are in pixels of that grid, so de Jong HD95 / ASSD are **not** on the same grid as the
     other CholecSeg8k runs (to declare).
4. If a config adds padding (`preprocessing.padding`), prediction and mask are cropped to the frame region before any
   metric: padding pixels never enter the metrics (`ValidRegion`).
5. Classes listed in `data.excluded_classes` (CholecSeg8k: Blood, Cystic Duct, Hepatic Vein, Liver Ligament) are
   **N/A in every metric** and their ground-truth pixels are **ignored** like padding: a prediction on them is neither
   a true nor a false positive of any class (pixels removed from the confusion matrix and zeroed in the one-hot maps of
   the per-image metrics). CholecSeg8k is therefore evaluated on the 9 classes of Grammatikopoulou et al. and de Jong
   et al.

## 2. Metrics

| W&B key | What it measures | Implementation |
|---|---|---|
| `dice`, `iou` | Dice / IoU **per image**; macro = mean over the classes of each image, then over images | `monai.metrics.DiceMetric`, `monai.metrics.MeanIoU` |
| `dice_classwise`, `iou_classwise` | same per-image values, averaged **per class first** (over the images where the class is in the GT), then over the evaluable classes. `iou_classwise` is the mIoU of Grammatikopoulou et al. | `MetricManager._classwise_macro` |
| `dice_acc`, `iou_acc` | Dice / IoU **accumulated** over the whole evaluated set (TP/FP/FN summed over all pixels of all images) | C×C confusion matrix |
| `hd95` | 95th-percentile Hausdorff distance, per image | `monai.metrics.HausdorffDistanceMetric` |
| `assd` | average symmetric surface distance, per image (de Jong et al.); CholecSeg8k only | `monai.metrics.SurfaceDistanceMetric(symmetric=True)` |
| `<metric>_std` | standard deviation **over images** of the per-image value (mean over the evaluable classes of the image): the "± SD" of de Jong et al. For `dice`, `iou`, `hd95`, `assd` | `MetricManager._masked_std` |

Per-class keys: `<split>_per_class/<metric>/<class>`, e.g. `val_per_class/dice_acc/liver`.

### 2.1 Per-image Dice and IoU (MONAI 1.3.0)

Parameters: `include_background=True`, `reduction="mean"`, `ignore_empty=True` (default), `get_not_nans=False`.

Per image and per class: `Dice = 2·TP / (|GT| + |Pred|)`, `IoU = TP / (|GT| + |Pred| − TP)`.
If `|GT| = 0` the value is **NaN**, neither 0 nor 1. If `|GT| > 0` and the class is never predicted, the value is 0.

Per-class value = mean over images, ignoring NaN. Macro = mean over the classes of each image, then over images.

**Consequence:** false positives on images whose GT does not contain the class **are not counted**.

### 2.2 Accumulated Dice and IoU

With `TP_c`, `FP_c`, `FN_c` summed over the whole evaluated set:

- `Dice_acc_c = 2·TP_c / (2·TP_c + FP_c + FN_c)`
- `IoU_acc_c = TP_c / (TP_c + FP_c + FN_c)`

The class is N/A if it has no GT pixel in the whole evaluated set (`TP_c + FN_c = 0`). False positives on any image are
counted. Macro = mean over the evaluable classes of the per-class accumulated values.

The two families are not alternatives: both are reported (§5).

### 2.3 HD95

Parameters: `include_background=True`, `percentile=95`, `reduction="mean"`, Euclidean distance, symmetric
(`directed=False`: maximum of the two directions), in pixels.

Special cases (applied in `MetricManager._distance_buffer`):

- class absent from the image GT → **NaN** (N/A, left out of the averages);
- class present in the GT but never predicted (MONAI returns `inf`) → **image diagonal** (largest possible error), so
  predicting nothing is never rewarded and the mean stays finite.

HD95 is expensive: it is not computed on the training set; on validation every `evaluation.hd95_freq` epochs
(default 10) and on every epoch that may be the last one (`Trainer._hd95_due`); always in the final evaluation.

### 2.4 ASSD and standard deviation (de Jong et al.)

ASSD: `SurfaceDistanceMetric(include_background=True, symmetric=True, distance_metric="euclidean")`, mean of the
boundary distances in both directions, in pixels. Same special cases as HD95 (§2.3: NaN if the class is absent from the
image GT, image diagonal if present but not predicted) and same epochs (`hd95_freq`). Enabled only in the CholecSeg8k
training configs (`configs/training/{baseline,dejong}/cholec_seg8k.yaml`) for the comparison with de Jong et al.; DSAD
and SAR-RARP50 do not compute it.

`<metric>_std`: per image, the mean over the evaluable classes present (as for `dice`), then the sample standard
deviation (n−1) over the images; images with no evaluable class are left out; NaN with fewer than two images. It is the
spread **across the images** of one run, different from the standard deviation **across folds / seeds** of the
aggregation (§4).

To declare in the comparison with de Jong: they do not state whether background enters the Dice average, at which
resolution they measure ASSD, or how they treat a class that is never predicted.

### 2.5 Training metrics, qualitative Dice and monitors

- **Train metrics (`train/*`) are diagnostic only** and not comparable with validation: augmented images, model in
  train mode, input resolution (also on CholecSeg8k, where validation is at native resolution). Class mask: the classes
  of the fold's train set (K-fold) or every class with ground truth, not the validation mask
  (`Trainer.train_evaluable_classes`); `data.excluded_classes` stay N/A.
- **Qualitative Dice** (choice of the worst / best images, Dice column of the tables): per-image Dice over the classes
  present in the GT or in the prediction, at the input resolution; `data.excluded_classes` are not scored and their
  pixels are ignored, as in the metrics. Used only to pick the images.
- **Early-stopping and scheduler monitors** may only use metrics produced at every epoch (`MetricManager.per_epoch_names`:
  not `hd95`, `assd` or their `_std`). An invalid monitor makes the run fail at start-up. The de Jong recipe monitors
  the validation **loss** (as the paper), every other recipe `dice_acc`.

## 3. N/A rule (identical for every metric)

- A class **without GT pixels** in the evaluated set is **N/A (NaN)**, never 0, and is left out of every average.
- In the K-fold a class is evaluable on a held-out set only if it is **also in the train set of that fold**. Otherwise it
  is N/A there (even if it is in the GT: without having seen it in training, a 0 would not measure the model). See
  [src/datasets/kfold.py](../src/datasets/kfold.py).
- Classes present in a single video pin that video to train and are never evaluated.
- `data.excluded_classes` are N/A everywhere, whatever the evaluable mask (§1.5).
- A class absent from a held-out set by construction of the split (spleen in DSAD, absent from validation and test;
  Connective Tissue in the CholecSeg8k test folds) is N/A **even if the model predicts it**, and is excluded from the
  average. The number of pixels the model assigns to it is reported instead (§3.1).
- **0 is only for classes that can appear in the evaluated set**: present in the GT and never predicted.

### 3.1 Pixels assigned to each class

For **every** (non-masked) class, `pred_pixels` (pixels assigned by the model in the evaluated set) and
`pred_pixel_percentage` (% of the evaluated pixels) are recorded from the column sums of the confusion matrix.
Per-class keys: `<split>_per_class/pred_pixels/<class>` and `.../pred_pixel_percentage/<class>`; in the final summaries
`final/<tag>_per_class/pred_pixels/<class>`. `cv_summary.py` collects them in a dedicated table (`*_pred_pixels.csv`)
with the number of runs in which the class is evaluable: for N/A classes (0 runs) this is the number to report.

## 4. Final values per run

At the end of every run (one fold, or one seed on an official split) the model is evaluated with the **last-epoch
weights** (`last`; with early stopping, the stopping epoch) and with the **best checkpoint** (`best`, selected on the
validation monitor), computing **all** metrics (HD95 and ASSD included) on validation and on the **test** set.

- Every experiment needs a test set: `start_experiment.py` stops right after the split (before training) if it is
  missing, or if train / validation / test share frames or groups (videos, surgeries).
- The test set never enters early stopping or best-checkpoint selection.
- If the best-checkpoint file is missing, no `best` results are produced (`last` weights are never reported as best).
- With the K-fold, a class is evaluable on the test set if it is present in the fold's train set.
- **Runs without validation** (fixed literature split with `validation: null`, §2.1 of
  [baseline_protocol.md](baseline_protocol.md)): every epoch is run, there is no best checkpoint, early stopping must be
  disabled and `ReduceLROnPlateau` follows the **training** value of `scheduler_monitor`. Only `test_last` is produced.

Code: `src/engine/evaluation.py`. W&B keys: `final/last/*`, `final/best/*`, `final/test_last/*`, `final/test_best/*`,
`final/*_per_class/*`, `final/best_epoch`, `final/last_epoch`, `final/test_{best,last}_epoch` (epoch of the weights
used, the same as for validation), `final/stopped_early`; for the test also `qualitative/test_{last,best}` and
`test/{last,best}/confusion_matrix`.

**Copy on disk.** Before the W&B summary, `save_final_results` writes `<output_dir>/final_results_lr<lr>.json` (the
run's checkpoint folder): `final.{val,test}_{best,last}` with `metrics` and `per_class`, the epochs, `stopped_early`,
`best_score` and the per-epoch `history` of train and validation. N/A = `null`. The file is also uploaded to the W&B
run files, but stays on disk if the sync fails.

`scripts/backfill_classwise.py` adds `final/<tag>/{dice,iou}_classwise` to W&B runs logged before these keys existed,
from the per-class values already in the summary (dry run by default, `--apply` to write; existing keys are never
overwritten).

**Aggregation** (`cv_summary.py`): mean and standard deviation (ddof=1) over the runs in which a class is evaluable,
with the number of valid runs. A class never evaluable has 0 valid runs and mean N/A. Across folds the standard deviation
includes data variability; across seeds it measures training randomness only (see
[cross_validation.md](cross_validation.md)).

## 5. What to report in the thesis

- Primary metric for model comparisons: to be agreed with the supervisor (proposal: `dice_acc` / `iou_acc`, stable
  for rare classes), with per-image `dice` / `iou` as a check.
- For the comparison with the literature on CholecSeg8k: `iou_classwise` (Grammatikopoulou et al.) and
  `dice` / `assd` with their `_std` (de Jong et al.), on the 9 evaluated classes.
- HD95 in pixels, with the convention of §2.3, stating the grid (native or input).
- The number of evaluated classes and, for each, the number of valid folds / runs.

## 6. Known limitations

- Per-image metrics have high variance for rare classes present in few frames.
- A class present in few frames gives unreliable values under any convention.
- Early stopping monitors `dice_acc` (accumulated Dice, counts false positives) with `min_delta = 1e-3`: a smaller gain
  neither resets the patience nor replaces the best checkpoint, so the best epoch depends on this convention. The de
  Jong recipe uses the validation loss instead.
- `last` is chosen by early stopping (indirect selection on validation).
- **Validation loss.** Classes seen only in training produce false positives in validation that cross-entropy
  penalises more and more as the model grows confident, so the validation loss stays high (CholecSeg8k). This is why
  early stopping and checkpoint selection use the accumulated validation Dice, not the loss (except de Jong, which
  follows the paper).
