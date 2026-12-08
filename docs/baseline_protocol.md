# Baseline Experimental Protocol

Surgical scene (multi-class semantic) segmentation on CholecSeg8k, DSAD and SAR-RARP50.

## 1. Models

All models are trained and evaluated through the same pipeline: same data splits, metric implementation and final
evaluation. Preprocessing, augmentation and optimisation are shared too, except for the de Jong recipe (§3.1, §4.1).

| Model | Family | Initialisation | Main configuration |
|---|---|---|---|
| **U-Net** | CNN | From scratch | MONAI 2D `UNet`; channels 32-64-128-256-512; four stride-2 levels; 3×3 kernels; 2 residual units per block; PReLU; instance normalisation; no dropout |
| **U-Mamba** (`UMambaBot`) | State-space / CNN hybrid | From scratch | 6 stages; features 32-64-128-256-320-320; 3×3 kernels; stages 2–5 use stride 2, stages 1 and 6 stride 1; 2 convolutions per stage; Mamba block in the bottleneck; no deep supervision |
| **Mask2Former Swin-B** | Transformer | From scratch | Hugging Face `Mask2FormerForUniversalSegmentation`, Swin-B backbone, 100 queries; architecture of `facebook/mask2former-swin-base-ade-semantic` |
| **Mask2Former Swin-B, pretrained** | Transformer | ADE20k, or ImageNet backbone only | Same architecture; `model.pretrained.source=ade20k`: whole model from the ADE20k checkpoint, class head re-initialised; `source=imagenet`: only the Swin-B backbone (`microsoft/swin-base-patch4-window12-384`), decoders random. Backbone not frozen |
| **Mask2Former R50 (de Jong)** | Transformer | ADE20k (MMSegmentation), or ImageNet-1k backbone only | ResNet-50 Mask2Former as in de Jong et al. (arXiv 2412.03401). ADE20k weights: MMSegmentation `mask2former_r50_8xb2-160k_ade20k-512x512`, converted to the HF format; ImageNet variant: torchvision `IMAGENET1K_V1` ResNet-50, decoders random. All layers trained. CholecSeg8k only, with the de Jong recipe |

- U-Mamba uses the network from the official repository, but is trained with this project's pipeline, **not** with the
  nnU-Net v2 training pipeline (its planning, preprocessing, augmentation and schedule are not used).
- U-Mamba requires a separate software environment (Python 3.10, PyTorch 2.0.1, CUDA 11.8; see
  [umamba_config.md](umamba_config.md)). The other models use PyTorch 2.1.2, CUDA 11.8, MONAI 1.3.0 and
  Transformers 4.40.2.
- **R50 weight conversion.** No Mask2Former R50 ADE20k checkpoint exists on the HF hub, so the MMSegmentation one is
  converted by `scripts/convert_mask2former_r50_mmseg.py` (checks: every tensor used exactly once with the same shape;
  the converted backbone matches a torchvision ResNet-50 holding the same weights).
  `scripts/check_mask2former_r50_ade20k.py` evaluates the converted model on ADE20k validation with the MMSegmentation
  protocol and compares with the published 47.87 mIoU. The ImageNet backbone is converted by
  `scripts/convert_resnet50_torchvision.py` (stage features checked against torchvision). Weights are in
  `/work/tesi_cmininno/pretrained/`.

## 2. Datasets and splits

| Dataset | Classes (incl. background) | Split | Split unit | Runs per configuration |
|---|---|---|---|---|
| CholecSeg8k | 13 trained, 9 evaluated | 4-fold cross-validation, held-out fold = test | Video | 4 (one per fold) |
| DSAD (multi-organ) | 8 | Official train / validation / test | Surgery | 3 (seeds 42, 43, 44) |
| SAR-RARP50 | 10 | Official train / test; validation carved from train | Surgery | 3 (seeds 42, 43, 44) |

General rule: frames of the same video or surgery never appear in more than one of train, validation and test. Every
run must have a test set; `start_experiment.py` stops before training if it is missing or overlaps the other sets.

### 2.1 CholecSeg8k

There is no official split. The dataset has 8,080 frames from 17 videos. Decision of 2026-11-28 (supervisor: keep our
4-fold video CV; plan "A"):

- K = 4, split seed 42, identical partition for every fold and every model (U-Net, U-Mamba, Mask2Former).
- **Test of fold k = held-out fold k** of the video CV.
- **Validation = 2 videos carved out of the fold's train**, balanced on the class pixels, never a pinned video, and
  every video validates in at most one fold (`inner_validation.distinct`).
- Videos 01, 09 and 12 hold the single-video classes (Blood, Liver Ligament, Hepatic Vein) and are always in train, so
  every fold trains on all 13 classes.

| Fold | Test videos | Validation videos | Train videos | Frames train / val / test |
|---|---|---|---|---|
| 0 | 18, 20, 24, 27 | 52, 55 | 11 | 5,360 / 1,040 / 1,680 |
| 1 | 25, 26, 52 | 18, 24 | 12 | 5,520 / 1,120 / 1,440 |
| 2 | 35, 43, 48, 55 | 26, 37 | 11 | 5,840 / 800 / 1,440 |
| 3 | 17, 28, 37 | 20, 43 | 12 | 5,840 / 880 / 1,360 |

Plan: `docs/reports/kfold_validation/cholecseg8k_kfold_inner_folds.json`. Details:
[cross_validation.md](cross_validation.md).

**Evaluation on the 9 classes of Grammatikopoulou et al. and de Jong et al.** (`data.excluded_classes`): Blood, Cystic
Duct, Hepatic Vein and Liver Ligament are N/A in every metric and their ground-truth pixels are ignored. Connective
Tissue is only in videos 01 and 12, which are always in train, so it is **never in a test fold**: the test averages are
over 8 of the 9 classes in every fold. To declare.

**Training classes** (`data.training_classes`): `all` (default) trains on the 13 classes; `evaluated` trains on the 9
evaluated classes only (excluded-class pixels ignored in the loss, those classes never predicted). The evaluation is the
same; run names, checkpoint folders and W&B tags carry `train13cls` / `train9cls`. 13-class training is the main
setting; 9-class training is a secondary comparison.

**Pipeline check against the literature** (one run only, not a thesis result): Mask2Former R50 with the de Jong recipe
on the split of Grammatikopoulou et al. (IJCARS 2024): test videos 12, 20, 48, 55, the other 13 train, **no
validation** (`data.split.strategy=fixed`). 50 epochs, no early stopping, learning rate halved after 10 epochs without
**training**-loss improvement, last-epoch weights; compared with their published Mask2Former mIoU of 0.691 on the 9
classes (`final/test_last/iou_classwise`). Deviation to declare: the paper gives no Mask2Former-specific recipe (no
epochs, optimizer, learning rate, batch size, resolution or pretraining); it only states, for all models, "All models
were trained for 100 epochs" with Adam, 1cycle scheduling and cross-entropy, and last-epoch weights (no validation set)
on CholecSeg8k. We use the de Jong recipe (AdamW 1e-4, batch 2, 512 × 512, LR halved after 10 epochs without
improvement); de Jong et al. give no number of epochs for any model, so the 50 epochs are our choice.

### 2.2 DSAD

Official split of the `multi_organ` variant: background, abdominal wall, colon, liver, pancreas, small intestine,
spleen, stomach.

| Set | Surgeries | Frames |
|---|---|---|
| Train | 15 | 863 |
| Validation | 3 | 202 |
| Test | 5 | 365 |

Spleen is absent from both validation and test, so it is never evaluated. Where organ masks overlap, the class listed
later above takes precedence. DSAD results are also recomputed with the protocol of Jenke et al. for comparison with
the literature ([jenke_protocol.md](jenke_protocol.md)).

### 2.3 SAR-RARP50

Classes: background, tool clasper, tool wrist, tool shaft, suturing needle, thread, suction tool, needle holder,
clamps, catheter.

| Set | Source | Surgeries | Frames |
|---|---|---|---|
| Train | Official train | 32 | 10,439 |
| Validation | 20% of official train | 8 | 2,604 |
| Test | Official test (videos 41–50) | 10 | 3,252 |

- Folders `video_XX_1` and `video_XX_2` belong to the same surgery and are kept together.
- Validation surgeries: 02, 13, 18, 19, 20, 24, 29, 33 (split seed 42), balanced on the pixel share of every class.
  All 10 classes are evaluable.
- The split plan is computed once, saved to file and reused by every run; on disk, `val/` holds the 8 validation
  surgeries and must match the plan.
- Results obtained before this split was introduced used the test set for model selection and are not valid.

## 3. Preprocessing and augmentation

Input sizes (height × width), shared recipe:

| Dataset | Input size |
|---|---|
| CholecSeg8k | 240 × 432 |
| DSAD | 384 × 480 |
| SAR-RARP50 | 384 × 672 |

- Images are resized with bilinear interpolation (`preprocessing.image.interpolation`, `bilinear` or `bicubic`) and
  masks always with nearest-neighbour.
- Pixel values are divided by 255.
- Mean/standard-deviation normalisation (ImageNet statistics, read from the checkpoint) is applied **only** to
  pretrained models.
- No padding is added at these sizes.

Augmentation is applied to the training set only (p = probability):

| Transform | CholecSeg8k | DSAD | SAR-RARP50 |
|---|---|---|---|
| Horizontal flip | p = 0.5 | – | p = 0.5 |
| Scaling (±10%) | p = 1.0 | p = 0.5 | p = 0.3 |
| Rotation | – | ±15°, p = 0.5 | ±10°, p = 0.3 |
| Translation | – | – | ±5%, p = 0.3 |
| Gaussian blur | σ 0.8–1.4, p = 0.3 | – | – |
| Brightness shift (±0.1) | – | p = 0.5 | – |
| Contrast (gamma 0.8–1.2) | – | p = 0.5 | – |
| Colour jitter (brightness, contrast, saturation 0.2; hue 0.05) | – | – | p = 0.3 |

All frames are used for training (no temporal subsampling).

### 3.1 de Jong recipe (Mask2Former R50, CholecSeg8k)

`configs/dataset/dejong/cholec_seg8k.yaml` (split, classes and metrics from the CholecSeg8k baseline config):

- Frames resized to **512 × 512 with bicubic interpolation** (masks: nearest, so no non-existent label is created).
- Augmentation, each with p = 0.5 as stated by the paper: horizontal and vertical flip, Gaussian blur (σ 0.8–1.4),
  brightness (±0.2, additive), contrast (gamma 0.8–1.2), saturation (colour jitter 0.2), scaling (±10%), translation
  (±6.25% of H, W), rotation (±15°).
- The magnitudes are **not** stated in the paper: they are our choice and must be declared.

## 4. Training

Shared recipe (`configs/training/baseline/default.yaml`; each dataset file overrides only what differs):

| Setting | Value |
|---|---|
| Optimiser | AdamW, weight decay 1e-5 |
| Learning rate | Sweep over 1e-3, 1e-4, 1e-5 |
| Scheduler | Cosine annealing over 50 epochs, stepped per epoch, no warm-up |
| Batch size | 4, with 3 gradient-accumulation steps (effective 12) |
| Maximum epochs | 50 |
| Gradient clipping | Maximum norm 1.0 |
| Precision | FP16 mixed precision |
| Validation | Every epoch |
| Early stopping | Validation `dice_acc`, patience 10, minimum improvement 1e-3 |
| Best checkpoint | Highest validation `dice_acc` (same improvement rule) |

**Loss**

- U-Net and U-Mamba: MONAI `DiceFocalLoss` (0.5 Dice + 0.5 focal, γ = 2, softmax, background included, Dice computed
  per image and then averaged). With `data.training_classes=evaluated`, the same loss with the excluded classes' pixels
  removed (`src/engine/losses.py`).
- Mask2Former: its native set-prediction loss (Hungarian matching; classification, mask cross-entropy and Dice terms)
  with the checkpoint configuration's weights. Background is included as a target class. Ignored pixels belong to no
  target mask.

### 4.1 de Jong recipe (Mask2Former R50, CholecSeg8k)

`configs/training/dejong/cholec_seg8k.yaml`, self-contained:

| Setting | Value | Source |
|---|---|---|
| Optimiser | AdamW, learning rate 1e-4 (no sweep) | paper |
| Weight decay | 1e-2 (PyTorch default) | our choice |
| Batch size | 2, no accumulation | paper |
| Scheduler | `ReduceLROnPlateau` on the validation loss, factor 0.5, patience 10 | paper |
| Early stopping | validation loss, patience 25 | paper |
| Best checkpoint | lowest validation loss | paper's criterion |
| Maximum epochs | 50 (cap) | our choice |
| Precision | FP16 mixed precision | our choice |

Choices not stated by the paper are to be declared. Launch: `training_script/baseline/submit_dejong_mask2former.sh`.

**Precision exception (to declare).** Mask2Former R50 with the ImageNet backbone, 13 training classes, folds 1 and 3
did not learn in FP16 (GradScaler overflow, loss stuck, then NaN in the Hungarian matching) and were retrained from
scratch in FP32 (`train.precision=32`, run tag `cvA-fp32-in1k`). Folds 0 and 2 stay in FP16 (`cvA-in1k`). Results:
[state_of_the_art.md](state_of_the_art.md), Tab. D.

**Reproducibility.** Python, NumPy, PyTorch and data-loader workers are seeded; deterministic cuDNN algorithms are
requested (with a warning, not an error, for operations that have no deterministic version).

## 5. Metrics

Every model is evaluated by the same module (`src/metrics/metric_manager.py`). Full definitions:
[metrics_convention.md](metrics_convention.md).

| Metric | Definition |
|---|---|
| `dice`, `iou` | Per image, then mean over the classes of each image and over images |
| `dice_classwise`, `iou_classwise` | Per image, then mean per class over images and over classes (`iou_classwise` = mIoU of Grammatikopoulou et al.) |
| `dice_acc`, `iou_acc` | TP, FP and FN accumulated over all pixels of the whole evaluated set, then Dice / IoU per class |
| `hd95` | 95th-percentile symmetric Hausdorff distance (Euclidean), per image, in pixels |
| `assd` | Average symmetric surface distance, per image, in pixels (CholecSeg8k only, de Jong et al.) |
| `<metric>_std` | Standard deviation over images of the per-image value (the "± SD" of de Jong et al.) |

With c a class: Dice_c = 2·TP_c / (2·TP_c + FP_c + FN_c), IoU_c = TP_c / (TP_c + FP_c + FN_c).

### 5.1 Conventions

- **Prediction.** Arg-max over class scores. Mask2Former scores are obtained by combining query class probabilities
  with mask probabilities, then bilinearly upsampled to the input size.
- **Resolution.** CholecSeg8k (every model except the de Jong recipe): metrics against the **native 480 × 854
  annotation**, class scores upsampled bilinearly; HD95 / ASSD in native pixels. DSAD, SAR-RARP50 and the de Jong runs
  (512 × 512): metrics at the network input size. HD95 is not comparable across datasets or grids.
- **Background is included** in all metrics and in the macro averages.
- **Excluded classes** (CholecSeg8k: 4 low-prevalence classes) are N/A everywhere and their ground-truth pixels are
  ignored.
- **Absent class (N/A).** A class with no ground-truth pixels is N/A (not 0 and not 1) and left out of averages. For
  per-image metrics this applies image by image; for accumulated metrics, over the whole evaluated set.
- **Missed class.** A class present in the ground truth but never predicted scores 0 for Dice and IoU; for HD95 and
  ASSD it is assigned the image diagonal.
- **False positives.** Per-image metrics ignore false positives in images where the class is absent; accumulated
  metrics count them all.
- **Non-evaluable classes** are excluded from every average. The number and percentage of pixels the model assigns to
  each class are reported separately.
- **Padding**, if ever configured, is cropped away before any metric.

HD95 and ASSD are expensive: during training they are computed every 10 epochs and on epochs that may be the last; the
final evaluation always computes them. Training-set metrics are diagnostic only.

## 6. Final evaluation and reporting

After training, each run is evaluated with all metrics on **validation and test**, with two sets of weights:

- **best**: best validation checkpoint (`dice_acc`; validation loss for the de Jong recipe);
- **last**: weights of the final or early-stopping epoch.

Runs without validation (literature check, §2.1) have only `last`. In cross-validation, a class is evaluable on the
test set if it is present in that fold's train set.

The results are written to W&B (`final/*`) and to `final_results_lr<lr>.json` in the run's checkpoint folder, which
survives a failed W&B sync. They are aggregated by `cv_summary.py` as **mean ± standard deviation** (sample, ddof = 1)
over the runs in which a class is evaluable, together with the number of valid runs.

The two kinds of standard deviation are not comparable:

- **across folds** (CholecSeg8k): includes variability due to the data partition;
- **across seeds** (DSAD, SAR-RARP50): includes only training randomness.

Both differ from `<metric>_std`, the spread across the images of one run.

Per-image metrics, per-class values, confusion matrices and qualitative examples (validation and test) are logged to
Weights & Biases.

## 7. Inference speed benchmark

| Setting | Value |
|---|---|
| Batch size | 1 |
| Input size | 384 × 672 for every model |
| Native frame | 480 × 854 (CholecSeg8k), 13 classes |
| Precision | FP16 autocast |
| Iterations | 100 warm-up, then 1,000 timed |
| Frames | 100 synthetic random frames, held in memory; no checkpoint loaded (latency does not depend on weights or pixel values) |
| Timed | Pre-processing, forward pass and post-processing, including upsampling to native size |
| Not timed | Image decoding |
| Reported | Median and 95th-percentile latency, FPS, parameter count, peak GPU memory |

All models in a benchmark run share the same GPU. U-Mamba runs in its own environment, so library versions differ.
Details and results: [latency_evaluation.md](latency_evaluation.md).

## 8. Limitations

- Rare classes present in few frames or videos give high-variance estimates under any metric convention.
- CholecSeg8k macro averages cover only the evaluable classes (8 of 9 on test), which must be stated next to the
  results.
- The CholecSeg8k inner validation has only 2 videos per fold.
- The best epoch is selected on validation, so validation results are slightly optimistic. Test results do not take
  part in the selection.
- DSAD and SAR-RARP50 seed runs do not measure sensitivity to the choice of split.
- de Jong runs are evaluated at 512 × 512, not at the native resolution of the other CholecSeg8k runs.

## 9. Open points

1. **CholecSeg8k split and test set.** Resolved on 2026-11-28 (§2.1).
2. **Primary comparison metric.** Proposed: `dice_acc` / `iou_acc`, with per-image Dice / IoU as a secondary check;
   `iou_classwise`, `dice` and `assd` for the comparison with the CholecSeg8k literature.
3. **Learning-rate selection rule.** Chosen by hand on the validation results; never based on test results.
4. **Aggregation script.** `cv_summary.py` rewritten on 2026-11-28 (tests in `test/test_cv_summary.py`).
   `--group-regex '^dsad_' --no-wandb` writes the tables of every matching group to `cv_summary/<group>/` and one
   overview CSV.

## Related documents

- [Metrics convention](metrics_convention.md)
- [Cross-validation and seed protocol](cross_validation.md)
- [DSAD evaluation with the Jenke et al. protocol](jenke_protocol.md)
- [State of the art](state_of_the_art.md)
- [Inference latency evaluation](latency_evaluation.md)
- [U-Mamba environment setup](umamba_config.md)
