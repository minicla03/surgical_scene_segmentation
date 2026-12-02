# State of the art: surgical scene segmentation on CholecSeg8k, DSAD and SAR-RARP50



## 1. CholecSeg8k

| Paper | Split | Evaluated classes | Metric | Reported results | Our results |
|---|---|---|---|---|---|
| **Grammatikopoulou et al., "A spatio-temporal network for video semantic segmentation in surgical videos" (2023)** | 8,080 images from 17 Cholec80 videos; 75% of the videos for training, 25% for test (videos 12, 20, 48, 55); no validation set | 13 classes listed in the text, but the per-class tables report only 9 (background, abdominal wall, connective tissue, fat, gallbladder, gastrointestinal tract, grasper, L-hook, liver) | Per-class IoU and mIoU; temporal consistency (TC) based on optical flow | mIoU: Mask2Former 0.6910; HRNet32 0.6110; HRNet32 + SP-TCN 0.6537 (+4.27 points); Swin-B 0.6842; Swin-B + SP-TCN 0.6938 (+0.96 points) | pending |
| **Sivakumar et al., "SASVi – Segment Any Surgical Video" (2025)** | 14 training, 2 validation, 2 test videos | 13 semantic labels: black background, abdominal wall, liver, gastrointestinal tract, fat, grasper, connective tissue, blood, cystic duct, L-hook electrocautery, gallbladder, hepatic vein, liver ligament | Class F1 (at IoU 50%), bounding-box IoU, mask Dice, macro semantic Dice; no mIoU on CholecSeg8k | Per-frame overseer (F1 / BB-IoU / mask Dice / semantic Dice): Mask R-CNN 0.957 / 0.887 / 0.834 / 0.937; DETR 0.935 / 0.893 / 0.912 / 0.934; Mask2Former 0.958 / 0.884 / 0.913 / 0.940. The Cholec80 numbers of their Tab. 2 measure temporal consistency, not accuracy against ground truth | pending |
| **de Jong et al., "Benchmarking Pretrained Attention-based Models for Real-Time Recognition in Robot-Assisted Esophagectomy" (2024)** | 101 video fragments, 8,080 masks; 85% training / 15% test, 5-fold cross-validation inside training (~80/20 per fold); blood, cystic duct, hepatic vein and liver ligament excluded for low prevalence | 9 classes (the 13 original minus the 4 excluded) | Dice and average symmetric surface distance (ASSD); Wilcoxon test | Dice with ADE20k pretraining: DeepLabv3 0.61 ± 0.11; DeepLabv3+ 0.60 ± 0.11; PSPNet 0.60 ± 0.11; FPN 0.54 ± 0.10; Mask2Former 0.73 ± 0.11 (best, p < 0.05); SegFormer 0.67 ± 0.08; Segmenter 0.69 ± 0.10; SegNeXt 0.73 ± 0.08 (p < 0.05) | pending |
| **Li et al., "Graph Neural Networks for Surgical Scene Segmentation" (2025)** | Video-level 75% / 25% (same split as Grammatikopoulou et al., test videos 12, 20, 48, 55) | Anatomical classes only in their Tab. 3: background, abdominal wall, connective tissue, fat, gallbladder, gastrointestinal tract, liver (instrument IoU only in a footnote) | Per-class IoU and mIoU on anatomical structures | mIoU: Mask2Former 0.6766; Swin-B 0.6784; SP-TCN 0.6895; GCNII-6 (theirs) 0.6974; GAT-DGG (theirs) 0.7192, ~3 points above the best baseline (SP-TCN) | pending |

## 2. DSAD (Dresden Surgical Anatomy Dataset)

| Paper | Split | Evaluated classes | Metric | Reported results | Our results (test, `best` checkpoint, mean ± SD over 3 seeds) |
|---|---|---|---|---|---|
| **Kolbinger et al., "Anatomy segmentation in laparoscopic surgery: comparison of machine learning and human expertise – an experimental study", Int J Surg 109(10), 2023** | Split proposed by this paper as the DSAD reference (32 robot-assisted rectal surgeries). Train: 1, 4, 5, 6, 8, 9, 10, 12, 15, 16, 17, 19, 22, 23, 24, 25, 27, 28, 29, 30, 31. Validation: 3, 21, 26. Test: 2, 7, 11, 13, 14, 18, 20, 32. Each structure is evaluated on the test images of its own binary subset | 11 structures: abdominal wall, colon, inferior mesenteric artery, intestinal veins, liver, pancreas, small intestine, spleen, stomach, ureter, vesicular glands | F1, IoU, precision, recall, specificity (mean ± SD over test images; formulas only in the supplementary material) | DeepLabv3 (ResNet50, COCO) and SegFormer (Cityscapes), *structure-specific* (one model per structure) and *combined* (shared encoder, 11 decoders). Per-structure values in Tab. B. IoU range: DeepLabv3 specific 0.28–0.83; SegFormer specific 0.31–0.85; DeepLabv3 combined 0.23–0.77; SegFormer combined 0.26–0.66. Pancreas vs humans (bounding-box IoU, 35 images, 28 participants): the models beat at least 26 of 28 participants (box IoU 0.21–0.37); the exceptions are two surgeons with > 10 years of experience | Not directy comparable |
| **Jenke et al., "One model to use them all: Training a segmentation model with complementary datasets", IPCAI 2024 / IJCARS** | Split of Kolbinger et al.; multi-class test on the multi-organ subset (derived from the stomach subset) | 6 organs: abdominal wall, colon, liver, pancreas, small intestine, stomach (spleen excluded: absent from the multi-class validation / test); the multi-class mean includes background | Dice per image, averaged over all images; 1 when the class is absent from both GT and prediction; then mean over classes | DeepLabV3-R50 (COCO), 640 × 512. Binary test (μ): IL 0.723, EN 0.679. Multi-class test (μ, with background): FS 0.783 (upper bound); IL trained on the binary sets 0.543 vs EN 0.476; IL trained on the multi-class set 0.540 vs EN 0.512. Stomach–colon confusion reduced by 24% (abstract only) | Evaluated with the Jenke protocol, directly comparable with their Tab. 2 (Tab. A). **Mask2Former Swin-B ADE20k 0.821 ± 0.035; Mask2Former Swin-B ImageNet 0.820 ± 0.021**, both above the Jenke FS (0.783) |

### Tab. A — Comparison with Jenke et al., Tab. 2 (multi-class test, Dice with their protocol)

| Method | Background | Abd. wall | Colon | Liver | Pancreas | Small int. | Stomach | μ |
|---|---|---|---|---|---|---|---|---|
| Jenke FS (DeepLabV3-R50) | 0.970 | 0.800 | 0.450 | 0.862 | 0.679 | 0.913 | 0.719 | 0.783 |
| Jenke IL (multi-class) | 0.905 | 0.632 | 0.251 | 0.650 | 0.306 | 0.455 | 0.578 | 0.540 |
| Jenke EN (multi-class) | 0.931 | 0.728 | 0.360 | 0.387 | 0.239 | 0.304 | 0.699 | 0.512 |
| **U-Net** (lr 1e-4) | 0.958 | 0.566 | 0.308 | 0.343 | 0.610 | 0.832 | 0.588 | 0.601 ± 0.031 |
| **U-Mamba** (lr 1e-3) | 0.962 | 0.638 | 0.359 | 0.560 | 0.373 | 0.563 | 0.666 | 0.589 ± 0.075 |
| **Mask2Former Swin-B, scratch** (lr 1e-4) | 0.958 | 0.668 | 0.427 | 0.848 | 0.740 | 0.978 | 0.628 | 0.749 ± 0.010 |
| **Mask2Former Swin-B, ADE20k** (lr 1e-4) | 0.971 | 0.808 | 0.597 | 0.866 | 0.758 | 0.960 | 0.785 | **0.821 ± 0.035** |
| **Mask2Former Swin-B, ImageNet backbone** (lr 1e-4) | 0.976 | 0.827 | 0.571 | 0.875 | 0.810 | 0.927 | 0.751 | 0.820 ± 0.021 |

Our per-class values are means over the 3 seeds.

### 2.1 Notes on the DSAD comparison

- **Split.** Our official multi-organ split is the Kolbinger split (also used by Jenke). Validation: surgeries 3, 21, 26. Test: 2, 7, 11, 18, 20 (365 images); test surgeries 13, 14, 32 have no multi-organ images.
- **Tab. A is a valid comparison.** Same subset, same classes, same protocol, recomputed with   `scripts/eval_jenke_protocol.py` ([jenke_protocol.md](jenke_protocol.md)). Remaining differences:
  - resolution: 384 × 480 for us, 640 × 512 for Jenke;
  - architecture;
  - Jenke do not state how a class predicted but absent from the GT is scored; we score it 0;
  - in their Tab. 2 the FS μ (0.783) does not equal the mean of its per-class values (0.770).
- **Rare classes in the test set.** Small intestine appears in 4 test images, liver in 56, pancreas in 75. With the Jenke protocol, images without the class score 1. This is why small intestine reaches 0.93–0.98 in Tab. A.
- **Checkpoint.** We report `best`, selected on validation as both papers do.

## 3. SAR-RARP50

| Paper | Split | Evaluated classes | Metric | Reported results | Our results |
|---|---|---|---|---|---|
| **Psychogyios et al., "SAR-RARP50: Segmentation of surgical instrumentation and Action Recognition on Robot-Assisted Radical Prostatectomy Challenge" (2024), official** | Training: 12,998 frames from 40 surgeries; test: 3,252 frames from 10 other surgeries, class distribution balanced between the two; frames annotated at 1 Hz, evaluated at 1 FPS, 1920 × 1080 | 9 semantic classes: tool shaft, tool clasper, tool wrist, thread, clamps, suturing needle, suction tool, catheter, needle holder | mIoU, mean normalized surface Dice (mNSD); final score = √(mIoU × mNSD) | Final ranking (mIoU / mNSD / final score): 1st Uniandes 0.829 / 0.866 / 0.847; 2nd HiLab-2022 0.817 / 0.863 / 0.840; 3rd SummerLab-AI 0.816 / 0.862 / 0.839; 4th AIA-Noobs 0.789 / 0.833 / 0.811; 5th NCC-Next 0.784 / 0.829 / 0.806; 6th TSO22 0.780 / 0.821 / 0.800; 7th TheOne-Lab 0.774 / 0.808 / 0.791; 8th Orsi-Academy 0.567 / 0.490 / 0.527; 9th Medical-Mechatronics 0.367 / 0.372 / 0.370 | pending |
| **Ameli, "Benchmarking CNN- and Transformer-Based Models for Surgical Instrument Segmentation in Robotic-Assisted Surgery"** | The 40 official training videos with pixel-wise masks; 20% of the training data held out for validation; no separate test split (the appendix mentions "test videos 41 and 42" for qualitative examples, inconsistent with the 40-video setup) | 10 classes: 0 background; 1, 2, 3, 6, 7 instrument parts; 4 clips / needles; 5 suturing threads; 8 misc structure; 9 tool shaft | Per-class and mean Dice; no mIoU | No table of mean Dice for all 5 models (Fig. 1 is a chart without values in the text). Only complete numbers, U-Net: best validation Dice 0.5236 at epoch 10; per class: background 0.9669, class 1 0.5567, class 2 0.6627, class 3 0.8893, class 4 0.4447, class 5 0.1490, class 6 0.7077, class 7 0.9077, class 8 0.0154, class 9 0.7474. Qualitative claims only: DeepLabV3+ has the highest mean Dice and the best class 8 score; SegFormer second; U-Net slightly better than Attention U-Net | pending |

## 4. Methodological notes

- The evaluated classes vary widely between papers, even on the same dataset (CholecSeg8k: 7 to 13 classes). A direct mIoU comparison needs the subset of shared classes.
- SASVi is not directly comparable in IoU: it uses object-centric metrics (F1, mask Dice) designed for its SAM2 re-prompting pipeline, not a full-scene mIoU.
- On DSAD the two papers use different evaluation sets and class subsets (Kolbinger: 11 structures, each on its binary subset; Jenke: 6 organs on the multi-class subset): they are compared separately (Tab. A, Tab. B).
- SAR-RARP50 evaluates instrument classes only (no anatomy), unlike CholecSeg8k and DSAD.
- Ameli is not directly comparable with the official challenge (Psychogyios et al.): Dice instead of mIoU / mNSD, a different class taxonomy (10 granular classes vs the official 9), no test split separate from the official training set, and complete numbers only for U-Net.

## Related documents

- [Baseline protocol](baseline_protocol.md)
- [Metrics convention](metrics_convention.md)
- [DSAD evaluation with the Jenke et al. protocol](jenke_protocol.md)
