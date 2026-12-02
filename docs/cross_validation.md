# Video cross-validation and seeds on the official splits

How result variability is estimated on the three datasets. Code: [src/datasets/kfold.py](../src/datasets/kfold.py),
[src/datasets/holdout.py](../src/datasets/holdout.py). Metrics: [metrics_convention.md](metrics_convention.md).

| Dataset | Split | Variability |
|---|---|---|
| CholecSeg8k | 4-fold video CV: held-out fold = **test**, 2 validation videos carved out of the fold's train | mean ± std over the 4 folds |
| DSAD | official split (train / validation / test) | mean ± std over 3 seeds |
| SAR-RARP50 | official train / test, validation carved out of train (20% of the surgeries) | mean ± std over 3 seeds |

DSAD and SAR-RARP50 do not use cross-validation: the authors' split is kept, so results are comparable with published
ones, and variance comes from 3 training seeds (§6).

## 1. CholecSeg8k: why a video-level K-fold

Frames of the same video are nearly identical. A frame-level split would put almost identical frames in both training
and evaluation (leakage) and inflate the metrics, so the **split unit is the video**: all frames of a video always stay
in the same set. With only 17 videos the result of a single split depends heavily on which videos are held out; the
K-fold gives a more robust estimate.

**Decision of 2026-11-28 (plan "A", supervisor).** The held-out fold of the CV is the **test set** of that fold, and the
validation used for early stopping and for the LR / epoch choice is **carved out of the fold's train videos**
(`inner_validation`). Selection and evaluation therefore never use the same videos. Runs made with the earlier scheme
(held-out fold = validation, no test) are not used.

## 2. Rules of the scheme

1. **K = 4**, split seed **42**. The split seed (`data.split.seed`) differs from the training seed: all folds of a CV,
   and every model, share the same partition.
2. **A class present in a single video** cannot be both trained and evaluated. The video holding it is **pinned to
   train** (never held out, never validation): video01 (Blood), video09 (Liver Ligament), video12 (Hepatic Vein).
   Every fold therefore trains on all 13 classes. `pin_exempt_classes` (empty) could release a class from pinning.
3. **A class in several videos** is held out in as many folds as possible, i.e. `min(K, videos with the class)`,
   while always remaining in train too.
4. **Evaluable = in train and in the held-out set.** A class in the held-out set but not in train in that fold is N/A:
   a 0 would not measure the model, only the fact that it never saw the class.
5. **Balance.** At equal coverage (rule 3), folds are chosen so that the **pixel share of the populous classes** (at
   least 1% of the pixels) in every held-out fold stays close to the dataset share, and fold sizes are similar.
6. **Inner validation.** In every fold, `n_groups = 2` validation videos are chosen among the fold's non-pinned train
   videos with the same balanced holdout search used for SAR-RARP50 (§6), on the pixel share of **every** evaluated
   class (`balance_min_pixel_pct: 0`, `data.excluded_classes` ignored). With `distinct: true` a video validates in at
   most one fold (otherwise the balance would pick videos 18 and 24 in folds 1–3: the LR choice would rest on two videos
   that never train).
7. **No global test.** `test_ratio = 0`: with `inner_validation` the held-out fold is the test, and a global test is
   rejected.
8. **Reproducibility.** Videos are sorted by id before assignment: folds depend only on video ids and seeds, not on the
   order in which the dataset lists them.

A class is present in a video if it has **at least one pixel** in at least one frame (no minimum threshold).

## 3. Algorithm

`plan_kfold(presence, group_ids, class_names, n_folds, ..., group_pixels, inner_validation=...)` works on
video × class matrices, so it does not depend on the dataset.

1. **Sorting** of the videos by id.
2. **Pinning** to train of the videos holding single-video classes.
3. **Global test** (only if `test_ratio > 0`, not used for CholecSeg8k).
4. **Fold assignment**: multilabel stratification (`MultilabelStratifiedKFold`) on class presence.
5. **Greedy swaps** of videos between folds (keeping the number of videos per fold), accepted only if they strictly
   improve the pair (criterion 1, criterion 2):
   1. *coverage*: number of folds in which every class is evaluable (target `min(K, free videos with the class)`);
   2. *balance*: squared relative deviation between the pixel share of each populous class in the fold and its share
      over the free videos, weighted by the class share, plus a term on fold size. Only evaluable classes with at least
      `balance_min_pixel_pct` % of the pixels enter.
6. **Restarts**: steps 4–5 are repeated `n_restarts` times (30) with seeds `seed`, `seed+1`, …; the best result
   (coverage, then cost) is kept. Everything is deterministic.
7. **Inner validation** (`_add_inner_validation`): for each fold in order, `plan_holdout` picks `n_groups` videos among
   the fold's train videos, keeping pinned videos (and, with `distinct`, videos already used as validation in an earlier
   fold, while enough fresh candidates remain) in train. 50 deterministic restarts.
8. **Check**: a warning is emitted if a class stays below its coverage target.

Stratifying on presence alone does not control quantities: on CholecSeg8k the held-out pixel share of populous classes
deviated from the free-video share by up to 38% (Abdominal Wall), 57% (Grasper, Gallbladder) and 101% (Gastrointestinal
Tract). Step 5.2 brings the mean relative deviation from 27% to 11% and the maximum from 101% to 32%, without changing
coverage.

## 4. Result (CholecSeg8k)

Plan: [docs/reports/kfold_validation/cholecseg8k_kfold_inner_folds.json](reports/kfold_validation/cholecseg8k_kfold_inner_folds.json)
(K = 4, seed 42, balance on, inner validation 2 videos, distinct).

| Fold | Test videos | Validation videos | Train videos | Frames train / val / test |
|---|---|---|---|---|
| 0 | 18, 20, 24, 27 | 52, 55 | 11 | 5,360 / 1,040 / 1,680 |
| 1 | 25, 26, 52 | 18, 24 | 12 | 5,520 / 1,120 / 1,440 |
| 2 | 35, 43, 48, 55 | 26, 37 | 11 | 5,840 / 800 / 1,440 |
| 3 | 17, 28, 37 | 20, 43 | 12 | 5,840 / 880 / 1,360 |

The test folds are the folds of the CV of 2026-11-15; pinned videos 01, 09, 12 are always in train.

**Evaluated classes.** CholecSeg8k is evaluated on the 9 classes of Grammatikopoulou et al. and de Jong et al.:
`data.excluded_classes` = Blood, Cystic Duct, Hepatic Vein, Liver Ligament are N/A in every metric
([metrics_convention.md](metrics_convention.md) §1). Of the remaining 9:

| Class | Test folds in which it is evaluable | Note |
|---|---|---|
| Connective Tissue | 0 | only in videos 01 and 12, both pinned to train: **never in a test fold** |
| the other 8 classes | 4 | |

The test macro averages are therefore over **8 of the 9 classes** in every fold (to declare).

Pixel distribution of the populous classes in the held-out folds (share vs. the free videos): mean relative deviation
11%, maximum 32% (Grasper); Background ±7%, Abdominal Wall ±9%, Liver ±17%, Fat ±22%, Gallbladder ±22%,
Gastrointestinal Tract ±25%. With 14 free videos the deviation cannot reach zero.

The full per-fold distribution (frames, pixels and videos per class) is produced by the dataset-analysis notebook and
reports in [docs/reports/dataset_validation/](reports/dataset_validation/).

## 5. Configuration and launch

Dataset YAML (`configs/dataset/baseline/cholec_seg8k.yaml`), section `data.split`:

```yaml
split:
  strategy: kfold          # DSAD, SAR-RARP50: official; literature check: fixed
  group_by: video
  seed: 42
  n_folds: 4
  fold_index: 0            # every job gets its own fold
  test_ratio: 0.0
  balance: true
  n_restarts: 30
  balance_min_pixel_pct: 1.0
  pin_exempt_classes: []
  inner_validation:
    enabled: true
    n_groups: 2
    distinct: true
    seed: 42
    n_restarts: 50
    balance_min_pixel_pct: 0.0
    ignore_classes: ${data.excluded_classes}
  fixed:                   # used only with strategy=fixed
    name: grammatikopoulou
    test_videos: [12, 20, 48, 55]
    validation: null       # no validation, as in the paper
```

Other CholecSeg8k keys:

- `data.excluded_classes`: classes left out of the evaluation (see above).
- `data.training_classes`: `all` (default, train on 13 classes) or `evaluated` (train on the 9 evaluated classes: the
  excluded classes are ignored in the loss and never predicted). Evaluation is identical in both cases.

Launch scripts read the strategy from the YAML:

```bash
cd /homes/cmininno/tesi/training_script/baseline
DATASETS=cholec_seg8k MODELS="unet u_mamba" RUN_TAG=cvA ./submitt_all.sh   # kfold -> one job per fold and LR
./submit_mask2former_pretrained.sh dsad                                  # official -> one job per seed
RUN_TAG=cvA ./submit_dejong_mask2former.sh                               # Mask2Former R50, de Jong recipe
SPLIT=grammatikopoulou ./submit_dejong_mask2former.sh                    # one run on the published split
```

Common options (environment variables): `RUN_TAG` (suffix of W&B run name / group, checkpoint folder and job name,
`logging.run_tag`), `TRAIN_CLASSES=13|9` (CholecSeg8k only, `data.training_classes`), `DRY_RUN=1`, `EXTRA_ARGS`;
`submitt_all.sh` also `DATASETS`, `MODELS`, `N_FOLDS`, `SEEDS`, `SPLIT_STRATEGY`; `submit_dejong_mask2former.sh` also
`FOLDS`, `PRETRAIN=ade20k|imagenet`, `SMOKE=1`, `RESUME=1`.

## 6. Seeds on the official splits (DSAD, SAR-RARP50)

- The split is the official one and does not change. Three trainings are launched with `experiment.seed` = 42, 43, 44
  (`experiment.seed_runs=true`, set by the scripts).
- **What the seed variance measures**: training randomness (initialisation, batch order, augmentation). It does **not**
  measure the variability due to the choice of data, which is what cross-validation estimates. This difference must be
  stated when comparing standard deviations across datasets.
- **DSAD**: spleen is only in train (108 frames) and absent from both validation and test: N/A in every run. Besides
  validation, the official **test** is evaluated (`final/test_last/*`, `final/test_best/*`).
- **SAR-RARP50**: the official split is train (videos 1–40) / test (videos 41–50, folder `test/`). Runs made before
  2026-11-26 used the old `val/` folder, which contained the test set, for validation: early stopping and best
  checkpoint were chosen on the test, so those results must not be used. Now:
  - **test** = `test/` (videos 41–50), never used during training.
  - **Folders on /work** (since 2026-11-27): `train/` holds 32 surgeries, `val/` the 8 validation surgeries, `test/`
    the 10 test videos. `val/` mirrors the plan on disk (`scripts/organize_sarrarp50_folders.py`; `--undo` moves
    everything back into `train/`; move log in `docs/reports/dataset_validation/sarrarp50_folder_moves.log`). The plan
    is always computed on the 40 official training surgeries (`train/` + `val/`); if `val/` does not match the plan,
    training stops. A `val/` that links to `test/` is ignored, and a `val/` without `test/` is read as the test set
    (old layouts).
  - **validation** = 20% of the training surgeries, `data.split.validation.ratio` in the YAML. The unit is the
    **surgery** (`group_by: surgery`): `video_11/15/17/29_1` and `_2` are the same surgery and always stay together
    (40 surgeries, 44 folders).
  - **Criteria** (in order): 1) every class present in at least 2 surgeries is in both train and validation; 2) the
    pixel share of **every** class in validation is close to its share over the whole train set (squared relative
    deviation, same weight for all classes: rare classes, which weigh on the macro Dice, count as much as populous ones;
    `balance_min_pixel_pct: 0`), plus a term keeping the validation frames near 20%. Swap search (validation ↔ train)
    from 50 deterministic random starts (seeds 42, 43, …). Unlike the K-fold (§3), there is no 1/K constraint and
    classes below 1% of the pixels are balanced too, i.e. all but Background, tool parts and Thread.
  - **Saved plan** in `/work/tesi_cmininno/dataset/SARRARP50/splits/holdout_val20_seed42.json` (with the per-surgery
    pixel tables) and `.csv` (per-class shares). Created by `scripts/make_sarrarp50_split.py` (about 1.5 minutes);
    training runs re-read it and fail if parameters or surgeries do not match. Another `ratio` or `seed` creates
    another file.
  - **Result** (ratio 0.2, seed 42): validation = videos 02, 13, 18, 19, 20, 24, 29 (_1 and _2), 33. Train: 32
    surgeries, 10,439 frames; validation: 8 surgeries, 2,604 frames (20.0%); test: 10 videos, 3,252 frames. Relative
    deviation of the validation pixel share: mean 1.7%, max 4.8% (Suturing needle); Catheter −1.1% (in 6 validation
    surgeries), Suction tool −0.7% (7), Clamps −0.4% (8). All 10 classes are evaluable.

## 7. Names, metrics and aggregation

| Run | W&B run | group | tag | checkpoints |
|---|---|---|---|---|
| fold | `{exp}_lr{lr}_fold{k}` | `{exp}_lr{lr}_cv` | `fold:k` | `.../fold{k}` |
| seed | `{exp}_lr{lr}_seed{s}` | `{exp}_lr{lr}_seeds` | `seed:s` | `.../seed{s}` |
| fixed split | `{exp}_lr{lr}_{name}` | – | `fixed_split`, `split:{name}` | `.../{name}` |

Suffixes added by `start_experiment.py`, so runs of different set-ups never share names or checkpoints (and never
auto-resume from each other):

- CholecSeg8k only: `_train13cls` / `_train9cls` (run name, group, checkpoint subfolder `train{n}cls`; tag
  `train_classes:{n}`), from `data.training_classes`.
- `logging.run_tag` (e.g. `cvA` for the CV of 2026-11-28): `_<run_tag>` on run name and group, checkpoint subfolder
  `<run_tag>`, tag `run:<run_tag>`.

For every run, at the end of training the **last-epoch** weights (`last`; with early stopping the stopping epoch) and
the **best checkpoint** (`best`) are evaluated with all metrics on validation and test. N/A classes are NaN and stay out
of the averages. For every class the **pixels assigned** by the model (`pred_pixels`) are also reported. Results are
also written to `final_results_lr<lr>.json` in the checkpoint folder ([metrics_convention.md](metrics_convention.md) §4).

After the runs:

```bash
/homes/cmininno/tesi/tesi_venv/bin/python cv_summary.py --group dsad_U-Net_lr1e-4_seeds        # or ..._cv for folds
/homes/cmininno/tesi/tesi_venv/bin/python cv_summary.py --group-regex '^dsad_.*_seeds$' --no-wandb
```

(Use the project venv's Python: with other interpreters the user packages may be incompatible with NumPy 2 and logging
tables to W&B fails; CSVs and scalars are saved anyway.) If a fold / seed was run more than once, the latest *finished*
run wins.

For `best`, `last`, `test_best` and `test_last` it writes to `cv_summary/<group>/`: `<tag>_macro.csv` (one row per run
+ mean, std (ddof=1), n_valid), `<tag>_per_class.csv`, `<tag>_pred_pixels.csv` (pixels assigned and number of runs in
which the class is evaluable) and `epochs.csv` (best / stop epoch). With `--group-regex`, an `overview` CSV has one row
per group. Unless `--no-wandb`, a W&B run `<group>_summary` (job type `cv_summary`) gets the tables and the scalars
`cv/<tag>/<metric>_mean|_std|_n`.

## 8. Limitations and open points

- **CholecSeg8k: classes in few videos.** Four classes are excluded from the evaluation and Connective Tissue is never
  in a test fold: macro averages are over 8 of the 9 evaluated classes and must be declared as such.
- **Pinned videos** (3 of 17) are never in test or validation, not even for the other classes.
- **Small inner validation.** Two videos per fold: early stopping and LR choice rest on a small, noisy set.
- **Presence threshold.** A class with very few pixels counts as present.
- **Selection on validation.** The best epoch is chosen on validation; `last` also depends on early stopping. The test
  never enters the selection.
- **Validation loss.** Classes seen only in train produce validation false positives that cross-entropy penalises more
  and more: the CholecSeg8k validation loss stays high. Early stopping and checkpoint selection therefore use the
  **accumulated validation Dice (`dice_acc`)**, except for the de Jong recipe, which follows the paper (validation loss).

## 9. Verification

- Automated tests (`test/test_kfold.py`, `test_kfold_integration.py`, `test_kfold_distribution.py`,
  `test_kfold_inner_validation.py`, `test_cv_summary.py`, `test_metric_manager.py`, `test_sarrarp50_split.py`,
  `test_training_protocol.py`, `test_final_evaluation.py`, `test_no_validation.py`, `test_train_classes.py`): disjoint and complete partition, pinned videos never held out, coverage,
  reproducibility with shuffled order, balance does not worsen coverage or increase cost, inner validation, SAR-RARP50
  folder / plan consistency, aggregation over folds and seeds, pixels assigned to N/A classes, final-results file.
- The fold plan was computed on the real CholecSeg8k masks (`cholecseg8k_kfold_inner_folds.json`).
