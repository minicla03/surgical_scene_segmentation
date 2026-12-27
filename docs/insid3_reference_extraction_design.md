# INSID3 reference-frame extraction: design

Status: **approved 2026-12-06** (draft of 2026-12-04, revised after the scientific review in section 8) and
implemented. The DINOv3-L campaign is complete; the study of the other encoders is running (2026-12-14).
Scope: sections 1-7 cover only the *data preparation* step (choosing and saving reference frames). The experiment,
its evaluation and its analysis are in sections 8-9, the encoder study in sections 10-11.

## 1. Intent

The thesis supervisor asked for INSID3 (training-free in-context segmentation with DINOv3, CVPR 2026) to be tested, for
every dataset and every class, with N = 1, 2, 3, ... reference images, to see how it behaves as references are added.
The goal is results solid enough for a paper. To avoid re-extracting frames at every run, a configurable script
selects the references once and saves them in a manifest that every later INSID3 run reads.

Why this is worth a paper: the INSID3 paper reports 1-shot as the main protocol and a 5-shot table in the appendix; it
describes no reference-selection protocol and no ablation over the number of references (checked on the arXiv HTML,
sections 1-4 verbatim, appendix by summary). A curve over N with repeated, nested, leakage-free draws, on surgical
data, is new.

## 2. Goals, non-goals, anti-goals

Goals
- One manifest per (dataset, evaluation split) listing, for every class and every draw (seed), an **ordered** list of
  reference frames. The first N entries are the N-shot references.
- Support both analyses from the same draws: mean +- std of the performance curve over N, and sensitivity to *which*
  references are picked (min / max / spread over draws).
- Fully reproducible: same config and seeds give the same manifest, independent of dataset listing order.
- Configurable: list of N, number of draws R, seeds, minimum class area, pool rules, datasets.

Non-goals
- No model is used to choose references (see Approaches).
- No INSID3 code, inference or metrics in this step.
- No copy of images: the manifest stores identifiers only.

Anti-goals (would make the result unusable even if the script runs)
- A reference frame that is also in the validation or test set of the same split (leakage).
- Reference sets that differ from the set used by the models of the benchmark in train/test partition, which would
  break the direct comparison with the trained models.
- N-shot sets that are not prefixes of each other, which makes the curve non-monotone for the wrong reason.
- N references that are near-duplicates from one video, which would silently be a 1-shot experiment.

## 3. Constraints from the project

- Splits come from the existing code ([kfold.py](../src/datasets/kfold.py), [holdout.py](../src/datasets/holdout.py)),
  see [cross_validation.md](cross_validation.md). Reuse it; do not reimplement splitting.
  - CholecSeg8k: 4-fold video CV, held-out fold = test, 2 inner-validation videos carved from the fold's train;
    videos 01, 09, 12 are pinned to train (single-video classes: Blood, Liver Ligament, Hepatic Vein).
  - DSAD: official train / validation / test.
  - SAR-RARP50: official train / test; validation = 8 surgeries moved from train into `val/`.
- `data.excluded_classes` are not evaluated and must not get references.
- A class that is absent from the train pool of a split is N/A for that split (same rule as the benchmark).
- Slurm/home-quota rules of the project apply to any job (`ulimit -c 0`); the script itself should be light CPU work.

## 4. Approaches considered

1. **Pool = train of each evaluation split, one manifest per split (chosen).** References drawn only from the train
   frames of that fold/split; queries are that split's test. No leakage, and the trained models and INSID3 see the
   same train/test partition, so the comparison is direct. Cost: several manifests (4 for CholecSeg8k), generated in one
   run.
2. **One global pool per dataset.** Simpler, but in a CV a reference can sit in the test of another fold. Removing those
   queries changes the test sets and loses the comparison with the benchmark. Rejected.
3. **Choose references by model Dice levels (worst / best / random), like the benchmark qualitatives.** Rejected: it
   needs a trained model, makes the references depend on that model's difficulty, and per-image Dice averages all
   classes while here selection is per class. A reviewer would call it circular.
4. **Model-free stratification by class area (small / medium / large).** Kept as an **optional mode, off by default**:
   the model-free analogue of "difficulty levels", useful to interpret the sensitivity analysis.

Decision (user, 2026-12-04): approach 1, with the one-frame-per-video rule below.

## 5. Design

### 5.1 Draws and nesting
- **Two reference protocols** (decision 2026-12-06, see 8.1): *per-class* (below, as in the paper) and *frame-budget*
  (section 8.1). Both draw from the same pool and use the same seeds.
- N list configurable, default `[1, 2, 4, 8, 16]` (confirmed 2026-12-06, R = 5) (the user asked to consider exponential growth; 1..5 is the
  alternative). R draws configurable, default 5, seeds `base_seed + r`.
- For each (split, class, draw) the script produces **one ordered sequence of length max(N)**; the N-shot set is its
  first N elements. This guarantees nesting and makes adding or removing N values free.
- Increasing R later must not change draws already made (seed per draw, independent of R).

### 5.2 Eligibility and video diversity
- Pool of a split = frames of the train videos, **excluding the inner-validation videos** where they exist (my call:
  these are the frames the trained models actually trained on; to be confirmed against how the benchmark builds train).
- A frame is eligible for class c if the class mask covers at least `min_area` of the frame (default: about 0.1% of
  the frame, roughly 4 patches of the 64x64 token grid INSID3 uses at 1024 px; my call, to be checked on the class
  area distributions). **Decided 2026-12-07: `min_area` = 0.05% of the frame (about 2 patches of the 64x64 grid).**
  It removes only references that would collapse to a single (centroid) patch, keeps every video of every class
  except SAR-RARP50 Clamps (31 -> 28 surgeries), and stays close to the paper's unfiltered random sampling. 0.1%
  was rejected: it removes whole videos of L-hook Electrocautery in CholecSeg8k. Data:
  `docs/reports/insid3/*_class_area.csv`. *Correction 2026-12-07: this line used to say that INSID3 silently drops a reference whose
  downsampled mask is empty. It does not: `downsample_mask` falls back to nearest sampling and then to the single
  patch at the mask's centroid. See 8.6.*
- **One frame per video**: inside a sequence, videos are visited in a shuffled round-robin, one eligible frame each,
  until every video holding the class has been used once; then a second round starts, picking frames far apart in
  time from the ones already chosen. Such repeats are flagged in the manifest (`video_repeat`).
- If the pool has fewer than max(N) eligible frames for a class, the sequence is shorter; the missing N values are
  recorded as unavailable and skipped by the consumers (never padded, never failing).

### 5.3 Manifest
One JSON file per (dataset, split), identifiers only:
- header: dataset, split name/fold, split seed, config (N list, R, base seed, min_area, excluded classes), pool size
  per class, script version.
- per class: pool statistics (videos, eligible frames) and, per draw, the ordered list of
  `{frame_id, video_id, class_area_fraction, video_repeat}`.
- Optional stratified mode (off): additional draws labelled by area stratum.
Frame ids must be the ones the dataset classes already use, so INSID3 runs can load image and mask through the existing
dataset code.

### 5.4 Interface
- A YAML config plus CLI overrides, in the style of the existing configs; one command generates all manifests for the
  chosen datasets and splits. Location and naming of the script and of the output directory follow the repo
  conventions (`scripts/`, outputs outside the source tree).

### 5.5 Checks the implementation must pass
- No reference frame appears in the validation or test set of its split (all three datasets, all folds).
- Nesting: every N-shot set is a prefix of the larger ones, for every class and draw.
- Determinism: two runs with the same config give byte-identical manifests; changing R does not alter earlier draws.
- One-frame-per-video holds whenever enough videos exist; repeats are flagged otherwise.
- Every listed frame contains the class with area at least `min_area`.
- Classes absent from the split's train are reported as N/A, not failed.
- A summary printout: per dataset/split/class, eligible frames, videos, maximum N reached.

## 6. Out of scope (decided, to be designed next)

- **Evaluation of INSID3 is double**, decided 2026-12-04: (a) on the same test set and metrics as the benchmark
  (multi-class Dice / IoU), running INSID3 once per class and composing the binary masks into a class map (conflict
  rule to be designed); (b) the paper's protocol, binary IoU per class. Per-draw results are stored so that mean +- std
  and min / max over draws can both be computed.
- How INSID3 combines references (per-patch majority vote plus averaged prototypes, from the paper's summary; the code
  uses all S references jointly) and GPU memory at large N: to be measured before fixing the maximum N.
- Handling of images that do not contain the class in the per-class evaluation (INSID3 returns an empty mask 85% of
  the time on absent concepts in the paper).

## 7. Left to the builder

- Exact script and output paths, file naming, JSON schema details.
- The default `min_area` value after looking at the area distributions.
- How to define "far apart in time" for the repeat rounds (frame index gap).
- Whether to also register the manifests in the existing config system.

## 8. Scientific review and decisions (2026-12-06)

Review done after the replication of the paper's medical results (`docs/reports/insid3_replication.md`). Facts
checked in the official code (`tesi/INSID3/models/insid3.py`), in [metrics_convention.md](metrics_convention.md) and in
the dataset tables (`docs/reports/dataset_validation/`).

### 8.1 Unit of N: both protocols (decided)
Per-class N, as in the paper, means up to N x C annotated frames (C = 8 or 9 classes), so it cannot be compared with a
model trained on N frames. Decision: run **both**.
- **Per-class** (main, comparable with the paper): sections 5.1-5.3 unchanged.
- **Frame-budget**: N annotated frames drawn from the pool; each frame gives the masks of every evaluable class it
  contains (subject to `min_area`). A class with no reference among the N frames is N/A for that N and draw, and
  the count of such classes is reported. Same nesting, seeds and one-frame-per-video rule as the per-class protocol.
  **Eligibility (decided 2026-12-06): every frame of the pool is eligible**, drawn at random like a real annotator
  would pick it. No minimum number of classes per frame. Class coverage is a result to report for every N (number of
  classes with at least one reference, references per class), not something to force. `min_area` still applies per
  class: a class whose area in the frame is below it gets no reference from that frame.

### 8.2 Multi-class composition: score + argmax (decided)
INSID3 returns a binary mask only. Decision: expose the per-cluster score the code already computes
(`combined = cross_sim * intra_sim * area_weight`, compared with `merge_thresh` in `_seed_and_aggregate`). Each pixel
takes the class with the highest score among those above `merge_thresh`, and background otherwise. Background is
never queried as a concept. **INSID3 itself is not modified:** the official repository is untouched, and the
per-class binary masks are exactly those of the official method (they are what the paper's protocol evaluates). The
score is read through a wrapper in this repository, and the composition is our own post-processing step on top of
INSID3. It is described as such, not as a variant of the method. (Wording corrected on 2026-12-06: an earlier
version of this paragraph said "this changes the method", which overstated it.) **CRF (decided 2026-12-06): as in the paper.** Each per-class binary mask goes through the official pipeline
unchanged (bilinear upsampling, then CRF), exactly as the paper and our replication do. The composition reads only
those final masks: a pixel claimed by one class takes it; where several CRF-refined masks overlap, it takes the
class with the highest cluster score; pixels claimed by no class are background.

### 8.3 Control: linear probe on frozen DINOv3 (decided, recipe approved 2026-12-06)
A per-patch linear classifier on the same frozen DINOv3 features, trained on **exactly the same reference frames**
for each (protocol, N, draw). It tells whether INSID3's algorithm adds anything over its features. The supervised
models of the benchmark, trained on thousands of frames, are reported as an upper bound, not as competitors on equal
terms.

Recipe. Purpose: tell whether INSID3's algorithm adds anything over the DINOv3 features it uses. The probe is the
simplest use of the same features and the same references: a control, not a competitor. Principle: give the probe **exactly the information INSID3 gets**, and nothing else.
- **Features**: the same ones INSID3 uses. DINOv3 ViT-L/16, last layer (`get_intermediate_layers(n=1)`), input
  1024x1024, bf16, L2-normalised, 64x64 patches, 1024 channels, taken from the same cache. No positional debiasing:
  that is part of INSID3's algorithm, not of the features.
- **Head**: one linear layer (a 1x1 convolution) per patch. Logits are upsampled bilinearly to the 1024x1024 mask, as
  in the standard DINOv2/DINOv3 linear evaluation.
- **Supervision, matched to the protocol**:
  - per-class protocol: one **binary** probe per class, trained on that class's N references. The labels are class c
    against everything else, the only information INSID3 gets about c. Composition as in 8.2: argmax of the class
    probabilities where several exceed 0.5, background where none does.
  - frame-budget protocol: one **multi-class** probe (classes plus background) on the N fully annotated frames.
  - excluded classes and padding are ignored in the loss, as in the metrics.
- **Training**: pixel cross-entropy, no class weights, **L-BFGS to convergence** with a **fixed L2 penalty**. The
  problem is convex, so there is no epoch or iteration count to choose. It is deterministic given the references.
  Full batch (at most 16 cached feature maps). No validation, early stopping or augmentation, because INSID3 uses
  none.
- **L2 strength**: one standard value, fixed before any run and the same for every N, protocol and dataset. It is not
  tuned. A sensitivity check on the validation split only (a few values, N = 1 and 16, one draw) shows that the
  conclusions do not depend on it; it is reported. Convergence tolerance and the iteration cap are declared, and
  runs that hit the cap are flagged.
- **Output**: per-patch argmax, upsampled to the benchmark's metric resolution like INSID3's masks. No CRF on the
  probe in the main comparison. INSID3 is reported with and without CRF, so that the CRF contribution is visible
  separately.
- **Cost**: features come from the cache. Fitting a linear layer on at most 16 maps takes seconds per (protocol, N,
  draw, class).

### 8.4 Grid: N = 1, 2, 4, 8, 16, R = 5 (decided)
At N = 16 one-frame-per-video cannot hold for several classes. DSAD train has small intestine in 3 videos, and liver
and spleen in 5 each; a CholecSeg8k fold's train pool has 14-15 videos. Repeats are flagged (`video_repeat`), and
the analysis reports the high-N points with that caveat.

### 8.5 Pre-registered analysis (decided 2026-12-06)
Fixed as code (a tested analysis script committed before the runs), not as prose:
- **Headline metric, benchmark protocol**: class-wise Dice (`dice_classwise`), with `dice_acc` alongside because it
  counts false positives on frames without the class (see 8.6).
- **Headline metric, paper protocol**: binary IoU per class on the frames that contain the class, averaged over
  classes (mIoU).
- **Main comparison**: INSID3 against the linear probe at the same (protocol, N), paired over the same draws. The
  difference is reported with a 95% confidence interval from a bootstrap over test videos.
- **Secondary**: the curve over N for each method, the per-class protocol against the frame-budget protocol, INSID3
  with and without CRF, the benchmark's supervised models as upper bound. All reported as descriptive results.
- The analysis refuses to run until every (dataset, split, protocol, N, draw) cell is present.

### 8.6 Points to respect in the implementation (from the review, not yet ruled on)
- **Absent classes** (corrected 2026-12-07). An earlier version said that `_locate_candidates` almost always
  returns candidates, so frames without the class still get a mask. That overstated the code. The *forward* step
  falls back to the top 10% of similarities when none is positive, but the candidates are the *intersection* with
  the *backward* step: target patches whose nearest neighbour lies inside the reference masks, by majority vote. That
  intersection can be empty, and then INSID3 returns an empty mask (`predict_mask`). How often this happens on our
  frames is unknown until it is measured (the paper reports 85% correct empty masks on COCO). Per-image Dice and IoU of
  the benchmark ignore false positives on images without the class (`ignore_empty`), while accumulated Dice and IoU
  count them. Report both families, plus the rate of correct empty masks on frames without the class.
- **Frozen hyperparameters.** `tau` 0.6, `merge_thresh` 0.2, `svd_comps` 500, image size 1024 and CRF on, as in the
  paper. Any tuning only on the validation split, declared.
- **Resolution.** INSID3 resizes to 1024x1024 (distorting 16:9 frames): kept as in the paper, declared. Masks are
  brought to the benchmark's metric resolution: native for CholecSeg8k, preprocessing resolution for DSAD and
  SAR-RARP50.
- **Tiny references** (corrected 2026-12-07). An earlier version of this point said that references with an empty
  downsampled mask are silently dropped and that `torch.stack([])` crashes when all are empty. That was wrong: I had
  not read `downsample_mask` (`INSID3/utils/data.py`). When bilinear downsampling to 64x64 leaves no patch, it falls
  back to nearest sampling, and then to the single patch at the mask's **centroid**. Every reference therefore
  yields at least one patch and nothing crashes. The real issue is quality: a reference of one or two patches gives a
  one- or two-patch prototype, and for thin or non-convex objects (thread, needle, clamps) the centroid can fall
  **outside the object**. `min_area` is there to guarantee a meaningful prototype, not to avoid an error.
- **Statistics.** The video is the independent unit: confidence intervals use a bootstrap over test videos. Variance
  over draws (R) is reported apart from variance over folds or seeds. Comparisons across N are paired, using the same
  draws and nested sets. The headline metric and the comparisons are fixed as code before the runs.
- **Cost.** About 79k binary inferences per (N, draw): CholecSeg8k 5,920 test frames x 8 classes, SAR-RARP50
  3,252 x 9, DSAD 365 x 6. That is about 2M for the per-class grid. The official code re-extracts the ViT-L features
  of every reference at each query, which would cost hundreds of GPU-hours. The plan is to compute the per-image
  features and the target clustering once and cache them, because they do not depend on the references. A
  numerical-equivalence test against the official `predict_mask` is required: the cached path must give the same
  masks, or it is not used. Features are extracted image by image, so caching is valid in principle. bf16 kernels
  can still differ by batch size, so the test tolerance must be fixed (proposed: at least 99.9% identical pixels per
  mask, and no difference in mIoU at the first decimal) and reported. The cache reorders computation; it does not change the algorithm.
- **Limitation to declare.** It is not known whether DINOv3's pretraining data (LVD-1689M) contains surgical images.

### 8.7 Logging to W&B (requested 2026-12-06)
Same conventions as the rest of the repository: project `surgical_scene_segmentation`, the existing `WandbLogger`
(`src/utils/wandb_logging.py`), metrics computed by `MetricManager` with the benchmark's keys, so INSID3 and probe
runs sit next to the supervised runs and use the same metric names.
- **One run per cell**: (dataset, split or fold, protocol, method, N, draw). Method is `insid3` (masks with and
  without CRF from the same run, logged under separate keys) or `linear_probe`. About 600 runs in total; config
  fields (`dataset`, `fold`, `protocol`, `method`, `n_refs`, `draw`, `seed`, manifest version) make every
  grouping filterable. `job_type` = `insid3` / `linear_probe`; `group` = `insid3-<dataset>-<protocol>`.
- **Metrics**: test metrics of the benchmark protocol (`test/dice_classwise`, `test/dice_acc`, per-class keys, ...),
  the paper protocol (binary mIoU on frames containing the class), class coverage (frame-budget protocol), the rate
  of correct empty masks on frames without the class, and runtime.
- **Raw results**: per-image, per-class values (TP/FP/FN, Dice, IoU) saved to disk under `/work` and uploaded as a
  W&B artifact. They are what the bootstrap over videos needs, so the analysis never recomputes from W&B summaries.
- **Manifests**: every reference manifest is uploaded as a versioned artifact, and each run records the manifest
  version it used.
- **Qualitatives**: a **fixed set of test frames**, the same for every run, chosen deterministically per test video
  and independent of any model. Comparisons across N, draws and methods therefore show the same frames. For each
  frame, the image with ground truth and prediction overlaid (`wandb.Image` masks). For each run, the reference frames
  of that draw with their masks, so you can see which references produced the result. The benchmark's
  worst-Dice selection is not used: it depends on the model, so it would differ between runs.
- **Analysis**: the pre-registered analysis (8.5) runs as its own W&B run (`job_type` = `insid3_analysis`) and logs
  the N curves, the paired INSID3-vs-probe differences with their confidence intervals, and the coverage tables.

## 9. Implementation plan (proposed 2026-12-07, to approve)

Done so far: shared split helper (`src/datasets/split_config.py`), class-area statistics, cross-env metric check,
fast INSID3 path with exact-equivalence test (`src/insid3/fast.py`), reference extraction
(`src/insid3/references.py`, `scripts/insid3/extract_references.py`, `configs/insid3/references.yaml`).

Next components, in this order. Each one is tested before the next starts.

1. **Runner** (`insid3_experiment.py`, its own entry point and Hydra config; `start_experiment.py` is not touched).
   One job = one (dataset, split). It loads the manifest and encodes every reference frame that appears in any
   draw once, keeping the debiased features in GPU memory. Then it loops over the test frames, with the target as
   the outer loop: target features and clustering once, then the nearest-neighbour maps to every reference image,
   then every (protocol, N, draw, class) prediction from those. Outputs per target and cell: the per-class binary
   masks (bilinear and CRF, as the paper evaluates them) and the composed class map (section 8.2). They are written
   as compressed arrays at the benchmark's metric resolution under `/work/tesi_cmininno/insid3/predictions/`.
   The job can resume: targets already written are skipped, so a job that hits its walltime continues.
2. **Linear probe** in the same job, on the same cached features: one fit per (protocol, N, draw, class or
   frame-budget set), L-BFGS to convergence, fixed L2 (section 8.3). Predictions are written in the same format.
3. **Evaluation** (`scripts/insid3/evaluate.py`): reads the predictions, computes `MetricManager` with the
   benchmark's configuration and resolution (cross-env equivalence already verified), plus the paper protocol
   (binary IoU on frames with the class), coverage and the correct-empty rate. Writes the raw per-image per-class
   table (TP/FP/FN) and logs one W&B run per cell with the fixed-frame qualitatives (section 8.7).
4. **Pre-registered analysis** (`scripts/insid3/reports/analysis.py`): written, tested on synthetic tables and committed
   **before** the campaign. It refuses incomplete grids.
5. **Validation pilot**: L2 sensitivity of the probe and a timing measurement of the runner on one split. The
   pilot fixes the walltime and job shape of the campaign.
6. **Campaign**: 6 (dataset, split) jobs (CholecSeg8k folds 0-3, DSAD, SAR-RARP50), then evaluation and analysis.

### 9.1 Resume after a GPU walltime (requested 2026-12-07)

A job of the campaign can hit the GPU walltime (24 h on `all_usr_prod`). Every stage must be able to stop at any
moment and continue without redoing work, losing results or mixing results of different configurations.

- **Unit of progress = one target frame.** All cells of a target (protocols, N, draws, classes, INSID3 and probe)
  are written to one file per target, **atomically**: written to a temporary file, then renamed. A killed job
  leaves either a complete file or none, never a partial one.
- **Fingerprint.** Every output file and the run directory carry a fingerprint of everything that determines the
  results: manifest hash, INSID3 commit, hyperparameters, image size, refiner, probe settings, code version of this
  repository. On resume, files with the same fingerprint are skipped. A different fingerprint makes the job **fail
  loudly** instead of mixing outputs; a new configuration gets a new directory.
- **Graceful stop.** The job asks Slurm for a warning before the walltime (`--signal=B:USR1@600`). On the signal it
  finishes the current target, flushes, and exits with a dedicated "incomplete" code.
- **Automatic resubmission.** On the "incomplete" code the job script resubmits itself with the same arguments.
  A cap prevents endless loops: it resubmits only if the run made progress (more targets done than at the start),
  and at most a fixed number of times (default 5). Otherwise it stops with an error to inspect.
- **Manual resume.** Rerunning the same command on the same split continues from where it stopped (same behaviour
  as `RESUME=1` for the training scripts).
- **Probe fits.** These are deterministic (L-BFGS to convergence). The fitted weights are saved per split, so a
  resumed job reloads them instead of refitting. This also keeps them for later inspection.
- **Evaluation and W&B.** The evaluation of a cell runs only once all its target files exist. Each W&B run has a
  deterministic id derived from the cell, so a resumed evaluation continues the same run instead of creating a
  duplicate. Cells already logged are skipped (marker file).
- **Test.** A test kills the runner after a few targets (simulated signal) and resumes it. The final outputs must be
  byte-identical to an uninterrupted run. A changed configuration must be refused.

### 9.2 Implementation notes (2026-12-07)

> **Refactor of 2026-12-19.** The code was reorganised without changing the logic; who owns what is in
> `docs/insid3/README.md`. The fingerprint holds the hashes of the code files, so a run started now gets a new
> directory even with the same configuration. The older directories stay readable and can be evaluated again.
> Old and new code gave identical outputs on runs, calibration, COCO val and latency (`scripts/insid3/checks/golden.sh`
> and `compare_golden.py`), and the published tables were reproduced byte for byte.

What was built for steps 1-2 (`insid3_experiment.py`, `src/insid3/{runner,probe,compose}.py`,
`configs/insid3/experiment.yaml`, `scripts/insid3/run_experiment.sh`), and where it departs from the plan above.

- **Outputs per target (departure from step 1).** Storing every per-class binary mask would take about 30 MB per
  target (about 600 masks at native size), i.e. tens of GB per fold. The runner instead stores:
  - the composed class map of every (cell, method) at the benchmark's metric resolution. These are uint8 and
    compressed, about 150 per target. They feed `MetricManager` in the evaluation step.
  - the TP/FP/FN of the per-class binary predictions at native resolution (paper protocol), with -1 for classes
    not queried in the cell (N/A).
  - the number of INSID3 candidate patches per (cell, class), for the correct-empty analysis.

  The protocol is unchanged; only what is written to disk differs. Methods: `insid3_bilinear`, `insid3_crf`,
  `probe`.
- **Metric grid.** Native for CholecSeg8k. For DSAD and SAR-RARP50: the native class map is resized with nearest,
  the same operation the benchmark applies to the ground truth (tested against MONAI `Resize`). The paper protocol
  is computed at native resolution, like the replication. Pixels of excluded classes and out-of-range labels are
  left out of both, as in `MetricManager`.
- **Composition details (8.2).** The score of a native pixel is the score of the 64x64 patch it falls in (nearest
  mapping of the anisotropic 1024x1024 resize). Ties, including two classes with no score, go to the lowest class
  id. Unclaimed pixels get the dataset's background class (index 0 in the three datasets; for CholecSeg8k this is
  "Black Background").
- **Per-class N/A.** At a given N, a class with fewer than N eligible frames has no N-shot set. It is N/A in that
  cell for INSID3 and for the probe. The pool is never padded.
- **Probe (8.3).**
  - L2 = 1e-4 on the mean pixel cross-entropy (penalty 0.5·L2·||W||², bias not penalised).
  - L-BFGS with strong-Wolfe line search; max 1000 iterations; gradient tolerance 1e-6; change tolerance 1e-10.
    Fits that reach the cap are listed in `probes_summary.json`.
  - The bilinear upsampling of the logits is written as two fixed matrices, identical to `F.interpolate`, so the
    fit is reproducible on the GPU.
  - Frame-budget probe labels: in each frame, classes below `min_area` (not given to INSID3 as references) and
    excluded classes are ignored in the loss. Same information as INSID3.
  - The multi-class probe outputs only the classes present in its labels.
- **Fast path.** `predict` now downsamples each reference mask once (`downsample_ref_mask` + `predict_small`).
  The official code computes the same downsampling twice, with the same input and size. The equivalence test was
  rerun after this change.
- **Resume (9.1).** Exit code 3 means stopped after at least one new target; the job resubmits itself, at most 5
  times. A new exit code 4 means stopped before any new target; the job stops with an error. The fingerprint
  covers:
  - the config;
  - the manifest hash;
  - the INSID3 commit;
  - hashes of the result-determining source files;
  - the split arguments, metric size and torch version.

  `stop_after`, the paths and the encode batch are left out. The GPU model is recorded per target file.
  Campaign jobs ask for 45 GB GPUs (L40S, A40, RTX Pro 6000), because the debiased reference features
  (16 MB each, float32) stay on the GPU.
- **Test.** `scripts/insid3/checks/test_resume.sh` covers three cases:
  - a run stopped by `stop_after` and resumed, an uninterrupted run, and a run stopped by a real SIGUSR1 and
    resumed, which must hold identical arrays;
  - a run that meets a target file with a foreign fingerprint, which must refuse to continue.
- **Confirmed by the user (2026-12-07).** The points above: maps plus counts instead of per-class masks, probe
  L2 = 1e-4, and 45 GB GPUs. These GPUs require partition `boost_usr_prod` on this cluster (more than 24 GB of
  VRAM).
- **Extra outputs (requested 2026-12-07; runner version 2).**
  - INSID3 internal diagnostics per (cell, class):
    - whether the forward step fell back to the top-10% quantile (no positive similarity);
    - the `combined` score of the seed cluster;
    - the number of clusters above `merge_threshold`;
    - per target, the number of clusters of the target clustering.
  - Composition conflicts per (cell, method): pixels claimed by two or more classes, and of those, the pixels
    won and lost by the ground-truth class (`compose.conflict_stats`). They measure how much the tie-break rule
    of 8.2 decides.

  The masks are unchanged: the diagnostics are read only.
- **W&B monitoring run** per runner job (`job_type` = `insid3_inference`). Its deterministic id comes from the
  run directory, so a resumed job continues the same run. It logs:
  - progress and seconds per target;
  - reference encoding time and probe fitting time;
  - probe convergence;
  - exit status.

  The metrics stay in the evaluation runs (8.7).
- **One GPU model (2026-12-07).** The official INSID3 output depends on the GPU model. The same 192 cases of
  `check_fast_equivalence` were run on an A40 (job 250095) and an L40S (job 250284). Most cases differ slightly
  (cases differing: CholecSeg8k 21/24, SAR-RARP50 20-21/27). The mean IoU moves by +0.2 and +0.1 on CholecSeg8k,
  and by -1.7 and -1.2 on SAR-RARP50, for bilinear and CRF. Likely cause: bf16 and TF32 kernels differ between
  Ampere and Ada. On the same GPU model the output is deterministic (resume test: identical arrays).
  Consequences:
  - The whole campaign runs on L40S only (`--constraint=gpu_L40S_45G`).
  - The GPU model is part of the fingerprint, so a resume on another model writes to a new directory instead of
    mixing results.
  - The hardware sensitivity is declared as a limitation of the numbers, and it bounds the precision of
    comparisons with the paper.

## 10. Encoder study: embedding analysis and calibration (decided 2026-12-07)

Discussed with the user on 2026-12-07. The main campaign (sections 8-9) is unchanged: DINOv3-L with the paper's
defaults. This section adds a second, parallel study: how much the frozen encoder matters, measured first on the
embeddings alone and then through INSID3.

### 10.1 What the paper says about the hyperparameters

Read in the arXiv HTML of the paper (2603.28480):

- Sec. 4: *"We adopt the Large version of the DINOv3 encoder."* τ = 0.6, α = 0.2; Sec. 4.3: s = 500.
- App. B: *"All hyperparameters are selected once on the COCO-20i training split using a k-fold cross-validation
  procedure, and are kept fixed across all datasets, domains, and tasks [...]. No dataset-specific or task-specific
  tuning is performed."* The same holds for 5-shot (App. C.1).
- App. C.2, Tab. 8, the only exception: with other backbones (DINOv2, Franca, Perception Encoder, SD 2.1) *"We apply
  INSID3 without any algorithmic changes, and tune hyperparameters for each backbone"*, on COCO-20i.
- DINOv3 S/B are compared only on keypoint correspondence (Tab. 2), not on segmentation.

Consequence in the code: the debiasing basis is `U[:, :s]` (`INSID3/models/insid3.py`, `_build_positional_basis`).
With s = 500, ViT-S (384 channels) loses its whole feature space and ViT-B (768) loses two thirds. s must be set per
encoder.

### 10.2 Hyperparameter policy

- **Main campaign:** τ = 0.6, α = 0.2, s = 500, fixed on all datasets, as in the paper.
- **Encoder comparison:** one calibration per encoder, done once and never per dataset, as in Tab. 8.
  Source: COCO-20i train with k-fold CV, as the authors did (confirmed by the user 2026-12-07).
- A calibration on the surgical validation sets is allowed only as a labelled secondary analysis
  ("gain from domain adaptation"), never as a headline result.

### 10.2.1 Calibration protocol (implemented 2026-12-08)

Code: `src/insid3/calibration.py`, `insid3_calibrate.py`, `scripts/insid3/calibrate.sh`. Results under
`/work/tesi_cmininno/insid3/calibration/<encoder>/<fingerprint>/selection.json`.

**From the paper:**

- App. B: *"selected once on the COCO-20i training split using a k-fold cross-validation procedure (with
  k=3)"*.
- Fig. 7 axes: s from 0 to 1024 and τ from 0.4 to 0.9 (DINOv3-L).
- 1-shot.
- Masks at 1024 × 1024 (`resize_to_orig_size=False` in the official evaluation).
- mIoU as `utils.metrics.AverageMeter`.

**Our choices (not in the paper or the repository):**

- **Pool:** the `trn` split files of COCO-20i, all 80 classes, train2014 images.
- **Folds:** the 80 classes shuffled with a fixed seed and cut into 3 class-disjoint folds.
- **Episodes:** 1000 per fold, 3000 per encoder. Sampled like `DatasetCOCO.load_frame`. The same list for
  every encoder (`episodes_k3_n1000_seed0.json`).
- **Grid:**
  - τ ∈ {0.4, 0.5, 0.6, 0.7, 0.8, 0.9};
  - s as a fraction of the positional basis columns, f ∈ {0, 0.2, 0.4, 500/1024, 0.6, 0.8}. The columns
    are the channels for every encoder except LemonFM stage 4 (1536 channels, 1024 patches);
  - α ∈ {0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4};
  - 252 cells. The paper's defaults are one of them.
- **Refinement:** bilinear upsampling, no CRF.
- **Selection:** the best cell over the 3 folds pooled. The cross-validated estimate picks the cell on two
  folds and scores it on the third.

**Implementation: the official algorithm, reused.**

- The official `INSID3` object is built around the encoder (`encoders.DenseHub`).
- The positional basis comes from the official `_build_positional_basis`, with all its columns, and is
  sliced per s.
- The agglomerative tree is built once per episode and cut at every τ with sklearn's own `_hc_cut`. The
  labels are identical to `agglomerative_clustering` (test).
- The mask for every α is `combined > α`.

**Checks.**

- 16 CPU tests.
- Pilot (job 251862, DINOv3-L, L40S): the paper cell equals the official `predict_mask` on 20/20
  episodes (identical intersection and union). About 1.3 s per episode for the whole grid.
- Encoder check (job 251844):
  - our DINOv3-L features are bit-identical to INSID3's;
  - all 8 encoders load strictly;
  - 3-4% of high-norm patches in LemonFM stage 4 only.
- The rank-500 positional subspace is not numerically determined, in the official code too
  (job 251913, DINOv3-L, constant 1024 image):
  - the official `_build_positional_basis` called twice in the same process gives projectors that differ
    by 0.071, as much as ours;
  - the singular values around 500 are ~8e-5 of the largest, and the gap at 500 is 3e-7;
  - the numerical rank at 1e-4 is 476; the first 500 directions hold 99.99999% of the energy.

  So s = 500 removes the whole positional energy plus ~25 directions that are noise, which change from one
  SVD to the next. Within one process the basis is computed once and every target sees the same one.

  **Correction (2026-12-13).** The difference between the two official bases is not SVD noise. The official
  constructor builds the basis with the hub model still in train mode, where the Meta DINOv3 models rescale the
  RoPE coordinates at random (`pos_embed_rope_rescale_coords=2`); the second call came after `.eval()`.
  Evidence (DSAD test, L40S):
  - the official model gives identical bases for the same seed and the same mode, different ones across seeds
    and modes (job 258505);
  - two more official runs of the whole test set equal the campaign run on all 365 targets (jobs 257908, 257910);
  - our encoder path, which built the basis in eval mode, gave other masks (job 256760); with the basis in
    train mode it gives the same ones on the 8 targets checked (job 258505).

  Consequences:
  - The DINOv3-L campaign (official model, seed 0) is reproducible and stays valid.
  - The official basis depends on the torch seed. The effect on the test mIoU is not measured: to declare.
  - Fix: `encoders.official_basis_mode` (DINOv3 only), seed 0 in `calibration.build_model`.
  - The DINOv3 S/B/L calibrations and COCO-20i val scores made before this date use the eval-mode basis and are
    superseded. Their directories are kept; `calibration.finished_calibration` ignores them.
  - SurgeNetXL (no coordinate augmentation) and LemonFM are unaffected.

### 10.2.2 Calibration results and COCO-20i benchmark (2026-12-09, final numbers 2026-12-14)

**Grid.** The final results use grid ext (`C.GRIDS["ext"]`, the default): grid v1 of 10.2.1 plus tau 0.95 and
alpha {0, 0.01, 0.02, 0.03}. It was added because on grid v1 (jobs 251914-251921) the surgical encoders chose
alpha = 0.05, the lower edge. All eight encoders use the same grid.

**Superseded runs.** The DINOv3 S/B/L runs on grid v1, their first grid-ext runs (jobs 253503-253505) and their first
benchmark runs (jobs 256645-256647) used the eval-mode positional basis (correction of 2026-12-13 in 10.2.1). They
are replaced by the jobs below and must not be cited.

**Calibration, COCO-20i train** (3 class folds x 1000 episodes, 1-shot, bilinear, no CRF). mIoU in %, computed per
class fold with the official `AverageMeter` and averaged over the 3 folds (selection rule of 11.1). "CV": each
fold scored with the cell chosen on the other two. "Paper cell": tau 0.6, s = 0.49 C, alpha 0.2, on the same
episodes.

| Encoder | tau | s | alpha | mIoU | CV | Paper cell | Job |
|---|---|---|---|---|---|---|---|
| DINOv3-S | 0.7 | 154 (0.4 C) | 0.2 | 46.88 | 46.09 | 43.03 | 258729 |
| DINOv3-B | 0.7 | 307 (0.4 C) | 0.2 | 54.89 | 54.42 | 51.36 | 258731 |
| DINOv3-L | 0.6 | 410 (0.4 C) | 0.2 | 57.24 | 56.49 | 56.82 | 258733 |
| SurgeNetXL-S | 0.7 | 0 | 0.03 | 15.62 | 15.62 | 14.03 | 253506 |
| SurgeNetXL-B | 0.9 | 0 | 0.05 | 14.95 | 14.55 | 11.44 | 253507 |
| SurgeNetXL-L | 0.7 | 205 (0.2 C) | 0.05 | 15.30 | 15.21 | 13.27 | 253508 |
| LemonFM s3 | 0.9 | 307 (0.4 C) | 0 | 11.05 | 11.00 | 11.00 | 253509 |
| LemonFM s4 | 0.5 | 205 (0.2 of 1024) | 0.03 | 14.31 | 14.27 | 8.09 | 253510 |

- The pooled mIoU of `selection.json` picks the same cell for every encoder.
- DINOv3-L recovers the paper's tau and alpha: the four best cells all have tau 0.6 and alpha 0.2, with s from
  0.2 C to 0.6 C, within about 0.4 points (pooled ranking). The paper's cell is the fourth.
- Predicting the whole image gives 11.06 (pooled) on these episodes (job 251968). LemonFM stage 3 is exactly that:
  2-3 clusters per image, masks covering 99.9 % of it (measured on grid v1). The other surgical encoders are only 3
  to 5 points above this floor.
- With grid ext, alpha is no longer at the edge, except for LemonFM stage 3, where it does not matter.
- The surgical campaign (section 11) uses these cells, except DINOv3-L, which keeps the paper's values.

**COCO-20i benchmark (Tab. 8 protocol)**: `insid3_coco_eval.py`, `scripts/insid3/coco_eval.sh`, module
`src/insid3/coco_benchmark.py`. The val split, 4 folds x 1000 episodes drawn exactly as the official
evaluation (seed 0, `np.random` calls of `DatasetCOCO.load_frame`; equal names checked in
`test_insid3_coco_benchmark`), `AverageMeter` per fold, mean over folds, TF32 on as in
`inference_segmentation.py`. Two configurations per encoder on the same episodes: the calibrated cell
(grid ext) and the paper cell.

mIoU in %, mean over the 4 folds:

| Encoder | Calibrated, CRF | Paper cell, CRF | Calibrated, bilinear | Paper cell, bilinear | Job |
|---|---|---|---|---|---|
| DINOv3-S | 48.32 | 45.13 | 47.94 | 44.76 | 258730 |
| DINOv3-B | 54.49 | 52.61 | 53.99 | 52.10 | 258732 |
| DINOv3-L | 56.98 | 57.18 | 56.40 | 56.59 | 258734 |
| SurgeNetXL-S | 16.05 | 14.39 | 15.94 | 14.27 | 256648 |
| SurgeNetXL-B | 15.39 | 12.08 | 15.31 | 12.06 | 256649 |
| SurgeNetXL-L | 15.86 | 14.44 | 15.67 | 14.22 | 256650 |
| LemonFM s3 | 11.53 | 11.52 | 11.53 | 11.52 | 256651 |
| LemonFM s4 | 13.99 | 8.60 | 13.90 | 8.59 | 256652 |
| SURGE-H | 27.46 | 26.00 | 26.97 | 25.63 | 286993 |

- **Sanity check.** DINOv3-L with the paper cell and CRF gives 57.18; the paper reports 57.6 (Tab. 8). On the first 20
  episodes our masks are identical to the official `predict_mask`, with and without CRF (20/20, job 258734).
- **DINOv3-L.** The paper cell is 0.2 points better than our calibrated one on val, which supports keeping the
  paper's values in the main campaign.
- **Other encoders.** Calibration helps every encoder except LemonFM stage 3, which fails with any setting: 1.9 to
  3.2 points for DINOv3-B and S, 1.4 to 5.4 for the other surgical ones.
- **Reading.** The paper's C.2 runs the same experiment (other backbones, *"without any algorithmic changes"*,
  hyperparameters tuned per backbone, mIoU on COCO-20i: DINOv3 57.6, PE 48.4, DINOv2 45.1, Franca 39.2, SD 2.1 33.2)
  and reads it through two properties: cross-image semantic correspondence and dense intra-image structure. Hence
  no change to the method for LemonFM stage 3: it is reported as failing.
- **Limit.** COCO holds natural images, so these scores do not rank the encoders for surgery. On DSAD the three
  SurgeNetXL models are above DINOv3-L (optimistic, 10.4).

**CRF in the benchmark (2026-12-09, eval version 2).** The paper's Sec. 4 (Implementation details): *"we
bilinearly interpolate them to original resolution, and apply mask refinement with a CRF"*. The CRF is part of
the method on every benchmark (no ablation of it in the paper), so the 57.6 of Tab. 1/8 is a CRF number,
while the calibration and the first benchmark version were bilinear only. Each configuration is therefore scored
with both refiners on the same episodes: the bilinear mask of the grid, and the official `_finalize_mask` with
`mask_refiner='crf'` (bilinear to 640 x 640, CRF on a 10 px band, bilinear to 1024 x 1024), keys
`<configuration>/bilinear` and `<configuration>/crf` in `results.json`. The CRF result is the one compared with
the paper. `check_official` also checks the CRF masks against `predict_mask` (`check_official_crf.json`).
The calibration stays bilinear: the CRF on every grid cell would multiply its cost, and the paper does not say
whether its selection used it.

### 10.3 Encoder set (decided)

| Encoder | Architecture | Weights | Why |
|---|---|---|---|
| DINOv3 S, B, L (LVD-1689M) | ViT/16 | Meta | Reference; scale axis |
| SurgeNetXL-DINOv3 S, B, L | ViT/16, trained at 336 | HF `rlpddejong/SurgeNetXL_DINOv1-v3`, CC-BY-NC-4.0 | Same backbone family, surgical data (de Jong et al., MIDL 2026); recipe differs, see below |
| LemonFM | torchvision ConvNeXt-L, DINO teacher | HF `visurg/LemonFM`, Apache-2.0 | Suggested by the supervisor; YouTube-only pretraining |
| SURGE-H (added 2026-12-22) | ViT-H+/16, SwiGLU, 1280 channels, 4 registers | HF `CAMMA-public/SURGE` (revision 51337a2), CC-BY-NC-SA-4.0 | Suggested by the supervisor; DINOv3 recipe with high-resolution and Gram refinement on 30M surgical frames (Stilz et al., arXiv 2609.31821) |

Seven encoders in the campaign of section 11, plus SURGE-H. DINOv3 and SurgeNetXL-DINOv3 form a 2 x 3 grid (pretraining x size).

**The two DINOv3 families differ in more than the data** (checked 2026-12-07 on the ViT-S checkpoint and on
`dinov3_configs/config_dinov3_vits.yaml` of the SurgeNetDINO repository):

| | Meta DINOv3 S/B/L | SurgeNetXL-DINOv3 S/B/L |
|---|---|---|
| Data | LVD-1689M | SurgeNetXL, 4.7M frames |
| Recipe | distilled from the 7B teacher, Gram anchoring, high-resolution adaptation | trained from scratch (`WEIGHTS: ''`), 50 epochs, the public im1k recipe; distillation and `hrft` disabled |
| Register tokens | 4 (`storage_tokens`) | 0 (`n_storage_tokens: 0`, no `storage_tokens` in the checkpoint) |
| Training resolution | high-resolution adaptation | global crops 336 |

The comparison therefore reads "off-the-shelf DINOv3 against a DINOv3-style model trained on surgical data", not
"same model, other data". A gap cannot be attributed to the data alone. Gram anchoring and registers are exactly
what keeps DINOv3 patch features clean, so metrics B and C (10.5) are expected to show the difference; a check on
high-norm outlier patches is added for this reason.

**Loading.** Build the DINOv3 hub model with `n_storage_tokens=0` and rename `blocks.*.gamma_1` / `gamma_2` to
`ls1.gamma` / `ls2.gamma`; then load with `strict=True`. The authors' loader (`load_models.py`) builds the timm
`*_dinov3.lvd1689m` model, which has 4 register tokens, with `strict=False`: the registers stay randomly
initialised. Do not reuse it.

- **SURGE-H** uses the same DINOv3 class and the same options as SurgeNetXL (`hubconf.py` of the SURGE repository: no
  RoPE rescaling, bf16 RoPE, LayerNorm, `mask_k_bias` off), plus 4 registers and the ViT-H+ size: one builder for
  both families (`encoders._build_surgical_vit`), weights loaded as they are with `strict=True`. No coordinate
  augmentation, so its positional basis does not depend on the train / eval mode.
- **LemonFM dense features** come from `net.features`, not from the classifier head. Two levels are evaluated:
  the last stage (stride 32, 1536 channels) and stage 3 (stride 16, 768 channels, the same grid as ViT/16).
- The official LemonFM loader must be rewritten, not copied: `nn` is not imported and the image is not normalised.

**Dropped, with reasons:**

- Generic encoders (DINOv2, CLIP, SigLIP, RADIO...): already compared by the paper (Tab. 8). Cited, not rerun.
- **EndoViT**: MAE ViT-B. Its pretraining (Endo700k) contains DSAD and Cholec80. The segmentation checkpoint
  excludes only Cholec80 videos 12, 17, 27 and 52. It also changes method, size and data at once.
- **EndoDINO**: no public weights.
- **ZEN / MIS-DINOv2**: no public weights found.
- **SurgeNet CaFormer**: small hierarchical models. Only the RAMIE and RARP subsets are free of overlap.

### 10.4 Pretraining overlap with our datasets

SurgeNetXL contains 76 of the 80 Cholec80 videos, which are the source of CholecSeg8k, and all 32 DSAD videos.
SAR-RARP50 is not in its list; the YouTube part cannot be ruled out but is unlikely. The overlap is unlabelled,
but the encoder has seen the target images.

- **SAR-RARP50:** clean comparison for DINOv3, SurgeNetXL and LemonFM.
- **SURGE-H:** the paper lists Cholec80, DSAD and SAR-RARP50 among its sources (Sec. 4.1) and states that the
  validation and test videos of the public sources were removed, without naming them. CholecSeg8k has no official
  split, so our test folds hold videos it may have seen: flagged optimistic. DSAD and SAR-RARP50 test sets are the
  official ones and should be out, as declared by the authors, not verified; the SAR-RARP50 validation is carved from
  the official train, so it may have been seen. The split into seen and unseen videos is still to do.
- **CholecSeg8k, DSAD:** SurgeNetXL-DINOv3 results are reported with the flag "target images seen without labels
  during pretraining" and read as an optimistic bound.
- **LemonFM:** YouTube-only pretraining, the clean surgical control on all three datasets (not checked video by
  video).

### 10.5 Embedding analysis (decided)

Training-free, on features extracted once per encoder and cached in fp16.

**Data.**

- Targets: the validation split only. For CholecSeg8k this is one fold, fold 1 (validation video18, video24).
  For DSAD and SAR-RARP50, the validation split used by the baselines.
- References: from train, always from other procedures than the target.
- N = 1 and 4, R = 5 draws, from the manifests of section 5.
- Test is never touched.

**Patch labels.** The ground-truth mask is brought to the patch grid by majority vote. Patches whose majority
class covers less than about 0.5 of the patch are left out of the separability metrics.

**Features.** L2-normalised, with and without debiasing. s scales with the number of channels. Metrics are
reported both on the patch grid and at pixel resolution after upsampling.

Each metric family matches one INSID3 stage:

- **A. Cross-image matching** (candidate localisation, aggregation):
  - AUROC of the cosine similarity between a class prototype (mean of the reference features in the mask) and
    target patches, one class against the rest, averaged over classes. No threshold involved.
  - kNN label transfer from reference patches to target patches, scored as mIoU. This is the proxy closest to the
    final result.
- **B. Within-image grouping** (clustering): oracle cluster mIoU. INSID3's agglomerative clustering is run over a
  grid of τ, each cluster gets its majority ground-truth class, and the number of clusters is reported too.
- **C. Positional bias** (debiasing):
  - R² of a regression of the features on the patch coordinates;
  - the change in metric A with and without debiasing.
- **D. Resolution ceiling:** mIoU of the ground truth brought down to the patch grid and back up to full
  resolution.

**Controls and statistics.**

- Lower bound: a randomly initialised ViT.
- High-norm outlier patches (artifact tokens), per encoder: relevant for the models without registers.
- Per-class breakdown, so that small and thin classes are not hidden by the mean.
- Bootstrap confidence intervals over procedures, not frames.
- **Proxy validation:** rank correlation between metrics A and B and the full INSID3 mIoU, on the validation set,
  across the encoders.

The same cached features serve the calibration of 10.2: the τ curve of metric B and the similarity distributions of
metric A narrow the grid that the full INSID3 search on validation then explores.

### 10.6 Open points

- ~~Input resolution~~ decided 2026-12-07: the paper's 1024 for every encoder (64 x 64 grid for ViT/16 and
  LemonFM stage 3), plus a sensitivity check at 336 for SurgeNetXL-DINOv3 on validation (trained at 336).
- ~~Data and weights~~ in place 2026-12-07: COCO-20i in `/work/tesi_cmininno/insid3_data/COCO2014/` (82,783 train
  and 40,504 val images, masks, splits `trn/` and `val/`); DINOv3 S/B in `/work/tesi_cmininno/pretrained/dinov3/`
  (symlinked in `INSID3/pretrain/`); SurgeNetXL-DINOv3 S/B/L and LemonFM in `/work/tesi_cmininno/pretrained/`.
  The INSID3 COCO loader reads only the `val` split: the calibration needs `trn`.

## 11. Encoder study on the surgical datasets (decided 2026-12-11)

The INSID3 campaign of sections 8-9 is repeated with the other encoders of 10.3. DINOv3-L is **not** rerun:
its runs (paper values, official hub model) are the DINOv3-L row of the study.

### 11.1 Decisions (user, 2026-12-11)

- **Hyperparameters:** the encoder's COCO-20i calibration (10.2), as the paper's Tab. 8 / App. C.2 tunes per
  backbone. No in-domain calibration.
- **Selection metric:** only the paper's metric. The few-shot mIoU of each class fold (`calibration.class_miou`,
  the official `AverageMeter`) and the cell with the best mean over the 3 folds. The paper does not state the
  selection rule of its k-fold procedure (App. B): this rule is ours. The pooled mIoU over the 80 classes that
  `calibration.select` writes in `selection.json` is not used; on grid ext it picks the same cell for all 8
  encoders. The DINOv3-S/B configs come from the corrected calibrations (2026-12-13, 10.2.1): s = 0.4 C.
- **Overlap (10.4):** SurgeNetXL results on CholecSeg8k and DSAD are reported as optimistic.
- **Methods:** INSID3 (bilinear and CRF) and the linear probe, with the probe recipe of 8.3 unchanged (L2 1e-4).
- **Runs:** test only, 7 encoders x (CholecSeg8k folds 0-3, DSAD, SAR-RARP50) = 42 runs, each with
  N = 1, 2, 4, 5, 8, 16 in one run: `manifest_dir=/work/tesi_cmininno/insid3/manifests_n5`, `n_list=[1,2,4,5,8,16]`.
  The references are those of the DINOv3-L main and n5 runs (the n5 manifests differ from the original ones only
  in `config.n_list`).

### 11.2 Implementation

- `configs/insid3/encoder/<name>.yaml`, one per encoder, written by `scripts/insid3/make_encoder_configs.py`
  from the encoder's grid-ext calibration (scores recomputed from the calibration chunks with the rule above):
  tau, `merge_threshold` (alpha), `s_frac`, `svd_components`, `image_size` 1024, `crf_size` 640,
  `optimistic_on`, and the provenance (`source`). `svd_components = round(s_frac x min(C, patches))`, as
  `Grid.ranks`. `dinov3_l.yaml` holds the paper values and serves only the equivalence check.
- `insid3_experiment.py encoder=<name>`: the `insid3` block is replaced by the encoder's config, and the model is
  built by `src/insid3/model_factory.build_model`: the official `INSID3` around `encoders.DenseHub`, with
  `mask_refiner='crf'` and `resize_to_orig_size=True` as the campaign. Without `encoder` nothing changes (same
  code path, same fingerprint). With it the fingerprint gets an `encoder` block (spec, weight size, config, code
  hashes of `model_factory.py` and `encoders.py`).
- Run directories `<dataset>_<split>_<eval>_<encoder>`; W&B tags `encoder_study`, `encoder_<name>` and
  `optimistic` where it applies; evaluation runs in the groups `insid3-<dataset>-<kind>-encoders`, apart from
  the DINOv3-L campaign. Evaluation needs `--manifest-dir /work/tesi_cmininno/insid3/manifests_n5`.

### 11.3 Checks before the campaign

- **Equivalence:** `encoder=dinov3_l` (paper values) on the first 8 DSAD test targets must reproduce the existing
  DSAD test run (official hub model, same code hashes, L40S) array for array: `scripts/insid3/checks/check_encoder_path.sh`
  (job 256760: failed, positional basis built in eval mode, see 10.2.1; job 258728 after the fix: 8/8 identical).
- **Smoke:** LemonFM s3 (ConvNeXt, stride 16) and SurgeNetXL-B (`svd_components` 0, no debiasing), 2 DSAD test
  targets each, probe included (jobs 256762, 256763).
- LemonFM s4: config written after its grid-ext calibration (job 253510).
