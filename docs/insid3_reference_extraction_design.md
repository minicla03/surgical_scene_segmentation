# INSID3 reference-frame extraction: design

Status: **draft for approval** (2026-12-04). No code written yet.
Scope: only the *data preparation* step (choosing and saving reference frames). Running INSID3 and its evaluation are
a separate design, see "Out of scope".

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
- N list configurable, default `[1, 2, 4, 8, 16]` (the user asked to consider exponential growth; 1..5 is the
  alternative). R draws configurable, default 5, seeds `base_seed + r`.
- For each (split, class, draw) the script produces **one ordered sequence of length max(N)**; the N-shot set is its
  first N elements. This guarantees nesting and makes adding or removing N values free.
- Increasing R later must not change draws already made (seed per draw, independent of R).

### 5.2 Eligibility and video diversity
- Pool of a split = frames of the train videos, **excluding the inner-validation videos** where they exist (my call:
  these are the frames the trained models actually trained on; to be confirmed against how the benchmark builds train).
- A frame is eligible for class c if the class mask covers at least `min_area` of the frame (default: about 0.1% of
  the frame, roughly 4 patches of the 64x64 token grid INSID3 uses at 1024 px; my call, to be checked on the class
  area distributions, because INSID3 silently drops a reference whose downsampled mask is empty).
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
