# FoRIS on the INSID3 benchmark: design

FoRIS (arXiv 2609.03384, code github.com/Xi-Mu-Yu/FoRIS, commit 1aa02a1) is a training-free in-context segmentation
method on frozen DINOv3-L, evaluated by its authors with the protocol of INSID3. Question: does it improve on INSID3 on
surgical frames, and does the answer depend on how the references are chosen?

## Decisions (2026-12-28, before any result)

- **Dataset:** CholecSeg8k, test frames of the 4 folds; since 2026-12-29 also DSAD and SAR-RARP50 (official test), with the
  same configuration, decided after the CholecSeg8k results. Encoder DINOv3-L.
- **Method:** the official code and all its default parameters, nothing calibrated: images at 1024, encoder in fp32,
  tau 0.6, 500 SVD components, debiasing threshold 0.80, CRF at 1024 (INSID3: bf16 encoder and CRF at 640).
- **References:** the lists INSID3 used, N = 1, 5, 16.
  - `frame_budget` protocol only (`per_class` dropped to halve the cost, before any result);
  - random: 5 lists, N frames in all;
  - INCISE: 1 list per test video, chosen with DINOv3-L features. N frames *per test video*, so its budget is not the
    one of the random lists.
- **Main comparison:** FoRIS against INSID3, both with CRF, metric of the papers (IoU per class over the frames that
  contain it, mean over classes, lists and folds), at every N, on the same lists.
- **Absent classes:** FoRIS min-max normalises its response in every image and thresholds it at 0.5, so it always
  predicts something, also when the class is not there. The code is not changed for this. The metric of the papers does not
  see it, so three complementary measures are reported for both methods: mIoU over all the frames, how often something is
  predicted for an absent class, and on which part of the image. The extremes of the response are saved with every run.

## Implementation

`src/foris/fast.py` calls the official `predict` for every query. The repository is a clone next to this one
(`FORIS_ROOT`), not modified; only the location of the DINOv3 code and weights is ours (`src/foris/model.py`).
Two pure functions return a stored result when their input has already been seen: the encoder and the agglomerative
clustering. One clustering input is equal only up to rounding: Part 4 clusters the target after the gate of Part 2, a
positive number per patch that the following L2 normalisation cancels (so that gate has no effect in the official code).

| File | |
|---|---|
| `foris_experiment.py`, `configs/foris/experiment.yaml` | one test video per run, resumable |
| `src/foris/runner.py` | the INSID3 runner with FoRIS inside: same cells, frames, evaluated pixels and file format |
| `src/foris/manifests.py`, `scripts/foris/make_manifests.py` | the reference lists of the INSID3 runs in one manifest per video |
| `scripts/foris/check_equivalence.py` | against the untouched official `segment` on real frames |
| `scripts/foris/replicate.py` | ISIC and Chest X-ray numbers of the paper with the official `inference.py` |
| `scripts/foris/run_experiment.sh` | the job |
| `scripts/foris/evaluate.py` | tables, in `insid3_confronto/foris/` |

The composed class maps use the rule of INSID3 (highest response among the classes that claim a pixel). For FoRIS it is
our post-processing with a limit: the responses of two classes may come from different feature spaces, since the
debiasing is decided query by query. The main comparison does not use these maps.
