# INSID3 code: where things are and how to extend it

Design, decisions and results: [insid3_reference_extraction_design.md](../insid3_reference_extraction_design.md).
Every decision has one owner; `test/test_insid3_structure.py` fails if a copy appears.

## Entry points

| Command | What it does | Configuration |
|---|---|---|
| `insid3_experiment.py` | INSID3 and linear probe on every cell (protocol, draw, N) of a split | `configs/insid3/experiment.yaml`, `encoder/<name>.yaml` |
| `insid3_calibrate.py` | Hyperparameters of an encoder on COCO-20i train | `calibration.yaml` |
| `insid3_coco_eval.py` | COCO-20i validation benchmark | `coco_val.yaml` |
| `benchmark_insid3.py` | Latency | `configs/benchmark/latency_insid3.yaml` |
| `scripts/insid3/extract_references.py` | Reference draws (manifests) | `references.yaml` |
| `scripts/insid3/evaluate.py RUN_DIR` | Metrics of a run, W&B | |
| `scripts/insid3/reports/*.py` | Tables and figures from saved evaluations (`--out` to write elsewhere) | `datasets.yaml` |
| `scripts/insid3/diagnostics/*.py` | Ceilings, ideal clusters, dependence on the draws | `datasets.yaml` |

Every key can be overridden on the command line (`python insid3_experiment.py dataset=dsad split=official encoder=dinov3_b`).
Jobs: the `.sh` file next to each tool; `scripts/insid3/slurm/gpu.sh SCRIPT.py ARGS` runs any script on the GPU model of
the runs (L40S: the output of INSID3 depends on it). A job runs the code of the worktree it was submitted from.

## Modules (`src/insid3/`)

| Module | Owns |
|---|---|
| `paths` | every location; each can be changed with an environment variable |
| `params` | INSID3 parameters, configuration files, ranks of the positional basis |
| `encoders`, `model_factory` | encoder registry; the only place that builds the INSID3 model |
| `context` | benchmark configuration of a dataset: classes, split, metric grid, frames |
| `protocols` | cells, and what `per_class` and `frame_budget` mean for references and probe |
| `masks` | evaluated pixels, resize to the metric grid, TP / FP / FN |
| `fast`, `probe`, `compose` | INSID3 with shared work between cells, linear probe, multi-class composition |
| `runner`, `run_identity`, `bookkeeping` | the experiment loop, fingerprints and run directories, resume |
| `episodes`, `calibration`, `coco_benchmark` | COCO-20i episodes |
| `evaluation`, `analysis` | metrics of a run, pre-registered statistics |
| `results`, `tables` | which runs belong to a question, numbers and layout shared by the reports |
| `replay` | the model, classes and references of a finished run, for traces and diagnostics |
| `wandb_run`, `wandb_eval` | W&B logging of a run and of its evaluation |

## How to add

- **An encoder**: one `EncoderSpec` in `encoders.py` (and one `FAMILIES` entry if the architecture is new), calibration
  with `scripts/insid3/calibrate.sh`, its preset with `scripts/insid3/make_encoder_configs.py`. Then `encoder=<name>`
  works everywhere and it gets a row in the encoder tables.
- **A dataset**: its benchmark configuration (`configs/dataset/baseline/<name>.yaml` and the training one), its frame ids
  in `references.frame_identity`, the manifests, one entry in `configs/insid3/datasets.yaml` for the reports.
- **A reference protocol**: one class in `protocols.py` with `@register("<name>")`; runner, evaluation and W&B use it.
- **A different setting of INSID3**: `insid3.tau=0.7 tag=tau07`. The tag keeps the run apart; the reports read only the
  main runs and the `n5` ones (`find_runs(tags=...)` for the others).

## Run directories

`runs/<dataset>_<split>_<eval_split>[_<encoder>][_<tag>]/<fingerprint>/`: `fingerprint.json` (configuration, code and
weight hashes, GPU model), `layout.json`, `targets/`, `probes/`, `DONE`, `eval/`. Reports choose runs by the fingerprint
content, never by folder name, and stop if two evaluated runs answer the same question.

Numbers do not depend on the environment, except the last digit of the SD in `confronto_per_classe.csv`; pictures do
(matplotlib version). The published ones come from `tesi_venv`, those of `analysis.py` and the per-class tables from the
INSID3 environment.

## Changing the code without changing the results

`scripts/insid3/checks/golden.sh REPO OUT PART` on the old and the new code, then `checks/compare_golden.py BEFORE AFTER`.
Also: `check_fast_equivalence.sh` (against the official `predict_mask`), `check_encoder_path.sh`, `test_resume.sh`.
Tests: `pytest test/test_insid3_*.py` in the INSID3 environment.

Scripts of `insid3_confronto/` that were not moved here (slides, one-off figures, text of the W&B report) were written
against commit 32925ec.
