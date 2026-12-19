# INSID3 refactor plan (v2): no duplication, extensible and configurable, logic unchanged

## Context

The INSID3 work on `feature/insid3` (worktree `sss-insid3`, HEAD 32925ec) grew one experiment at a time:
campaign, N=5 amendment, COCO calibration, COCO val, encoder study, latency, analyses. The result is
logic copied between entry points, scripts and the external folder `../insid3_confronto/`. Adding an
encoder, a dataset or a protocol today means editing several files by hand. The user asked for a
refactor with no duplicated code, easy to extend and configure, and **no change to the logic**, so that
metrics can be recomputed and match what was already produced. The user then gave the go-ahead once all
results were in (60/60 run directories DONE and evaluated, no campaign job left), and work started.

## Status on 2026-12-19 (execution started, then paused by plan mode)

Done, in `sss-insid3-refactor` (commit 6b9cefa; `sss-insid3` not touched):
- `paths.py`, `bookkeeping.py`, `run_identity.py` written with their 12 tests (passing), plus `golden.sh`.
- Test baseline on the old code: **346 passed, 9 skipped, 0 failed** (Slurm array 271291, 6 shards).

Running: golden "before" jobs. DSAD 271257 and Cholec 271258 are running; SAR 271259, COCO 271260 and latency
271261 are queued. None has finished, so there is no golden reference yet.

Not done: **no existing module uses the new ones yet**. Phases 1 and 2 are half complete (the switch-over and
`env.sh` are missing); phases 3-11 have not started.

On approval, resume in this order:
1. Switch the runner, calibration, COCO val, evaluation and reference extraction to the phase 1-2 modules;
   add `env.sh`.
2. Phases 3-11 as below, one commit each. CPU tests do not wait for the golden jobs, but no phase counts as
   verified until its GPU outputs equal "before".
3. `sss-insid3` must not be edited until the five golden jobs end: they run its code.

Old-code values to pin in the phase 4-5 tests (number of evaluated frames; sha256 prefixes of the sorted frame
ids and of the N=5 manifest queries). Cholec is still to be computed: the command reached its time limit.

| Dataset | Classes | Metric size | Val frames | Test frames | Queries |
|---|---|---|---|---|---|
| DSAD | 8 | 384x480 | 202, `565cd5621c05a704` | 365, `6fc00dff83fc38b5` | `b492a64fcd64db64` |
| SAR | 10 | 384x672 | 2604, `24b2bf2e9269aedb` | 3252, `6e127bf6519223ad` | `baee4e29c2c1ae55` |

Duplication found (representative, not exhaustive):
- **INSID3 model built in 4 places:** `fast.build_official_model`, `encoder_model.build_encoder_model`,
  `calibration.build_model`, `benchmark_insid3.build_model`. Each changes INSID3 internals by hand (the CRF
  init in calibration); the latency copy builds study encoders without `official_basis_mode`.
- **Benchmark context (Hydra compose + split + classes + background + metric size) rebuilt in 8 places:**
  `insid3_experiment.benchmark_cfg`, `evaluate.benchmark`, `extract_references._benchmark_cfg`,
  `class_area_stats`, `analysis`, `metric_env_check`, `benchmark_insid3`, `pipeline_trace`,
  `feature_space_extract`, `check_fast_equivalence`.
- **Run name built twice** (`insid3_experiment.py:100`, `scripts/insid3/evaluate.py`).
- **Fingerprint/run-dir/resume boilerplate three times:** `insid3_experiment`, `insid3_calibrate`,
  `insid3_coco_eval`.
- **Episode loop and chunk saving twice:** `insid3_calibrate`, `insid3_coco_eval`. `check_official` and
  `check_official_crf` are near copies.
- **`parse_cell` / `CELL` regex 4 times** (`src/insid3/analysis.py`, `scripts/insid3/evaluate.py`,
  `supervised_comparison.py`, `confusion_summary.py`) and inline in the `insid3_confronto` scripts.
- **Run discovery by glob in 7+ scripts,** with different rules.
- **Two W&B id sanitizers** (`evaluation.wandb_run_id`, `evaluate.aggregated_run_id`); encoder tags built
  twice (`insid3_experiment.encoder_tags`, inline in `evaluate.log_wandb_aggregated`).
- **Valid-pixel mask (in range, minus excluded) written inline 6+ times;** `git_commit` written twice;
  `sha256` of a file written 4 times.
- **Hard-coded `/work/tesi_cmininno` and `/homes/cmininno`** in 16 repo files and almost every
  `insid3_confronto` script.
- **14 Slurm scripts repeat the same env block** (PY, PATH, CUBLAS, `REPO=/homes/cmininno/tesi/sss-insid3`
  hard-coded, account `tesi_cmininno`).
- **`insid3_confronto`:** `clustering_ceiling.py` exists 3 times (one per dataset, ~45 lines of difference);
  the table scripts repeat the same loaders.

**Latent bug, not a logic change of the method:** the report globs `*_test*` (`supervised_comparison`,
`confusion_summary`, `make_tables`, `budget_tables`) also match the encoder-study runs
(`dsad_official_test_dinov3_b`, ...). The tables already produced are clean (written before the encoder
evals existed); rerunning those scripts today would mix encoders.

## Decisions taken (the question dialog was dismissed, so these are the recommended defaults)

1. **Scope:** the repo, plus `insid3_confronto` brought into the repo in two stages: first the tables, then
   the diagnostic analyses (dataset as a parameter, the 3 copies of clustering_ceiling become one).
2. **Run selection:** one explicit `find_runs`, with the encoder chosen explicitly (default = official
   DINOv3-L, n5 runs merged into their main run). It reproduces the published tables byte for byte; the
   only difference from the current scripts is the glob bug above.
3. **Fingerprint:** file content hashes stay. After the refactor, new runs go into new directories; existing
   directories remain readable and can be evaluated again.
4. **Latency benchmark:** the study encoders keep their current positional basis in eval mode, through an
   explicit option of the factory (`basis: official | eval`) set in `configs/benchmark/latency_insid3.yaml`.
   The logic stays identical, and the option is visible instead of hidden in a copy.

## Hard constraints

- **Separate worktree.** Work happens in `/homes/cmininno/tesi/sss-insid3-refactor`, branch
  `refactor/insid3` from `feature/insid3`. `sss-insid3` stays untouched until the merge: it is the
  old-code reference, and the golden "before" jobs run from it.
- **Zero numerical change.** Arrays must be identical with `equal_nan`; JSON, CSV, MD and YAML outputs
  byte-identical. Any difference blocks the step.
- **Untouched:** the official INSID3 repository, and the on-disk formats (`fingerprint.json`, `layout.json`,
  target npz, `eval/`, calibration chunks and `selection.json`, COCO `fold*.npz` and `results.json`).
- **Untouched internals:** the algorithms in `fast.py` (`predict_small`, `_seed_and_aggregate`),
  `probe.py`, `compose.py`, `references.py` (manifest draws), `evaluation.evaluate_run` and the
  `analysis.py` statistics. They are only moved, given a new signature or called from a single place.
- **Slurm:** GPU comparisons on `gpu_L40S_45G` only; `--account=tesi_cmininno` (it works again since 12-18); job
  names like `insid3-golden-dsad-test`.
- **Commits:** no Co-Authored-By Claude. Notebooks are never committed with their outputs.

## Target architecture (each item has a single owner)

`src/insid3/` (new modules):
- **`paths.py`**: every location (INSID3 root, DINOv3 hub, weights, COCO, runs, manifests, calibration,
  coco_val, baselines, report output), each overridable by an env var. The default values are the current
  ones. Absorbs `fast.INSID3_ROOT`, `encoders.INSID3_ROOT/DINOV3_HUB/PRETRAINED`, `calibration.COCO_ROOT`.
- **`params.py`**:
  - `Insid3Params(image_size, svd_components, tau, merge_threshold, crf_size, s_frac|None)`.
  - `load_experiment_config(cli_args) -> DictConfig`: a single OmegaConf merge of base + encoder preset +
    CLI. It replaces the hand-copied keys at `insid3_experiment.py:45-49`.
  - `svd_components(...)` / `basis_columns(...)`: one implementation, today repeated in `encoder_model`,
    `Grid.ranks`, `benchmark_insid3`, `insid3_coco_eval.full_basis_cols`.
- **`encoders.py`** (extended, logic identical):
  - A registry of families: `FAMILIES = {"dinov3": ..., "surgenetxl": ..., "lemonfm": ...}`, each family
    with `build(spec) -> nn.Module` and `features(net, x)`.
  - Adding an encoder = one `EncoderSpec` entry + one `configs/insid3/encoder/<name>.yaml` (written by
    `make_encoder_configs.py`).
  - The official DINOv3-L is the `official` family (hub build of `models.build_insid3`), used when
    `encoder=null`.
- **`model_factory.py`**: `build_insid3(encoder, params, *, refiner, crf_size, resize_to_orig_size,
  full_basis, basis, seed) -> INSID3`. The only place that builds the model:
  - `encoder=None` → official hub path, exactly `fast.build_official_model`;
  - encoder → `DenseHub` + `official_basis_mode` (`basis="official"`) or without it (`basis="eval"`,
    latency);
  - `full_basis=True` → the calibration path;
  - the CRF is attached by one helper.
  Seed order preserved: the calibration seeds 0 inside the factory, the campaign seeds in `main`.
- **`context.py`**:
  - `benchmark_cfg(dataset)`: one Hydra compose.
  - `BenchmarkContext.load(dataset, split)` → dataset, class_names, excluded, background, metric_size,
    split_kwargs, `evaluated_indices(eval_split)`, `frame_index()`, `load_sample(frame_id)` (public
    wrapper of `src.datasets.validation._load_raw_sample`).
  - `load_manifest(dir, dataset, split, split_kwargs)`, with the split check now in one place.
- **`masks.py`**: `valid_mask(gt, num_classes, excluded)` and `binary_counts`. Same operations as the
  inline loops, called from the runner, the evaluation and the analyses.
- **`protocols.py`**: protocol registry `{"per_class": PerClass, "frame_budget": FrameBudget}`, each with
  `queries(manifest, cell, class_ids)`, `probe_jobs(...)`, `references(...)`, `probe_predict(...)`. The
  bodies are moved from the `if/elif` branches of `runner.cell_queries`, `Runner.probe_jobs`,
  `Runner.process_target` and `evaluate._reference_table`. A new protocol = one class.
- **`run_identity.py`**: the one owner of identity and resume.
  - `run_name(cfg)`, `build_fingerprint(...)`, `run_dir(...)`, `NOT_IN_FINGERPRINT`, `CODE_FILES` (in one
    place, including the new modules that determine results), `sanitize_id(...)` (one sanitizer).
  - `RunDirectory` (prepare, check fingerprint, write DONE), used by the runner, calibration and COCO val.
- **`bookkeeping.py`**: `sha256_file`, `git_commit`, `fingerprint_id`, `atomic_*`, `StopFlag`,
  exit codes. All moved out of `runner.py`.
- **`episodes.py`**: the shared COCO-20i episode loop.
  - `load_image_and_mask`, `run_chunked(episodes, fn, run_dir, chunk, stop)`, `check_official(...,
    refiner)`: one function instead of the two near copies.
  - Used by `insid3_calibrate` and `insid3_coco_eval`; `Grid` / `GRIDS` / `select` stay in `calibration.py`.
- **`results.py`**:
  - `parse_cell`; `RunRecord` + `find_runs(dataset, split, eval_split, encoder=..., tag, merge_extra=("n5",))`,
    which reads `fingerprint.json` and never the folder name.
  - `load_eval(record)` (from `evaluate.load_results`) and `load_split` (from `scripts/insid3/analysis.py`).
- **`wandb_run.py` / `wandb_eval.py`**: monitoring of the runner, and the aggregated W&B logging of the
  evaluation. Moved out of `insid3_experiment.py` and out of `scripts/insid3/evaluate.py` (411 lines).
  Encoder tags in one function.

Configuration (`configs/insid3/`):
- `experiment.yaml` (base, unchanged values) + `encoder/<name>.yaml` (presets, unchanged values) +
  `datasets.yaml` (new). `datasets.yaml` holds the per-dataset data that is copied today: expected splits
  (`EXPECTED` in analysis), display name, baseline folders and labels, units (folds/seeds). It replaces the
  `DATASETS` dicts of `supervised_comparison`, `confusion_summary`, `make_tables`, `confronto_per_classe`
  and `tabelle_tutti_n`.
- `references.yaml`, `latency_insid3.yaml` stay. Latency gets `encoder_basis: eval` (decision 4).

Thin entry points (config → context → identity → factory → loop):
- `insid3_experiment.py`, `insid3_calibrate.py`, `insid3_coco_eval.py`, `benchmark_insid3.py`,
  `scripts/insid3/evaluate.py`.
- No entry point imports another entry point (today `insid3_coco_eval` → `insid3_calibrate`,
  `benchmark_insid3` → `insid3_experiment`).

Scripts:
- `scripts/insid3/slurm/env.sh`, sourced by every `.sh`. It holds PY, PATH, `unset VIRTUAL_ENV`, CUBLAS, and
  REPO derived from the location of `env.sh` itself. Slurm copies the job script to spool, so each script
  finds its original path with `scontrol show job $SLURM_JOB_ID` (fallback `$0`); to be checked with the
  smoke job. This way a job always runs the code of the worktree it was submitted from.
  - The `.sh` files keep only the `#SBATCH` lines (with `--account=tesi_cmininno`) and the command.
  - The resume/resubmit block, identical today in `run_experiment.sh`, `calibrate.sh` and `coco_eval.sh`,
    becomes one function in `env.sh`. `run_experiment.sh` keeps its path.
- `scripts/insid3/checks/`: one-off checks (equivalence, basis, CRF, resume). Moved, none deleted.
- `scripts/insid3/reports/`: the `insid3_confronto` tables (stage 1) and diagnostics (stage 2), in English,
  with dataset as an argument; outputs still go to `insid3_confronto/` (`paths.REPORTS_OUT`).
- `notebooks/builders/`: `build_*_notebook.py`.

## Phases (each one: tests first, then the change, then the golden checks; one commit per phase)

0. **Golden on the current code** (worktree created, `sss-insid3` used read-only), under
   `/work/tesi_cmininno/insid3/refactor_golden/before/` (check the quota first):
   - G1 runner with `limit_targets=8` on DSAD test (default, `surgenetxl_s`, `lemonfm_s4`), Cholec fold0
     test, SAR test;
   - G2 calibration with `limit=100` (`dinov3_l`, `surgenetxl_s`, `lemonfm_s4`);
   - G3 COCO val with `folds=[0] episodes=100` (`dinov3_l`, `surgenetxl_s`);
   - G4 the `eval/` already on disk of complete runs (DSAD default, Cholec fold0 n5, SAR n5);
   - G5 the report files already published (`insid3_confronto/*.md|csv`, `/work/.../analysis/`,
     `comparison/`, `confusion/`), not regenerated with the old scripts because their globs would now mix
     encoders; plus the 8 committed encoder YAMLs;
   - G6 a 3-frame latency check against the runner (`check_frames`).
   Baseline: list of tests passing today (`pytest -m "not gpu"`).
1. **`paths.py` + Slurm `env.sh`.**
   Tests: `test_paths_defaults_equal_current_literals`, `test_env_override`,
   `test_slurm_scripts_source_env_and_no_fixed_repo`.
2. **`bookkeeping.py` + `run_identity.py`.** `RunDirectory` used by runner, calibrate and coco_eval.
   Tests:
   - `test_fingerprint_id_pinned` (value computed on the old code);
   - `test_run_name_reproduces_existing_dirs` (every `fingerprint.json` under `runs/` gives its folder name);
   - `test_resume_with_other_fingerprint_refuses`; `test_sanitize_id_matches_both_old_functions`.
3. **`encoders.py` registry + `model_factory.py` + `params.py`.** The 4 builders are removed.
   Tests on fake encoders (CPU):
   - `test_dinov3_basis_built_in_train_mode`, `test_eval_basis_option`, `test_full_basis_when_calibrating`;
   - `test_crf_attached_refiner_bilinear`, `test_seed_order`, `test_svd_components_single_impl` (same values
     as `Grid.ranks` and the 8 YAMLs).
   GPU: `checks/check_fast_equivalence` and `check_encoder_path` give 8/8 identical.
   `make_encoder_configs.py` → `diff` empty against `configs/insid3/encoder/`.
4. **`context.py` + `masks.py`.** The 8+ copies are replaced.
   Tests: `test_context_matches_old_experiment` (DSAD, SAR, Cholec fold0-3: classes, excluded, background,
   metric_size, split_kwargs, first/last evaluated indices pinned); `test_valid_mask_equals_inline_loop`.
5. **`protocols.py`.** Runner and evaluate W&B use the registry. Tests: the existing runner tests, plus
   `test_protocol_registry_equals_old_cell_queries` on the real manifests (every cell, every class, same
   references).
6. **`episodes.py`.** Calibrate and coco_eval share the loop; `check_official` is a single function.
   Test: `test_run_chunked_resume_and_stop`; G2/G3 identical.
7. **Thin entry points + `wandb_run` / `wandb_eval`.** Tests: `test_wandb_ids_and_tags_pinned` (runner,
   aggregated, encoder tags, optimistic); `test_no_entry_point_imports_entry_point` (ast).
8. **`results.py` + `datasets.yaml` + report stage 1** (`analysis.py`, `supervised_comparison`,
   `confusion_summary`, and the `insid3_confronto` table scripts, including the all-encoder tables added on
   12-19 → `scripts/insid3/reports/`).
   Tests: `test_parse_cell`; `test_find_runs_default_excludes_encoder_runs`;
   `test_find_runs_merges_n5`; `test_find_runs_duplicate_raises`. Outputs equal to G5.
9. **Report stage 2:** the `insid3_confronto` diagnostics (clustering_ceiling ×3 → one script with
   `--dataset/--fold`, ideal_clusters, resolution_ceiling, draw_variability, report_visivo, figura_pipeline,
   ...) on top of context, factory, results and masks. For each one, the regenerated output (csv/md) must
   equal the one in `insid3_confronto/`. Analyses whose output is not reproducible on disk are reported to
   the user before they are moved.
10. **Guard against duplication:** `test/test_insid3_structure.py` fails if:
    - `initialize_config_dir` appears outside `context.py`;
    - `/work/tesi_cmininno` or `/homes/cmininno` appears outside `paths.py` and `configs/`;
    - `INSID3(` or `build_insid3(` is called outside `model_factory.py`;
    - `parse_cell` or `split("/")` on cells appears outside `results.py`;
    - an entry point imports another one.
11. **Docs and merge:**
    - `docs/insid3/README.md`: how to add an encoder, dataset or protocol; entry points; outputs. Paths
      updated in the design doc (content unchanged) and a note in section 9.2 (new fingerprint after the
      refactor).
    - Final golden G1-G6 `after/` compared with `before/`; re-eval of the 3 G4 runs into a copy (never over
      the originals) → `results.json` byte-identical.
    - Merge `refactor/insid3` → `feature/insid3`, no push. `sss-insid3` has uncommitted changes that are
      not part of this work (3 notebooks, the account line of `run_experiment.sh`) and an untracked
      `docs/superpowers/`: ask the user what to do with them before merging. Merging into
      main is a separate plan: feature/insid3 does not contain main's pipeline refactor
      (`src/engine/run_identity.py`), and this plan does not depend on it.

## Critical files

- **Modified:** `src/insid3/{runner,fast,encoders,encoder_model,calibration,analysis}.py`,
  `insid3_experiment.py`, `insid3_calibrate.py`, `insid3_coco_eval.py`, `benchmark_insid3.py`,
  `src/benchmark/insid3_latency.py`, `scripts/insid3/{evaluate,analysis,supervised_comparison,confusion_summary,extract_references,make_encoder_configs,pipeline_trace,feature_space_extract}.py`,
  `scripts/insid3/*.sh`, `configs/insid3/*`.
- **New:** `src/insid3/{paths,params,model_factory,context,masks,protocols,run_identity,bookkeeping,episodes,results,wandb_run,wandb_eval}.py`,
  `configs/insid3/datasets.yaml`, `scripts/insid3/slurm/env.sh`, `test/test_insid3_*` (one file per new
  module + structure).
- **Reused as they are:** `scripts/insid3/compare_runs.py` (array-by-array comparison of run dirs),
  `checks/check_fast_equivalence.py` / `check_encoder_path.py` (against `predict_mask`),
  `scripts/insid3/analysis.check_against_results` (statistics vs `results.json`),
  `src/utils/wandb_logging.WandbLogger`.

## Verification

1. Full test suite as a Slurm CPU array of 6 parallel shards: the 346 baseline tests still pass (except the
   test of the removed dead code), plus the new tests, including `test_insid3_structure.py`.
2. GPU L40S via `scripts/insid3/checks/golden.sh <repo>`:
   - `compare_runs.py before/runs/X after/runs/X` exits 0 for the 5 G1 runs (only the fingerprint id
     changes);
   - calibration chunks, COCO folds and `selection.json` identical;
   - latency check against the runner identical.
3. Re-eval with `evaluate.py --no-wandb` of the 3 G4 runs into a copy: `results.json` byte-identical,
   parquet files `DataFrame.equals`.
4. Regenerated reports byte-identical to G5 and to the published tables in `insid3_confronto/`; the
   `make_encoder_configs.py` diff is empty.
5. Smoke `sbatch run_experiment.sh` from the refactor worktree (`limit_targets=2 stop_after=1`): the log
   shows REPO = the refactor worktree, and the resubmit uses the same path.
6. Extensibility check (not committed): add a fake encoder (spec + yaml) and a fake dataset in
   `datasets.yaml` in a test, and verify that runner, evaluate and reports accept them with no other
   change.
