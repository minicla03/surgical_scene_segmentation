"""End-to-end latency of INSID3 (and of the linear-probe control), batch 1, as used online.

Deployment model: the references of one cell (protocol, draw, N) are fixed, so they are encoded once
before the timed loop (debiased features, masks downsampled to the feature grid, fitted probes).
That setup cost is reported apart. For every incoming frame the timed pipeline is the fast path
(``src/insid3/fast.py``, exactly equivalent to the official ``predict_mask``) restricted to one cell:

    pre      RGB uint8 frame [H0, W0, 3] in RAM -> PIL -> official transform (resize to S x S,
             ToTensor, ImageNet normalisation, on the CPU, as in the accuracy runs) -> GPU
    encode   DINOv3 forward (bf16 autocast, official), L2 normalisation, positional debiasing
    cluster  agglomerative clustering of the target patches (official, sklearn on the CPU) and
             cluster prototypes
    match    nearest-neighbour maps to every reference of the cell (computed once per reference,
             shared by the classes), then the per-class prediction (``predict_small``)
    refine   per-class upsampling to the native size: bilinear or CRF (official ``_finalize_mask``)
    compose  multi-class composition by score + argmax (design doc 8.2) -> uint8 label map on the CPU

Linear probe rows: pre, encode (no debiasing needed), match = probe logits upsampled to the native
size (+ sigmoid for the per-class binary probes), compose = argmax / composition -> CPU.

Timing: unlike the convolutional baselines, part of the pipeline runs on the CPU (clustering) and
the official code synchronises with the GPU many times (``.item()``), so the per-stage split uses
``time.perf_counter`` with ``torch.cuda.synchronize()`` at every stage boundary instead of CUDA
events. The end-to-end latency is the sum of the stages, i.e. first to last synchronisation, as in
the baseline benchmark.

The label map of every pipeline is checked against ``Runner.process_target`` (the code that produces
the accuracy numbers) on a few frames before timing: ``check_against_runner``.
"""
from __future__ import annotations

import time
from typing import Callable, Sequence

import numpy as np
import torch
from PIL import Image

from src.insid3.compose import compose_insid3, empty_map
from src.insid3.encoders import ENCODERS
from src.insid3.protocols import METHODS, PROBE, Cell, protocol

STAGES = ("pre", "encode", "cluster", "match", "refine", "compose")


class StageTimer:
    """Wall-clock time of consecutive stages, synchronising the GPU at every boundary."""

    def __init__(self, cuda: bool) -> None:
        self.cuda = cuda
        self.times: dict[str, float] = {}
        self._t = None

    def _sync(self) -> None:
        if self.cuda:
            torch.cuda.synchronize()

    def start(self) -> None:
        self.times = {}
        self._sync()
        self._t = time.perf_counter()

    def mark(self, stage: str) -> None:
        self._sync()
        now = time.perf_counter()
        self.times[stage] = self.times.get(stage, 0.0) + (now - self._t) * 1000.0
        self._t = now


class NullTimer:
    def start(self) -> None:
        pass

    def mark(self, stage: str) -> None:
        pass


class Insid3CellPipeline:
    """One frame -> uint8 label map at native size, for one cell and one method.

    ``runner`` is a ``src.insid3.runner.Runner`` whose references are already encoded
    (``encode_references``) and, for the probe, whose probes are fitted (``fit_probes``).
    ``method`` is one of ``protocols.METHODS``: insid3_bilinear, insid3_crf, probe.
    """

    def __init__(self, runner, cell: Cell, method: str) -> None:
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}, got {method}")
        self.runner = runner
        self.fast = runner.fast
        self.cell = cell
        self.method = method
        self.background = runner.background
        self.protocol = protocol(cell.protocol)
        self.queries = runner.queries[cell]                      # {class: reference ids}
        if method == PROBE:
            self.refiner = None
            self.probes = self.protocol.cell_probes(runner.probes, cell, self.queries)
        else:
            self.refiner = method.removeprefix("insid3_")
            # reference-side state of the cell, fixed in deployment: built once, not timed
            self.ref_ids = sorted({f for refs in self.queries.values() for f in refs})
            self.ref_index = {f: runner.ref_pos[f] for f in self.ref_ids}
            self.class_refs = {cls: (runner.ref_deb[[runner.ref_pos[f] for f in refs]],
                                     [runner.small_mask(f, cls) for f in refs], refs)
                               for cls, refs in self.queries.items()}

    @property
    def num_references(self) -> int:
        return len(self.protocol.reference_frames(self.runner.manifest, self.cell, self.queries))

    # ------------------------------------------------------------------ stages
    @torch.no_grad()
    def __call__(self, frame: np.ndarray, timer=None) -> tuple[np.ndarray, dict]:
        """Returns the label map and per-frame info (number of clusters)."""
        timer = timer or NullTimer()
        fast = self.fast
        timer.start()
        image, orig = fast.load_image(Image.fromarray(frame))
        native = tuple(orig)
        timer.mark("pre")
        if self.method == PROBE:
            return self._probe(image, native, timer)

        feat, feat_deb = fast.encode_target(image)
        timer.mark("encode")
        state = fast.cluster_target(image, orig, feat, feat_deb)
        timer.mark("cluster")
        nn = {f: fast.nn_index(self.runner.ref_deb[i], state) for f, i in self.ref_index.items()}
        preds = {cls: fast.predict_small(state, deb, small, [nn[f] for f in refs])
                 for cls, (deb, small, refs) in self.class_refs.items()}
        timer.mark("match")
        masks = {cls: fast.finalize(p.mask, state, self.refiner).reshape(native).bool() for cls, p in preds.items()}
        timer.mark("refine")
        if masks:
            cmap = compose_insid3(masks, {cls: p.pixel_score for cls, p in preds.items()}, self.background)
        else:
            cmap = empty_map(native, self.background, fast.model.device)
        out = cmap.to(torch.uint8).cpu().numpy()
        timer.mark("compose")
        return out, {"num_clusters": state.num_clusters}

    def _probe(self, image, native, timer) -> tuple[np.ndarray, dict]:
        feat, _ = self.fast.encode_target(image, debias=False)
        timer.mark("encode")
        scores = self.protocol.probe_scores(self.probes, feat, native)
        timer.mark("match")
        cmap = self.protocol.probe_compose(self.probes, scores, self.background, native, self.fast.model.device)
        out = cmap.to(torch.uint8).cpu().numpy()
        timer.mark("compose")
        return out, {"num_clusters": None}


# =========================================================================== benchmark
def run_latency(pipeline: Callable, frames: Sequence[np.ndarray], n_warmup: int, n_iters: int,
                cuda: bool = True) -> dict:
    """Warm-up, then ``n_iters`` timed frames (cycled). Per-frame stage times in ms."""
    if n_iters <= 0:
        raise ValueError("n_iters must be > 0")
    if not frames:
        raise ValueError("at least one frame is required")
    for i in range(n_warmup):
        pipeline(frames[i % len(frames)])
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    timer = StageTimer(cuda)
    stages = {s: [] for s in STAGES}
    total, clusters, frame_idx = [], [], []
    for i in range(n_iters):
        j = i % len(frames)
        _, info = pipeline(frames[j], timer)
        for s in STAGES:
            stages[s].append(timer.times.get(s, 0.0))
        total.append(sum(timer.times.values()))
        clusters.append(info.get("num_clusters"))
        frame_idx.append(j)
    peak = torch.cuda.max_memory_allocated() / 2**20 if cuda else float("nan")
    return {"total": total, **stages, "num_clusters": clusters, "frame": frame_idx, "peak_memory_mb": float(peak)}


def check_against_runner(runner, pipelines: dict[tuple[Cell, str], Insid3CellPipeline], frames_idx: Sequence[int],
                         frames: Sequence[np.ndarray]) -> dict[str, float]:
    """Fraction of identical pixels between every pipeline and ``Runner.process_target`` (the accuracy code).

    CholecSeg8k is evaluated at native resolution (runner ``metric_size`` None), so the runner's
    ``maps`` are the native class maps. Returns {pipeline key: minimum fraction over the frames}.
    """
    if runner.metric_size is not None:
        raise NotImplementedError("check needs a dataset evaluated at native resolution")
    cell_pos = {c: i for i, c in enumerate(runner.cells)}
    out: dict[str, float] = {}
    for index, frame in zip(frames_idx, frames):
        ref = runner.process_target(index)["maps"]
        for (cell, method), pipe in pipelines.items():
            mine, _ = pipe(frame)
            theirs = ref[cell_pos[cell], METHODS.index(method)]
            if mine.shape != theirs.shape:
                raise AssertionError(f"{cell.key()}/{method}: shape {mine.shape} != runner {theirs.shape}")
            key = f"{cell.key()}/{method}"
            out[key] = min(out.get(key, 1.0), float((mine == theirs).mean()))
    return out


def summarize_stages(raw: dict) -> dict[str, float]:
    out = {}
    for s in STAGES:
        v = np.asarray(raw[s], dtype=np.float64)
        out[f"{s}_median_ms"] = float(np.median(v))
        out[f"{s}_p95_ms"] = float(np.percentile(v, 95))
    clusters = [k for k in raw["num_clusters"] if k is not None]
    if clusters:
        out["clusters_median"] = float(np.median(clusters))
        out["clusters_max"] = int(max(clusters))
    return out


def baseline_split(raw: dict) -> dict[str, list[float]]:
    """pre / forward / post series in the baseline benchmark's sense: forward = encoder, post = the rest."""
    post_stages = [s for s in STAGES if s not in ("pre", "encode")]
    post = [sum(vals) for vals in zip(*(raw[s] for s in post_stages))]
    return {"total": raw["total"], "pre": raw["pre"], "forward": raw["encode"], "post": post}


def select_frames(target_ids: Sequence[str], n: int) -> list[int]:
    """n positions spread evenly over the sorted target ids (deterministic, model-independent)."""
    if n >= len(target_ids):
        return list(range(len(target_ids)))
    return sorted({int(round(x)) for x in np.linspace(0, len(target_ids) - 1, n)})


def label(cell: Cell, method: str, encoder: str | None = None) -> str:
    """Row label; ``encoder`` None = the official DINOv3-L build (labels of job 251840)."""
    enc = ENCODERS[encoder or "dinov3_l"].label + (" (study build)" if encoder == "dinov3_l" else "")
    proto = protocol(cell.protocol).label
    if method == PROBE:
        return f"Linear probe {enc} {proto} (N={cell.n})"
    refiner = method.removeprefix("insid3_")
    return f"INSID3 {enc} {proto} N={cell.n} {refiner}"


def model_key(cell: Cell, method: str, encoder: str | None = None) -> str:
    key = f"{method}_{cell.protocol}_n{cell.n}_d{cell.draw}"
    return key if encoder is None else f"{encoder}_{key}"
