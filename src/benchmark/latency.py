"""End-to-end inference latency of a segmentation model, batch 1.

What is timed, for every frame (``InferencePipeline``):

    pre      RGB uint8 frame [H0, W0, 3] already in RAM (decoding excluded)
             -> host-to-device copy -> float -> resize to the benchmark resolution
                (preprocessing.image.interpolation: bilinear or bicubic, as in training)
             -> edge padding to a multiple of ``pad_divisor`` (if enabled)
             -> x / 255 -> (x - mean) / std (pretrained models only)
             Same operations, order and parameters as ``TransformFactory.build_test_transform``
             (checked by test/test_benchmark_latency.py), executed on the GPU.
    forward  the network. For Mask2Former only the HF model (query logits).
    post     Mask2Former: query -> semantic scores (softmax x sigmoid, einsum, upsampling);
             all models: crop of the padding -> argmax -> label map [H, W]
             -> nearest upsampling to the native frame size (optional) -> uint8 -> CPU.

The end-to-end latency is measured on the host with ``time.perf_counter`` between two
``torch.cuda.synchronize()``; the pre/forward/post split comes from CUDA events and is only
indicative (it does not include host-side Python overhead between the stages).
"""
from __future__ import annotations

import time
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F


# =========================================================
# STATISTICS
# =========================================================

def summarize_latencies(times_ms: Sequence[float]) -> dict[str, float]:
    """Median / 95th percentile (and a few extras) of a list of latencies in milliseconds.

    FPS are computed as 1000 / latency (not as the mean of per-frame FPS)."""
    t = np.asarray(times_ms, dtype=np.float64)
    if t.size == 0:
        raise ValueError("No latencies to summarize.")
    median = float(np.median(t))
    p95 = float(np.percentile(t, 95))
    return {
        "n": int(t.size),
        "median_ms": median,
        "p95_ms": p95,
        "mean_ms": float(t.mean()),
        "std_ms": float(t.std(ddof=1)) if t.size > 1 else 0.0,
        "min_ms": float(t.min()),
        "max_ms": float(t.max()),
        "fps_median": 1000.0 / median,
        "fps_p95": 1000.0 / p95,
    }


# =========================================================
# PIPELINE
# =========================================================

def _symmetric_pad(size: int, divisor: int) -> tuple[int, int]:
    """(before, after) padding of MONAI SpatialPad (method='symmetric') up to a multiple of divisor."""
    target = ((size + divisor - 1) // divisor) * divisor
    total = target - size
    return total // 2, total - total // 2


class InferencePipeline:
    """pre-processing -> model -> post-processing for one RGB frame (batch 1)."""

    def __init__(
        self,
        model: torch.nn.Module,
        device: torch.device,
        resolution: tuple[int, int],
        scale_to_unit: bool = True,
        mean: Optional[Sequence[float]] = None,
        std: Optional[Sequence[float]] = None,
        pad_divisor: Optional[int] = None,
        precision: str = "16-mixed",
        restore_native_size: bool = True,
        interpolation: str = "bilinear",
    ):
        self.model = model.eval()
        self.device = device
        self.height, self.width = int(resolution[0]), int(resolution[1])
        self.scale_to_unit = bool(scale_to_unit)
        self.restore_native_size = bool(restore_native_size)
        self.precision = str(precision)
        self.is_mask2former = bool(getattr(model, "is_mask2former", False))
        self.interpolation = str(interpolation).lower()
        if self.interpolation not in {"bilinear", "bicubic"}:
            raise ValueError(f"interpolation must be 'bilinear' or 'bicubic', got '{interpolation}'.")

        if pad_divisor:
            self.pad_h = _symmetric_pad(self.height, int(pad_divisor))
            self.pad_w = _symmetric_pad(self.width, int(pad_divisor))
        else:
            self.pad_h = self.pad_w = (0, 0)
        self.has_padding = any(self.pad_h) or any(self.pad_w)

        if (mean is None) != (std is None):
            raise ValueError("mean and std must be given together.")
        if mean is not None:
            self.mean = torch.as_tensor(mean, dtype=torch.float32, device=device).view(1, -1, 1, 1)
            self.std = torch.as_tensor(std, dtype=torch.float32, device=device).view(1, -1, 1, 1)
        else:
            self.mean = self.std = None

        if self.precision not in {"16-mixed", "32"}:
            raise ValueError(f"precision must be '16-mixed' or '32', got '{self.precision}'.")

    def _autocast(self):
        if self.precision == "16-mixed" and self.device.type == "cuda":
            return torch.autocast(device_type="cuda", dtype=torch.float16)
        return nullcontext()

    # ---------------------------------------------------------
    def preprocess(self, frame: np.ndarray) -> torch.Tensor:
        """RGB uint8 [H0, W0, 3] -> normalized float32 [1, 3, H, W] on the device."""
        x = torch.from_numpy(frame).to(self.device)
        x = x.permute(2, 0, 1).unsqueeze(0).float()
        x = F.interpolate(x, size=(self.height, self.width), mode=self.interpolation, align_corners=False)
        if self.has_padding:
            x = F.pad(x, (*self.pad_w, *self.pad_h), mode="replicate")
        if self.scale_to_unit:
            x = x / 255.0
        if self.mean is not None:
            x = (x - self.mean) / self.std
        return x

    def forward(self, x: torch.Tensor):
        with self._autocast():
            if self.is_mask2former:
                # HF model only; the query -> semantic conversion is post-processing.
                return self.model.model(pixel_values=x)
            return self.model(x)

    def postprocess(self, output, native_size: tuple[int, int]) -> np.ndarray:
        """Model output -> uint8 label map on the CPU ([H0, W0] or [H, W])."""
        with self._autocast():
            if self.is_mask2former:
                padded_size = (self.height + sum(self.pad_h), self.width + sum(self.pad_w))
                scores = self.model._semantic_scores(output, padded_size)
            else:
                scores = output
        if self.has_padding:
            h0, w0 = self.pad_h[0], self.pad_w[0]
            scores = scores[..., h0 : h0 + self.height, w0 : w0 + self.width]
        labels = scores.argmax(dim=1, keepdim=True)
        if self.restore_native_size and tuple(native_size) != (self.height, self.width):
            labels = F.interpolate(labels.float(), size=tuple(native_size), mode="nearest")
        return labels[0, 0].to(torch.uint8).cpu().numpy()

    @torch.inference_mode()
    def __call__(self, frame: np.ndarray) -> np.ndarray:
        return self.postprocess(self.forward(self.preprocess(frame)), frame.shape[:2])


# =========================================================
# BENCHMARK
# =========================================================

@dataclass
class BenchmarkResult:
    total_ms: list[float]
    pre_ms: list[float]
    forward_ms: list[float]
    post_ms: list[float]
    peak_memory_mb: float

    def summary(self) -> dict[str, float]:
        out = summarize_latencies(self.total_ms)
        for name, values in (("pre", self.pre_ms), ("forward", self.forward_ms), ("post", self.post_ms)):
            if values:
                out[f"{name}_median_ms"] = float(np.median(values))
                out[f"{name}_p95_ms"] = float(np.percentile(values, 95))
        out["peak_memory_mb"] = self.peak_memory_mb
        return out


class InferenceBenchmark:
    """Warm-up + timed loop over a list of frames already loaded in RAM (cycled)."""

    def __init__(self, pipeline: InferencePipeline, n_warmup: int = 100, n_iters: int = 1000):
        if n_iters <= 0:
            raise ValueError("n_iters must be > 0.")
        self.pipeline = pipeline
        self.n_warmup = int(n_warmup)
        self.n_iters = int(n_iters)
        self.cuda = pipeline.device.type == "cuda"

    def _sync(self) -> None:
        if self.cuda:
            torch.cuda.synchronize(self.pipeline.device)

    @torch.inference_mode()
    def run(self, frames: Sequence[np.ndarray]) -> BenchmarkResult:
        if not frames:
            raise ValueError("At least one frame is required.")
        p = self.pipeline
        total, pre, fwd, post = [], [], [], []

        for i in range(self.n_warmup):
            p(frames[i % len(frames)])
        self._sync()
        if self.cuda:
            torch.cuda.reset_peak_memory_stats(p.device)

        events = [torch.cuda.Event(enable_timing=True) for _ in range(4)] if self.cuda else None
        for i in range(self.n_iters):
            frame = frames[i % len(frames)]
            self._sync()
            t0 = time.perf_counter()
            if events:
                events[0].record()
            x = p.preprocess(frame)
            if events:
                events[1].record()
            out = p.forward(x)
            if events:
                events[2].record()
            p.postprocess(out, frame.shape[:2])  # ends with .cpu(): waits for the GPU
            if events:
                events[3].record()
            self._sync()
            t1 = time.perf_counter()

            total.append((t1 - t0) * 1000.0)
            if events:
                pre.append(events[0].elapsed_time(events[1]))
                fwd.append(events[1].elapsed_time(events[2]))
                post.append(events[2].elapsed_time(events[3]))

        peak = torch.cuda.max_memory_allocated(p.device) / 2**20 if self.cuda else float("nan")
        return BenchmarkResult(total, pre, fwd, post, float(peak))
