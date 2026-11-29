"""Inference benchmark: the GPU pre-processing must match the test transforms of the training
pipeline (TransformFactory), and the statistics must be the requested ones."""
from __future__ import annotations

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from src.benchmark.latency import InferenceBenchmark, InferencePipeline, summarize_latencies
from src.datasets.transformation.factory import TransformFactory


class TinySegNet(torch.nn.Module):
    def __init__(self, num_classes: int = 4):
        super().__init__()
        self.conv = torch.nn.Conv2d(3, num_classes, 1)

    def forward(self, x):
        return self.conv(x)


def _factory_image(frame: np.ndarray, size, padding: bool, interpolation: str = "bilinear") -> np.ndarray:
    cfg = OmegaConf.create({
        "preprocessing": {
            "image": {"size": list(size), "channel_first": True, "dtype": "float32", "normalize": True,
                      "interpolation": interpolation},
            "mask": {"channel_first": True, "dtype": "int64"},
            "padding": {"enabled": padding, "divisor": 16},
        },
        "model": {"pretrained": {"enabled": False}},
    })
    transform = TransformFactory(cfg).build_test_transform()
    mask = np.zeros(frame.shape[:2], dtype=np.int64)
    out = transform({"image": frame, "mask": mask})["image"]
    return np.asarray(out)


@pytest.mark.parametrize("interpolation", ["bilinear", "bicubic"])
@pytest.mark.parametrize("size,padding", [((48, 80), False), ((40, 70), True)])
def test_preprocess_matches_transform_factory(size, padding, interpolation):
    rng = np.random.default_rng(0)
    frame = rng.integers(0, 256, size=(61, 97, 3), dtype=np.uint8)

    expected = _factory_image(frame, size, padding, interpolation)
    pipeline = InferencePipeline(
        TinySegNet(), torch.device("cpu"), resolution=size,
        pad_divisor=16 if padding else None, precision="32", interpolation=interpolation,
    )
    got = pipeline.preprocess(frame)[0].numpy()

    assert got.shape == expected.shape
    np.testing.assert_allclose(got, expected, atol=1e-5)


def test_mean_std_normalization():
    frame = np.full((8, 8, 3), 255, dtype=np.uint8)
    pipeline = InferencePipeline(
        TinySegNet(), torch.device("cpu"), resolution=(8, 8),
        mean=[0.5, 0.5, 0.5], std=[0.25, 0.25, 0.25], precision="32",
    )
    np.testing.assert_allclose(pipeline.preprocess(frame).numpy(), 2.0, atol=1e-6)


def test_postprocess_crops_padding_and_restores_native_size():
    pipeline = InferencePipeline(
        TinySegNet(num_classes=3), torch.device("cpu"), resolution=(40, 70),
        pad_divisor=16, precision="32",
    )
    frame = np.zeros((120, 210, 3), dtype=np.uint8)
    labels = pipeline(frame)
    assert labels.shape == (120, 210)
    assert labels.dtype == np.uint8


def test_summary_statistics():
    times = list(range(1, 101))  # 1..100 ms
    s = summarize_latencies(times)
    assert s["median_ms"] == pytest.approx(50.5)
    assert s["p95_ms"] == pytest.approx(np.percentile(times, 95))
    assert s["fps_median"] == pytest.approx(1000 / 50.5)


def test_benchmark_runs_on_cpu():
    pipeline = InferencePipeline(TinySegNet(), torch.device("cpu"), resolution=(16, 16), precision="32")
    frames = [np.zeros((20, 30, 3), dtype=np.uint8)] * 3
    result = InferenceBenchmark(pipeline, n_warmup=2, n_iters=5).run(frames)
    assert len(result.total_ms) == 5
    assert result.summary()["n"] == 5


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_benchmark_runs_on_gpu_with_amp():
    pipeline = InferencePipeline(TinySegNet().cuda(), torch.device("cuda"), resolution=(32, 64))
    frames = [np.zeros((48, 80, 3), dtype=np.uint8)] * 2
    s = InferenceBenchmark(pipeline, n_warmup=2, n_iters=5).run(frames).summary()
    assert s["n"] == 5 and s["forward_median_ms"] > 0
