"""Inference latency / FPS benchmark (independent of the Trainer and the Tester)."""

from src.benchmark.latency import InferenceBenchmark, InferencePipeline, summarize_latencies

__all__ = ["InferenceBenchmark", "InferencePipeline", "summarize_latencies"]
