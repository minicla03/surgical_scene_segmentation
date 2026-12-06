"""Padding to a multiple of a divisor, as MONAI SpatialPad (method="symmetric") applies it.

Shared by the preprocessing (TransformFactory), the region excluded from the metrics
(ValidRegion) and the latency benchmark, which pads by hand: all three must agree.
No dependency on MONAI, so the benchmark can import it.
"""
from __future__ import annotations


def padded_length(size: int, divisor: int) -> int:
    """Smallest multiple of ``divisor`` >= ``size``."""
    return ((int(size) + int(divisor) - 1) // int(divisor)) * int(divisor)


def symmetric_padding(size: int, divisor: int) -> tuple[int, int]:
    """(before, after) padding up to a multiple of ``divisor``: ``diff // 2`` before, the rest
    after, as MONAI SpatialPad with its default symmetric method."""
    total = padded_length(size, divisor) - int(size)
    return total // 2, total - total // 2
