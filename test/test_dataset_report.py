"""Smoke tests for the dataset analysis report (PDF + CSV)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

from src.datasets.report import (  # noqa: E402
    ReportOptions,
    build_report,
    plot_split_comparison,
    plot_video_class_heatmap,
)
from src.datasets.validation import validate_dataset  # noqa: E402
from test.test_validation_kfold_splits import INNER, FakeDataset, _cfg  # noqa: E402

TABLES = ("global_statistics", "split_statistics", "video_statistics",
          "video_presence", "video_class_table", "resolution")


def test_report_kfold_writes_pdf_and_csvs(tmp_path):
    ds = FakeDataset()
    out = validate_dataset(ds, _cfg(inner_validation=INNER), excluded_classes=["rare"])
    pdf = build_report(out, ds, tmp_path, "fake", ReportOptions(n_qualitative=2))
    assert pdf == tmp_path / "fake_analysis_report.pdf"
    assert pdf.stat().st_size > 0
    for table in TABLES:
        assert (tmp_path / f"fake_{table}.csv").exists()


def test_report_kfold_without_test_partitions(tmp_path):
    ds = FakeDataset()
    assert build_report(validate_dataset(ds, _cfg()), ds, tmp_path, "kf").exists()


def test_report_single_split(tmp_path):
    ds = FakeDataset()
    for s in ds.samples:
        s["split"] = "train"
    assert build_report(validate_dataset(ds), ds, tmp_path, "one").exists()


def test_report_fixed_split(tmp_path):
    ds = FakeDataset()
    for i, s in enumerate(ds.samples):
        s["split"] = "train" if i < 14 else "test"
    assert build_report(validate_dataset(ds), ds, tmp_path, "fixed").exists()


def test_plots_return_figures():
    ds = FakeDataset()
    out = validate_dataset(ds, _cfg(inner_validation=INNER))
    assert plot_split_comparison(out).axes
    assert plot_video_class_heatmap(out).axes
