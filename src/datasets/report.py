"""Dataset analysis report: PDF + CSV from the output of ``validate_dataset``.

Dataset-agnostic: everything dataset-specific comes from ``results`` (partitions, classes,
excluded classes, K-fold or fixed split) and from ``name``.

PDF structure
    Cover
    1. Overview              resolution, classes, split strategy, frames / videos per partition
    2. Global statistics     whole dataset (excluded classes marked)
    3. Per split / per fold  fixed split: one table per split; K-fold: one table per fold
                             with train / validation / test side by side
    4. Split comparison      pixel / frame / video share per class across splits (held-out folds)
    5. Qualitative           samples per split (K-fold: held-out partition of every fold)
    Appendix A  video coverage, video x class table, heatmap, videos per class
    Appendix B  class imbalance warnings
    Appendix C  sanity checks
"""
from __future__ import annotations

import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure

from src.datasets.validation import (
    _load_raw_sample,
    _to_numpy,
    get_class_names,
    get_samples,
    split_partition,
)


@dataclass
class ReportOptions:
    rare_video_threshold: int = 3            # class in <= N videos
    concentration_threshold: float = 50.0    # >= X% of the class pixels in one video
    n_qualitative: int = 6                   # samples per (held-out) partition
    seed: int = 42
    dataset_label: str | None = None         # title on the cover (default: name)
    split_description: str | None = None     # e.g. "kfold (4 folds, inner validation)"


PAGE = (8.27, 11.69)        # A4 portrait
LANDSCAPE = (11.69, 8.27)
WARN_COLOR = "#fde2e2"
HEADER_COLOR = "#e8eaf0"
ROWS_PER_TABLE_PAGE = 22
CLASSES_PER_VIDEO_TABLE = 6
VIDEOS_PER_VIDEO_TABLE = 26
SAMPLES_PER_PAGE = 3
EXCLUDED_SUFFIX = " (excl.)"
TABLES = ("global_statistics", "split_statistics", "video_statistics",
          "video_presence", "video_class_table", "resolution", "split_summary")


# ============================================================
# DATA PREPARATION
# ============================================================

def held_out_partitions(results: dict[str, Any]) -> list[str]:
    """Partitions shown in comparisons and qualitatives.

    Fixed split: every non-empty split. K-fold: the held-out partition of every fold
    (``fold<k>/test``, or ``fold<k>/validation`` when the plan has no test).
    """
    names = [n for n, idx in results["splits"].items() if len(idx)]
    if not results["kfold"]:
        return names
    part = "test" if any(split_partition(n)[1] == "test" for n in names) else "validation"
    return [n for n in names if split_partition(n)[1] == part]


def _folds(results: dict[str, Any]) -> list[int | None]:
    """Fold ids (K-fold) or ``[None]`` (fixed split: one group with every split)."""
    if not results["kfold"]:
        return [None]
    return sorted({split_partition(n)[0] for n in results["splits"]})


def _flags(df: pd.DataFrame, options: ReportOptions) -> pd.DataFrame:
    df = df.copy()
    df["flag_rare"] = df["videos"] <= options.rare_video_threshold
    df["flag_concentrated"] = (
        df["top_video_pixel_share"] >= options.concentration_threshold
    ) & (df["videos"] > 0)
    df["flag_any"] = df["flag_rare"] | df["flag_concentrated"]
    return df


def _presence_cols() -> list[str]:
    return ["class_id", "videos", "total_videos", "video_percentage", "video_list",
            "top_video", "top_video_pixel_share"]


def global_table(results: dict[str, Any], options: ReportOptions) -> pd.DataFrame:
    """Global statistics joined with video presence and imbalance flags."""
    full = results["global_statistics"].merge(
        results["global_video_presence"][_presence_cols()], on="class_id"
    )
    return _flags(full, options)


def split_table(results: dict[str, Any]) -> pd.DataFrame:
    """Per-partition statistics joined with per-partition video presence."""
    presence = results["video_presence"][["split", *_presence_cols()]]
    return results["class_statistics"].merge(presence, on=["split", "class_id"], how="left")


def _label(row: pd.Series) -> str:
    return row["class"] + ("" if row.get("evaluated", True) else EXCLUDED_SUFFIX)


# ============================================================
# CSV
# ============================================================

def _csv_ready(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in df.columns:
        if df[col].map(lambda x: isinstance(x, (list, dict))).any():
            df[col] = df[col].map(
                lambda x: ";".join(map(str, x)) if isinstance(x, list)
                else ";".join(f"{k}:{v}" for k, v in x.items()) if isinstance(x, dict)
                else x
            )
    return df


def write_csvs(results: dict[str, Any], out_dir: Path, name: str,
               options: ReportOptions) -> list[Path]:
    flat = results["video_class_table"].copy()
    flat.columns = [f"{c} | {m}" for c, m in flat.columns]
    tables = {
        "global_statistics": global_table(results, options),
        "split_statistics": split_table(results),
        "video_statistics": results["video_statistics"],
        "video_presence": results["video_presence"],
        "video_class_table": flat.reset_index(),
        "resolution": results["resolution"],
        "split_summary": results["split_summary"],
    }
    paths = []
    for table, df in tables.items():
        path = out_dir / f"{name}_{table}.csv"
        _csv_ready(df).to_csv(path, index=False)
        paths.append(path)
    return paths


# ============================================================
# FIGURES (also used by the notebook)
# ============================================================

def plot_split_comparison(results: dict[str, Any], value: str = "pixel_percentage") -> Figure:
    """Grouped bars: share of every class in each held-out partition, plus global.

    ``value``: ``pixel_percentage``, ``sample_percentage`` (frames) or ``video_percentage``.
    """
    class_names = get_class_names_from(results)
    parts = held_out_partitions(results)
    st = split_table(results)
    pivot = st[st["split"].isin(parts)].pivot(index="class", columns="split", values=value)
    pivot = pivot.reindex(index=class_names, columns=parts).fillna(0)
    if results["kfold"] or len(parts) > 1:
        g = global_table(results, ReportOptions()).set_index("class")
        pivot["global"] = g[value].reindex(class_names).fillna(0)

    labels = {
        "pixel_percentage": "Pixels (%)",
        "sample_percentage": "Frames containing the class (%)",
        "video_percentage": "Videos containing the class (%)",
    }
    fig, ax = plt.subplots(figsize=LANDSCAPE)
    pivot.plot(kind="bar", ax=ax, width=0.85)
    ax.set_xlabel("")
    ax.set_ylabel(labels.get(value, value))
    if value != "pixel_percentage":
        ax.set_ylim(0, 100)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(title="Split", fontsize=7)
    plt.setp(ax.get_xticklabels(), rotation=60, ha="right", fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    return fig


def plot_video_class_heatmap(results: dict[str, Any]) -> Figure:
    """% of each video's frames containing each class (rows labelled with their split)."""
    table = results["video_class_table"]
    class_names = get_class_names_from(results)
    frames = table.xs("frames", axis=1, level="metric")[class_names]
    labels = [f"{v} [{s}]" for s, v in frames.index] if frames.index.nlevels == 2 \
        else list(frames.index)
    vs = results["video_statistics"]
    n_frames = vs.drop_duplicates("video").set_index("video")["total_samples"]
    videos = frames.index.get_level_values(-1)
    pct = frames.to_numpy() / n_frames.reindex(videos).to_numpy()[:, None] * 100

    fig, ax = plt.subplots(figsize=(11.69, max(5, 0.3 * len(frames) + 2.5)))
    im = ax.imshow(pct, aspect="auto", cmap="viridis", vmin=0, vmax=100)
    ax.set_xticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=60, ha="right", fontsize=7)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_title("Class presence per video (% of the video's frames containing the class)",
                 fontsize=12, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.025)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    return fig


def get_class_names_from(results: dict[str, Any]) -> list[str]:
    return results["global_statistics"].sort_values("class_id")["class"].tolist()


# ============================================================
# PDF HELPERS
# ============================================================

class _Pages:
    """PdfPages with footer and page numbers."""

    def __init__(self, pdf: PdfPages, name: str):
        self.pdf, self.name, self.n = pdf, name, 0

    def save(self, fig: Figure, footer: bool = True) -> None:
        self.n += 1
        if footer:
            fig.text(0.07, 0.02, f"Dataset Analysis Report - {self.name}", fontsize=7,
                     color="gray")
            fig.text(0.93, 0.02, f"Page {self.n}", fontsize=7, color="gray", ha="right")
        self.pdf.savefig(fig)
        plt.close(fig)


def _new_page(title: str, subtitle: str | None = None, size=PAGE) -> Figure:
    fig = plt.figure(figsize=size)
    fig.text(0.07, 0.95, title, fontsize=18, fontweight="bold", va="top")
    if subtitle:
        width = int(size[0] * 13)    # ~characters per line at 9.5 pt
        fig.text(0.07, 0.915, textwrap.fill(subtitle, width), fontsize=9.5, va="top",
                 color="#444")
    return fig


def _draw_table(ax, df, columns, headers, font_size=7.5, scale=(1, 1.45),
                highlight=None, col_widths=None):
    ax.axis("off")
    table = ax.table(cellText=df[columns].values.tolist(), colLabels=headers,
                     loc="upper center", cellLoc="center", colWidths=col_widths)
    table.auto_set_font_size(False)
    table.set_fontsize(font_size)
    table.scale(*scale)
    for (row, col), cell in table.get_celld().items():
        cell.set_linewidth(0.4)
        if row == 0:
            cell.set_facecolor(HEADER_COLOR)
            cell.set_text_props(fontweight="bold")
        elif highlight is not None and bool(highlight.iloc[row - 1]):
            cell.set_facecolor(WARN_COLOR)
        if col == 0 and row > 0:
            cell.set_text_props(ha="left")
    return table


def _paginate(df: pd.DataFrame, size: int):
    for start in range(0, max(len(df), 1), size):
        yield df.iloc[start:start + size]


def _shorten(videos, limit=6) -> str:
    videos = list(videos) if isinstance(videos, (list, tuple)) else []
    if len(videos) <= limit:
        return ", ".join(map(str, videos)) if videos else "-"
    return ", ".join(map(str, videos[:limit])) + f", ... (+{len(videos) - limit})"


def _barh(ax, df, value_col, xlabel, title):
    ordered = df.sort_values(value_col)
    ax.barh(ordered["label"], ordered[value_col])
    ax.set_xlabel(xlabel)
    ax.set_title(title, fontsize=10)
    ax.grid(axis="x", alpha=0.3)
    ax.tick_params(axis="y", labelsize=7)


def _fmt_int(x) -> str:
    return f"{int(x):,}"


def _fmt_pixels(x) -> str:
    x = int(x)
    if x >= 1_000_000:
        return f"{x / 1e6:.2f}M"
    if x >= 10_000:
        return f"{x / 1e3:.1f}k"
    return f"{x:,}"


def _prepare_image(image: np.ndarray) -> np.ndarray:
    image = np.asarray(image)
    if image.ndim == 3:
        if image.shape[0] in (1, 3, 4) and image.shape[-1] not in (1, 3, 4):
            image = np.moveaxis(image, 0, -1)
        if image.shape[-1] == 1:
            image = image[..., 0]
    image = image.astype(np.float32)
    lo, hi = image.min(), image.max()
    return (image - lo) / (hi - lo) if hi > lo else image


def _image_and_mask(dataset: Any, index: int) -> tuple[np.ndarray, np.ndarray]:
    sample = _load_raw_sample(dataset, int(index))
    if isinstance(sample, dict):
        image = sample.get("image", sample.get("img"))
        mask = sample.get("mask", sample.get("label"))
        if image is None or mask is None:
            raise ValueError(f"Unable to find image/mask. Keys: {list(sample)}")
        return _to_numpy(image), _to_numpy(mask)
    return _to_numpy(sample[0]), _to_numpy(sample[1])


def _stats_columns(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    d["label"] = d.apply(_label, axis=1)
    d["Frames"] = d["samples"].map(_fmt_int)
    d["Frames %"] = d["sample_percentage"].map(lambda x: f"{x:.2f}")
    d["Pixels"] = d["pixels"].map(_fmt_int)
    d["Pixels %"] = d["pixel_percentage"].map(lambda x: f"{x:.4f}")
    d["Videos"] = d.apply(
        lambda r: f"{int(r['videos'])}/{int(r['total_videos'])}"
        if pd.notna(r["videos"]) else "-", axis=1)
    return d


STATS_COLUMNS = ["label", "Frames", "Frames %", "Pixels", "Pixels %", "Videos"]
STATS_HEADERS = ["Class", "Frames", "Frames %", "Pixels", "Pixels %", "Videos"]
STATS_WIDTHS = [0.30, 0.12, 0.12, 0.18, 0.12, 0.12]


# ============================================================
# SECTIONS
# ============================================================

def _cover(pages: _Pages, results, label: str, n_classes: int) -> None:
    g = results["global_video_presence"]
    fig = plt.figure(figsize=PAGE)
    fig.text(0.08, 0.72, "Dataset Analysis", fontsize=30, fontweight="bold")
    fig.text(0.08, 0.65, "Surgical Scene Semantic Segmentation", fontsize=17)
    fig.text(0.08, 0.56, f"Dataset: {label}", fontsize=15, fontweight="bold")
    fig.text(0.08, 0.51, f"Classes: {n_classes}   |   Videos: {int(g['total_videos'].iloc[0])}"
                         f"   |   Frames: {len(results['cache']):,}", fontsize=11)
    fig.text(0.08, 0.15,
             "Class presence is analysed at three levels - frames, pixels and videos - on "
             "the complete dataset (no sampling), globally and for every split (every fold "
             "for a K-fold split). Appendices hold the per-video diagnostics.",
             fontsize=9.5, wrap=True, va="top")
    pages.save(fig, footer=False)


def _overview(pages: _Pages, results, label: str, class_names, excluded,
              options: ReportOptions) -> None:
    fig = _new_page("1. Overview", f"Dataset: {label}")
    strategy = options.split_description or ("K-fold" if results["kfold"] else "fixed split")
    fig.text(0.08, 0.88, f"Split strategy: {strategy}", fontsize=10)
    res = results["resolution"]
    res_text = ", ".join(f"{int(r.height)}x{int(r.width)} ({int(r.frames):,} frames)"
                         for r in res.itertuples())
    fig.text(0.08, 0.855, f"Mask resolution (H x W): {res_text}", fontsize=10)

    summary = results["split_summary"].copy()
    total = pd.DataFrame([{
        "split": "global", "samples": len(results["cache"]),
        "videos": int(results["global_video_presence"]["total_videos"].iloc[0]),
    }])
    summary = pd.concat([summary, total], ignore_index=True)
    summary["Frames"] = summary["samples"].map(_fmt_int)
    summary["Videos"] = summary["videos"].map(_fmt_int)
    rows = len(summary)
    height = min(0.45, 0.024 * (rows + 1))
    ax = fig.add_axes([0.08, 0.82 - height, 0.84, height])
    _draw_table(ax, summary, ["split", "Frames", "Videos"], ["Split", "Frames", "Videos"],
                font_size=8.5, scale=(1, 1.3))

    y = 0.82 - height - 0.05
    fig.text(0.08, y, "Classes", fontsize=13, fontweight="bold")
    col_size = 24
    for k in range(0, len(class_names), col_size):
        chunk = class_names[k:k + col_size]
        fig.text(0.08 + 0.45 * (k // col_size), y - 0.03,
                 "\n".join(f"{k + j:>2}  {n}" + (EXCLUDED_SUFFIX if n in excluded else "")
                           for j, n in enumerate(chunk)),
                 fontsize=8.5, va="top", family="monospace", linespacing=1.5)
    if excluded:
        fig.text(0.08, 0.06, f"{EXCLUDED_SUFFIX.strip()} = excluded from the evaluation "
                             "(still counted in every statistic).", fontsize=8, color="#444")
    pages.save(fig)


def _global(pages: _Pages, g: pd.DataFrame) -> None:
    d = _stats_columns(g)
    for part, chunk in enumerate(_paginate(d, ROWS_PER_TABLE_PAGE), start=1):
        fig = _new_page("2. Global Statistics",
                        f"Whole dataset - highlighted = class imbalance warning (part {part})")
        ax = fig.add_axes([0.07, 0.30, 0.86, 0.60])
        _draw_table(ax, chunk, STATS_COLUMNS, STATS_HEADERS, highlight=chunk["flag_any"],
                    col_widths=STATS_WIDTHS)
        if part == 1:
            cax = fig.add_axes([0.25, 0.06, 0.65, 0.18])
            _barh(cax, d, "pixel_percentage", "Pixels (%)", "Global pixel distribution")
        pages.save(fig)


def _per_split(pages: _Pages, st: pd.DataFrame, results, options: ReportOptions) -> None:
    summary = results["split_summary"].set_index("split")
    for s in [n for n, idx in results["splits"].items() if len(idx)]:
        d = _stats_columns(st[st["split"] == s].sort_values("class_id"))
        warn = d["videos"].fillna(0) <= options.rare_video_threshold
        for part, chunk in enumerate(_paginate(d, ROWS_PER_TABLE_PAGE), start=1):
            fig = _new_page(f"3. Split Statistics - {s}",
                            f"{int(summary.loc[s, 'samples']):,} frames, "
                            f"{int(summary.loc[s, 'videos'])} videos - highlighted = class in "
                            f"<= {options.rare_video_threshold} videos (part {part})")
            ax = fig.add_axes([0.07, 0.30, 0.86, 0.60])
            _draw_table(ax, chunk, STATS_COLUMNS, STATS_HEADERS,
                        highlight=warn.loc[chunk.index], col_widths=STATS_WIDTHS)
            if part == 1:
                cax = fig.add_axes([0.25, 0.06, 0.65, 0.18])
                _barh(cax, d, "pixel_percentage", "Pixels (%)", f"Pixel distribution - {s}")
            pages.save(fig)


def _per_fold(pages: _Pages, st: pd.DataFrame, results, class_names) -> None:
    """K-fold: one landscape table per fold, train / validation / test side by side."""
    summary = results["split_summary"]
    for fold in _folds(results):
        fs = st[st["fold"] == fold]
        parts = [p for p in ("train", "validation", "test") if p in set(fs["part"])]
        base = fs[fs["part"] == parts[0]].sort_values("class_id")
        table = pd.DataFrame({"label": base.apply(_label, axis=1).to_numpy()})
        headers, widths = ["Class"], [0.19]
        for p in parts:
            d = fs[fs["part"] == p].set_index("class_id").reindex(base["class_id"])
            table[f"{p}_f"] = [f"{int(a):,} ({b:.1f}%)" for a, b in
                               zip(d["samples"], d["sample_percentage"])]
            table[f"{p}_p"] = d["pixel_percentage"].map(lambda x: f"{x:.3f}").to_numpy()
            table[f"{p}_v"] = [f"{int(v)}/{int(t)}" if pd.notna(v) else "-"
                               for v, t in zip(d["videos"], d["total_videos"])]
            headers += [f"{p}\nframes (%)", f"{p}\npixels %", f"{p}\nvideos"]
            widths += [0.12, 0.08, 0.07]
        sub = summary[summary["fold"] == fold]
        desc = "; ".join(f"{r.part}: {int(r.samples):,} frames, {int(r.videos)} videos"
                         for r in sub.itertuples())
        fig = _new_page(f"3. Fold {fold} - class distribution", desc, size=LANDSCAPE)
        total_w = sum(widths)
        ax = fig.add_axes([0.03, 0.10, 0.94, 0.76])
        tbl = _draw_table(ax, table, list(table.columns), headers, font_size=7,
                          scale=(1, 1.6), col_widths=[w / total_w for w in widths])
        for (row, _), cell in tbl.get_celld().items():
            if row == 0:
                cell.set_height(cell.get_height() * 1.8)
        pages.save(fig)


def _comparison(pages: _Pages, results) -> None:
    for title, value in [("Pixel distribution", "pixel_percentage"),
                         ("Class presence (frames)", "sample_percentage"),
                         ("Video coverage", "video_percentage")]:
        fig = plot_split_comparison(results, value)
        scope = "held-out partition of every fold" if results["kfold"] else "splits"
        fig.suptitle(f"4. {title} across {scope}", fontsize=13, fontweight="bold")
        pages.save(fig)


def _qualitative(pages: _Pages, dataset, results, class_names, video_col,
                 options: ReportOptions) -> None:
    samples = get_samples(dataset)
    for s in held_out_partitions(results):
        idx = results["splits"][s]
        rng = np.random.default_rng(seed=options.seed)
        chosen = rng.choice(idx, size=min(options.n_qualitative, len(idx)), replace=False)
        for start in range(0, len(chosen), SAMPLES_PER_PAGE):
            batch = chosen[start:start + SAMPLES_PER_PAGE]
            fig, axes = plt.subplots(len(batch), 3, figsize=PAGE, squeeze=False)
            fig.suptitle(f"5. Qualitative Samples - {s}", fontsize=15, fontweight="bold",
                         y=0.985)
            for row, index in enumerate(batch):
                image, mask = _image_and_mask(dataset, int(index))
                image, mask = _prepare_image(image), np.squeeze(mask)
                present = [class_names[c] for c in np.unique(mask)
                           if 0 <= int(c) < len(class_names)]
                vmax = len(class_names) - 1
                axes[row, 0].imshow(image)
                axes[row, 0].set_title(f"Image - #{int(index)} ({samples[int(index)][video_col]})",
                                       fontsize=8)
                axes[row, 1].imshow(mask, interpolation="nearest", vmin=0, vmax=vmax)
                axes[row, 1].set_title("Ground truth", fontsize=8)
                axes[row, 2].imshow(image)
                axes[row, 2].imshow(mask, alpha=0.5, interpolation="nearest", vmin=0, vmax=vmax)
                axes[row, 2].set_title("Overlay", fontsize=8)
                for a in axes[row]:
                    a.axis("off")
                axes[row, 0].text(0, -0.08, "Classes: " + ", ".join(present), fontsize=6.5,
                                  transform=axes[row, 0].transAxes, va="top", wrap=True)
            fig.tight_layout(rect=(0, 0.04, 1, 0.96))
            pages.save(fig)


def _video_coverage(pages: _Pages, g: pd.DataFrame, options: ReportOptions) -> None:
    gv = g.copy()
    gv["label"] = gv.apply(_label, axis=1)
    gv["Videos"] = gv.apply(lambda r: f"{r['videos']}/{r['total_videos']}", axis=1)
    gv["Videos %"] = gv["video_percentage"].map(lambda x: f"{x:.0f}")
    gv["Top video"] = gv["top_video"].fillna("-")
    gv["Top share %"] = gv["top_video_pixel_share"].map(lambda x: f"{x:.0f}")
    gv["Which videos"] = gv["video_list"].map(lambda v: _shorten(v, 5))
    cols = ["label", "Videos", "Videos %", "Top video", "Top share %", "Which videos"]
    for part, chunk in enumerate(_paginate(gv, ROWS_PER_TABLE_PAGE), start=1):
        fig = _new_page(
            "A1. Video Coverage",
            "In how many (and which) videos each class appears. Top share = % of the class "
            f"pixels in its dominant video (highlighted: <= {options.rare_video_threshold} "
            f"videos or >= {options.concentration_threshold:.0f}%) (part {part})")
        ax = fig.add_axes([0.04, 0.12, 0.92, 0.76])
        _draw_table(ax, chunk, cols, ["Class", *cols[1:]], font_size=7,
                    highlight=chunk["flag_any"],
                    col_widths=[0.20, 0.08, 0.08, 0.10, 0.09, 0.45])
        pages.save(fig)


def _video_class_tables(pages: _Pages, results, class_names, flagged,
                        options: ReportOptions) -> None:
    vct = results["video_class_table"]
    rows = [f"{v} [{s}]" for s, v in vct.index] if vct.index.nlevels == 2 else list(vct.index)
    class_chunks = [class_names[k:k + CLASSES_PER_VIDEO_TABLE]
                    for k in range(0, len(class_names), CLASSES_PER_VIDEO_TABLE)]
    video_chunks = [list(range(k, min(k + VIDEOS_PER_VIDEO_TABLE, len(rows))))
                    for k in range(0, len(rows), VIDEOS_PER_VIDEO_TABLE)]
    totals = vct.sum(axis=0)

    for ci, cls_chunk in enumerate(class_chunks, start=1):
        for vi, vid_chunk in enumerate(video_chunks, start=1):
            last = vi == len(video_chunks)
            n_data = len(vid_chunk) + (1 if last else 0)
            header1 = [""] + [v for c in cls_chunk for v in (c, "")]
            header2 = ["Video [split]"] + ["frames", "pixels"] * len(cls_chunk)
            body = []
            for r in vid_chunk:
                cells = [rows[r]]
                for c in cls_chunk:
                    cells += [_fmt_int(vct.iloc[r][(c, "frames")]),
                              _fmt_pixels(vct.iloc[r][(c, "pixels")])]
                body.append(cells)
            if last:
                body.append(["TOTAL"] + [v for c in cls_chunk for v in (
                    _fmt_int(totals[(c, "frames")]), _fmt_pixels(totals[(c, "pixels")]))])

            fig = _new_page(
                "A2. Video x Class table (frames and pixels)",
                "Rows = videos [split label; K-fold: fold where the video is held out, pinned "
                "= always in train]. Under each class: frames containing it | its pixels. "
                f"Red = rare class (<= {options.rare_video_threshold} videos or >= "
                f"{options.concentration_threshold:.0f}% of pixels in one video). "
                f"(classes {ci}/{len(class_chunks)}, videos {vi}/{len(video_chunks)})",
                size=LANDSCAPE)
            height = min(0.76, 0.034 * (n_data + 2))
            ax = fig.add_axes([0.03, 0.84 - height, 0.94, height])
            ax.axis("off")
            n_cols = 1 + 2 * len(cls_chunk)
            first_w = 0.16
            rest_w = (1 - first_w) / (n_cols - 1)
            table = ax.table(cellText=[header1, header2] + body, cellLoc="center",
                             bbox=[0, 0, 1, 1], colWidths=[first_w] + [rest_w] * (n_cols - 1))
            table.auto_set_font_size(False)
            table.set_fontsize(7)
            for (r, c), cell in table.get_celld().items():
                cell.set_linewidth(0.4)
                is_flagged = c > 0 and cls_chunk[(c - 1) // 2] in flagged
                if r < 2:
                    cell.set_facecolor(WARN_COLOR if is_flagged else HEADER_COLOR)
                    cell.set_text_props(fontweight="bold")
                    if r == 0:
                        cell.get_text().set_text("")
                else:
                    if is_flagged:
                        cell.set_facecolor(WARN_COLOR)
                    if last and r == len(body) + 1:
                        cell.set_text_props(fontweight="bold")
                        if not is_flagged:
                            cell.set_facecolor(HEADER_COLOR)
                    if c > 0 and c % 2 == 1 and cell.get_text().get_text() == "0":
                        cell.get_text().set_color("#aaaaaa")
                if c == 0 and r > 0:
                    cell.set_text_props(ha="left")
            for j, cname in enumerate(cls_chunk):
                ax.text(first_w + rest_w * (2 * j + 1), 1 - 0.5 / (n_data + 2), cname,
                        ha="center", va="center", fontsize=7.5, fontweight="bold",
                        transform=ax.transAxes)
            pages.save(fig)


def _videos_per_class(pages: _Pages, g: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=LANDSCAPE)
    colors = ["#d9534f" if f else "#4c72b0" for f in g["flag_any"]]
    ax.bar(g.apply(_label, axis=1), g["videos"], color=colors)
    ax.axhline(g["total_videos"].iloc[0], color="gray", ls="--", lw=0.8)
    ax.set_ylabel("Number of videos containing the class")
    ax.set_title("A4. Videos per class (red = imbalance warning, dashed = total videos)",
                 fontsize=12, fontweight="bold")
    plt.setp(ax.get_xticklabels(), rotation=60, ha="right", fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    pages.save(fig)


def _warnings(pages: _Pages, g: pd.DataFrame, st: pd.DataFrame, results,
              options: ReportOptions) -> None:
    fig = _new_page("B. Class Imbalance Warnings",
                    f"Thresholds: <= {options.rare_video_threshold} videos, >= "
                    f"{options.concentration_threshold:.0f}% of the class pixels in one video")
    lines: list[tuple[str, str | None]] = [("Rare or concentrated classes (global)", None)]
    flagged = g[g["flag_any"]].sort_values("videos")
    if flagged.empty:
        lines.append(("No class is rare or concentrated in few videos.", "b"))
    for _, r in flagged.iterrows():
        lines.append((f"{_label(r)}: in {r['videos']}/{r['total_videos']} videos "
                      f"({r['video_percentage']:.0f}%), {r['top_video_pixel_share']:.0f}% of "
                      f"its pixels in {r['top_video']}", "b"))
    lines.append(("Classes missing from a split", None))
    missing = st[st["samples"] == 0]
    if missing.empty:
        lines.append(("Every class appears in every split.", "b"))
    for s in results["splits"]:
        miss = [_label(r) for _, r in missing[missing["split"] == s].iterrows()]
        if miss:
            lines.append((f"{s}: {', '.join(miss)}", "b"))
    lines.append(("Dominant / smallest pixel share (global)", None))
    dom = g.loc[g["pixel_percentage"].idxmax()]
    nz = g[g["pixels"] > 0]
    small = nz.loc[nz["pixel_percentage"].idxmin()]
    lines.append((f"Dominant: {dom['class']} ({dom['pixel_percentage']:.2f}%)", "b"))
    lines.append((f"Smallest: {small['class']} ({small['pixel_percentage']:.4f}%)", "b"))

    y = 0.87
    for text, kind in lines:
        if y < 0.06:
            pages.save(fig)
            fig = _new_page("B. Class Imbalance Warnings (cont.)")
            y = 0.87
        if kind is None:
            y -= 0.012
            fig.text(0.08, y, text, fontsize=11, fontweight="bold", va="top")
            y -= 0.03
        else:
            fig.text(0.10, y, "- " + text, fontsize=8.5, va="top", wrap=True)
            y -= 0.022
    pages.save(fig)


def sanity_table(results: dict[str, Any]) -> pd.DataFrame:
    """Per partition and global: pixel % sum (expected 100) and ignored pixels (expected 0)."""
    def rows(df, key):
        return df.groupby(key, sort=False).agg(
            pixel_percentage_sum=("pixel_percentage", "sum"),
            ignored_pixels=("ignored_pixels", "first"),
            frames=("total_samples", "first"),
        ).reset_index().rename(columns={key: "scope"})
    out = pd.concat([rows(results["class_statistics"], "split"),
                     rows(results["global_statistics"], "scope")], ignore_index=True)
    out["ok"] = ((out["pixel_percentage_sum"] - 100).abs() < 1e-6) & (out["ignored_pixels"] == 0)
    return out


def _sanity(pages: _Pages, results) -> None:
    d = sanity_table(results)
    d["Pixel % sum"] = d["pixel_percentage_sum"].map(lambda x: f"{x:.4f}")
    d["Ignored px"] = d["ignored_pixels"].map(_fmt_int)
    d["Frames"] = d["frames"].map(_fmt_int)
    d["OK"] = d["ok"].map(lambda x: "yes" if x else "NO")
    for part, chunk in enumerate(_paginate(d, 30), start=1):
        fig = _new_page("C. Sanity Checks",
                        "Pixel percentages must add up to 100 in every scope; pixels with a "
                        f"label out of range must be 0 (part {part})")
        ax = fig.add_axes([0.10, 0.10, 0.80, 0.78])
        _draw_table(ax, chunk, ["scope", "Frames", "Pixel % sum", "Ignored px", "OK"],
                    ["Scope", "Frames", "Pixel % sum", "Ignored px", "OK"], font_size=8,
                    highlight=~chunk["ok"])
        pages.save(fig)


# ============================================================
# ENTRY POINT
# ============================================================

def build_report(results: dict[str, Any], dataset: Any, out_dir: Path | str, name: str,
                 options: ReportOptions | None = None) -> Path:
    """Write ``<name>_analysis_report.pdf`` and ``<name>_<table>.csv`` in ``out_dir``.

    ``results`` is the output of ``src.datasets.validation.validate_dataset``.
    Returns the PDF path.
    """
    options = options or ReportOptions()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csvs(results, out_dir, name, options)

    class_names = get_class_names(dataset)
    g = global_table(results, options)
    g["label"] = g.apply(_label, axis=1)
    st = split_table(results)
    excluded = set(g.loc[~g["evaluated"], "class"])
    flagged = set(g.loc[g["flag_any"], "class"])
    label = options.dataset_label or name

    pdf_path = out_dir / f"{name}_analysis_report.pdf"
    with PdfPages(pdf_path) as pdf:
        pages = _Pages(pdf, label)
        _cover(pages, results, label, len(class_names))
        _overview(pages, results, label, class_names, excluded, options)
        _global(pages, g)
        if results["kfold"]:
            _per_fold(pages, st, results, class_names)
        else:
            _per_split(pages, st, results, options)
        _comparison(pages, results)
        _qualitative(pages, dataset, results, class_names, results["group_key"], options)
        _video_coverage(pages, g, options)
        _video_class_tables(pages, results, class_names, flagged, options)
        pages.save(plot_video_class_heatmap(results))   # A3
        _videos_per_class(pages, g)
        _warnings(pages, g, st, results, options)
        _sanity(pages, results)
    return pdf_path
