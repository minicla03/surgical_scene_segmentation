"""Qualitative figures of INSID3 on the test sets (N = 1, 5, 16; per class and frame budget).

No inference: the maps saved by the runs. One frame per test video (smallest sha256 of the frame id, independent of
the predictions) and the best / median / worst frames by 5-shot per-image Dice (mean of the 5 draws, different videos,
frames with background only left out); plus the references of the first draw with the IoU per class.
The figures are uploaded to the W&B report by insid3_confronto/report_visivo/publish_wandb.py.

    python scripts/insid3/reports/qualitative_figures.py [--out DIR] [--datasets dsad]
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.insid3 import paths  # noqa: E402
from src.insid3.context import BenchmarkContext, load_manifest  # noqa: E402
from src.insid3.masks import to_metric_resolution  # noqa: E402
from src.insid3.protocols import Cell  # noqa: E402
from src.insid3.results import Run, StudyDataset, find_runs, study_datasets  # noqa: E402
from src.insid3.run_identity import target_file  # noqa: E402
from src.insid3.tables import SHOWN, per_image_dice  # noqa: E402

METHOD, DRAW, DRAWS = "insid3_crf", 0, 5
INK, MUTED, HEAD, RULE = "#1f1f1e", "#555552", "#f3f4f6", "#d9d9d6"
# overlay colours by class index, the same in every figure of a dataset
COLORS = ["#2a78d6", "#ffd23f", "#e8443a", "#19b36b", "#b44be1", "#ff8c1a", "#23d5e8", "#ff6fb5", "#9be22d"]
EXCLUDED = "#8f8f8c"
W, H = 11.69, 8.27
plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})


# ---------------------------------------------------------------- data
class SplitRuns:
    """The runs of one split: which one holds the cells of each N."""

    def __init__(self, runs: list[Run]) -> None:
        self.main = runs[0]
        self._of = {Cell.parse(c).n: r for r in runs for c in r.layout["cells"]}
        if any(r.layout["targets"] != self.main.layout["targets"] for r in runs):
            raise ValueError(f"{self.main.path}: the runs of the split have different frames")

    def of(self, cell: Cell) -> Run:
        return self._of[cell.n]

    def result(self, cell: Cell) -> dict:
        return self.of(cell).results[cell.key()][METHOD]

    def queries(self, cell: Cell) -> dict[str, list[str]]:
        return self.of(cell).layout["queries"][cell.key()]

    def frame_map(self, cell: Cell, frame: str) -> np.ndarray:
        run = self.of(cell)
        with np.load(target_file(run.path, frame)) as data:
            return data["maps"][run.layout["cells"].index(cell.key()), run.layout["methods"].index(METHOD)]

    def image_dice(self, cell: Cell) -> pd.Series:
        """Dice of every frame as the benchmark: mean over the classes present and covered, background included."""
        run = self.of(cell)
        covered = [run.layout["background"]] + [run.layout["class_names"].index(c) for c in self.queries(cell)]
        rows = run.table("image_counts", [METHOD])
        rows = per_image_dice(rows[(rows.cell == cell.key()) & rows.class_id.isin(covered)])
        dice = rows.groupby("frame_id").d.mean()
        if not abs(dice.mean() - self.result(cell)["metrics"]["dice"]) < 1e-3:
            raise ValueError(f"{run.path} {cell.key()}: the Dice of the frames does not give the logged one")
        return dice


def frame_table(split: str, runs: SplitRuns) -> pd.DataFrame:
    """Frames of the split with their Dice in the shown cells and the ranking score."""
    table = runs.main.table("frames")[["frame_id", "group"]].set_index("frame_id")
    for n in SHOWN:
        for draw in range(DRAWS) if n == 5 else [DRAW]:
            table[f"d{draw}_n{n}"] = runs.image_dice(Cell("per_class", draw, n))
        table[f"budget_n{n}"] = runs.image_dice(Cell("frame_budget", DRAW, n))
    counts = runs.main.table("image_counts", [METHOD])
    present = counts[(counts.tp + counts.fn > 0) & (counts.class_id != runs.main.layout["background"])
                     & ~counts.class_id.isin(runs.main.layout["excluded_classes"])]
    return table.assign(split=split, foreground=table.index.isin(set(present.frame_id)),
                        score=table[[f"d{k}_n5" for k in range(DRAWS)]].mean(axis=1))


def choose_frames(frames: pd.DataFrame) -> list[tuple[str, str]]:
    """[(video | best | worst | median, frame id)]."""
    sha = pd.Series([hashlib.sha256(f.encode()).hexdigest() for f in frames.index], index=frames.index)
    order = frames.loc[sha.sort_values().index]
    chosen = [("video", f) for f in order.groupby("group").head(1).sort_values("group").index]
    ranked = frames[frames.foreground].sort_values("score", ascending=False)      # background only: trivially perfect
    middle = (ranked.score - ranked.score.median()).abs().sort_values(kind="stable").index
    used: set[str] = set()
    for kind, candidates in (("best", ranked.index), ("worst", ranked.index[::-1]), ("median", middle)):
        groups: set[str] = set()
        for f in candidates:
            if frames.group[f] not in groups and f not in used:
                groups.add(frames.group[f])
                used.add(f)
                chosen.append((kind, f))
            if len(groups) == 2:
                break
    return chosen


def class_iou(splits: dict[str, SplitRuns], class_names: list[str]) -> tuple[dict, dict]:
    """{N: {class: IoU}} per class (mean of the draws, then of the splits), and for the frame budget
    {N: {class: (mean IoU over the draws that cover it, how many, all the draws)}}."""
    iou, budget = {}, {}
    for n in SHOWN:
        of = lambda p, s: [s.result(Cell(p, k, n))["paper"]["iou"] for k in range(DRAWS)]  # noqa: E731, B023
        iou[n] = pd.concat([pd.DataFrame(of("per_class", s), dtype=float).mean() for s in splits.values()],
                           axis=1).mean(axis=1).to_dict()
        rows = [r for s in splits.values() for r in of("frame_budget", s)]
        t = pd.DataFrame(rows, columns=class_names, dtype=float)
        budget[n] = {c: (float(t[c].mean()), int(sum(c in r for r in rows)), len(rows)) for c in t}
    return iou, budget


def collect(info: StudyDataset) -> dict:
    """Everything the figures of a dataset show."""
    runs = find_runs(paths.RUNS, info.name)
    splits = {s: SplitRuns([r for r in runs if r.split == s]) for s in info.splits}
    context = BenchmarkContext.load(info.name)
    frames = pd.concat([frame_table(s, r) for s, r in splits.items()])
    items = []
    for kind, f in choose_frames(frames):
        row, s = frames.loc[f], context.sample(f)
        r = splits[row.split]
        gt = to_metric_resolution(torch.from_numpy(np.asarray(s["mask"]).astype(np.int64)), context.metric_size).numpy()
        cells = {p: {n: Cell(p, DRAW, n) for n in SHOWN} for p in ("per_class", "frame_budget")}
        items.append({"kind": kind, "frame": f, "group": row.group, "image": np.asarray(s["image"]), "gt": gt,
                      "maps": {n: r.frame_map(c, f) for n, c in cells["per_class"].items()},
                      "dice": {n: float(row[f"d{DRAW}_n{n}"]) for n in SHOWN},
                      "budget_maps": {n: r.frame_map(c, f) for n, c in cells["frame_budget"].items()},
                      "covered": {n: len(r.queries(c)) for n, c in cells["frame_budget"].items()},
                      "budget_dice": {n: float(row[f"budget_n{n}"]) for n in SHOWN}})
        print("  ", kind, f, row.split, round(row.score, 3))
    first = next(iter(splits.values()))
    manifest = load_manifest(paths.MANIFESTS, info.name, info.splits[0])[1]

    def reference(frame: str, **what) -> dict:
        s = context.sample(frame)
        return {**what, "image": np.asarray(s["image"]), "mask": np.asarray(s["mask"])}

    shots = first.queries(Cell("per_class", DRAW, 1))
    budget_refs = manifest["frame_budget"]["draws"][DRAW]["references"][:5]
    iou, budget_iou = class_iou(splits, context.class_names)
    return {"title": info.title, "class_names": context.class_names, "excluded": sorted(context.excluded), "items": items,
            "first_unit": " of fold 0" if len(splits) > 1 else "",
            "refs": [reference(shots[c][0], cls=c) for c in manifest["per_class"]],
            "budget_refs": [reference(r["frame_id"], classes=list(r["classes"])) for r in budget_refs],
            "iou": iou, "budget_iou": budget_iou, "n_queried": len(manifest["per_class"]),
            "n_ranked": int(frames.foreground.sum())}


# ---------------------------------------------------------------- figures
def dec(v, k=3):
    return f"{v:.{k}f}"


def pretty(name):
    return name.replace("_", " ").capitalize() if name.islower() else name


def colour_map(d):
    shown = [i for i in range(1, len(d["class_names"])) if i not in d["excluded"]]
    return {c: COLORS[i] for i, c in enumerate(shown)}


def overlay(image, mask, colours, excluded=(), width=520, alpha=0.55):
    h = round(mask.shape[0] * width / mask.shape[1])
    img = cv2.resize(image, (width, h), interpolation=cv2.INTER_AREA).astype(np.float32)
    m = cv2.resize(mask.astype(np.uint8), (width, h), interpolation=cv2.INTER_NEAREST)
    out = img.copy()
    for c, col in {**colours, **{e: EXCLUDED for e in excluded}}.items():
        sel = (m == c).astype(np.uint8)
        if not sel.any():
            continue
        rgb = np.array(matplotlib.colors.to_rgb(col)) * 255
        out[sel == 1] = (1 - alpha) * img[sel == 1] + alpha * rgb
        edge = sel - cv2.erode(sel, np.ones((3, 3), np.uint8), borderValue=1)
        out[edge == 1] = rgb
    return out.clip(0, 255).astype(np.uint8)


def new_page(title, subtitle=""):
    fig = plt.figure(figsize=(W, H), facecolor="white")
    fig.text(0.04, 0.955, title, fontsize=16, weight="bold", color=INK, va="center")
    if subtitle:
        fig.text(0.04, 0.918, subtitle, fontsize=9, color=MUTED, va="center")
    return fig


def close(fig, path: Path):
    fig.savefig(path, dpi=200)
    im = cv2.imread(str(path))        # trim the white space at the bottom
    last = np.where((im < 250).any(axis=(1, 2)))[0].max()
    cv2.imwrite(str(path), im[:min(im.shape[0], last + 50)])
    plt.close(fig)


def legend(fig, d, y=0.055):
    handles = [Patch(color=c, label=pretty(d["class_names"][i])) for i, c in colour_map(d).items()]
    if any(np.isin(it["gt"], d["excluded"]).any() for it in d["items"]):
        handles.append(Patch(color=EXCLUDED, label="Excluded classes (ground truth only)"))
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(0.5, y), ncol=5, fontsize=8.5, frameon=False,
               handlelength=1.1, columnspacing=1.6)


def grid_page(d, items, title, subtitle, path, tags=None, budget=False):
    """Rows = frames; columns = image, ground truth, INSID3 with 1, 5, 16 references and the frame Dice."""
    fig = new_page(title, subtitle)
    colours = colour_map(d)
    left, right, top, bottom = 0.135, 0.965, 0.865, 0.095
    ratio = items[0]["gt"].shape[0] / items[0]["gt"].shape[1]
    gap_x, rows = 0.008, len(items)
    cw = (right - left - 4 * gap_x) / 5
    ch = cw * W / H * ratio
    step = (top - bottom) / rows
    if ch > step - 0.034:             # room for the line with the Dice
        ch = step - 0.034
        cw = ch * H / W / ratio
    total = 5 * cw + 4 * gap_x
    x0 = left + (right - left - total) / 2
    for j, head in enumerate(["Image", "Ground truth"] + [f"INSID3 {n} frame{'s' * (n > 1)}" if budget else f"INSID3 {n}-shot" for n in SHOWN]):
        fig.text(x0 + j * (cw + gap_x) + cw / 2, top + 0.014, head, ha="center", fontsize=min(10, 10 * cw / 0.108),
                 weight="bold", color=INK)
    for i, it in enumerate(items):
        y = top - i * step - ch
        images = [overlay(it["image"], np.zeros_like(it["gt"]), {}), overlay(it["image"], it["gt"], colours, d["excluded"])]
        images += [overlay(it["image"], it["budget_maps" if budget else "maps"][n], colours) for n in SHOWN]
        for j, im in enumerate(images):
            ax = fig.add_axes([x0 + j * (cw + gap_x), y, cw, ch])
            ax.imshow(im, aspect="auto")
            ax.axis("off")
            if j >= 2:
                n = SHOWN[j - 2]
                text = f"Dice {dec(it['dice'][n])}"
                if budget:
                    text = f"Dice {dec(it['budget_dice'][n])} ({it['covered'][n]}/{d['n_queried']} cl.)"
                fig.text(x0 + j * (cw + gap_x) + cw / 2, y - 0.013, text, ha="center", va="center",
                         fontsize=min(8.5, 8.5 * cw / 0.1) if budget else 8.5, color=INK)
        group = it["group"].replace("_", " ")
        label = group if group.startswith("video") else f"surgery {group}"
        if tags:
            fig.text(x0 - 0.012, y + ch / 2 + 0.013, tags[it["kind"]], ha="right", va="center", fontsize=9.5,
                     weight="bold", color=INK)
        fig.text(x0 - 0.012, y + ch / 2 - (0.012 if tags else 0), label, ha="right", va="center", fontsize=8.5,
                 color=MUTED)
    legend(fig, d)
    close(fig, path)


def class_page(d, path):
    """1-shot references (first draw) and IoU per class."""
    unit = d["first_unit"]
    fig = new_page(f"{d['title']}: references and per-class results",
                   f"Left: the 1-shot references (first draw{unit}), one annotated image per class. "
                   "Right: IoU of each class on the test set.")
    colours = colour_map(d)
    refs = d["refs"]
    ratio = refs[0]["mask"].shape[0] / refs[0]["mask"].shape[1]
    cw, x0, top = 0.172, 0.04, 0.865
    ch = cw * W / H * ratio
    step = ch + 0.038
    for i, r in enumerate(refs):
        c = d["class_names"].index(r["cls"])
        x, y = x0 + (i % 3) * (cw + 0.009), top - (i // 3) * step - ch
        ax = fig.add_axes([x, y, cw, ch])
        ax.imshow(overlay(r["image"], np.where(r["mask"] == c, c, 0), colours), aspect="auto")
        ax.axis("off")
        fig.text(x, y - 0.014, pretty(r["cls"]), fontsize=8.5, color=INK, va="center")
    tx, ty, rh = 0.615, 0.865, 0.043
    fig.patches.append(plt.Rectangle((tx, ty - rh), 0.35, rh, transform=fig.transFigure, color=HEAD, lw=0))
    cols = [tx + 0.215, tx + 0.28, tx + 0.343]
    fig.text(tx + 0.008, ty - rh / 2, "IoU per class", fontsize=9.5, weight="bold", color=INK, va="center")
    for x, n in zip(cols, SHOWN):
        fig.text(x, ty - rh / 2, f"{n}-shot", fontsize=9.5, weight="bold", color=INK, va="center", ha="right")
    present = [c for c in colours if not np.isnan(d["iou"][1].get(d["class_names"][c], np.nan))]
    present.sort(key=lambda c: -d["iou"][16][d["class_names"][c]])
    for i, c in enumerate(present):
        y = ty - rh * (i + 1.5)
        cls = d["class_names"][c]
        fig.patches.append(plt.Rectangle((tx + 0.008, y - 0.008), 0.012, 0.016, transform=fig.transFigure,
                                         color=colours[c], lw=0))
        fig.text(tx + 0.028, y, pretty(cls), fontsize=9.5, color=INK, va="center")
        for x, n in zip(cols, SHOWN):
            fig.text(x, y, dec(d["iou"][n][cls]), fontsize=9.5, color=INK, va="center", ha="right")
        fig.lines.append(plt.Line2D([tx, tx + 0.35], [y - rh / 2] * 2, transform=fig.transFigure, color=RULE, lw=0.8))
    close(fig, path)


def budget_page(d, path):
    """First five frames of the frame-budget references (first draw), coverage and IoU per class."""
    unit = d["first_unit"]
    fig = new_page(f"{d['title']}: frame budget, references and per-class results",
                   f"Left: the first 5 annotated frames (first draw{unit}); with a budget of 1 only frame 1 is used. "
                   "Right: IoU per class and draws in which the class is covered.")
    colours = colour_map(d)
    refs = d["budget_refs"]
    ratio = refs[0]["mask"].shape[0] / refs[0]["mask"].shape[1]
    cw, x0, top = 0.172, 0.04, 0.865
    ch = cw * W / H * ratio
    for i, r in enumerate(refs):
        ids = [d["class_names"].index(c) for c in r["classes"]]
        x, y = x0 + (i % 3) * (cw + 0.009), top - (i // 3) * (ch + 0.038) - ch
        ax = fig.add_axes([x, y, cw, ch])
        ax.imshow(overlay(r["image"], np.where(np.isin(r["mask"], ids), r["mask"], 0), colours), aspect="auto")
        ax.axis("off")
        fig.text(x, y - 0.014, f"Frame {i + 1}: {len(ids)} class{'es' * (len(ids) > 1)}", fontsize=8.5, color=INK,
                 va="center")
    tx, ty, rh, tw = 0.588, 0.865, 0.043, 0.385
    fig.patches.append(plt.Rectangle((tx, ty - rh), tw, rh, transform=fig.transFigure, color=HEAD, lw=0))
    cols = [tx + 0.218, tx + 0.299, tx + 0.38]
    fig.text(tx + 0.008, ty - rh / 2, "IoU (covered)", fontsize=9.5, weight="bold", color=INK, va="center")
    for x, n in zip(cols, SHOWN):
        fig.text(x, ty - rh / 2, f"{n} frame{'s' * (n > 1)}", fontsize=9.5, weight="bold", color=INK, va="center",
                 ha="right")
    present = [c for c in colours if not np.isnan(d["iou"][1].get(d["class_names"][c], np.nan))]
    present.sort(key=lambda c: -d["iou"][16][d["class_names"][c]])
    for i, c in enumerate(present):
        y = ty - rh * (i + 1.5)
        cls = d["class_names"][c]
        fig.patches.append(plt.Rectangle((tx + 0.008, y - 0.008), 0.012, 0.016, transform=fig.transFigure,
                                         color=colours[c], lw=0))
        fig.text(tx + 0.026, y, pretty(cls), fontsize=8.5, color=INK, va="center")
        for x, n in zip(cols, SHOWN):
            v, k, total = d["budget_iou"][n][cls]
            fig.text(x, y, f"{dec(v) if k else '-'} ({k}/{total})", fontsize=8.5, color=INK if k else MUTED,
                     va="center", ha="right")
        fig.lines.append(plt.Line2D([tx, tx + tw], [y - rh / 2] * 2, transform=fig.transFigure, color=RULE, lw=0.8))
    close(fig, path)


def dataset_figures(name: str, d: dict, out: Path) -> int:
    figures = []

    def path(figure: str) -> Path:
        figures.append(figure)
        return out / f"{name}_{figure}.png"

    tags = {"best": "Best", "median": "Median", "worst": "Worst"}
    video = [it for it in d["items"] if it["kind"] == "video"]
    rank = [it for t in tags for it in d["items"] if it["kind"] == t]
    chunks = [video[i:i + 5] for i in range(0, len(video), 5)]
    parts = [f" ({k + 1}/{len(chunks)})" if len(chunks) > 1 else "" for k in range(len(chunks))]
    covered = ("In brackets: classes covered by the annotated frames; the Dice counts only these and the background.")
    class_page(d, path("classes"))
    for k, (chunk, part) in enumerate(zip(chunks, parts)):
        grid_page(d, chunk, f"{d['title']}: one frame per test video{part}",
                  "Frames chosen by a fixed rule on their identifier, without looking at the predictions.", path(f"video{k + 1}"))
    grid_page(d, rank, f"{d['title']}: best, median and worst frames",
              f"Ranked by 5-shot frame Dice, mean of 5 reference draws, over the {d['n_ranked']} test frames with at least "
              "one annotated class.", path("ranked"), tags)
    budget_page(d, path("budget_classes"))
    for k, (chunk, part) in enumerate(zip(chunks, parts)):
        grid_page(d, chunk, f"{d['title']}: frame budget, one frame per test video{part}",
                  f"Same frames as in the per-class section. {covered}", path(f"budget_video{k + 1}"), budget=True)
    grid_page(d, rank, f"{d['title']}: frame budget, best, median and worst frames",
              f"Same frames as in the per-class section (ranked there). {covered}", path("budget_ranked"), tags, budget=True)
    return len(figures)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=paths.REPORTS / "report_visivo" / "figures")
    ap.add_argument("--datasets", nargs="+", default=None, choices=list(study_datasets()))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name, info in study_datasets(args.datasets).items():
        print(name, flush=True)
        print(dataset_figures(name, collect(info), args.out), "figures", flush=True)


if __name__ == "__main__":
    main()
