"""Extract the annotated SAR-RARP50 frames from the .avi videos to JPEG files.

Reading a frame with cv2.VideoCapture.set(CAP_PROP_POS_FRAMES) + read() is slow on these videos
(~0.7 s/frame with random access), so the training epoch is limited by the data loading. Here every
video is decoded ONCE, sequentially, and only the frames that have a mask are saved:

    <root>/<split>/<video>/frames/<frame_id>.jpg      (same stem as segmentation/<frame_id>.png)

SARRARP50Dataset uses these files when they exist and falls back to the video otherwise.

Usage:
    python scripts/extract_sarrarp50_frames.py --root /work/tesi_cmininno/dataset/SARRARP50 --workers 8
"""
from __future__ import annotations

import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

cv2.setNumThreads(1)


def extract_video(args: tuple[str, int, bool]) -> tuple[str, int, int, str]:
    """Return (video, n_saved, n_skipped_existing, error). error is '' on success."""
    video_dir_str, quality, overwrite = args
    video_dir = Path(video_dir_str)
    name = f"{video_dir.parent.name}/{video_dir.name}"

    video_path = video_dir / "video_left.avi"
    frames_dir = video_dir / "frames"
    wanted = sorted(int(p.stem) for p in (video_dir / "segmentation").glob("*.png"))
    if not wanted:
        return name, 0, 0, "no masks found"

    frames_dir.mkdir(exist_ok=True)
    todo = [f for f in wanted if overwrite or not (frames_dir / f"{f:09d}.jpg").exists()]
    skipped = len(wanted) - len(todo)
    if not todo:
        return name, 0, skipped, ""

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return name, 0, skipped, f"unable to open {video_path}"

    todo_set = set(todo)
    last = max(todo)
    saved = 0
    try:
        for idx in range(last + 1):
            if idx not in todo_set:
                if not cap.grab():  # decode but skip the BGR conversion
                    return name, saved, skipped, f"video ended at frame {idx}, wanted up to {last}"
                continue
            ok, frame = cap.read()
            if not ok:
                return name, saved, skipped, f"unable to read frame {idx}"
            out = frames_dir / f"{idx:09d}.jpg"
            tmp = out.with_suffix(".tmp.jpg")
            if not cv2.imwrite(str(tmp), frame, [cv2.IMWRITE_JPEG_QUALITY, quality]):
                return name, saved, skipped, f"unable to write {tmp}"
            tmp.replace(out)  # atomic: a killed job never leaves a half-written file
            saved += 1
    finally:
        cap.release()
    return name, saved, skipped, ""


def check_against_seek(video_dir: Path, n: int = 3) -> float:
    """Max mean-abs-diff between saved JPEGs and frames read by seeking (what the old loader did)."""
    files = sorted((video_dir / "frames").glob("*.jpg"))
    picks = [files[i] for i in np.linspace(0, len(files) - 1, min(n, len(files))).astype(int)]
    cap = cv2.VideoCapture(str(video_dir / "video_left.avi"))
    worst = 0.0
    for f in picks:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(f.stem))
        ok, ref = cap.read()
        if not ok:
            raise RuntimeError(f"seek read failed for {f}")
        saved = cv2.imread(str(f))
        worst = max(worst, float(np.abs(ref.astype(np.int16) - saved.astype(np.int16)).mean()))
    cap.release()
    return worst


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", required=True, help="SARRARP50 root (contains train/ val/ ...)")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--quality", type=int, default=95, help="JPEG quality")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    parser.add_argument("--limit", type=int, default=None, help="only the first N videos (smoke test)")
    opts = parser.parse_args()

    root = Path(opts.root)
    video_dirs = sorted(
        d for s in opts.splits if (root / s).is_dir()
        for d in (root / s).iterdir()
        if d.is_dir() and d.name.startswith("video_") and (d / "segmentation").is_dir()
    )
    if opts.limit:
        video_dirs = video_dirs[: opts.limit]
    if not video_dirs:
        print(f"No videos found under {root}", file=sys.stderr)
        return 1

    print(f"{len(video_dirs)} videos, {opts.workers} workers", flush=True)
    jobs = [(str(d), opts.quality, opts.overwrite) for d in video_dirs]
    failures = []
    total = 0
    with Pool(opts.workers) as pool:
        for i, (name, saved, skipped, err) in enumerate(pool.imap_unordered(extract_video, jobs), 1):
            total += saved
            status = f"ERROR: {err}" if err else "ok"
            print(f"[{i}/{len(jobs)}] {name}: saved {saved}, already present {skipped} -> {status}", flush=True)
            if err:
                failures.append(name)

    print(f"Done: {total} frames written, {len(failures)} failed videos {failures}", flush=True)
    if failures:
        return 1

    diff = max(check_against_seek(d) for d in video_dirs[:3])
    print(f"Sanity check vs. seek-read frames: max mean abs diff = {diff:.3f} (0-255 scale)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
