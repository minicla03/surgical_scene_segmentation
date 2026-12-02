"""Mirror a SAR-RARP50 validation plan on disk: validation surgeries in val/, the rest in train/.

The training does not need this (it reads the plan, src/datasets/holdout.py); it only makes the
folders match the split. Every folder of a surgery moves together (video_29_1 and video_29_2,
plus the original video_XX.zip if present). test/ is never touched.

    python scripts/organize_sarrarp50_folders.py --dry-run     # show the moves
    python scripts/organize_sarrarp50_folders.py               # apply them
    python scripts/organize_sarrarp50_folders.py --undo        # everything back to train/

A ``val`` symlink (old layout, pointing to test/) is removed first. Every applied move is
appended to <root>/splits/folder_moves.log.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.datasets.sarrarp50_dataset import surgery_of  # noqa: E402


def entries(folder: Path) -> list[Path]:
    """Video folders and video zips of a split folder."""
    if not folder.is_dir():
        return []
    return sorted(
        p for p in folder.iterdir()
        if p.name.startswith("video_") and (p.is_dir() or p.suffix == ".zip")
    )


def surgery_of_entry(path: Path) -> str:
    return surgery_of(path.name[:-4] if path.suffix == ".zip" else path.name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default="/work/tesi_cmininno/dataset/SARRARP50")
    parser.add_argument("--plan", default=None, help="default: <root>/splits/holdout_val20_seed42.json")
    parser.add_argument("--undo", action="store_true", help="move every video back to train/")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    root = Path(args.root)
    train, val, test = root / "train", root / "val", root / "test"
    plan_path = Path(args.plan) if args.plan else root / "splits" / "holdout_val20_seed42.json"

    if args.undo:
        val_surgeries: set[str] = set()
    else:
        plan = json.loads(plan_path.read_text())
        val_surgeries = set(plan["validation"])
        known = set(plan["group_ids"])

    moves: list[tuple[Path, Path]] = []
    if val.is_symlink():
        target = val.resolve()
        if target != test.resolve():
            sys.exit(f"{val} is a link to {target}, not to {test}: not touching it.")
        print(f"remove symlink {val} -> {target}")
    elif val.exists() and not val.is_dir():
        sys.exit(f"{val} exists and is not a folder.")

    current = entries(train) + ([] if val.is_symlink() else entries(val))
    found = {surgery_of_entry(p) for p in current}
    if not args.undo and found != known:
        sys.exit(f"Surgeries on disk {sorted(found ^ known)} differ from the plan {plan_path}.")

    for path in current:
        dest_dir = val if surgery_of_entry(path) in val_surgeries else train
        if path.parent != dest_dir:
            dest = dest_dir / path.name
            if dest.exists():
                sys.exit(f"{dest} already exists.")
            moves.append((path, dest))

    for src, dest in moves:
        print(f"{'would move' if args.dry_run else 'move'} {src.relative_to(root)} -> {dest.relative_to(root)}")
    if not moves:
        print("Nothing to move: the folders already match.")
    if args.dry_run:
        return

    if val.is_symlink():
        val.unlink()
    if val_surgeries:
        val.mkdir(exist_ok=True)
    # renames inside the same filesystem: no data is copied, no quota is needed
    for src, dest in moves:
        shutil.move(str(src), str(dest))
    lines = [f"# {datetime.now().isoformat(timespec='seconds')} "
             f"{'undo' if args.undo else plan_path.name}"] + [f"{a} -> {b}" for a, b in moves]
    log = root / "splits" / "folder_moves.log"
    try:
        log.parent.mkdir(exist_ok=True)
        with log.open("a") as handle:
            handle.write("\n".join(lines) + "\n")
    except OSError as exc:   # e.g. quota exceeded: the moves are done, only the log is lost
        print(f"\n[warning] could not write {log} ({exc}); moves done:\n" + "\n".join(lines))
    if args.undo and val.is_dir() and not any(val.iterdir()):
        val.rmdir()

    print(f"\ntrain/: {len({surgery_of_entry(p) for p in entries(train)})} surgeries, "
          f"val/: {len({surgery_of_entry(p) for p in entries(val)})}, "
          f"test/: {len({surgery_of_entry(p) for p in entries(test)})}")


if __name__ == "__main__":
    main()
