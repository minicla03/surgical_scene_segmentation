"""Create (or check) the SAR-RARP50 validation split carved out of the training surgeries.

The official test set (test/, video_41 ... video_50) is not touched. A fraction of the 40
training surgeries (video_XX_1 / video_XX_2 kept together) becomes the validation, balanced on
the pixel share of every class (src/datasets/holdout.py).

Writes, in --split-dir (default <root>/splits):
    holdout_val<ratio%>_seed<seed>.json   the plan read by the training (data.split.validation)
    holdout_val<ratio%>_seed<seed>.csv    per-class pixel share in all / train / validation

Run it once before the trainings (they load the JSON; without it, every job would read the
13k training masks itself):

    python scripts/make_sarrarp50_split.py                      # 20%, seed 42
    python scripts/make_sarrarp50_split.py --ratio 0.15         # another split, another file
    python scripts/make_sarrarp50_split.py --recompute          # overwrite an existing plan
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.datasets.sarrarp50_dataset import SARRARP50Dataset  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default="/work/tesi_cmininno/dataset/SARRARP50")
    parser.add_argument("--ratio", type=float, default=0.2, help="fraction of training surgeries in validation")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-restarts", type=int, default=50)
    parser.add_argument("--min-pixel-pct", type=float, default=0.0,
                        help="classes below this %% of the pixels are not balanced (0 = all)")
    parser.add_argument("--size-weight", type=float, default=0.5)
    parser.add_argument("--split-dir", default=None, help="default: <root>/splits")
    parser.add_argument("--workers", type=int, default=8, help="threads reading the masks")
    parser.add_argument("--recompute", action="store_true", help="overwrite an existing plan")
    args = parser.parse_args()

    dataset = SARRARP50Dataset(root=args.root)
    plan, path = dataset.holdout_plan(
        val_ratio=args.ratio,
        seed=args.seed,
        n_restarts=args.n_restarts,
        balance_min_pixel_pct=args.min_pixel_pct,
        size_weight=args.size_weight,
        split_dir=args.split_dir,
        workers=args.workers,
        recompute=args.recompute,
    )

    table = plan.distribution_table()
    csv_path = path.with_suffix(".csv")
    table.to_csv(csv_path, index=False)
    csv_path.chmod(0o664)

    groups = plan.groups()
    summary = plan.summary()
    print(f"\nPlan : {path}\nTable: {csv_path}")
    print(f"\nValidation surgeries ({len(groups['validation'])}): {groups['validation']}")
    print(
        f"Frames: train {summary['frames_train']}, validation {summary['frames_validation']} "
        f"({summary['frames_validation_pct']:.1f}%)"
    )
    print(
        f"Pixel-share deviation of the validation (relative, balanced classes): "
        f"mean {summary['mean_abs_rel_dev_pct']:.1f}%, max {summary['max_abs_rel_dev_pct']:.1f}%\n"
    )
    with_pct = table.assign(**{
        "all %": table["pixel_pct_all"].round(3),
        "train %": table["pixel_pct_train"].round(3),
        "val %": table["pixel_pct_validation"].round(3),
        "rel dev %": table["validation_rel_dev_pct"].round(1),
    })
    print(with_pct[["class", "all %", "train %", "val %", "rel dev %",
                    "groups_train", "groups_validation", "evaluable"]].to_string(index=False))


if __name__ == "__main__":
    main()
