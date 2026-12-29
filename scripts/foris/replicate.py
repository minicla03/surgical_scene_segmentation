"""Numbers of the FoRIS paper with the official ``inference.py`` (1-shot, CRF): ISIC 62.9, Chest X-ray 87.6.

    sbatch --job-name=foris-replicate-isic scripts/insid3/slurm/gpu.sh scripts/foris/replicate.py isic

Only the location of the DINOv3 weights changes (src/foris/model.py). ISIC: the code expects the masks in a folder
``ISIC2018_Task1_Training_GT``; the official download calls it ``..._GroundTruth``: a link gives it the other name.
"""
from __future__ import annotations

import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.foris import model  # noqa: E402
from src.insid3 import paths  # noqa: E402

dataset, extra = sys.argv[1], sys.argv[2:]
data = paths.INSID3_ROOT / "data"
if dataset == "isic":
    links = paths.WORK / "foris/data"
    (links / "ISIC").mkdir(parents=True, exist_ok=True)
    source = (data / "ISIC").resolve()
    for name, target in (("ISIC2018_Task1-2_Training_Input", "ISIC2018_Task1-2_Training_Input"), ("isic", "isic"),
                         ("ISIC2018_Task1_Training_GT", "ISIC2018_Task1_Training_GroundTruth")):
        if not (links / "ISIC" / name).exists():
            (links / "ISIC" / name).symlink_to(source / target)
    data = links
model.import_official()._build_encoder = model.build_encoder
sys.argv = ["inference.py", "--dataset", dataset, "--data-root", str(data), "--exp-name", f"foris-{dataset}",
            "--crf-mask-refinement", "--output-dir", str(paths.WORK / "foris/replication"), *extra]
print(" ".join(sys.argv), flush=True)
runpy.run_path(str(paths.FORIS_ROOT / "inference.py"), run_name="__main__")
