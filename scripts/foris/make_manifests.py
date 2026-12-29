"""Write the reference manifests of the FoRIS runs (src/foris/manifests.py).   python scripts/foris/make_manifests.py"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.foris.manifests import cells_of, select  # noqa: E402
from src.insid3 import paths  # noqa: E402

N_LIST = [1, 5, 16]

for path in sorted(paths.INCISE_MANIFESTS.glob("*/*.json")):
    manifest = select(json.loads(path.read_text()), json.loads((paths.MANIFESTS_N5 / path.name).read_text()), N_LIST)
    out = paths.FORIS_MANIFESTS / path.parent.name / path.name
    out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(manifest, indent=1)
    if out.exists() and out.read_text() != text:
        raise SystemExit(f"{out} exists with another content")
    out.write_text(text)
    print(out, len(cells_of(manifest)), "cells")
