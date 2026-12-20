"""Benchmark context and evaluated-pixel masks. Pinned values computed with the code at 32925ec."""
from __future__ import annotations

import hashlib
import json

import pytest
import torch

from src.insid3 import paths
from src.insid3.context import BenchmarkContext, benchmark_cfg, load_manifest, split_fold
from src.insid3.masks import binary_counts, to_metric_resolution, valid_mask
from src.insid3.protocols import build_cells, protocol

pytestmark = pytest.mark.skipif(not paths.MANIFESTS_N5.exists(), reason="datasets and manifests not on this machine")


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


# dataset, split, classes, excluded, metric size, split arguments, {set: (frames, ids)}, N=5 manifest queries
PINNED = json.loads("""[
 ["dsad", "official", 8, [], [384, 480], "7fb8d985cc18cf2c",
  {"val": [202, "565cd5621c05a704"], "test": [365, "6fc00dff83fc38b5"]}, "b492a64fcd64db64"],
 ["sarrarp50", "official", 10, [], [384, 672], "ae161fcc8c324bdf",
  {"val": [2604, "24b2bf2e9269aedb"], "test": [3252, "6e127bf6519223ad"]}, "baee4e29c2c1ae55"]
]""")
PINNED_CHOLEC = json.loads("""[
 ["cholec_seg8k", "fold0", 13, [7, 8, 11, 12], null, "e0aea5f20694e9f1", {"val": [1040, "5097811457baf5c4"], "test": [1680, "0dbe046ccb0e01f0"]}, "0574a30d231f0ab0"],
 ["cholec_seg8k", "fold1", 13, [7, 8, 11, 12], null, "9ee482600f23b40b", {"val": [1120, "fb467dca6dc435b5"], "test": [1440, "02a0201c3a4c20e8"]}, "45f8cbb10dbd585e"],
 ["cholec_seg8k", "fold2", 13, [7, 8, 11, 12], null, "3d6604251da4762a", {"val": [800, "e9b92aa7d85d4917"], "test": [1440, "2c0e80512ba563fd"]}, "d745b1c475fa91bb"],
 ["cholec_seg8k", "fold3", 13, [7, 8, 11, 12], null, "66d6431a6253e902", {"val": [880, "e31abefe8b738195"], "test": [1360, "f1f35719959a092a"]}, "02f50e2b3a7145e6"]
]""")


@pytest.fixture(scope="module")
def contexts():
    return {}


@pytest.mark.parametrize("pin", PINNED + [pytest.param(p, marks=pytest.mark.slow) for p in PINNED_CHOLEC],   # reads every mask
                         ids=lambda p: f"{p[0]}-{p[1]}")
def test_context_and_queries_equal_the_old_code(contexts, pin):
    dataset, split, k, excluded, metric_size, kwargs, sets, queries = pin
    base = contexts.setdefault(dataset, BenchmarkContext.load(dataset))
    ctx = base.with_split(split)
    assert len(ctx.class_names) == k and sorted(ctx.excluded) == excluded and ctx.background == 0
    assert ctx.metric_size == (tuple(metric_size) if metric_size else None)
    assert _sha(json.dumps(ctx.split_kwargs, default=str, sort_keys=True)) == kwargs
    for name, (n, digest) in sets.items():
        ids = [ctx.frame_id(i) for i in ctx.by_frame_id(ctx.evaluated_indices(name))]
        assert (len(ids), _sha("\n".join(ids))) == (n, digest)
    _, manifest = load_manifest(paths.MANIFESTS_N5, dataset, split, split_kwargs=ctx.split_kwargs)
    out = []
    for c in build_cells(manifest, ["per_class", "frame_budget"], 5, [1, 2, 4, 5, 8, 16]):
        p = protocol(c.protocol)
        q = p.queries(manifest, c, ctx.class_ids)
        frames = p.reference_frames(manifest, c, q) if c.protocol == "frame_budget" else []
        out.append([c.key(), [[k_, list(v)] for k_, v in q.items()], frames])
    assert _sha(json.dumps(out)) == queries


def test_splits_of_a_dataset():
    assert split_fold("official") is None and split_fold("fold3") == 3
    with pytest.raises(ValueError):
        split_fold("test")


def test_manifest_of_other_arguments_is_refused():
    with pytest.raises(RuntimeError, match="other split arguments"):
        load_manifest(paths.MANIFESTS, "dsad", "official", split_kwargs={"strategy": "other"})
    with pytest.raises(RuntimeError, match="not the manifest"):
        load_manifest(paths.MANIFESTS, "dsad", "official", sha256="0" * 64)


def test_config_without_a_dataset_still_gives_the_wandb_project():
    assert benchmark_cfg().logging.wandb.project == benchmark_cfg("dsad").logging.wandb.project


def test_valid_mask_is_the_class_range_minus_the_excluded():
    gt = torch.tensor([[-1, 0, 1], [2, 3, 255]])
    assert valid_mask(gt, 4, {2}).tolist() == [[False, True, True], [False, True, False]]
    assert valid_mask(gt, 4, []).sum() == 4


def test_masks_helpers():
    pred, gt = torch.tensor([True, True, False, False]), torch.tensor([True, False, True, False])
    assert binary_counts(pred, gt, torch.tensor([True, False, True, True])) == (1, 0, 1)
    m = torch.arange(16).reshape(4, 4)
    assert to_metric_resolution(m, None) is m and to_metric_resolution(m, (2, 2)).tolist() == [[0, 2], [8, 10]]
