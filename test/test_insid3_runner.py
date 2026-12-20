"""INSID3 runner pieces on synthetic data (CPU): composition, linear probe, cells, labels, resolution."""
from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from src.insid3.compose import (compose_binary_probes, compose_by_score, compose_insid3, conflict_stats,
                                patch_scores_to_pixels)
from src.insid3.probe import IGNORE, fit_probe, probe_logits, upsample, upsample_matrix
from src.insid3.references import Frame, build_manifest
from src.insid3.bookkeeping import atomic_save_npz, fingerprint_id
from src.insid3.masks import binary_counts, to_metric_resolution
from src.insid3.protocols import Cell, build_cells, protocol
from src.insid3.runner import reference_labels


# ---------------------------------------------------------------- composition
def test_single_claim_takes_class_and_unclaimed_is_background():
    a = torch.zeros(4, 4, dtype=torch.bool)
    a[0, 0] = True
    out = compose_by_score({3: a}, {3: torch.full((4, 4), -5.0)}, background=0)
    assert out[0, 0] == 3 and (out.flatten()[1:] == 0).all()


def test_overlap_goes_to_highest_score_and_ties_to_lowest_id():
    claim = torch.ones(2, 2, dtype=torch.bool)
    s1 = torch.tensor([[0.5, 0.1], [0.3, float("-inf")]])
    s2 = torch.tensor([[0.4, 0.2], [0.3, float("-inf")]])
    out = compose_by_score({2: claim, 1: claim}, {1: s1, 2: s2}, background=0)
    assert out.tolist() == [[1, 2], [1, 1]]


def test_claim_wins_over_unclaimed_higher_score():
    c1 = torch.tensor([[True, False]])
    c2 = torch.tensor([[False, False]])
    out = compose_by_score({1: c1, 2: c2}, {1: torch.tensor([[0.0, 0.0]]), 2: torch.tensor([[9.0, 9.0]])}, 0)
    assert out.tolist() == [[1, 0]]


def test_patch_scores_nearest_mapping():
    s = torch.arange(4.0).reshape(2, 2)
    up = patch_scores_to_pixels(s, (4, 6))
    assert up[0, 0] == 0 and up[0, 5] == 1 and up[3, 0] == 2 and up[3, 5] == 3
    masks = {1: torch.ones(4, 6, dtype=torch.bool), 2: torch.ones(4, 6, dtype=torch.bool)}
    out = compose_insid3(masks, {1: s, 2: 3 - s}, background=0)
    assert out[0, 0] == 2 and out[3, 5] == 1


def test_binary_probe_composition():
    p1 = torch.tensor([[0.9, 0.6, 0.2]])
    p2 = torch.tensor([[0.7, 0.8, 0.4]])
    assert compose_binary_probes({1: p1, 2: p2}, background=0).tolist() == [[1, 2, 0]]


def test_conflict_stats():
    # 4 pixels: p0 claimed by 1 and 2 (gt 1, 1 wins) / p1 by 1 and 2 (gt 2, 1 wins: lost)
    #           p2 by 1 and 2 (gt 3: nobody right) / p3 by 1 only; p2 is not evaluated in the second call
    c1 = torch.tensor([True, True, True, True])
    c2 = torch.tensor([True, True, True, False])
    cmap = torch.tensor([1, 1, 2, 1])
    gt = torch.tensor([1, 2, 3, 1])
    valid = torch.ones(4, dtype=torch.bool)
    assert conflict_stats({1: c1, 2: c2}, cmap, gt, valid) == (3, 1, 1)
    valid[2] = False
    assert conflict_stats({1: c1, 2: c2}, cmap, gt, valid) == (2, 1, 1)
    assert conflict_stats({}, cmap, gt, valid) == (0, 0, 0)


# ---------------------------------------------------------------- probe
def test_upsample_matrix_equals_bilinear_interpolate():
    x = torch.randn(2, 3, 5, 7)
    ref = F.interpolate(x, size=(40, 56), mode="bilinear", align_corners=False)
    got = upsample(x, upsample_matrix(5, 40), upsample_matrix(7, 56))
    assert torch.allclose(ref, got, atol=1e-5)


def _toy(n=2, c=8, h=4, w=4, size=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    centers = F.normalize(torch.randn(3, c, generator=g), dim=1)
    lab_small = torch.randint(0, 3, (n, h, w), generator=g)
    feats = centers[lab_small].permute(0, 3, 1, 2) + 0.05 * torch.randn(n, c, h, w, generator=g)
    labels = F.interpolate(lab_small[:, None].float(), size=(size, size), mode="nearest")[:, 0].to(torch.uint8)
    return F.normalize(feats, dim=1), labels


def test_multiclass_probe_learns_separable_classes_and_is_deterministic():
    feats, labels = _toy()
    fit = fit_probe(feats, labels, binary_class=None, l2=1e-4, max_iter=500)
    assert fit.converged and fit.classes == [0, 1, 2]
    pred = probe_logits(fit, feats[:1], (16, 16)).argmax(0)
    assert (pred == labels[0].long()).float().mean() > 0.9
    again = fit_probe(feats, labels, binary_class=None, l2=1e-4, max_iter=500)
    assert torch.equal(fit.weight, again.weight)


def test_binary_probe_and_ignore():
    feats, labels = _toy()
    labels[0, :8] = IGNORE
    fit = fit_probe(feats, labels, binary_class=1, l2=1e-4, max_iter=500)
    assert fit.binary and fit.weight.shape[0] == 1
    assert fit.info["labelled_pixels"] == int((labels != IGNORE).sum())
    prob = torch.sigmoid(probe_logits(fit, feats[1:], (16, 16))[0])
    assert ((prob > 0.5) == (labels[1] == 1)).float().mean() > 0.9


def test_multiclass_probe_only_outputs_labelled_classes():
    feats, labels = _toy()
    labels[labels == 2] = IGNORE
    fit = fit_probe(feats, labels, binary_class=None, l2=1e-4, max_iter=200)
    assert fit.classes == [0, 1]


# ---------------------------------------------------------------- cells and labels
CLASSES = ["background", "a", "b", "rare"]


def _manifest():
    frames = []
    for g in range(4):
        for t in range(10):
            rare = 0.01 if (g == 0 and t < 3) else 0.0
            frames.append(Frame(len(frames), f"v{g}/f{t:02d}", f"v{g}", f"v{g}", t, (0.5, 0.3, 0.2 * (t % 2), rare)))
    return build_manifest(dataset_name="toy", split_name="s", frames=frames, class_names=CLASSES,
                          evaluable=["a", "b", "rare"], n_list=[1, 2, 4, 8], draws=2, base_seed=1, min_area=0.0005)


def _queries(manifest, cell, class_ids):
    return protocol(cell.protocol).queries(manifest, cell, class_ids)


def test_cell_queries_per_class_short_pool_is_na():
    m = _manifest()
    ids = {n: i for i, n in enumerate(CLASSES)}
    q4 = _queries(m, Cell("per_class", 0, 4), ids)
    assert 3 not in q4 and set(q4) == {1, 2}                # rare has 3 eligible frames < 4
    q2 = _queries(m, Cell("per_class", 0, 2), ids)
    assert len(q2[3]) == 2 and q2[1] == q4[1][:2]


def test_cell_queries_frame_budget_only_classes_in_frames():
    m = _manifest()
    ids = {n: i for i, n in enumerate(CLASSES)}
    q = _queries(m, Cell("frame_budget", 1, 4), ids)
    refs = m["frame_budget"]["draws"][1]["references"][:4]
    for cls, frames in q.items():
        assert frames == tuple(r["frame_id"] for r in refs if CLASSES[cls] in r["classes"])


def test_build_cells_refuses_more_than_manifest():
    with pytest.raises(ValueError):
        build_cells(_manifest(), ["per_class"], 3, [1])
    assert len(build_cells(_manifest(), ["per_class", "frame_budget"], 2, [1, 2])) == 8


def test_reference_labels_ignore_rules():
    mask = np.array([[0, 1], [2, 7]])
    lab = reference_labels(mask, 4, num_classes=4, excluded={2}, allowed=None)
    assert lab[0, 0] == 0 and lab[0, 2] == 1 and lab[2, 0] == IGNORE and lab[2, 2] == IGNORE
    lab = reference_labels(mask, 4, num_classes=4, excluded=set(), allowed={0, 2})
    assert lab[0, 2] == IGNORE and lab[2, 0] == 2


def test_metric_resolution_matches_monai_resize_nearest():
    from monai.transforms import Resize
    m = torch.randint(0, 9, (54, 96))
    ours = to_metric_resolution(m, (24, 42))
    theirs = Resize(spatial_size=(24, 42), mode="nearest")(m[None].float())[0].long()
    assert torch.equal(ours, theirs)


def test_binary_counts_respects_valid():
    pred = torch.tensor([True, True, False, False])
    gt = torch.tensor([True, False, True, False])
    valid = torch.tensor([True, False, True, True])
    assert binary_counts(pred, gt, valid) == (1, 0, 1)


def test_atomic_save_and_fingerprint(tmp_path):
    p = tmp_path / "x.npz"
    atomic_save_npz(p, a=np.arange(3))
    assert np.load(p)["a"].tolist() == [0, 1, 2] and not list(tmp_path.glob("*.tmp*"))
    assert fingerprint_id({"a": 1, "b": [2]}) == fingerprint_id({"b": [2], "a": 1})
