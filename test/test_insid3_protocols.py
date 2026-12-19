"""Cells and the protocol registry: one class per protocol, used by runner, evaluation and latency."""
from __future__ import annotations

import pytest
import torch

from src.insid3.compose import compose_binary_probes
from src.insid3.probe import ProbeFit, probe_logits
from src.insid3.protocols import Cell, protocol, register
from test.test_insid3_runner import CLASSES, _manifest

IDS = {n: i for i, n in enumerate(CLASSES)}


def test_cell_key_round_trip():
    c = Cell("per_class", 2, 8)
    assert c.key() == "per_class/d2/n8" and Cell.parse("per_class/d2/n8") == c
    with pytest.raises(ValueError):
        Cell.parse("per_class/2/n8")


def test_unknown_protocol():
    with pytest.raises(ValueError, match="other"):
        protocol("other")


def test_a_new_protocol_is_one_class():
    base = type(protocol("per_class"))

    @register("only_class_a")
    class OnlyA(base):
        label = "only-a"

        def queries(self, manifest, cell, class_ids):
            q = super().queries(manifest, cell, class_ids)
            return {c: r for c, r in q.items() if c == 1}
    try:
        assert set(protocol("only_class_a").queries(_manifest(), Cell("only_class_a", 0, 2), IDS)) == {1}
    finally:
        from src.insid3 import protocols
        del protocols.PROTOCOLS["only_class_a"]


def test_probe_jobs():
    m = _manifest()
    cell = Cell("per_class", 0, 2)
    p = protocol("per_class")
    q = p.queries(m, cell, IDS)
    assert p.probe_jobs(m, cell, q, IDS, background=0) == {f"{cell.key()}/c{c}": (r, c, None) for c, r in q.items()}
    cell = Cell("frame_budget", 1, 4)
    p = protocol("frame_budget")
    jobs = p.probe_jobs(m, cell, p.queries(m, cell, IDS), IDS, background=0)
    refs = m["frame_budget"]["draws"][1]["references"][:4]
    assert jobs == {cell.key(): (tuple(r["frame_id"] for r in refs), None,
                                 {r["frame_id"]: {0} | {IDS[c] for c in r["classes"]} for r in refs})}


def _fit(n_out, classes, binary):
    g = torch.Generator().manual_seed(0)
    return ProbeFit(weight=torch.randn(n_out, 6, generator=g), bias=torch.zeros(n_out), classes=classes,
                    binary=binary, converged=True, iterations=1, loss=0.0, info={})


def test_probe_prediction_of_both_protocols():
    feat, size, dev = torch.randn(1, 6, 4, 4), (8, 8), torch.device("cpu")
    cell, queries = Cell("per_class", 0, 1), {1: ("a",), 2: ("b",)}
    probes = {f"{cell.key()}/c{c}": _fit(1, [c], True) for c in queries}
    p = protocol("per_class")
    scores = p.probe_scores(p.cell_probes(probes, cell, queries), feat, size)
    expected = {c: torch.sigmoid(probe_logits(probes[f"{cell.key()}/c{c}"], feat, size)[0]) for c in queries}
    assert all(torch.equal(scores[c], expected[c]) for c in queries)
    cmap = p.probe_compose(p.cell_probes(probes, cell, queries), scores, 0, size, dev)
    assert torch.equal(cmap, compose_binary_probes(expected, 0))
    claims = p.probe_claims(scores, cmap, queries)
    assert all(torch.equal(claims[c], expected[c] > 0.5) for c in queries) and p.probe_claims_overlap

    cell, p = Cell("frame_budget", 0, 1), protocol("frame_budget")
    fit = _fit(3, [0, 2, 3], False)
    got = p.cell_probes({cell.key(): fit}, cell, queries)
    scores = p.probe_scores(got, feat, size)
    cmap = p.probe_compose(got, scores, 0, size, dev)
    assert torch.equal(cmap, torch.tensor([0, 2, 3])[probe_logits(fit, feat, size).argmax(dim=0)])
    assert torch.equal(p.probe_claims(scores, cmap, queries)[2], cmap == 2) and not p.probe_claims_overlap


@pytest.mark.parametrize("name", ["per_class", "frame_budget"])
def test_cell_without_queries_is_background(name):
    p, cell = protocol(name), Cell(name, 0, 1)
    probes = p.cell_probes({}, cell, {})
    scores = p.probe_scores(probes, torch.randn(1, 6, 4, 4), (8, 8))
    assert (p.probe_compose(probes, scores, 5, (8, 8), torch.device("cpu")) == 5).all()


def test_reference_rows():
    m = _manifest()
    rows = list(protocol("per_class").reference_rows(m, draw=0, n=8, cap=4))
    assert [r["label"] for r in rows] == ["a"] * 4 + ["b"] * 4                      # rare: fewer than 8 frames
    assert all(r["classes"] == [r["label"]] and r["area"] > 0 for r in rows)
    rows = list(protocol("frame_budget").reference_rows(m, draw=1, n=4, cap=4))
    refs = m["frame_budget"]["draws"][1]["references"][:4]
    assert [(r["label"], r["reference"]["frame_id"], r["area"], r["classes"]) for r in rows] == \
        [(", ".join(sorted(x["classes"])), x["frame_id"], float(sum(x["classes"].values())), list(x["classes"]))
         for x in refs]
