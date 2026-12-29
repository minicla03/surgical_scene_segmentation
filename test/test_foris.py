"""FoRIS integration on CPU with a small random encoder: the stored results must not change the official masks."""
from __future__ import annotations

import copy

import numpy as np
import pytest
import torch
from PIL import Image

from src.insid3 import paths

pytestmark = pytest.mark.skipif(not (paths.FORIS_ROOT / "models/foris.py").exists(), reason="official FoRIS not here")
SIZE, PATCH, CHANNELS = 256, 16, 32


class ToyEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.conv = torch.nn.Conv2d(3, CHANNELS, PATCH, PATCH)

    def get_intermediate_layers(self, x, n=1, reshape=True):
        return [self.conv(x)]


@pytest.fixture(scope="module")
def fast():
    from src.foris.fast import FastFoRIS
    from src.foris.model import import_official
    model = import_official().foris.FoRIS(encoder=ToyEncoder(), image_size=SIZE, svd_components=4, device="cpu")
    return FastFoRIS(model.eval())


def _frame(seed: int):
    rng = np.random.RandomState(seed)
    low = rng.randint(0, 255, (6, 8, 3), dtype=np.uint8)
    image = Image.fromarray(low).resize((160, 120), Image.BICUBIC)
    mask = np.zeros((120, 160), dtype=bool)
    y, x = rng.randint(0, 60), rng.randint(0, 80)
    mask[y:y + 50, x:x + 60] = True
    return image, torch.from_numpy(mask)


def _official(model, refs, target):
    for image, mask in refs:
        model.set_reference(image, mask)
    model.set_target(target)
    return model.segment()


def test_masks_are_those_of_the_official_segment(fast):
    refs = [_frame(s) for s in range(5)]
    loaded = [fast.load_reference(*r) for r in refs]
    features = fast.encode(torch.stack([i for i, _ in loaded]))
    masks = torch.stack([m for _, m in loaded])
    for t in (10, 11):
        image = _frame(t)[0]
        target = fast.prepare_target(image)
        for idx in ([0], [1], [0, 1, 2], [4, 3, 2, 1, 0], [0]):
            got = fast.predict(target, features[idx], masks[idx])
            want = _official(fast.model, [refs[i] for i in idx], image)
            assert torch.equal(got.masks["bilinear"], want), (t, idx)
            assert got.masks["bilinear"].shape == (120, 160) and got.debiased == fast.model.should_debiass
    assert fast.memo.count["same input"] > 0 and fast.memo.count["same up to rounding"] > 0
    assert fast.memo.largest_rounding <= fast.memo.ROUNDING


def test_the_official_model_is_left_as_it_was(fast):
    assert not {"_extract_features", "_binarize_response"} & set(vars(fast.model))
    assert fast.module.agglomerative_clustering is fast.memo.function
    assert fast.model._ref_images is None and fast.model._tgt_image is None


def test_cluster_memo():
    from src.foris.fast import ClusterMemo
    calls = []

    def cluster(X, tau):
        calls.append(X.shape)
        return torch.arange(len(X))
    memo = ClusterMemo(cluster)
    memo.new_target(50)
    x, ref = torch.randn(50, 8), torch.randn(30, 8)
    memo(x, 0.6), memo(x.clone(), 0.6), memo(x + 1e-8, 0.6)
    assert len(calls) == 1
    memo(x + 1e-3, 0.6), memo(x, 0.5), memo(x[:, [1, 0, 2, 3, 4, 5, 6, 7]], 0.6)
    assert len(calls) == 4
    memo(ref, 0.6), memo(ref + 1e-8, 0.6)                 # rounding is accepted for the target only
    assert len(calls) == 6
    memo.new_target(50)
    memo(ref, 0.6)
    assert len(calls) == 6                                # reference lists are kept,
    memo(x, 0.6)
    assert len(calls) == 7                                # targets are not


def _manifests():
    ref = lambda i: {"frame_id": f"f{i}", "group": "g", "video_repeat": False, "classes": {"A": 0.1}}  # noqa: E731
    base = {"dataset": "d", "split": "fold0", "split_kwargs": {}, "pool_groups": ["g"]}
    draws = [{"draw": r, "references": [ref(10 * r + i) for i in range(16)], "available_n": [1, 5, 16]} for r in range(5)]
    main = {**base, "per_class": {"A": {"draws": draws}}, "frame_budget": {"draws": draws}, "config": {"draws": 5}}
    inc = {**base, "per_class": {}, "config": {"draws": 6, "n_list": [1, 5, 10, 16], "evaluable_classes": ["A"]},
           "script": "s", "target_group": "v",
           "selection": [{"strategy": "coverage_incise", "rep": 0}] + [{"strategy": "random", "rep": r} for r in range(5)],
           "frame_budget": {"draws": [{"draw": 0, "references": [ref(100 + i) for i in range(16)],
                                       "available_n": [1, 5, 16]}] + draws}}
    return main, inc


def test_manifest():
    from src.foris.manifests import cells_of, select, strategy_of
    from src.insid3.protocols import protocol
    main, inc = _manifests()
    m = select(inc, main, [1, 5, 16])
    cells = cells_of(m)
    assert len(cells) == 6 * 3
    for c in cells:
        refs = protocol(c.protocol).queries(m, c, {"A": 1})[1]
        s, r = strategy_of(c, m["selection"])
        assert refs[0] == ("f100" if s == "coverage_incise" else f"f{10 * r}") and len(refs) == c.n
    wrong = copy.deepcopy(inc)
    wrong["frame_budget"]["draws"][3]["references"][2]["frame_id"] = "other"
    with pytest.raises(ValueError, match="random list 2"):
        select(wrong, main, [1, 5, 16])


def test_group_is_text():
    """DSAD surgeries are called 02, 07, 11: they must not become numbers."""
    from foris_experiment import load_config
    for g in ("02", "11", "video_41"):
        assert load_config(["dataset=dsad", "split=official", f"group={g}", "limit_targets=2"]).group == g
