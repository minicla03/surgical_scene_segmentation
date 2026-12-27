"""INSID3 parameters, encoder families and the single model builder, on CPU with small fake encoders."""
from __future__ import annotations

import pytest
import torch
import torch.nn as nn
from omegaconf import OmegaConf

from src.insid3 import encoders as E
from src.insid3 import model_factory as MF
from src.insid3 import params as P
from src.insid3.calibration import GRIDS


# ---------------------------------------------------------------- parameters
def test_params_from_the_experiment_config():
    cfg = P.load_config("experiment")
    assert P.Insid3Params.from_config(cfg.insid3) == P.Insid3Params() == P.Insid3Params(
        image_size=1024, svd_components=500, tau=0.6, merge_threshold=0.2, crf_size=640, model_size="large")


def test_basis_columns_and_ranks_have_one_implementation():
    assert P.basis_columns(1024, 16, 1024) == 1024 and P.basis_columns(1536, 32, 1024) == 1024
    for columns in (384, 768, 1024):
        assert GRIDS["ext"].ranks(columns) == tuple(P.rank_of_fraction(f, columns) for f in GRIDS["ext"].s_fracs)


@pytest.mark.parametrize("name", sorted(E.ENCODERS))
def test_encoder_configs_hold_the_rank_of_their_fraction(name):
    if not (P.ENCODER_CONFIG_DIR / f"{name}.yaml").exists():
        pytest.skip("not calibrated yet: no preset")
    cfg, spec = P.load_encoder_config(name), E.ENCODERS[name]
    assert cfg.svd_components == P.rank_of_fraction(cfg.s_frac, P.basis_columns(spec.channels, spec.stride, cfg.image_size))
    assert list(cfg.optimistic_on) == list(E.FAMILIES[spec.family].optimistic_on)


def test_encoder_preset_replaces_the_insid3_block():
    cfg, enc = P.load_experiment_config(["dataset=dsad", "encoder=lemonfm_s4", "insid3.tau=0.9"])
    assert cfg.dataset == "dsad" and enc.name == "lemonfm_s4"
    assert OmegaConf.to_container(cfg.insid3) == {k: enc[k] for k in P.ENCODER_KEYS}     # as before: the preset wins
    cfg, enc = P.load_experiment_config(["insid3.tau=0.9"])
    assert enc is None and cfg.insid3.tau == 0.9 and "encoder" not in cfg


# ---------------------------------------------------------------- builder
class _Net(nn.Module):
    """8 channels, stride 4. Train mode scales the input at random, as DINOv3's RoPE augmentation."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 8, kernel_size=4, stride=4)
        self.modes = []

    def get_intermediate_layers(self, x, n=1, reshape=True):  # noqa: ARG002
        self.modes.append(self.training)
        y = self.conv(x) + self.conv.bias.sum() * torch.linspace(0, 1, x.shape[-1] // 4)
        return (y * (1 + torch.rand(y.shape[-2:])) if self.training else y,)


@pytest.fixture
def fake_encoder(monkeypatch):
    nets = []

    def build(name, device="cpu"):  # noqa: ARG001
        net = _Net()
        nets.append(net)
        return E.Encoder(E.EncoderSpec(name, name.split("_")[0], "s", 4, 8, weights=None), net)
    monkeypatch.setattr(E, "build_encoder", build)
    return nets


SMALL = P.Insid3Params(image_size=32, svd_components=3, tau=0.5, merge_threshold=0.1, crf_size=16)


@pytest.mark.parametrize("encoder,basis,train", [("dinov3_x", "official", True), ("dinov3_x", "eval", False),
                                                 ("surgenetxl_x", "official", False)])
def test_mode_of_the_encoder_while_the_basis_is_built(fake_encoder, encoder, basis, train):
    model = MF.build_model(encoder, SMALL, basis=basis, device="cpu", mask_refiner="bilinear")
    assert fake_encoder[0].modes == [train] and not fake_encoder[0].training
    assert model.positional_basis.shape == (8, 3)
    assert (model.tau, model.merge_threshold) == (0.5, 0.1) and not any(p.requires_grad for p in model.parameters())


def test_unknown_basis_is_refused(fake_encoder):
    with pytest.raises(ValueError):
        MF.build_model("dinov3_x", SMALL, basis="other", device="cpu", mask_refiner="bilinear")


def test_calibration_model_has_the_full_basis_and_its_own_seed(fake_encoder):
    torch.manual_seed(123)
    a = MF.build_calibration_model("dinov3_x", image_size=32, device="cpu")
    b = MF.build_calibration_model("dinov3_x", image_size=32, device="cpu")
    assert a.positional_basis.shape == (8, 8) and a.mask_refiner == "bilinear" and not a.resize_to_orig_size
    assert torch.equal(a.positional_basis, b.positional_basis)


def test_calibration_model_can_carry_the_crf(fake_encoder, monkeypatch):
    MF.import_official()
    from utils import refinement
    monkeypatch.setattr(refinement, "init_crf", lambda size, device: (f"crf{size}", 1, 0.5))
    m = MF.build_calibration_model("dinov3_x", image_size=32, device="cpu", crf_size=16)
    assert (m._crf, m._crf_band_px, m._crf_p_core, m._crf_size, m.crf_size) == ("crf16", 1, 0.5, (16, 16), 16)
    assert m.mask_refiner == "bilinear"


def test_official_model_is_built_by_the_official_code(monkeypatch):
    seen = {}

    class _M(nn.Module):
        pass
    monkeypatch.setattr(MF, "import_official", lambda: {"build_insid3": lambda **kw: seen.update(kw) or _M()})
    MF.build_model(None, SMALL, device="cpu")
    assert seen == {"model_size": "large", "image_size": 32, "svd_components": 3, "tau": 0.5, "merge_threshold": 0.1,
                    "mask_refiner": "crf", "crf_size": 16, "resize_to_orig_size": True, "device": "cpu"}
