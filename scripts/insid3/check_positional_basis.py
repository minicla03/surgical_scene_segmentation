"""Is the rank-500 positional subspace of INSID3 well determined? (follow-up of check_encoders.py)

The official basis (``INSID3._build_positional_basis``) and ours (``encoders.positional_basis``) give identical
features but projectors of rank 500 that differ by up to 0.06. This prints the singular values of the
constant-image features around the cut and repeats the official computation, to tell numerical
non-uniqueness (a near-degenerate spectrum at 500, or a rank below 500) from a code difference.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.insid3 import encoders as E  # noqa: E402
from src.insid3 import fast as fast_mod  # noqa: E402

out = {}
model = fast_mod.build_official_model(model_size="large", image_size=1024, mask_refiner="bilinear")
off1 = model.positional_basis.float().clone()
off2 = model._build_positional_basis(model.device).float()
enc = E.build_encoder("dinov3_l")
ours = E.positional_basis(enc, 1024)[:, :500].float()

x = torch.zeros(1, 3, 1024, 1024, device="cuda")
mean = torch.tensor(E.IMAGENET_MEAN, device="cuda").view(1, 3, 1, 1)
std = torch.tensor(E.IMAGENET_STD, device="cuda").view(1, 3, 1, 1)
f = F.normalize(enc((x - mean) / std, autocast=False).float(), dim=1)[0].reshape(1024, -1)
e = f - f.mean(dim=1, keepdim=True)
sv = torch.linalg.svdvals(e.double()).cpu()


def proj(q):
    return q @ q.T


out["official_vs_official_rebuild"] = (proj(off1) - proj(off2)).abs().max().item()
out["official_vs_ours"] = (proj(off1) - proj(ours)).abs().max().item()
out["sv_rel_490_510"] = (sv[490:511] / sv[0]).tolist()
out["sv_gap_500"] = float((sv[499] - sv[500]) / sv[0])
out["numerical_rank_1e-6"] = int((sv / sv[0] > 1e-6).sum())
out["numerical_rank_1e-4"] = int((sv / sv[0] > 1e-4).sum())
out["energy_first_500"] = float((sv[:500] ** 2).sum() / (sv ** 2).sum())
out["principal_angles_deg_max"] = float(torch.rad2deg(torch.acos(
    torch.linalg.svdvals(off1.T @ ours).clamp(max=1).min())).item())
print(json.dumps(out, indent=1))
