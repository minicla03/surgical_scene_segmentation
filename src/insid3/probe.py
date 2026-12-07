"""Linear-probe control on the frozen DINOv3 features of INSID3 (design doc, section 8.3).

A 1x1 convolution on the L2-normalised (not debiased) patch features, trained on exactly the
references INSID3 receives for one (protocol, N, draw[, class]):

- binary probe (per-class protocol): one logit, class c against everything else;
- multi-class probe (frame-budget protocol): one logit per class present in the N frames.

Loss: pixel cross-entropy on the logits upsampled bilinearly to the reference mask resolution
(1024x1024), mean over the labelled pixels, plus ``l2 / 2 * ||W||^2`` (bias not penalised). No
class weights. Optimiser: full-batch L-BFGS with strong-Wolfe line search, run to convergence; the
problem is convex. Pixels labelled ``IGNORE`` (excluded classes, labels outside the class range)
do not enter the loss.

The bilinear upsampling is written as two fixed matrices (``upsample_matrix``), equal to
``F.interpolate(mode="bilinear", align_corners=False)``: unlike the interpolate backward on CUDA
(atomic adds), matrix products give the same weights on every run.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

IGNORE = 255


def upsample_matrix(n_in: int, n_out: int, device=None, dtype=torch.float32) -> torch.Tensor:
    """(n_out, n_in) matrix R with R @ x == 1-D bilinear interpolation (align_corners=False)."""
    eye = torch.eye(n_in, device=device, dtype=dtype).unsqueeze(0)          # (1, n_in, n_in): rows = basis
    up = F.interpolate(eye, size=n_out, mode="linear", align_corners=False)  # (1, n_in, n_out)
    return up[0].T.contiguous()


def upsample(logits: torch.Tensor, ry: torch.Tensor, rx: torch.Tensor) -> torch.Tensor:
    """(..., h, w) -> (..., H, W) with the matrices of ``upsample_matrix``."""
    return ry @ logits @ rx.T


@dataclass
class ProbeFit:
    weight: torch.Tensor            # (K, C)
    bias: torch.Tensor              # (K,)
    classes: list[int]              # dataset class id of every output (binary: [c])
    binary: bool
    iterations: int
    converged: bool
    loss: float
    info: dict = field(default_factory=dict)

    def state(self) -> dict:
        return {"weight": self.weight.cpu(), "bias": self.bias.cpu(), "classes": list(self.classes),
                "binary": self.binary, "iterations": self.iterations, "converged": self.converged,
                "loss": self.loss, "info": dict(self.info)}

    @classmethod
    def from_state(cls, state: dict) -> "ProbeFit":
        return cls(weight=state["weight"], bias=state["bias"], classes=list(state["classes"]),
                   binary=bool(state["binary"]), iterations=int(state["iterations"]),
                   converged=bool(state["converged"]), loss=float(state["loss"]), info=dict(state.get("info", {})))


def fit_probe(features: torch.Tensor, labels: torch.Tensor, *, binary_class: int | None, l2: float,
              max_iter: int = 1000, tolerance_grad: float = 1e-6, tolerance_change: float = 1e-10,
              history_size: int = 20) -> ProbeFit:
    """Fit one probe.

    ``features``: (N, C, h, w) float32. ``labels``: (N, H, W) uint8 class ids, ``IGNORE`` = not
    labelled. ``binary_class``: class of the binary probe, or None for the multi-class probe over
    the classes present in ``labels``.
    """
    device = features.device
    n, c, h, w = features.shape
    big_h, big_w = labels.shape[-2:]
    ry, rx = upsample_matrix(h, big_h, device), upsample_matrix(w, big_w, device)
    valid = labels != IGNORE
    if not bool(valid.any()):
        raise ValueError("no labelled pixel in the references")
    x = features.permute(0, 2, 3, 1).reshape(-1, c)                          # (N*h*w, C)

    if binary_class is not None:
        classes = [int(binary_class)]
        target = (labels == binary_class).float()
        k = 1
    else:
        classes = sorted(int(v) for v in torch.unique(labels[valid]).tolist())
        lut = torch.full((256,), -1, dtype=torch.long, device=device)
        lut[torch.tensor(classes, device=device)] = torch.arange(len(classes), device=device)
        target = lut[labels.long()]                                           # -1 where ignored
        k = len(classes)

    weight = torch.zeros(k, c, device=device, requires_grad=True)
    bias = torch.zeros(k, device=device, requires_grad=True)
    opt = torch.optim.LBFGS([weight, bias], lr=1.0, max_iter=max_iter, tolerance_grad=tolerance_grad,
                            tolerance_change=tolerance_change, history_size=history_size,
                            line_search_fn="strong_wolfe")
    count = valid.sum()

    def objective() -> torch.Tensor:
        logits = (x @ weight.T + bias).reshape(n, h, w, k).permute(0, 3, 1, 2)   # (N, K, h, w)
        up = upsample(logits, ry, rx)                                             # (N, K, H, W)
        if binary_class is not None:
            pix = F.binary_cross_entropy_with_logits(up[:, 0], target, reduction="none")
            data = (pix * valid).sum() / count
        else:
            data = F.cross_entropy(up, target.clamp(min=0), reduction="none")
            data = (data * valid).sum() / count
        return data + 0.5 * l2 * (weight ** 2).sum()

    def closure():
        opt.zero_grad()
        loss = objective()
        loss.backward()
        return loss

    opt.step(closure)
    state = opt.state[opt._params[0]]
    iterations = int(state.get("n_iter", 0))
    loss = objective()
    grads = torch.autograd.grad(loss, [weight, bias])
    final = float(loss.detach())
    grad_max = float(torch.cat([g.reshape(-1) for g in grads]).abs().max())
    # L-BFGS stops before max_iter only on its tolerances (gradient or change): that is convergence.
    converged = iterations < max_iter
    return ProbeFit(weight=weight.detach(), bias=bias.detach(), classes=classes,
                    binary=binary_class is not None, iterations=iterations, converged=converged,
                    loss=final, info={"l2": l2, "max_iter": max_iter, "tolerance_grad": tolerance_grad,
                                      "tolerance_change": tolerance_change, "n_refs": n,
                                      "labelled_pixels": int(count), "grad_max": grad_max})


@torch.no_grad()
def probe_logits(fit: ProbeFit, feature: torch.Tensor, out_size: tuple[int, int]) -> torch.Tensor:
    """(1, C, h, w) target features -> (K, H, W) logits upsampled bilinearly to ``out_size``."""
    _, c, h, w = feature.shape
    weight, bias = fit.weight.to(feature.device), fit.bias.to(feature.device)
    logits = (feature[0].permute(1, 2, 0).reshape(-1, c) @ weight.T + bias).reshape(h, w, -1).permute(2, 0, 1)
    ry = upsample_matrix(h, out_size[0], feature.device)
    rx = upsample_matrix(w, out_size[1], feature.device)
    return upsample(logits, ry, rx)
