"""Fast path of the official INSID3 inference, with the cluster score exposed.

The official ``INSID3.predict_mask`` (``tesi/INSID3/models/insid3.py``) recomputes, for every
(references, target) query, things that depend on the target or on one image pair only:
the DINOv3 features of every image, the target's agglomerative clustering, and the
target->reference nearest-neighbour maps. Here they are computed once and reused across classes,
N values (nested reference sets) and draws:

- ``prepare_target``: features, debiased features, clustering and cluster prototypes of a target;
- ``encode_references``: debiased features of reference images (kept in memory);
- ``nn_index``: for one (reference image, target) pair, the reference patch nearest to every
  target patch (the backward matching of ``_locate_candidates``);
- ``predict``: the rest of ``predict_mask`` for one class, returning the official mask and the
  per-cluster score ``combined`` that the official code computes but does not return.

The algorithm is the official one: every step mirrors ``predict_mask``, ``_locate_candidates`` and
``_seed_and_aggregate`` line by line, and the official helpers (feature extraction, debiasing,
clustering, ``downsample_mask``, ``_finalize_mask`` with bilinear or CRF refinement) are called
directly. The official repository is not modified. ``scripts/insid3/check_fast_equivalence.py``
checks on real frames that this path gives the same masks as ``predict_mask``.
"""
from __future__ import annotations

import contextlib
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

INSID3_ROOT = Path(os.environ.get("INSID3_ROOT", "/homes/cmininno/tesi/INSID3"))


def _import_official():
    """Import the official INSID3 package (``models``, ``utils``) from ``INSID3_ROOT``."""
    root = str(INSID3_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)
    from models import build_insid3  # noqa: PLC0415
    from utils.clustering import agglomerative_clustering, compute_cluster_prototypes  # noqa: PLC0415
    from utils.data import build_transform, downsample_mask, load_image, load_mask  # noqa: PLC0415
    return {
        "build_insid3": build_insid3,
        "agglomerative_clustering": agglomerative_clustering,
        "compute_cluster_prototypes": compute_cluster_prototypes,
        "build_transform": build_transform,
        "downsample_mask": downsample_mask,
        "load_image": load_image,
        "load_mask": load_mask,
    }


@contextlib.contextmanager
def _cwd(path: Path):
    old = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


def build_official_model(*, model_size: str = "large", image_size: int = 1024, svd_components: int = 500,
                         tau: float = 0.6, merge_threshold: float = 0.2, mask_refiner: str = "crf",
                         crf_size: int = 640, device: str = "cuda"):
    """Build the official model with the paper's defaults.

    The official code resolves the DINOv3 weights as ``pretrain/...`` relative to the working
    directory, so the model is built from inside ``INSID3_ROOT``.
    """
    official = _import_official()
    with _cwd(INSID3_ROOT):
        model = official["build_insid3"](
            model_size=model_size, image_size=image_size, svd_components=svd_components, tau=tau,
            merge_threshold=merge_threshold, mask_refiner=mask_refiner, crf_size=crf_size,
            resize_to_orig_size=True, device=device,
        )
    return model.to(device).eval()


@dataclass
class TargetState:
    """Everything of a target image that does not depend on the references."""

    image: torch.Tensor        # (1, 3, S, S) normalised input, as load_image returns it
    orig_size: tuple[int, int]  # (H, W) of the original frame
    feat: torch.Tensor         # (1, C, h, w) L2-normalised features (fmaps_norm[:, S])
    feat_deb: torch.Tensor     # (1, C, h, w) debiased features (fmaps_debiased[:, S])
    labels: torch.Tensor       # (h, w) cluster labels
    num_clusters: int
    protos_deb: torch.Tensor   # (K, C) cluster prototypes in the debiased space
    protos_orig: torch.Tensor  # (K, C) cluster prototypes in the original space


@dataclass
class Prediction:
    mask: torch.Tensor          # (h, w) bool, feature resolution, before finalisation
    pixel_score: torch.Tensor   # (h, w) float: score of the pixel's cluster, -inf where no candidate
    candidates: int             # number of candidate patches (0 -> empty mask, as in the official code)
    # Diagnostics (read only, the algorithm is unchanged)
    forward_fallback: bool = False   # no positive forward similarity: top-10% quantile used instead
    seed_score: float = float("nan")  # ``combined`` score of the seed cluster (NaN if no seed)
    merged_clusters: int = 0         # clusters with ``combined`` > merge_threshold (seed included)


class FastINSID3:
    """Reuse of target- and pair-level computations of the official INSID3."""

    def __init__(self, model) -> None:
        self.model = model
        self.official = _import_official()
        self.transform = self.official["build_transform"](model.image_size)

    # ------------------------------------------------------------------ inputs
    def load_image(self, image):
        """(1, 3, S, S) tensor and original size, exactly as ``set_reference`` / ``set_target``."""
        return self.official["load_image"](image, self.transform, self.model.device)

    def load_mask(self, mask) -> torch.Tensor:
        """(1, S, S) bool mask, exactly as ``set_reference``."""
        return self.official["load_mask"](mask, self.model.image_size, self.model.device)

    # ---------------------------------------------------------------- features
    @torch.no_grad()
    def _encode(self, images: torch.Tensor) -> torch.Tensor:
        """(T, 3, S, S) -> (1, T, C, h, w) L2-normalised features, as in ``predict_mask``."""
        fmaps = self.model._extract_features(images.unsqueeze(0))
        return F.normalize(fmaps, p=2, dim=2)

    @torch.no_grad()
    def encode_references(self, images: torch.Tensor, batch_size: int = 8) -> torch.Tensor:
        """(T, 3, S, S) -> (T, C, h, w) debiased reference features."""
        out = []
        for i in range(0, images.shape[0], batch_size):
            fmaps_norm = self._encode(images[i:i + batch_size])
            out.append(self.model._debias_features(fmaps_norm)[0])
        return torch.cat(out, dim=0)

    @torch.no_grad()
    def encode_references_with_norm(self, images: torch.Tensor, batch_size: int = 8):
        """(T, 3, S, S) -> (debiased, L2-normalised) features, each (T, C, h, w).

        Same batches as ``encode_references``: the debiased output is identical to it. The
        normalised (not debiased) features are the input of the linear-probe control.
        """
        deb, norm = [], []
        for i in range(0, images.shape[0], batch_size):
            fmaps_norm = self._encode(images[i:i + batch_size])
            deb.append(self.model._debias_features(fmaps_norm)[0])
            norm.append(fmaps_norm[0])
        return torch.cat(deb, dim=0), torch.cat(norm, dim=0)

    def downsample_ref_mask(self, mask: torch.Tensor, h: int, w: int) -> torch.Tensor:
        """(S_img, S_img) bool reference mask -> (h, w) bool, the official ``downsample_mask``."""
        return self.official["downsample_mask"](mask.unsqueeze(0).unsqueeze(0), h, w)

    @torch.no_grad()
    def prepare_target(self, image: torch.Tensor, orig_size: tuple[int, int]) -> TargetState:
        fmaps_norm = self._encode(image)                     # (1, 1, C, h, w)
        _, _, c, h, w = fmaps_norm.shape
        feat = fmaps_norm[:, 0]
        feat_deb = self.model._debias_features(fmaps_norm)[:, 0]
        # Fine-grained clustering (predict_mask)
        feat_flat = feat[0].reshape(c, -1).permute(1, 0)
        labels = self.official["agglomerative_clustering"](feat_flat, self.model.tau).reshape(h, w)
        k = int(labels.max().item()) + 1
        feat_deb_flat = feat_deb[0].reshape(c, -1).permute(1, 0)
        protos_deb = self.official["compute_cluster_prototypes"](feat_deb_flat, labels.view(-1), k)
        # Original-space prototypes (_seed_and_aggregate)
        protos_orig = self.official["compute_cluster_prototypes"](feat_flat, labels.view(-1), k)
        return TargetState(image=image, orig_size=tuple(orig_size), feat=feat, feat_deb=feat_deb, labels=labels,
                           num_clusters=k, protos_deb=protos_deb, protos_orig=protos_orig)

    @torch.no_grad()
    def nn_index(self, ref_deb: torch.Tensor, target: TargetState) -> torch.Tensor:
        """Index of the nearest reference patch for every target patch (backward matching)."""
        sim = torch.einsum('bchw,bcxy->bhwxy', ref_deb.unsqueeze(0), target.feat_deb)  # as predict_mask
        sim0 = sim[0]                                     # (Hs, Ws, h, w)
        h, w = target.feat_deb.shape[-2:]
        return sim0.permute(2, 3, 0, 1).reshape(h, w, -1).argmax(dim=2)

    # -------------------------------------------------------------- prediction
    @torch.no_grad()
    def predict(self, target: TargetState, refs_deb: torch.Tensor, ref_masks: torch.Tensor,
                nn_idx: list[torch.Tensor]) -> Prediction:
        """One class. ``refs_deb`` (S, C, h, w), ``ref_masks`` (S, S_img, S_img) bool, ``nn_idx`` S maps."""
        h, w = target.feat_deb.shape[-2:]
        hs, ws = refs_deb.shape[-2:]
        if (hs, ws) != (h, w):
            raise ValueError("references and target must share the feature grid")
        # predict_mask downsamples every reference mask twice, with the same input and size (the
        # prototype at (h, w), the votes at (hs, ws)): computing it once is the same result.
        small = [self.downsample_ref_mask(ref_masks[s], h, w) for s in range(refs_deb.shape[0])]
        return self.predict_small(target, refs_deb, small, nn_idx)

    @torch.no_grad()
    def predict_small(self, target: TargetState, refs_deb: torch.Tensor, ref_small: list[torch.Tensor],
                      nn_idx: list[torch.Tensor]) -> Prediction:
        """``predict`` with the reference masks already downsampled (``downsample_ref_mask``)."""
        s_refs = refs_deb.shape[0]
        _, c, h, w = target.feat_deb.shape
        feat_refs_deb = refs_deb.unsqueeze(0)              # (1, S, C, h, w)

        # Reference prototype (averaged across shots)
        ref_prototypes = []
        for s in range(s_refs):
            mask_s = ref_small[s]
            fg = feat_refs_deb[0, s, :, mask_s]
            if fg.shape[1] > 0:
                ref_prototypes.append(fg.mean(dim=1))
        ref_prototype = F.normalize(torch.stack(ref_prototypes).mean(dim=0), p=2, dim=0).unsqueeze(1)

        # Candidate localisation (_locate_candidates)
        sim_fwd = torch.einsum('bchw,cd->bhw', target.feat_deb, ref_prototype).squeeze(0)
        forward_mask = sim_fwd > 0
        forward_fallback = bool(forward_mask.sum() == 0)
        if forward_fallback:
            forward_mask = sim_fwd > float(torch.quantile(sim_fwd, 0.9))
        votes = torch.zeros((h, w), dtype=torch.int32, device=sim_fwd.device)
        for m in range(s_refs):
            hs, ws = refs_deb.shape[-2:]
            best_idx = nn_idx[m]
            rows, cols = best_idx // ws, best_idx % ws
            ref_mask_m = ref_small[m]
            votes += ref_mask_m[rows, cols].to(torch.int32)
        candidate_mask = forward_mask & (votes >= math.ceil(s_refs / 2))

        no_score = torch.full((h, w), float("-inf"), device=sim_fwd.device)
        if candidate_mask.sum() == 0:
            return Prediction(mask=candidate_mask, pixel_score=no_score, candidates=0,
                              forward_fallback=forward_fallback)
        mask, combined, seed_id = self._seed_and_aggregate(candidate_mask, target, ref_prototype, h, w)
        if combined is None:
            return Prediction(mask=mask, pixel_score=no_score, candidates=int(candidate_mask.sum()),
                              forward_fallback=forward_fallback)
        valid = target.labels >= 0
        pixel_score = no_score.clone()
        pixel_score[valid] = combined[target.labels[valid]].to(pixel_score.dtype)
        return Prediction(mask=mask, pixel_score=pixel_score, candidates=int(candidate_mask.sum()),
                          forward_fallback=forward_fallback, seed_score=float(combined[seed_id]),
                          merged_clusters=int((combined > self.model.merge_threshold).sum()))

    def _seed_and_aggregate(self, candidate_mask, target: TargetState, ref_prototype, h, w):
        """``INSID3._seed_and_aggregate``, also returning the per-cluster ``combined`` score and the seed id."""
        cluster_labels, k_clusters = target.labels, target.num_clusters
        matched_mask = candidate_mask & (cluster_labels >= 0)
        if matched_mask.sum() == 0:
            return candidate_mask, None, None

        matched_ids, n_pixels = cluster_labels[matched_mask].unique(return_counts=True)

        # Area weighting
        all_areas = cluster_labels[cluster_labels >= 0].unique(return_counts=True)[1]
        per_cluster = torch.zeros(k_clusters, device=cluster_labels.device)
        per_cluster[matched_ids] = n_pixels.float()
        area_weights = per_cluster / all_areas

        # Seed selection: cluster with highest cross-image similarity
        protos_matched = target.protos_deb[matched_ids]
        cross_sim_matched = (ref_prototype.T @ protos_matched.T).squeeze(0)
        seed_idx = int(torch.argmax(cross_sim_matched).item())
        seed_id = matched_ids[seed_idx].item()

        # Intra-image similarity to seed (original feature space)
        intra_sim = torch.einsum('c,kc->k', target.protos_orig[seed_id], target.protos_orig)

        # Cross-image similarity per cluster (debiased space)
        fg_sim = torch.einsum('bchw,cd->bhw', target.feat_deb, ref_prototype).squeeze(0)
        cross_sim = torch.empty(k_clusters, device=fg_sim.device, dtype=fg_sim.dtype)
        for k in range(k_clusters):
            idx = (cluster_labels == k)
            cross_sim[k] = fg_sim[idx].mean() if idx.any() else 0.0

        # Combined score
        combined = cross_sim * intra_sim
        area_weights[seed_id] = 1.0
        combined *= area_weights

        final_mask = torch.zeros(h, w, dtype=torch.bool, device=cluster_labels.device)
        valid = cluster_labels >= 0
        final_mask[valid] = combined[cluster_labels[valid]] > self.model.merge_threshold
        return final_mask, combined, seed_id

    @torch.no_grad()
    def finalize(self, mask: torch.Tensor, target: TargetState, refiner: str) -> torch.Tensor:
        """Official upsampling (``bilinear``) or CRF refinement, to the original frame size."""
        old_refiner = self.model.mask_refiner
        self.model.mask_refiner = refiner
        self.model._orig_tgt_size = target.orig_size
        try:
            return self.model._finalize_mask(mask, target.image)
        finally:
            self.model.mask_refiner = old_refiner
