"""Hyperparameter calibration of INSID3 per encoder, on COCO-20i (design doc, section 10.2).

As in the paper (App. B): "All hyperparameters are selected once on the COCO-20i training split
using a k-fold cross-validation procedure (with k=3)". The paper does not give the grid, the
number of episodes or how the folds are formed; the choices below are ours (decided 2026-12-08):

- Pool: the COCO-20i training split (``splits/trn``, train2014 images), all 80 classes, the class
  -> images lists of the split files (the union over the four ``trn`` folds, as ``DatasetCOCO``
  does for ``fold=-1``).
- k = 3 class-disjoint folds: the 80 classes are shuffled with a fixed seed and cut in 3.
- Episodes: 1-shot, sampled as ``DatasetCOCO.load_frame`` (class uniform in the fold, target image
  uniform among the class's images, one reference image != target), 1000 per fold, fixed seed. The
  same episode list is used for every encoder.
- Grid: tau in {0.4, ..., 0.9} and s in [0, 1024] for DINOv3-L, the ranges of the paper's Fig. 7;
  s is a fraction of the basis columns (the channels, see ``Grid.ranks``) so that it applies to every encoder (0.488 x 1024 = 500, the
  paper's value); alpha in {0.05, ..., 0.4} (not in the paper). This is grid ``v1``. Grid ``ext``
  (2026-12-09) adds tau 0.95 and alpha {0, 0.01, 0.02, 0.03}: in ``v1`` the surgical encoders chose
  alpha 0.05, the edge of the grid. alpha 0 is a natural lower bound: a cluster without candidate
  patches has area weight 0, so ``combined > 0`` keeps the matched clusters with positive score.
- Metric: the paper's few-shot mIoU (``utils.metrics.AverageMeter``): foreground intersection and
  union accumulated per class, IoU per class, mean over classes, on masks at 1024 x 1024 (the
  official evaluation builds the model with ``resize_to_orig_size=False``), bilinear upsampling
  (no CRF).
- Selection: the configuration with the best mIoU over the classes of the 3 folds. Cross-validated
  estimate: for every fold, the best configuration on the other two, scored on it.

Every step is the official one. Features, debiasing and mask upsampling are methods of the official
``INSID3`` object built around the chosen encoder; candidate localisation and aggregation are those
of ``fast.FastINSID3`` (checked equal to ``predict_mask``). Only the reuse changes: per episode the
features are extracted once, the agglomerative tree is built once and cut at every tau (the same
cut ``sklearn`` applies, see ``cluster_labels_multi``), debiasing is redone for every s, and the
mask for every alpha is read from the per-cluster score (``combined > alpha`` is the official mask).
"""
from __future__ import annotations

import json
import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

COCO_ROOT = Path("/work/tesi_cmininno/insid3_data/COCO2014")
N_CLASSES = 80


# ------------------------------------------------------------------------------- grid
@dataclass(frozen=True)
class Grid:
    taus: tuple[float, ...] = (0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
    s_fracs: tuple[float, ...] = (0.0, 0.2, 0.4, 500 / 1024, 0.6, 0.8)
    alphas: tuple[float, ...] = (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4)

    def ranks(self, max_rank: int) -> tuple[int, ...]:
        """Debiasing ranks (ordered like ``s_fracs``) as fractions of ``max_rank``, the number of columns of
        the positional basis: min(channels, patches) of the constant image. It is the channel count for every
        ViT/16 and LemonFM stage 3 at 1024 (4096 patches); LemonFM stage 4 has 1536 channels but 1024 patches."""
        return tuple(int(round(f * max_rank)) for f in self.s_fracs)

    def shape(self) -> tuple[int, int, int]:
        return len(self.taus), len(self.s_fracs), len(self.alphas)

    def describe(self) -> dict:
        return {"taus": list(self.taus), "s_fracs": list(self.s_fracs), "alphas": list(self.alphas)}


GRIDS = {
    "v1": Grid(),
    "ext": Grid(taus=(0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95),
                alphas=(0.0, 0.01, 0.02, 0.03, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4)),
}


# ------------------------------------------------------------------------------- episodes
def trn_classwise(root: Path = COCO_ROOT) -> dict[int, list[str]]:
    """Class id (0..79) -> image names of the COCO-20i training split."""
    out: dict[int, list[str]] = {c: [] for c in range(N_CLASSES)}
    for fold in range(4):
        # The split files are pickles by format: the official COCO-20i splits (HSNet / Matcher), downloaded
        # from the links in INSID3/docs/data.md and read with pickle by the official loader as well.
        with open(root / "splits" / "trn" / f"fold{fold}.pkl", "rb") as fh:
            meta = pickle.load(fh)
        for c, names in meta.items():
            if not out[int(c)] and names:
                out[int(c)] = list(names)
    missing = [c for c, v in out.items() if not v]
    if missing:
        raise ValueError(f"classes without training images: {missing}")
    return out


def class_folds(k: int, seed: int) -> list[list[int]]:
    perm = np.random.default_rng(seed).permutation(N_CLASSES)
    return [sorted(int(c) for c in part) for part in np.array_split(perm, k)]


def sample_episodes(classwise: dict[int, list[str]], k: int = 3, per_fold: int = 1000,
                    seed: int = 0) -> dict:
    """Deterministic 1-shot episodes in ``k`` class-disjoint folds."""
    folds = class_folds(k, seed)
    rng = np.random.default_rng(seed + 1)
    episodes = []
    for f, classes in enumerate(folds):
        for _ in range(per_fold):
            c = int(rng.choice(classes))
            names = classwise[c]
            tgt = names[int(rng.integers(len(names)))]
            while True:
                ref = names[int(rng.integers(len(names)))]
                if ref != tgt:
                    break
            episodes.append({"id": len(episodes), "fold": f, "class_id": c, "target": tgt, "reference": ref})
    return {"k": k, "per_fold": per_fold, "seed": seed, "folds": folds, "episodes": episodes}


def read_class_mask(name: str, class_id: int, root: Path = COCO_ROOT) -> np.ndarray:
    """Binary mask of ``class_id`` in an image (COCO-20i masks hold class id + 1)."""
    from PIL import Image  # noqa: PLC0415
    path = root / "annotations" / (name[:name.index(".jpg")] + ".png")
    return np.asarray(Image.open(path)) == class_id + 1


# ------------------------------------------------------------------------------- clustering
def cluster_labels_multi(feat_flat: torch.Tensor, taus) -> list[torch.Tensor]:
    """``utils.clustering.agglomerative_clustering`` for several tau from one tree.

    The official call fits ``AgglomerativeClustering(metric='precomputed', linkage='average',
    distance_threshold=1 - tau)``. With a distance threshold sklearn always builds the full tree,
    sets ``n_clusters_ = count(distances_ >= threshold) + 1`` and labels with ``_hc_cut``; the tree
    does not depend on the threshold. Building it once and cutting it the same way gives the same
    labels (``test_insid3_calibration`` checks it against the official function).
    """
    from sklearn.cluster import AgglomerativeClustering  # noqa: PLC0415
    from sklearn.cluster._agglomerative import _hc_cut  # noqa: PLC0415
    s = (feat_flat @ feat_flat.T).clamp(-1, 1)
    d = (1.0 - s).cpu().numpy()
    ac = AgglomerativeClustering(n_clusters=None, metric="precomputed", linkage="average",
                                 distance_threshold=float(1.0 - max(taus)), compute_full_tree=True)
    ac.fit(d)
    n_leaves = d.shape[0]
    out = []
    for tau in taus:
        n = int(np.count_nonzero(ac.distances_ >= float(1.0 - tau)) + 1)
        labels = _hc_cut(n, ac.children_, n_leaves)
        out.append(torch.from_numpy(np.asarray(labels)).long().to(feat_flat.device))
    return out


# ------------------------------------------------------------------------------- one episode
@dataclass
class EpisodeResult:
    inter: np.ndarray                  # (T, S, A) int64 foreground intersection at 1024 x 1024
    union: np.ndarray                  # (T, S, A) int64 foreground union
    num_clusters: np.ndarray           # (T,) int32
    candidates: np.ndarray             # (S,) int32 candidate patches (0 -> empty mask)
    forward_fallback: np.ndarray       # (S,) int8
    info: dict = field(default_factory=dict)
    crf: np.ndarray | None = None      # (len(crf_cells), 2) int64 [intersection, union] with CRF refinement


@torch.no_grad()
def run_episode(fast, full_basis: torch.Tensor, grid: Grid, ref_img, ref_mask: np.ndarray, tgt_img,
                tgt_mask: np.ndarray, crf_cells=()) -> EpisodeResult:
    """All grid cells of one episode. ``fast``: ``FastINSID3`` around the encoder's INSID3 model.

    ``crf_cells``: grid indices ``(ti, si, ai)`` whose mask is also refined with the official CRF
    (``_finalize_mask`` with ``mask_refiner='crf'``: bilinear to the CRF size, CRF, bilinear to
    ``image_size``), the paper's pipeline (Sec. 4); the model must be built with ``crf_size``.
    """
    from src.insid3.fast import TargetState  # noqa: PLC0415
    model = fast.model
    size = model.image_size
    ref, _ = fast.load_image(ref_img)
    tgt, orig = fast.load_image(tgt_img)
    fmaps_norm = fast._encode(torch.cat([ref, tgt]))           # (1, 2, C, h, w), as predict_mask
    _, _, c, h, w = fmaps_norm.shape
    feat = fmaps_norm[:, 1]
    feat_flat = feat[0].reshape(c, -1).permute(1, 0)
    labels_t = [lab.reshape(h, w) for lab in cluster_labels_multi(feat_flat, grid.taus)]
    ks = [int(lab.max().item()) + 1 for lab in labels_t]
    compute_protos = fast.official["compute_cluster_prototypes"]
    protos_orig = [compute_protos(feat_flat, lab.view(-1), k) for lab, k in zip(labels_t, ks)]

    full_ref = fast.load_mask(torch.from_numpy(ref_mask))[0]
    ref_small = fast.downsample_ref_mask(full_ref, h, w)
    gt = F.interpolate(torch.from_numpy(tgt_mask)[None, None].float().to(model.device), size=(size, size),
                       mode="nearest")[0, 0] > 0.5

    t_n, s_n, a_n = grid.shape()
    inter = np.zeros((t_n, s_n, a_n), dtype=np.int64)
    union = np.zeros((t_n, s_n, a_n), dtype=np.int64)
    cand = np.zeros(s_n, dtype=np.int32)
    fallback = np.zeros(s_n, dtype=np.int8)
    gt_area = int(gt.sum())
    upsample = _upsample(fast)
    crf_index = {tuple(c): j for j, c in enumerate(crf_cells)}
    crf = np.zeros((len(crf_index), 2), dtype=np.int64)
    for si, rank in enumerate(grid.ranks(full_basis.shape[1])):
        model.positional_basis = full_basis[:, :rank].contiguous()
        deb = model._debias_features(fmaps_norm)
        ref_deb, feat_deb = deb[0, :1], deb[:, 1]
        feat_deb_flat = feat_deb[0].reshape(c, -1).permute(1, 0)
        for ti, (lab, k) in enumerate(zip(labels_t, ks)):
            state = TargetState(image=tgt, orig_size=tuple(orig), feat=feat, feat_deb=feat_deb, labels=lab,
                                num_clusters=k, protos_deb=compute_protos(feat_deb_flat, lab.view(-1), k),
                                protos_orig=protos_orig[ti])
            nn_idx = fast.nn_index(ref_deb[0], state)
            pred = fast.predict_small(state, ref_deb, [ref_small], [nn_idx])
            cand[si], fallback[si] = pred.candidates, int(pred.forward_fallback)
            for ai, alpha in enumerate(grid.alphas):
                if pred.candidates == 0:
                    small = pred.mask                            # empty, as the official early return
                else:
                    small = pred.pixel_score > alpha             # combined[label] > merge_threshold
                up = upsample(small, size)
                i = int((up & gt).sum())
                inter[ti, si, ai] = i
                union[ti, si, ai] = int(up.sum()) + gt_area - i
                j = crf_index.get((ti, si, ai))
                if j is not None:                                # the empty mask too: official path
                    up = fast.finalize(small, state, "crf")
                    i = int((up & gt).sum())
                    crf[j] = (i, int(up.sum()) + gt_area - i)
    return EpisodeResult(inter, union, np.array(ks, dtype=np.int32), cand, fallback,
                         crf=crf if crf_index else None)


def _upsample(fast):
    from utils.refinement import upsample_mask  # noqa: PLC0415  (INSID3 on sys.path via fast)

    def up(mask: torch.Tensor, size: int) -> torch.Tensor:
        return upsample_mask(mask, size, size)
    return up


# ------------------------------------------------------------------------------- selection
def class_miou(inter: np.ndarray, union: np.ndarray, class_ids: np.ndarray, classes) -> np.ndarray:
    """Few-shot mIoU (%) per grid cell over ``classes``, as ``AverageMeter.compute_iou``.

    ``inter`` / ``union``: (E, T, S, A); ``class_ids``: (E,). A class of ``classes`` without episodes
    counts as IoU 0, as in ``AverageMeter``.
    """
    ious = []
    for c in classes:
        sel = class_ids == c
        i = inter[sel].sum(axis=0)
        u = union[sel].sum(axis=0)
        ious.append(i / np.maximum(u, 1))
    return np.mean(ious, axis=0) * 100


def select(inter, union, class_ids, folds, grid: Grid) -> dict:
    """Best cell over all folds, and the k-fold cross-validated estimate."""
    def cell(idx):
        ti, si, ai = idx
        return {"tau": grid.taus[ti], "s_frac": grid.s_fracs[si], "alpha": grid.alphas[ai]}

    all_classes = sorted(c for f in folds for c in f)
    pooled = class_miou(inter, union, class_ids, all_classes)
    best = np.unravel_index(int(np.argmax(pooled)), pooled.shape)
    per_fold = [class_miou(inter, union, class_ids, f) for f in folds]
    cv = []
    for f in range(len(folds)):
        others = sorted(c for g, cl in enumerate(folds) if g != f for c in cl)
        score = class_miou(inter, union, class_ids, others)
        b = np.unravel_index(int(np.argmax(score)), score.shape)
        cv.append({"held_out": f, "selected": cell(b), "train_miou": float(score[b]),
                   "held_out_miou": float(per_fold[f][b])})
    order = np.argsort(pooled, axis=None)[::-1][:10]
    top = [dict(cell(np.unravel_index(int(i), pooled.shape)), miou=float(pooled.flat[i])) for i in order]
    return {"best": dict(cell(best), miou=float(pooled[best]),
                         per_fold=[float(p[best]) for p in per_fold]),
            "cv": cv, "cv_miou": float(np.mean([r["held_out_miou"] for r in cv])),
            "top10": top, "miou_grid": pooled.tolist()}


def paper_cell(grid: Grid) -> tuple[int, int, int]:
    """Index of the paper's defaults (tau 0.6, s = 500 / 1024, alpha 0.2) in the grid."""
    return (grid.taus.index(0.6), grid.s_fracs.index(500 / 1024), grid.alphas.index(0.2))


def save_json(path: Path, obj) -> None:
    Path(path).write_text(json.dumps(obj, indent=1))


def finished_calibration(calib_root: Path, encoder: str, grid_name: str) -> Path:
    """The finished calibration run of ``encoder`` on grid ``grid_name`` (exactly one). Runs whose positional
    basis is not the official one (DINOv3 before 2026-12-13) are ignored."""
    from src.insid3 import encoders as E  # noqa: PLC0415
    want, basis = GRIDS[grid_name].describe(), E.basis_mode(E.ENCODERS[encoder])
    runs = []
    for d in sorted((Path(calib_root) / encoder).glob("*")):
        if not (d / "DONE").exists() or not (d / "fingerprint.json").exists():
            continue
        fp = json.loads((d / "fingerprint.json").read_text())
        if fp["grid"] == want and fp.get("positional_basis", "eval_mode") == basis:
            runs.append(d)
    if len(runs) != 1:
        raise RuntimeError(f"{encoder}: {len(runs)} finished calibrations on grid {grid_name} "
                           f"with basis {basis}: {runs}")
    return runs[0]


def build_model(encoder_name: str, image_size: int = 1024, device: str = "cuda", crf_size: int | None = None):
    """Official ``INSID3`` object around one of the study's encoders, bilinear upsampling, masks at
    ``image_size`` (``resize_to_orig_size=False``, as the official evaluation). The positional basis is
    built by the official code with all its columns (``svd_components = C``, at most min(C, patches)): the
    grid slices it. With ``crf_size`` the official CRF is also initialised (as the constructor does for
    ``mask_refiner='crf'``), while ``mask_refiner`` stays ``bilinear``: ``predict_mask`` is unchanged and
    ``FastINSID3.finalize(..., 'crf')`` gives the CRF masks. Torch is seeded with 0, the seed of the
    campaign: the official DINOv3 basis depends on it (``encoders.official_basis_mode``)."""
    from src.insid3 import encoders as E  # noqa: PLC0415
    from src.insid3.fast import _import_official  # noqa: PLC0415
    _import_official()                                   # puts INSID3 on sys.path
    from models.insid3 import INSID3  # noqa: PLC0415
    torch.manual_seed(0)
    enc = E.build_encoder(encoder_name, device=device)
    with E.official_basis_mode(enc):
        model = INSID3(encoder=E.DenseHub(enc), image_size=image_size, svd_components=enc.spec.channels,
                       mask_refiner="bilinear", resize_to_orig_size=False, device=device)
    if crf_size is not None:
        from utils.refinement import init_crf  # noqa: PLC0415
        model.crf_size = int(crf_size)
        model._crf_size = (model.crf_size, model.crf_size)
        model._crf, model._crf_band_px, model._crf_p_core = init_crf(model.crf_size, device)
    for p in model.parameters():
        p.requires_grad = False
    return model.to(device).eval()
