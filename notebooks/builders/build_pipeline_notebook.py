"""Writes notebooks/insid3_pipeline_analysis.ipynb (cells defined here, outputs filled by executing it).

    python notebooks/builders/build_pipeline_notebook.py
    jupyter nbconvert --to notebook --execute --inplace notebooks/insid3_pipeline_analysis.ipynb
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[2]
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip("\n")))


md(r"""
# INSID3 on the surgical datasets: the pipeline stage by stage

Exploratory analysis of the INSID3 runs (paper configuration: DINOv3-L, 1024 px, 500 SVD components, tau 0.6,
merge threshold 0.2, CRF 640) on CholecSeg8k, DSAD and SAR-RARP50, on **validation** (pilot runs) and **test**.

* **Part A** follows single frames through every stage: features and debiasing, clustering, forward similarity
  to the reference prototype, backward nearest-neighbour votes, candidates, seed and merge, upsampling / CRF,
  multi-class composition, and the linear probe on the same features. Input: `scripts/insid3/pipeline_trace.py`
  (job `scripts/insid3/pipeline_trace.sh`), which recomputes those stages for worst / median / best frames and
  checks them against the maps stored by the runs.
* **Part B** aggregates the evaluation outputs (`eval/*.parquet`, `eval/results.json` of every run) per stage:
  candidates and fallbacks, presence of the class, seed score, CRF, composition conflicts, confusion,
  class frequency and area, variability across videos.

Validation is the place to look for explanations and hypotheses; the test sections repeat the same figures to
check that what is seen on validation holds. Nothing here changes the pre-registered results.
Protocol `per_class` (N references per class) unless stated; N on a log2 axis.
""")

code(r"""
%matplotlib inline
import json, re
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from IPython.display import display

pd.set_option('display.width', 200, 'display.max_columns', 40)
plt.rcParams.update({'figure.dpi': 110, 'axes.grid': True, 'grid.alpha': 0.3})

RUNS = Path('/work/tesi_cmininno/insid3/runs')
TRACE = Path('/work/tesi_cmininno/insid3/pipeline_trace')
SPLITS = {
    'val': {'cholec_seg8k': ['cholec_seg8k_fold0_val_pilot'], 'dsad': ['dsad_official_val_pilot'],
            'sarrarp50': ['sarrarp50_official_val_pilot']},
    'test': {'cholec_seg8k': [f'cholec_seg8k_fold{i}_test' for i in range(4)], 'dsad': ['dsad_official_test'],
             'sarrarp50': ['sarrarp50_official_test']},
}
METHODS = ['insid3_bilinear', 'insid3_crf', 'probe']
COL = {'insid3_bilinear': 'tab:blue', 'insid3_crf': 'tab:orange', 'probe': 'tab:green'}
CELL = re.compile(r'^(?P<protocol>[a-z_]+)/d(?P<draw>\d+)/n(?P<n>\d+)$')
""")

code(r"""
def run_dir(name):
    dirs = [p for p in (RUNS / name).iterdir() if (p / 'eval' / 'results.json').exists()] if (RUNS / name).exists() else []
    return dirs[0] if len(dirs) == 1 else None

def parse_cells(df):
    info = {c: CELL.match(c) for c in df['cell'].unique()}
    return df.assign(protocol=df['cell'].map({c: m['protocol'] for c, m in info.items()}),
                     draw=df['cell'].map({c: int(m['draw']) for c, m in info.items()}),
                     N=df['cell'].map({c: int(m['n']) for c, m in info.items()}))

def load(split, dataset, protocol='per_class'):
    # Every evaluated run of (split, dataset), tables concatenated with a 'unit' column (fold / split).
    names = [n for n in SPLITS[split][dataset] if run_dir(n) is not None]
    if not names:
        return None
    out = {k: [] for k in ('paper', 'image', 'diag', 'conf', 'frames', 'res')}
    layout = None
    for name in names:
        rd = run_dir(name)
        lay = json.loads((rd / 'layout.json').read_text())
        layout = layout or lay
        cells = [c for c in lay['cells'] if c.startswith(protocol)]
        flt = [('cell', 'in', cells)]
        for key, f in (('paper', 'paper_counts'), ('image', 'image_counts'), ('diag', 'diagnostics'), ('conf', 'conflicts')):
            out[key].append(parse_cells(pd.read_parquet(rd / 'eval' / f'{f}.parquet', filters=flt)).assign(unit=name))
        out['frames'].append(pd.read_parquet(rd / 'eval' / 'frames.parquet').assign(unit=name))
        rows = []
        for cell, by_m in json.loads((rd / 'eval' / 'results.json').read_text()).items():
            if not cell.startswith(protocol):
                continue
            for m, r in by_m.items():
                row = {'cell': cell, 'method': m, 'unit': name, 'paper_miou': r['paper']['miou'], **r['metrics'],
                       **{f'extra/{k}': v for k, v in r['extra'].items()},
                       **{f'piou/{c}': v for c, v in r['paper']['iou'].items()}}
                row['confusion'] = np.asarray(r['confusion'], dtype=np.int64)
                rows.append(row)
        out['res'].append(parse_cells(pd.DataFrame(rows)))
    d = {k: pd.concat(v, ignore_index=True) for k, v in out.items()}
    names_ = layout['class_names']
    for k in ('paper', 'image', 'diag'):
        d[k]['cls'] = d[k]['class_id'].map(lambda c: names_[c])
    d['layout'] = layout
    d['units'] = names
    return d

DATA = {}
for split in SPLITS:
    for ds in SPLITS[split]:
        d = load(split, ds)
        if d is not None:
            DATA[(split, ds)] = d
            print(f'{split:4s} {ds:13s} units={len(d["units"])} frames={d["frames"].shape[0]} classes={d["layout"]["class_names"]}')
        else:
            print(f'{split:4s} {ds:13s} not evaluated yet')
""")

# ----------------------------------------------------------------------------------------------- Part A
md(r"""
## Part A: one frame through the pipeline

Stages of `FastINSID3.predict_small` (the official `predict_mask`, with cached target features), for one query class
and N references:

1. **Features**: DINOv3-L patch features of the target (64x64 grid at 1024 px). INSID3 removes the positional
   component (projection on 500 SVD directions, *debiasing*) before matching. Shown as 3-component PCA colours.
2. **Clustering**: agglomerative clustering of the (not debiased) features, threshold tau = 0.6.
3. **Forward similarity**: cosine of every target patch with the class prototype (mean debiased feature of the
   reference mask); positive patches are kept.
4. **Backward votes**: every target patch votes for whether its nearest reference patch lies in the reference mask;
   at least half of the N references must agree.
5. **Candidates** = forward and backward; no candidate means an empty mask.
6. **Seed and merge**: the candidate cluster most similar to the prototype is the seed; every cluster gets
   `combined` = cross-image similarity x similarity to the seed x share of its area among the candidates; clusters
   with `combined` > 0.2 form the mask.
7. **Refinement**: bilinear upsampling or CRF to the native frame.
8. **Composition** (ours): pixels claimed by several classes go to the highest `combined`; unclaimed pixels are
   background. The **linear probe** (same DINOv3 features, not debiased, fitted on the same references) is the
   control.

Every trace was checked: the re-implemented stages give the same grid mask as `predict_small`; the column
`agreement` is the share of pixels equal to the map stored by the run (1.0 on the GPU model of the run).
""")

code(r"""
TRACES = {}
for split in SPLITS:
    for ds, names in SPLITS[split].items():
        for name in names:
            idx = TRACE / name / 'index.json'
            if idx.exists():
                TRACES[name] = json.loads(idx.read_text())
rows = []
for name, t in TRACES.items():
    for f in t['frames']:
        for ck, c in f['cells'].items():
            rows.append({'run': name, 'frame': f['frame_id'], 'why': f['why'], 'N': ck, 'clusters': f['num_clusters'],
                         **{f'agree_{k}': v for k, v in c['agreement_with_run'].items()},
                         'gpu': f['gpu'] == f['run_gpu']})
TRACE_TABLE = pd.DataFrame(rows)
display(TRACE_TABLE if len(TRACE_TABLE) else 'no trace yet: run scripts/insid3/pipeline_trace.sh')
""")

code(r"""
def palette(k, background):
    base = plt.get_cmap('tab20')(np.linspace(0, 1, 20))[:, :3]
    colours = np.vstack([base[(2 * i) % 20] for i in range(k)])
    colours[background] = (0, 0, 0)
    return ListedColormap(colours)

def trace_arrays(run, frame_id):
    t = TRACES[run]
    meta = next(f for f in t['frames'] if f['frame_id'] == frame_id)
    return t, meta, np.load(TRACE / run / meta['file'])

def show_stages(run, frame_id, cls, n=1):
    # All stages of one (frame, class, N).
    t, meta, z = trace_arrays(run, frame_id)
    names = t['class_names']
    p = f'n{n}/c{cls}/'
    cm = meta['cells'][f'n{n}']['classes'][str(cls)]
    img, gt = z['image'], z['gt']
    panels = []
    if p + 'ref_image' in z:
        panels.append(('reference (N=1) + mask', z[p + 'ref_image'], z[p + 'ref_mask']))
    panels += [('target + GT of the class', img, gt == cls),
               ('DINOv3 features (PCA)', z['pca_feat'], None),
               ('debiased features (PCA)', z['pca_deb'], None),
               (f'clusters ({meta["num_clusters"]})', z['clusters'], 'labels'),
               ('forward similarity', z[p + 'sim_fwd'].astype(float), 'sim'),
               (f'backward votes (need >= {cm["votes_needed"]})', z[p + 'votes'], 'votes'),
               (f'candidates ({cm["candidates"]})', z[p + 'candidate'], 'bool')]
    if p + 'combined' in z:
        panels.append((f'combined, seed {cm["seed_score"]:.2f} (contour)', z[p + 'combined'].astype(float), 'combined'))
    panels += [(f'mask on grid ({cm["merged"]} clusters)', z[p + 'mask_grid'], 'bool'),
               (f'bilinear (IoU {cm["iou_bilinear"]:.2f})', img, z[p + 'final_bilinear']),
               (f'CRF (IoU {cm["iou_crf"]:.2f})', img, z[p + 'final_crf']),
               ('probe probability', z[p + 'probe_prob'].astype(float), 'prob')]
    cols = 5
    rows_ = int(np.ceil(len(panels) / cols))
    fig, axes = plt.subplots(rows_, cols, figsize=(3.3 * cols, 2.5 * rows_))
    for ax in axes.flat:
        ax.axis('off')
    for ax, (title, a, kind) in zip(axes.flat, panels):
        if isinstance(kind, np.ndarray):
            ax.imshow(a)
            ax.imshow(np.ma.masked_where(~kind.astype(bool), kind), cmap=ListedColormap(['yellow']), alpha=0.45)
        elif kind is None:
            ax.imshow(a)
        elif kind == 'labels':
            ax.imshow(a, cmap='tab20', interpolation='nearest')
        elif kind == 'sim':
            v = np.nanmax(np.abs(a))
            ax.imshow(a, cmap='RdBu_r', vmin=-v, vmax=v)
        elif kind == 'votes':
            ax.imshow(a, cmap='viridis', vmin=0, vmax=max(1, n))
        elif kind == 'bool':
            ax.imshow(a, cmap='gray', vmin=0, vmax=1)
        elif kind == 'combined':
            ax.imshow(np.nan_to_num(a, nan=0.0), cmap='magma', vmin=0, vmax=max(0.25, np.nanmax(a)))
            ax.contour(z[p + 'seed'], levels=[0.5], colors='cyan', linewidths=0.8)
            ax.contour(np.nan_to_num(a, nan=0.0) > 0.2, levels=[0.5], colors='white', linewidths=0.5, linestyles='--')
        elif kind == 'prob':
            ax.imshow(a, cmap='viridis', vmin=0, vmax=1)
        ax.set_title(title, fontsize=8)
    present = 'present' if cm['present'] else 'ABSENT in this frame'
    fig.suptitle(f'{run} | {frame_id} ({meta["why"]}) | class {names[cls]} ({present}) | N={n}', fontsize=10)
    fig.tight_layout()
    plt.show()

def show_composition(run, frame_id, n=1):
    t, meta, z = trace_arrays(run, frame_id)
    k, bg = len(t['class_names']), t['background']
    cmap = palette(k, bg)
    gt = z['gt'].astype(float)
    for c in t['excluded']:
        gt[z['gt'] == c] = np.nan
    cm = meta['cells'][f'n{n}']
    panels = [('image', z['image'], None), ('ground truth', gt, 'cls'),
              ('classes claiming the pixel (CRF)', z[f'n{n}/claims'], 'claims'),
              (f'INSID3 CRF composed\nconflict/won/lost {cm["conflicts_crf"]}', z[f'n{n}/composed_crf'], 'cls'),
              ('linear probe composed', z[f'n{n}/probe_composed'], 'cls')]
    fig, axes = plt.subplots(1, len(panels), figsize=(3.4 * len(panels), 2.9))
    for ax, (title, a, kind) in zip(axes, panels):
        ax.axis('off')
        if kind is None:
            ax.imshow(a)
        elif kind == 'cls':
            ax.imshow(a, cmap=cmap, vmin=-0.5, vmax=k - 0.5, interpolation='nearest')
        else:
            ax.imshow(a, cmap='inferno', vmin=0, vmax=max(2, a.max()), interpolation='nearest')
        ax.set_title(title, fontsize=8)
    handles = [plt.Rectangle((0, 0), 1, 1, color=cmap(i)) for i in range(k) if i not in t['excluded']]
    fig.legend(handles, [t['class_names'][i] for i in range(k) if i not in t['excluded']], loc='lower center',
               ncol=min(7, k), fontsize=7, frameon=False)
    fig.suptitle(f'{run} | {frame_id} ({meta["why"]}) | N={n}', fontsize=10)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    plt.show()
    per_class = pd.DataFrame({t['class_names'][int(c)]: v for c, v in cm['classes'].items()}).T
    display(per_class[['present', 'gt_pixels', 'candidates', 'fallback', 'seed_score', 'merged', 'iou_bilinear', 'iou_crf']])
""")

md(r"""
### Walkthrough

For every traced run: the composition of the worst and the best frame, then the stages of every class of the worst
frame at N=1 (absent classes included: they show how INSID3 behaves when there is nothing to find).
Change `RUN`, `FRAME`, `CLS`, `N` in the last cell to look at anything else.
""")

code(r"""
for run, t in TRACES.items():
    frames = t['frames']
    print('=' * 100, f'\n{run}: {len(frames)} traced frames')
    for f in (frames[0], frames[-1]):
        show_composition(run, f['frame_id'], n=1)
        show_composition(run, f['frame_id'], n=max(t['n']))
""")

code(r"""
for run in [r for r in TRACES if 'dsad' in r][:1] + [r for r in TRACES if 'cholec' in r][:1]:
    worst = TRACES[run]['frames'][0]
    for cls in sorted(int(c) for c in worst['cells']['n1']['classes']):
        show_stages(run, worst['frame_id'], cls, n=1)
""")

code(r"""
# Free exploration
RUN = next(iter(TRACES), None)
if RUN:
    FRAME = TRACES[RUN]['frames'][0]['frame_id']
    CLS = int(next(iter(TRACES[RUN]['frames'][0]['cells']['n1']['classes'])))
    N = 16
    show_stages(RUN, FRAME, CLS, n=N)
""")

# ----------------------------------------------------------------------------------------------- Part B
md(r"""
## Part B: aggregate behaviour of every stage

### B1. Where each dataset ends up

Paper mIoU (per queried class, over the frames that contain it; background never queried) and benchmark per-image
Dice (composed map, background included), against N. Validation dashed, test solid; mean over draws and folds.
""")

code(r"""
def curve(d, metric):
    r = d['res'].groupby(['method', 'N', 'unit'])[metric].mean().groupby(['method', 'N']).mean()
    return r.unstack('method')

datasets = sorted({ds for _, ds in DATA})
fig, axes = plt.subplots(len(datasets), 2, figsize=(10, 3.2 * len(datasets)), squeeze=False)
for i, ds in enumerate(datasets):
    for j, metric in enumerate(['paper_miou', 'dice']):
        ax = axes[i, j]
        for split, ls in (('val', '--'), ('test', '-')):
            if (split, ds) not in DATA:
                continue
            c = curve(DATA[(split, ds)], metric)
            for m in METHODS:
                ax.plot(c.index, 100 * c[m], ls, marker='o', ms=3, color=COL[m], label=f'{m} {split}')
        ax.set_xscale('log', base=2); ax.set_xticks([1, 2, 4, 8, 16], ['1', '2', '4', '8', '16']); ax.minorticks_off()
        ax.set_title(f'{ds}: {metric}', fontsize=9); ax.set_xlabel('N')
axes[0, 0].legend(fontsize=6, ncol=2)
fig.tight_layout(); plt.show()
""")

md(r"""
### B2. Clustering

Number of clusters of the target (tau = 0.6, independent of the references) and the frame's mean class IoU (INSID3
CRF, N=16): few large clusters force the merge step to take or leave big regions at once.
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(11, 3.3))
for (split, ds), d in DATA.items():
    axes[0].hist(d['frames']['num_clusters'], bins=np.arange(0, 60, 2), histtype='step', density=True,
                 ls='--' if split == 'val' else '-', label=f'{ds} {split}')
    im = d['image']
    sel = im[(im.method == 'insid3_crf') & (im.N == 16) & (im.class_id != d['layout']['background'])]
    iou = (sel.tp / (sel.tp + sel.fp + sel.fn)).groupby([sel.unit, sel.frame_id]).mean().rename('iou').reset_index()
    j = iou.merge(d['frames'], on=['unit', 'frame_id'])
    b = j.groupby(pd.cut(j.num_clusters, [0, 5, 10, 15, 20, 30, 100]), observed=True).iou.mean()
    axes[1].plot([str(x) for x in b.index], b.values, marker='o', ls='--' if split == 'val' else '-', label=f'{ds} {split}')
axes[0].set_xlabel('clusters per target'); axes[0].legend(fontsize=7)
axes[1].set_xlabel('clusters per target'); axes[1].set_ylabel('mean class IoU of the frame (CRF, N=16)')
fig.tight_layout(); plt.show()
""")

md(r"""
### B3. Candidates, fallback, merge: per class

Per class and N (INSID3, draw-averaged): share of queries with **no candidate** (empty mask) when the class is
present / absent, share of **forward fallbacks** (no positive similarity), mean number of **merged clusters**.
Presence = the class is in the frame's ground truth.
""")

code(r"""
def stage_table(d, n):
    pc = d['paper'][(d['paper'].method == 'insid3_crf') & (d['paper'].N == n)]
    m = d['diag'][d['diag'].N == n].merge(pc[['unit', 'cell', 'frame_id', 'class_id', 'tp', 'fp', 'fn']],
                                         on=['unit', 'cell', 'frame_id', 'class_id'])
    m['present'] = (m.tp + m.fn) > 0
    m['nocand'] = m.candidates == 0
    m['pred'] = (m.tp + m.fp) > 0
    g = m.groupby(['cls', 'present'])
    t = pd.DataFrame({'frames': g.size(), 'no_candidate': g.nocand.mean(), 'fallback': g.forward_fallback.mean(),
                      'merged': g.merged_clusters.mean(), 'predicts_something': g.pred.mean(),
                      'seed_score': g.seed_score.mean()}).unstack('present')
    t.columns = [f'{a}|{"present" if b else "absent"}' for a, b in t.columns]
    t.insert(0, 'frac_present', m.groupby('cls').present.mean())
    return t.round(3), m

STAGE = {}
for (split, ds), d in DATA.items():
    for n in (1, 16):
        t, m = stage_table(d, n)
        STAGE[(split, ds, n)] = m
        print(f'\n{ds} {split}, N={n}')
        display(t)
""")

md(r"""
### B4. Does INSID3 know when a class is absent?

INSID3 has no "absent" outcome other than an empty candidate set. Left: share of frames where a class is
predicted, when present vs when absent (equal bars = no presence detection). Right: how well the seed score
separates present from absent frames (ROC AUC, 0.5 = chance).
""")

code(r"""
def auc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    pos, neg = pos[~np.isnan(pos)], neg[~np.isnan(neg)]
    if not len(pos) or not len(neg):
        return np.nan
    r = pd.Series(np.r_[pos, neg]).rank().to_numpy()
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))

for (split, ds, n), m in STAGE.items():
    g = m.groupby('cls')
    t = pd.DataFrame({'pred|present': g.apply(lambda x: x[x.present].pred.mean()),
                      'pred|absent': g.apply(lambda x: x[~x.present].pred.mean()),
                      'AUC seed score': g.apply(lambda x: auc(x[x.present].seed_score, x[~x.present].seed_score)),
                      'frac_present': g.present.mean()})
    fig, ax = plt.subplots(1, 2, figsize=(11, 2.8), gridspec_kw={'width_ratios': [2, 1]})
    t[['pred|present', 'pred|absent']].plot.bar(ax=ax[0], rot=30, fontsize=7)
    ax[0].set_title(f'{ds} {split} N={n}: share of frames with a prediction', fontsize=9)
    t['AUC seed score'].plot.bar(ax=ax[1], rot=30, fontsize=7, color='gray'); ax[1].axhline(0.5, color='k', lw=0.8)
    ax[1].set_ylim(0, 1); ax[1].set_title('seed score: present vs absent (AUC)', fontsize=9)
    fig.tight_layout(); plt.show()
""")

md(r"""
### B5. What the false positives on absent frames cost

The paper mIoU only looks at frames that contain the class, so predictions on frames without it are free there;
the composed map pays for them (they take pixels from the background and from the true classes). Share of each
class's false-positive pixels (composed map, INSID3 CRF) that fall on frames where the class is absent.
""")

code(r"""
rows = []
for (split, ds), d in DATA.items():
    im = d['image'][(d['image'].method == 'insid3_crf') & d['image'].N.isin([1, 16])]
    im = im[im.class_id != d['layout']['background']]
    pres = d['paper'][(d['paper'].method == 'insid3_crf')][['unit', 'cell', 'frame_id', 'class_id', 'tp', 'fn']]
    pres = pres.assign(present=(pres.tp + pres.fn) > 0)[['unit', 'cell', 'frame_id', 'class_id', 'present']]
    j = im.merge(pres, on=['unit', 'cell', 'frame_id', 'class_id'], how='left').fillna({'present': False})
    for (cls, n), g in j.groupby(['cls', 'N']):
        rows.append({'split': split, 'dataset': ds, 'class': cls, 'N': n,
                     'fp_on_absent_share': g[~g.present.astype(bool)].fp.sum() / max(1, g.fp.sum()),
                     'fp_over_gt_pixels': g.fp.sum() / max(1, (g.tp + g.fn).sum())})
FP = pd.DataFrame(rows)
display(FP.pivot_table(index=['dataset', 'class'], columns=['split', 'N'], values='fp_on_absent_share').round(2))
display(FP.pivot_table(index=['dataset', 'class'], columns=['split', 'N'], values='fp_over_gt_pixels').round(2))
""")

md(r"""
### B6. Exploratory (validation only): gating the predictions by seed score

If a class prediction were dropped when its seed score is below a threshold t, how would the per-class IoU over
**all** frames (absent ones included, as in the composed map) change? Computed on the binary predictions: a dropped
prediction loses its TP and FP and turns its TP into FN. This is a hypothesis for later work, chosen on validation
only; it is not part of the evaluated method.
""")

code(r"""
def gated_iou(m, t):
    keep = m.seed_score.fillna(-np.inf) >= t
    tp = np.where(keep, m.tp, 0); fp = np.where(keep, m.fp, 0); fn = np.where(keep, m.fn, m.tp + m.fn)
    g = pd.DataFrame({'cls': m.cls, 'tp': tp, 'fp': fp, 'fn': fn}).groupby('cls').sum()
    return g.tp / (g.tp + g.fp + g.fn)

ts = np.linspace(0, 0.9, 19)
for (split, ds, n), m in STAGE.items():
    if split != 'val':
        continue
    curves = pd.DataFrame({t: gated_iou(m, t) for t in ts}).T
    ax = curves.plot(figsize=(7, 3), marker='.', title=f'{ds} val N={n}: class IoU over all frames vs gate t')
    ax.set_xlabel('seed score threshold t (0 = no gate)'); ax.legend(fontsize=6, ncol=2); plt.show()
""")

md(r"""
### B7. Refinement: CRF vs bilinear

Paper IoU per class, CRF minus bilinear (points), per N.
""")

code(r"""
fig, axes = plt.subplots(1, len(DATA), figsize=(4 * len(DATA), 3), squeeze=False)
for ax, ((split, ds), d) in zip(axes[0], DATA.items()):
    cols = [c for c in d['res'].columns if c.startswith('piou/')]
    r = d['res'].groupby(['method', 'N'])[cols].mean()
    delta = 100 * (r.loc['insid3_crf'] - r.loc['insid3_bilinear'])
    for c in cols:
        ax.plot(delta.index, delta[c], marker='o', ms=3, label=c[5:])
    ax.axhline(0, color='k', lw=0.8); ax.set_xscale('log', base=2); ax.set_xticks([1, 2, 4, 8, 16], ['1', '2', '4', '8', '16'])
    ax.minorticks_off(); ax.set_title(f'{ds} {split}: CRF - bilinear (IoU points)', fontsize=8)
axes[0, 0].legend(fontsize=6)
fig.tight_layout(); plt.show()
""")

md(r"""
### B8. Composition: conflicts and what they decide

Pixels claimed by two or more classes (share of evaluated pixels), and among them the share won by the ground-truth
class and the share lost by it although it was among the claimants (an error a better tie-break could fix).
Second table: per class, IoU of the binary prediction (before composition) vs IoU in the composed map, on the
frames that contain the class: the gap is what the composition costs or gains.
""")

code(r"""
# fractions computed by the evaluation (native-resolution pixels, the grid where conflicts are counted)
cols = ['extra/conflict_pixel_fraction', 'extra/conflict_won_fraction', 'extra/conflict_lost_fraction']
tabs = []
for (split, ds), d in DATA.items():
    r = d['res'][d['res'].method != 'probe'].groupby(['method', 'N'])[cols].mean()
    tabs.append(r.assign(dataset=ds, split=split).reset_index())
t = pd.concat(tabs).rename(columns={cols[0]: 'conflict_share', cols[1]: 'won', cols[2]: 'lost_fixable'})
display(t.pivot_table(index=['dataset', 'split', 'method'], columns='N', values=['conflict_share', 'won', 'lost_fixable']).round(3))
""")

code(r"""
for (split, ds), d in DATA.items():
    out = {}
    for n in (1, 16):
        b = d['paper'][(d['paper'].method == 'insid3_crf') & (d['paper'].N == n)]
        b = b[(b.tp + b.fn) > 0]
        i = d['image'][(d['image'].method == 'insid3_crf') & (d['image'].N == n)]
        i = i.merge(b[['unit', 'cell', 'frame_id', 'class_id']], on=['unit', 'cell', 'frame_id', 'class_id'])
        bb, ii = b.groupby('cls')[['tp', 'fp', 'fn']].sum(), i.groupby('cls')[['tp', 'fp', 'fn']].sum()
        out[(n, 'binary')] = bb.tp / bb.sum(axis=1)
        out[(n, 'composed')] = ii.tp / ii.sum(axis=1)
    print(f'{ds} {split}  (binary prediction is at native resolution, composed at the metric grid)')
    display(pd.DataFrame(out).round(3))
""")

md(r"""
### B9. Confusion (composed map, INSID3 CRF and probe)

Row-normalised (rows = ground truth), summed over draws and folds; excluded classes left out.
""")

code(r"""
def confusion_plot(d, method, n, ax, title):
    r = d['res'][(d['res'].method == method) & (d['res'].N == n)]
    conf = np.sum(np.stack(r.confusion.to_list()), axis=0).astype(float)
    keep = [c for c in range(conf.shape[0]) if c not in d['layout']['excluded_classes']]
    conf = conf[np.ix_(keep, keep)]
    norm = conf / np.maximum(conf.sum(1, keepdims=True), 1)
    names = [d['layout']['class_names'][c][:12] for c in keep]
    ax.imshow(norm, cmap='Blues', vmin=0, vmax=1)
    for i in range(len(keep)):
        for j in range(len(keep)):
            if norm[i, j] >= 0.01:
                ax.text(j, i, f'{100 * norm[i, j]:.0f}', ha='center', va='center', fontsize=6,
                        color='white' if norm[i, j] > 0.5 else 'black')
    ax.set_xticks(range(len(keep)), names, rotation=60, ha='right', fontsize=6)
    ax.set_yticks(range(len(keep)), names, fontsize=6); ax.grid(False); ax.set_title(title, fontsize=8)

for (split, ds), d in DATA.items():
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.2))
    for ax, (m, n) in zip(axes, [('insid3_crf', 1), ('insid3_crf', 16), ('probe', 1), ('probe', 16)]):
        confusion_plot(d, m, n, ax, f'{ds} {split}: {m} N={n}')
    fig.tight_layout(); plt.show()
""")

md(r"""
### B10. Per class: N, frequency, area

Paper IoU per class against N (INSID3 CRF solid, probe dashed), and at N=16 against how often the class appears
and how large it is when it does (mean ground-truth pixels per frame containing it).
""")

code(r"""
for (split, ds), d in DATA.items():
    cols = [c for c in d['res'].columns if c.startswith('piou/')]
    r = d['res'].groupby(['method', 'N'])[cols].mean()
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.4))
    for k, c in enumerate(cols):
        colour = plt.get_cmap('tab10')(k % 10)
        axes[0].plot(r.loc['insid3_crf'].index, 100 * r.loc['insid3_crf'][c], '-o', ms=3, color=colour, label=c[5:])
        axes[0].plot(r.loc['probe'].index, 100 * r.loc['probe'][c], '--', color=colour)
    axes[0].set_xscale('log', base=2); axes[0].set_xticks([1, 2, 4, 8, 16], ['1', '2', '4', '8', '16']); axes[0].minorticks_off()
    axes[0].set_title(f'{ds} {split}: paper IoU per class (solid INSID3 CRF, dashed probe)', fontsize=8)
    axes[0].legend(fontsize=6, ncol=2)
    p = d['paper'][(d['paper'].method == 'insid3_crf') & (d['paper'].N == 16)]
    pres = p[(p.tp + p.fn) > 0]
    stats = pd.DataFrame({'freq': p.assign(pr=(p.tp + p.fn) > 0).groupby('cls').pr.mean(),
                          'area': pres.assign(a=pres.tp + pres.fn).groupby('cls').a.mean(),
                          'iou': pres.groupby('cls')[['tp', 'fp', 'fn']].sum().pipe(lambda g: g.tp / g.sum(axis=1))})
    sc = axes[1].scatter(stats.freq, stats.iou, s=20 + 300 * stats.area / stats.area.max(), alpha=0.6)
    for cls, row in stats.iterrows():
        axes[1].annotate(cls[:14], (row.freq, row.iou), fontsize=6)
    axes[1].set_xlabel('share of frames containing the class'); axes[1].set_ylabel('paper IoU (CRF, N=16)')
    axes[1].set_title('marker size = mean area when present', fontsize=8)
    fig.tight_layout(); plt.show()
""")

md(r"""
### B11. Variability across videos / surgeries

Paper mIoU per video (CholecSeg8k video, DSAD surgery, SAR-RARP50 video) at N=1 and N=16, INSID3 CRF and probe:
how much of the spread comes from the patient rather than from the references.
""")

code(r"""
for (split, ds), d in DATA.items():
    p = d['paper'][d['paper'].N.isin([1, 16]) & d['paper'].method.isin(['insid3_crf', 'probe'])]
    p = p.merge(d['frames'][['unit', 'frame_id', 'group']], on=['unit', 'frame_id'])
    p = p[(p.tp + p.fn) > 0]
    g = p.groupby(['method', 'N', 'group', 'cls'])[['tp', 'fp', 'fn']].sum()
    g = (g.tp / g.sum(axis=1)).groupby(['method', 'N', 'group']).mean().rename('miou').reset_index()
    fig, ax = plt.subplots(figsize=(min(16, 2 + 0.35 * g.group.nunique() * 2), 3))
    for k, ((m, n), gg) in enumerate(g.groupby(['method', 'N'])):
        x = np.arange(gg.group.nunique()) + (k - 1.5) * 0.2
        ax.bar(x, gg.miou, width=0.2, label=f'{m} N={n}')
    ax.set_xticks(np.arange(g.group.nunique()), sorted(g.group.unique()), rotation=90, fontsize=6)
    ax.set_title(f'{ds} {split}: paper mIoU per video / surgery', fontsize=9); ax.legend(fontsize=7)
    fig.tight_layout(); plt.show()
""")

md(r"""
### Notes

* Validation runs: CholecSeg8k fold 0 only, DSAD and SAR-RARP50 official validation; test: CholecSeg8k folds 0-3,
  DSAD and SAR-RARP50 official test (SAR-RARP50 test appears when its evaluation is done).
* The probe uses the L2-normalised DINOv3 features (not debiased), L2 = 1e-4, on the same references.
* B6 is exploratory and on validation only; the threshold must not be chosen on test.
""")

nb = nbf.v4.new_notebook()
nb.cells = cells
nb.metadata["kernelspec"] = {"display_name": "tesi_venv", "language": "python", "name": "python3"}
out = ROOT / "notebooks" / "insid3_pipeline_analysis.ipynb"
nbf.write(nb, out)
print(out)
