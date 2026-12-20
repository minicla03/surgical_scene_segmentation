"""Writes notebooks/dinov3_feature_space.ipynb (cells defined here, outputs filled by executing it).

    python notebooks/builders/build_feature_space_notebook.py
    sbatch --job-name=insid3-notebook-features scripts/insid3/execute_notebook.sh notebooks/dinov3_feature_space.ipynb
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
# The DINOv3 feature space on the surgical datasets

What INSID3 works with: DINOv3-L patch features (last layer, 1024x1024 input, 64x64 grid, L2-normalised) and their
**debiased** version (projection off a 500-dimensional positional subspace estimated from a blank image, then
re-normalised). Input: `scripts/insid3/feature_space_extract.py` (job `scripts/insid3/feature_space_extract.sh`),
on the **validation** frames of CholecSeg8k (fold 0), DSAD and SAR-RARP50: a stratified sample of frames
(round robin over videos / surgeries), patches that are at least 80% one class, and a few whole frames.

1. How much of a feature is position (what debiasing removes).
2. Maps of the space: PCA and t-SNE, raw vs debiased, coloured by class and by video.
3. The three datasets in one space.
4. How separable the classes are: class prototypes, nearest-neighbour classification across videos.
5. Class vs video: are patches closer to the same class elsewhere or to other classes of the same video?
6. Where the model looks: CLS attention per head, PCA of a frame, similarity maps from one patch (within and
   across frames).
""")

code(r"""
%matplotlib inline
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from IPython.display import display
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

pd.set_option('display.width', 200, 'display.max_columns', 40)
plt.rcParams.update({'figure.dpi': 110, 'axes.grid': False})
ROOT = Path('/work/tesi_cmininno/insid3/feature_space')
SEED = 0
CAP_TSNE = 500        # patches per class per dataset in the 2D maps
rng = np.random.default_rng(SEED)

D = {}
for d in sorted(ROOT.glob('*_val')):
    meta = json.loads((d / 'meta.json').read_text())
    z = np.load(d / 'patches.npz')
    p = {k: z[k] for k in z.files}
    p['group'] = np.array([meta['frames'][i]['group'] for i in p['frame']])
    D[meta['dataset']] = {'meta': meta, 'p': p, 'dir': d}
    names = meta['class_names']
    counts = pd.Series(p['label']).map(lambda c: names[c]).value_counts()
    print(f"{meta['dataset']}: {len(meta['frames'])} frames, {len(p['label'])} patches, "
          f"{len(set(p['group']))} videos, {len(meta['full_frames'])} full frames, GPU {meta['gpu']}")
    display(counts.to_frame('patches').T)
""")

code(r"""
def class_cmap(names):
    base = list(plt.get_cmap('tab10').colors) + list(plt.get_cmap('Dark2').colors)
    cols = [base[i % len(base)] for i in range(len(names))]
    for i, n in enumerate(names):
        if 'background' in n.lower():
            cols[i] = (0.6, 0.6, 0.6)
    return cols

def balanced(labels, cap, groups=None):
    # Indices with at most `cap` per class (random, fixed seed).
    out = []
    for c in np.unique(labels):
        idx = np.flatnonzero(labels == c)
        out.append(rng.permutation(idx)[:cap])
    return np.sort(np.concatenate(out))

def tsne(x):
    x50 = PCA(n_components=50, random_state=SEED).fit_transform(x)
    return TSNE(n_components=2, perplexity=30, init='pca', random_state=SEED).fit_transform(x50)

def scatter(ax, xy, labels, names, title, colours=None, s=3, legend=True):
    colours = colours or class_cmap(names)
    for c in np.unique(labels):
        m = labels == c
        ax.scatter(xy[m, 0], xy[m, 1], s=s, color=colours[c % len(colours)], label=names[c], alpha=0.6, linewidths=0)
    ax.set_title(title, fontsize=9); ax.set_xticks([]); ax.set_yticks([])
    if legend:
        ax.legend(fontsize=6, markerscale=3, loc='best', frameon=False)
""")

md(r"""
## 1. How much of a feature is position

Share of each (L2-normalised) raw feature's energy that lies in the 500-dimensional positional subspace, i.e. what
INSID3's debiasing removes. Per dataset and class; maps on whole frames in section 6.
**Reference**: a vector with no positional content would still have 500/1024 = 0.49 of its energy in a
500-dimensional subspace, so only values clearly above 0.49 mean "positional" (dashed line / table column).
""")

code(r"""
fig, ax = plt.subplots(figsize=(5, 3.2))
rows = []
for ds, d in D.items():
    e = d['p']['pos_energy'].astype(float)
    ax.hist(e, bins=60, histtype='step', density=True, label=ds)
    names = d['meta']['class_names']
    for c in np.unique(d['p']['label']):
        rows.append({'dataset': ds, 'class': names[c], 'pos_energy': e[d['p']['label'] == c].mean()})
ax.axvline(500 / 1024, color='k', ls='--', lw=0.8, label='chance (500/1024)')
ax.set_xlabel('share of the feature in the positional subspace'); ax.legend(fontsize=7)
fig.tight_layout(); plt.show()
t = pd.DataFrame(rows)
display(t.pivot_table(index='class', columns='dataset', values='pos_energy').round(3))
""")

md(r"""
Positional share against the position of the patch on the grid (mean over all sampled patches): the border and
corner patches are where position dominates (chance level 0.49).
""")

code(r"""
fig, axes = plt.subplots(1, len(D), figsize=(4 * len(D), 3.4))
for ax, (ds, d) in zip(np.atleast_1d(axes), D.items()):
    g = np.full((64, 64), np.nan); n = np.zeros((64, 64)); s = np.zeros((64, 64))
    np.add.at(s, (d['p']['row'], d['p']['col']), d['p']['pos_energy'].astype(float))
    np.add.at(n, (d['p']['row'], d['p']['col']), 1)
    g[n > 0] = s[n > 0] / n[n > 0]
    im = ax.imshow(g, cmap='viridis'); ax.set_title(f'{ds}: positional share by grid position', fontsize=8)
    plt.colorbar(im, ax=ax, fraction=0.046)
fig.tight_layout(); plt.show()
""")

md(r"""
## 2. Maps of the feature space (per dataset)

PCA (linear, global structure) and t-SNE (local neighbourhoods; distances between far clusters are not meaningful),
on a class-balanced sample. Raw vs debiased features; t-SNE also coloured by video, to see whether the space is
organised by anatomy or by patient / recording.
""")

code(r"""
MAPS = {}
for ds, d in D.items():
    p, names = d['p'], d['meta']['class_names']
    idx = balanced(p['label'], CAP_TSNE)
    lab = p['label'][idx].astype(int)
    fig, axes = plt.subplots(1, 5, figsize=(22, 4.2))
    for j, space in enumerate(['raw', 'deb']):
        x = p[space][idx].astype(np.float32)
        pc = PCA(n_components=2, random_state=SEED).fit_transform(x)
        ts = tsne(x)
        MAPS[(ds, space)] = (idx, ts)
        scatter(axes[j], pc, lab, names, f'{ds}: PCA, {space}', legend=j == 0)
        scatter(axes[2 + j], ts, lab, names, f'{ds}: t-SNE, {space}', legend=False)
    groups = p['group'][idx]
    ug = sorted(set(groups))
    gid = np.array([ug.index(g) for g in groups])
    gcols = [plt.get_cmap('tab20')(i % 20) for i in range(len(ug))]
    scatter(axes[4], MAPS[(ds, 'deb')][1], gid, ug, f'{ds}: t-SNE debiased, by video', colours=gcols, legend=len(ug) <= 12)
    fig.tight_layout(); plt.show()
""")

md(r"""
## 3. The three datasets in one space

Debiased features of all three datasets in one t-SNE (class-balanced per dataset). Left: by dataset; right: a few
classes that the datasets share or nearly share (liver, abdominal wall, bowel, instruments). If the space were
organised by anatomy across datasets, liver from CholecSeg8k and DSAD would overlap.
""")

code(r"""
SHARED = {'liver': 'liver', 'abdominal wall': 'abdominal wall', 'abdominal_wall': 'abdominal wall',
          'gastrointestinal tract': 'bowel / GI', 'colon': 'bowel / GI', 'small_intestine': 'bowel / GI', 'stomach': 'bowel / GI',
          'grasper': 'instrument', 'l-hook electrocautery': 'instrument', 'tool clasper': 'instrument', 'tool wrist': 'instrument',
          'tool shaft': 'instrument', 'needle holder': 'instrument', 'suction tool': 'instrument', 'clamps': 'instrument',
          'fat': 'fat', 'gallbladder': 'gallbladder'}
xs, dsl, sh = [], [], []
for k, (ds, d) in enumerate(D.items()):
    p, names = d['p'], d['meta']['class_names']
    idx = balanced(p['label'], 300)
    xs.append(p['deb'][idx].astype(np.float32))
    dsl += [k] * len(idx)
    sh += [SHARED.get(names[c].lower(), 'other') for c in p['label'][idx]]
X = np.concatenate(xs); dsl = np.array(dsl); sh = np.array(sh)
ts = tsne(X)
fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
scatter(axes[0], ts, dsl, list(D), 't-SNE debiased: by dataset')
cats = sorted(set(sh) - {'other'}) + ['other']
cid = np.array([cats.index(s) for s in sh])
cols = list(plt.get_cmap('tab10').colors[:len(cats) - 1]) + [(0.85, 0.85, 0.85)]
order = np.argsort(cid == len(cats) - 1)[::-1]   # 'other' drawn first
scatter(axes[1], ts[order], cid[order], cats, 'same t-SNE: shared concepts', colours=cols)
fig.tight_layout(); plt.show()
""")

md(r"""
## 4. How separable the classes are

**Prototype similarity**: cosine between class prototypes (mean debiased feature of the class over all sampled
patches): INSID3 matches against such prototypes, so two classes with very similar prototypes are hard to tell apart.

**Nearest neighbours across videos**: every patch is classified by its 10 nearest neighbours among patches of the
*other* videos (grouped cross-validation, so neighbours from the same video do not help): recall per class and the
confusion, raw vs debiased. A rough upper bound of what one-to-few-shot matching can do with these features.
Patches of a class that appears in no other video are left out (with 2-3 validation videos per dataset for
CholecSeg8k and DSAD, a class seen in one video only cannot be evaluated).
""")

code(r"""
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsClassifier

def prototypes(p, space, names):
    cls = np.unique(p['label'])
    P = np.stack([p[space][p['label'] == c].astype(np.float32).mean(0) for c in cls])
    P /= np.linalg.norm(P, axis=1, keepdims=True)
    return cls, P @ P.T

def knn_confusion(p, space, k_cls, cap=1500):
    idx = balanced(p['label'], cap)
    x, y, g = p[space][idx].astype(np.float32), p['label'][idx].astype(int), p['group'][idx]
    pred = np.full_like(y, -1)
    for tr, te in GroupKFold(n_splits=min(5, len(set(g)))).split(x, y, g):
        pred[te] = KNeighborsClassifier(10, metric='cosine').fit(x[tr], y[tr]).predict(x[te])
        pred[te[~np.isin(y[te], y[tr])]] = -1   # class absent from the other videos: not evaluable
    ok = pred >= 0
    conf = np.zeros((k_cls, k_cls))
    np.add.at(conf, (y[ok], pred[ok]), 1)
    return conf

def heat(ax, M, labels_r, labels_c, title, fmt='{:.0f}', scale=100, vmin=0, vmax=1, cmap='Blues'):
    ax.imshow(M, cmap=cmap, vmin=vmin, vmax=vmax)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if not np.isnan(M[i, j]):
                ax.text(j, i, fmt.format(scale * M[i, j]), ha='center', va='center', fontsize=6,
                        color='white' if M[i, j] > (vmin + vmax) / 2 + 0.2 * (vmax - vmin) else 'black')
    ax.set_xticks(range(len(labels_c)), [l[:12] for l in labels_c], rotation=60, ha='right', fontsize=6)
    ax.set_yticks(range(len(labels_r)), [l[:12] for l in labels_r], fontsize=6)
    ax.set_title(title, fontsize=8)

KNN = {}
for ds, d in D.items():
    p, names = d['p'], d['meta']['class_names']
    fig, axes = plt.subplots(1, 4, figsize=(21, 4.6))
    for j, space in enumerate(['raw', 'deb']):
        cls, S = prototypes(p, space, names)
        heat(axes[j], S, [names[c] for c in cls], [names[c] for c in cls], f'{ds}: prototype cosine, {space}',
             fmt='{:.2f}', scale=1, vmin=float(np.min(S)), vmax=1.0, cmap='magma_r')
        conf = knn_confusion(p, space, len(names))
        KNN[(ds, space)] = conf
        present = np.flatnonzero(conf.sum(1) > 0)
        norm = conf[np.ix_(present, present)] / conf[present].sum(1, keepdims=True)
        heat(axes[2 + j], norm, [names[c] for c in present], [names[c] for c in present],
             f'{ds}: 10-NN across videos, {space} (row %)')
    fig.tight_layout(); plt.show()

rows = []
for (ds, space), conf in KNN.items():
    names = D[ds]['meta']['class_names']
    for c in np.flatnonzero(conf.sum(1) > 0):
        rows.append({'dataset': ds, 'class': names[c], 'space': space, 'recall': conf[c, c] / conf[c].sum()})
display(pd.DataFrame(rows).pivot_table(index=['dataset', 'class'], columns='space', values='recall').round(2))
""")

md(r"""
## 5. Class or video?

Cosine similarity between pairs of patches: same class in the same video, same class in another video, different
class in the same video, different class in another video. If "different class, same video" is as similar as
"same class, other video", a reference from another patient is a weak cue, and the features carry a lot of
recording-specific appearance (lighting, camera, tissue colour).
""")

code(r"""
def pair_sims(p, space, n=40000):
    i = rng.integers(0, len(p['label']), n); j = rng.integers(0, len(p['label']), n)
    keep = p['frame'][i] != p['frame'][j]
    i, j = i[keep], j[keep]
    x = p[space].astype(np.float32)
    s = np.einsum('nc,nc->n', x[i], x[j])
    same_c = p['label'][i] == p['label'][j]; same_v = p['group'][i] == p['group'][j]
    return pd.DataFrame({'sim': s, 'pair': np.select([same_c & same_v, same_c & ~same_v, ~same_c & same_v],
                                                    ['same class, same video', 'same class, other video',
                                                     'other class, same video'], 'other class, other video')})

fig, axes = plt.subplots(1, len(D), figsize=(5 * len(D), 3.2))
summary = []
for ax, (ds, d) in zip(np.atleast_1d(axes), D.items()):
    t = pair_sims(d['p'], 'deb')
    for name, g in t.groupby('pair'):
        ax.hist(g.sim, bins=60, histtype='step', density=True, label=name)
        summary.append({'dataset': ds, 'pair': name, 'mean cosine (debiased)': g.sim.mean()})
    ax.set_title(f'{ds}: cosine between patches of different frames', fontsize=8); ax.legend(fontsize=6)
fig.tight_layout(); plt.show()
display(pd.DataFrame(summary).pivot_table(index='pair', columns='dataset', values='mean cosine (debiased)').round(3))
""")

md(r"""
## 6. Where the model looks

For each whole frame: image and ground truth, the attention of the CLS token (mean over heads, last block), the
positional share of every patch, and the first three principal components of the frame's raw and debiased
features as RGB. Then the attention of every head separately, and how much attention each class receives relative
to its area (> 1 = the CLS token attends to it more than its size). A few isolated patches take a large share of
the CLS attention (the high-norm "artifact" tokens known for DINO models): the colour scales are clipped at the
99th percentile.
""")

code(r"""
def full_frames(ds):
    d = D[ds]
    for key, f in d['meta']['full_frames'].items():
        yield key, f, np.load(d['dir'] / f['file'])

def overlay(ax, img, grid_map, cmap, title, alpha=0.6, vmin=None, vmax=None):
    h, w = img.shape[:2]
    ax.imshow(img); ax.imshow(grid_map, cmap=cmap, alpha=alpha, extent=(0, w, h, 0), vmin=vmin, vmax=vmax)
    ax.set_title(title, fontsize=7); ax.axis('off')

def pca_rgb(feat):
    c, h, w = feat.shape
    x = feat.reshape(c, -1).T.astype(np.float32)
    y = PCA(3, random_state=SEED).fit_transform(x)
    lo, hi = np.percentile(y, 1, 0), np.percentile(y, 99, 0)
    return np.clip((y - lo) / (hi - lo + 1e-6), 0, 1).reshape(h, w, 3)

for ds, d in D.items():
    names = d['meta']['class_names']
    k = len(names)
    cols = ListedColormap(class_cmap(names))
    for key, f, z in full_frames(ds):
        gt = z['gt'].astype(float)
        gt[(z['gt'] < 0) | (z['gt'] >= k)] = np.nan
        for c in d['meta']['excluded']:
            gt[z['gt'] == c] = np.nan
        att = z['attention'].astype(np.float32)
        fig, axes = plt.subplots(1, 6, figsize=(20, 2.9))
        axes[0].imshow(z['image']); axes[0].set_title(f"{ds} {f['frame_id']}", fontsize=7); axes[0].axis('off')
        axes[1].imshow(gt, cmap=cols, vmin=-0.5, vmax=k - 0.5, interpolation='nearest'); axes[1].set_title('ground truth', fontsize=7); axes[1].axis('off')
        am = att.mean(0)
        overlay(axes[2], z['image'], am, 'inferno', 'CLS attention (mean of heads, clipped at p99)', vmin=0,
                vmax=np.percentile(am, 99))
        overlay(axes[3], z['image'], z['pos_energy'].astype(float), 'viridis', 'positional share')
        h, w = z['image'].shape[:2]
        axes[4].imshow(pca_rgb(z['raw']), extent=(0, w, h, 0)); axes[4].set_title('PCA raw', fontsize=7); axes[4].axis('off')
        axes[5].imshow(pca_rgb(z['deb']), extent=(0, w, h, 0)); axes[5].set_title('PCA debiased', fontsize=7); axes[5].axis('off')
        present = [c for c in np.unique(z['gt']) if 0 <= c < k and c not in d['meta']['excluded']]
        fig.legend([plt.Rectangle((0, 0), 1, 1, color=cols(c)) for c in present], [names[c] for c in present],
                   loc='lower center', ncol=len(present), fontsize=6, frameon=False)
        fig.tight_layout(rect=(0, 0.07, 1, 1)); plt.show()
""")

code(r"""
# Every head of the last block, on the first whole frame of each dataset
for ds in D:
    key, f, z = next(full_frames(ds))
    att = z['attention'].astype(np.float32)
    nh = att.shape[0]
    fig, axes = plt.subplots(2, int(np.ceil(nh / 2)), figsize=(2.3 * np.ceil(nh / 2), 4))
    for hd, ax in enumerate(axes.flat):
        if hd < nh:
            overlay(ax, z['image'], att[hd], 'inferno', f'head {hd}', alpha=0.7, vmin=0, vmax=np.percentile(att[hd], 99))
        else:
            ax.axis('off')
    fig.suptitle(f"{ds} {f['frame_id']}: CLS attention per head", fontsize=9)
    fig.tight_layout(); plt.show()
""")

code(r"""
rows = []
for ds, d in D.items():
    names = d['meta']['class_names']
    for key, f, z in full_frames(ds):
        att = z['attention'].astype(np.float32).mean(0)
        att = att / att.sum()
        lab = z['patch_label']
        for c in np.unique(lab[lab >= 0]):
            area = (lab == c).mean()
            rows.append({'dataset': ds, 'class': names[c], 'frame': f['frame_id'],
                         'attention / area': att[lab == c].sum() / area})
t = pd.DataFrame(rows)
display(t.groupby(['dataset', 'class'])['attention / area'].agg(['mean', 'count']).round(2))
""")

md(r"""
### Similarity maps from one patch

For each class present in a whole frame, the purest patch at the class's centre is the query; the maps show the
cosine of every patch to it, **in the same frame** and **in another whole frame of the same dataset** (another
video), raw vs debiased. This is the forward matching of INSID3 with a single-patch "reference": a good feature
lights up the same structure elsewhere and nothing else.
""")

code(r"""
def query_patch(z, c):
    lab, pur = z['patch_label'], z['patch_purity'].astype(float)
    m = (lab == c) & (pur >= 0.99)
    if not m.any():
        m = lab == c
    r, q = np.nonzero(m)
    i = np.argmin((r - r.mean()) ** 2 + (q - q.mean()) ** 2)
    return r[i], q[i]

for ds, d in D.items():
    names = d['meta']['class_names']
    frames = list(full_frames(ds))
    if len(frames) < 2:
        continue
    (k1, f1, z1), (k2, f2, z2) = frames[0], frames[1]
    classes = [c for c in np.unique(z1['patch_label']) if c >= 0 and c not in d['meta']['excluded']]
    for c in classes[:6]:
        r, q = query_patch(z1, c)
        fig, axes = plt.subplots(1, 5, figsize=(17, 2.6))
        axes[0].imshow(z1['image']); h, w = z1['image'].shape[:2]
        axes[0].scatter([(q + 0.5) * w / 64], [(r + 0.5) * h / 64], s=60, c='cyan', marker='x')
        axes[0].set_title(f'{ds}: query = {names[c]}', fontsize=7); axes[0].axis('off')
        for j, space in enumerate(['raw', 'deb']):
            qf = z1[space][:, r, q].astype(np.float32)
            s1 = np.einsum('c,chw->hw', qf, z1[space].astype(np.float32))
            s2 = np.einsum('c,chw->hw', qf, z2[space].astype(np.float32))
            lo, hi = np.percentile(np.r_[s1.ravel(), s2.ravel()], [5, 99.5])
            overlay(axes[1 + 2 * j], z1['image'], s1, 'magma', f'same frame, {space}', alpha=0.75, vmin=lo, vmax=hi)
            overlay(axes[2 + 2 * j], z2['image'], s2, 'magma', f"other video ({f2['frame_id']}), {space} [{lo:.2f}, {hi:.2f}]",
                    alpha=0.75, vmin=lo, vmax=hi)
        fig.tight_layout(); plt.show()
""")

md(r"""
### Notes

* Patches: >= 80% of their 16x16 pixels from one class (ground truth resized to 1024 by nearest neighbour, as
  INSID3's masks); excluded classes and unlabelled pixels left out. Classes are balanced only in the plots.
* Attention: CLS row of the softmax attention of the last block, RoPE applied as in the forward pass, storage
  (register) tokens left out of the map.
* Validation frames only: nothing here is used to choose anything evaluated on test.
""")

nb = nbf.v4.new_notebook()
nb.cells = cells
nb.metadata["kernelspec"] = {"display_name": "tesi_venv", "language": "python", "name": "python3"}
out = ROOT / "notebooks" / "dinov3_feature_space.ipynb"
nbf.write(nb, out)
print(out)
