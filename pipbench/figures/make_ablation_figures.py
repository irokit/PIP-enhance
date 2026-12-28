#!/usr/bin/env python3
"""Figures for StatInv ablation + permutation invariance test."""
import json
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'pipbench' / 'figures'
D = json.load(open(ROOT / 'pipbench/results_paper/statinv_grid/ablation_diag.json'))
ATKS = ['pgd', 'cw', 'uap', 'autoattack']
LABELS = ['PGD', 'C&W', 'UAP', 'AutoAttack']

mpl.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 6.8,
    'axes.titlesize': 7.5, 'axes.labelsize': 7,
    'xtick.labelsize': 5.6, 'ytick.labelsize': 6,
    'legend.fontsize': 6, 'figure.dpi': 300,
    'savefig.dpi': 300, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.08,
    'axes.linewidth': 0.8, 'axes.spines.top': False, 'axes.spines.right': False,
    'hatch.color': 'white', 'hatch.linewidth': 0.6,
})
C = {'blue': '#8FBCD4', 'orange': '#D8B996', 'green': '#9CC4AE',
     'red': '#D9A9A9', 'purple': '#B6A8D6', 'gray': '#A8B4BF'}
EDGE = 'white'

# ---------- Fig. 9: ablation + equal-dim PCA control ----------
CTRL = json.load(open(ROOT / 'pipbench/results_paper/statinv_grid/equal_dim_control_bootstrap.json'))['control_pca3072']
keys = ['PIP_SVM_raw', 'raw+PCA256+LR', 'ent', 'no_max', 'no_mean', 'no_std', 'no_ent', 'full']
names = ['PIP-SVM (raw)', 'raw+PCA256+LR', 'entropy only', 'w/o max', 'w/o mean',
         'w/o std (= StatInv)', 'w/o entropy', 'StatInv (4-stat)']
base = [D['PIP_SVM_raw'][a] for a in ATKS]
M = np.array([[D[k][a] for a in ATKS] for k in keys]) - np.array(base)
M = np.vstack([M, [CTRL[a]['raw_PCA3072_LR'] - D['PIP_SVM_raw'][a] for a in ATKS]])
names = names + ['raw+PCA3072+LR (equal-dim)']
M = np.vstack([M, [D['full'][a] - CTRL[a]['raw_PCA3072_LR'] for a in ATKS]])
names = names + ['StatInv(3) − PCA3072']
fig, ax = plt.subplots(figsize=(4.3, 4.0))
from matplotlib.colors import LinearSegmentedColormap
CMAP = LinearSegmentedColormap.from_list('soft_periwinkle_apricot', ['#9AB7DC', '#F7F5F1', '#E0BE96'])
im = ax.imshow(M, cmap=CMAP, vmin=-0.04, vmax=0.04, aspect='auto')
ax.set_xticks(np.arange(4), LABELS, fontsize=5.8)
ax.set_yticks(np.arange(len(names)), names, fontsize=5.8)
for i in range(len(names)):
    for j in range(4):
        v = M[i, j]
        ax.text(j, i, f'{v:+.3f}', ha='center', va='center', fontsize=5.0,
                color='#333333')
ax.axhline(0.5, color='#666666', lw=0.8)
ax.axhline(7.5, color='#666666', lw=0.8)
ax.axhline(9.5, color='#666666', lw=0.8)
ax.set_title('AUROC change vs. PIP-SVM (PGD-only training)')
cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
cb.ax.tick_params(labelsize=5.5)
fig.savefig(OUT / 'fig11_statinv_ablation.png'); plt.close(fig)

# ---------- Fig. 10: permutation invariance test ----------
pt = D['perm_test']
x = np.arange(4); w = 0.34
clean = [pt['PIP_SVM_clean'][a] for a in ATKS]
shuf = [pt['PIP_SVM_shuffled'][a] for a in ATKS]
st = [pt['StatInv_clean'][a] for a in ATKS]
st_sh = [pt['StatInv_shuffled'][a] for a in ATKS]
fig, ax = plt.subplots(figsize=(3.9, 2.4))
b1 = ax.bar(x - w, clean, w, color=C['blue'], edgecolor=EDGE, linewidth=0.6, label='PIP-SVM (original order)')
b2 = ax.bar(x, shuf, w, color=C['red'], edgecolor=EDGE, linewidth=0.6, hatch='///', label='PIP-SVM (shuffled)')
b3 = ax.bar(x + w, st, w, color=C['green'], edgecolor=EDGE, linewidth=0.6, label='StatInv (both orders)')
for bars, vals in [(b1, clean), (b2, shuf), (b3, st)]:
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width()/2, v + 0.012, f'{v:.2f}', ha='center', fontsize=4.9)
ax.set_xticks(x, LABELS, fontsize=5.8)
ax.plot(x - w/2, [CTRL[a]['raw_PCA3072_LR'] for a in ATKS], 'o', color=C['orange'], ms=3.5, label='PCA-3072+LR (original)')
ax.plot(x - w/2, [CTRL[a]['raw_PCA3072_LR_shuffled'] for a in ATKS], 'X', color=C['red'], ms=3.5, label='PCA-3072+LR (shuffled)')
ax.set_ylim(0, 1.14); ax.set_ylabel('AUROC')
ax.set_title('Token-order permutation test (974 test images)')
ax.legend(frameon=False, loc='lower left', fontsize=5.0, ncol=2)
ax.grid(axis='y', alpha=0.2)
fig.savefig(OUT / 'fig12_statinv_permutation.png'); plt.close(fig)
print('wrote fig11_statinv_ablation.png, fig12_statinv_permutation.png')
