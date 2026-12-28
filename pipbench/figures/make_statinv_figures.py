#!/usr/bin/env python3
"""SCI-style figures for the StatInv main contribution and its multi-attack grid."""
import json
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'pipbench' / 'figures'
OUT.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 6.8,
    'axes.titlesize': 7.5,
    'axes.labelsize': 7,
    'xtick.labelsize': 5.6,
    'ytick.labelsize': 6,
    'legend.fontsize': 6,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.08,
    'axes.linewidth': 0.8,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'hatch.color': 'white',
    'hatch.linewidth': 0.6,
})
C = {'blue': '#B4A9DA', 'orange': '#DEBA90', 'green': '#9CCCB2',
     'red': '#D9A9A9', 'purple': '#B6A8D6', 'gray': '#A8B4BF'}
EDGE = 'white'
HATCHES = ['', '///', '...', '\\\\']

matched_3 = json.load(open(ROOT/'pipbench/results_paper/statinv_grid/matched_fpr.json'))['rows']
grid = json.load(open(ROOT/'pipbench/results_paper/statinv_grid/three_vs_four_vicuna.json'))['three']
pipgrid = json.load(open(ROOT/'pipbench/results_paper/extension_experiments/four_attack_training_grid/cross_attack_grid.json'))['rows']
attacks = ['PGD', 'C&W', 'AutoAttack', 'UAP']

# ---------- Fig. 5: matched-FPR TPR, StatInv vs PIP-SVM ----------
for cond, fname in [('PGD', 'fig5_statinv_matched_fpr_pgd.png'),
                    ('PGD+CW+AutoAttack+UAP', 'fig6_statinv_matched_fpr_four.png')]:
    sub = [r for r in matched_3 if r['train'] == cond]
    order = {'pgd': 0, 'cw': 1, 'autoattack': 2, 'uap': 3}
    sub.sort(key=lambda r: order[r['test']])
    x = np.arange(len(attacks)); w = 0.34
    p = [r['PIP_TPR@1%FPR'] for r in sub]; s = [r['StatInv_TPR@1%FPR'] for r in sub]
    fig, ax = plt.subplots(figsize=(3.8, 2.25))
    b1 = ax.bar(x-w/2, p, w, color=C['blue'], edgecolor=EDGE, linewidth=0.6, hatch='', label='PIP-SVM')
    b2 = ax.bar(x+w/2, s, w, color=C['green'], edgecolor=EDGE, linewidth=0.6, hatch='///', label='StatInv')
    for b, v in zip(b1, p): ax.text(b.get_x()+b.get_width()/2, v+0.012, f'{v:.2f}', ha='center', fontsize=5.4)
    for b, v in zip(b2, s): ax.text(b.get_x()+b.get_width()/2, v+0.012, f'{v:.2f}', ha='center', fontsize=5.4)
    ax.set_xticks(x, attacks, fontsize=5.6)
    ax.set_ylim(0, 1.12); ax.set_ylabel('TPR @ 1% FPR')
    ax.set_title(f'Matched-FPR TPR ({cond} training)')
    ax.legend(frameon=False, loc='upper right')
    ax.grid(axis='y', alpha=0.2)
    fig.savefig(OUT/fname); plt.close(fig)

# ---------- Fig. 7: StatInv 9x4 AUROC grid (grouped by train condition) ----------
conds = ['PGD', 'CW', 'PGD+CW', 'PGD+CW-equal', 'PGD+CW-2x',
         'AutoAttack', 'UAP', 'AutoAttack+UAP', 'PGD+CW+AutoAttack+UAP']
smap = {(r['train'], r['test']): r['AUROC'] for r in grid if r['threshold'] == 'tpr95'}
pmap = {(r['train'], r['test']): r['AUROC'] for r in pipgrid if r['threshold'] == 'tpr95'}
M_s = np.array([[smap[(c, a)] for a in ['pgd', 'cw', 'autoattack', 'uap']] for c in conds])
M_p = np.array([[pmap[(c, a)] for a in ['pgd', 'cw', 'autoattack', 'uap']] for c in conds])
M_d = M_s - M_p
fig, ax = plt.subplots(figsize=(4.1, 3.1))
im = ax.imshow(M_d, cmap='RdYlGn', vmin=-0.02, vmax=0.06, aspect='auto')
ax.set_xticks(np.arange(4), attacks, fontsize=5.6)
ax.set_yticks(np.arange(len(conds)), [c.replace('PGD+CW+AutoAttack+UAP', 'Four-attack') for c in conds], fontsize=5.6)
for i in range(len(conds)):
    for j in range(4):
        ax.text(j, i, f'+{M_d[i,j]:.3f}' if M_d[i,j] >= 0 else f'{M_d[i,j]:.3f}',
                ha='center', va='center', fontsize=5.2,
                color='white' if abs(M_d[i,j]) > 0.035 else '#222222')
ax.set_title('StatInv − PIP-SVM: AUROC gain across 9x4 grid')
cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
cb.ax.tick_params(labelsize=5.5)
fig.savefig(OUT/'fig7_statinv_auroc_gain_grid.png'); plt.close(fig)

# ---------- Fig. 8: StatInv four-attack training, four test attacks ----------
sub = [r for r in grid if r['train'] == 'PGD+CW+AutoAttack+UAP' and r['threshold'] == 'tpr95']
sub.sort(key=lambda r: ['pgd', 'cw', 'autoattack', 'uap'].index(r['test']))
x = np.arange(4); w = 0.34
au = [r['AUROC'] for r in sub]; p10 = [r['precision_10to1'] for r in sub]
fig, ax = plt.subplots(figsize=(3.8, 2.2))
b1 = ax.bar(x-w/2, au, w, color=C['blue'], edgecolor=EDGE, linewidth=0.6, hatch='', label='AUROC')
ax.set_ylabel('AUROC'); ax.set_ylim(0.90, 1.01)
for b, v in zip(b1, au): ax.text(b.get_x()+b.get_width()/2, v+0.003, f'{v:.4f}', ha='center', fontsize=5.4)
ax2 = ax.twinx(); ax2.spines['top'].set_visible(False)
b2 = ax2.bar(x+w/2, p10, w, color=C['purple'], edgecolor=EDGE, linewidth=0.6, hatch='///', label='P@10:1')
ax2.set_ylabel('Precision @ 10:1', color=C['purple']); ax2.set_ylim(0.85, 1.01)
for b, v in zip(b2, p10): ax2.text(b.get_x()+b.get_width()/2, v+0.004, f'{v:.3f}', ha='center', fontsize=5.4)
ax.set_xticks(x, attacks, fontsize=5.6)
ax.set_title('StatInv four-attack joint training (FPR=0.0021)')
h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1+h2, l1+l2, frameon=False, loc='lower left', fontsize=5.8)
fig.savefig(OUT/'fig8_statinv_four_attack.png'); plt.close(fig)
print('wrote StatInv figures')
