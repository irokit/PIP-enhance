from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch  # noqa: F401

OUT = Path('pipbench/figures')
OUT.mkdir(parents=True, exist_ok=True)

# Nature-style scientific palette / typography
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
# Muted, colorblind-friendly scientific palette (low saturation)
C = {
    'blue': '#6285A5', 'orange': '#B9855E', 'green': '#6F907C',
    'red': '#A56B6B', 'purple': '#806D8F', 'gray': '#777777',
    'light': '#D6DEE7', 'paper': '#FAFAFA',
}
# Lightness variants for related conditions (same hue family).
BLUE_L = ['#8FA8C0', '#7392B0', '#587999']
GREEN_L = ['#8FA99B', '#74927F', '#597664']
PURPLE_L = ['#9F94B1', '#827696', '#675A7C']
HATCHES = ['', '///', '...', '\\\\', 'xxx', '---', '++']
EDGE = 'white'

# ---------- Fig. 1: RQ1 cross-attack gap ----------
attacks = ['PGD', 'C&W', 'AutoAttack', 'UAP']
auroc = [0.9922, 0.9611, 0.9953, 0.9433]
fig, ax = plt.subplots(figsize=(3.45, 2.15))
x = np.arange(len(attacks))
colors = [C['blue'], C['orange'], C['green'], C['red']]
bars = ax.bar(x, auroc, width=0.58, color=colors, edgecolor=EDGE, linewidth=0.6,
              hatch=HATCHES[:4])
ax.axhline(0.95, color='#565656', ls='--', lw=0.8, label='0.95 reference')
ax.set_xticks(x, attacks, fontsize=5.6)
ax.set_ylim(0.90, 1.01)
ax.set_ylabel('AUROC')
ax.set_title('PGD-trained PIP detector: cross-attack gap')
for b, v in zip(bars, auroc):
    ax.text(b.get_x()+b.get_width()/2, v+0.004, f'{v:.4f}', ha='center', va='bottom', fontsize=5.8)
ax.legend(frameon=False, loc='lower left')
fig.savefig(OUT/'fig1_cross_attack_gap.png')
plt.close(fig)

# ---------- Fig. 2: attack coverage vs sample volume ----------
conds = ['PGD', 'C&W', 'PGD+CW\nequal', 'PGD+CW', 'PGD+CW\n2x', 'AA+UAP', '4-attack\njoint']
auc = [0.9433, 0.9826, 0.9706, 0.9805, 0.9815, 0.9945, 0.9927]
tpr = [0.6478, 0.8912, 0.7977, 0.8029, 0.8244, 0.9425, 0.8830]
fpr = [0.0257, 0.0390, 0.0298, 0.0113, 0.0144, 0.0226, 0.0082]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.9, 2.35), gridspec_kw={'width_ratios':[1.25,1]})
x = np.arange(len(conds))
fig2_fill = [C['blue'], C['orange'], BLUE_L[0], BLUE_L[1], BLUE_L[2], C['green'], C['purple']]
auc_bars = ax1.bar(x, auc, color=fig2_fill, edgecolor=EDGE, linewidth=0.6,
                   width=0.58, hatch=HATCHES[:7])
# Use marker shape rather than color to distinguish the overlaid trend.
ax1.plot(x, auc, linestyle='none', marker='o', color='#4A4A4A', ms=3.0,
         markerfacecolor='white', markeredgewidth=0.5)
ax1.set_xticks(x, conds, rotation=40, ha='right', fontsize=5.2)
ax1.set_ylim(0.93, 1.005)
ax1.set_ylabel('UAP AUROC')
ax1.set_title('(a) Ranking quality')
for i, v in enumerate(auc):
    ax1.text(i, v+0.003, f'{v:.3f}', ha='center', fontsize=5.2)
# TPR-FPR tradeoff scatter
markers = ['o', 's', '^', 'D', 'v', 'P', 'X']
for i, (xf, yt) in enumerate(zip(fpr, tpr)):
    ax2.scatter(xf, yt, s=34, marker=markers[i], color=fig2_fill[i],
                edgecolors='white', linewidths=0.6, zorder=3)
for i, lab in enumerate(['PGD','CW','CW-eq','PGD+CW','CW-2x','AA+UAP','4-attack']):
    ax2.annotate(lab, (fpr[i], tpr[i]), xytext=(3,3), textcoords='offset points', fontsize=5.0)
ax2.set_xlabel('FPR (tpr95)')
ax2.set_ylabel('TPR (tpr95)')
ax2.set_xlim(0.0, 0.045)
ax2.set_ylim(0.60, 1.01)
ax2.grid(alpha=0.2)
ax2.set_title('(b) Fixed-threshold trade-off')
fig.subplots_adjust(left=0.09, right=0.98, bottom=0.28, top=0.82, wspace=0.35)
fig.suptitle('UAP detection under different training conditions', y=0.96, fontsize=7.5)
fig.savefig(OUT/'fig2_training_conditions.png')
plt.close(fig)

# ---------- Fig. 3: Flan-T5-XL cross-model grouped bars ----------
feats = ['Cross-\nattention', 'Q-former\nvisual hidden', 'Q projection\nlast', 'Vision encoder\nhidden']
base_tpr = [0.7347, 0.6020, 0.5918, 0.3061]
multi_tpr = [0.8061, 0.6531, 0.6633, 0.4082]
base_fpr = [0.1122, 0.1429, 0.2653, 0.0]
multi_fpr = [0.2143, 0.2041, 0.2347, 0.0]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.9, 2.5))
x = np.arange(len(feats)); w = 0.36
b1 = ax1.bar(x-w/2, base_tpr, w, label='PGD-only', color=GREEN_L[0],
             edgecolor=EDGE, linewidth=0.6, hatch='')
b2 = ax1.bar(x+w/2, multi_tpr, w, label='Multi-attack', color=GREEN_L[2],
             edgecolor=EDGE, linewidth=0.6, hatch='///')
ax1.set_xticks(x, feats, fontsize=5.4)
ax1.set_ylabel('UAP TPR')
ax1.set_ylim(0, 0.9)
ax1.set_title('(a) Recall improves')
ax1.legend(frameon=False, loc='upper right')
for bars in (b1,b2):
    for b in bars:
        ax1.text(b.get_x()+b.get_width()/2, b.get_height()+0.015, f'{b.get_height():.2f}', ha='center', fontsize=5.1)
b1 = ax2.bar(x-w/2, base_fpr, w, label='PGD-only', color=GREEN_L[0],
             edgecolor=EDGE, linewidth=0.6, hatch='')
b2 = ax2.bar(x+w/2, multi_fpr, w, label='Multi-attack', color=GREEN_L[2],
             edgecolor=EDGE, linewidth=0.6, hatch='///')
ax2.set_xticks(x, feats, fontsize=5.4)
ax2.set_ylabel('UAP FPR')
ax2.set_ylim(0, 0.30)
ax2.set_title('(b) FPR increases under fixed threshold')
for bars in (b1,b2):
    for b in bars:
        ax2.text(b.get_x()+b.get_width()/2, b.get_height()+0.007, f'{b.get_height():.2f}', ha='center', fontsize=5.1)
fig.subplots_adjust(left=0.08, right=0.98, bottom=0.26, top=0.82, wspace=0.40)
fig.suptitle('Flan-T5-XL: recall gain vs. FPR under fixed threshold', y=0.96, fontsize=7.5)
fig.savefig(OUT/'fig3_flan_cross_model.png')
plt.close(fig)

# ---------- Fig. 4: detector-aware attack robustness ----------
targets = ['pip_att\nλ=1','pip_att\nλ=5','visual\nhidden','last token\nhidden','joint']
target_auc = [0.345, 0.341, 0.151, 0.396, 0.362]
evasion = [0.573, 0.573, 0.227, 0.228, 0.531]
asr = [0.625, 0.625, 0.593, 0.668, 0.588]
fig, ax = plt.subplots(figsize=(3.8, 2.7))
x = np.arange(len(targets)); w = 0.27
ax.bar(x-w, target_auc, w, label='Target AUROC', color=PURPLE_L[0],
       edgecolor=EDGE, linewidth=0.6, hatch='')
ax.bar(x, evasion, w, label='PIP evasion', color=PURPLE_L[1],
       edgecolor=EDGE, linewidth=0.6, hatch='///')
ax.bar(x+w, asr, w, label='ASR', color=PURPLE_L[2],
       edgecolor=EDGE, linewidth=0.6, hatch='...')
ax.set_xticks(x, targets, fontsize=5.3)
ax.set_ylim(0, 0.8)
ax.set_ylabel('Rate')
ax.set_title('Detector-aware white-box attack', fontsize=7.5)
ax.legend(frameon=False, ncol=3, loc='upper center', bbox_to_anchor=(0.5, -0.22), fontsize=5.5)
ax.grid(axis='y', alpha=0.2)
fig.subplots_adjust(left=0.14, right=0.98, bottom=0.30, top=0.90)
fig.savefig(OUT/'fig4_adaptive_attack.png')
plt.close(fig)

# ---------- Fig. 5: paper-ready table image, coverage vs sample volume ----------
fig, ax = plt.subplots(figsize=(7.2, 2.15))
ax.axis('off')
col_labels = ['Training condition', 'AUROC', 'TPR', 'FPR', 'P@10:1']
rows = [
    ['PGD', '0.9433', '0.6478', '0.0257', '0.7162'],
    ['C&W', '0.9826', '0.8912', '0.0390', '0.6955'],
    ['PGD+CW-equal', '0.9706', '0.7977', '0.0298', '0.7282'],
    ['PGD+CW', '0.9805', '0.8029', '0.0113', '0.8767'],
    ['PGD+CW-2x', '0.9815', '0.8244', '0.0144', '0.8515'],
    ['AutoAttack+UAP', '0.9945', '0.9425', '0.0226', '0.8067'],
    ['4-attack joint', '0.9927', '0.8830', '0.0082', '0.9149'],
]
tbl = ax.table(cellText=rows, colLabels=col_labels, cellLoc='center', loc='center',
               colWidths=[0.34,0.15,0.15,0.15,0.17])
tbl.auto_set_font_size(False); tbl.set_fontsize(8); tbl.scale(1, 1.45)
for (r, c), cell in tbl.get_celld().items():
    cell.set_edgecolor('#D9D9D9'); cell.set_linewidth(0.6)
    if r == 0:
        cell.set_facecolor('#E8EEF5'); cell.set_text_props(weight='bold', color='#1F2D3D')
    elif r % 2 == 0:
        cell.set_facecolor('#F7F9FB')
ax.set_title('Table 1 (typeset): UAP detection under different training conditions (PIP attention, tpr95)', fontsize=9, pad=12)
fig.savefig(OUT/'table1_training_conditions.png')
plt.close(fig)

print('wrote', len(list(OUT.glob('fig*_*.png'))), 'figures and table1_training_conditions.png')
