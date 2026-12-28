#!/usr/bin/env python3
"""Update matched-FPR metrics and figures for the equal-budget (3000-pair) RQ2 grid."""
import csv, json, sys, time
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'pipbench' / 'scripts'))
from equal_budget_grid import (ATTACKS, ATTACK_LABEL, PAIRS, OUT, load_attention,
                               stack)  # noqa: E402
from statinv_matched_fpr import tpr_at_fpr  # noqa: E402
from evaluate_extended_training_grid import fit  # noqa: E402

GRID = ROOT / 'pipbench' / 'results_paper' / 'equal_budget_grid'
FIG = ROOT / 'pipbench' / 'figures'


def main():
    t0 = time.time()
    roots = {
        'pgd': ROOT / 'pip/prelim/data_5000/features/pgd',
        'cw': ROOT / 'pip/prelim/data_cross_attack_5000/features/cw',
        'autoattack': ROOT / 'pip/prelim/data_new_attacks_5000/features/autoattack',
        'uap': ROOT / 'pip/prelim/data_new_attacks_5000/features/uap',
    }
    meta = {
        'pgd': json.load(open(ROOT / 'pip/prelim/data_5000/feature_meta.json')),
        'cw': [m for m in json.load(open(ROOT / 'pip/prelim/data_cross_attack_5000/feature_meta.json')) if m['attack'] == 'cw'],
        'new': json.load(open(ROOT / 'pip/prelim/data_new_attacks_5000/feature_meta_all.json')),
    }
    def ids(seq, split):
        return list(dict.fromkeys(m['image_id'] for m in seq if m['split'] == split))
    tr = {a: ids(meta['pgd'] if a == 'pgd' else meta['cw'] if a == 'cw' else meta['new'], 'train')[:PAIRS]
          for a in ATTACKS}
    va = ids(meta['pgd'], 'val')
    test_all = {a: ids(meta['pgd'] if a == 'pgd' else meta['cw'] if a == 'cw' else meta['new'], 'test')
                for a in ATTACKS}
    raw, stat = load_attention(roots, tr, va, test_all)
    common = sorted(set.intersection(*(set(v) for v in test_all.values())))
    common = [i for i in common if all((i, 0) in raw[a] and (i, 1) in raw[a] for a in ATTACKS)]
    yte = np.tile([0, 1], len(common))
    conds = {
        'PGD': [('pgd', tr['pgd'])],
        'PGD+C&W': [('pgd', tr['pgd'][:1500]), ('cw', tr['cw'][:1500])],
        'PGD+C&W+AutoAttack+UAP': [(a, tr[a][:750]) for a in ATTACKS],
    }
    rows = []
    for cond, parts in conds.items():
        ytr = np.tile([0, 1], sum(len(ids) for _, ids in parts))
        Xr = np.vstack([stack(raw[a], idx) for a, idx in parts])
        Xs = np.vstack([stack(stat[a], idx) for a, idx in parts])
        pip = fit(Xr, ytr)
        statclf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=1000)).fit(Xs, ytr)
        for a in ATTACKS:
            spip = pip.decision_function(stack(raw[a], common))
            sstat = statclf.decision_function(stack(stat[a], common))
            fp_p, tp_p, _ = roc_curve(yte, spip)
            fp_s, tp_s, _ = roc_curve(yte, sstat)
            rows.append({'train': cond, 'test': a,
                         'PIP_AUROC': round(float(roc_auc_score(yte, spip)), 4),
                         'StatInv_AUROC': round(float(roc_auc_score(yte, sstat)), 4),
                         'PIP_TPR@1%FPR': round(tpr_at_fpr(fp_p, tp_p, 0.01), 4),
                         'StatInv_TPR@1%FPR': round(tpr_at_fpr(fp_s, tp_s, 0.01), 4),
                         'PIP_TPR@2%FPR': round(tpr_at_fpr(fp_p, tp_p, 0.02), 4),
                         'StatInv_TPR@2%FPR': round(tpr_at_fpr(fp_s, tp_s, 0.02), 4)})
            r = rows[-1]
            print(f"{cond:24s} {a:10s} AUROC {r['PIP_AUROC']:.4f}->{r['StatInv_AUROC']:.4f} "
                  f"TPR@1% {r['PIP_TPR@1%FPR']:.4f}->{r['StatInv_TPR@1%FPR']:.4f} "
                  f"TPR@2% {r['PIP_TPR@2%FPR']:.4f}->{r['StatInv_TPR@2%FPR']:.4f}", flush=True)
    json.dump({'n_common_test': len(common), 'rows': rows},
              open(GRID / 'matched_fpr.json', 'w'), indent=2)

    # ---- Figures (same style as make_statinv_figures.py) ----
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    mpl.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 6.8, 'axes.titlesize': 7.5,
        'axes.labelsize': 7, 'xtick.labelsize': 5.6, 'ytick.labelsize': 6,
        'legend.fontsize': 6, 'figure.dpi': 300, 'savefig.dpi': 300,
        'savefig.bbox': 'tight', 'savefig.pad_inches': 0.08, 'axes.linewidth': 0.8,
        'axes.spines.top': False, 'axes.spines.right': False,
        'hatch.color': 'white', 'hatch.linewidth': 0.6,
    })
    C = {'blue': '#6285A5', 'orange': '#B9855E', 'green': '#6F907C',
         'red': '#A56B6B', 'purple': '#806D8F', 'gray': '#777777'}
    EDGE = 'white'
    attacks = ['PGD', 'C&W', 'AutoAttack', 'UAP']
    labels = ['PGD', 'C&W', 'AA', 'UAP']

    # Fig. 5 (unchanged PGD-only matched FPR)
    sub = [r for r in rows if r['train'] == 'PGD']
    sub.sort(key=lambda r: ATTACKS.index(r['test']))
    x = np.arange(4); w = 0.34
    p = [r['PIP_TPR@1%FPR'] for r in sub]; s = [r['StatInv_TPR@1%FPR'] for r in sub]
    fig, ax = plt.subplots(figsize=(3.8, 2.25))
    b1 = ax.bar(x-w/2, p, w, color=C['blue'], edgecolor=EDGE, linewidth=0.6, label='PIP-SVM')
    b2 = ax.bar(x+w/2, s, w, color=C['green'], edgecolor=EDGE, linewidth=0.6, hatch='///', label='StatInv')
    for b, v in zip(b1, p): ax.text(b.get_x()+b.get_width()/2, v+0.012, f'{v:.2f}', ha='center', fontsize=5.4)
    for b, v in zip(b2, s): ax.text(b.get_x()+b.get_width()/2, v+0.012, f'{v:.2f}', ha='center', fontsize=5.4)
    ax.set_xticks(x, attacks, fontsize=5.6)
    ax.set_ylim(0, 1.12); ax.set_ylabel('TPR @ 1% FPR')
    ax.set_title('Matched-FPR TPR (PGD-only training)')
    ax.legend(frameon=False, loc='upper right'); ax.grid(axis='y', alpha=0.2)
    fig.savefig(FIG/'fig5_statinv_matched_fpr_pgd.png'); plt.close(fig)

    # Fig. 6 (four-attack equal-budget matched FPR)
    sub = [r for r in rows if r['train'] == 'PGD+C&W+AutoAttack+UAP']
    sub.sort(key=lambda r: ATTACKS.index(r['test']))
    p = [r['PIP_TPR@1%FPR'] for r in sub]; s = [r['StatInv_TPR@1%FPR'] for r in sub]
    fig, ax = plt.subplots(figsize=(3.8, 2.25))
    b1 = ax.bar(x-w/2, p, w, color=C['blue'], edgecolor=EDGE, linewidth=0.6, label='PIP-SVM')
    b2 = ax.bar(x+w/2, s, w, color=C['green'], edgecolor=EDGE, linewidth=0.6, hatch='///', label='StatInv')
    for b, v in zip(b1, p): ax.text(b.get_x()+b.get_width()/2, v+0.012, f'{v:.2f}', ha='center', fontsize=5.4)
    for b, v in zip(b2, s): ax.text(b.get_x()+b.get_width()/2, v+0.012, f'{v:.2f}', ha='center', fontsize=5.4)
    ax.set_xticks(x, attacks, fontsize=5.6)
    ax.set_ylim(0, 1.12); ax.set_ylabel('TPR @ 1% FPR')
    ax.set_title('Matched-FPR TPR (equal-budget 4-attack training)')
    ax.legend(frameon=False, loc='upper right'); ax.grid(axis='y', alpha=0.2)
    fig.savefig(FIG/'fig6_statinv_matched_fpr_four.png'); plt.close(fig)

    # Fig. 7: 15x4 gain heatmap
    D = json.load(open(GRID / 'cross_attack_grid.json'))
    S = {(r['train'], r['test']): r['AUROC'] for r in D['rows']
         if r['config'] == 'StatInv' and r['threshold'] == 'tpr95'}
    P = {(r['train'], r['test']): r['AUROC'] for r in D['rows']
         if r['config'] == 'PIP-SVM' and r['threshold'] == 'tpr95'}
    conds = [c[0] for c in D['conditions']]
    M_s = np.array([[S[(c, a)] for a in ATTACKS] for c in conds])
    M_p = np.array([[P[(c, a)] for a in ATTACKS] for c in conds])
    M_d = M_s - M_p
    short = [c.replace('PGD+C&W+AutoAttack+UAP', 'All-4 (750x4)')
              .replace('+', '+') for c in conds]
    fig, ax = plt.subplots(figsize=(4.5, 5.0))
    im = ax.imshow(M_d, cmap='RdYlGn', vmin=0, vmax=0.07, aspect='auto')
    ax.set_xticks(np.arange(4), attacks, fontsize=6)
    ax.set_yticks(np.arange(len(conds)), short, fontsize=5.8)
    ax.set_xticks(np.arange(-0.5, 4, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(conds), 1), minor=True)
    ax.grid(which='minor', color='white', linewidth=0.7)
    for i in range(len(conds)):
        for j in range(4):
            ax.text(j, i, f'+{M_d[i,j]:.3f}', ha='center', va='center', fontsize=5.4,
                    color='white' if M_d[i,j] > 0.045 else '#222222')
    ax.set_title('StatInv − PIP-SVM: AUROC gain (equal 3000 pairs)', fontsize=7.5)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.ax.tick_params(labelsize=5.5)
    fig.savefig(FIG/'fig7_statinv_auroc_gain_grid.png'); plt.close(fig)

    # Fig. 8: equal-budget four-attack, four test attacks
    sub = sorted([r for r in D['rows'] if r['train'] == 'PGD+C&W+AutoAttack+UAP'
                  and r['config'] == 'StatInv' and r['threshold'] == 'tpr95'],
                 key=lambda r: ATTACKS.index(r['test']))
    x = np.arange(4); w = 0.34
    au = [r['AUROC'] for r in sub]; p10 = [r['precision_10to1'] for r in sub]
    fig, ax = plt.subplots(figsize=(3.8, 2.2))
    b1 = ax.bar(x-w/2, au, w, color=C['blue'], edgecolor=EDGE, linewidth=0.6, label='AUROC')
    ax.set_ylabel('AUROC'); ax.set_ylim(0.90, 1.01)
    for b, v in zip(b1, au): ax.text(b.get_x()+b.get_width()/2, v+0.003, f'{v:.4f}', ha='center', fontsize=5.4)
    ax2 = ax.twinx(); ax2.spines['top'].set_visible(False)
    b2 = ax2.bar(x+w/2, p10, w, color=C['purple'], edgecolor=EDGE, linewidth=0.6, hatch='///', label='P@10:1')
    ax2.set_ylabel('Precision @ 10:1', color=C['purple']); ax2.set_ylim(0.60, 1.01)
    for b, v in zip(b2, p10): ax2.text(b.get_x()+b.get_width()/2, v+0.004, f'{v:.3f}', ha='center', fontsize=5.4)
    ax.set_xticks(x, attacks, fontsize=5.6)
    ax.set_title('Equal-budget 4-attack training (750 per attack, FPR=0.0113)')
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1+h2, l1+l2, frameon=False, loc='lower left', fontsize=5.8)
    fig.savefig(FIG/'fig8_statinv_four_attack.png'); plt.close(fig)
    print(f'figures + matched FPR done in {time.time()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
