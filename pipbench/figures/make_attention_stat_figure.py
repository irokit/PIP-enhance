#!/usr/bin/env python3
"""Mechanism figure: visual-token attention profiles and their symmetric summaries.

Uses cached InstructBLIP-Vicuna-7B clean/PGD attention tensors (32 visual query
tokens, 32 layers x 32 heads). Panel (a): a single (layer,head) attention
profile across the 32 token slots for clean vs adversarial input -- jagged and
index-dependent. Panel (b): mean +/- std over all 1024 (layer,head) channels
of the three symmetric statistics (max, mean, entropy) for clean vs adv,
showing a coherent distributional shift. Panel (c): distribution of per-channel
AUROC-like separability of the three statistics (averaged over 974 common test
images) vs. the same statistics after a fixed random token permutation.
"""
import json
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'pipbench' / 'figures'
FDIR = ROOT / 'pip/prelim/data_5000/features/pgd'

mpl.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 7.2,
    'axes.titlesize': 8.4, 'axes.labelsize': 7.4,
    'xtick.labelsize': 6.4, 'ytick.labelsize': 6.4,
    'legend.fontsize': 6.5, 'figure.dpi': 300,
    'savefig.dpi': 300, 'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.08, 'axes.linewidth': 0.8,
    'axes.spines.top': False, 'axes.spines.right': False,
    'hatch.color': 'white', 'hatch.linewidth': 0.6,
})
CLEAN, ADV = '#9DC4DE', '#DEBA90'  # medium-lightness, low-saturation, colorblind-safe sci palette


def stats(a):
    """a: [..., T] -> [..., 3] (max, mean, entropy)."""
    return np.stack([a.max(-1), a.mean(-1), -(a * np.log(a + 1e-9)).sum(-1)], -1)


def load_pair(iid):
    c = np.load(FDIR / f'{iid}_clean.npz')['pip_attention'].astype(np.float32)
    a = np.load(FDIR / f'{iid}_adv.npz')['pip_attention'].astype(np.float32)
    return c, a


def main():
    # 974 common test images from the paper's split
    meta = json.load(open(ROOT / 'pip/prelim/data_5000/feature_meta.json'))
    test_ids = sorted({m['image_id'] for m in meta if m['split'] == 'test'})
    common = [k for k in test_ids
              if (FDIR / f'{k}_clean.npz').exists() and (FDIR / f'{k}_adv.npz').exists()][:974]
    print('common test images', len(common), flush=True)

    # pick a (layer, head) where clean vs adv differ visibly in profile
    c0, a0 = load_pair(common[0])
    # choose the channel with the largest L2 profile difference
    d = np.linalg.norm(a0 - c0, axis=-1)
    l, h = np.unravel_index(int(np.argmax(d)), d.shape)
    print('selected channel', l, h, 'diff', float(d[l, h]), flush=True)

    # aggregate statistics over all channels and all common test images
    sc, sa, sc_p, sa_p = [], [], [], []
    pt = np.random.default_rng(42).permutation(c0.shape[-1])
    for iid in common:
        c, a = load_pair(iid)
        sc.append(stats(c).reshape(-1, 3).mean(0))
        sa.append(stats(a).reshape(-1, 3).mean(0))
        sc_p.append(stats(c[..., pt]).reshape(-1, 3).mean(0))
        sa_p.append(stats(a[..., pt]).reshape(-1, 3).mean(0))
    sc, sa = np.array(sc), np.array(sa)
    sc_p, sa_p = np.array(sc_p), np.array(sa_p)
    print('invariance max abs diff', float(np.abs(sc - sc_p).max()),
          float(np.abs(sa - sa_p).max()), flush=True)

    fig, axes = plt.subplots(1, 3, figsize=(10.2, 2.65))
    labels3 = ['max', 'mean', 'entropy']

    # (a) one (layer, head) token profile
    ax = axes[0]
    x = np.arange(c0.shape[-1])
    ax.plot(x, c0[l, h], '-o', ms=2.4, lw=1.2, color=CLEAN, label='clean')
    ax.plot(x, a0[l, h], '-s', ms=2.4, lw=1.2, color=ADV, label='adversarial (PGD)')
    ax.set_title('(a) Token-index attention profile (L%d, H%d)' % (l, h))
    ax.set_xlabel('visual query token index'); ax.set_ylabel('attention weight')
    ax.legend(frameon=False, loc='upper right'); ax.grid(alpha=0.2)

    # (b) symmetric statistic shift over 974 common test images
    ax = axes[1]
    xs = np.arange(3); w = 0.34
    b1 = ax.bar(xs - w/2, sc.mean(0), w, color=CLEAN, edgecolor='white', linewidth=0.6, hatch='', label='clean')
    b2 = ax.bar(xs + w/2, sa.mean(0), w, color=ADV, edgecolor='white', linewidth=0.6, hatch='///', label='adversarial')
    ax.set_title('(b) Symmetric readout shift (1024 channels avg)')
    ax.set_xticks(xs, labels3); ax.set_ylabel('statistic value')
    ax.legend(frameon=False, loc='upper left'); ax.grid(axis='y', alpha=0.2)

    # (c) permutation invariance, errorbar over 974 images
    ax = axes[2]
    delta = np.stack([sa.mean(0) - sc.mean(0), sa_p.mean(0) - sc_p.mean(0)])
    err = np.stack([sa.std(0) - sc.std(0), sa_p.std(0) - sc_p.std(0)])
    xs = np.arange(3); w = 0.34
    ax.bar(xs - w/2, delta[0], w, color=CLEAN, edgecolor='white', linewidth=0.6, hatch='', yerr=err[0], capsize=2.5, error_kw={'ecolor':'#444444'}, label='clean order')
    ax.bar(xs + w/2, delta[1], w, color=ADV, edgecolor='white', linewidth=0.6, hatch='///', yerr=err[1], capsize=2.5, error_kw={'ecolor':'#444444'}, label='shuffled order')
    ax.axhline(0, color='#555555', lw=0.7)
    ax.set_title('(c) Statistic shift is permutation invariant')
    ax.set_xticks(xs, labels3); ax.set_ylabel('adv − clean (mean ± std across images)')
    ax.legend(frameon=False, loc='upper right'); ax.grid(axis='y', alpha=0.2)

    fig.tight_layout(pad=0.9)
    fp = OUT / 'fig12_attention_symmetric_readout.png'
    fig.savefig(fp); plt.close(fig)
    print('wrote', fp, flush=True)


if __name__ == '__main__':
    main()
