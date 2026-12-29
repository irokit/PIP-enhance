#!/usr/bin/env python3
"""Reproducible cross-resolution StatInv weight reuse evaluation.

Data: crossres_attentions.npz (200 Qwen2.5-VL clean/own-PGD pairs at
min_pixels=max_pixels=256*28*28 [T_lo=256] and 576*28*28 [T_hi=576]).

Protocol:
  * 80/20 image split (seed 0); C=0.1 for StandardScaler + LogisticRegression,
    selected by 5-fold CV AUROC on the SOURCE training split in crossres_results.json.
  * Representation: per-head L1-normalized attention a/(sum_t a + 0.05) followed
    by the paper's symmetric readout (max/mean/smoothed entropy), fixed 1728-d.
  * Zero-shot weight reuse: frozen source LR weights w, b are applied to the
    target resolution after an UNAUTHORIZED-FREE clean calibration using only
    unlabeled clean calibration images at the target resolution (mean/std of
    standardized per-head statistics). This is the "clean calibration" protocol:
    it requires no target adversarial samples and no target labels.
  * Source q99 threshold from clean source train scores is reused unchanged.
"""
import json, sys
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'pipbench' / 'scripts'))
from statinv_matched_fpr import tpr_at_fpr  # noqa: E402

OUT = ROOT / 'pipbench/results_paper/cross_arch/qwen25vl_3b'
D = np.load(OUT / 'crossres_attentions.npz')
A = {'lo': np.concatenate([D['lo_clean'], D['lo_adv']], 0),
     'hi': np.concatenate([D['hi_clean'], D['hi_adv']], 0)}


def statinv_l1(a, eps=0.05):
    N = len(a)
    x = a.reshape(N, -1, a.shape[-1])
    p = x / (x.sum(-1, keepdims=True) + eps)
    return np.concatenate([p.max(2).reshape(N, -1), p.mean(2).reshape(N, -1),
                           -(p * np.log(p + eps)).sum(2).reshape(N, -1)], axis=1).astype(np.float32)


def metrics(y, s, q99, n_te):
    fp, tp, _ = roc_curve(y, s)
    return {'AUROC': round(float(roc_auc_score(y, s)), 4),
            'TPR@1%FPR': round(float(tpr_at_fpr(fp, tp, 0.01)), 4),
            'FPR@q99': round(float((s[:n_te] >= q99).mean()), 4),
            'TPR@q99': round(float((s[n_te:] >= q99).mean()), 4)}


def main():
    n = len(D['lo_clean']); y = np.r_[np.zeros(n), np.ones(n)]
    perm = np.random.default_rng(0).permutation(n)
    ntr = int(n * 0.8); tr, te = perm[:ntr], perm[ntr:]
    tr2, te2 = np.r_[tr, n + tr], np.r_[te, n + te]
    R = {r: statinv_l1(A[r]) for r in ('lo', 'hi')}
    res = {'n': n, 'n_train': ntr, 'n_test': len(te), 'T_lo': 256, 'T_hi': 576,
           'dim': int(R['lo'].shape[1]), 'C': 0.1, 'eps': 0.05,
           'protocol': '80/20 split seed=0; source CV selects C; frozen LR weights; target clean-only mean/std calibration; source q99 threshold',
           'results': {}}
    for src, dst in [('lo', 'hi'), ('hi', 'lo')]:
        sc = StandardScaler().fit(R[src][tr2])
        clf = LogisticRegression(C=0.1, max_iter=1000).fit(sc.transform(R[src][tr2]), y[tr2])
        q99 = float(np.quantile(clf.decision_function(sc.transform(R[src][tr2])[:ntr]), 0.99))
        s_in = clf.decision_function(sc.transform(R[src][te2]))
        Xc = sc.transform(R[dst][tr])
        mu, sd = Xc.mean(0), Xc.std(0) + 1e-6
        s_re = clf.decision_function((sc.transform(R[dst][te2]) - mu) / sd)
        res['results'][f'{src}->{dst}'] = {
            'within': metrics(y[te2], s_in, q99, len(te)),
            'clean_calibrated_reuse': metrics(y[te2], s_re, q99, len(te)),
        }
    out = OUT / 'crossres_reuse_final.json'
    json.dump(res, open(out, 'w'), indent=2, ensure_ascii=False)
    print(json.dumps(res['results'], indent=2, ensure_ascii=False))
    print('wrote', out)


if __name__ == '__main__':
    main()
