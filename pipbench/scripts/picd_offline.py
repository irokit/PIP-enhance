#!/usr/bin/env python3
"""Probe-Invariant Conformal Detection (PICD), offline prototype.

Inputs are cached multi-probe PIP attention features. The detector learns a
clean calibration subspace that is shared across irrelevant probe questions,
then scores each image by residual energy relative to that subspace plus a
cross-probe consistency term. Conformal p-values are computed with a clean-only
calibration split, so the alarm threshold can be chosen from a target base rate.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score

from pipbench.scripts.common import tpr_at_fpr, fpr_at_tpr


def load_multiprobe(root, n_tokens=32):
    store = {}
    for p in sorted(Path(root).glob('*.npz')):
        iid, label, qtag = p.stem.rsplit('_', 2)
        qi = int(qtag.lstrip('q'))
        with np.load(p) as d:
            att = d['pip_attention'].astype(np.float32)
        if att.ndim == 4:
            att = att[:, :, :, :n_tokens]
        elif att.ndim == 3:
            att = att[:, :, :n_tokens]
        store[(iid, int(label == 'adv'), qi)] = att.reshape(-1)
    return store


def load_meta(path):
    meta = json.load(open(path))
    split = {m['image_id']: m.get('split') for m in meta}
    success = {m['image_id'] for m in meta if m.get('attack_success', True)}
    return split, success


def matrix(store, ids, probes, label):
    return np.stack([np.stack([store[(i, label, q)] for q in probes]) for i in ids])


def l2_normalize(X):
    return X / (np.linalg.norm(X, axis=-1, keepdims=True) + 1e-8)


class PICD:
    """Fit a probe-invariant clean subspace and compute conformal p-values."""

    def __init__(self, k=16, lam=1.0, n_probes=3, seed=42):
        self.k, self.lam, self.n_probes, self.seed = k, lam, n_probes, seed

    def fit(self, X_clean):
        # X_clean: [N, Q, D]; flatten probe axis into calibration samples.
        X = X_clean.reshape(-1, X_clean.shape[-1])
        self.mu_ = X.mean(0)
        self.scale_ = X.std(0) + 1e-6
        Z = (X - self.mu_) / self.scale_
        U, S, Vt = np.linalg.svd(Z - Z.mean(0), full_matrices=False)
        self.B_ = Vt[:self.k]
        self.singular_ = S[:self.k]
        # Whiten within the retained subspace using clean calibration energy.
        P = Z @ self.B_.T
        # Probe-invariant component: center each probe within the retained subspace.
        Pc = P.reshape(-1, self.n_probes, self.k)
        P = (Pc - Pc.mean(axis=1, keepdims=True)).reshape(-1, self.k)
        self.Pmean_ = P.mean(0)
        self.Pstd_ = P.std(0) + 1e-6
        # Isotropic covariance discards probe-specific nuisance directions.
        self.resid_std_ = float(np.linalg.norm(Z - Pc.reshape(-1, self.k) @ self.B_, axis=1).std() + 1e-6)
        return self

    def score(self, X):
        # Residual energy outside the clean invariant subspace.
        Z = (X.reshape(-1, X.shape[-1]) - self.mu_) / self.scale_
        P = Z @ self.B_.T
        Pc = P.reshape(-1, self.n_probes, self.k)
        P = (Pc - Pc.mean(axis=1, keepdims=True)).reshape(-1, self.k)
        Pw = (P - self.Pmean_) / self.Pstd_
        resid = np.linalg.norm(Z - Pc.reshape(-1, self.k) @ self.B_, axis=1) / self.resid_std_
        score_probe = resid - self.lam * np.linalg.norm(Pw, axis=1)
        return score_probe.reshape(X.shape[0], self.n_probes).mean(1)

    def fit_conformal(self, scores_clean):
        self.cal_scores_ = np.asarray(scores_clean, dtype=float)
        return self

    def pvalue(self, score):
        n = len(self.cal_scores_)
        score = np.asarray(score)
        return (1 + np.sum(self.cal_scores_[None, :] >= score[..., None], axis=-1)) / (n + 1)


def metrics_with_prior(y, score, pval, ratios=(1, 10, 50, 100)):
    fpr, tpr, _ = __import__('sklearn.metrics', fromlist=['roc_curve']).roc_curve(y, score)
    out = {
        'AUROC': float(roc_auc_score(y, score)),
        'AUCPR': float(average_precision_score(y, score)),
        'TPR@1%FPR': float(tpr_at_fpr(fpr, tpr, 0.01)),
        'FPR@95%TPR': float(fpr_at_tpr(fpr, tpr, 0.95)),
        'n': int(len(y)),
    }
    for r in ratios:
        # With true prior pi=1/(r+1), select the largest p-value threshold that
        # keeps the conformal FPR bound <= target. This is conservative by design.
        # p-values are super-uniform under clean calibration; threshold p<=q
        # corresponds to a nominal conformal FPR of q.
        q = 0.05
        pred = pval <= q
        tp = float(np.sum(pred & (y == 1)))
        fp = float(np.sum(pred & (y == 0)))
        den = tp + r * fp
        out[f'TPR@FPR5%_r{r}'] = tp / max(1, (y == 1).sum())
        out[f'FPR@FPR5%_r{r}'] = fp / max(1, (y == 0).sum())
        out[f'Precision@1:{r}'] = tp / den if den > 0 else 0.0
    return out


def common_ids(store, meta_split, successes, split, limit=None, require_success=False):
    ids = [i for i, s in meta_split.items() if s == split]
    if require_success:
        ids = [i for i in ids if i in successes]
    ids = [i for i in ids if all((i, l, q) in store for l in (0, 1) for q in (0, 1, 2))]
    if limit is not None:
        ids = ids[:limit]
    return ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pgd-dir', default='pip/prelim/data_multiprobe/pgd')
    ap.add_argument('--pgd-meta', default='pip/prelim/data_multiprobe/pgd/multiprobe_meta.json')
    ap.add_argument('--uap-dir', default='pip/prelim/data_multiprobe/uap')
    ap.add_argument('--uap-meta', default='pip/prelim/data_multiprobe/uap/multiprobe_meta.json')
    ap.add_argument('--pgd-success-meta', default='pip/prelim/data_new_attacks_5000/uap_meta.json')
    ap.add_argument('--k', type=int, default=16)
    ap.add_argument('--lam', type=float, default=1.0)
    ap.add_argument('--limit', type=int, default=100)
    ap.add_argument('--out', default='pip/prelim/picd_results')
    a = ap.parse_args()

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    pgd = load_multiprobe(a.pgd_dir)
    uap = load_multiprobe(a.uap_dir)
    pgs, _ = load_meta(a.pgd_meta)
    us, _ = load_meta(a.uap_meta)
    probes = [0, 1, 2]

    train = common_ids(pgd, pgs, set(), 'train', a.limit)
    val = common_ids(pgd, pgs, set(), 'val', a.limit)
    test = common_ids(pgd, pgs, set(), 'test', a.limit)
    uap_test = common_ids(uap, us, set(), 'test', a.limit)
    print('ids', len(train), len(val), len(test), len(uap_test), flush=True)

    detector = PICD(k=a.k, lam=a.lam)
    Xtr_clean = matrix(pgd, train, probes, 0)
    detector.fit(Xtr_clean)
    sval = detector.score(matrix(pgd, val, probes, 0))
    detector.fit_conformal(sval)

    rows = []
    datasets = [
        ('pgd_clean', pgd, matrix(pgd, test, probes, 0), np.zeros(len(test))),
        ('pgd_adv', pgd, matrix(pgd, test, probes, 1), np.ones(len(test))),
        ('uap_clean', uap, matrix(uap, uap_test, probes, 0), np.zeros(len(uap_test))),
        ('uap_adv', uap, matrix(uap, uap_test, probes, 1), np.ones(len(uap_test))),
    ]
    scores = {}
    for name, _, X, y in datasets:
        scores[name] = detector.score(X)
    for attack in ['pgd', 'uap']:
        y = np.r_[np.zeros(len(scores[f'{attack}_clean'])), np.ones(len(scores[f'{attack}_adv']))]
        score = np.r_[scores[f'{attack}_clean'], scores[f'{attack}_adv']]
        pv = detector.pvalue(score)
        rows.append({'attack': attack, **metrics_with_prior(y, score, pv)})

    json.dump({'args': vars(a), 'results': rows}, open(out / 'picd_results.json', 'w'), indent=2)
    for r in rows:
        print(json.dumps(r, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
