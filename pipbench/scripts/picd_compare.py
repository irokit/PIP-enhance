#!/usr/bin/env python3
"""Finite-sample baseline comparison for low-prior VLM adversarial detection.

Compares, on the same cached multi-probe attention features:
  - single-probe LinearSVC scores;
  - multi-probe concatenated LinearSVC scores;
  - PICD one-class conformal scores.
The PIP attention cache used here stores the first generated token, matching PIP.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score, roc_curve, average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from pipbench.scripts.common import tpr_at_fpr, fpr_at_tpr
from pipbench.scripts.picd_offline import (
    PICD, common_ids, load_meta, load_multiprobe, matrix,
)


def flat(features):
    return features.reshape(features.shape[0], -1)


def conformal_metrics(y, pval, q=0.05, ratio=10):
    pred = pval <= q
    tp = float(np.sum(pred & (y == 1)))
    fp = float(np.sum(pred & (y == 0)))
    return {
        'TPR@conformal': tp / max(1, (y == 1).sum()),
        'FPR@conformal': fp / max(1, (y == 0).sum()),
        'Precision@ratio': tp / (tp + ratio * fp) if tp + ratio * fp > 0 else 0.0,
    }


def roc_metrics(y, score):
    fpr, tpr, _ = roc_curve(y, score)
    return {
        'AUROC': float(roc_auc_score(y, score)),
        'AUCPR': float(average_precision_score(y, score)),
        'TPR@1%FPR': float(tpr_at_fpr(fpr, tpr, 0.01)),
        'FPR@95%TPR': float(fpr_at_tpr(fpr, tpr, 0.95)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pgd-dir', default='pip/prelim/data_multiprobe/pgd')
    ap.add_argument('--pgd-meta', default='pip/prelim/data_multiprobe/pgd/multiprobe_meta.json')
    ap.add_argument('--uap-dir', default='pip/prelim/data_multiprobe/uap')
    ap.add_argument('--uap-meta', default='pip/prelim/data_multiprobe/uap/multiprobe_meta.json')
    ap.add_argument('--limit', type=int, default=1000)
    ap.add_argument('--k', type=int, default=16)
    ap.add_argument('--lam', type=float, default=1.0)
    ap.add_argument('--out', default='pip/prelim/picd_compare')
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
    utest = common_ids(uap, us, set(), 'test', a.limit)
    print('ids', len(train), len(val), len(test), len(utest), flush=True)

    xtr = matrix(pgd, train, probes, 0)
    xtr_adv = matrix(pgd, train, probes, 1)
    ytr = np.r_[np.zeros(len(train)), np.ones(len(train))]
    clf_tr = np.concatenate([flat(xtr), flat(xtr_adv)])
    clf = make_pipeline(
        StandardScaler(), PCA(n_components=min(64, len(train) - 1), random_state=42),
        LinearSVC(C=10, dual=False, max_iter=5000),
    ).fit(clf_tr, ytr)

    picd = PICD(k=a.k, lam=a.lam, n_probes=3).fit(xtr)
    picd.fit_conformal(picd.score(matrix(pgd, val, probes, 0)))

    datasets = {
        'pgd': (matrix(pgd, test, probes, 0), matrix(pgd, test, probes, 1)),
        'uap': (matrix(uap, utest, probes, 0), matrix(uap, utest, probes, 1)),
    }
    results = []
    for name, (xc, xa) in datasets.items():
        y = np.r_[np.zeros(len(xc)), np.ones(len(xa))]
        X = np.concatenate([flat(xc), flat(xa)])
        svc_score = clf.decision_function(X)
        probe_scores = []
        for qi in probes:
            ids_here = test if name == 'pgd' else utest
            store_here = pgd if name == 'pgd' else uap
            probe = np.stack([store_here[(i, 0, qi)] for i in ids_here])
            probe_adv = np.stack([store_here[(i, 1, qi)] for i in ids_here])
            pscore = np.concatenate([flat(probe), flat(probe_adv)], axis=0)
            probe_scores.append(pscore)
        picd_score = np.r_[picd.score(xc), picd.score(xa)]
        picd_pval = picd.pvalue(picd_score)

        row = {'attack': name, 'n': int(len(y))}
        row['multi_svc'] = roc_metrics(y, svc_score)
        row['picd'] = roc_metrics(y, picd_score)
        row['picd']['conformal'] = conformal_metrics(y, picd_pval)
        row['single_svc'] = []
        for qi, ps in enumerate(probe_scores):
            # Use each probe's mean attention mass over the 32 image tokens as
            # the scalar score; this avoids treating a flattened map as one score.
            scalar = np.linalg.norm(ps.reshape(len(y), -1), axis=1)
            row['single_svc'].append({'probe': qi, **roc_metrics(y, scalar)})
        results.append(row)
        print(name, 'multi_svc', row['multi_svc']['AUROC'], 'picd', row['picd']['AUROC'],
              'picd_conf', row['picd']['conformal'], flush=True)

    json.dump({'args': vars(a), 'results': results}, open(out / 'comparison.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
