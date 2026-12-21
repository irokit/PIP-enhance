#!/usr/bin/env python3
"""QICD-v2: rank/sign based non-differentiable Q-space detector.

Motivation
----------
QICD-v1 exposed a differentiable logit built from PIP margin and visual hidden
states. A direct white-box attack therefore collapsed it to AUROC 0.026.
QICD-v2 removes those continuous, gradient-friendly inputs and computes a
detector from *discrete ordinal statistics* of Q-token geometry:

  * per-token L2 norms and pairwise cosine similarities;
  * within-sample rank percentiles (permutation-invariant);
  * sign histograms against fixed training quantiles;
  * pairwise-count and quantile-bin summaries.

The resulting score is piecewise constant with respect to small continuous
perturbations, so gradient-based white-box optimization through the detector
is ill-posed. Adaptive evaluation should therefore use black-box/OPT attacks,
not direct backpropagation through D(x).

This script trains/evaluates a linear model on the discrete Q descriptors and
reports clean/adv plus control conditions on held-out pairs.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve

from qicd import tpr_at_fpr

NAMES = ["clean", "adv", "restore", "induce", "random", "clean_swap"]


def rank_features(x):
    """Ordinal per-row statistics: invariant to monotone feature transforms."""
    x = np.asarray(x, dtype=np.float32)
    n, d = x.shape
    ranks = np.argsort(np.argsort(x, axis=1), axis=1).astype(np.float32) / max(d - 1, 1)
    feats = [
        ranks.mean(1),
        ranks.std(1),
        np.quantile(ranks, 0.1, axis=1),
        np.quantile(ranks, 0.25, axis=1),
        np.quantile(ranks, 0.5, axis=1),
        np.quantile(ranks, 0.75, axis=1),
        np.quantile(ranks, 0.9, axis=1),
    ]
    # Pairwise order statistics are O(d^2 log d) if done naively, so use
    # rank-difference quantiles from sorted ranks (cheap and stable).
    sr = np.sort(ranks, axis=1)
    diffs = np.diff(sr, axis=1)
    if diffs.shape[1] > 0:
        feats.extend([
            diffs.mean(1), diffs.std(1),
            np.quantile(diffs, 0.5, axis=1),
            np.quantile(diffs, 0.75, axis=1),
            np.quantile(diffs, 0.9, axis=1),
        ])
    return np.stack(feats, axis=1)


def sign_histogram(x, edges):
    x = np.asarray(x, dtype=np.float32)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        out.append(np.mean((x >= lo) & (x < hi), axis=1))
    out.append(np.mean(x >= edges[-1], axis=1))
    out.append(np.mean(x < edges[0], axis=1))
    return np.stack(out, axis=1)


def descriptor(qfeat, edges=None):
    """Piecewise-constant descriptor from Q geometry features."""
    qfeat = np.asarray(qfeat, dtype=np.float32)
    if edges is None:
        edges = np.quantile(qfeat, np.linspace(0.05, 0.95, 9), axis=0)
    # Column-wise rank is invariant to scaling/permutation; sign bins are
    # piecewise constant under small perturbations.
    col_ranks = np.argsort(np.argsort(qfeat, axis=0), axis=0).astype(np.float32) / max(len(qfeat) - 1, 1)
    feats = [rank_features(col_ranks), sign_histogram(qfeat, edges)]
    return np.concatenate(feats, axis=1), edges


def load(path):
    return list(np.load(path, allow_pickle=True)["rows"])


def features_by_names(rows, names, edges=None):
    X = []
    for n in names:
        q = np.stack([r[n]["qfeat"] for r in rows])
        f, e = descriptor(q, edges)
        X.append(f)
    return np.concatenate(X), e


def metrics(y, s):
    fpr, tpr, _ = roc_curve(y, s)
    pos = s[y == 1]
    cut = float(np.sort(pos)[max(0, int(0.05 * len(pos)) - 1)])
    pred = s >= cut
    tp = float(np.sum(pred & (y == 1)))
    fp = float(np.sum(pred & (y == 0)))
    return {
        "AUROC": float(roc_auc_score(y, s)),
        "AUCPR": float(average_precision_score(y, s)),
        "TPR@1%FPR": tpr_at_fpr(fpr, tpr, 0.01),
        "FPR@95%TPR": float(fpr[np.searchsorted(tpr, 0.95, side="left")]) if np.any(tpr >= 0.95) else 1.0,
        "TPR@thr": tp / max(1.0, float((y == 1).sum())),
        "FPR@thr": fp / max(1.0, float((y == 0).sum())),
        "Precision@10:1": tp / (tp + 10 * fp) if (tp + 10 * fp) > 0 else 0.0,
        "threshold": cut,
        "n": int(len(y)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="pipbench/results/qicd_true_counterfactual_train/counterfactual.npz")
    ap.add_argument("--test", default="pipbench/results/qicd_true_counterfactual_val/counterfactual.npz")
    ap.add_argument("--out", default="pipbench/results/qicd_v2_ranksign")
    ap.add_argument("--C", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tr, te = load(a.train), load(a.test)
    Xtr, edges = features_by_names(tr, NAMES)
    Xte, _ = features_by_names(te, NAMES, edges=edges)
    ytr = np.concatenate([np.full(len(tr), 1 if n in ("adv", "induce") else 0) for n in NAMES])
    yte = np.concatenate([np.full(len(te), 1 if n in ("adv", "induce") else 0) for n in NAMES])
    model = make_pipeline(StandardScaler(), LogisticRegression(C=a.C, max_iter=2000))
    model.fit(Xtr, ytr)
    s = model.decision_function(Xte)

    cond = {}
    start = 0
    for n in NAMES:
        cs = s[start:start+len(te)]
        cond[n] = {"mean": float(cs.mean()), "std": float(cs.std()), "count": int(len(cs))}
        start += len(te)

    payload = {
        "args": vars(a),
        "headline": metrics(yte, s),
        "conditions": cond,
        "note": "QICD-v2 uses discrete rank/sign Q geometry only; no PIP margin or recipient hidden states.",
    }
    json.dump(payload, open(out / "qicd_v2_eval.json", "w"), indent=2)
    np.savez(out / "edges.npz", edges=edges)
    print(json.dumps({"headline": payload["headline"], "conditions": cond}, indent=2))


if __name__ == "__main__":
    main()
