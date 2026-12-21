#!/usr/bin/env python3
"""QICD-v2 with quantized Q-geometry features.

Design goal: remove the smooth differentiable shortcut exploited by the
QICD-v1 adaptive attack.  The detector consumes only Q-Former query tokens
(no PIP attention, no visual hidden states), converts their PERMUTATION-
INVARIANT geometry into ordinal bins learned from training data, and trains a
linear head on those bins.  The score is piecewise constant in each Q feature,
so direct pixel-gradient backpropagation through D(x) vanishes almost
everywhere; attacks must use black-box / straight-through surrogates.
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


def q_geometry(q):
    """32x768 Q tokens -> 2032-dim permutation-invariant descriptor."""
    q = np.asarray(q, dtype=np.float32)
    if q.ndim == 3:
        q = q[0]
    qn = q / (np.linalg.norm(q, axis=-1, keepdims=True) + 1e-6)
    mean = qn.mean(axis=0)
    std = qn.std(axis=0)
    sim = qn @ qn.T
    tri = np.triu_indices(q.shape[0], k=1)
    return np.concatenate([mean, std, sim[tri]], axis=0)


def fit_bins(X, lo=0.005, hi=0.995, n=200):
    qs = np.linspace(lo, hi, n)
    return np.quantile(X, qs, axis=0).astype(np.float32)


def quantize(X, edges):
    """Per-column ordinal bin index (piecewise constant and scale-free)."""
    X = np.asarray(X, dtype=np.float32)
    out = np.empty_like(X, dtype=np.int16)
    for j in range(X.shape[1]):
        out[:, j] = np.searchsorted(edges[:, j], X[:, j], side="left")
    return out.astype(np.float32) / max(len(edges), 1)


def load_rows(path):
    return list(np.load(path, allow_pickle=True)["rows"])


def feature_sets(rows, edges=None):
    X = {}
    for name in NAMES:
        X[name] = np.stack([q_geometry(r[name]["qfeat_tokens"]) if "qfeat_tokens" in r[name]
                            else r[name]["qfeat"] for r in rows])
    return X


def build_train_test(tr, te, lo, hi, nbins):
    Xtr = {n: np.stack([r[n]["qfeat"] for r in tr]) for n in NAMES}
    Xte = {n: np.stack([r[n]["qfeat"] for r in te]) for n in NAMES}
    pooled = np.concatenate([Xtr[n] for n in ("clean", "adv")], axis=0)
    edges = fit_bins(pooled, lo=lo, hi=hi, n=nbins)
    return {n: quantize(Xtr[n], edges) for n in NAMES}, \
           {n: quantize(Xte[n], edges) for n in NAMES}, edges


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
    ap.add_argument("--out", default="pipbench/results/qicd_v2_quantized")
    ap.add_argument("--lo", type=float, default=0.005)
    ap.add_argument("--hi", type=float, default=0.995)
    ap.add_argument("--nbins", type=int, default=200)
    ap.add_argument("--C", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    tr, te = load_rows(a.train), load_rows(a.test)
    Xtr, Xte, edges = build_train_test(tr, te, a.lo, a.hi, a.nbins)
    ytr = np.concatenate([np.zeros(len(tr)), np.ones(len(tr))])
    yte = np.concatenate([np.zeros(len(te)), np.ones(len(te))])
    ftr = np.concatenate([Xtr["clean"], Xtr["adv"]], axis=0)
    fte = np.concatenate([Xte["clean"], Xte["adv"]], axis=0)
    model = make_pipeline(StandardScaler(), LogisticRegression(C=a.C, max_iter=5000))
    model.fit(ftr, ytr)
    s = model.decision_function(fte)

    cond = {}
    for n in NAMES:
        cs = model.decision_function(Xte[n])
        cond[n] = {"mean": float(cs.mean()), "std": float(cs.std()), "count": int(len(cs))}
    payload = {
        "args": vars(a),
        "headline": metrics(yte, s),
        "conditions": cond,
        "mechanism": "ordinal-binned permutation-invariant Q geometry; no PIP margin or recipient hidden states",
    }
    json.dump(payload, open(out / "qicd_v2_eval.json", "w"), indent=2)
    np.savez_compressed(out / "bins.npz", edges=edges)
    print(json.dumps({"headline": payload["headline"], "conditions": cond}, indent=2))


if __name__ == "__main__":
    main()
