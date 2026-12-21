#!/usr/bin/env python3
"""QICD-v3: randomized multi-view Q-space detector.

QICD-v2 uses one deterministic ordinalized Q-geometry descriptor. QICD-v3
instead averages K randomized views of the Q token matrix:

  view k:  subset/project Q tokens -> order-invariant geometry -> ordinal bins
  score:   median_k g(theta, view_k)

Randomized views make a white-box STE attack noisy and biased because the
attacker must reduce the detector score across incompatible random projections.
The implementation here uses Q-token-level randomization that can be applied
to cached 32x768 Q tokens. Image-transform views can be added later by
re-extracting Q tokens under T_k(x).
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve

from qicd import features, load_pairs, tpr_at_fpr

VIEWS = 4
SEED = 42
TOKENS = 24
PROJ_DIM = 192


def make_views(seed=SEED, views=VIEWS, tokens=TOKENS, proj_dim=PROJ_DIM):
    rng = np.random.default_rng(seed)
    specs = []
    for _ in range(views):
        idx = np.sort(rng.choice(32, tokens, replace=False))
        P = rng.normal(size=(768, proj_dim)).astype(np.float32) / np.sqrt(proj_dim)
        specs.append((idx, P))
    return specs


def view_features(q, specs):
    q = np.asarray(q, dtype=np.float32)
    if q.ndim == 2:
        q = q[None]
    outs = []
    for idx, P in specs:
        z = q[:, idx, :] @ P
        outs.append(features(z).astype(np.float32))
    return np.stack(outs, axis=1)  # (batch, views, feat_dim)


def quantize_views(F, edges):
    """F: (batch, views, dim), edges: (bins, dim)."""
    out = np.empty(F.shape, dtype=np.float32)
    for j in range(F.shape[-1]):
        e = edges[:, j]
        out[:, :, j] = np.searchsorted(e, F[:, :, j], side="left").astype(np.float32) / len(e)
    return out


def fit_edges(F, lo=0.005, hi=0.995, nbins=200):
    flat = F.reshape(-1, F.shape[-1])
    return np.quantile(flat, np.linspace(lo, hi, nbins), axis=0).astype(np.float32)


def aggregate_scores(qv, heads, edges, specs):
    F = view_features(qv, specs)
    Q = quantize_views(F, edges)
    scores = []
    for k, model in enumerate(heads):
        scores.append(model.decision_function(Q[:, k, :]))
    return np.median(np.stack(scores, axis=1), axis=1)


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


def load_q_pairs(root, limit=None):
    rows = load_pairs(root)
    if limit is not None:
        rows = rows[:limit]
    return [(r["id"], r["qc"], r["qa"]) for r in rows]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-tokens", default="pipbench/results/q_tokens_pgd_train260")
    ap.add_argument("--test-tokens", default="pipbench/results/q_tokens_pgd_val100")
    ap.add_argument("--out", default="pipbench/results/qicd_v3_multiview")
    ap.add_argument("--views", type=int, default=VIEWS)
    ap.add_argument("--tokens", type=int, default=TOKENS)
    ap.add_argument("--proj-dim", type=int, default=PROJ_DIM)
    ap.add_argument("--nbins", type=int, default=200)
    ap.add_argument("--C", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=SEED)
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    specs = make_views(a.seed, a.views, a.tokens, a.proj_dim)

    tr = load_q_pairs(a.train_tokens)
    te = load_q_pairs(a.test_tokens)
    tr_q = np.stack([x for r in tr for x in (r[1], r[2])])
    te_q = np.stack([x for r in te for x in (r[1], r[2])])
    ytr = np.tile([0, 1], len(tr))
    yte = np.tile([0, 1], len(te))

    Ftr = view_features(tr_q, specs)
    Fte = view_features(te_q, specs)
    edges = fit_edges(Ftr, nbins=a.nbins)
    Qtr, Qte = quantize_views(Ftr, edges), quantize_views(Fte, edges)
    heads = [make_pipeline(StandardScaler(), LogisticRegression(C=a.C, max_iter=5000))
             .fit(Qtr[:, k, :], ytr) for k in range(a.views)]
    s = aggregate_scores(te_q, heads, edges, specs)
    result = metrics(yte, s)
    payload = {
        "args": vars(a),
        "headline": result,
        "mechanism": "randomized Q-token subset + random projection views; per-view ordinal bins; median score aggregation",
    }
    json.dump(payload, open(out / "qicd_v3_eval.json", "w"), indent=2)
    np.savez_compressed(
        out / "qicd_v3_head.npz",
        idx=np.stack([x[0] for x in specs]),
        proj=np.stack([x[1] for x in specs]),
        edges=edges,
        mean=np.stack([h[0].mean_ for h in heads]),
        scale=np.stack([h[0].scale_ for h in heads]),
        coef=np.stack([h[-1].coef_[0] for h in heads]),
        intercept=np.array([float(h[-1].intercept_[0]) for h in heads]),
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
