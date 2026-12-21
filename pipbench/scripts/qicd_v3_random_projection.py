#!/usr/bin/env python3
"""QICD-v3-R: on-the-fly randomized projection Q-space detector.

Unlike qicd_v3_multiview.py, projections are NOT stored in the checkpoint.
At every training/evaluation step we sample

    idx ~ subset of Q tokens
    P ~ N(0, 1/sqrt(d)) in R^{768 x d}

and compute an order-invariant descriptor of Q[:, idx] @ P. A single shared
head g is trained over sampled projections, so g must learn features that are
invariant across random projections rather than memorising fixed views.

At inference the detector draws K fresh projections from a public seed and
takes the median score. A white-box STE attack sees only the current sampled
views; without EOT its gradient is a noisy surrogate of a different detector
than the one used for evaluation.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve

from qicd import load_pairs, tpr_at_fpr

DIM = 768
TOKENS = 24
NBINS = 200


def sample_projection(rng, tokens=TOKENS, proj_dim=DIM):
    idx = np.sort(rng.choice(32, tokens, replace=False))
    if proj_dim == 768:
        # Orthogonal rotations preserve full geometry while changing the
        # coordinate basis seen by the shared head.
        A = rng.normal(size=(768, 768)).astype(np.float32)
        Q, _ = np.linalg.qr(A)
        return idx, Q
    P = rng.normal(size=(768, proj_dim)).astype(np.float32) / np.sqrt(proj_dim)
    return idx, P


def descriptor(q, idx, P):
    z = q[:, idx, :] @ P
    z = z / (np.linalg.norm(z, axis=-1, keepdims=True) + 1e-6)
    mean = z.mean(axis=1)
    std = z.std(axis=1)
    sim = z @ z.swapaxes(-1, -2)
    tri = np.triu_indices(z.shape[1], k=1)
    return np.concatenate([mean, std, sim[:, tri[0], tri[1]]], axis=1)


def make_batch(rows, rng, n_views, tokens, proj_dim):
    """Sample one projection per sample per view; returns (N*V, feat_dim)."""
    outs = []
    for view in range(n_views):
        feats = []
        for r in rows:
            idx, P = sample_projection(rng, tokens, proj_dim)
            for q in (r["qc"], r["qa"]):
                feats.append(descriptor(q[None], idx, P)[0])
        outs.append(np.stack(feats))
    return np.stack(outs, axis=1)  # (N*2, V, feat)


def fit_edges_flat(F, nbins=NBINS, lo=0.005, hi=0.995):
    flat = F.reshape(-1, F.shape[-1])
    return np.quantile(flat, np.linspace(lo, hi, nbins), axis=0).astype(np.float32)


def quantize(F, edges):
    out = np.empty(F.shape, dtype=np.float32)
    bins = len(edges)
    for j in range(F.shape[-1]):
        e = edges[:, j]
        out[:, :, j] = np.searchsorted(e, F[:, :, j], side="left").astype(np.float32) / bins
    return out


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


def score_pair(qc, qa, head, scaler, edges, rng, views, tokens, proj_dim):
    scores = []
    for view in range(views):
        idx, P = sample_projection(rng, tokens, proj_dim)
        f = np.concatenate([descriptor(qc[None], idx, P), descriptor(qa[None], idx, P)], axis=0)
        qv = quantize(f[:, None, :], edges)[:, 0, :]
        z = scaler.transform(qv)
        scores.append(head.decision_function(z))
    return np.median(np.stack(scores, axis=1), axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-tokens", default="pipbench/results/q_tokens_pgd_train260")
    ap.add_argument("--test-tokens", default="pipbench/results/q_tokens_pgd_val100")
    ap.add_argument("--out", default="pipbench/results/qicd_v3_random_projection")
    ap.add_argument("--train-views", type=int, default=8)
    ap.add_argument("--eval-views", type=int, default=8)
    ap.add_argument("--tokens", type=int, default=TOKENS)
    ap.add_argument("--proj-dim", type=int, default=DIM)
    ap.add_argument("--nbins", type=int, default=NBINS)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tr = load_pairs(a.train_tokens)
    te = load_pairs(a.test_tokens)

    rng = np.random.default_rng(a.seed)
    Ftr = make_batch(tr, rng, a.train_views, a.tokens, a.proj_dim)
    edges = fit_edges_flat(Ftr, a.nbins)
    Qtr = quantize(Ftr, edges).reshape(-1, Ftr.shape[-1])
    ytr = np.tile([0, 1], len(tr) * a.train_views)

    scaler = StandardScaler().fit(Qtr)
    head = SGDClassifier(loss="log_loss", alpha=1e-5, max_iter=1, tol=None,
                         learning_rate="optimal", random_state=a.seed)
    X = scaler.transform(Qtr)
    for ep in range(a.epochs):
        head.partial_fit(X, ytr, classes=np.array([0, 1]))
        if (ep + 1) % 5 == 0:
            print(f"epoch {ep+1}/{a.epochs}", flush=True)

    rng_te = np.random.default_rng(a.seed + 1)
    S = []
    for r in te:
        s = score_pair(r["qc"], r["qa"], head, scaler, edges, rng_te,
                       a.eval_views, a.tokens, a.proj_dim)
        S.extend(s)
    yte = np.tile([0, 1], len(te))
    result = metrics(yte, np.asarray(S))
    payload = {
        "args": vars(a),
        "headline": result,
        "mechanism": "on-the-fly random token subset + random projection; shared projection-invariant head; median aggregation",
    }
    json.dump(payload, open(out / "qicd_v3r_eval.json", "w"), indent=2)
    np.savez_compressed(
        out / "qicd_v3r_head.npz",
        edges=edges,
        mean=scaler.mean_,
        scale=scaler.scale_,
        coef=head.coef_[0],
        intercept=head.intercept_[0],
        config=np.array([a.tokens, a.proj_dim, a.eval_views], dtype=np.int64),
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
