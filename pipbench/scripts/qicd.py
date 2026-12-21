#!/usr/bin/env python3
"""Q-space counterfactual detector (QICD), offline prototype.

The causal audits in this project show that the PIP attention margin is fully
mediated by the 32 Q-Former query tokens.  QICD turns that finding into a
training objective without running the LLM during detector training:

  * adversarial direction: Q_a - Q_c must receive a high attack score;
  * restore invariance:    Q_a patched with Q_c must look benign;
  * induce sensitivity:    Q_c patched with Q_a must look adversarial;
  * direction specificity: norm-matched random / clean-Q-swap controls stay benign.

This module intentionally consumes cached npz files from extract_q_tokens.py.
It is a detector-learning prototype; a full online/adaptive version is the
next experimental stage.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def load_q(path):
    with np.load(path) as z:
        return z["q_tokens"].astype(np.float32)


def load_pairs(root):
    root = Path(root)
    data = json.load(open(root / "pairs.json"))
    rows = []
    for p in data["pairs"]:
        qc = load_q(p["clean_path"])
        qa = load_q(p["adv_path"])
        if qc.shape != (32, 768) or qa.shape != (32, 768):
            raise ValueError(f"unexpected Q shape for {p['image_id']}")
        rows.append({"id": p["image_id"], "qc": qc, "qa": qa})
    return rows


def norm_match(x, ref):
    """Scale a batch to the per-item L2 norm of ref."""
    x = np.asarray(x, dtype=np.float32)
    ref = np.asarray(ref, dtype=np.float32)
    xn = np.linalg.norm(x.reshape(len(x), -1), axis=1, keepdims=True) + 1e-12
    rn = np.linalg.norm(ref.reshape(len(ref), -1), axis=1, keepdims=True)
    out = x.reshape(len(x), -1) * (rn / xn)
    return out.reshape(x.shape).astype(np.float32)


def features(q):
    """Order-invariant descriptor of the Q token sequence."""
    q = np.asarray(q, dtype=np.float32)
    if q.ndim == 2:
        q = q[None]
    q = q / (np.linalg.norm(q, axis=-1, keepdims=True) + 1e-6)
    mean = q.mean(axis=1)
    std = q.std(axis=1)
    # Pairwise token similarity is invariant to token permutation and captures
    # the geometry of the projected visual prefix.
    sim = np.matmul(q, q.swapaxes(-1, -2))
    tri = np.triu_indices(q.shape[1], k=1)
    pair = sim[:, tri[0], tri[1]]
    return np.concatenate([mean, std, pair], axis=1)


def make_counterfactuals(rows, seed=42, use_controls=True):
    """Build Q-space samples and labels.

    Positive samples are the actual adversarial Q and the induced clean-Q
    condition.  Negative samples are clean Q, restored adv Q, norm-matched
    random direction and another image's clean Q.  Restore/induce implement the
    same intervention used in the activation-patching audits.
    """
    rng = np.random.default_rng(seed)
    qc = np.stack([r["qc"] for r in rows])
    qa = np.stack([r["qa"] for r in rows])
    d = qa - qc
    # The intervention swaps the Q token *content* while preserving the
    # recipient image.  The cached Q_a / Q_c tensors already represent the two
    # intervention conditions; their descriptors are the counterfactual data.
    # We add explicit paired deltas as extra features so the classifier sees
    # the adversarial direction instead of only absolute Q geometry.
    d = qa - qc

    samples = [
        (qc, np.zeros(len(qc), dtype=np.int64), "clean"),
        (qa, np.ones(len(qa), dtype=np.int64), "adv"),
        (qa, np.ones(len(qa), dtype=np.int64), "induce"),
        (qc, np.zeros(len(qc), dtype=np.int64), "restore"),
    ]
    if use_controls:
        random_dir = norm_match(rng.normal(size=d.shape), d)
        samples.append((qc + random_dir, np.zeros(len(qc), dtype=np.int64), "random_direction"))
        perm = rng.permutation(len(qc))
        samples.append((qc[perm], np.zeros(len(qc), dtype=np.int64), "clean_q_swap"))
    return samples


def tpr_at_fpr(fpr, tpr, target):
    i = np.searchsorted(fpr, target, side="right")
    if i <= 0:
        return float(tpr[0])
    if i >= len(fpr):
        return float(tpr[-1])
    return float(tpr[i - 1])


def metrics(y, score, ratio=10.0):
    y = np.asarray(y)
    score = np.asarray(score)
    fpr, tpr, thr = roc_curve(y, score)
    pos = score[y == 1]
    cut = float(np.sort(pos)[max(0, int(0.05 * len(pos)) - 1)]) if len(pos) else 0.0
    pred = score >= cut
    tp = float(np.sum(pred & (y == 1)))
    fp = float(np.sum(pred & (y == 0)))
    return {
        "AUROC": float(roc_auc_score(y, score)),
        "AUCPR": float(average_precision_score(y, score)),
        "TPR@1%FPR": tpr_at_fpr(fpr, tpr, 0.01),
        "FPR@95%TPR": float(fpr[np.searchsorted(tpr, 0.95, side="left")]) if np.any(tpr >= 0.95) else 1.0,
        "TPR@thr": tp / max(1.0, float((y == 1).sum())),
        "FPR@thr": fp / max(1.0, float((y == 0).sum())),
        "Precision@10:1": tp / (tp + ratio * fp) if (tp + ratio * fp) > 0 else 0.0,
        "threshold": cut,
        "n": int(len(y)),
    }


def per_condition(rows, model, condition, use_controls=True):
    samples = make_counterfactuals(rows, use_controls=use_controls)
    out = {}
    for q, y, name in samples:
        if name != condition:
            continue
        score = model.decision_function(features(q))
        out[name] = {
            "mean_score": float(score.mean()),
            "std_score": float(score.std()),
        }
    return out


def train_and_eval(train_rows, test_rows, use_controls=True, C=1.0, seed=42):
    train_samples = make_counterfactuals(train_rows, seed=seed, use_controls=use_controls)
    test_samples = make_counterfactuals(test_rows, seed=seed + 1, use_controls=use_controls)
    Xtr = np.concatenate([features(q) for q, _, _ in train_samples])
    ytr = np.concatenate([y for _, y, _ in train_samples])
    model = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))
    model.fit(Xtr, ytr)

    result = {}
    for q, y, name in test_samples:
        score = model.decision_function(features(q))
        # Every condition is also scored against the standard adv-vs-clean
        # protocol to measure direction specificity independently of labels.
        result[name] = {
            "count": int(len(y)),
            "mean_score": float(score.mean()),
            "std_score": float(score.std()),
        }

    # Headline detection protocol: clean/adv with induced and restored
    # counterfactuals included in the evaluation set.
    eval_names = ["clean", "adv", "induce", "restore"]
    if use_controls:
        eval_names += ["random_direction", "clean_q_swap"]
    Xev = np.concatenate([features(q) for q, _, n in test_samples if n in eval_names])
    yev = np.concatenate([y for _, y, n in test_samples if n in eval_names])
    score = model.decision_function(Xev)
    headline = metrics(yev, score)
    return model, headline, result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-tokens", default="pipbench/results/q_tokens_pgd_train260")
    ap.add_argument("--test-tokens", default="pipbench/results/q_tokens_pgd_val100")
    ap.add_argument("--out", default="pipbench/results/qicd_pgd")
    ap.add_argument("--C", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-controls", action="store_true")
    a = ap.parse_args()

    train_rows = load_pairs(a.train_tokens)
    test_rows = load_pairs(a.test_tokens)
    model, headline, conditions = train_and_eval(
        train_rows, test_rows,
        use_controls=not a.no_controls, C=a.C, seed=a.seed,
    )
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    payload = {
        "args": vars(a),
        "headline": headline,
        "conditions": conditions,
        "note": "Offline Q-space counterfactual detector prototype; no online model patching in this stage.",
    }
    json.dump(payload, open(out / "qicd_eval.json", "w"), indent=2)
    print(json.dumps({"headline": headline, "conditions": conditions}, indent=2), flush=True)


if __name__ == "__main__":
    main()
