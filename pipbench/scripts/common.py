#!/usr/bin/env python3
"""Shared helpers for pipbench scripts."""
import json
from pathlib import Path
import numpy as np

BLOCKS = ("pip_attention", "visual_hidden", "last_token_hidden")


def load_feature_store(root):
    root = Path(root)
    paths = sorted(root.glob("*.npz"))
    if not paths:
        paths = sorted(p for sub in sorted(root.iterdir()) if sub.is_dir() for p in sub.glob("*.npz"))
    store = {}
    for p in paths:
        image_id, label = p.stem.rsplit("_", 1)
        with np.load(p) as d:
            store[(image_id, int(label == "adv"))] = {b: d[b].reshape(-1).astype(np.float32) for b in BLOCKS}
    return store


def load_splits(meta_path, attack=None, split=None):
    meta = json.load(open(meta_path))
    if attack:
        meta = [m for m in meta if m.get("attack") == attack]
    ids = [m["image_id"] for m in meta if split is None or m.get("split") == split]
    return list(dict.fromkeys(ids))


def stack_pairs(store, ids, blocks):
    arrays = [np.stack([store[(i, lab)][b] for i in ids for lab in (0, 1)]) for b in blocks]
    return np.concatenate(arrays, axis=1)


def tpr_at_fpr(fpr, tpr, target):
    idx = np.searchsorted(fpr, target, side="right")
    if idx == 0:
        return float(tpr[0])
    if idx >= len(fpr):
        return float(tpr[-1])
    if fpr[idx] == target:
        return float(tpr[idx])
    w = (target - fpr[idx - 1]) / (fpr[idx] - fpr[idx - 1]) if fpr[idx] > fpr[idx - 1] else 0.0
    return float(tpr[idx - 1] + w * (tpr[idx] - tpr[idx - 1]))


def fpr_at_tpr(fpr, tpr, target):
    idx = np.searchsorted(tpr, target, side="left")
    if idx == 0:
        return float(fpr[0])
    if idx >= len(fpr):
        return float(fpr[-1])
    if tpr[idx] == target:
        return float(fpr[idx])
    w = (target - tpr[idx - 1]) / (tpr[idx] - tpr[idx - 1]) if tpr[idx] > tpr[idx - 1] else 0.0
    return float(fpr[idx - 1] + w * (fpr[idx] - fpr[idx - 1]))


def metrics(y, score, threshold=None, ratio=10.0):
    from sklearn.metrics import roc_auc_score, roc_curve, average_precision_score
    y = np.asarray(y)
    score = np.asarray(score)
    fpr, tpr, _ = roc_curve(y, score)
    out = {
        "AUROC": float(roc_auc_score(y, score)),
        "AUCPR": float(average_precision_score(y, score)),
        "TPR@1%FPR": tpr_at_fpr(fpr, tpr, 0.01),
        "FPR@95%TPR": fpr_at_tpr(fpr, tpr, 0.95),
        "n": int(len(y)),
    }
    if threshold is not None:
        pred = score >= threshold
        tp = float(np.sum(pred & (y == 1)))
        fp = float(np.sum(pred & (y == 0)))
        out.update({
            "TPR@thr": tp / max(1, (y == 1).sum()),
            "FPR@thr": fp / max(1, (y == 0).sum()),
            "Precision@ratio": tp / (tp + ratio * fp) if (tp + ratio * fp) > 0 else 0.0,
        })
    return out


def threshold_for_tpr(score, y, target=0.95):
    pos = np.asarray(score)[np.asarray(y) == 1]
    if len(pos) == 0:
        return 0.0
    k = min(len(pos) - 1, max(0, int((1 - target) * len(pos)) - 1))
    return float(np.sort(pos)[k])


def write_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    json.dump(obj, open(path, "w"), indent=2, ensure_ascii=False)
    print("wrote", path)
