#!/usr/bin/env python3
"""Train/evaluate Flan-T5-XL专用 detectors from cached features."""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

BLOCKS = [
    "flan_cross_attention",
    "flan_visual_hidden",
    "flan_q_proj_last",
    "flan_vision_encoder_hidden",
]


def load(feat_root, ids, block):
    X = []
    for iid in ids:
        for lab in ["clean", "adv"]:
            p = feat_root / f"{iid}_{lab}.npz"
            X.append(np.load(p)[block].reshape(-1).astype(np.float32))
    return np.stack(X)


def threshold95(s, y):
    pos = s[y == 1]
    return float(np.sort(pos)[max(0, int(0.05 * len(pos)) - 1)])


def best_f1(s, y, ratio):
    order = np.argsort(s); ys = y[order]
    npos = int((y == 1).sum()); nneg = len(y) - npos
    tp, fp = npos, nneg
    best = (-1, None)
    thresholds = [float(s[order[0]]) - 1e-6] + [float(s[order[k]]) for k in range(len(order))]
    for k, thr in enumerate(thresholds):
        if k:
            if ys[k-1] == 1: tp -= 1
            else: fp -= 1
        tpr = tp / npos; fpr = fp / nneg
        p = tpr / (tpr + ratio * fpr) if (tpr + ratio * fpr) > 0 else 0
        f1 = 2 * p * tpr / (p + tpr) if (p + tpr) > 0 else 0
        if f1 > best[0]: best = (f1, thr)
    return best[1]


def score(s, y, thr, ratio):
    pred = s >= thr
    tpr, fpr = pred[y == 1].mean(), pred[y == 0].mean()
    p = tpr / (tpr + ratio * fpr) if (tpr + ratio * fpr) > 0 else 0
    f1 = 2 * p * tpr / (p + tpr) if (p + tpr) > 0 else 0
    return {
        "AUROC": round(float(roc_auc_score(y, s)), 4),
        "AUCPR": round(float(average_precision_score(y, s)), 4),
        "TPR": round(float(tpr), 4), "FPR": round(float(fpr), 4),
        "precision_ratio": round(float(p), 4), "F1_ratio": round(float(f1), 4),
    }


def load_pairs(feat_root, meta, block, limit=None):
    pairs = [(m["image_id"], m["split"]) for m in json.load(open(meta))]
    if limit: pairs = pairs[:limit]
    X, ids = [], []
    for iid, split in pairs:
        cp, ap = feat_root / f"{iid}_clean.npz", feat_root / f"{iid}_adv.npz"
        if cp.exists() and ap.exists():
            X.append(np.load(cp)[block].reshape(-1).astype(np.float32))
            X.append(np.load(ap)[block].reshape(-1).astype(np.float32))
            ids.append(iid)
    return np.stack(X), ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feature-dir", default="pipbench/results/flan_t5_xl_features")
    ap.add_argument("--out-dir", default="pipbench/results/flan_t5_xl_features/detectors")
    ap.add_argument("--pca", type=int, default=64)
    ap.add_argument("--threshold", choices=["tpr95", "f1opt"], default="tpr95")
    ap.add_argument("--ratio", type=float, default=10.0)
    ap.add_argument("--train-feature-dirs", nargs="*", default=None,
                    help="Extra feature dirs as name=path pairs; their train-split ids are added to training")
    ap.add_argument("--test-feature-dirs", nargs="*", default=None,
                    help="Extra feature dirs as name=path pairs for cross-attack testing")
    a = ap.parse_args()

    root = Path(a.feature_dir)
    meta = json.load(open(root / "feature_meta.json"))
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    extra = []
    for spec in a.train_feature_dirs or []:
        name, path = spec.split("=", 1)
        extra.append((name, Path(path)))
    test_dirs = []
    for spec in a.test_feature_dirs or []:
        name, path = spec.split("=", 1)
        test_dirs.append((name, Path(path)))

    def train_pairs(feat_dir, meta_path):
        all_X, ids = load_pairs(feat_dir, meta_path, block)
        splits = [m["split"] for m in json.load(open(meta_path))]
        keep = [i for i, sp in enumerate(splits) if sp == "train"]
        return all_X[[2*i+j for i in keep for j in (0, 1)]], len(keep)

    def test_pairs(feat_dir, meta_path):
        all_X, ids = load_pairs(feat_dir, meta_path, block)
        splits = [m["split"] for m in json.load(open(meta_path))]
        keep = [i for i, sp in enumerate(splits) if sp == "test"]
        return all_X[[2*i+j for i in keep for j in (0, 1)]], len(keep)

    summary = {}
    for block in BLOCKS:
        Xtr, ntr = train_pairs(root / "features", root / "feature_meta.json")
        for _name, feat_dir in extra:
            Xe, ne = train_pairs(feat_dir / "features", feat_dir / "feature_meta.json")
            if ne:
                Xtr = np.vstack([Xtr, Xe]); ntr += ne
        ytr = np.tile([0, 1], ntr)
        pipe = make_pipeline(
            StandardScaler(),
            PCA(n_components=min(a.pca, Xtr.shape[0] - 1, Xtr.shape[1]), random_state=42),
            LinearSVC(C=10, dual=False, max_iter=5000),
        ).fit(Xtr, ytr)
        with open(out / f"{block}.pkl", "wb") as f:
            pickle.dump(pipe, f)

        # Calibrate on the original Flan train split as a proxy calibration split.
        Xcal, ncal = train_pairs(root / "features", root / "feature_meta.json")
        scal = pipe.decision_function(Xcal)
        thr = threshold95(scal, np.tile([0, 1], ncal)) if a.threshold == "tpr95" else best_f1(scal, np.tile([0, 1], ncal), a.ratio)
        item = {"train_shape": Xtr.shape, "threshold": a.threshold, "tests": {}}
        Xte, nte = test_pairs(root / "features", root / "feature_meta.json")
        item["tests"]["main"] = score(pipe.decision_function(Xte), np.tile([0, 1], nte), thr, a.ratio)
        for name, feat_dir in test_dirs:
            Xe, ne = test_pairs(feat_dir / "features", feat_dir / "feature_meta.json")
            if ne:
                item["tests"][name] = score(pipe.decision_function(Xe), np.tile([0, 1], ne), thr, a.ratio)
        summary[block] = item
        print(block, json.dumps(item, ensure_ascii=False), flush=True)

    json.dump(summary, open(out / "summary.json", "w"), indent=2)


if __name__ == "__main__":
    main()
