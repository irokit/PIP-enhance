#!/usr/bin/env python3
"""Train/evaluate Flan-T5-XL专用 detectors from cached features."""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feature-dir", default="pipbench/results/flan_t5_xl_features")
    ap.add_argument("--out-dir", default="pipbench/results/flan_t5_xl_features/detectors")
    ap.add_argument("--pca", type=int, default=64)
    a = ap.parse_args()

    root = Path(a.feature_dir)
    meta = json.load(open(root / "feature_meta.json"))
    tr = [m["image_id"] for m in meta if m["split"] == "train"]
    te = [m["image_id"] for m in meta if m["split"] == "test"]
    ytr = np.tile([0, 1], len(tr))
    yte = np.tile([0, 1], len(te))
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    summary = {}
    for block in BLOCKS:
        Xtr = load(root / "features", tr, block)
        Xte = load(root / "features", te, block)
        pipe = make_pipeline(
            StandardScaler(),
            PCA(n_components=min(a.pca, Xtr.shape[0] - 1, Xtr.shape[1]), random_state=42),
            LinearSVC(C=10, dual=False, max_iter=5000),
        ).fit(Xtr, ytr)
        with open(out / f"{block}.pkl", "wb") as f:
            pickle.dump(pipe, f)
        steps = pipe.named_steps
        np.savez_compressed(
            out / f"{block}.npz",
            mean=steps["standardscaler"].mean_.astype(np.float32),
            scale=steps["standardscaler"].scale_.astype(np.float32),
            coef=steps["linearsvc"].coef_[0].astype(np.float32),
            intercept=steps["linearsvc"].intercept_.astype(np.float32),
            pca_components=steps["pca"].components_.astype(np.float32),
            pca_mean=steps["pca"].mean_.astype(np.float32),
        )
        auc = float(roc_auc_score(yte, pipe.decision_function(Xte)))
        summary[block] = {
            "train_shape": Xtr.shape,
            "test_shape": Xte.shape,
            "test_auroc": auc,
        }
        print(block, summary[block], flush=True)

    json.dump(summary, open(out / "summary.json", "w"), indent=2)


if __name__ == "__main__":
    main()
