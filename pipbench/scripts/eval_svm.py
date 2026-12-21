#!/usr/bin/env python3
"""Train/evaluate SVM detectors from cached features using a single CLI."""
import argparse
from pathlib import Path
import numpy as np
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from .common import BLOCKS, load_feature_store, load_splits, stack_pairs, metrics, threshold_for_tpr, write_json

METHODS = {
    "PIP_attention": ("pip_attention",),
    "Visual_hidden": ("visual_hidden",),
    "Last_token_hidden": ("last_token_hidden",),
    "All_fusion": BLOCKS,
}


def fit(X, y, C=10.0, pca=256):
    clf = make_pipeline(
        StandardScaler(),
        PCA(n_components=min(pca, X.shape[0] - 1, X.shape[1]), random_state=42),
        LinearSVC(C=C, dual=False, max_iter=5000),
    )
    return clf.fit(X, y)


def main(args=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-features", default="pip/prelim/data_5000/features/pgd")
    ap.add_argument("--train-meta", default="pip/prelim/data_5000/feature_meta.json")
    ap.add_argument("--test-features", nargs="+", default=[
        "pgd=pip/prelim/data_5000/features/pgd:pip/prelim/data_5000/feature_meta.json",
        "cw=pip/prelim/data_cross_attack_5000/features/cw:pip/prelim/data_cross_attack_5000/feature_meta.json",
        "autoattack=pip/prelim/data_new_attacks_5000/features/autoattack:pip/prelim/data_new_attacks_5000/feature_meta.json",
        "uap=pip/prelim/data_new_attacks_5000/features/uap:pip/prelim/data_new_attacks_5000/feature_meta.json",
    ])
    ap.add_argument("--methods", nargs="+", default=list(METHODS))
    ap.add_argument("--C", type=float, default=10.0)
    ap.add_argument("--pca-dims", type=int, default=256)
    ap.add_argument("--target-tpr", type=float, default=0.95)
    ap.add_argument("--out", default="pipbench/results/eval_svm.json")
    if args is None:
        a = ap.parse_args()
    elif isinstance(args, argparse.Namespace):
        defaults = vars(ap.parse_args([]))
        a = argparse.Namespace(**{**defaults, **vars(args)})
        a.__dict__.pop("func", None)
    else:
        a = ap.parse_args(args)

    train = load_feature_store(a.train_features)
    tr_ids = load_splits(a.train_meta, split="train")
    va_ids = load_splits(a.train_meta, split="val")
    tr_ids = [i for i in tr_ids if (i, 0) in train and (i, 1) in train]
    va_ids = [i for i in va_ids if (i, 0) in train and (i, 1) in train]
    ytr = np.tile([0, 1], len(tr_ids))
    yva = np.tile([0, 1], len(va_ids))
    print(f"train={len(tr_ids)} val={len(va_ids)}")

    tests = {}
    for spec in a.test_features:
        name, rest = spec.split("=", 1)
        feat_dir, meta = rest.rsplit(":", 1)
        store = load_feature_store(feat_dir)
        ids = load_splits(meta, attack=name if name in {"cw", "pgd", "autoattack", "uap"} else None, split="test")
        ids = [i for i in ids if (i, 0) in store and (i, 1) in store]
        tests[name] = (store, ids)

    rows = []
    for method in a.methods:
        blocks = METHODS[method]
        clf = fit(stack_pairs(train, tr_ids, blocks), ytr, a.C, a.pca_dims)
        sva = clf.decision_function(stack_pairs(train, va_ids, blocks))
        thr = threshold_for_tpr(sva, yva, a.target_tpr)
        for attack, (store, ids) in tests.items():
            X = stack_pairs(store, ids, blocks)
            y = np.tile([0, 1], len(ids))
            s = clf.decision_function(X)
            m = metrics(y, s, thr)
            rows.append({"method": method, "attack": attack, **m})
            print(f"{method:18s} -> {attack:10s} AUROC={m['AUROC']:.4f} TPR@1%FPR={m['TPR@1%FPR']:.3f}")
    write_json({"config": {k: v for k, v in vars(a).items() if k != "func"}, "results": rows}, a.out)
    return rows


if __name__ == "__main__":
    main()
