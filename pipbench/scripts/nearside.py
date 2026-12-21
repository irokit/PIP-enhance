#!/usr/bin/env python3
"""NEARSIDE-style single attacking-direction baseline detector.

Given paired clean/adv feature vectors from a *training* attack, fit one
direction d = mean(h_adv - h_clean) / ||...|| and classify samples by their
projection onto d (or cosine similarity). This is a transparent nearest-
direction baseline for comparing against SVM detectors.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve
from .common import BLOCKS, load_feature_store, load_splits, stack_pairs, tpr_at_fpr, fpr_at_tpr, threshold_for_tpr, write_json


def fit_direction(pairs_clean, pairs_adv, block):
    deltas = np.asarray(pairs_adv - pairs_clean, dtype=np.float64)
    d = deltas.mean(0)
    norm = np.linalg.norm(d)
    if norm < 1e-12:
        raise RuntimeError("degenerate attack direction")
    return (d / norm).astype(np.float32)


def direction_scores(store, ids, block, direction, center=None, scoring="projection"):
    if center is None:
        center = np.zeros_like(direction)
    scores = []
    for i in ids:
        for lab in (0, 1):
            x = store[(i, lab)][block].astype(np.float64) - center
            if scoring == "cosine":
                s = float(np.dot(x, direction) / (np.linalg.norm(x) * np.linalg.norm(direction) + 1e-12))
            elif scoring == "projection":
                s = float(np.dot(x, direction))
            else:
                raise ValueError(scoring)
            scores.append(s)
    return np.asarray(scores, dtype=np.float64)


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
    ap.add_argument("--block", default="last_token_hidden", choices=list(BLOCKS))
    ap.add_argument("--scoring", default="projection", choices=["projection", "cosine"])
    ap.add_argument("--center", action="store_true", help="subtract mean clean feature before scoring")
    ap.add_argument("--out", default="pipbench/results/nearside.json")
    a = ap.parse_args() if args is None else ap.parse_args(args)

    train = load_feature_store(a.train_features)
    tr = load_splits(a.train_meta, split="train")
    va = load_splits(a.train_meta, split="val")
    tr = [i for i in tr if (i, 0) in train and (i, 1) in train]
    va = [i for i in va if (i, 0) in train and (i, 1) in train]

    Xc = stack_pairs(train, tr, (a.block,))[0::2]
    Xa = stack_pairs(train, tr, (a.block,))[1::2]
    direction = fit_direction(Xc, Xa, a.block)
    center = Xc.mean(0) if a.center else None
    sva = direction_scores(train, va, a.block, direction, center, a.scoring)
    yva = np.tile([0, 1], len(va))
    thr = threshold_for_tpr(sva, yva, 0.95)

    rows = []
    dirs = {}
    for spec in a.test_features:
        name, rest = spec.split("=", 1)
        feat_dir, meta = rest.rsplit(":", 1)
        store = load_feature_store(feat_dir)
        ids = load_splits(meta, attack=name if name in {"pgd", "cw", "autoattack", "uap"} else None, split="test")
        ids = [i for i in ids if (i, 0) in store and (i, 1) in store]
        y = np.tile([0, 1], len(ids))
        s = direction_scores(store, ids, a.block, direction, center, a.scoring)
        fpr, tpr, _ = roc_curve(y, s)
        pred = s >= thr
        tp, fp = np.sum(pred & (y == 1)), np.sum(pred & (y == 0))
        rows.append({
            "attack": name, "AUROC": float(roc_auc_score(y, s)),
            "TPR@1%FPR": tpr_at_fpr(fpr, tpr, 0.01),
            "FPR@95%TPR": fpr_at_tpr(fpr, tpr, 0.95),
            "TPR@thr": float(tp / max(1, (y == 1).sum())),
            "FPR@thr": float(fp / max(1, (y == 0).sum())),
            "Precision@10:1": float(tp / (tp + 10 * fp)) if tp + 10 * fp > 0 else 0.0,
            "n_test": len(ids),
        })
        dirs[name] = {"direction_norm": float(np.linalg.norm(direction)), "n_train_pairs": len(tr)}
        print(f"NEARSIDE {a.block:18s} -> {name:10s} AUROC={rows[-1]['AUROC']:.4f}")
    config = {k: v for k, v in vars(a).items() if k != "func"}
    write_json({"config": config, "baseline": "nearside_single_direction", "results": rows, "diagnostics": dirs}, a.out)
    return rows


if __name__ == "__main__":
    main()
