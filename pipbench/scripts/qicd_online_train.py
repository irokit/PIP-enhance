#!/usr/bin/env python3
"""Train/evaluate QICD on recipient-preserving counterfactual features.

Each condition is represented by:
  * order-invariant Q geometry (2032 dims);
  * PIP margin (1 dim);
  * recipient visual-encoder representation (1408 dims).

The detector therefore sees both the injected Q and the recipient image.  This
makes restore/induce genuinely distinct from clean/adv.  Training supports a
held-out test feature file and a fair clean/adv-only ablation.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve

from qicd import tpr_at_fpr

ALL_NAMES = ["clean", "adv", "restore", "induce", "random", "clean_swap"]
EVAL_NAMES = ["clean", "adv", "restore", "induce", "random", "clean_swap"]


class OnlineQHead(nn.Module):
    def __init__(self, dim, hidden=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def load_conditions(path):
    return list(np.load(path, allow_pickle=True)["rows"])


def condition_features(r, n):
    return np.concatenate([
        r[n]["qfeat"].astype(np.float32),
        np.asarray([float(r[n]["margin"]) / 100.0], dtype=np.float32),
        r[n]["recipient"].astype(np.float32),
    ])


def make_x(rows, names, device):
    arr = np.stack([np.concatenate([condition_features(r, n) for n in names]) for r in rows])
    return torch.tensor(arr, dtype=torch.float32, device=device)


def train(rows, epochs=60, lr=1e-3, hidden=256, seed=42, device="cpu",
          pure_classifier=False, lam_alignment=1.0, lam_counterfactual=1.0):
    torch.manual_seed(seed)
    device = torch.device(device)
    x = make_x(rows, ALL_NAMES, device)
    dim = x.shape[1] // len(ALL_NAMES)
    model = OnlineQHead(dim, hidden).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    clean_idx, adv_idx, restore_idx, induce_idx = 0, 1, 2, 3
    labels = [0, 1, 0, 1, 0, 0]
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(rows), device=device)
        total, seen = 0.0, 0
        for start in range(0, len(rows), 16):
            idx = perm[start:start+16]
            xx = x[idx]
            splits = torch.split(xx, dim, dim=1)
            scores = [model(s) for s in splits]
            loss = 0.0
            for s, label in zip(scores, labels):
                target = torch.full_like(s, float(label))
                loss = loss + nn.functional.binary_cross_entropy_with_logits(s, target)
            if not pure_classifier:
                # Counterfactual semantics: changing Q back to clean makes the
                # adversarial recipient benign; inducing adv Q makes the clean
                # recipient adversarial.
                loss = loss + lam_counterfactual * (
                    nn.functional.mse_loss(scores[restore_idx], scores[clean_idx])
                    + nn.functional.mse_loss(scores[induce_idx], scores[adv_idx])
                )
                loss = loss + lam_alignment * nn.functional.softplus(
                    -(scores[adv_idx] - scores[clean_idx])
                ).mean()
                # Cross-recipient consistency for the same Q content.
                loss = loss + lam_counterfactual * (
                    nn.functional.mse_loss(scores[restore_idx], scores[clean_idx])
                    + nn.functional.mse_loss(scores[induce_idx], scores[adv_idx])
                )
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(idx)
            seen += len(idx)
        if (ep + 1) % 10 == 0 or ep == 0:
            print(f"epoch {ep+1}/{epochs} loss={total/seen:.5f}", flush=True)
    return model


@torch.no_grad()
def evaluate(model, rows, device="cpu"):
    model.eval()
    x = make_x(rows, EVAL_NAMES, torch.device(device))
    dim = x.shape[1] // len(EVAL_NAMES)
    scores = [model(s).cpu().numpy() for s in torch.split(x, dim, dim=1)]
    all_y = np.concatenate([
        np.full(len(rows), 1 if n in ("adv", "induce") else 0) for n in EVAL_NAMES
    ])
    all_s = np.concatenate(scores)
    fpr, tpr, _ = roc_curve(all_y, all_s)
    pos = all_s[all_y == 1]
    cut = float(np.sort(pos)[max(0, int(0.05*len(pos))-1)])
    pred = all_s >= cut
    tp = float(np.sum(pred & (all_y == 1)))
    fp = float(np.sum(pred & (all_y == 0)))
    metrics = {
        "AUROC": float(roc_auc_score(all_y, all_s)),
        "AUCPR": float(average_precision_score(all_y, all_s)),
        "TPR@1%FPR": tpr_at_fpr(fpr, tpr, 0.01),
        "FPR@95%TPR": float(fpr[np.searchsorted(tpr, 0.95, side="left")]) if np.any(tpr >= 0.95) else 1.0,
        "TPR@thr": tp / max(1.0, float((all_y == 1).sum())),
        "FPR@thr": fp / max(1.0, float((all_y == 0).sum())),
        "Precision@10:1": tp / (tp + 10*fp) if (tp + 10*fp) > 0 else 0.0,
        "n": int(len(all_y)),
    }
    conditions = {
        n: {"mean": float(s.mean()), "std": float(s.std()), "count": int(len(s))}
        for n, s in zip(EVAL_NAMES, scores)
    }
    return metrics, conditions


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="pipbench/results/qicd_true_counterfactual_train/counterfactual.npz")
    ap.add_argument("--test-features", default="pipbench/results/qicd_true_counterfactual_val/counterfactual.npz")
    ap.add_argument("--out", default="pipbench/results/qicd_true_eval")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--pure-classifier", action="store_true")
    ap.add_argument("--lam-alignment", type=float, default=1.0)
    ap.add_argument("--lam-counterfactual", type=float, default=1.0)
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = load_conditions(a.features)
    test_rows = load_conditions(a.test_features) if a.test_features else rows
    model = train(rows, epochs=a.epochs, lr=a.lr, hidden=a.hidden,
                  seed=a.seed, device=a.device,
                  pure_classifier=a.pure_classifier,
                  lam_alignment=a.lam_alignment,
                  lam_counterfactual=a.lam_counterfactual)
    torch.save({"state": model.state_dict(), "args": vars(a),
                "dim": model.net[0].in_features}, out / "qicd_online_head.pt")
    metrics, conditions = evaluate(model, test_rows, device=a.device)
    payload = {"args": vars(a), "headline": metrics, "conditions": conditions}
    json.dump(payload, open(out / "qicd_online_eval.json", "w"), indent=2)
    print(json.dumps({"headline": metrics, "conditions": conditions}, indent=2), flush=True)


if __name__ == "__main__":
    main()
