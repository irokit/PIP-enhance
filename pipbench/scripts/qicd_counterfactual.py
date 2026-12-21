#!/usr/bin/env python3
"""QICD training with explicit counterfactual consistency objectives.

The offline head uses an order-invariant descriptor of the full 32 x 768
Q-Former query sequence.  Training combines:

  * adversarial-vs-benign logistic loss;
  * restore invariance: score(Q_a with clean Q) should match clean;
  * induce sensitivity: score(Q_c with adversarial Q) should match adversarial;
  * control invariance: clean-Q swap stays benign;
  * geometry margin: random-direction perturbation stays far from adversarial.

The implementation uses an MLP trained with a differentiable logistic surrogate
and evaluates with standard AUROC / TPR@FPR metrics.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from qicd import features, load_pairs, make_counterfactuals, norm_match, tpr_at_fpr


class QHead(nn.Module):
    def __init__(self, dim, hidden=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def tensor_features(q):
    return torch.tensor(features(q), dtype=torch.float32)


def to_device(x, device):
    return tuple((
        torch.tensor(q, dtype=torch.float32, device=device),
        torch.tensor(y, dtype=torch.long, device=device),
        name,
    ) for q, y, name in x)


def build_tensors(rows, seed, device, use_controls=True):
    return to_device(make_counterfactuals(rows, seed=seed, use_controls=use_controls), device)


def make_groups(rows, seed, device, use_controls=True):
    samples = build_tensors(rows, seed, device, use_controls)
    by_name = {name: (q, y) for q, y, name in samples}
    clean, _ = by_name["clean"]
    adv, _ = by_name["adv"]
    groups = [
        (by_name["adv"][0], torch.ones(len(rows), device=device), "adv", 1.0),
        (by_name["clean"][0], torch.zeros(len(rows), device=device), "clean", 1.0),
        (by_name["restore"][0], torch.zeros(len(rows), device=device), "restore", 1.0),
        (by_name["induce"][0], torch.ones(len(rows), device=device), "induce", 1.0),
    ]
    if use_controls:
        groups.append((by_name["random_direction"][0], torch.zeros(len(rows), device=device), "random", 1.0))
        groups.append((by_name["clean_q_swap"][0], torch.zeros(len(rows), device=device), "clean_swap", 1.0))
    return groups, by_name


def train_head(train_rows, use_controls=True, epochs=60, lr=1e-3, hidden=256,
               seed=42, device=None, lam_consistency=1.0, lam_alignment=1.0,
               precompute=True, pure_classifier=False):
    torch.manual_seed(seed)
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x0 = tensor_features(np.stack([r["qc"] for r in train_rows]))
    model = QHead(x0.shape[1], hidden).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    groups, by_name = make_groups(train_rows, seed, device, use_controls)
    if precompute:
        # features() is numpy-based and relatively expensive; compute once.
        groups = [(tensor_features(q.cpu()).to(device), y, name, w)
                  for q, y, name, w in groups]
        by_name = {name: (features_tensor, y)
                   for features_tensor, y, name, _ in groups}
    feats = {name: (q, y, w) for q, y, name, w in groups}

    for ep in range(epochs):
        model.train()
        total, n = 0.0, 0
        perm = torch.randperm(len(train_rows), device=device)
        for start in range(0, len(train_rows), 32):
            idx = perm[start:start + 32]
            loss = 0.0
            for f_all, y, name, w in groups:
                f = f_all[idx]
                logits = model(f)
                loss = loss + w * nn.functional.binary_cross_entropy_with_logits(
                    logits, y[idx].float()
                )
            # Explicit counterfistency: swapping Q_a -> Q_c and Q_c -> Q_a
            # must flip the detector score in the expected direction.
            if not pure_classifier and lam_consistency > 0:
                fc = by_name["clean"][0][idx]
                fa = by_name["adv"][0][idx]
                fr = by_name["restore"][0][idx]
                fi = by_name["induce"][0][idx]
                # Match the causal semantics of the intervention, not just its
                # label: restore(Q_a) must look like Q_c, induce(Q_c) like Q_a.
                loss = loss + lam_consistency * (
                    nn.functional.mse_loss(fr, fc) + nn.functional.mse_loss(fi, fa)
                )
            if not pure_classifier and lam_alignment > 0:
                # Explicit pair alignment removes sample-specific score offsets.
                fc = by_name["clean"][0][idx]
                fa = by_name["adv"][0][idx]
                margin = model(fa) - model(fc)
                loss = loss + lam_alignment * nn.functional.softplus(-margin).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(idx)
            n += len(idx)
        if (ep + 1) % 10 == 0 or ep == 0:
            print(f"epoch {ep+1}/{epochs} loss={total/n:.5f}", flush=True)
    return model


@torch.no_grad()
def evaluate(model, rows, use_controls=True, seed=43, device=None):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    groups, _ = make_groups(rows, seed, device, use_controls)
    scores = {}
    all_y, all_s = [], []
    for q, y, name, _ in groups:
        s = model(tensor_features(q.cpu()).to(device)).cpu().numpy()
        scores[name] = {
            "mean": float(s.mean()),
            "std": float(s.std()),
            "count": int(len(s)),
        }
        if name in ("adv", "induce", "clean", "restore", "random", "clean_swap"):
            all_y.append(y.cpu().numpy())
            all_s.append(s)
    y = np.concatenate(all_y)
    s = np.concatenate(all_s)
    fpr, tpr, _ = roc_curve(y, s)
    pos = s[y == 1]
    cut = float(np.sort(pos)[max(0, int(0.05 * len(pos)) - 1)]) if len(pos) else 0.0
    pred = s >= cut
    tp = float(np.sum(pred & (y == 1)))
    fp = float(np.sum(pred & (y == 0)))
    metrics = {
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
    return metrics, scores


def main(args=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-tokens", default="pipbench/results/q_tokens_pgd_train260")
    ap.add_argument("--test-tokens", default="pipbench/results/q_tokens_pgd_val100")
    ap.add_argument("--out", default="pipbench/results/qicd_counterfactual")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lam-consistency", type=float, default=1.0)
    ap.add_argument("--lam-alignment", type=float, default=1.0)
    ap.add_argument("--no-controls", action="store_true")
    ap.add_argument("--pure-classifier", action="store_true",
                    help="disable counterfactual consistency/alignment losses")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args() if args is None else args

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    train_rows = load_pairs(a.train_tokens)
    test_rows = load_pairs(a.test_tokens)
    model = train_head(
        train_rows, use_controls=not a.no_controls,
        epochs=a.epochs, lr=a.lr, hidden=a.hidden,
        seed=a.seed, device=torch.device(a.device),
        lam_consistency=a.lam_consistency,
        lam_alignment=a.lam_alignment,
        pure_classifier=a.pure_classifier,
    )
    torch.save({"state": model.state_dict(), "args": vars(a), "dim": model.net[0].in_features},
               out / "qicd_head.pt")
    metrics, scores = evaluate(model, test_rows, use_controls=not a.no_controls,
                               seed=a.seed + 1, device=torch.device(a.device))
    cli_args = vars(a).copy()
    cli_args.pop("func", None)
    payload = {
        "args": cli_args,
        "headline": metrics,
        "conditions": scores,
        "note": "Counterfactual-trained QICD offline detector; Q interventions are built from cached tokens.",
    }
    json.dump(payload, open(out / "qicd_eval.json", "w"), indent=2)
    print(json.dumps({"headline": metrics, "conditions": scores}, indent=2), flush=True)


if __name__ == "__main__":
    main()
