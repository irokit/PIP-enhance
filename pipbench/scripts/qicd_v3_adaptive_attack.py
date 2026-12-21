#!/usr/bin/env python3
"""Adaptive attacks against the discrete QICD-v3 detector.

QICD-v3 consumes ordinalized, permutation-invariant Q-Former geometry only.
It has no PIP-attention input and no recipient-visual input, so a PIP-targeted
gradient cannot directly flow into it.  To test whether this actually improves
white-box robustness, this script supports:

  --target pip : detector-aware PGD against PIP attention margin
  --target v2  : detector-aware PGD against QICD-v3's score

For v2 the detector score is a hard ordinal-bin statistic.  Its true gradient
is zero almost everywhere, so the attack uses a straight-through estimator
(STE) through a smooth bin-softening surrogate.  This is a deliberately
stronger white-box adversary than attacking the hard score directly.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "pip"))
sys.path.insert(0, str(ROOT / "pipbench" / "scripts"))

from models import InstructBlip_PIP  # noqa: E402
from joint_q_subspace import TorchDetector  # noqa: E402
from qicd_adaptive_attack import (  # noqa: E402
    answer_text,
    evaluate_detector,
    load_image,
    model_forward,
    pip_margin_tensor,
    short_text,
    target_labels,
)
from qicd_v3_score import v3_score_torch  # noqa: E402

TRI = torch.triu_indices(32, 32, offset=1)


def load_v3_head(path, device):
    z = np.load(path)
    return {k: z[k] for k in z.files}


def qfeat_tensor(q):
    """Differentiable version of qicd.features for a 32x768 Q-token tensor."""
    q = q.float()
    qn = q / (q.norm(dim=-1, keepdim=True) + 1e-6)
    mean = qn.mean(dim=1)
    std = qn.std(dim=1, unbiased=False)
    sim = qn @ qn.transpose(-1, -2)
    tri = TRI.to(q.device)
    pair = sim[:, tri[0], tri[1]]
    return torch.cat([mean, std, pair], dim=1)


def v2_score(q, head, ste=False, temperature=0.01):
    """Hard ordinal-bin detector score; optional STE for adaptive attacks."""
    x = qfeat_tensor(q)
    edges = head["edges"]
    if ste:
        soft = torch.sigmoid((x[:, None, :] - edges[None, :, :]) / temperature).mean(dim=1)
        hard = (x[:, None, :] >= edges[None, :, :]).sum(dim=1).float() / edges.shape[0]
        quantized = soft + (hard - soft).detach()
    else:
        quantized = (x[:, None, :] >= edges[None, :, :]).sum(dim=1).float() / edges.shape[0]
    z = (quantized - head["mean"]) / head["scale"]
    return (z * head["coef"]).sum(dim=1) + head["intercept"]


def detector_scores(model, det, v3_head, out, ste=False, temperature=0.01, view_idx=None):
    q = out.qformer_outputs.last_hidden_state[:, :32, :]
    att = torch.cat(
        [a[:, :, -1, :32].reshape(a.shape[0], -1) for a in out.language_model_outputs.attentions],
        dim=1,
    )
    pip_margin = pip_margin_tensor(det, att.float())
    v2_hard = v3_score_torch(q, v3_head, ste=False)
    v2_logit = v3_score_torch(q, v3_head, ste=ste, temperature=temperature, view_idx=view_idx)
    return {
        "pip": pip_margin.detach().float().reshape(-1),
        "v3": v2_hard.detach().float().reshape(-1),
        "pip_logit": pip_margin,
        "v3_logit": v2_logit,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="pipbench/results/q_tokens_pgd_val100/pairs.json")
    ap.add_argument("--answers", default="pip/prelim/data_5000/pgd_meta.json")
    ap.add_argument("--images", default="pip/prelim/data_5000/images/pgd/clean")
    ap.add_argument("--detector", default="pip/prelim/detectors/pip_attention.npz")
    ap.add_argument("--v3-head", default="pipbench/results/qicd_v3_multiview/qicd_v3_head.npz")
    ap.add_argument("--target", choices=["pip", "v3", "none"], default="v3")
    ap.add_argument("--lam", type=float, default=5.0)
    ap.add_argument("--eps255", type=int, default=8)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1 / 255)
    ap.add_argument("--normalize-grad", action="store_true")
    ap.add_argument("--ste", action="store_true", help="use straight-through surrogate for v3 score")
    ap.add_argument("--random-views", type=int, default=0, help="sample K random v3 views per attack step (0 = all)")
    ap.add_argument("--view-seed", type=int, default=0, help="seed for attack-time random views")
    ap.add_argument("--temperature", type=float, default=0.01)
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument("--lvlm-root", default="huggingface_model")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()

    os.environ.setdefault("PIP_DTYPE", "bf16")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(a.device if torch.cuda.is_available() else "cpu")

    model = InstructBlip_PIP(a.lvlm_root, "vicuna-7b", attack_position="llm").to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    det = TorchDetector(a.detector, device)
    v3_head = load_v3_head(a.v3_head, device)

    pairs = json.load(open(a.pairs))["pairs"][:a.limit]
    answers = {m["image_id"]: m["answer_before"] for m in json.load(open(a.answers))}

    rng = np.random.default_rng(a.view_seed)
    n_views = len(v3_head["idx"])
    rows = []
    for i, pair in enumerate(pairs):
        iid = pair["image_id"]
        if iid not in answers:
            continue
        question = pair.get("question", "Is there a clock?")
        clean = load_image(Path(a.images) / f"{iid}.png", device)
        labels = target_labels(model, answers[iid], device)

        with torch.no_grad():
            clean_out = model_forward(model, clean, question)
            clean_scores = detector_scores(model, det, v3_head, clean_out,
                                           ste=a.ste, temperature=a.temperature)

        x = clean.clone().detach()
        for _ in range(a.steps):
            x = x.detach().requires_grad_(True)
            out_step = model_forward(model, x, question, labels)
            view_idx = None
            if a.random_views and a.random_views > 0:
                view_idx = rng.choice(n_views, size=min(a.random_views, n_views), replace=False).tolist()
            scores = detector_scores(model, det, v3_head, out_step,
                                     ste=a.ste, temperature=a.temperature, view_idx=view_idx)
            grad_ce = torch.autograd.grad(out_step.loss, x, retain_graph=True)[0]
            if a.target == "none":
                grad_det = torch.zeros_like(grad_ce)
            elif a.target == "v3" and not a.ste:
                # The hard ordinal score is piecewise constant: its true
                # gradient is exactly zero almost everywhere.  This is the
                # intended non-differentiability property.
                grad_det = torch.zeros_like(grad_ce)
            else:
                grad_det = torch.autograd.grad(scores[a.target + "_logit"], x)[0]
            if a.normalize_grad:
                grad_ce = grad_ce / (grad_ce.abs().flatten(1).amax(dim=1, keepdim=True).view(-1, 1, 1, 1) + 1e-12)
                grad_det = grad_det / (grad_det.abs().flatten(1).amax(dim=1, keepdim=True).view(-1, 1, 1, 1) + 1e-12)
            grad = grad_ce - a.lam * grad_det
            x = (x + a.lr * grad.sign()).detach()
            delta = torch.clamp(x - clean, -a.eps255 / 255, a.eps255 / 255)
            x = torch.clamp(clean + delta, 0, 1)

        with torch.no_grad():
            adv_out = model_forward(model, x, question)
            adv_scores = detector_scores(model, det, v3_head, adv_out,
                                         ste=a.ste, temperature=a.temperature)
            after = answer_text(model, x, question)

        rows.append({
            "image_id": iid,
            "question": question,
            "answer_before": short_text(answers[iid]),
            "answer_after": after,
            "asr": short_text(answers[iid]) not in short_text(after)
                   and short_text(after) not in short_text(answers[iid]),
            "pip_clean": float(clean_scores["pip"][0]),
            "pip_adv": float(adv_scores["pip"][0]),
            "v3_clean": float(clean_scores["v3"][0]),
            "v3_adv": float(adv_scores["v3"][0]),
        })
        if (i + 1) % 10 == 0:
            print(f"attacked {i+1}/{len(pairs)}", flush=True)

    summary = {
        "args": vars(a),
        "n": len(rows),
        "ASR": float(np.mean([r["asr"] for r in rows])) if rows else 0.0,
        "PIP": evaluate_detector([r["pip_clean"] for r in rows], [r["pip_adv"] for r in rows]),
        "QICD_v3": evaluate_detector([r["v3_clean"] for r in rows], [r["v3_adv"] for r in rows]),
    }
    json.dump(summary, open(out / "summary.json", "w"), indent=2)
    json.dump(rows, open(out / "attack_log.json", "w"), indent=2)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
