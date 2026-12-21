#!/usr/bin/env python3
"""Matched score-based black-box adaptive attack for PIP and QICD-v2.

The attacker can only query a scalar detector score.  No detector gradients,
no architecture-specific surrogate, and no knowledge of detector internals is
used.  We use SPSA with a shared random perturbation direction per step:

    g_hat = (D(x + h*delta) - D(x - h*delta)) / (2h) * delta

To put PIP and QICD-v2 scores on a common scale, each query is converted into
a smooth evasion margin relative to a clean-score reference:

    s(x) = sigmoid((reference - D(x)) / temperature)

Lower s means the sample looks more benign.  The attacker maximizes CE loss
and minimizes s(x) with L_inf-normalized gradients, matching the white-box
objective's strictness.  The same epsilon, steps, random directions, query
budget and normalization are used for both detectors.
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
from qicd_v2_adaptive_attack import detector_scores, load_v2_head  # noqa: E402
from qicd_adaptive_attack import (  # noqa: E402
    answer_text,
    evaluate_detector,
    load_image,
    model_forward,
    short_text,
    target_labels,
)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="pipbench/results/q_tokens_pgd_val100/pairs.json")
    ap.add_argument("--answers", default="pip/prelim/data_5000/pgd_meta.json")
    ap.add_argument("--images", default="pip/prelim/data_5000/images/pgd/clean")
    ap.add_argument("--detector", default="pip/prelim/detectors/pip_attention.npz")
    ap.add_argument("--v2-head", default="pipbench/results/qicd_v2_quantized/sklearn_head.npz")
    ap.add_argument("--target", choices=["pip", "v2"], required=True)
    ap.add_argument("--eps255", type=int, default=8)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--queries-per-step", type=int, default=1)
    ap.add_argument("--lr", type=float, default=2 / 255)
    ap.add_argument("--h255", type=float, default=2.0)
    ap.add_argument("--eot", action="store_true", help="estimate gradient of E[D(x+noise)] instead of D(x)")
    ap.add_argument("--eot-samples", type=int, default=2)
    ap.add_argument("--eot-sigma255", type=float, default=2.0)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lvlm-root", default="huggingface_model")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    return ap.parse_args()


def score_channel(detector_score, reference, temperature):
    """Higher means more benign-looking; lower means more attack-like."""
    return torch.sigmoid((reference - detector_score) / temperature)


def normalize_linf(g):
    return g / (g.abs().flatten(1).amax(dim=1, keepdim=True).view(-1, 1, 1, 1) + 1e-12)


def main():
    a = parse_args()
    os.environ.setdefault("PIP_DTYPE", "bf16")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(a.device if torch.cuda.is_available() else "cpu")
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)

    model = InstructBlip_PIP(a.lvlm_root, "vicuna-7b", attack_position="llm").to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    det = TorchDetector(a.detector, device)
    v2_head = load_v2_head(a.v2_head, device)

    pairs = json.load(open(a.pairs))["pairs"][:a.limit]
    answers = {m["image_id"]: m["answer_before"] for m in json.load(open(a.answers))}
    key = a.target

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
            clean_scores = detector_scores(model, det, v2_head, clean_out, ste=False)
            reference = float(clean_scores[key][0])
            # Score scale differs wildly between detectors. Normalize by the
            # observed clean/adv separation on a small calibration subset.
            scale = max(abs(float(clean_scores[key][0])), 1.0)

        x = clean.clone().detach()
        for step in range(a.steps):
            x = x.detach().requires_grad_(True)
            out_step = model_forward(model, x, question, labels)
            loss_ce = out_step.loss
            grad_ce = torch.autograd.grad(loss_ce, x, retain_graph=True)[0].detach()

            g_hat = torch.zeros_like(grad_ce)
            with torch.no_grad():
                for _ in range(a.queries_per_step):
                    delta = torch.tensor(rng.choice([-1.0, 1.0], size=x.shape), dtype=x.dtype, device=device)
                    h = a.h255 / 255.0
                    n_eot = max(a.eot_samples, 1) if a.eot else 1
                    eot_sigma = a.eot_sigma255 / 255.0 if a.eot else 0.0
                    cp_acc = cm_acc = 0.0
                    for _ in range(n_eot):
                        noise = torch.tensor(rng.normal(0, eot_sigma, size=x.shape), dtype=x.dtype, device=device) if eot_sigma else 0
                        base = x.detach()
                        xp = torch.clamp(base + h * delta + noise, 0, 1)
                        xm = torch.clamp(base - h * delta + noise, 0, 1)
                        op = model_forward(model, xp, question)
                        om = model_forward(model, xm, question)
                        sp = detector_scores(model, det, v2_head, op, ste=False)[key]
                        sm = detector_scores(model, det, v2_head, om, ste=False)[key]
                        temperature = scale * 0.1
                        cp_acc += float(score_channel(sp, reference, temperature)[0])
                        cm_acc += float(score_channel(sm, reference, temperature)[0])
                    cp, cm = cp_acc / n_eot, cm_acc / n_eot
                    g_hat += (float(cp - cm) / (2 * h)) * delta
                g_hat /= max(a.queries_per_step, 1)

            grad = normalize_linf(grad_ce) - a.lam * normalize_linf(g_hat)
            x = (x.detach() + a.lr * grad.sign()).clamp(0, 1)
            delta_total = torch.clamp(x - clean, -a.eps255 / 255, a.eps255 / 255)
            x = torch.clamp(clean + delta_total, 0, 1)

        with torch.no_grad():
            adv_out = model_forward(model, x, question)
            adv_scores = detector_scores(model, det, v2_head, adv_out, ste=False)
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
            "v2_clean": float(clean_scores["v2"][0]),
            "v2_adv": float(adv_scores["v2"][0]),
        })
        if (i + 1) % 10 == 0:
            print(f"attacked {i+1}/{len(pairs)}", flush=True)

    summary = {
        "args": vars(a),
        "n": len(rows),
        "ASR": float(np.mean([r["asr"] for r in rows])) if rows else 0.0,
        "PIP": evaluate_detector([r["pip_clean"] for r in rows], [r["pip_adv"] for r in rows]),
        "QICD_v2": evaluate_detector([r["v2_clean"] for r in rows], [r["v2_adv"] for r in rows]),
    }
    json.dump(summary, open(out / "summary.json", "w"), indent=2)
    json.dump(rows, open(out / "attack_log.json", "w"), indent=2)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
