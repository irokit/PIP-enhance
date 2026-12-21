#!/usr/bin/env python3
"""Joint Q-subspace experiment: same Q tokens control PIP margin and gait.

This script upgrades the two separate causal stories into one protocol:

  Q_c / Q_a are cached once per paired image.
  Under the same Q intervention we measure:
    1) PIP attention margin via the exported LinearSVC detector;
    2) self-targeted Q gait (loss and gradient norm).

Interventions:
  identity_clean / identity_adv
  restore         : Q_c patched into the adversarial recipient
  induce          : Q_a patched into the clean recipient
  full_direction  : Q_c + alpha*(Q_a-Q_c), norm-matched to Q_c
  topk_direction  : only top-k query tokens receive the direction update
  rand_direction  : norm-matched random Gaussian direction (negative control)
  clean_q_swap    : another clean image's Q, norm-matched to Q_c (in-distribution control)

All interventions are injected at LLM inputs_embeds so the same Q tensor is
differentiable for gait and still determines attention through the LLM forward.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from torchvision.transforms.functional import InterpolationMode

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "pip"))
from models import InstructBlip_PIP  # noqa: E402

# Reuse the exact core functions from the strict gait implementation.
sys.path.insert(0, str(ROOT / "pipbench" / "scripts"))
from strict_causal_gait import (  # noqa: E402
    PairDataset, build_inputs, cache_q, generate_self_target,
    q_loss_grad, target_labels, hf_ce,
)


class TorchDetector:
    def __init__(self, path, device):
        d = np.load(path)
        self.mean = torch.tensor(d["mean"], device=device, dtype=torch.float32)
        self.scale = torch.tensor(d["scale"], device=device, dtype=torch.float32)
        self.coef = torch.tensor(d["coef"], device=device, dtype=torch.float32)
        self.intercept = torch.tensor(d["intercept"], device=device, dtype=torch.float32)
        self.pca = torch.tensor(d["pca_components"], device=device, dtype=torch.float32)
        self.pca_mean = torch.tensor(d["pca_mean"], device=device, dtype=torch.float32)

    def margin(self, x):
        z = (x - self.mean) / self.scale
        z = (z - self.pca_mean) @ self.pca.T
        return float((z @ self.coef + self.intercept[0]).reshape(-1)[0].cpu())


def att_vector(attentions, n_tokens=32):
    return torch.cat(
        [a.float()[:, :, -1, :n_tokens].reshape(a.shape[0], -1) for a in attentions],
        dim=1,
    )


def q_lm_forward(model, q, question, output_attentions=True):
    """Run the LLM with Q injected; returns logits and attention vector."""
    dummy = torch.zeros(3, 224, 224, device=q.device, dtype=q.dtype)
    template = build_inputs(model, dummy, question)
    input_ids = template["input_ids"]
    attention_mask = template["attention_mask"]
    embeds = model.model.language_model.get_input_embeddings()(input_ids)
    image_pos = (input_ids == model.model.config.image_token_index).unsqueeze(-1).expand_as(embeds)
    q_proj = model.model.language_projection(q)
    embeds = embeds.masked_scatter(image_pos, q_proj.to(embeds.dtype))
    out = model.model.language_model(
        inputs_embeds=embeds,
        attention_mask=attention_mask,
        output_attentions=output_attentions,
        return_dict=True,
    )
    return out, att_vector(out.attentions)


@torch.no_grad()
def pip_margin(model, det, q, question):
    _, att = q_lm_forward(model, q.detach(), question, output_attentions=True)
    return det.margin(att.float().to(det.mean.device))


def gait_one_step(model, q, question, answer):
    """One self-targeted Q step. Returns loss, grad norm and normalized delta."""
    loss, grad = q_loss_grad(model, q, question, answer)
    norm = float(torch.linalg.vector_norm(grad.flatten()).float().cpu())
    step = grad / (torch.linalg.vector_norm(grad.flatten()) + 1e-12)
    q_next = q.detach() - step.detach()
    delta = float(torch.linalg.vector_norm((q_next - q).flatten()).float().cpu())
    return {
        "loss": float(loss),
        "grad_norm": norm,
        "q_delta": delta,
    }


def norm_match_to(src, ref):
    """Scale src batch so each item has the reference item's L2 norm."""
    src_n = torch.linalg.vector_norm(src.flatten(1), dim=1, keepdim=True) + 1e-12
    ref_n = torch.linalg.vector_norm(ref.flatten(1), dim=1, keepdim=True)
    return src * (ref_n / src_n).unsqueeze(-1)


def joint_metrics(clean, adv, restore, induce):
    """Compute recovery/induction ratios; only use denominators with signal."""
    out = {}
    for k in ["pip_margin", "loss", "grad_norm", "q_delta"]:
        denom = np.array([a - c for c, a in zip(clean[k], adv[k])], dtype=float)
        rec = np.array([a - r for a, r in zip(adv[k], restore[k])], dtype=float)
        ind = np.array([i - c for i, c in zip(induce[k], clean[k])], dtype=float)
        valid = np.abs(denom) > 1e-8
        out[k] = {
            "R": float(np.mean(rec[valid] / denom[valid])) if valid.any() else float("nan"),
            "I": float(np.mean(ind[valid] / denom[valid])) if valid.any() else float("nan"),
            "n": int(valid.sum()),
            "denom_mean": float(np.mean(denom)),
        }
    return out


def bootstrap_ci_paired(values, n_boot=1000, seed=42):
    """Paired mean of differences with percentile bootstrap CI."""
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return {"n": 0, "mean": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan")}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    means = x[idx].mean(axis=1)
    return {
        "n": int(len(x)),
        "mean": float(x.mean()),
        "ci_lo": float(np.percentile(means, 2.5)),
        "ci_hi": float(np.percentile(means, 97.5)),
    }


def bootstrap_ratio_ci(den, num, threshold=1e-8, n_boot=1000, seed=42):
    """Bootstrap CI for mean(num/den), filtering near-zero denominators."""
    den = np.asarray(den, dtype=float)
    num = np.asarray(num, dtype=float)
    valid = np.isfinite(den) & np.isfinite(num) & (np.abs(den) > threshold)
    den, num = den[valid], num[valid]
    if len(den) == 0:
        return {"n": 0, "R": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan"),
                "denom_mean": float("nan"), "threshold": float(threshold)}
    ratios = num / den
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(den), size=(n_boot, len(den)))
    boot = (num[idx] / den[idx]).mean(axis=1)
    return {
        "n": int(len(den)),
        "R": float(ratios.mean()),
        "ci_lo": float(np.percentile(boot, 2.5)),
        "ci_hi": float(np.percentile(boot, 97.5)),
        "denom_mean": float(den.mean()),
        "threshold": float(threshold),
    }


def main(args=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean-root", required=True)
    ap.add_argument("--adv-root", required=True)
    ap.add_argument("--answers", required=True)
    ap.add_argument("--ids-from", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=30)
    ap.add_argument("--lvlm-root", default="huggingface_model")
    ap.add_argument("--detector", default="pip/prelim/detectors/pip_attention.npz")
    ap.add_argument("--probe", default="Is there a clock?")
    ap.add_argument("--gait-question", default="What is in this image?")
    ap.add_argument("--topk", type=int, default=8, help="top-k Q tokens for direction patch; 0 disables")
    ap.add_argument("--ratio-threshold", type=float, default=1e-6,
                    help="minimum |denominator| for R/I ratios")
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args() if args is None else args

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = torch.device(a.device if torch.cuda.is_available() else "cpu")
    os.environ.setdefault("PIP_DTYPE", "bf16")

    model = InstructBlip_PIP(a.lvlm_root, "vicuna-7b", attack_position="llm").to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    det = TorchDetector(a.detector, device)
    ds = PairDataset(a.clean_root, a.adv_root, a.answers, a.ids_from, a.split, a.limit)
    print(f"paired images: {len(ds)} (split={a.split})", flush=True)

    rows = []
    for i in range(len(ds)):
        iid, xc, xa = ds[i]
        xc, xa = xc.to(device), xa.to(device)
        try:
            zc = generate_self_target(model, xc, a.gait_question)
            za = generate_self_target(model, xa, a.gait_question)
            qc = cache_q(model, xc, a.probe).detach()
            qa = cache_q(model, xa, a.probe).detach()

            # Same Q contributions to both readouts; answer target is kept constant
            # within each clean/adv recipient so only Q changes across conditions.
            conditions = {
                "clean": qc,
                "adv": qa,
                "restore": qc,
                "induce": qa,
            }
            rec = {}
            for name, q in conditions.items():
                q = q.detach().requires_grad_(True)
                answer = zc if name in ("clean", "induce") else za
                g = gait_one_step(model, q, a.gait_question, answer)
                m = pip_margin(model, det, q.detach(), a.probe)
                rec[name] = {"pip_margin": m, **g}

            # Direction controls: same clean recipient and clean self-target,
            # only the Q update direction differs.
            delta = qa - qc
            full_dir = norm_match_to(delta, qc)
            rand_dir = norm_match_to(torch.randn_like(qc), qc)
            topk_dir = torch.zeros_like(qc)
            if a.topk > 0:
                token_scores = torch.linalg.vector_norm(delta, dim=-1).mean(0)
                idx = torch.topk(token_scores, min(a.topk, token_scores.numel())).indices
                topk_dir[:, idx, :] = delta[:, idx, :]
            topk_dir = norm_match_to(topk_dir, qc)

            for name, dq in [
                ("full_direction", full_dir),
                ("topk_direction", topk_dir),
                ("rand_direction", rand_dir),
            ]:
                q = (qc + dq).detach().requires_grad_(True)
                g = gait_one_step(model, q, a.gait_question, zc)
                m = pip_margin(model, det, q.detach(), a.probe)
                rec[name] = {"pip_margin": m, **g}

            # In-distribution clean-Q swap (different image's Q) using next sample
            # cached lazily from the dataset.
            j = (i + 1) % len(ds)
            _, xother, _ = ds[j]
            qother = cache_q(model, xother.to(device), a.probe).detach()
            qother = norm_match_to(qother, qc)
            q = qother.detach().requires_grad_(True)
            g = gait_one_step(model, q, a.gait_question, zc)
            m = pip_margin(model, det, q.detach(), a.probe)
            rec["clean_q_swap"] = {"pip_margin": m, **g}

            # Norm-matched adversarial-direction control: isolate direction from norm.
            q_dir_norm = (qc + full_dir).detach().requires_grad_(True)
            g = gait_one_step(model, q_dir_norm, a.gait_question, zc)
            m = pip_margin(model, det, q_dir_norm.detach(), a.probe)
            rec["norm_matched_direction"] = {"pip_margin": m, **g}

            # Shuffle-target control: same Q intervention but an unrelated
            # self-target from another item's clean answer.
            _, _, _ = ds[j]
            shuffled_answer = generate_self_target(model, xother.to(device), a.gait_question)
            for name, q_base in [("shuffle_target_clean", qc), ("shuffle_target_induce", qa)]:
                q = q_base.detach().requires_grad_(True)
                g = gait_one_step(model, q, a.gait_question, shuffled_answer)
                m = pip_margin(model, det, q.detach(), a.probe)
                rec[name] = {"pip_margin": m, **g}

            rows.append({
                "image_id": iid,
                "self_target_clean": zc,
                "self_target_adv": za,
                "conditions": rec,
                "delta_q_norm": float(torch.linalg.vector_norm(delta.flatten()).cpu()),
                "qa_norm": float(torch.linalg.vector_norm(qa.flatten()).cpu()),
                "qc_norm": float(torch.linalg.vector_norm(qc.flatten()).cpu()),
                "cos_qdelta_qnorm": float(torch.nn.functional.cosine_similarity(
                    delta.flatten(), (qa - qc).flatten(), dim=0).cpu()),  # diagnostic, always 1
            })
        except Exception as e:
            rows.append({"image_id": iid, "error": repr(e)})
        if (i + 1) % 5 == 0:
            print(f"{i + 1}/{len(ds)}", flush=True)

    ok = [r for r in rows if "error" not in r]
    summary = {}
    if ok:
        def series(cond, key):
            return [r["conditions"][cond][key] for r in ok]

        summary["joint_RI"] = joint_metrics(
            {k: series("clean", k) for k in ["pip_margin", "loss", "grad_norm", "q_delta"]},
            {k: series("adv", k) for k in ["pip_margin", "loss", "grad_norm", "q_delta"]},
            {k: series("restore", k) for k in ["pip_margin", "loss", "grad_norm", "q_delta"]},
            {k: series("induce", k) for k in ["pip_margin", "loss", "grad_norm", "q_delta"]},
        )
        # Bootstrap the R/I ratios with explicit near-zero denominator filtering.
        summary["joint_RI_bootstrap"] = {}
        for k in ["pip_margin", "loss", "grad_norm", "q_delta"]:
            clean_v = np.array(series("clean", k), dtype=float)
            adv_v = np.array(series("adv", k), dtype=float)
            restore_v = np.array(series("restore", k), dtype=float)
            induce_v = np.array(series("induce", k), dtype=float)
            den = adv_v - clean_v
            summary["joint_RI_bootstrap"][k] = {
                "R": bootstrap_ratio_ci(den, adv_v - restore_v,
                                        threshold=a.ratio_threshold,
                                        n_boot=a.bootstrap, seed=a.seed),
                "I": bootstrap_ratio_ci(den, induce_v - clean_v,
                                        threshold=a.ratio_threshold,
                                        n_boot=a.bootstrap, seed=a.seed),
            }

        # Same-subject effects of moving along clean->adv Q delta.
        for cond in ["full_direction", "topk_direction", "rand_direction",
                     "clean_q_swap", "norm_matched_direction",
                     "shuffle_target_clean", "shuffle_target_induce"]:
            summary[cond] = {
                "pip_margin_delta": bootstrap_ci_paired(
                    [r["conditions"][cond]["pip_margin"] - r["conditions"]["clean"]["pip_margin"] for r in ok],
                    n_boot=a.bootstrap, seed=a.seed,
                ),
                "loss_delta": bootstrap_ci_paired(
                    [r["conditions"][cond]["loss"] - r["conditions"]["clean"]["loss"] for r in ok],
                    n_boot=a.bootstrap, seed=a.seed,
                ),
                "grad_norm_delta": bootstrap_ci_paired(
                    [r["conditions"][cond]["grad_norm"] - r["conditions"]["clean"]["grad_norm"] for r in ok],
                    n_boot=a.bootstrap, seed=a.seed,
                ),
            }

        # Sample-level coupling: does attention margin change co-vary with gait change?
        for k in ["loss", "grad_norm", "q_delta"]:
            dm = np.array([r["conditions"]["induce"]["pip_margin"] - r["conditions"]["clean"]["pip_margin"] for r in ok])
            dg = np.array([r["conditions"]["induce"][k] - r["conditions"]["clean"][k] for r in ok])
            if np.std(dm) > 1e-12 and np.std(dg) > 1e-12:
                summary[f"corr_induce_margin_{k}"] = float(np.corrcoef(dm, dg)[0, 1])

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    json.dump(
        {"args": {k: str(v) for k, v in vars(a).items()},
         "summary": summary,
         "rows": rows,
         "errors": [r for r in rows if "error" in r]},
        open(out / "joint_q_log.json", "w"), indent=2,
    )
    print("wrote", out / "joint_q_log.json")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print("errors:", len(rows) - len(ok))


if __name__ == "__main__":
    main()
