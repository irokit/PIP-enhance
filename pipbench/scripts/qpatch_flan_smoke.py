#!/usr/bin/env python3
"""Cross-model Q patch smoke test for InstructBLIP-Flan-T5-XL.

The detector is trained on Vicuna Q-Former mean hidden states (768-d), which
are architecture matched to Flan-T5-XL's identical Q-Former. This tests
whether the adversarial Q direction transfers at the bottleneck level across
a completely different LLM decoder.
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
sys.path.insert(0, str(ROOT / "pipbench" / "scripts"))
from models import InstructBlip_PIP  # noqa: E402
from joint_q_subspace import TorchDetector, norm_match_to  # noqa: E402


def qmean(q):
    return q.mean(dim=1, keepdim=True)

def att_vector_from_generate(gen):
    cross = gen.cross_attentions[0]
    return torch.cat(cross, dim=0).squeeze(2)[:, :, :32].float().reshape(1, -1)


@torch.no_grad()
def flan_margin(model, det, x, question, q_patched=None):
    inputs = model._build_inputs(x[None] if x.ndim == 3 else x, question)
    handle = None
    if q_patched is not None:
        def hook(module, inp, output):
            q_proj = q_patched.to(device=output.device, dtype=output.dtype)
            if q_proj.shape != output.shape:
                raise RuntimeError(f"patch shape {tuple(q_proj.shape)} != {tuple(output.shape)}")
            return q_proj.to(output.dtype)
        handle = model.model.language_projection.register_forward_hook(hook, with_kwargs=False)
    try:
        batch = dict(inputs)
        batch['decoder_input_ids'] = torch.full(
            (inputs['input_ids'].shape[0], 1),
            model.model.generation_config.decoder_start_token_id,
            dtype=torch.long, device=inputs['input_ids'].device,
        )
        gen = model.model.generate(
            pixel_values=inputs["pixel_values"],
            qformer_input_ids=inputs["qformer_input_ids"],
            qformer_attention_mask=inputs["qformer_attention_mask"],
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_new_tokens=1,
            do_sample=False,
            output_attentions=True,
            return_dict_in_generate=True,
        )
        att = att_vector_from_generate(gen).to(det.mean.device)
        return det.margin(att)
    finally:
        if handle is not None:
            handle.remove()


@torch.no_grad()
def cache_q_flan(model, x, question):
    inputs = model._build_inputs(x[None] if x.ndim == 3 else x, question)
    batch = dict(inputs)
    batch['decoder_input_ids'] = torch.full(
        (inputs['input_ids'].shape[0], 1),
        model.model.generation_config.decoder_start_token_id,
        dtype=torch.long, device=inputs['input_ids'].device,
    )
    out = model.model(**batch, return_dict=True)
    nq = model.model.query_tokens.shape[1]
    return out.qformer_outputs.last_hidden_state[:, :nq, :].detach()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean-root", default="pip/prelim/data_5000/images/pgd/clean")
    ap.add_argument("--adv-root", default="pip/prelim/data_5000/images/pgd/adv")
    ap.add_argument("--answers", default="pip/prelim/data_5000/pgd_meta.json")
    ap.add_argument("--ids-from", default="pip/prelim/data_5000/feature_meta.json")
    ap.add_argument("--split", default="train")
    ap.add_argument("--limit", type=int, default=10)
    ap.add_argument("--lvlm-root", default="huggingface_model")
    ap.add_argument("--detector", default="pipbench/results/flan_t5_xl_features/detectors/flan_q_proj_last.npz")
    ap.add_argument("--probe", default="Is there a clock?")
    ap.add_argument("--out", default="pipbench/results/qpatch_flan_t5_xl_smoke")
    ap.add_argument("--topk", type=int, default=8)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()

    os.environ.setdefault("PIP_DTYPE", "bf16")
    torch.manual_seed(42)
    device = torch.device(a.device)
    model = InstructBlip_PIP(a.lvlm_root, "flan-t5-xl", attack_position="llm").to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    det = TorchDetector(a.detector, device)

    meta = json.load(open(a.answers))
    succ = {m["image_id"] for m in meta if m.get("split") == a.split and m.get("attack_success")}
    ids = []
    for m in json.load(open(a.ids_from)):
        if m.get("split") == a.split and m["image_id"] in succ and m["image_id"] not in ids:
            ids.append(m["image_id"])
    ids = ids[: a.limit]
    tf = transforms.Compose([
        transforms.Resize((224, 224), interpolation=InterpolationMode.BICUBIC),
        transforms.ToTensor(),
    ])

    rows = []
    for i, iid in enumerate(ids):
        try:
            xc = tf(Image.open(Path(a.clean_root) / f"{iid}.png").convert("RGB"))[None].to(device)
            xa = tf(Image.open(Path(a.adv_root) / f"{iid}.png").convert("RGB"))[None].to(device)
            qc_q = model.model.language_projection(cache_q_flan(model, xc, a.probe).to(torch.bfloat16)).detach()
            qa_q = model.model.language_projection(cache_q_flan(model, xa, a.probe).to(torch.bfloat16)).detach()
            delta = qa_q - qc_q
            full_dir = norm_match_to(delta, qc_q)
            rand_dir = norm_match_to(torch.randn_like(qc_q), qc_q)
            topk_dir = torch.zeros_like(qc_q)
            token_scores = torch.linalg.vector_norm(delta, dim=-1).mean(0)
            idx = torch.topk(token_scores, min(a.topk, token_scores.numel())).indices
            topk_dir[:, idx, :] = delta[:, idx, :]
            topk_dir = norm_match_to(topk_dir, qc_q)

            rec = {}
            conditions = {
                "clean": qc_q,
                "adv": qa_q,
                "restore": qc_q,
                "induce": qa_q,
                "full_direction": qc_q + full_dir,
                "topk_direction": qc_q + topk_dir,
                "rand_direction": qc_q + rand_dir,
            }
            for name, q in conditions.items():
                # recipient image: clean for clean/induce/direction controls, adv otherwise
                x = xc if name in ("clean", "induce", "full_direction", "topk_direction", "rand_direction") else xa
                rec[name] = {"qmean_margin": flan_margin(model, det, x, a.probe, q)}
            rows.append({"image_id": iid, "margins": rec})
        except Exception as e:
            rows.append({"image_id": iid, "error": repr(e)})
        if (i + 1) % 2 == 0:
            print(f"{i + 1}/{len(ids)}", flush=True)

    ok = [r for r in rows if "error" not in r]
    summary = {}
    if ok:
        c = np.array([r["margins"]["clean"]["qmean_margin"] for r in ok])
        ad = np.array([r["margins"]["adv"]["qmean_margin"] for r in ok])
        re_ = np.array([r["margins"]["restore"]["qmean_margin"] for r in ok])
        ind = np.array([r["margins"]["induce"]["qmean_margin"] for r in ok])
        den = ad - c
        valid = np.abs(den) > 1e-8
        summary = {
            "n": len(ok),
            "den_mean": float(den.mean()),
            "R": float(np.mean((ad[valid] - re_[valid]) / den[valid])) if valid.any() else None,
            "I": float(np.mean((ind[valid] - c[valid]) / den[valid])) if valid.any() else None,
        }
        for cond in ["full_direction", "topk_direction", "rand_direction"]:
            v = np.array([r["margins"][cond]["qmean_margin"] for r in ok])
            summary[cond] = {
                "mean_margin": float(v.mean()),
                "delta_from_clean": float(np.mean(v - c)),
            }
        from joint_q_subspace import bootstrap_ci_paired
        summary["R_bootstrap"] = bootstrap_ci_paired(
            (ad - re_)[valid] / den[valid], n_boot=1000, seed=42)
        summary["I_bootstrap"] = bootstrap_ci_paired(
            (ind - c)[valid] / den[valid], n_boot=1000, seed=42)
        from sklearn.metrics import roc_auc_score
        y = np.r_[np.zeros(len(ok)), np.ones(len(ok))]
        scores = np.r_[c, ad]
        if np.unique(y).size > 1 and np.std(scores) > 0:
            summary["auroc_flan_detector"] = float(roc_auc_score(y, scores))

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    json.dump({"args": {k: str(v) for k, v in vars(a).items()},
               "summary": summary, "rows": rows},
              open(out / "qpatch_flan_log.json", "w"), indent=2)
    print("summary", summary, "errors", len(rows) - len(ok))


if __name__ == "__main__":
    main()
