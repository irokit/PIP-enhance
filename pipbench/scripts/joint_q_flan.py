#!/usr/bin/env python3
"""Flan-T5-XL joint Q experiment.

The intervention variable is the 32x2048 language_projection output for the
image tokens. Under the same Q tensor we measure:
  1) Flan cross-attention PIP margin;
  2) self-targeted CE loss / gradient norm / one-step Q delta.

Controls:
  - clean/identity, adv/identity, restore, induce
  - projected-space full/topk/random directions, norm matched in 2048-d space
  - clean-Q swap from another clean image
  - shuffle-target (clean recipient with another image's self-target)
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
from joint_q_subspace import (  # noqa: E402
    TorchDetector, bootstrap_ci_paired, bootstrap_ratio_ci, norm_match_to,
)


def q_to_proj(model, x, question):
    inputs = model._build_inputs(x[None] if x.ndim == 3 else x, question)
    batch = dict(inputs)
    batch["decoder_input_ids"] = torch.full(
        (inputs["input_ids"].shape[0], 1),
        model.model.generation_config.decoder_start_token_id,
        dtype=torch.long, device=inputs["input_ids"].device,
    )
    with torch.no_grad():
        out = model.model(**batch, output_hidden_states=True, return_dict=True)
    nq = model.model.query_tokens.shape[1]
    return out.language_model_outputs.encoder_hidden_states[-1][:, :nq, :].detach()


def _project_hook_factory(qproj):
    def hook(module, inp, output):
        return qproj.to(device=output.device, dtype=output.dtype)
    return hook


def flan_att_vector(model, x, question, qproj=None):
    inputs = model._build_inputs(x[None] if x.ndim == 3 else x, question)
    handle = None
    if qproj is not None:
        handle = model.model.language_projection.register_forward_hook(
            _project_hook_factory(qproj), with_kwargs=False
        )
    try:
        gen = model.model.generate(
            pixel_values=inputs["pixel_values"],
            qformer_input_ids=inputs["qformer_input_ids"],
            qformer_attention_mask=inputs["qformer_attention_mask"],
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_new_tokens=1, do_sample=False,
            output_attentions=True, return_dict_in_generate=True,
        )
        cross = gen.cross_attentions[0]
        return torch.cat(cross, dim=0).squeeze(2)[:, :, :32].float().reshape(1, -1)
    finally:
        if handle is not None:
            handle.remove()


def self_target(model, x, question="What is in this image?"):
    text = model.predict(x[None] if x.ndim == 3 else x, question)
    ans = text.split("Short answer:")[-1].strip()
    return ans.replace("</s>", "").replace("<pad>", "").strip()


def labels_for(model, answer, device):
    ids = model.processor.tokenizer.encode(" " + answer.strip(), add_special_tokens=False)
    if not ids:
        ids = [model.processor.tokenizer.unk_token_id]
    # T5 expects decoder_input_ids = pad + labels[:, :-1] and labels shifted left.
    pad = model.model.generation_config.decoder_start_token_id
    decoder_ids = torch.tensor([pad] + ids[:-1], device=device).view(1, -1)
    return decoder_ids


def gait_one_step(model, x, question, answer, qproj):
    """Direct projected-Q gait, exactly analogous to Vicuna's LLM input Q gait."""
    inputs = model._build_inputs(x, question)
    batch = dict(inputs)
    decoder_ids = labels_for(model, answer, inputs["input_ids"].device)
    ids = model.processor.tokenizer.encode(" " + answer.strip(), add_special_tokens=False)
    if not ids:
        ids = [model.processor.tokenizer.unk_token_id]
    batch["decoder_input_ids"] = decoder_ids
    batch["labels"] = torch.tensor(ids, device=inputs["input_ids"].device).view(1, -1)
    q = qproj.detach().clone().requires_grad_(True)
    handle = model.model.language_projection.register_forward_hook(
        _project_hook_factory(q), with_kwargs=False
    )
    try:
        out = model.model(**batch, return_dict=True)
        loss = out.loss
        grad = torch.autograd.grad(loss, q, retain_graph=False)[0]
        norm = float(torch.linalg.vector_norm(grad.flatten()).float().cpu())
        q_next = q.detach() - grad.detach()
        delta = float(torch.linalg.vector_norm((q_next - q.detach()).flatten()).float().cpu())
        return {"loss": float(loss.detach()), "grad_norm": norm, "q_delta": delta}
    finally:
        handle.remove()


def evaluate(model, det, x, question, answer, qproj):
    q = qproj.detach().requires_grad_(True)
    g = gait_one_step(model, x, question, answer, q)
    att = flan_att_vector(model, x, question, qproj.detach())
    m = det.margin(att.to(det.mean.device))
    return {"pip_margin": m, **g}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean-root", default="pip/prelim/data_5000/images/pgd/clean")
    ap.add_argument("--adv-root", default="pip/prelim/data_5000/images/pgd/adv")
    ap.add_argument("--answers", default="pip/prelim/data_5000/pgd_meta.json")
    ap.add_argument("--ids-from", default="pip/prelim/data_5000/feature_meta.json")
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--lvlm-root", default="huggingface_model")
    ap.add_argument("--detector", default="pipbench/results/flan_t5_xl_features/detectors/flan_cross_attention.npz")
    ap.add_argument("--probe", default="Is there a clock?")
    ap.add_argument("--gait-question", default="What is in this image?")
    ap.add_argument("--topk", type=int, default=8)
    ap.add_argument("--ratio-threshold", type=float, default=1e-6)
    ap.add_argument("--out", default="pipbench/results/joint_q_flan_t5_xl_100")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    os.environ.setdefault("PIP_DTYPE", "bf16")
    torch.manual_seed(a.seed); np.random.seed(a.seed)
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
    ids = ids[:a.limit]
    tf = transforms.Compose([
        transforms.Resize((224, 224), interpolation=InterpolationMode.BICUBIC),
        transforms.ToTensor(),
    ])

    def load_img(folder, iid):
        return tf(Image.open(Path(folder) / f"{iid}.png").convert("RGB"))[None].to(device)

    rows = []
    for i, iid in enumerate(ids):
        try:
            xc = load_img(a.clean_root, iid)
            xa = load_img(a.adv_root, iid)
            zc = self_target(model, xc, a.gait_question)
            za = self_target(model, xa, a.gait_question)
            qc = q_to_proj(model, xc, a.probe)  # bf16 [1,32,2048]
            qa = q_to_proj(model, xa, a.probe)
            delta = qa - qc
            full_dir = norm_match_to(delta, qc)
            rand_dir = norm_match_to(torch.randn_like(qc), qc)
            topk_dir = torch.zeros_like(qc)
            scores = torch.linalg.vector_norm(delta, dim=-1).mean(0)
            idx = torch.topk(scores, min(a.topk, scores.numel())).indices
            topk_dir[:, idx, :] = delta[:, idx, :]
            topk_dir = norm_match_to(topk_dir, qc)

            j = (i + 1) % len(ids)
            xother = load_img(a.clean_root, ids[j])
            qother = norm_match_to(q_to_proj(model, xother, a.probe), qc)
            zshuf = self_target(model, xother, a.gait_question)

            conds = [
                ("clean", xc, zc, qc), ("adv", xa, za, qa),
                ("restore", xa, za, qc), ("induce", xc, zc, qa),
                ("full_direction", xc, zc, qc + full_dir),
                ("topk_direction", xc, zc, qc + topk_dir),
                ("rand_direction", xc, zc, qc + rand_dir),
                ("clean_q_swap", xc, zc, qother),
                ("shuffle_target_clean", xc, zshuf, qc),
                ("shuffle_target_induce", xc, zshuf, qa),
            ]
            rec = {}
            for name, x, ans, q in conds:
                rec[name] = evaluate(model, det, x, a.gait_question, ans, q)
            rows.append({"image_id": iid, "self_target_clean": zc, "self_target_adv": za,
                         "conditions": rec})
        except Exception as e:
            rows.append({"image_id": iid, "error": repr(e)})
        if (i + 1) % 5 == 0:
            print(f"{i+1}/{len(ids)}", flush=True)

    ok = [r for r in rows if "error" not in r]
    summary = {}
    if ok:
        def series(cond, key):
            return np.array([r["conditions"][cond][key] for r in ok], dtype=float)
        summary["joint_RI_bootstrap"] = {}
        for key in ["pip_margin", "loss", "grad_norm", "q_delta"]:
            c, ad = series("clean", key), series("adv", key)
            re_, ind = series("restore", key), series("induce", key)
            den = ad - c
            summary["joint_RI_bootstrap"][key] = {
                "R": bootstrap_ratio_ci(den, ad - re_, threshold=a.ratio_threshold, n_boot=1000, seed=a.seed),
                "I": bootstrap_ratio_ci(den, ind - c, threshold=a.ratio_threshold, n_boot=1000, seed=a.seed),
            }
        for cond in ["full_direction", "topk_direction", "rand_direction", "clean_q_swap",
                     "shuffle_target_clean", "shuffle_target_induce"]:
            summary[cond] = {}
            for key in ["pip_margin", "loss", "grad_norm"]:
                v = series(cond, key)
                c = series("clean", key)
                summary[cond][key] = {
                    "mean": float(v.mean()),
                    "delta_from_clean": bootstrap_ci_paired(v - c, n_boot=1000, seed=a.seed),
                }
        from sklearn.metrics import roc_auc_score
        scores = np.r_[series("clean", "pip_margin"), series("adv", "pip_margin")]
        y = np.r_[np.zeros(len(ok)), np.ones(len(ok))]
        summary["auroc"] = float(roc_auc_score(y, scores))

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    json.dump({"args": {k: str(v) for k, v in vars(a).items()},
               "summary": summary, "rows": rows},
              open(out / "joint_q_flan_log.json", "w"), indent=2)
    print("summary keys", list(summary.keys()), "errors", len(rows) - len(ok), flush=True)
    print("RI", {k: (v["R"]["R"], v["I"]["R"]) for k, v in summary.get("joint_RI_bootstrap", {}).items()}, flush=True)


if __name__ == "__main__":
    main()
