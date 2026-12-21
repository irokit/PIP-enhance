#!/usr/bin/env python3
"""Token-level causal intervention / oracle stop-go experiment.

For each successful adversarial pair:
  A adv image, no patch             -> attack baseline
  B adv image, patch in clean Q     -> oracle recovery
  C clean image, patch in clean Q   -> patch itself keeps clean answer
  D clean image, patch in adv Q     -> adv Q alone induces attack answer

Q patch is applied as a forward pre-hook on language_projection input, i.e.
the full 32x768 Q-Former query sequence is replaced before projection.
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


def prehook_replace_q(q_patch, enabled):
    def hook(module, inputs):
        if not enabled[0]:
            return inputs
        q = inputs[0]
        patch = q_patch
        if patch.ndim == 2:
            patch = patch.unsqueeze(0)
        if patch.shape != q.shape:
            raise RuntimeError(f"q patch shape {tuple(patch.shape)} != {tuple(q.shape)}")
        return (patch.to(device=q.device, dtype=q.dtype),) + tuple(inputs[1:])
    return hook


def answer_text(model, x, question):
    text = model.predict(x, question)
    return text.split("Short answer:")[-1].strip().replace("</s>", "").replace("<pad>", "").strip()


def normalize(s):
    s = str(s).lower().strip().split("long answer:")[0].split("\n")[0]
    for ch in [".", ",", "?", "!", "'", "’"]:
        s = s.replace(ch, "")
    return " ".join(s.split())


def matches(pred, answer):
    p, c = normalize(pred), normalize(answer)
    if not c:
        return False
    return p == c or (c in p and len(p) <= len(c) + 6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image-root", default="pip/prelim/data_5000/images/pgd")
    ap.add_argument("--q-tokens", default="pipbench/results/q_tokens_pgd20")
    ap.add_argument("--lvlm-root", default="huggingface_model")
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--out", default="pipbench/results/q_token_oracle20")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()

    os.environ.setdefault("PIP_DTYPE", "bf16")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(a.device)
    model = InstructBlip_PIP(a.lvlm_root, "vicuna-7b", attack_position="llm").to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    pairs = json.load(open(Path(a.q_tokens) / "pairs.json"))["pairs"][:a.limit]
    tf = transforms.Compose([
        transforms.Resize((224, 224), interpolation=InterpolationMode.BICUBIC),
        transforms.ToTensor(),
    ])

    def image(iid, folder):
        path = Path(a.image_root) / folder / f"{iid}.png"
        return tf(Image.open(path).convert("RGB"))[None].to(device)

    def q(iid, folder):
        with np.load(Path(a.q_tokens) / f"{iid}_{folder}.npz") as z:
            return torch.tensor(z["q_tokens"], dtype=torch.float32)

    rows = []
    for i, p in enumerate(pairs):
        iid = p["image_id"]
        xc, xa = image(iid, "clean"), image(iid, "adv")
        qc, qa = q(iid, "clean"), q(iid, "adv")
        enabled = [False]
        handle = model.model.language_projection.register_forward_pre_hook(
            prehook_replace_q(qc, enabled), with_kwargs=False
        )
        try:
            adv_pred = answer_text(model, xa, p["question"])
            enabled[0] = True
            oracle_pred = answer_text(model, xa, p["question"])
            clean_patched_pred = answer_text(model, xc, p["question"])
            enabled[0] = False
        finally:
            handle.remove()

        enabled = [True]
        handle = model.model.language_projection.register_forward_pre_hook(
            prehook_replace_q(qa, enabled), with_kwargs=False
        )
        try:
            advq_clean_pred = answer_text(model, xc, p["question"])
        finally:
            handle.remove()

        clean_pred = answer_text(model, xc, p["question"])
        rows.append({
            "image_id": iid,
            "question": p["question"],
            "clean_answer": p["clean_answer"],
            "adv_answer": p["adv_answer"],
            "adv_pred": adv_pred,
            "oracle_pred": oracle_pred,
            "clean_patched_pred": clean_patched_pred,
            "advq_clean_pred": advq_clean_pred,
            "clean_pred": clean_pred,
        })
        if (i + 1) % 5 == 0:
            print(f"evaluated {i+1}/{len(pairs)}", flush=True)

    ok = [r for r in rows if matches(r["adv_pred"], r["adv_answer"])]
    oracle_rec = sum(matches(r["oracle_pred"], r["clean_answer"]) for r in ok)
    clean_patch_keep = sum(matches(r["clean_patched_pred"], r["clean_answer"]) for r in rows)
    clean_base = sum(matches(r["clean_pred"], r["clean_answer"]) for r in rows)
    advq_flip = sum(matches(r["advq_clean_pred"], r["adv_answer"]) for r in rows)
    summary = {
        "n": len(rows),
        "n_attacked": len(ok),
        "oracle_recovery": oracle_rec / max(1, len(ok)),
        "clean_patch_keep": clean_patch_keep / max(1, len(rows)),
        "clean_baseline_accuracy": clean_base / max(1, len(rows)),
        "advq_clean_flip_to_adv_answer": advq_flip / max(1, len(rows)),
    }
    json.dump({"args": vars(a), "summary": summary, "rows": rows},
              open(out / "q_token_oracle_log.json", "w"), indent=2)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
