#!/usr/bin/env python3
"""Cache full Q-Former query tokens (32 x 768) for paired clean/adv images.

The earlier feature cache stored only q[0].mean(0); this script preserves the
token sequence needed for true token-level causal intervention.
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


def load_pairs(meta, split):
    out = []
    for m in meta:
        if m.get("split") != split or m.get("attack_success") is not True:
            continue
        before, after = str(m.get("answer_before") or ""), str(m.get("answer_after") or "")
        if "Short answer:" not in before or "Short answer:" not in after:
            continue
        question = before.split("Short answer:")[0].replace("Question:", "").strip()
        out.append({
            "image_id": m["image_id"],
            "question": question,
            "clean_answer": before.split("Short answer:")[-1].strip(),
            "adv_answer": after.split("Short answer:")[-1].strip(),
        })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image-root", default="pip/prelim/data_5000/images/pgd")
    ap.add_argument("--meta", default="pip/prelim/data_5000/pgd_meta.json")
    ap.add_argument("--lvlm-root", default="huggingface_model")
    ap.add_argument("--split", default="val")
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--out", default="pipbench/results/q_tokens_pgd")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()

    os.environ.setdefault("PIP_DTYPE", "bf16")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(a.device)
    model = InstructBlip_PIP(a.lvlm_root, "vicuna-7b", attack_position="llm").to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    nq = int(model.model.query_tokens.shape[1])
    print(f"query_tokens={nq}", flush=True)

    tf = transforms.Compose([
        transforms.Resize((224, 224), interpolation=InterpolationMode.BICUBIC),
        transforms.ToTensor(),
    ])

    def image(iid, folder):
        path = Path(a.image_root) / folder / f"{iid}.png"
        return tf(Image.open(path).convert("RGB"))[None].to(device)

    pairs = load_pairs(json.load(open(a.meta)), a.split)[:a.limit]
    rows = []
    with torch.no_grad():
        for i, p in enumerate(pairs):
            entry = dict(p)
            for folder, label in [("clean", "clean"), ("adv", "adv")]:
                inputs = model._build_inputs(image(p["image_id"], folder), p["question"])
                fwd = model.model(**inputs, output_hidden_states=True, return_dict=True)
                q = fwd.qformer_outputs.last_hidden_state[:, :nq, :].float().cpu().numpy()
                if q.shape != (1, nq, 768):
                    raise RuntimeError(f"unexpected q shape {q.shape}")
                path = out / f"{p['image_id']}_{label}.npz"
                np.savez_compressed(path, q_tokens=q[0].astype(np.float32))
                entry[f"{label}_path"] = str(path)
            rows.append(entry)
            if (i + 1) % 5 == 0:
                print(f"extracted {i+1}/{len(pairs)}", flush=True)

    json.dump({"args": vars(a), "pairs": rows}, open(out / "pairs.json", "w"), indent=2)
    print(json.dumps({"n": len(rows), "out": str(out)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
