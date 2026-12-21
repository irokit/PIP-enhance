#!/usr/bin/env python3
"""Extract matched Q-Former tokens for both InstructBLIP architectures.

The original q_tokens_pgd_val100 cache was extracted with the Vicuna pipeline.
It cannot be reused for Flan-T5-XL because the instruction tokenization and
Q-Former conditioning differ; its cosine similarity with direct Flan Q tokens
was only ~0.03.  This script creates architecture-matched clean/adv Q pairs.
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
from qicd_adaptive_attack import load_image  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-pairs", default="pipbench/results/q_tokens_pgd_val100/pairs.json")
    ap.add_argument("--images", default="pip/prelim/data_5000/images/pgd")
    ap.add_argument("--lvlm", choices=["flan-t5-xl", "vicuna-7b"], required=True)
    ap.add_argument("--lvlm-root", default="huggingface_model")
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()

    os.environ.setdefault("PIP_DTYPE", "bf16")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(a.device)
    model = InstructBlip_PIP(a.lvlm_root, a.lvlm, attack_position="llm").to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    nq = int(model.model.query_tokens.shape[1])

    source = json.load(open(a.source_pairs))["pairs"][:a.limit]
    rows = []
    with torch.no_grad():
        for i, p in enumerate(source):
            iid = p["image_id"]
            row = dict(p)
            for label, folder in [("clean", "clean"), ("adv", "adv")]:
                x = load_image(Path(a.images) / folder / f"{iid}.png", device)
                inputs = model._build_inputs(x, p["question"])
                pixel_values = inputs["pixel_values"]
                image_embeds = model.model.vision_model(pixel_values=pixel_values, return_dict=True)[0]
                image_attention_mask = torch.ones(
                    image_embeds.shape[:-1], dtype=torch.long, device=image_embeds.device)
                query_tokens = model.model.query_tokens.expand(image_embeds.shape[0], -1, -1)
                query_attention_mask = torch.ones(
                    query_tokens.shape[:-1], dtype=torch.long, device=image_embeds.device)
                qformer_attention_mask = torch.cat(
                    [query_attention_mask, inputs["qformer_attention_mask"]], dim=1)
                qout = model.model.qformer(
                    input_ids=inputs["qformer_input_ids"],
                    attention_mask=qformer_attention_mask,
                    query_embeds=query_tokens,
                    encoder_hidden_states=image_embeds,
                    encoder_attention_mask=image_attention_mask,
                    return_dict=True,
                )
                q = qout.last_hidden_state[:, :nq, :][0].float().cpu().numpy()
                if q.shape != (nq, 768):
                    raise RuntimeError(f"unexpected q shape {q.shape}")
                relpath = f"{iid}_{label}.npz"
                np.savez_compressed(out / relpath, q_tokens=q.astype(np.float32))
                row[f"{label}_path"] = relpath
            rows.append(row)
            if (i + 1) % 10 == 0:
                print(f"extracted {i+1}/{len(source)}", flush=True)

    payload = {"args": vars(a), "nq": nq, "pairs": rows}
    json.dump(payload, open(out / "pairs.json", "w"), indent=2)
    print(json.dumps({"n": len(rows), "out": str(out), "nq": nq}, indent=2), flush=True)


if __name__ == "__main__":
    main()
