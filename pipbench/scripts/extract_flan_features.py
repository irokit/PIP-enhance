#!/usr/bin/env python3
"""Extract Flan-T5-XL专用的 clean/adv 表征，用于跨模型 detector。

保存三类特征：
- flan_cross_attention: 24层 x 32头 x 32 image token -> 24576
- flan_visual_hidden: Q-Former 32 query token 的均值 -> 768
- flan_q_proj_last: T5 encoder 中 32 个 image token 的最终隐藏均值 -> 2048

Q patch 实验将使用 flan_q_proj_last，和 language_projection hook 注入位置一致。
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


def build_decoder_ids(model, input_ids):
    return torch.full(
        (input_ids.shape[0], 1),
        model.model.generation_config.decoder_start_token_id,
        dtype=torch.long,
        device=input_ids.device,
    )


def extract_one(model, x, question):
    inputs = model._build_inputs(x, question)
    batch = dict(inputs)
    batch["decoder_input_ids"] = build_decoder_ids(model, inputs["input_ids"])
    out = model.model(
        **batch,
        output_attentions=True,
        output_hidden_states=True,
        return_dict=True,
    )
    nq = model.model.query_tokens.shape[1]
    lm = out.language_model_outputs

    # cross_attentions[layer]: [B, heads, decoder_len, encoder_len]
    cross = torch.stack([a[:, :, 0, :] for a in lm.cross_attentions], dim=0)
    att = cross[:, :, :, :nq].float().cpu().numpy()

    q = out.qformer_outputs.last_hidden_state[:, :nq, :].float().cpu().numpy()
    q_proj = lm.encoder_hidden_states[-1][:, :nq, :].float().cpu().numpy()
    v = out.vision_outputs.last_hidden_state.float().cpu().numpy()
    return {
        "flan_cross_attention": att.astype(np.float32),
        "flan_visual_hidden": q[0].mean(0).astype(np.float32),
        "flan_q_proj_last": q_proj[0].mean(0).astype(np.float32),
        "flan_vision_encoder_hidden": v[0].mean(0).astype(np.float32),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean-root", default="pip/prelim/data_5000/images/pgd/clean")
    ap.add_argument("--adv-root", default="pip/prelim/data_5000/images/pgd/adv")
    ap.add_argument("--answers", default="pip/prelim/data_5000/pgd_meta.json")
    ap.add_argument("--ids-from", default="pip/prelim/data_5000/feature_meta.json")
    ap.add_argument("--probe", default="Is there a clock?")
    ap.add_argument("--lvlm-root", default="huggingface_model")
    ap.add_argument("--out", default="pipbench/results/flan_t5_xl_features")
    ap.add_argument("--train-limit", type=int, default=300)
    ap.add_argument("--test-limit", type=int, default=100)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()

    os.environ.setdefault("PIP_DTYPE", "bf16")
    torch.manual_seed(42)
    device = torch.device(a.device)
    model = InstructBlip_PIP(a.lvlm_root, "flan-t5-xl", attack_position="llm").to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    meta = json.load(open(a.answers))
    succ = {m["image_id"] for m in meta if m.get("attack_success")}
    split_of = {m["image_id"]: m["split"] for m in json.load(open(a.ids_from))}
    ids_by = {"train": [], "test": []}
    for m in json.load(open(a.ids_from)):
        s = m.get("split")
        iid = m["image_id"]
        if s in ids_by and iid in succ and iid not in ids_by[s]:
            ids_by[s].append(iid)
    ids_by["train"] = ids_by["train"][: a.train_limit]
    ids_by["test"] = ids_by["test"][: a.test_limit]

    out = Path(a.out)
    (out / "features").mkdir(parents=True, exist_ok=True)
    tf = transforms.Compose([
        transforms.Resize((224, 224), interpolation=InterpolationMode.BICUBIC),
        transforms.ToTensor(),
    ])

    rows = []
    for s, ids in ids_by.items():
        for n, iid in enumerate(ids):
            ok = True
            for folder, lab in [("clean", "clean"), ("adv", "adv")]:
                p = Path(a.clean_root if lab == "clean" else a.adv_root) / f"{iid}.png"
                if not p.exists():
                    ok = False
                    break
                x = tf(Image.open(p).convert("RGB"))[None].to(device)
                with torch.no_grad():
                    feats = extract_one(model, x, a.probe)
                feats["label"] = np.array(int(lab == "adv"))
                np.savez_compressed(out / "features" / f"{iid}_{lab}.npz", **feats)
            if ok:
                rows.append({"image_id": iid, "split": s})
            if (n + 1) % 50 == 0:
                print(s, n + 1, "/", len(ids), flush=True)

    json.dump(rows, open(out / "feature_meta.json", "w"), indent=2)
    print("cached", len(rows), flush=True)


if __name__ == "__main__":
    main()
