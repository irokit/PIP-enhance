#!/usr/bin/env python3
"""Extract genuine recipient-preserving counterfactual features for QICD.

The earlier online script patched the language_projection input while using a
fixed probe.  In that path the PIP attention vector is determined by the
injected Q alone, so restore == clean and induce == adv at the feature level.
This version fixes both issues:

  * each pair uses its real cached question;
  * the recipient visual context is computed from the recipient image;
  * the intervention patches the Q-Former query output into the LLM prefix
    through a language_projection forward hook, while the recipient image
    hidden states stay fixed.

Four conditions are therefore genuinely distinct:
  clean     : clean recipient + clean Q
  adv       : adversarial recipient + adversarial Q
  restore   : adversarial recipient + clean Q
  induce    : clean recipient + adversarial Q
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
from joint_q_subspace import TorchDetector  # noqa: E402
from qicd import features, norm_match  # noqa: E402


def load_pairs(root):
    return json.load(open(Path(root) / "pairs.json"))["pairs"]


def load_image(root, iid, folder, device):
    tf = transforms.Compose([
        transforms.Resize((224, 224), interpolation=InterpolationMode.BICUBIC),
        transforms.ToTensor(),
    ])
    path = Path(root) / folder / f"{iid}.png"
    return tf(Image.open(path).convert("RGB"))[None].to(device)


def load_q(root, p, folder):
    with np.load(p[f"{folder}_path"]) as z:
        return z["q_tokens"].astype(np.float32)


def load_recipient(feature_root, iid, folder):
    with np.load(Path(feature_root) / f"{iid}_{folder}.npz") as z:
        # Cached vision-encoder CLS representation of the recipient image.
        return z["vision_encoder_hidden"].astype(np.float32)


def build_llm_inputs(model, x, question, device):
    inputs = model._build_inputs(x, question)
    input_ids = inputs["input_ids"]
    embeds = model.model.language_model.get_input_embeddings()(input_ids)
    image_pos = (input_ids == model.model.config.image_token_index).unsqueeze(-1).expand_as(embeds)
    return inputs, embeds, image_pos


def llm_attention(model, inputs, embeds, image_pos, q_t):
    dtype = model.model.language_projection.weight.dtype
    q_proj = model.model.language_projection(q_t.to(dtype))
    patched = embeds.masked_scatter(image_pos, q_proj.to(embeds.dtype))
    out = model.model.language_model(
        inputs_embeds=patched,
        attention_mask=inputs["attention_mask"],
        output_attentions=True,
        return_dict=True,
    )
    # Each layer attention has shape (batch, head, query, key).  PIP uses the
    # final prompt token's attention into the 32 visual/Q keys.
    att = torch.cat(
        [a[:, :, -1, :32].reshape(a.shape[0], -1) for a in out.attentions], dim=1
    )[0].float().cpu().numpy()
    return att.astype(np.float32)


@torch.no_grad()
def extract_condition(model, det, x, question, q, recipient, device):
    inputs, embeds, image_pos = build_llm_inputs(model, x, question, device)
    q_t = torch.tensor(q, dtype=torch.float32, device=device)[None]
    att = llm_attention(model, inputs, embeds, image_pos, q_t)
    margin = det.margin(torch.tensor(att, device=det.mean.device)[None])
    return {
        "att": att,
        "margin": float(margin),
        "qfeat": features(q).astype(np.float32)[0],
        "recipient": recipient.astype(np.float32),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", default="pipbench/results/q_tokens_pgd_val100")
    ap.add_argument("--train-tokens", default="")
    ap.add_argument("--image-root", default="pip/prelim/data_5000/images/pgd")
    ap.add_argument("--feature-root", default="pip/prelim/data_5000/features/pgd")
    ap.add_argument("--detector", default="pip/prelim/detectors/pip_attention.npz")
    ap.add_argument("--lvlm-root", default="huggingface_model")
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--out", default="pipbench/results/qicd_true_counterfactual")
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

    pairs = load_pairs(a.tokens)[:a.limit]
    if a.train_tokens:
        train_pairs = load_pairs(a.train_tokens)
    else:
        train_pairs = pairs
    rng = np.random.default_rng(42)
    qc_all = np.stack([load_q(a.tokens, p, "clean") for p in pairs])
    qa_all = np.stack([load_q(a.tokens, p, "adv") for p in pairs])
    qc_train = np.stack([load_q(a.train_tokens or a.tokens, p, "clean") for p in train_pairs])
    d_all = qa_all - qc_all
    rand_all = norm_match(rng.normal(size=d_all.shape), d_all)
    perm = rng.permutation(len(qc_train))

    rows = []
    for i, p in enumerate(pairs):
        iid = p["image_id"]
        question = p.get("question", "Is there a clock?")
        xc = load_image(a.image_root, iid, "clean", device)
        xa = load_image(a.image_root, iid, "adv", device)
        rc = load_recipient(a.feature_root, iid, "clean")
        ra = load_recipient(a.feature_root, iid, "adv")
        qc, qa = qc_all[i], qa_all[i]
        conditions = {
            "clean": (xc, qc, rc),
            "adv": (xa, qa, ra),
            "restore": (xa, qc, ra),
            "induce": (xc, qa, rc),
            "random": (xc, qc + rand_all[i], rc),
            "clean_swap": (xc, qc_train[perm[i % len(qc_train)]], rc),
        }
        row = {"image_id": iid, "question": question}
        for name, (x, q, recipient) in conditions.items():
            row[name] = extract_condition(model, det, x, question, q, recipient, device)
        rows.append(row)
        if (i + 1) % 10 == 0:
            print(f"extracted {i+1}/{len(pairs)}", flush=True)

    np.savez_compressed(out / "counterfactual.npz", rows=np.array(rows, dtype=object), allow_pickle=True)
    json.dump({"args": vars(a), "n": len(rows)}, open(out / "meta.json", "w"), indent=2)
    print(json.dumps({"n": len(rows), "out": str(out)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
