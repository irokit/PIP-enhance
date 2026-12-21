#!/usr/bin/env python3
"""Extract recipient-preserving four-condition QICD features.

For each paired image we run the LLM with the *same recipient image tokens* but
swap only the Q-Former query content at the language_projection input:

  clean     : clean image + clean Q
  adv       : adversarial image + adversarial Q
  restore   : adversarial image + clean Q
  induce    : clean image + adversarial Q
  controls  : norm-matched random direction and clean-Q swap

For every condition we cache the PIP attention vector and detector margin, plus
the raw Q token descriptor.  This gives the detector a genuine counterfactual
signal: the recipient changes while Q stays fixed, or vice versa.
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
from joint_q_subspace import TorchDetector, att_vector  # noqa: E402
from q_token_oracle import prehook_replace_q  # noqa: E402
from qicd import features, norm_match  # noqa: E402


def load_pairs(root):
    data = json.load(open(Path(root) / "pairs.json"))
    return data["pairs"]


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


@torch.no_grad()
def extract_condition(model, det, x, q, question, device):
    inputs = model._build_inputs(x, question)
    q_t = torch.tensor(q, dtype=torch.float32, device=device)[None]
    enabled = [True]
    handle = model.model.language_projection.register_forward_pre_hook(
        prehook_replace_q(q_t, enabled), with_kwargs=False
    )
    try:
        out = model.model.generate(
            **inputs, max_new_tokens=2,
            output_attentions=True, output_hidden_states=True,
            output_scores=True, return_dict_in_generate=True,
            return_legacy_cache=True,
        )
    finally:
        handle.remove()
    # PIP uses attention of the first generated token to the 32 image tokens.
    steps = out.attentions
    if len(steps) < 2:
        raise RuntimeError("generate did not return two decoder steps")
    # torch.cat -> (layer, head, batch, query, key); squeeze batch dimension.
    a = torch.cat(steps[1], dim=0).squeeze(2)[:, :, :32].float().cpu().numpy()
    att = a.reshape(-1).astype(np.float32)
    margin = det.margin(torch.tensor(att, device=det.mean.device)[None])
    return {
        "att": att.astype(np.float32),
        "margin": float(margin),
        "qfeat": features(q).astype(np.float32)[0],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", default="pipbench/results/q_tokens_pgd_val100")
    ap.add_argument("--image-root", default="pip/prelim/data_5000/images/pgd")
    ap.add_argument("--detector", default="pip/prelim/detectors/pip_attention.npz")
    ap.add_argument("--lvlm-root", default="huggingface_model")
    ap.add_argument("--probe", default="Is there a clock?")
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--out", default="pipbench/results/qicd_online_fourcond")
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
    rng = np.random.default_rng(42)
    qc_all = np.stack([load_q(a.tokens, p, "clean") for p in pairs])
    qa_all = np.stack([load_q(a.tokens, p, "adv") for p in pairs])
    d_all = qa_all - qc_all
    rand_all = norm_match(rng.normal(size=d_all.shape), d_all)
    perm = rng.permutation(len(pairs))

    rows = []
    for i, p in enumerate(pairs):
        iid = p["image_id"]
        xc = load_image(a.image_root, iid, "clean", device)
        xa = load_image(a.image_root, iid, "adv", device)
        qc, qa = qc_all[i], qa_all[i]
        conditions = {
            "clean": (xc, qc),
            "adv": (xa, qa),
            "restore": (xa, qc),
            "induce": (xc, qa),
            "random": (xc, qc + rand_all[i]),
            "clean_swap": (xc, qc_all[perm[i]]),
        }
        row = {"image_id": iid}
        for name, (x, q) in conditions.items():
            row[name] = extract_condition(model, det, x, q, a.probe, device)
        rows.append(row)
        if (i + 1) % 10 == 0:
            print(f"extracted {i+1}/{len(pairs)}", flush=True)

    np.savez_compressed(out / "fourcond.npz", rows=np.array(rows, dtype=object), allow_pickle=True)
    json.dump({"args": vars(a), "n": len(rows)}, open(out / "fourcond_meta.json", "w"), indent=2)
    print(json.dumps({"n": len(rows), "out": str(out)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
