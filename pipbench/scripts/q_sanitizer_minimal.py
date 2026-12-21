#!/usr/bin/env python3
"""Minimal experiment: paired adversarial-to-clean Q-Former mapping.

Uses cached visual_hidden (768-d, one vector per image) as a conservative
proxy for the 32 Q query tokens. It trains PCA+ridge on successful training
pairs and injects the predicted clean Q at language_projection via a forward
hook. No detector gating yet; that is the next minimal extension.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.linear_model import Ridge
from torchvision import transforms
from torchvision.transforms.functional import InterpolationMode

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "pip"))
sys.path.insert(0, str(ROOT / "pipbench" / "scripts"))
from models import InstructBlip_PIP  # noqa: E402


class QSanitizer:
    def __init__(self, k=32, alpha=1.0, scale=1.0):
        self.k, self.alpha, self.scale = k, alpha, scale

    def fit(self, qa, qc):
        self.mean_a_ = qa.mean(0)
        self.mean_c_ = qc.mean(0)
        A, C = qa - self.mean_a_, qc - self.mean_c_
        self.pca_ = None
        self.ridge_ = Ridge(alpha=self.alpha).fit(A, C)
        return self

    def sanitize(self, qadv, qclean):
        qa = np.asarray(qadv, dtype=np.float32).reshape(1, -1)
        qc = np.asarray(qclean, dtype=np.float32).reshape(1, -1)
        pred = self.ridge_.predict(qa - self.mean_a_)
        if self.scale != 1.0:
            pred = self.mean_c_ + self.scale * (pred - self.mean_c_)
        # Teacher-forcing variant: mix predicted and true clean Q for a diagnostic.
        return pred[0], qc[0]


def add_hook(model, sanitized_q, enabled):
    proj = model.model.language_projection

    def hook(module, inp, output):
        if not enabled[0]:
            return output
        q = torch.as_tensor(sanitized_q, dtype=proj.weight.dtype, device=proj.weight.device)
        q = q.reshape(1, 768).expand(32, -1)
        return torch.nn.functional.linear(q, proj.weight, proj.bias)[None]

    return proj.register_forward_hook(hook, with_kwargs=False)


def answer_text(model, x, question):
    text = model.predict(x, question)
    return text.split("Short answer:")[-1].strip().replace("</s>", "").replace("<pad>", "").strip()


def normalize(s):
    s = str(s).lower().strip().split("long answer:")[0].split("\n")[0]
    s = s.replace(".", "").replace(",", "").replace("?", "")
    return " ".join(s.split())


def is_recovered(pred, clean):
    p, c = normalize(pred), normalize(clean)
    return p == c or (c in p and len(p) <= len(c) + 6)


def load_pairs(meta):
    out = []
    for m in meta:
        if m.get("attack_success") is not True:
            continue
        a, b = str(m.get("answer_before") or ""), str(m.get("answer_after") or "")
        if "Short answer:" not in a or "Short answer:" not in b:
            continue
        q = a.split("Short answer:")[0].replace("Question:", "").strip()
        out.append({"image_id": m["image_id"], "split": m.get("split"), "question": q,
                    "clean": a.split("Short answer:")[-1].strip(),
                    "adv": b.split("Short answer:")[-1].strip()})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image-root", default="pip/prelim/data_5000/images/pgd")
    ap.add_argument("--features", default="pip/prelim/data_5000/features/pgd")
    ap.add_argument("--meta", default="pip/prelim/data_5000/pgd_meta.json")
    ap.add_argument("--lvlm-root", default="huggingface_model")
    ap.add_argument("--question", default="What is in this image?")
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--k", type=int, default=32)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--out", default="pipbench/results/q_sanitizer_pgd")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()

    os.environ.setdefault("PIP_DTYPE", "bf16")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    device = torch.device(a.device)
    model = InstructBlip_PIP(a.lvlm_root, "vicuna-7b", attack_position="llm").to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    pairs = load_pairs(json.load(open(a.meta)))
    train = [p for p in pairs if p["split"] == "train"][:a.limit]
    test = [p for p in pairs if p["split"] == "val"][:a.limit]
    tf = transforms.Compose([
        transforms.Resize((224, 224), interpolation=InterpolationMode.BICUBIC),
        transforms.ToTensor(),
    ])

    def img(iid, folder):
        return tf(Image.open(Path(a.image_root) / folder / f"{iid}.png").convert("RGB"))[None].to(device)

    def qfeat(iid, folder):
        with np.load(Path(a.features) / f"{iid}_{folder}.npz") as d:
            return d["visual_hidden"].astype(np.float32)

    qa = np.stack([qfeat(p["image_id"], "adv") for p in train])
    qc = np.stack([qfeat(p["image_id"], "clean") for p in train])
    sanitizer = QSanitizer(k=a.k, alpha=a.alpha, scale=a.scale).fit(qa, qc)

    rows = []
    for p in test:
        iid = p["image_id"]
        xc, xa = img(iid, "clean"), img(iid, "adv")
        adv_pred = answer_text(model, xa, p["question"])
        clean_pred = answer_text(model, xc, p["question"])
        qsan_pred, qsan_oracle = sanitizer.sanitize(qfeat(iid, "adv"), qfeat(iid, "clean"))
        enabled = [True]
        hook = add_hook(model, qsan_pred, enabled)
        try:
            san_pred = answer_text(model, xa, p["question"])
        finally:
            hook.remove()
        hook = add_hook(model, qsan_oracle, enabled)
        try:
            oracle_pred = answer_text(model, xa, p["question"])
        finally:
            hook.remove()
        rows.append({"image_id": iid, "clean_answer": p["clean"],
                     "adv_answer": p["adv"], "adv_pred": adv_pred,
                     "san_pred": san_pred, "oracle_pred": oracle_pred,
                     "clean_pred": clean_pred})

    ok = [r for r in rows if r["adv_pred"] == r["adv_answer"]]
    rec = sum(is_recovered(r["san_pred"], r["clean_answer"]) for r in ok)
    clean_acc = sum(is_recovered(r["clean_pred"], r["clean_answer"]) for r in rows)
    oracle_rec = sum(is_recovered(r["oracle_pred"], r["clean_answer"]) for r in ok)
    summary = {"n": len(rows), "n_successful": len(ok),
               "exact_recovery": rec / max(1, len(ok)),
               "oracle_recovery": oracle_rec / max(1, len(ok)),
               "clean_exact_accuracy": clean_acc / max(1, len(rows))}
    json.dump({"args": vars(a), "summary": summary, "rows": rows},
              open(out / "q_sanitizer_log.json", "w"), indent=2)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
