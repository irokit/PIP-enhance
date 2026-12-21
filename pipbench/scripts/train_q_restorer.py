#!/usr/bin/env python3
"""Train a shared token-wise restorer g_theta(Q_a) -> Q_c and evaluate answer recovery.

Two restorers:
  linear: Q + Linear(768, 768)
  mlp:    Q + LayerNorm -> Linear(768, 1024) -> GELU -> Linear(1024, 768)

The same network is applied independently to each of the 32 Q-Former query tokens.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms
from torchvision.transforms.functional import InterpolationMode

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "pip"))
from models import InstructBlip_PIP  # noqa: E402
from q_token_oracle import prehook_replace_q, answer_text, matches  # noqa: E402


class Restorer(nn.Module):
    def __init__(self, kind="linear", hidden=512):
        super().__init__()
        self.kind = kind
        if kind == "linear":
            self.net = nn.Linear(768, 768)
        elif kind == "mlp":
            self.net = nn.Sequential(
                nn.LayerNorm(768),
                nn.Linear(768, hidden),
                nn.GELU(),
                nn.Linear(hidden, 768),
            )
        else:
            raise ValueError(kind)
        last = self.net[-1] if kind == "mlp" else self.net
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)

    def forward(self, q):
        return q + self.net(q)


def load_q(root, iid, folder):
    with np.load(Path(root) / f"{iid}_{folder}.npz") as z:
        return torch.tensor(z["q_tokens"], dtype=torch.float32)


def train(model, pairs, root, epochs, lr, identity_weight, batch_size=16, seed=42, norm_weight=1.0, pair_weight=0.0):
    torch.manual_seed(seed)
    qa = torch.stack([load_q(root, p["image_id"], "adv") for p in pairs])
    qc = torch.stack([load_q(root, p["image_id"], "clean") for p in pairs])
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    for ep in range(epochs):
        perm = torch.randperm(len(qa))
        total = 0.0
        for start in range(0, len(qa), batch_size):
            idx = perm[start:start + batch_size]
            a, c = qa[idx], qc[idx]
            pred_a, pred_c = model(a), model(c)
            loss = (pred_a - c).pow(2).mean() + identity_weight * (pred_c - c).pow(2).mean()
            if pair_weight > 0:
                # Preserve the paired displacement direction while reducing its magnitude.
                loss = loss + pair_weight * ((pred_a - pred_c) - (a - c)).pow(2).mean()
            # Preserve the Q-Former activation scale; otherwise the LLM sees an
            # out-of-distribution visual prefix even when directions improve.
            if norm_weight > 0:
                na = pred_a.pow(2).sum(-1).mean()
                nc = pred_c.pow(2).sum(-1).mean()
                na_ref = a.pow(2).sum(-1).mean()
                nc_ref = c.pow(2).sum(-1).mean()
                # Relative MSE is scale-stable and avoids explosive gradients.
                loss = loss + norm_weight * (((na / na_ref.detach() - 1) ** 2) + ((nc / nc_ref.detach() - 1) ** 2))
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(idx)
        if (ep + 1) % 5 == 0 or ep == 0:
            print(f"epoch {ep+1}/{epochs} loss={total/len(qa):.6f}", flush=True)


@torch.no_grad()
def evaluate(model, lvlm, pairs, image_root, q_root, limit, device):
    model = model.to(device).eval()
    tf = transforms.Compose([
        transforms.Resize((224, 224), interpolation=InterpolationMode.BICUBIC),
        transforms.ToTensor(),
    ])

    def image(iid, folder):
        path = Path(image_root) / folder / f"{iid}.png"
        return tf(Image.open(path).convert("RGB"))[None].to(device)

    rows = []
    for p in pairs[:limit]:
        iid = p["image_id"]
        xa = image(iid, "adv")
        qa = load_q(q_root, iid, "adv").unsqueeze(0)
        qsan = model(qa.to(device))
        enabled = [True]
        handle = lvlm.model.language_projection.register_forward_pre_hook(
            prehook_replace_q(qsan, enabled), with_kwargs=False
        )
        try:
            san_pred = answer_text(lvlm, xa, p["question"])
        finally:
            handle.remove()
        adv_pred = answer_text(lvlm, xa, p["question"])
        rows.append({
            "image_id": iid,
            "clean_answer": p["clean_answer"],
            "adv_answer": p["adv_answer"],
            "adv_pred": adv_pred,
            "san_pred": san_pred,
        })
    ok = [r for r in rows if matches(r["adv_pred"], r["adv_answer"])]
    rec = sum(matches(r["san_pred"], r["clean_answer"]) for r in ok)
    return {
        "n": len(rows),
        "n_attacked": len(ok),
        "recovery": rec / max(1, len(ok)),
        "rows": rows,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-tokens", default="pipbench/results/q_tokens_pgd_train100")
    ap.add_argument("--eval-tokens", default="pipbench/results/q_tokens_pgd_val50")
    ap.add_argument("--image-root", default="pip/prelim/data_5000/images/pgd")
    ap.add_argument("--lvlm-root", default="huggingface_model")
    ap.add_argument("--kind", choices=["linear", "mlp"], default="linear")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--identity-weight", type=float, default=0.2)
    ap.add_argument("--norm-weight", type=float, default=1.0)
    ap.add_argument("--pair-weight", type=float, default=0.0)
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument("--out", default="pipbench/results/q_restorer_linear")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()

    os.environ.setdefault("PIP_DTYPE", "bf16")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(a.device)

    train_pairs = json.load(open(Path(a.train_tokens) / "pairs.json"))["pairs"]
    eval_pairs = json.load(open(Path(a.eval_tokens) / "pairs.json"))["pairs"]
    restorer = Restorer(a.kind).to("cpu")
    train(restorer, train_pairs, a.train_tokens, a.epochs, a.lr, a.identity_weight,
          norm_weight=a.norm_weight, pair_weight=a.pair_weight)
    torch.save({"state": restorer.state_dict(), "args": vars(a)}, out / "restorer.pt")

    lvlm = InstructBlip_PIP(a.lvlm_root, "vicuna-7b", attack_position="llm").to(device).eval()
    for p in lvlm.parameters():
        p.requires_grad_(False)
    result = evaluate(restorer, lvlm, eval_pairs, a.image_root, a.eval_tokens, a.limit, device)
    summary = {k: v for k, v in result.items() if k != "rows"}
    json.dump({"args": vars(a), "summary": summary, "rows": result["rows"]},
              open(out / "restorer_eval.json", "w"), indent=2)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
