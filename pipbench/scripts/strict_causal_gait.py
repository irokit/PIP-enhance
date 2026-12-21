#!/usr/bin/env python3
"""Strict causal gait audit for InstructBLIP.

Protocol (aligned with the released AdverStep detector):
  - For each image, greedily generate its own answer z.
  - Use z as the fixed self-target and run 2 gradient steps on the image.
  - Record loss, gradient norm, gradient cosine, masked-loss delta.
  - Cache Q-Former visual queries Q and run the same self-targeted dynamics at
    the Q bottleneck by injecting Q into LLM image-token positions.
  - Four-condition causal test at the bottleneck:
      clean image + clean Q, adv image + adv Q,
      restore (adv image + clean Q), induce (clean image + adv Q).

The clean/adv image pairing and the self-target are recorded for auditability.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score
from torchvision import transforms
from torchvision.transforms.functional import InterpolationMode

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "pip"))
from models import InstructBlip_PIP  # noqa: E402


class PairDataset:
    def __init__(self, clean_root, adv_root, answers, ids_from, split, limit, successful_only=True):
        records = json.load(open(answers))
        record_map = {m["image_id"]: m for m in records}
        meta = json.load(open(ids_from))
        seen = []
        for m in meta:
            iid = m["image_id"]
            if m.get("split") != split or iid in seen:
                continue
            if successful_only and not record_map.get(iid, {}).get("attack_success", False):
                continue
            cp = Path(clean_root) / f"{iid}.png"
            ap = Path(adv_root) / f"{iid}.png"
            if cp.exists() and ap.exists() and iid in record_map:
                seen.append(iid)
        self.items = seen[:limit] if limit else seen
        self.clean_root = Path(clean_root)
        self.adv_root = Path(adv_root)
        self.tf = transforms.Compose([
            transforms.Resize((224, 224), interpolation=InterpolationMode.BICUBIC),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        iid = self.items[i]
        xc = self.tf(Image.open(self.clean_root / f"{iid}.png").convert("RGB"))
        xa = self.tf(Image.open(self.adv_root / f"{iid}.png").convert("RGB"))
        return iid, xc, xa


def build_inputs(model, x, question):
    if x.ndim == 3:
        x = x[None]
    return model._build_inputs(x, question)


@torch.no_grad()
def generate_self_target(model, x, question):
    text = model.predict(x[None] if x.ndim == 3 else x, question)
    ans = text.split("Short answer:")[-1].strip()
    # InstructBLIP greedy generation ends with EOS/pad; remove artifacts.
    ans = ans.replace("</s>", "").replace("<pad>", "").strip()
    return ans


def cache_q(model, x, question):
    out = model.model(**build_inputs(model, x, question), return_dict=True)
    nq = model.model.query_tokens.shape[1]
    return out.qformer_outputs.last_hidden_state[:, :nq, :].detach()


def target_labels(model, answer_text, device):
    ids = model.processor.tokenizer.encode(" " + answer_text.strip(), add_special_tokens=False)
    if not ids:
        ids = [model.processor.tokenizer.unk_token_id]
    return torch.tensor(ids, device=device).view(1, -1)


def hf_ce(logits, labels):
    logits = logits[:, -labels.size(1):, :]
    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()
    return torch.nn.functional.cross_entropy(
        shift_logits.reshape(-1, shift_logits.size(-1)).float(),
        shift_labels.reshape(-1),
    )


def pixel_loss_grad(model, x, question, answer):
    x = x.detach().clone().clamp(0, 1).requires_grad_(True)
    template = build_inputs(model, x, question)
    template["labels"] = target_labels(model, answer, x.device)
    out = model.model(**template, return_dict=True)
    loss = hf_ce(out.logits, template["labels"])
    loss.backward()
    grad = x.grad.detach()
    return float(loss.detach().float().cpu()), grad


def mask_top_grad_pixels(grad, topk=0.05):
    """Gray out top-sum product pixels using a max-pool neighborhood, like AdverStep."""
    score = grad.abs().sum(0, keepdim=True)
    k = max(1, int(score.numel() * topk))
    thresh = torch.topk(score.flatten(), k).values[-1]
    mask = (score >= thresh).float().unsqueeze(0).unsqueeze(0)  # (1,1,H,W)
    mask = torch.nn.functional.max_pool2d(mask, 3, stride=1, padding=1)
    return mask.squeeze(0).squeeze(0)


def masked_pixel_loss(model, x, question, answer, grad, mask):
    x = x.detach().clone().clamp(0, 1)
    gray = torch.full_like(x, 0.5)
    x_masked = x * (1 - mask) + gray * mask
    template = build_inputs(model, x_masked, question)
    labels = target_labels(model, answer, x.device)
    with torch.no_grad():
        out = model.model(**template, return_dict=True)
        return float(hf_ce(out.logits, labels).detach().float().cpu())


def pixel_strict_gait(model, x, question, answer, lr=8 / 255, topk=0.05):
    x = x.detach().clone().clamp(0, 1)
    losses, norms, cosims, masked, ldifs = [], [], [], [], []
    prev_grad = None
    for step in range(2):
        loss, grad = pixel_loss_grad(model, x, question, answer)
        g = grad.sum(0)
        n = torch.linalg.vector_norm(g.flatten())
        losses.append(loss)
        norms.append(float(n.float().cpu()))
        if prev_grad is not None:
            cos = float(torch.nn.functional.cosine_similarity(
                prev_grad.flatten(), g.flatten(), dim=0).float().cpu())
            cosims.append(cos)
            mask = mask_top_grad_pixels(g, topk)
            mloss = masked_pixel_loss(model, x, question, answer, g, mask)
            masked.append(mloss)
            ldifs.append(mloss - loss)
        prev_grad = g.detach().clone()
        x = torch.clamp(x - lr * torch.sign(grad), 0, 1)
    return {
        "loss0": losses[0], "loss1": losses[1],
        "grad_norm0": norms[0], "grad_norm1": norms[1],
        "cosim01": cosims[0] if cosims else float("nan"),
        "masked_loss": masked[0] if masked else float("nan"),
        "ldif": ldifs[0] if ldifs else float("nan"),
    }


def q_loss_grad(model, q, question, answer, image_context=True):
    """Self-target CE gradient w.r.t. Q tokens.

    If image_context=True, Q is injected into the image-token positions.
    If False, Q is still injected; the cached Q already encodes image context.
    """
    q = q.detach().clone().requires_grad_(True)
    dummy_image = torch.zeros(3, 224, 224, device=q.device, dtype=q.dtype)
    template = build_inputs(model, dummy_image, question)
    input_ids = template["input_ids"]
    attention_mask = template["attention_mask"]
    embeds = model.model.language_model.get_input_embeddings()(input_ids)
    image_pos = (input_ids == model.model.config.image_token_index).unsqueeze(-1).expand_as(embeds)
    q_proj = model.model.language_projection(q)
    if int(image_pos.sum()) != q_proj.numel():
        raise RuntimeError("image token count does not match Q token count")
    embeds = embeds.masked_scatter(image_pos, q_proj)
    labels = target_labels(model, answer, q.device)
    out = model.model.language_model(
        inputs_embeds=embeds, attention_mask=attention_mask, return_dict=True
    )
    loss = hf_ce(out.logits, labels)
    loss.backward()
    return float(loss.detach().float().cpu()), q.grad.detach()


def q_strict_gait(model, q, question, answer):
    q = q.detach().clone()
    loss0, g0 = q_loss_grad(model, q, question, answer)
    q1 = q - g0 / (torch.linalg.vector_norm(g0.flatten()) + 1e-12)
    loss1, g1 = q_loss_grad(model, q1, question, answer)
    cos = float(torch.nn.functional.cosine_similarity(
        g0.flatten(), g1.flatten(), dim=0).float().cpu())
    return {
        "loss0": loss0, "loss1": loss1,
        "grad_norm0": float(torch.linalg.vector_norm(g0.flatten()).float().cpu()),
        "grad_norm1": float(torch.linalg.vector_norm(g1.flatten()).float().cpu()),
        "cosim01": cos,
        "q_delta": float(torch.linalg.vector_norm((q1 - q).flatten()).float().cpu()),
    }


def auc(features, labels):
    arr = np.asarray(features, dtype=np.float64)
    lab = np.asarray(labels, dtype=np.int64)
    out = {"n": int(len(arr))}
    for j in range(arr.shape[1]):
        v = arr[:, j]
        if np.all(np.isfinite(v)) and len(np.unique(lab)) > 1:
            out[f"dim{j}_auroc"] = float(roc_auc_score(lab, v))
    return out


def main(args=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean-root", default="pip/prelim/data_5000/images/pgd/clean")
    ap.add_argument("--adv-root", default="pip/prelim/data_5000/images/pgd/adv")
    ap.add_argument("--answers", default="pip/prelim/data_5000/pgd_meta.json")
    ap.add_argument("--ids-from", default="pip/prelim/data_5000/feature_meta.json")
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument("--lvlm-root", default="huggingface_model")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--lr255", type=float, default=8.0)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args() if args is None else args

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = torch.device(a.device if torch.cuda.is_available() else "cpu")
    os.environ.setdefault("PIP_DTYPE", "bf16")
    model = InstructBlip_PIP(a.lvlm_root, "vicuna-7b", attack_position="llm").to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    ds = PairDataset(a.clean_root, a.adv_root, a.answers, a.ids_from, a.split, a.limit)
    print(f"paired images: {len(ds)} (split={a.split})", flush=True)
    rows = []
    for i in range(len(ds)):
        iid, xc, xa = ds[i]
        xc, xa = xc.to(device), xa.to(device)
        try:
            question = f"What is in this image?"  # fixed question follows AdverStep's describe-style probe
            zc = generate_self_target(model, xc, question)
            za = generate_self_target(model, xa, question)
            qc = cache_q(model, xc, question)
            qa = cache_q(model, xa, question)

            pc = pixel_strict_gait(model, xc, question, zc, a.lr255 / 255)
            pa = pixel_strict_gait(model, xa, question, za, a.lr255 / 255)
            qc_g = q_strict_gait(model, qc, question, zc)
            qa_g = q_strict_gait(model, qa, question, za)
            # Four-condition causal test: Q is the intervention target; text target
            # is the recipient's own self-target to avoid cross-answer confounds.
            qr_g = q_strict_gait(model, qc, question, za)  # adv target + clean Q
            qi_g = q_strict_gait(model, qa, question, zc)  # clean target + adv Q

            row = {
                "image_id": iid,
                "question": question,
                "self_target_clean": zc,
                "self_target_adv": za,
                "pixel": {"clean": pc, "adv": pa},
                "q": {"clean": qc_g, "adv": qa_g, "restore": qr_g, "induce": qi_g},
            }
        except Exception as e:
            row = {"image_id": iid, "error": repr(e)}
        rows.append(row)
        if (i + 1) % 5 == 0:
            print(f"{i + 1}/{len(ds)}", flush=True)

    ok = [r for r in rows if "error" not in r]
    metrics = {}
    if ok:
        keys = ["loss0", "loss1", "grad_norm0", "grad_norm1", "cosim01", "masked_loss", "ldif"]
        pix = [[r["pixel"][c][k] for k in keys] for r in ok for c in ("clean", "adv")]
        qkeys = ["loss0", "loss1", "grad_norm0", "grad_norm1", "cosim01", "q_delta"]
        qg = [[r["q"][c][k] for k in qkeys] for r in ok for c in ("clean", "adv")]
        labels = [0] * len(ok) + [1] * len(ok)
        metrics = {"pixel": auc(pix, labels), "q": auc(qg, labels)}

        def ratio_from_baselines(key):
            """R=(adv-restore)/(adv-clean), I=(induce-clean)/(adv-clean)."""
            out = {}
            for k in ["loss0", "loss1", "grad_norm0", "grad_norm1", "cosim01", "q_delta"]:
                den = np.array([r["q"]["adv"][k] - r["q"]["clean"][k] for r in ok], dtype=float)
                rec = np.array([r["q"]["adv"][k] - r["q"]["restore"][k] for r in ok], dtype=float)
                ind = np.array([r["q"]["induce"][k] - r["q"]["clean"][k] for r in ok], dtype=float)
                valid = np.isfinite(den) & (np.abs(den) > 1e-8)
                out[f"R_{k}"] = float(np.mean(rec[valid] / den[valid])) if valid.any() else float("nan")
                out[f"I_{k}"] = float(np.mean(ind[valid] / den[valid])) if valid.any() else float("nan")
                out[f"R_{k}_n"] = int(valid.sum())
            return out
        metrics["ratios"] = ratio_from_baselines("q")

        def mean_diff(group, key, c1, c2):
            return float(np.mean([r[group][c2][key] - r[group][c1][key] for r in ok]))

        def frac_gt(group, key, c1, c2):
            return float(np.mean([r[group][c2][key] > r[group][c1][key] for r in ok]))

        metrics["effects"] = {
            "pixel_loss_diff": mean_diff("pixel", "loss0", "clean", "adv"),
            "pixel_norm_diff": mean_diff("pixel", "grad_norm0", "clean", "adv"),
            "pixel_ldif_diff": mean_diff("pixel", "ldif", "clean", "adv"),
            "q_loss_diff": mean_diff("q", "loss0", "clean", "adv"),
            "q_norm_diff": mean_diff("q", "grad_norm0", "clean", "adv"),
            "q_loss_adv_gt_clean": frac_gt("q", "loss0", "clean", "adv"),
            "q_norm_adv_gt_clean": frac_gt("q", "grad_norm0", "clean", "adv"),
            "q_restore_loss_vs_adv": mean_diff("q", "loss0", "adv", "restore"),
            "q_induce_loss_vs_clean": mean_diff("q", "loss0", "clean", "induce"),
        }

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    json.dump({"args": {k: str(v) for k, v in vars(a).items()},
               "metrics": metrics, "rows": rows,
               "errors": [r for r in rows if "error" in r]},
              open(out / "strict_gait_log.json", "w"), indent=2)
    print("wrote", out / "strict_gait_log.json")
    print("metrics:", metrics)
    print("errors:", len(rows) - len(ok))


if __name__ == "__main__":
    main()
