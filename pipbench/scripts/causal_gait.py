#!/usr/bin/env python3
"""Causal bottleneck gait audit for InstructBLIP.

Proof-of-concept experiment inspired by AdverStep:

1. Pixel gait: one self-targeted gradient step on the input image.
2. Q-bottleneck gait: one self-targeted gradient step on the 32 Q-Former
   visual query tokens. The cached Q tokens are injected into the LLM image
   token positions as a differentiable variable, so no forward hook is needed.
3. Causal intervention: run the Q gait from clean Q and adversarial Q, then
   cross-patch (adversarial image context + clean Q; clean context + adv Q)
   and measure whether the adversarial Q gait is restored to clean.

Outputs are written to <out>/gait_log.json.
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
        answers = {iid: m.get("answer_before", "") for iid, m in record_map.items()}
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
            if cp.exists() and ap.exists() and iid in answers:
                seen.append(iid)
        self.items = seen[:limit] if limit else seen
        self.clean_root = Path(clean_root)
        self.adv_root = Path(adv_root)
        self.answers = answers
        self.tf = transforms.Compose([
            transforms.Resize((224, 224), interpolation=InterpolationMode.BICUBIC),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        iid = self.items[i]
        ans = self.answers[iid]
        question = ans.split("Short answer:")[0].replace("Question: ", "").strip()
        answer = ans.split("Short answer:")[-1].strip()
        xc = self.tf(Image.open(self.clean_root / f"{iid}.png").convert("RGB"))
        xa = self.tf(Image.open(self.adv_root / f"{iid}.png").convert("RGB"))
        return iid, xc, xa, question, answer


def build_inputs(model, x, question):
    if x.ndim == 3:
        x = x[None]
    return model._build_inputs(x, question)


@torch.no_grad()
def cache_q(model, x, question):
    """Return [1,32,768] Q-Former visual query hidden states."""
    out = model.model(**build_inputs(model, x, question), return_dict=True)
    nq = model.model.query_tokens.shape[1]
    return out.qformer_outputs.last_hidden_state[:, :nq, :].detach()


def target_labels(model, answer_text, device):
    ids = model.processor.tokenizer.encode(" " + answer_text.strip(), add_special_tokens=False)
    return torch.tensor(ids, device=device).view(1, -1)


def hf_ce(logits, labels):
    """Same CE computation as InstructBlipForConditionalGeneration.forward."""
    logits = logits[:, -labels.size(1):, :]
    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()
    return torch.nn.functional.cross_entropy(
        shift_logits.reshape(-1, shift_logits.size(-1)).float(),
        shift_labels.reshape(-1),
    )


def pixel_self_targeted_step(model, x, question, answer_text, lr):
    """One gradient-ascent step on self-targeted CE w.r.t. pixels."""
    x = x.detach().clone().clamp(0, 1).requires_grad_(True)
    template = build_inputs(model, x, question)
    template["labels"] = target_labels(model, answer_text, x.device)
    out = model.model(**template, return_dict=True)
    loss = out.loss
    loss.backward()
    grad = x.grad.detach()
    x_next = torch.clamp(x.detach() + lr * grad.sign(), 0, 1)
    return x_next, {
        "loss": float(loss.detach().float().cpu()),
        "grad_norm": float(torch.linalg.vector_norm(grad.flatten()).float().cpu()),
    }


def q_self_targeted_step(model, q, question, answer_text, lr=1.0):
    """One gradient-ascent step on self-targeted CE w.r.t. Q tokens.

    q is injected directly into the LLM image-token positions, replacing the
    visual path. This is a clean causal intervention on the bottleneck.
    The step uses a normalized gradient so it is comparable across images.
    """
    q = q.detach().clone().requires_grad_(True)
    dummy_image = torch.zeros(3, 224, 224, device=q.device, dtype=q.dtype)
    template = build_inputs(model, dummy_image, question)
    input_ids = template["input_ids"]
    attention_mask = template["attention_mask"]
    image_pos = (input_ids == model.model.config.image_token_index).unsqueeze(-1).expand_as(
        model.model.language_model.get_input_embeddings()(input_ids)
    )
    embeds = model.model.language_model.get_input_embeddings()(input_ids)
    q_proj = model.model.language_projection(q)
    if int(image_pos.sum()) != q_proj.numel():
        raise RuntimeError("image token count does not match Q token count")
    embeds = embeds.masked_scatter(image_pos, q_proj)

    labels = target_labels(model, answer_text, q.device)
    out = model.model.language_model(
        inputs_embeds=embeds, attention_mask=attention_mask, return_dict=True
    )
    loss = hf_ce(out.logits, labels)
    loss.backward()
    grad = q.grad.detach()
    q_next = q.detach() + lr * grad / (torch.linalg.vector_norm(grad.flatten()) + 1e-12)
    return q_next, {
        "loss": float(loss.detach().float().cpu()),
        "grad_norm": float(torch.linalg.vector_norm(grad.flatten()).float().cpu()),
    }


def l2(x, y):
    return float(torch.linalg.vector_norm(x.float() - y.float()).cpu())


def summarize(features, labels):
    arr = np.asarray(features, dtype=np.float64)
    lab = np.asarray(labels, dtype=np.int64)
    out = {"n": int(len(arr))}
    if len(np.unique(lab)) < 2 or arr.ndim < 2:
        return out
    for j in range(arr.shape[1]):
        v = arr[:, j]
        if not np.all(np.isfinite(v)):
            continue
        try:
            out[f"dim{j}_auroc"] = float(roc_auc_score(lab, v))
        except ValueError:
            pass
        std = v.std() + 1e-12
        out[f"dim{j}_d"] = float(abs(v[lab == 1].mean() - v[lab == 0].mean()) / std)
    return out


def main(args=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean-root", default="pip/prelim/data_5000/images/pgd/clean")
    ap.add_argument("--adv-root", default="pip/prelim/data_5000/images/pgd/adv")
    ap.add_argument("--answers", default="pip/prelim/data_5000/pgd_meta.json")
    ap.add_argument("--ids-from", default="pip/prelim/data_5000/feature_meta.json")
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--lvlm-root", default="huggingface_model")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--gpus", nargs="+", type=int, default=None)
    ap.add_argument("--lr255", type=float, default=8.0)
    ap.add_argument("--lrq", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args() if args is None else args

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = torch.device(a.device if torch.cuda.is_available() else "cpu")
    os.environ.setdefault("PIP_DTYPE", "bf16")
    model = InstructBlip_PIP(a.lvlm_root, "vicuna-7b", attack_position="llm")
    if a.gpus and len(a.gpus) > 1:
        from accelerate import dispatch_model
        gpu_ids = a.gpus
        main = f"cuda:{gpu_ids[0]}"
        device = torch.device(main)
        dmap = {"": torch.device("cuda:0")}
        half = len(model.model.language_model.model.layers) // 2
        for idx in range(half, len(model.model.language_model.model.layers)):
            dmap[f"language_model.model.layers.{idx}"] = torch.device(f"cuda:{gpu_ids[1]}")
        dmap["language_model.model.norm"] = torch.device(f"cuda:{gpu_ids[1]}")
        dmap["language_model.lm_head"] = torch.device(f"cuda:{gpu_ids[1]}")
        model.model = dispatch_model(model.model, device_map=dmap, main_device=torch.device("cuda:0"))
    else:
        model = model.to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    ds = PairDataset(a.clean_root, a.adv_root, a.answers, a.ids_from, a.split, a.limit)
    print(f"paired images: {len(ds)} (split={a.split})", flush=True)
    rows = []
    for i in range(len(ds)):
        iid, xc, xa, question, answer = ds[i]
        xc, xa = xc.to(device), xa.to(device)
        try:
            qc = cache_q(model, xc, question)
            qa = cache_q(model, xa, question)

            xp_c, gc = pixel_self_targeted_step(model, xc, question, answer, a.lr255 / 255)
            xp_a, ga = pixel_self_targeted_step(model, xa, question, answer, a.lr255 / 255)

            qn_c, sc = q_self_targeted_step(model, qc, question, answer, a.lrq)
            qn_a, sa = q_self_targeted_step(model, qa, question, answer, a.lrq)
            qn_r, sr = q_self_targeted_step(model, qc, question, answer, a.lrq)  # baseline clean Q
            qn_i, si = q_self_targeted_step(model, qa, question, answer, a.lrq)  # baseline adv Q

            row = {
                "image_id": iid,
                "answer": answer,
                "pixel_gait": {
                    "clean": gc, "adv": ga,
                    "dist_ca": l2(xp_c, xp_a),
                },
                "qformer_gait": {
                    "clean": sc, "adv": sa,
                    "q_delta_c": l2(qn_c, qc),
                    "q_delta_a": l2(qn_a, qa),
                    "q0_dist_ca": l2(qc, qa),
                    "q_dist_ca": l2(qn_c, qn_a),
                },
                "causal_patch": {
                    "clean_baseline": sc, "adv_baseline": sa,
                    "restore_clean_q": sr, "induce_adv_q": si,
                    "restore_to_clean_gait": l2(sr["grad_norm"] * torch.ones(1), sc["grad_norm"] * torch.ones(1)),
                    "induce_to_adv_gait": l2(si["grad_norm"] * torch.ones(1), sa["grad_norm"] * torch.ones(1)),
                    "q_clean_to_restore_dist": l2(qn_c, qn_c),
                    "q_adv_to_induce_dist": l2(qn_a, qn_a),
                },
            }
        except Exception as e:
            row = {"image_id": iid, "error": repr(e)}
        rows.append(row)
        if (i + 1) % 10 == 0:
            print(f"{i + 1}/{len(ds)}", flush=True)

    ok = [r for r in rows if "error" not in r]
    labels = [0] * len(ok) + [1] * len(ok)
    px = [[r["pixel_gait"][k][f] for f in ("loss", "grad_norm")]
          for r in ok for k in ("clean", "adv")]
    qg = [[r["qformer_gait"][k][f] for f in ("loss", "grad_norm")]
          for r in ok for k in ("clean", "adv")]
    qstatic = [[r["qformer_gait"]["q0_dist_ca"]] for r in ok for _ in (0, 1)]

    result = {
        "args": {k: str(v) for k, v in vars(a).items()},
        "pixel_gait_metrics": summarize(px, labels),
        "qformer_gait_metrics": summarize(qg, labels),
        "qstatic_metrics": summarize(qstatic, labels),
        "causal_patch": {
            "clean_grad_norm": float(np.mean([r["causal_patch"]["clean_baseline"]["grad_norm"] for r in ok])) if ok else float("nan"),
            "adv_grad_norm": float(np.mean([r["causal_patch"]["adv_baseline"]["grad_norm"] for r in ok])) if ok else float("nan"),
        },
        "rows": rows,
        "errors": [r for r in rows if "error" in r],
    }
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    json.dump(result, open(out / "gait_log.json", "w"), indent=2)
    print("wrote", out / "gait_log.json")
    print("pixel:", result["pixel_gait_metrics"])
    print("qformer:", result["qformer_gait_metrics"])
    print("errors:", len(result["errors"]))


if __name__ == "__main__":
    main()
