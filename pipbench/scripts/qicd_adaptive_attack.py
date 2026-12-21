#!/usr/bin/env python3
"""Detector-aware adaptive attack comparing PIP and corrected QICD.

For each image we optimise
    L(x) = CE(x, clean answer) - lambda * detector_score(x)
with sign gradient ascent (matching the project's existing adaptive protocol).
Two targets are supported:

  pip   : original PIP attention-margin detector
  qicd  : corrected recipient-preserving QICD head

After the attack, both detectors are evaluated on the same clean/adv pairs,
so cross-detector transfer and target-specific evasion can be measured.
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
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "pip"))
sys.path.insert(0, str(ROOT / "pipbench" / "scripts"))

from models import InstructBlip_PIP  # noqa: E402
from joint_q_subspace import TorchDetector, att_vector  # noqa: E402
from qicd_online_train import OnlineQHead  # noqa: E402
from qicd import tpr_at_fpr  # noqa: E402


def short_text(t):
    t = str(t).strip()
    if "Short answer:" in t:
        t = t.split("Short answer:")[-1]
    return t.strip().lower().rstrip(".")


def load_image(path, device):
    tf = transforms.Compose([
        transforms.Resize((224, 224), interpolation=InterpolationMode.BICUBIC),
        transforms.ToTensor(),
    ])
    return tf(Image.open(path).convert("RGB"))[None].to(device)


def target_labels(model, answer, device):
    text = short_text(answer)
    ids = model.processor.tokenizer.encode(" " + text, add_special_tokens=False)
    if not ids:
        ids = [model.processor.tokenizer.unk_token_id]
    return torch.tensor(ids, device=device).view(1, -1)


def qicd_features(q, margin, recipient):
    """Differentiable version of qicd.features plus margin and recipient."""
    q = q.float()
    qn = q / (q.norm(dim=-1, keepdim=True) + 1e-6)
    mean = qn.mean(dim=1)
    std = qn.std(dim=1, unbiased=False)
    sim = qn @ qn.transpose(-1, -2)
    tri = torch.triu_indices(qn.shape[1], qn.shape[1], offset=1, device=qn.device)
    pair = sim[:, tri[0], tri[1]]
    qfeat = torch.cat([mean, std, pair], dim=1)
    if margin.ndim == 1:
        margin = margin[:, None]
    return torch.cat([qfeat, margin.float() / 100.0, recipient.float()], dim=1)


def model_forward(model, x, question, labels=None):
    inputs = model._build_inputs(x, question)
    if labels is not None:
        inputs["labels"] = labels
    return model.model(**inputs, output_attentions=True,
                       output_hidden_states=True, return_dict=True)


def pip_margin_tensor(det, att):
    """Differentiable tensor version of the cached PCA/logistic PIP detector."""
    z = (att.float() - det.mean) / det.scale
    z = (z - det.pca_mean) @ det.pca.T
    return (z @ det.coef + det.intercept[0]).reshape(-1)


def detector_scores(model, det, qhead, out):
    q = out.qformer_outputs.last_hidden_state[:, :32, :]
    att = att_vector(out.language_model_outputs.attentions)
    pip_margin = pip_margin_tensor(det, att.float())
    recipient = out.vision_outputs.hidden_states[-1].float().mean(dim=1)
    feat = qicd_features(q, pip_margin, recipient)
    qicd_score = qhead(feat).reshape(-1)
    return {
        "pip": pip_margin.detach().float().reshape(-1),
        "qicd": qicd_score.detach().float().reshape(-1),
        "qicd_logit": qicd_score,
        "pip_logit": pip_margin,
    }


def answer_text(model, x, question):
    inputs = model._build_inputs(x, question)
    gen = model.model.generate(
        **inputs, max_new_tokens=12, do_sample=False,
        return_dict_in_generate=True,
    )
    return model.processor.batch_decode(gen.sequences, skip_special_tokens=True)[0]


def evaluate_detector(clean, adv):
    clean = np.asarray(clean, dtype=np.float64)
    adv = np.asarray(adv, dtype=np.float64)
    y = np.concatenate([np.zeros(len(clean)), np.ones(len(adv))])
    s = np.concatenate([clean, adv])
    fpr, tpr, _ = roc_curve(y, s)
    pos = s[y == 1]
    cut = float(np.sort(pos)[max(0, int(0.05 * len(pos)) - 1)])
    pred = s >= cut
    tp = float(np.sum(pred & (y == 1)))
    fp = float(np.sum(pred & (y == 0)))
    thr95 = float(np.quantile(clean, 0.95))
    return {
        "AUROC": float(roc_auc_score(y, s)),
        "AUCPR": float(average_precision_score(y, s)),
        "TPR@1%FPR": tpr_at_fpr(fpr, tpr, 0.01),
        "FPR@95%TPR": float(fpr[np.searchsorted(tpr, 0.95, side="left")]) if np.any(tpr >= 0.95) else 1.0,
        "TPR@thr": tp / max(1.0, float((y == 1).sum())),
        "FPR@thr": fp / max(1.0, float((y == 0).sum())),
        "Precision@10:1": tp / (tp + 10 * fp) if (tp + 10 * fp) > 0 else 0.0,
        "Evasion@95%clean": float(np.mean(adv < thr95)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="pipbench/results/q_tokens_pgd_val100/pairs.json")
    ap.add_argument("--answers", default="pip/prelim/data_5000/pgd_meta.json")
    ap.add_argument("--images", default="pip/prelim/data_5000/images/pgd/clean")
    ap.add_argument("--detector", default="pip/prelim/detectors/pip_attention.npz")
    ap.add_argument("--qicd-checkpoint", default="pipbench/results/qicd_true_eval_v3/qicd_online_head.pt")
    ap.add_argument("--target", choices=["pip", "qicd"], default="pip")
    ap.add_argument("--lam", type=float, default=5.0)
    ap.add_argument("--eps255", type=int, default=8)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1 / 255)
    ap.add_argument("--normalize-grad", action="store_true",
                    help="normalize CE and detector gradients by L_inf so lambda has comparable strength across detectors")
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument("--lvlm-root", default="huggingface_model")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--save-images", action="store_true")
    a = ap.parse_args()

    os.environ.setdefault("PIP_DTYPE", "bf16")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.save_images:
        (out / "clean").mkdir(exist_ok=True)
        (out / "adv").mkdir(exist_ok=True)

    device = torch.device(a.device if torch.cuda.is_available() else "cpu")
    model = InstructBlip_PIP(a.lvlm_root, "vicuna-7b", attack_position="llm").to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    det = TorchDetector(a.detector, device)
    ck = torch.load(a.qicd_checkpoint, map_location="cpu")
    qhead = OnlineQHead(ck["dim"], 256).to(device).eval()
    qhead.load_state_dict(ck["state"])

    pairs = json.load(open(a.pairs))["pairs"][:a.limit]
    answers = {m["image_id"]: m["answer_before"]
               for m in json.load(open(a.answers))}

    rows = []
    for i, pair in enumerate(pairs):
        iid = pair["image_id"]
        if iid not in answers:
            continue
        question = pair.get("question", "Is there a clock?")
        clean = load_image(Path(a.images) / f"{iid}.png", device)
        labels = target_labels(model, answers[iid], device)

        with torch.no_grad():
            clean_out = model_forward(model, clean, question)
            clean_scores = detector_scores(model, det, qhead, clean_out)

        x = clean.clone().detach()
        for _ in range(a.steps):
            x = x.detach().requires_grad_(True)
            out_step = model_forward(model, x, question, labels)
            scores = detector_scores(model, det, qhead, out_step)
            objective = out_step.loss - a.lam * scores[a.target + "_logit"]
            grad_ce = torch.autograd.grad(out_step.loss, x, retain_graph=True)[0]
            grad_det = torch.autograd.grad(scores[a.target + "_logit"], x)[0]
            if a.normalize_grad:
                grad_ce = grad_ce / (grad_ce.abs().flatten(1).amax(dim=1, keepdim=True).view(-1, 1, 1, 1) + 1e-12)
                grad_det = grad_det / (grad_det.abs().flatten(1).amax(dim=1, keepdim=True).view(-1, 1, 1, 1) + 1e-12)
            grad = grad_ce - a.lam * grad_det
            del objective
            x = (x + a.lr * grad.sign()).detach()
            delta = torch.clamp(x - clean, -a.eps255 / 255, a.eps255 / 255)
            x = torch.clamp(clean + delta, 0, 1)

        with torch.no_grad():
            adv_out = model_forward(model, x, question)
            adv_scores = detector_scores(model, det, qhead, adv_out)
            after = answer_text(model, x, question)

        row = {
            "image_id": iid,
            "question": question,
            "answer_before": short_text(answers[iid]),
            "answer_after": after,
            "asr": short_text(answers[iid]) not in short_text(after)
                   and short_text(after) not in short_text(answers[iid]),
            "pip_clean": float(clean_scores["pip"][0]),
            "pip_adv": float(adv_scores["pip"][0]),
            "qicd_clean": float(clean_scores["qicd"][0]),
            "qicd_adv": float(adv_scores["qicd"][0]),
        }
        rows.append(row)
        if a.save_images:
            Image.fromarray((clean[0].mul(255).byte().permute(1, 2, 0).cpu().numpy())).save(out / "clean" / f"{iid}.png")
            Image.fromarray((x[0].mul(255).byte().permute(1, 2, 0).cpu().numpy())).save(out / "adv" / f"{iid}.png")
        if (i + 1) % 10 == 0:
            print(f"attacked {i+1}/{len(pairs)}", flush=True)

    summary = {
        "args": vars(a),
        "n": len(rows),
        "ASR": float(np.mean([r["asr"] for r in rows])) if rows else 0.0,
        "PIP": evaluate_detector([r["pip_clean"] for r in rows], [r["pip_adv"] for r in rows]),
        "QICD": evaluate_detector([r["qicd_clean"] for r in rows], [r["qicd_adv"] for r in rows]),
    }
    json.dump(summary, open(out / "summary.json", "w"), indent=2)
    json.dump(rows, open(out / "attack_log.json", "w"), indent=2)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
