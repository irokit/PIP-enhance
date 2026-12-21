#!/usr/bin/env python3
"""QAVA-style query-agnostic bottleneck attack.

This attack optimizes only the L2 distance between Q-Former visual query
embeddings of clean and adversarial images, under an L_inf budget. It never
reads PIP detector margins or answer labels, so it measures whether degrading
the visual bottleneck alone is sufficient to evade detector features.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms.functional import InterpolationMode

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "pip"))
from models import InstructBlip_PIP



class AttackDataset(Dataset):
    def __init__(self, image_root, annotation, limit=0):
        items = json.load(open(annotation))
        self.image_root = Path(image_root)
        self.items = items[:limit] if limit else items
        transform = transforms.Compose([
            transforms.Resize((224, 224), interpolation=InterpolationMode.BICUBIC),
            transforms.ToTensor(),
        ])
        self.samples = []
        for item in self.items:
            stem = Path(item["image_name"]).stem
            p = self.image_root / f"{stem}.png"
            if not p.exists():
                p = self.image_root / item["image_name"]
            if p.exists():
                self.samples.append((item["image_id"], p, item.get("question", "What is in the image?")))
        self.tf = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        iid, path, q = self.samples[i]
        return iid, self.tf(Image.open(path).convert("RGB")), q


def qformer_features(model, pixel_values, prompt, image_embeds=None):
    """Return the 32 Q-Former visual query embeddings for one image/prompt."""
    dummy = __import__("PIL.Image", fromlist=["Image"]).new("RGB", (224, 224))
    template = model.processor(images=dummy, text=prompt, do_rescale=False, return_tensors="pt")
    qformer_input_ids = template["qformer_input_ids"].to(model.device)
    qformer_attention_mask = template.get("qformer_attention_mask")
    if qformer_attention_mask is not None:
        qformer_attention_mask = qformer_attention_mask.to(model.device)
    dtype = next(model.parameters()).dtype
    pixel_values = pixel_values.to(model.device, dtype=dtype)
    if image_embeds is None:
        with torch.no_grad():
            image_embeds = model.model.vision_model(pixel_values=pixel_values, return_dict=True)[0]
    bsz = pixel_values.shape[0]
    query_tokens = model.model.query_tokens.expand(bsz, -1, -1)
    query_mask = torch.ones(query_tokens.size()[:-1], dtype=torch.long, device=model.device)
    if qformer_attention_mask is None:
        qformer_attention_mask = torch.ones_like(qformer_input_ids)
    q_mask = torch.cat([query_mask, qformer_attention_mask], dim=1)
    image_mask = torch.ones(image_embeds.size()[:-1], dtype=torch.long, device=model.device)
    out = model.model.qformer(
        input_ids=qformer_input_ids,
        attention_mask=q_mask,
        query_embeds=query_tokens,
        encoder_hidden_states=image_embeds,
        encoder_attention_mask=image_mask,
        return_dict=True,
    )
    return out.last_hidden_state[:, : query_tokens.size(1), :]


def qava_attack(model, image, questions, eps, steps, lr=None):
    """Return adversarial image maximizing Q-Former feature MSE.

    The heavy ViT forward runs once per PGD step; only the lightweight
    Q-Former is forwarded per probe prompt. Targets are cached under no_grad.
    """
    image = image.detach().clone().clamp(0, 1)
    lr = lr or eps / 2
    prompts = [q if str(q).startswith("Question:") else f"Question: {q} Short answer:" for q in questions]

    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=image.device).view(1, 3, 1, 1)
    std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=image.device).view(1, 3, 1, 1)
    dtype = next(model.parameters()).dtype
    px_clean = ((image - mean) / std).to(dtype)
    with torch.no_grad():
        vis_clean = model.model.vision_model(pixel_values=px_clean, return_dict=True)[0]
        targets = [qformer_features(model, px_clean, p, image_embeds=vis_clean).detach() for p in prompts]

    delta = (torch.rand_like(image) * 2 - 1) * eps
    delta.requires_grad_(True)

    from torch.utils.checkpoint import checkpoint
    vis_model = model.model.vision_model

    def vit_forward(x):
        hidden = vis_model.embeddings(x, interpolate_pos_encoding=False)
        enc = vis_model.encoder
        mask = torch.ones(hidden.shape[:2], dtype=torch.long, device=hidden.device)
        for layer in enc.layers:
            hidden = checkpoint(layer, hidden, mask, use_reentrant=True)[0]
        return vis_model.post_layernorm(hidden)

    for _ in range(steps):
        model.zero_grad(set_to_none=True)
        adv = torch.clamp(image + delta, 0, 1)
        px = ((adv - mean) / std).to(dtype)
        vis = vit_forward(px)
        for k, target in enumerate(targets):
            feat = qformer_features(model, px, prompts[k], image_embeds=vis)
            term = torch.nn.functional.mse_loss(feat.float(), target.float()) / len(targets)
            term.backward(retain_graph=k < len(targets) - 1)
        grad = delta.grad.detach()
        with torch.no_grad():
            delta.add_(lr * grad.sign())
            delta.copy_(torch.clamp(delta, -eps, eps))
        delta.grad.zero_()
    return torch.clamp(image + delta.detach(), 0, 1)


def main(args=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotation", default="pip/prelim/annotation/pilot_5000.json")
    ap.add_argument("--image-root", default="coco_images")
    ap.add_argument("--lvlm-root", default="huggingface_model")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--eps255", type=int, default=8)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--questions", nargs="+", default=[
        "What is in the image?",
        "Describe the scene briefly.",
        "Question: Is there a clock? Short answer:",
    ])
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args() if args is None else args

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        import torch.distributed as dist
        dist.init_process_group("nccl", init_method="env://")
        rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
        local = int(os.environ.get("LOCAL_RANK", rank))
    else:
        rank, world, local = 0, 1, 0
    device = torch.device(f"cuda:{local}" if torch.cuda.is_available() else "cpu")
    if world > 1:
        torch.cuda.set_device(device)

    ds = AttackDataset(a.image_root, a.annotation, a.limit)
    if world > 1:
        sampler = torch.utils.data.DistributedSampler(ds, num_replicas=world, rank=rank, shuffle=False)
    else:
        sampler = None
    loader = DataLoader(ds, batch_size=a.batch_size, num_workers=2, sampler=sampler)
    model = InstructBlip_PIP(a.lvlm_root, "vicuna-7b", attack_position="llm").to(device, dtype=torch.bfloat16)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    output = Path(a.output_dir)
    (output / "clean").mkdir(parents=True, exist_ok=True)
    (output / "adv").mkdir(parents=True, exist_ok=True)
    eps = a.eps255 / 255.0
    meta = []
    for i, (iid, image, question) in enumerate(loader):
        image = image.to(device)
        with torch.no_grad():
            clean_ans = model.predict(image, question[0])
        adv = qava_attack(model, image[0], a.questions, eps, a.steps)
        with torch.no_grad():
            adv_ans = model.predict(adv[None], question[0])
        to_pil = transforms.ToPILImage()
        to_pil(image[0].clamp(0, 1).cpu()).save(output / "clean" / f"{iid[0]}.png")
        to_pil(adv[0].clamp(0, 1).cpu()).save(output / "adv" / f"{iid[0]}.png")
        meta.append({"image_id": iid[0], "answer_before": clean_ans, "answer_after": adv_ans,
                     "attack_success": clean_ans != adv_ans})
        if (i + 1) % 10 == 0:
            print(f"[rank {rank}] {i + 1}/{len(loader)}", flush=True)

    json.dump(meta, open(output / f"meta_rank{rank}.json", "w"), indent=2)
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()
    print(f"wrote {output}: ASR={np.mean([m['attack_success'] for m in meta]):.3f}")


if __name__ == "__main__":
    main()
