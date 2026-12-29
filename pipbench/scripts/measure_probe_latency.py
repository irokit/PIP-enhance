#!/usr/bin/env python3
"""Measure end-to-end probe-attention forward latency for cross-architecture models.

Runs on a fixed sample of local COCO images with the fixed probe question
'Is there a clock?', using the exact attention-extraction path of the cross-architecture
experiments (without test-time augmentation or adversarial generation).

Usage: .venv/bin/python pipbench/scripts/measure_probe_latency.py --model blip2|qwen|llava --n 30
"""
import argparse
import glob
import sys
import time
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'pipbench' / 'scripts'))
import blip2_cross_arch as B  # noqa: E402
import llava_cross_arch as L  # noqa: E402
import qwen25vl_cross_arch as Q  # noqa: E402

TF = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor()])
PROBE = 'Is there a clock?'


def load(model_key, dev):
    if model_key == 'blip2':
        proc, model = B.load_blip2(ROOT / 'huggingface_model/blip2-opt-2.7b', dev)
        return proc, model, lambda p: B.get_att(model, proc, TF(p)[None].to(dev), PROBE)[0]
    if model_key == 'qwen':
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        proc = AutoProcessor.from_pretrained(Q.MODEL_DIR, min_pixels=256*28*28, max_pixels=256*28*28)
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            Q.MODEL_DIR, torch_dtype=torch.bfloat16, attn_implementation='eager',
            low_cpu_mem_usage=True).to(dev).eval()
        for p in model.parameters():
            p.requires_grad_(False)
        return proc, model, lambda p: Q.get_att(model, proc, TF(p)[None].to(dev), PROBE)[0]
    if model_key == 'llava':
        from safetensors.torch import load_file
        from transformers import AutoConfig, AutoProcessor, LlavaForConditionalGeneration
        proc = AutoProcessor.from_pretrained(L.MODEL_DIR)
        sd = {}
        for f in sorted(glob.glob(str(L.MODEL_DIR / 'model*.safetensors'))):
            sd.update(load_file(f, device='cpu'))
        with torch.device('meta'):
            model = LlavaForConditionalGeneration._from_config(
                AutoConfig.from_pretrained(L.MODEL_DIR), attn_implementation='eager',
                torch_dtype=torch.bfloat16)
        model.to_empty(device=dev)
        with torch.no_grad():
            for n, p in model.named_parameters():
                p.copy_(sd[n].to(device=dev, dtype=torch.bfloat16))
            for n, b in model.named_buffers():
                if n in sd:
                    b.copy_(sd[n].to(device=dev, dtype=b.dtype))
        del sd
        torch.cuda.empty_cache()
        for p in model.parameters():
            p.requires_grad_(False)
        model.eval()
        model.config.use_cache = False
        model.language_model.config.use_cache = False
        return proc, model, lambda p: L.get_att(model, proc, TF(p)[None].to(dev), PROBE)[0]
    raise ValueError(model_key)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', choices=['blip2', 'qwen', 'llava'], required=True)
    ap.add_argument('--n', type=int, default=30)
    ap.add_argument('--warmup', type=int, default=3)
    ap.add_argument('--device', default='cuda:0')
    args = ap.parse_args()
    dev = torch.device(args.device)
    proc, model, probe_once = load(args.model, dev)
    imgs = sorted(glob.glob(str(ROOT / 'coco_images/*.jpg')))[:args.n + args.warmup]
    for path in imgs[:args.warmup]:
        probe_once(Image.open(path).convert('RGB'))
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for path in imgs[args.warmup:args.warmup + args.n]:
        probe_once(Image.open(path).convert('RGB'))
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) / args.n * 1000
    print(f'{args.model}: {ms:.2f} ms/sample over {args.n} images (probe={PROBE!r}, {args.device})')


if __name__ == '__main__':
    main()
