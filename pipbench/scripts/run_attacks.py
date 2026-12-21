#!/usr/bin/env python3
"""Adapter for running pipbench attack jobs from the unified CLI."""
import argparse
from pathlib import Path


def main(args=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["adaptive", "qava"], required=True)
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--eps255", type=int, default=8)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--mode", default="pip_attention")
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--annotation", default="pip/prelim/annotation/pilot_5000.json")
    ap.add_argument("--image-root", default="coco_images")
    ap.add_argument("--lvlm-root", default="huggingface_model")
    if args is None:
        a = ap.parse_args()
    elif isinstance(args, argparse.Namespace):
        a = argparse.Namespace(**vars(args))
        a.__dict__.pop("func", None)
        for k, v in vars(ap.parse_args(["--kind", "qava", "--out-dir", "."])).items():
            if not hasattr(a, k):
                setattr(a, k, v)
    else:
        a = ap.parse_args(args)

    if a.kind == "qava":
        from .qava_attack import main as qava_main
        qava_main(argparse.Namespace(
            annotation=a.annotation, image_root=a.image_root, lvlm_root=a.lvlm_root,
            output_dir=a.out_dir, limit=a.limit, eps255=a.eps255, steps=a.steps,
            device="cuda:0", batch_size=1, questions=[
                "Question: Is there a clock? Short answer:",
                "What is in the image?",
                "Describe the scene briefly.",
                "Question: Is there a person? Short answer:",
            ], seed=42,
        ))
        return

    # Detector-aware adaptive attack uses the existing pre-experiment implementation.
    import subprocess
    import sys
    cmd = [
        sys.executable, "pip/prelim/adaptive_grid.py",
        "--lvlm-root", a.lvlm_root, "--out-root", a.out_dir,
        "--modes", a.mode, "--eps255", str(a.eps255), "--lam", str(a.lam),
        "--steps", str(a.steps), "--limit", str(a.limit),
    ]
    print("running:", " ".join(cmd))
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
