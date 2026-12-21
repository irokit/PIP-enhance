#!/usr/bin/env python3
"""Adapter for the existing causal Q-Former patching experiment."""
import argparse
import subprocess
import sys


def main(args=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--adv-images", required=True)
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lvlm-root", default="huggingface_model")
    ap.add_argument("--detector-dir", default="pip/prelim/detectors")
    ap.add_argument("--probe", default="Is there a clock?")
    a = ap.parse_args() if args is None else args

    cmd = [
        sys.executable, "pip/prelim/causal_qformer_patch.py",
        "--adv-images", a.adv_images,
        "--limit", str(a.limit),
        "--out", a.out,
        "--lvlm-root", a.lvlm_root,
        "--detector-dir", a.detector_dir,
        "--probe", a.probe,
    ]
    print("running:", " ".join(cmd))
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
