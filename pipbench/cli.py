#!/usr/bin/env python3
"""Unified CLI for pipbench.

Subcommands
-----------
report   : aggregate all existing experiment artifacts into tables/figures
eval     : train/evaluate SVM detectors on cached features
attack    : generate adaptive / qava-like attacks
audit     : causal Q-Former patching audit
qicd      : train/evaluate Q-space counterfactual detector
smoke     : run a fast CPU-only sanity check
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pip"))


def cmd_report(args):
    from pipbench.scripts.make_report import main as run
    return run(args)


def cmd_eval(args):
    from pipbench.scripts.eval_svm import main as run
    return run(args)


def cmd_attack(args):
    from pipbench.scripts.run_attacks import main as run
    return run(args)


def cmd_audit(args):
    from pipbench.scripts.run_audit import main as run
    return run(args)


def cmd_qicd(args):
    from pipbench.scripts import qicd_counterfactual as mod
    return mod.main(args)


def cmd_smoke(args):
    from pipbench.scripts.smoke import main as run
    return run(args)


def build_parser():
    p = argparse.ArgumentParser(prog="pipbench", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("report", help="aggregate results into tables and figures")
    r.add_argument("--out-dir", default="pipbench/results")
    r.add_argument("--fig-dir", default="pipbench/figures")
    r.add_argument("--config", default="pipbench/configs/default.yaml")
    r.set_defaults(func=cmd_report)

    e = sub.add_parser("eval", help="train/evaluate cached-feature SVM detectors")
    e.add_argument("--train-features", default="pip/prelim/data_5000/features/pgd")
    e.add_argument("--train-meta", default="pip/prelim/data_5000/feature_meta.json")
    e.add_argument("--test-features", nargs="+", default=[
        "pgd=pip/prelim/data_5000/features/pgd:pip/prelim/data_5000/feature_meta.json",
        "cw=pip/prelim/data_cross_attack_5000/features/cw:pip/prelim/data_cross_attack_5000/feature_meta.json",
        "autoattack=pip/prelim/data_new_attacks_5000/features/autoattack:pip/prelim/data_new_attacks_5000/feature_meta.json",
        "uap=pip/prelim/data_new_attacks_5000/features/uap:pip/prelim/data_new_attacks_5000/feature_meta.json",
    ])
    e.add_argument("--methods", nargs="+", default=["PIP_attention", "Visual_hidden", "Last_token_hidden", "All_fusion"])
    e.add_argument("--out", default="pipbench/results/eval_svm.json")
    e.add_argument("--C", type=float, default=10.0)
    e.add_argument("--pca-dims", type=int, default=256)
    e.add_argument("--target-tpr", type=float, default=0.95)
    e.set_defaults(func=cmd_eval)

    a = sub.add_parser("attack", help="run detector-aware or QAVA-like attacks")
    a.add_argument("--kind", choices=["adaptive", "qava"], required=True)
    a.add_argument("--limit", type=int, default=20)
    a.add_argument("--eps255", type=int, default=8)
    a.add_argument("--steps", type=int, default=10)
    a.add_argument("--mode", default="pip_attention")
    a.add_argument("--lam", type=float, default=1.0)
    a.add_argument("--out-dir", required=True)
    a.set_defaults(func=cmd_attack)

    au = sub.add_parser("audit", help="run causal Q-Former patching audit")
    au.add_argument("--adv-images", required=True)
    au.add_argument("--limit", type=int, default=20)
    au.add_argument("--out", required=True)
    au.set_defaults(func=cmd_audit)

    q = sub.add_parser("qicd", help="train/evaluate Q-space counterfactual detector")
    q.add_argument("--train-tokens", default="pipbench/results/q_tokens_pgd_train260")
    q.add_argument("--test-tokens", default="pipbench/results/q_tokens_pgd_val100")
    q.add_argument("--out", default="pipbench/results/qicd_counterfactual")
    q.add_argument("--epochs", type=int, default=60)
    q.add_argument("--lr", type=float, default=1e-3)
    q.add_argument("--hidden", type=int, default=256)
    q.add_argument("--seed", type=int, default=42)
    q.add_argument("--lam-consistency", type=float, default=1.0)
    q.add_argument("--lam-alignment", type=float, default=1.0)
    q.add_argument("--device", default="cpu")
    q.add_argument("--no-controls", action="store_true")
    q.add_argument("--pure-classifier", action="store_true",
                   help="disable counterfactual consistency/alignment losses")
    q.set_defaults(func=cmd_qicd)

    s = sub.add_parser("smoke", help="CPU-only smoke test of result aggregation")
    s.add_argument("--out-dir", default="pipbench/results/smoke")
    s.set_defaults(func=cmd_smoke)
    return p


def main():
    args = build_parser().parse_args()
    args.func(args)
    return None


if __name__ == "__main__":
    raise SystemExit(main() or 0)
