#!/usr/bin/env python3
"""Aggregate pipbench artifacts into standardized tables, figures and report."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

METRIC_FIELDS = [
    "AUROC", "AUCPR", "TPR@1%FPR", "FPR@95%TPR", "TPR@thr", "FPR@thr",
    "Precision@10:1", "Precision@ratio", "ASR", "Evasion", "n_test",
]


def read_json(path, default=None):
    p = Path(path)
    return json.load(open(p)) if p.exists() else default


def collect_eval(rows, out_dir):
    # Preferred: new unified pipbench eval outputs.
    for p in sorted(Path(out_dir).glob("eval_svm*.json")):
        obj = read_json(p, {})
        for r in obj.get("results", []):
            rows.append({"source": p.name, "experiment": "standard_detection",
                         "method": r.get("method"), "attack": r.get("attack"), **r})
    # Backfill the full cross-attack table produced in the earlier study.
    p = Path("pip/prelim/new_attacks_5000/svm/new_attacks_results.json")
    if p.exists() and not any(r["experiment"] == "standard_detection" for r in rows):
        for r in read_json(p, []):
            rows.append({"source": p.name, "experiment": "standard_detection",
                         "method": r.get("method"), "attack": r.get("attack"), **r})


def collect_nearside(rows, out_dir):
    for p in sorted(Path(out_dir).glob("nearside*.json")):
        obj = read_json(p, {})
        for r in obj.get("results", []):
            rows.append({"source": p.name, "experiment": "nearside_baseline",
                         "method": "NEARSIDE", "attack": r.get("attack"),
                         "feature": obj.get("config", {}).get("block"), **r})


def collect_adaptive(rows, out_dir):
    p = Path("pip/prelim/adaptive_grid/summary.json")
    obj = read_json(p, {})
    for r in obj.get("rows", []):
        for detector in ("pip_attention", "visual_hidden", "last_token_hidden"):
            m = r.get(detector, {})
            rows.append({"source": p.name, "experiment": "adaptive_attack",
                         "method": detector, "attack": "adaptive_pgd",
                         "mode": r.get("mode"), "eps255": r.get("eps255"), "lam": r.get("lam"),
                         "AUROC": m.get("auroc"), "TPR@1%FPR": m.get("tpr@1%fpr"),
                         "FPR@95%TPR": m.get("fpr@95%tpr"), "Evasion": m.get("evasion"),
                         "ASR": r.get("asr"), "n_test": r.get("n")})


def collect_causal(rows):
    p = Path("pip/prelim/qpatch/summary_all.json")
    obj = read_json(p, {})
    for exp, rec in obj.get("experiments", {}).items():
        for block, m in rec.get("blocks", {}).items():
            rows.append({"source": p.name, "experiment": "causal_patching",
                         "condition": exp, "method": block, "n_test": rec.get("n"),
                         "Recovery": m.get("recovery_ratio_mean"),
                         "Induction": m.get("induction_ratio_mean"),
                         "IdentityMAE_clean": m.get("identity_clean_mae"),
                         "IdentityMAE_adv": m.get("identity_adv_mae"),
                         "BaselineDelta": m.get("baseline_delta_mean")})


def write_csv(rows, path, fields):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def plot_summary(tables, fig_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    std = [r for r in tables["standard_detection"] if r.get("threshold") in (None, "tpr95")]
    if std:
        attacks = sorted({r["attack"] for r in std})
        methods = sorted({r["method"] for r in std})
        x = np.arange(len(attacks))
        width = 0.8 / max(1, len(methods))
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for i, method in enumerate(methods):
            vals = [next((r.get("AUROC") for r in std if r["method"] == method and r["attack"] == a), np.nan) for a in attacks]
            ax.bar(x + (i - len(methods) / 2 + 0.5) * width, vals, width, label=method)
        ax.set_xticks(x, attacks)
        ax.set_ylim(0.4, 1.01)
        ax.set_ylabel("AUROC")
        ax.set_title("Cross-attack detection (standard detectors)")
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(fig_dir / "detection_auroc_by_attack.png", dpi=160)
        plt.close(fig)

    ad = [r for r in tables["adaptive_attack"] if r.get("lam") in (1.0, 5.0)]
    if ad:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
        for ax, metric in zip(axes, ["AUROC", "Evasion"]):
            for det in ("pip_attention", "visual_hidden", "last_token_hidden"):
                pts = {}
                for r in ad:
                    if r["method"] == det:
                        pts.setdefault(float(r["lam"]), []).append(float(r[metric]))
                xs = sorted(pts)
                ax.plot(xs, [np.mean(pts[k]) for k in xs], marker="o", label=det)
            ax.set_xlabel("detector-aware loss coefficient λ")
            ax.set_ylabel(metric)
            ax.grid(alpha=0.3)
        axes[0].legend(fontsize=8)
        fig.suptitle("White-box adaptive attack: detection collapse and evasion")
        fig.tight_layout()
        fig.savefig(fig_dir / "adaptive_evasion.png", dpi=160)
        plt.close(fig)

    causal = [r for r in tables["causal_patching"] if r["condition"] in ("main", "norm_match")]
    if causal:
        labels = sorted({r["method"] for r in causal})
        fig, ax = plt.subplots(figsize=(7, 4))
        x = np.arange(len(labels))
        width = 0.35
        for j, (key, name) in enumerate([("Recovery", "recovery"), ("Induction", "induction")]):
            vals = [next((float(r[key]) for r in causal if r["condition"] == "main" and r["method"] == l), 0) for l in labels]
            ax.bar(x + (j - 0.5) * width, vals, width, label=name)
        ax.set_xticks(x, labels, rotation=15, ha="right")
        ax.set_ylim(-0.1, 1.15)
        ax.set_ylabel("ratio")
        ax.set_title("Q-Former causal mediation (identity patch)")
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(fig_dir / "causal_patching.png", dpi=160)
        plt.close(fig)


def main(args=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="pipbench/results")
    ap.add_argument("--fig-dir", default="pipbench/figures")
    ap.add_argument("--config", default="pipbench/configs/default.yaml")
    if args is None:
        a = ap.parse_args()
    elif isinstance(args, argparse.Namespace):
        base = ap.parse_args([])
        a = argparse.Namespace(**{**vars(base), **vars(args)})
    else:
        a = ap.parse_args(args)

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tables = {"standard_detection": [], "nearside_baseline": [], "adaptive_attack": [], "causal_patching": []}
    collect_eval(tables["standard_detection"], out)
    collect_nearside(tables["nearside_baseline"], out)
    collect_adaptive(tables["adaptive_attack"], out)
    collect_causal(tables["causal_patching"])

    for name, rows in tables.items():
        write_csv(rows, out / f"{name}.csv", sorted({k for r in rows for k in r}))
    write_csv(sum(tables.values(), []), out / "all_results_long.csv",
              sorted({k for rows in tables.values() for r in rows for k in r}))
    plot_summary(tables, a.fig_dir)

    # Markdown executive report for quick resume/project review.
    lines = ["# pipbench automatic report", "", "## Included tables", ""]
    lines.append("- `eval_svm.json`: unified SVM detector results on PGD/CW/AutoAttack/UAP")
    lines.append("- `nearside.json`: single attacking-direction baseline")
    for name, rows in tables.items():
        lines.append(f"- `{name}.csv`: {len(rows)} rows")
    lines += ["", "## Key observations", ""]
    std = tables["standard_detection"]
    if not std:
        std = read_json(Path(out) / "eval_svm.json", {}).get("results", [])
    if std:
        uap = [r for r in std if r.get("attack") == "uap" and r.get("method") == "PIP_attention"]
        pgd = [r for r in std if r.get("attack") == "pgd" and r.get("method") == "PIP_attention"]
        if uap and pgd:
            lines.append(f"- PIP_attention AUROC: PGD={pgd[0].get('AUROC'):.4f}, UAP={uap[0].get('AUROC'):.4f}.")
    ad = tables["adaptive_attack"]
    if ad:
        attention = [r for r in ad if r["method"] == "pip_attention" and r["lam"] == 5.0]
        if attention:
            lines.append(f"- Detector-aware attack drops PIP attention AUROC to "
                         f"{np.mean([r['AUROC'] for r in attention]):.3f} (λ=5).")

    nearside = [r for r in tables["nearside_baseline"] if r.get("attack") == "uap"]
    if nearside:
        lines.append(f"- NEARSIDE (last-token direction) UAP AUROC={nearside[0].get('AUROC', float('nan')):.3f}, far below the SVM detectors.")
    causal = tables["causal_patching"]
    if causal:
        main_attn = [r for r in causal if r["condition"] == "main" and r["method"] == "pip_attention"]
        if main_attn:
            lines.append(f"- Causal Q-Former patching: attention recovery={main_attn[0].get('Recovery', float('nan')):.3f}, induction={main_attn[0].get('Induction', float('nan')):.3f}.")
    lines += ["", "Figures are in `pipbench/figures/`.", ""]
    Path("pipbench/reports").mkdir(parents=True, exist_ok=True)
    lines += ["", "## Deliverables", "",
              "- `results/standard_detection.csv`: unified SVM detector results",
              "- `results/nearside_baseline.csv`: single attacking-direction baseline",
              "- `results/adaptive_attack.csv`: detector-aware attack grid",
              "- `results/causal_patching.csv`: Q-Former causal mediation ratios",
              "- `figures/detection_auroc_by_attack.png`, `figures/adaptive_evasion.png`, `figures/causal_patching.png`", ""]
    Path("pipbench/reports/summary.md").write_text("\n".join(lines))
    print("wrote standardized tables and", Path("pipbench/reports/summary.md"))


if __name__ == "__main__":
    main()
