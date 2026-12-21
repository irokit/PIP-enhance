#!/usr/bin/env python3
"""Fast CPU smoke test for pipbench report aggregation."""
import argparse
import json
import tempfile
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
from ..scripts import make_report


def main(args=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="pipbench/results/smoke")
    a = ap.parse_args() if args is None else args

    y = np.array([0, 0, 0, 1, 1, 1])
    s = np.array([0.1, 0.3, 0.2, 0.9, 0.8, 0.7])
    assert np.isclose(roc_auc_score(y, s), 1.0)

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tmp = {"results": [{
        "method": "PIP_attention", "attack": "smoke", "AUROC": 1.0,
        "AUCPR": 1.0, "TPR@1%FPR": 1.0, "FPR@95%TPR": 0.0, "n_test": 6,
    }]}
    json.dump(tmp, open(out / "eval_svm_smoke.json", "w"), indent=2)
    make_report.main(argparse.Namespace(out_dir=str(out), fig_dir=str(out / "figures"),
                                        config="pipbench/configs/default.yaml"))
    print("smoke OK")


if __name__ == "__main__":
    main()
