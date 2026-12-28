#!/usr/bin/env python3
"""Multi-seed DeepSets control on the same own-model evaluation split.

Reuses the exact train/test split, PCA/CV selection and DeepSets architecture
from own_model_eval.py; varies only the torch training seed (0,1,2).
Writes per-seed AUROC / TPR@1%FPR plus mean and std to
<model_dir>/deepsets_seeds.json.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'pipbench' / 'scripts'))
from three_vs_four_statinv import statvec_np, THREE
from cross_arch_deepsets import DeepSets, train_ds, embed


def tpr_at_fpr(fp, tp, target=0.01):
    idx = np.where(fp <= target)[0]
    return float(tp[idx[-1]]) if len(idx) else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model-dir', required=True)
    ap.add_argument('--suffix', default='own')
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--val-frac', type=float, default=0.2)
    ap.add_argument('--split-seed', type=int, default=0)
    args = ap.parse_args()

    fdir = Path(args.model_dir) / 'features'
    ids = sorted(p.name.replace(f'_{args.suffix}.npz', '') for p in fdir.glob(f'*_{args.suffix}.npz'))
    C = np.stack([np.load(fdir / f'{i}_{args.suffix}.npz')['clean'] for i in ids]).astype(np.float32)
    A = np.stack([np.load(fdir / f'{i}_{args.suffix}.npz')['adv'] for i in ids]).astype(np.float32)
    shp = C.shape[1:]
    Sc = np.stack([statvec_np(c, THREE) for c in C])
    Sa = np.stack([statvec_np(a, THREE) for a in A])
    X4 = np.concatenate([C, A], 0)
    S = np.concatenate([Sc, Sa], 0)
    y = np.r_[np.zeros(len(ids)), np.ones(len(ids))]
    n = len(ids)
    perm = np.random.default_rng(args.split_seed).permutation(n)
    ntr = int(n * (1 - args.val_frac))
    tr, te = perm[:ntr], perm[ntr:]
    tr_all = np.r_[tr, n + tr]
    te_all = np.r_[te, n + te]
    X4tr, X4te = X4[tr_all], X4[te_all]
    Str_, Ste = S[tr_all], S[te_all]
    ytr, yte = y[tr_all], y[te_all]
    res = json.loads((Path(args.model_dir) / 'own_model_results.json').read_text())
    cfg = res['selection']['DeepSets']['cfg']
    d, epochs, bestC = cfg['d'], cfg['epochs'], cfg['C']
    ntokens = int(np.prod(X4.shape[1:]))
    bs = max(8, 2_000_000 // ntokens)
    print(args.model_dir, 'shape', shp, 'cfg', cfg, 'bs', bs, flush=True)

    # StatInv reference on the identical split
    clf_s = make_pipeline(StandardScaler(), LogisticRegression(
        C=res['selection']['StatInv']['cfg'], max_iter=2000)).fit(Str_, ytr)
    s_stat = clf_s.decision_function(Ste)
    fp, tp, _ = roc_curve(yte, s_stat)
    stat_ref = {'AUROC': round(float(roc_auc_score(yte, s_stat)), 4),
                'TPR@1%FPR': round(tpr_at_fpr(fp, tp), 4)}

    runs = []
    for seed in args.seeds:
        m = train_ds(X4tr, ytr, epochs, seed=seed, d=d, bs=bs, device=args.device)
        Ztr_d = embed(m, X4tr, device=args.device)
        Zte_d = embed(m, X4te, device=args.device)
        clf_d = make_pipeline(StandardScaler(), LogisticRegression(
            C=bestC, max_iter=2000)).fit(Ztr_d, ytr)
        s_d = clf_d.decision_function(Zte_d)
        fp, tp, _ = roc_curve(yte, s_d)
        rec = {'seed': seed, 'AUROC': round(float(roc_auc_score(yte, s_d)), 4),
               'TPR@1%FPR': round(tpr_at_fpr(fp, tp), 4)}
        runs.append(rec)
        print('  ', rec, flush=True)
        del m, Ztr_d, Zte_d
        torch.cuda.empty_cache()

    aurocs = np.array([r['AUROC'] for r in runs])
    tprs = np.array([r['TPR@1%FPR'] for r in runs])
    out = {'model_dir': str(Path(args.model_dir).name), 'cfg': cfg,
           'seeds': runs, 'seeds_list': args.seeds,
           'AUROC_mean': round(float(aurocs.mean()), 4),
           'AUROC_std': round(float(aurocs.std(ddof=1)), 4),
           'AUROC_min': round(float(aurocs.min()), 4),
           'AUROC_max': round(float(aurocs.max()), 4),
           'TPR@1%FPR_mean': round(float(tprs.mean()), 4),
           'TPR@1%FPR_std': round(float(tprs.std(ddof=1)), 4),
           'StatInv_ref': stat_ref}
    fp_out = Path(args.model_dir) / 'deepsets_seeds.json'
    fp_out.write_text(json.dumps(out, indent=2))
    print('wrote', fp_out, flush=True)


if __name__ == '__main__':
    main()
