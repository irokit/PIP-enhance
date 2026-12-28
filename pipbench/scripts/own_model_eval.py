#!/usr/bin/env python3
"""PIP-style own-model evaluation on extracted attention features.

Unlike cross_arch_unified_eval.py (Vicuna transfer test), every test image is
paired with an adversarial version optimized against THIS model's own VQA loss.
Protocol matches PIP §4.3 / §5.4: 5-fold CV on the model's own pool, with a
held-out split for test metrics. Reports PIP-SVM, raw+PCA+LR (equal-dim),
mean-only, DeepSets, and StatInv.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'pipbench' / 'scripts'))
from three_vs_four_statinv import statvec_np, THREE  # noqa: E402
from cross_arch_deepsets import DeepSets, train_ds, embed  # noqa: E402


def pca_fit(Z, dim):
    mu = Z.mean(0, keepdims=True)
    _, S, Vt = np.linalg.svd(Z - mu, full_matrices=False)
    P = Vt[:dim].T
    return mu, P


def tpr_at_fpr(fp, tp, target):
    idx = np.where(fp <= target)[0]
    return float(tp[idx[-1]]) if len(idx) else 0.0


def cv_auc(build, X, y, folds):
    o = np.zeros(len(y))
    for tr, va in folds:
        o[va] = build().fit(X[tr], y[tr]).decision_function(X[va])
    return float(roc_auc_score(y, o))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model-dir', required=True,
                    help='directory containing features/*_own.npz')
    ap.add_argument('--suffix', default='own', help='feature filename suffix, e.g. own or own_pip')
    ap.add_argument('--out', required=True)
    ap.add_argument('--val-frac', type=float, default=0.2)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--n-boot', type=int, default=1000)
    args = ap.parse_args()

    fdir = Path(args.model_dir) / 'features'
    ids = sorted(p.name.replace(f'_{args.suffix}.npz', '') for p in fdir.glob(f'*_{args.suffix}.npz'))
    C = np.stack([np.load(fdir / f'{i}_{args.suffix}.npz')['clean'] for i in ids]).astype(np.float32)
    A = np.stack([np.load(fdir / f'{i}_{args.suffix}.npz')['adv'] for i in ids]).astype(np.float32)
    shp = C.shape[1:]
    Sc = np.stack([statvec_np(c, THREE) for c in C])
    Sa = np.stack([statvec_np(a, THREE) for a in A])
    Mc = C.mean(2)
    Ma = A.mean(2)
    X4 = np.concatenate([C, A], 0)  # [2N, L, H, T] for DeepSets
    X = X4.reshape(len(X4), -1)
    S = np.concatenate([Sc, Sa], 0)
    M = np.concatenate([Mc.reshape(len(ids), -1), Ma.reshape(len(ids), -1)], 0)
    y = np.r_[np.zeros(len(ids)), np.ones(len(ids))]
    n = len(ids)
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(n)
    ntr = int(n * (1 - args.val_frac))
    tr, te = perm[:ntr], perm[ntr:]
    tr_all = np.r_[tr, n + tr]
    te_all = np.r_[te, n + te]
    print('images', n, 'train', len(tr), 'test', len(te), 'shape', shp,
          'raw', X.shape[1], 'stat', S.shape[1], 'mean', M.shape[1], flush=True)

    folds = list(StratifiedKFold(5, shuffle=True, random_state=0).split(X[tr_all], y[tr_all]))
    X4tr, X4te = X4[tr_all], X4[te_all]
    Xtr, Str_, Mtr, ytr = X[tr_all], S[tr_all], M[tr_all], y[tr_all]
    Xte, Ste, Mte, yte = X[te_all], S[te_all], M[te_all], y[te_all]

    # ---- hyperparameter selection by 5-fold CV on the training split ----
    mu256, P256 = pca_fit(Xtr, 256)
    mu216, P216 = pca_fit(Xtr, min(216, Xtr.shape[1]))
    Ztr256 = (Xtr - mu256) @ P256
    Zte256 = (Xte - mu256) @ P256
    Ztr216 = (Xtr - mu216) @ P216
    Zte216 = (Xte - mu216) @ P216
    sel = {}
    best = (-1, None)
    for dim, Z in [(64, None), (256, Ztr256)]:
        if Z is None:
            mu_d, P_d = pca_fit(Xtr, dim)
            Z = (Xtr - mu_d) @ P_d
        for Cc in (1.0, 10.0, 100.0):
            v = cv_auc(lambda Cc=Cc, Z=Z: LinearSVC(C=Cc, dual=False, max_iter=10000), Z, ytr, folds)
            if v > best[0]:
                best = (v, ('pip', dim, Cc, mu_d if dim == 64 else mu256,
                            P_d if dim == 64 else P256))
    sel['PIP-SVM'] = {'cfg': best[1][:3], 'cv_auroc': round(best[0], 4)}
    pip_pca = {}
    for dim, mu_, P_ in [(64, mu_d, P_d), (256, mu256, P256)]:
        pip_pca[dim] = (mu_, P_)
    best = (-1, None)
    for Cc in (0.01, 0.1, 1.0):
        v = cv_auc(lambda Cc=Cc: make_pipeline(StandardScaler(), LogisticRegression(C=Cc, max_iter=2000)), Str_, ytr, folds)
        if v > best[0]:
            best = (v, Cc)
    sel['StatInv'] = {'cfg': best[1], 'cv_auroc': round(best[0], 4)}
    best = (-1, None)
    for Cc in (0.1, 1.0):
        v = cv_auc(lambda Cc=Cc: make_pipeline(StandardScaler(), LogisticRegression(C=Cc, max_iter=2000)), Ztr256, ytr, folds)
        if v > best[0]:
            best = (v, Cc)
    sel['raw+PCA+LR'] = {'cfg': best[1], 'cv_auroc': round(best[0], 4)}
    best = (-1, None)
    for Cc in (0.01, 0.1, 1.0):
        v = cv_auc(lambda Cc=Cc: make_pipeline(StandardScaler(), LogisticRegression(C=Cc, max_iter=2000)), Mtr, ytr, folds)
        if v > best[0]:
            best = (v, Cc)
    sel['mean-only'] = {'cfg': best[1], 'cv_auroc': round(best[0], 4)}
    print('selected', {k: (v['cfg'], v['cv_auroc']) for k, v in sel.items()}, flush=True)

    scores = {}
    # PIP-SVM
    _, dim_p, C_p = sel['PIP-SVM']['cfg']
    mu_p, P_p = pip_pca[dim_p]
    clf_p = LinearSVC(C=C_p, dual=False, max_iter=10000).fit((Xtr - mu_p) @ P_p, ytr)
    s_p = clf_p.decision_function((Xte - mu_p) @ P_p)
    sp_tr = clf_p.decision_function((Xtr - mu_p) @ P_p)
    scores['PIP-SVM'] = (sp_tr, s_p)
    # equal-dim PCA+LR
    clf_e = make_pipeline(StandardScaler(), LogisticRegression(C=sel['raw+PCA+LR']['cfg'], max_iter=2000)).fit(Ztr256, ytr)
    scores['raw+PCA+LR'] = (clf_e.decision_function(Ztr256), clf_e.decision_function(Zte256))
    # StatInv
    clf_s = make_pipeline(StandardScaler(), LogisticRegression(C=sel['StatInv']['cfg'], max_iter=2000)).fit(Str_, ytr)
    scores['StatInv'] = (clf_s.decision_function(Str_), clf_s.decision_function(Ste))
    # mean-only
    clf_m = make_pipeline(StandardScaler(), LogisticRegression(C=sel['mean-only']['cfg'], max_iter=2000)).fit(Mtr, ytr)
    scores['mean-only'] = (clf_m.decision_function(Mtr), clf_m.decision_function(Mte))

    # DeepSets (d=8, 10 epochs; CV-seeded)
    ntokens = int(np.prod(X.shape[1:]))
    bs = max(8, 2_000_000 // ntokens)
    Zf = np.zeros((len(Xtr), 3 * int(np.prod(shp[:-1]))), dtype=np.float32)
    for t, v in folds:
        m = train_ds(X4tr[t], ytr[t], 10, d=8, bs=bs, device=args.device)
        Zf[v] = embed(m, X4tr[v], device=args.device)
        del m
        torch.cuda.empty_cache()
    bestC, bestv = None, -1
    for Cc in (0.01, 0.1, 1.0):
        v = cv_auc(lambda Cc=Cc: make_pipeline(StandardScaler(), LogisticRegression(C=Cc, max_iter=2000)), Zf, ytr, folds)
        if v > bestv:
            bestv, bestC = v, Cc
    sel['DeepSets'] = {'cfg': {'d': 8, 'epochs': 10, 'C': bestC}, 'cv_auroc': round(bestv, 4)}
    m = train_ds(X4tr, ytr, 10, d=8, bs=bs, device=args.device)
    Ztr_d, Zte_d = embed(m, X4tr, device=args.device), embed(m, X4te, device=args.device)
    clf_d = make_pipeline(StandardScaler(), LogisticRegression(C=bestC, max_iter=2000)).fit(Ztr_d, ytr)
    scores['DeepSets'] = (clf_d.decision_function(Ztr_d), clf_d.decision_function(Zte_d))

    # ---- calibration + metrics ----
    out = {'n_images': n, 'n_train': len(tr), 'n_test': len(te),
           'attention_shape': list(shp), 'raw_dim': int(np.prod(shp)),
           'stat_dim': S.shape[1], 'mean_dim': M.shape[1],
           'selection': sel, 'metrics': {}}
    for k, (s_tr, s_te) in scores.items():
        fp, tp, _ = roc_curve(yte, s_te)
        fp_tr, tp_tr, thr_tr = roc_curve(ytr, s_tr)
        t95 = float(thr_tr[int(np.argmin(np.abs(tp_tr - 0.95)))])
        q99 = float(np.quantile(s_tr[:len(tr)], 0.99))
        out['metrics'][k] = {
            'AUROC': round(float(roc_auc_score(yte, s_te)), 4),
            'TPR@1%FPR': round(tpr_at_fpr(fp, tp, 0.01), 4),
            'pool_TPR@fpr1': round(float((s_tr[len(tr):] >= q99).mean()), 4),
            'test_FPR@fpr1': round(float((s_te[:len(te)] >= q99).mean()), 4),
            'test_FPR@tpr95': round(float((s_te[:len(te)] >= t95).mean()), 4),
        }
        print(k, out['metrics'][k], flush=True)

    # bootstrap CI: StatInv - best coordinate-fixed baseline
    best_fixed = max(['PIP-SVM', 'raw+PCA+LR'], key=lambda k: out['metrics'][k]['AUROC'])
    rng = np.random.default_rng(42)
    vals = []
    yy = np.r_[np.zeros(len(te)), np.ones(len(te))]
    for _ in range(args.n_boot):
        idx = rng.integers(0, len(te), len(te))
        ii = np.r_[idx, len(te) + idx]
        vals.append(roc_auc_score(yy[ii], scores['StatInv'][1][ii]) -
                    roc_auc_score(yy[ii], scores[best_fixed][1][ii]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    obs = out['metrics']['StatInv']['AUROC'] - out['metrics'][best_fixed]['AUROC']
    out['ci_StatInv_minus_best_fixed'] = [round(float(lo + obs - np.mean(vals)), 4),
                                          round(float(hi + obs - np.mean(vals)), 4)]
    out['best_fixed'] = best_fixed
    # token shuffle along the visual-token axis (last axis)
    perm_t = np.random.default_rng(42).permutation(shp[-1])
    Cp, Ap = C[te][:, :, :, perm_t], A[te][:, :, :, perm_t]
    Xp = np.concatenate([Cp.reshape(len(te), -1), Ap.reshape(len(te), -1)], 0)
    Sp = np.concatenate([np.stack([statvec_np(c, THREE) for c in Cp]),
                         np.stack([statvec_np(a, THREE) for a in Ap])])
    out['AUROC_shuffled'] = {
        'StatInv': round(float(roc_auc_score(yy, clf_s.decision_function(Sp))), 4),
        best_fixed: round(float(roc_auc_score(yy, clf_p.decision_function((Xp - mu_p) @ P_p))), 4)
        if best_fixed == 'PIP-SVM' else round(float(roc_auc_score(yy, clf_e.decision_function((Xp - mu256) @ P256))), 4),
    }
    Path(args.out).write_text(json.dumps(out, indent=2))
    print('wrote', args.out, flush=True)


if __name__ == '__main__':
    main()
