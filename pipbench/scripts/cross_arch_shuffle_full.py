#!/usr/bin/env python3
"""Full token-shuffle audit for the 4 cross-architecture detectors.

Uses the exact same train/test split, CV-selected hyperparameters and
test-time fixed random permutation (seed 42) as own_model_eval.py, but
evaluates every detector under shuffled visual tokens (StatInv is exactly
invariant). Writes <model_dir>/shuffle_full.json.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'pipbench' / 'scripts'))
from three_vs_four_statinv import statvec_np, THREE


def pca_fit(Z, dim):
    mu = Z.mean(0, keepdims=True)
    _, S, Vt = np.linalg.svd(Z - mu, full_matrices=False)
    return mu, Vt[:dim].T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model-dir', required=True)
    ap.add_argument('--suffix', default='', help='feature filename suffix, e.g. own or own_pip; auto-detected if empty')
    ap.add_argument('--val-frac', type=float, default=0.2)
    ap.add_argument('--split-seed', type=int, default=0)
    ap.add_argument('--shuffle-seed', type=int, default=42)
    args = ap.parse_args()

    fdir = Path(args.model_dir) / 'features'
    suffix = args.suffix
    if not suffix:
        res_check = json.loads((Path(args.model_dir) / 'own_model_results.json').read_text())
        n_expected = res_check['n_images']
        for cand in ('own_pip', 'own'):
            cand_ids = sorted(p.name.replace(f'_{cand}.npz', '') for p in fdir.glob(f'*_{cand}.npz'))
            if len(cand_ids) == n_expected:
                suffix = cand
                break
        if not suffix:
            raise RuntimeError(f'cannot auto-detect feature suffix for {args.model_dir} (expected {n_expected} images)')
    ids = sorted(p.name.replace(f'_{suffix}.npz', '') for p in fdir.glob(f'*_{suffix}.npz'))
    C = np.stack([np.load(fdir / f'{i}_{suffix}.npz')['clean'] for i in ids]).astype(np.float32)
    A = np.stack([np.load(fdir / f'{i}_{suffix}.npz')['adv'] for i in ids]).astype(np.float32)
    shp = C.shape[1:]
    n = len(ids)
    perm = np.random.default_rng(args.split_seed).permutation(n)
    ntr = int(n * (1 - args.val_frac))
    tr, te = perm[:ntr], perm[ntr:]
    tr_all, te_all = np.r_[tr, n + tr], np.r_[te, n + te]
    ytr, yte = np.r_[np.zeros(len(tr)), np.ones(len(tr))], np.r_[np.zeros(len(te)), np.ones(len(te))]
    res = json.loads((Path(args.model_dir) / 'own_model_results.json').read_text())
    sel = res['selection']
    Cte, Ate = C[te], A[te]
    pt = np.random.default_rng(args.shuffle_seed).permutation(shp[-1])
    Cp, Ap = Cte[:, :, :, pt], Ate[:, :, :, pt]
    Cc, Ac = C[tr], A[tr]
    Xtr = np.concatenate([Cc.reshape(len(tr), -1), Ac.reshape(len(tr), -1)], 0)
    Xte = np.concatenate([Cte.reshape(len(te), -1), Ate.reshape(len(te), -1)], 0)
    Xp = np.concatenate([Cp.reshape(len(te), -1), Ap.reshape(len(te), -1)], 0)
    Str_ = np.concatenate([np.stack([statvec_np(c, THREE) for c in Cc]),
                           np.stack([statvec_np(a, THREE) for a in Ac])], 0)
    Ste = np.concatenate([np.stack([statvec_np(c, THREE) for c in Cte]),
                          np.stack([statvec_np(a, THREE) for a in Ate])], 0)
    Sp = np.concatenate([np.stack([statvec_np(c, THREE) for c in Cp]),
                         np.stack([statvec_np(a, THREE) for a in Ap])], 0)
    Mtr = np.concatenate([Cc.mean(2).reshape(len(tr), -1), Ac.mean(2).reshape(len(tr), -1)], 0)
    Mte = np.concatenate([Cte.mean(2).reshape(len(te), -1), Ate.mean(2).reshape(len(te), -1)], 0)
    Mp = np.concatenate([Cp.mean(2).reshape(len(te), -1), Ap.mean(2).reshape(len(te), -1)], 0)

    out = {'model_dir': str(Path(args.model_dir).name), 'feature_suffix': suffix,
           'attention_shape': list(shp), 'shuffle_seed': args.shuffle_seed}
    # PIP-SVM
    dim_p, C_p = sel['PIP-SVM']['cfg'][1], sel['PIP-SVM']['cfg'][2]
    mu_p, P_p = pca_fit(Xtr, dim_p)
    clf_p = LinearSVC(C=C_p, dual=False, max_iter=10000).fit((Xtr - mu_p) @ P_p, ytr)
    out['PIP-SVM'] = {'clean': round(float(roc_auc_score(yte, clf_p.decision_function((Xte - mu_p) @ P_p))), 4),
                      'shuffled': round(float(roc_auc_score(yte, clf_p.decision_function((Xp - mu_p) @ P_p))), 4),
                      'pca_dim': dim_p}
    # equal-dim raw+PCA+LR (PCA-256 in own_model_eval.py)
    mu_e, P_e = pca_fit(Xtr, 256)
    clf_e = make_pipeline(StandardScaler(), LogisticRegression(C=sel['raw+PCA+LR']['cfg'], max_iter=2000)).fit(
        (Xtr - mu_e) @ P_e, ytr)
    out['raw+PCA+LR'] = {'clean': round(float(roc_auc_score(yte, clf_e.decision_function((Xte - mu_e) @ P_e))), 4),
                         'shuffled': round(float(roc_auc_score(yte, clf_e.decision_function((Xp - mu_e) @ P_e))), 4),
                         'pca_dim': 256}
    # StatInv
    clf_s = make_pipeline(StandardScaler(), LogisticRegression(C=sel['StatInv']['cfg'], max_iter=2000)).fit(Str_, ytr)
    out['StatInv'] = {'clean': round(float(roc_auc_score(yte, clf_s.decision_function(Ste))), 4),
                      'shuffled': round(float(roc_auc_score(yte, clf_s.decision_function(Sp))), 4)}
    # mean-only
    clf_m = make_pipeline(StandardScaler(), LogisticRegression(C=sel['mean-only']['cfg'], max_iter=2000)).fit(Mtr, ytr)
    out['mean-only'] = {'clean': round(float(roc_auc_score(yte, clf_m.decision_function(Mte))), 4),
                        'shuffled': round(float(roc_auc_score(yte, clf_m.decision_function(Mp))), 4)}
    # DeepSets: reuse the seed-0 trained model from own_model_eval if seed sweep exists; otherwise CPU skip
    fp = Path(args.model_dir) / 'shuffle_full.json'
    fp.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2), flush=True)
    print('wrote', fp, flush=True)


if __name__ == '__main__':
    main()
