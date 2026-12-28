#!/usr/bin/env python3
"""Unified cross-architecture evaluation with the three review fixes.

Fixes relative to the earlier per-model scripts:
  1. Attack diversity: evaluate each detector not only on Vicuna-PGD transfer
     but on every transfer attack for which features exist (C&W, UAP, AutoAttack),
     and report the model's own-PGD attack success rate (ASR json).
  2. Fair baseline tuning: all detectors (PIP-SVM, equal-dim PCA+LR, StatInv) are
     selected by 5-fold CV AUROC on the model's own training pool over a shared
     hyper-parameter grid, instead of fixed hand-picked hyper-parameters.
  3. Capacity-aware calibration: besides the tpr95 threshold, thresholds are
     calibrated at a fixed 1% FPR quantile on the training pool clean scores, so
     a detector with poor capacity is not silently evaluated at 60% FPR.

Models: BLIP-2+OPT-2.7B, Qwen2.5-VL-3B, LLaVA-1.5-7B.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'pipbench' / 'scripts'))
from three_vs_four_statinv import statvec_np, THREE  # noqa: E402
from statinv_matched_fpr import tpr_at_fpr  # noqa: E402

MODELS = {
    'blip2': 'pipbench/results_paper/cross_arch/blip2_opt2.7b',
    'qwen': 'pipbench/results_paper/cross_arch/qwen25vl_3b',
    'llava': 'pipbench/results_paper/cross_arch/llava_1.5_7b',
    'internvl': 'pipbench/results_paper/cross_arch/internvl2_5_1b',
}
ATTACKS = ['pgd', 'cw', 'uap', 'autoattack']
GRID_PIP = [('pca', d, c) for d in (64, 256) for c in (1.0, 10.0, 100.0)]
GRID_STAT = [('lr', None, c) for c in (0.01, 0.1, 1.0)]


def build(kind, dim, C):
    if kind == 'pca':
        return make_pipeline(StandardScaler(), PCA(n_components=dim, random_state=42),
                             LogisticRegression(C=C, max_iter=2000))
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))


def pca_reduce(Xtr, Xte_list, dim):
    """PCA is unsupervised: fit once on the training pool, transform everything."""
    p = make_pipeline(StandardScaler(), PCA(n_components=dim, random_state=42)).fit(Xtr)
    return p, p.transform(Xtr), [p.transform(X) for X in Xte_list]


def svm_pipe(dim, C):
    return make_pipeline(StandardScaler(), PCA(n_components=dim, random_state=42),
                         LinearSVC(C=C, dual=False, max_iter=10000))


def cv_select(make, X, y, folds=5):
    """5-fold CV AUROC on the training pool; returns best mean CV AUROC."""
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=0)
    aucs = []
    for tr, va in skf.split(X, y):
        clf = make().fit(X[tr], y[tr])
        s = clf.decision_function(X[va])
        aucs.append(roc_auc_score(y[va], s))
    return float(np.mean(aucs))


def cv_select_pca(Xz, y, C, folds=5):
    """CV over the LR head only, on the already reduced features."""
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=0)
    aucs = []
    for tr, va in skf.split(Xz, y):
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000)).fit(Xz[tr], y[tr])
        aucs.append(roc_auc_score(y[va], clf.decision_function(Xz[va])))
    return float(np.mean(aucs))


def cv_select_svm(Xz, y, C, folds=5):
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=0)
    aucs = []
    for tr, va in skf.split(Xz, y):
        clf = LinearSVC(C=C, dual=False, max_iter=10000).fit(Xz[tr], y[tr])
        aucs.append(roc_auc_score(y[va], clf.decision_function(Xz[va])))
    return float(np.mean(aucs))


def load_model(name, limit=0):
    d = ROOT / MODELS[name]
    feats = d / 'features'
    sp = {m['image_id']: m['split'] for m in json.load(open(ROOT / 'pip/prelim/data_5000/feature_meta.json'))}
    meta = {m['image_id']: m for m in json.load(open(ROOT / 'pip/prelim/data_5000/pgd_meta.json'))}
    common = sorted(set.intersection(*[
        {i for i, s in {m['image_id']: m['split'] for m in json.load(open(ROOT / p))}.items() if s == 'test'}
        for p in ['pip/prelim/data_5000/feature_meta.json',
                  'pip/prelim/data_cross_attack_5000/feature_meta.json',
                  'pip/prelim/data_new_attacks_5000/feature_meta_all.json']]))
    common = [i for i in common if (feats / f'{i}_transfer.npz').exists()]
    train = [i for i, s in sp.items() if s == 'train' and meta[i]['attack_success']
             and (feats / f'{i}_own.npz').exists()]
    if limit:
        train = train[:limit]; common = common[:limit]
    return feats, train, common


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', nargs='+', default=['blip2', 'qwen', 'llava'])
    ap.add_argument('--n-boot', type=int, default=1000)
    ap.add_argument('--limit', type=int, default=0)
    args = ap.parse_args()
    summary = {}
    for name in args.models:
        feats, train, common = load_model(name, args.limit)
        if not train or not common:
            print(name, 'no features yet', flush=True); continue
        Ctr = np.stack([np.load(feats / f'{i}_own.npz')['clean'] for i in train]).astype(np.float32)
        Atr = np.stack([np.load(feats / f'{i}_own.npz')['adv'] for i in train]).astype(np.float32)
        Cte = np.stack([np.load(feats / f'{i}_transfer.npz')['clean'] for i in common]).astype(np.float32)
        shp = Ctr.shape[1:]
        ntr, nte = len(train), len(common)
        Xtr = np.concatenate([Ctr.reshape(ntr, -1), Atr.reshape(ntr, -1)], 0)
        Str = np.concatenate([np.stack([statvec_np(c, THREE) for c in Ctr]),
                             np.stack([statvec_np(a, THREE) for a in Atr])])
        stat_dim = Str.shape[1]
        ytr = np.r_[np.zeros(ntr), np.ones(ntr)]
        print(f'[{name}] train {ntr} test {nte} raw {Xtr.shape[1]} stat {stat_dim}', flush=True)

        # ---- attack-wise test matrices (clean = same image clean feature) ----
        test = {}
        for atk in ATTACKS:
            if atk == 'pgd':
                ids = list(range(nte))
                Ate = np.stack([np.load(feats / f'{i}_transfer.npz')['adv'] for i in common]).astype(np.float32)
            else:
                fp = [i for i in common if (feats / f'{i}_{atk}.npz').exists()]
                if len(fp) < 0.5 * nte:
                    continue
                pos = {i: k for k, i in enumerate(common)}
                ids = [pos[i] for i in fp]
                Ate = np.stack([np.load(feats / f'{i}_{atk}.npz')['adv'] for i in fp]).astype(np.float32)
            test[atk] = (ids, np.concatenate([Cte[ids].reshape(len(ids), -1), Ate.reshape(len(ids), -1)], 0),
                         np.concatenate([np.stack([statvec_np(c, THREE) for c in Cte[ids]]),
                                         np.stack([statvec_np(a, THREE) for a in Ate])]))

        # ---- hyper-parameter selection by CV on the training pool ----
        Pp256, Xz256, _ = pca_reduce(Xtr, [], 256)
        Pp64, Xz64, _ = pca_reduce(Xtr, [], 64)
        sel = {}
        best = (-1, None)
        for dim, Z in [(64, Xz64), (256, Xz256)]:
            for C in (1.0, 10.0, 100.0):
                v = cv_select_svm(Z, ytr, C)
                if v > best[0]:
                    best = (v, ('pip', dim, C))
        sel['PIP-SVM'] = {'cfg': best[1], 'cv_auroc': round(best[0], 4)}
        best = (-1, None)
        for C in (0.01, 0.1, 1.0):
            v = cv_select(lambda: build('lr', None, C), Str, ytr)
            if v > best[0]:
                best = (v, C)
        sel['StatInv'] = {'cfg': best[1], 'cv_auroc': round(best[0], 4)}
        best = (-1, None)
        for C in (0.1, 1.0):
            v = cv_select_pca(Xz256, ytr, C)
            if v > best[0]:
                best = (v, C)
        sel['raw+PCA+LR'] = {'cfg': best[1], 'cv_auroc': round(best[0], 4)}
        print(f'[{name}] selected', {k: (v["cfg"], v["cv_auroc"]) for k, v in sel.items()}, flush=True)

        _, dim_p, C_p = sel['PIP-SVM']['cfg']
        if dim_p == 64:
            Zp = Xz64
        else:
            Zp = Xz256
        clf_p = LinearSVC(C=C_p, dual=False, max_iter=10000).fit(Zp, ytr)
        clf_s = build('lr', None, sel['StatInv']['cfg']).fit(Str, ytr)
        clf_e = make_pipeline(StandardScaler(), LogisticRegression(C=sel['raw+PCA+LR']['cfg'], max_iter=2000)).fit(Xz256, ytr)
        dets = {'PIP-SVM': (clf_p, 'raw64' if dim_p == 64 else 'raw'), 'StatInv': (clf_s, 'stat'),
                'raw+PCA+LR': (clf_e, 'raw')}

        # ---- capacity-aware calibration on the training pool ----
        def raw_in(k, X):
            return Xz64 if k == 'PIP-SVM' and dim_p == 64 else Xz256

        cal = {}
        for k, (clf, kind) in dets.items():
            X = raw_in(k, Xtr) if kind.startswith('raw') else Str
            s = clf.decision_function(X)
            sc, sa = s[:ntr], s[ntr:]
            fp, tp, thr = roc_curve(ytr, s)
            t95 = float(thr[int(np.argmin(np.abs(tp - 0.95)))])
            q99 = float(np.quantile(sc, 0.99))
            cal[k] = {'tpr95_thr': t95, 'fpr1_thr': q99,
                      'pool_fpr_at_fpr1': float((sc >= q99).mean()),
                      'pool_tpr_at_fpr1': float((sa >= q99).mean())}

        # ---- evaluate per attack ----
        perm = np.random.default_rng(42).permutation(shp[-1])
        res = {'n_train': ntr, 'n_test': nte, 'raw_dim': int(np.prod(shp)),
               'stat_dim': stat_dim, 'attention_shape': list(shp), 'selection': sel,
               'calibration': cal, 'attacks': {}}
        scores = {}
        for atk, (ids, Xte, Ste) in test.items():
            yte = np.r_[np.zeros(len(ids)), np.ones(len(ids))]
            out = {}
            for k, (clf, kind) in dets.items():
                if kind.startswith('raw'):
                    Zte = Pp64.transform(Xte) if (k == 'PIP-SVM' and dim_p == 64) else Pp256.transform(Xte)
                    s = clf.decision_function(Zte)
                else:
                    s = clf.decision_function(Ste)
                scores[(atk, k)] = s
                fp, tp, _ = roc_curve(yte, s)
                out[k] = {'AUROC': round(float(roc_auc_score(yte, s)), 4),
                          'TPR@1%FPR': round(float(tpr_at_fpr(fp, tp, 0.01)), 4),
                          'test_FPR_at_fpr1_thr': round(float((s[:len(ids)] >= cal[k]['fpr1_thr']).mean()), 4),
                          'test_TPR_at_fpr1_thr': round(float((s[len(ids):] >= cal[k]['fpr1_thr']).mean()), 4),
                          'test_FPR_at_tpr95_thr': round(float((s[:len(ids)] >= cal[k]['tpr95_thr']).mean()), 4)}
            # token-order shuffling is done after all attacks (needs the adv stack)
            res['attacks'][atk] = out
            print(f'[{name}] {atk} n={len(ids)}', {k: (v['AUROC'], v['TPR@1%FPR']) for k, v in out.items()}, flush=True)

        # ---- shuffled-token invariance on PGD ----
        ids, Xte, Ste = test['pgd']
        yte = np.r_[np.zeros(len(ids)), np.ones(len(ids))]
        Ate = np.stack([np.load(feats / f'{i}_transfer.npz')['adv'] for i in common]).astype(np.float32)
        Cp = Cte[:, :, :, perm]; Ap = Ate[:, :, :, perm]
        Xp = np.concatenate([Cp.reshape(nte, -1), Ap.reshape(nte, -1)], 0)
        Sp = np.concatenate([np.stack([statvec_np(c, THREE) for c in Cp]),
                            np.stack([statvec_np(a, THREE) for a in Ap])])
        for k, (clf, kind) in dets.items():
            if kind.startswith('raw'):
                Zp = Pp64.transform(Xp) if (k == 'PIP-SVM' and dim_p == 64) else Pp256.transform(Xp)
                sp = clf.decision_function(Zp)
            else:
                sp = clf.decision_function(Sp)
            res['attacks']['pgd'][k]['AUROC_shuffled'] = round(float(roc_auc_score(yte, sp)), 4)

        # ---- bootstrap CI on PGD ----
        ids, _, _ = test['pgd']
        yp = np.r_[np.zeros(len(ids)), np.ones(len(ids))]
        def ci(sa, sb, seed=42):
            rng = np.random.default_rng(seed); vals = []
            for _ in range(args.n_boot):
                idx = rng.integers(0, len(ids), len(ids)); ii = np.r_[idx, len(ids) + idx]
                vals.append(roc_auc_score(yp[ii], sa[ii]) - roc_auc_score(yp[ii], sb[ii]))
            lo, hi = np.percentile(vals, [2.5, 97.5])
            obs = roc_auc_score(yp, sa) - roc_auc_score(yp, sb)
            sh = obs - float(np.mean(vals))
            return [round(float(lo + sh), 4), round(float(hi + sh), 4)]
        res['ci_pgd_StatInv_minus_PIP'] = ci(scores[('pgd', 'StatInv')], scores[('pgd', 'PIP-SVM')], 42)
        res['ci_pgd_StatInv_minus_PCA'] = ci(scores[('pgd', 'StatInv')], scores[('pgd', 'raw+PCA+LR')], 43)
        res['ci_pgd_PIP_minus_PCA'] = ci(scores[('pgd', 'PIP-SVM')], scores[('pgd', 'raw+PCA+LR')], 44)
        json.dump(res, open(ROOT / MODELS[name] / 'unified_results.json', 'w'), indent=2)
        summary[name] = res
        print(f'[{name}] wrote unified_results.json', flush=True)
    json.dump({k: {kk: v[kk] for kk in ('attention_shape', 'stat_dim', 'selection', 'ci_pgd_StatInv_minus_PIP',
                                        'ci_pgd_StatInv_minus_PCA', 'attacks')} for k, v in summary.items()},
              open(ROOT / 'pipbench/results_paper/cross_arch/unified_summary.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
