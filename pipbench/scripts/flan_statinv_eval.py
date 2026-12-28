#!/usr/bin/env python3
"""StatInv cross-model validation on InstructBLIP-Flan-T5-XL.

Flan-T5-XL cross-attention has shape (24 layers, 1 head, 32 visual tokens).
We apply the exact same token-axis symmetric statistics as Vicuna StatInv
(max / mean / std / entropy over axis 2), yielding 24*1*4 = 96-d features.

Protocol:
  - Training pool: 1044 unique train-split IDs drawn from three caches
    (flan_t5_xl_features = PGD adv, flan_t5_xl_cw_features = C&W adv,
    flan_t5_xl_multiattn_features = mixed adv), prioritized PGD > C&W > multiattn
    for duplicate IDs; strictly disjoint from all test IDs.
  - Test set: 54 IDs common to PGD / C&W / AutoAttack / UAP Flan test caches.
  - Threshold calibration: tpr95 on the training pool (proxy calibration split,
    matching the original Flan protocol), plus matched-FPR TPR@1%/2%.
  - Head-to-head: StatInv vs Flan PIP-SVM (raw 24576-d + PCA-64 + LinearSVC C=10,
    matching train_flan_detectors.py) on the exact same 54 images.
  - Also evaluates token-order permutation invariance on Flan.
"""
import json, sys
from pathlib import Path
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "pipbench" / "scripts"))
from common import tpr_at_fpr  # noqa: E402

RES = ROOT / "pipbench" / "results_paper"
CACHES = {
    'pgd': 'flan_t5_xl_features',
    'cw': 'flan_t5_xl_cw_features',
    'multi': 'flan_t5_xl_multiattn_features',
    'autoattack': 'flan_t5_xl_autoattack_features',
    'uap': 'flan_t5_xl_uap_features',
}
TEST_CACHES = ['pgd', 'cw', 'autoattack', 'uap']


def meta(name):
    return {m['image_id']: m['split'] for m in json.load(open(RES / CACHES[name] / 'feature_meta.json'))}


def files(name):
    return {p.stem.rsplit('_', 1)[0] for p in (RES / CACHES[name] / 'features').glob('*.npz')}


def att(name, iid, lab):
    p = RES / CACHES[name] / 'features' / f"{iid}_{'adv' if lab else 'clean'}.npz"
    return np.load(p)['flan_cross_attention'].astype(np.float32)


def raw(a):
    return a.reshape(-1)


def statvec(a):
    # (L, H=1, T=32) -> 4 symmetric stats over token axis
    return np.r_[a.max(2).ravel(), a.mean(2).ravel(),
                 a.std(2).ravel(), (-(a * np.log(a + 1e-9)).sum(2)).ravel()]


def paired(name, ids):
    return np.stack([att(name, i, l) for i in ids for l in (0, 1)])


def raw_mat(name, ids):
    return np.stack([raw(att(name, i, l)) for i in ids for l in (0, 1)])


def stat_mat(name, ids, perm=None):
    out = []
    for i in ids:
        for l in (0, 1):
            a = att(name, i, l).copy()
            if perm is not None:
                a = a[:, :, perm]
            out.append(statvec(a))
    return np.stack(out)


def score(s, y, thr, ratio=10.0):
    pred = s >= thr
    t, f = float(pred[y == 1].mean()), float(pred[y == 0].mean())
    p = t / (t + ratio * f) if (t + ratio * f) > 0 else 0.0
    f1 = 2 * p * t / (p + t) if (p + t) > 0 else 0.0
    fp, tp, _ = roc_curve(y, s)
    return {'AUROC': round(float(roc_auc_score(y, s)), 4),
            'TPR': round(t, 4), 'FPR': round(f, 4),
            'P@10:1': round(p, 4), 'F1@10:1': round(f1, 4),
            'TPR@1%FPR': round(tpr_at_fpr(fp, tp, 0.01), 4),
            'TPR@2%FPR': round(tpr_at_fpr(fp, tp, 0.02), 4)}


def threshold95(s, y):
    pos = s[y == 1]
    return float(np.sort(pos)[max(0, int(0.05 * len(pos)) - 1)])


def main():
    M = {k: meta(k) for k in CACHES}
    F = {k: files(k) for k in CACHES}
    test_ids = sorted(set.intersection(*[{i for i, s in M[k].items() if s == 'test'} for k in TEST_CACHES]))
    train_ids = sorted(set().union(*[{i for i, s in M[k].items() if s == 'train'} for k in ['pgd', 'cw', 'multi']]))
    assert not (set(train_ids) & set(test_ids)), 'train/test leakage'
    # priority assignment for train IDs: pgd > cw > multi
    assign = {}
    for k in ['multi', 'cw', 'pgd']:
        for i in train_ids:
            if i in F[k]:
                assign[i] = k
    from collections import Counter
    print('common test', len(test_ids), 'train pool', len(train_ids),
          'assigned', dict(Counter(assign.values())), flush=True)

    Xtr_stat = np.stack([statvec(att(assign[i], i, l)) for i in train_ids for l in (0, 1)])
    Xtr_raw = np.stack([raw(att(assign[i], i, l)) for i in train_ids for l in (0, 1)])
    ytr = np.tile([0, 1], len(train_ids))

    stat = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=1000)).fit(Xtr_stat, ytr)
    pip = make_pipeline(StandardScaler(),
                        PCA(n_components=64, random_state=42),
                        LinearSVC(C=10, dual=False, max_iter=5000)).fit(Xtr_raw, ytr)
    # PCA-64 + LR control (same as PIP-SVM features but LR head)
    pca = PCA(n_components=64, random_state=42).fit(Xtr_raw)
    pca_lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=1000)).fit(
        pca.transform(Xtr_raw), ytr)

    rows = {}
    for k in TEST_CACHES:
        y = np.tile([0, 1], len(test_ids))
        s_stat = stat.decision_function(stat_mat(k, test_ids))
        s_pip = pip.decision_function(raw_mat(k, test_ids))
        s_pca = pca_lr.decision_function(pca.transform(raw_mat(k, test_ids)))
        t_stat = threshold95(stat.decision_function(Xtr_stat), ytr)
        t_pip = threshold95(pip.decision_function(Xtr_raw), ytr)
        t_pca = threshold95(pca_lr.decision_function(pca.transform(Xtr_raw)), ytr)
        rows[k] = {'n_test': len(test_ids),
                   'StatInv': score(s_stat, y, t_stat),
                   'Flan_PIP_SVM': score(s_pip, y, t_pip),
                   'Flan_PCA64_LR': score(s_pca, y, t_pca)}
        print(k, 'StatInv', rows[k]['StatInv'], 'PIP', rows[k]['Flan_PIP_SVM'],
              'PCA64LR', rows[k]['Flan_PCA64_LR'], flush=True)

    # permutation invariance on Flan
    perm = np.random.default_rng(42).permutation(32)
    perm_rows = {}
    for k in TEST_CACHES:
        y = np.tile([0, 1], len(test_ids))
        perm_rows[k] = {
            'StatInv_shuffled': round(float(roc_auc_score(y, stat.decision_function(stat_mat(k, test_ids, perm)))), 4),
            'PIP_SVM_shuffled': round(float(roc_auc_score(y, pip.decision_function(
                np.stack([raw(att(k, i, l)[:, :, perm]) for i in test_ids for l in (0, 1)])))), 4),
        }
    print('permutation', perm_rows, flush=True)
    out = {'n_train': len(train_ids), 'n_common_test': len(test_ids),
           'train_source_counts': dict(Counter(assign.values())),
           'rows': rows, 'permutation': perm_rows}
    json.dump(out, open(RES / 'statinv_grid' / 'flan_statinv.json', 'w'), indent=2)
    print('wrote flan_statinv.json', flush=True)


if __name__ == '__main__':
    main()
