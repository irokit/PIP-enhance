#!/usr/bin/env python3
"""Quick diagnostic: how much of StatInv's gain is 'invariance' vs plain regularization?

Ablations (PGD-only training, 974 common test images, matched protocol):
  1. single statistics: max / mean / std / entropy
  2. leave-one-out triples
  3. PCA-64 / PCA-256 on raw 32768-d attention + LogisticRegression(C=0.1)
  4. permutation test: shuffle the 32 visual query tokens at test time
"""
import json, sys
from pathlib import Path
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "pipbench" / "scripts"))
from evaluate_extended_training_grid import load, stack, fit, threshold95  # noqa: E402


def part(a, which):
    idx = {'max': 0, 'mean': 1, 'std': 2, 'ent': 3}
    blocks = [a.max(2), a.mean(2), a.std(2), -(a * np.log(a + 1e-9)).sum(2)]
    return np.concatenate([blocks[j].ravel() for j in [idx[w] for w in which]])


def feat(store, ids, which, perm=None):
    out = []
    for i in ids:
        for l in (0, 1):
            a = store[(i, l)]['pip_attention'].reshape(32, 32, 32).copy()
            if perm is not None:
                a = a[:, :, perm]
            out.append(part(a, which))
    return np.stack(out).astype(np.float32)


def main():
    stores = {'pgd': load(ROOT/'pip/prelim/data_5000/features/pgd'),
              'cw': load(ROOT/'pip/prelim/data_cross_attack_5000/features/cw'),
              'uap': load(ROOT/'pip/prelim/data_new_attacks_5000/features/uap'),
              'autoattack': load(ROOT/'pip/prelim/data_new_attacks_5000/features/autoattack')}
    sp_pgd = {m['image_id']: m['split'] for m in json.load(open(ROOT/'pip/prelim/data_5000/feature_meta.json'))}
    sp_cw = {m['image_id']: m['split'] for m in json.load(open(ROOT/'pip/prelim/data_cross_attack_5000/feature_meta.json')) if m.get('attack')=='cw'}
    sp_new = {m['image_id']: m['split'] for m in json.load(open(ROOT/'pip/prelim/data_new_attacks_5000/feature_meta_all.json'))}
    tr = [i for i,v in sp_pgd.items() if v=='train']
    va = [i for i,v in sp_pgd.items() if v=='val']
    test = {k: sorted(set.intersection(*[{i for i,v in sp.items() if v=='test'} for sp in (sp_pgd,sp_cw,sp_new)]))
            for k in stores}
    test = {k: [i for i in ids if (i,0) in stores[k] and (i,1) in stores[k]] for k,ids in test.items()}
    common = sorted(set.intersection(*(set(v) for v in test.values())))
    yva = np.tile([0,1], len(va)); yte = np.tile([0,1], len(common))
    rng = np.random.default_rng(42)
    perm = rng.permutation(32)

    res = {}
    def run(name, Xtr, Xva, Xte_by_atk, clf=None):
        if clf is None:
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=1000)).fit(
                Xtr, np.tile([0,1], len(Xtr)//2))
        res[name] = {k: round(float(roc_auc_score(yte, clf.decision_function(v))), 4) for k,v in Xte_by_atk.items()}
        print(name, res[name], flush=True)
        return clf

    print('common test', len(common), 'train', len(tr), flush=True)
    # 1. raw PIP-SVM baseline + PCA variants
    Xtr_raw = stack(stores['pgd'], tr, ['pip_attention'])
    Xva_raw = stack(stores['pgd'], va, ['pip_attention'])
    Xte_raw = {k: stack(stores[k], common, ['pip_attention']) for k in stores}
    svm = fit(Xtr_raw, np.tile([0,1], len(tr)))
    res['PIP_SVM_raw'] = {k: round(float(roc_auc_score(yte, svm.decision_function(v))), 4) for k,v in Xte_raw.items()}
    print('PIP_SVM_raw', res['PIP_SVM_raw'], flush=True)
    for k in [64, 256]:
        p = PCA(min(k, Xtr_raw.shape[0]-1), random_state=42).fit(Xtr_raw)
        run(f'raw+PCA{k}+LR', p.transform(Xtr_raw), None, {a: p.transform(v) for a,v in Xte_raw.items()})
    # 2. statistic ablations
    sets = {'max':['max'],'mean':['mean'],'std':['std'],'ent':['ent'],
            'no_max':['mean','std','ent'],'no_mean':['max','std','ent'],
            'no_std':['max','mean','ent'],'no_ent':['max','mean','std'],
            'full':['max','mean','std','ent']}
    for name, w in sets.items():
        Xtr = feat(stores['pgd'], tr, w)
        Xte = {a: feat(stores[a], common, w) for a in stores}
        run(name, Xtr, None, Xte)
    # 3. permutation test on raw PIP and StatInv
    Xtr_full = feat(stores['pgd'], tr, sets['full'])
    clf_full = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=1000)).fit(
        Xtr_full, np.tile([0,1], len(tr)))
    res['full'] = {k: round(float(roc_auc_score(yte, clf_full.decision_function(
        feat(stores[k], common, sets['full'])))), 4) for k in stores}
    print('full', res['full'], flush=True)
    def raw_shuffled(src, ids, p):
        return np.stack([
            src[(i,l)]['pip_attention'].reshape(32,32,32)[:, :, p].ravel() for i in ids for l in (0,1)])
    res['perm_test'] = {
        'PIP_SVM_clean': res['PIP_SVM_raw'],
        'PIP_SVM_shuffled': {k: round(float(roc_auc_score(yte, svm.decision_function(raw_shuffled(stores[k], common, perm)))), 4) for k in stores},
        'StatInv_clean': res['full'],
        'StatInv_shuffled': {k: round(float(roc_auc_score(yte, clf_full.decision_function(feat(stores[k], common, sets['full'], perm)))), 4) for k in stores},
    }
    print('perm_test', json.dumps(res['perm_test'], indent=2), flush=True)
    json.dump(res, open(ROOT/'pipbench/results_paper/statinv_grid/ablation_diag.json','w'), indent=2)


if __name__ == '__main__':
    main()
