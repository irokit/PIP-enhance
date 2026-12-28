#!/usr/bin/env python3
"""Matched-FPR comparison of StatInv vs PIP-SVM on the 974 common test images.

For three representative training conditions (PGD only, PGD+CW, four-attack),
report AUROC and TPR at a common FPR of 1% and 2% for both detectors. This
avoids the confound of default tpr95 thresholds selecting different operating
points when FPR differs by an order of magnitude.
"""
import json, sys
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "pipbench" / "scripts"))
from evaluate_extended_training_grid import load, stack, fit  # noqa: E402
from three_vs_four_statinv import statvec_np, THREE  # noqa: E402


def tpr_at_fpr(fpr, tpr, target):
    i = np.searchsorted(fpr, target, side='right')
    if i <= 0: return float(tpr[0])
    if i >= len(fpr): return float(tpr[-1])
    if fpr[i] == target: return float(tpr[i])
    w = (target - fpr[i-1]) / max(1e-12, fpr[i] - fpr[i-1])
    return float(tpr[i-1] + w * (tpr[i] - tpr[i-1]))


def main():
    stores = {'pgd': load(ROOT/'pip/prelim/data_5000/features/pgd'),
              'cw': load(ROOT/'pip/prelim/data_cross_attack_5000/features/cw'),
              'uap': load(ROOT/'pip/prelim/data_new_attacks_5000/features/uap'),
              'autoattack': load(ROOT/'pip/prelim/data_new_attacks_5000/features/autoattack')}
    sp_pgd = json.load(open(ROOT/'pip/prelim/data_5000/feature_meta.json'))
    sp_cw = json.load(open(ROOT/'pip/prelim/data_cross_attack_5000/feature_meta.json'))
    sp_new = json.load(open(ROOT/'pip/prelim/data_new_attacks_5000/feature_meta_all.json'))
    tr = {k: [i for i,v in sp.items() if v=='train'] for k,sp in
          [('pgd',{m['image_id']:m['split'] for m in sp_pgd}),
           ('cw',{m['image_id']:m['split'] for m in sp_cw if m.get('attack')=='cw'}),
           ('autoattack',{m['image_id']:m['split'] for m in sp_new}),
           ('uap',{m['image_id']:m['split'] for m in sp_new})]}
    test_ids = {k: [i for i,v in sp.items() if v=='test' and (i,0) in s and (i,1) in s]
                for k,(s,sp) in enumerate([])} if False else None
    sp_all = {'pgd': {m['image_id']:m['split'] for m in sp_pgd},
              'cw': {m['image_id']:m['split'] for m in sp_cw if m.get('attack')=='cw'},
              'autoattack': {m['image_id']:m['split'] for m in sp_new},
              'uap': {m['image_id']:m['split'] for m in sp_new}}
    test_ids = {k: [i for i,v in sp_all[k].items() if v=='test' and (i,0) in stores[k] and (i,1) in stores[k]]
                for k in stores}
    common = sorted(set.intersection(*(set(v) for v in test_ids.values())))
    yte = np.tile([0,1],len(common))
    def st(src, ids):
        return np.stack([statvec_np(stores[src][(i,l)]['pip_attention'].reshape(32,32,32), THREE) for i in ids for l in (0,1)]).astype(np.float32)
    conds = {
        'PGD': [('pgd', tr['pgd'])],
        'PGD+CW': [('pgd', tr['pgd']), ('cw', tr['cw'])],
        'PGD+CW+AutoAttack+UAP': [('pgd', tr['pgd']), ('cw', tr['cw']),
                                  ('autoattack', tr['autoattack']), ('uap', tr['uap'])],
    }
    rows = []
    for cond, src_ids in conds.items():
        ytr = np.tile([0,1], sum(len(ids) for _,ids in src_ids))
        pip = fit(np.vstack([stack(stores[s], ids, ['pip_attention']) for s,ids in src_ids]), ytr)
        stat = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=1000)).fit(
            np.vstack([st(s, ids) for s,ids in src_ids]), ytr)
        for atk in ['pgd','cw','autoattack','uap']:
            spip = pip.decision_function(stack(stores[atk], common, ['pip_attention']))
            sstat = stat.decision_function(st(atk, common))
            fp_p, tp_p, _ = roc_curve(yte, spip)
            fp_s, tp_s, _ = roc_curve(yte, sstat)
            rows.append({'train':cond,'test':atk,
                'PIP_AUROC':round(float(roc_auc_score(yte,spip)),4),
                'StatInv_AUROC':round(float(roc_auc_score(yte,sstat)),4),
                'PIP_TPR@1%FPR':round(tpr_at_fpr(fp_p,tp_p,0.01),4),
                'StatInv_TPR@1%FPR':round(tpr_at_fpr(fp_s,tp_s,0.01),4),
                'PIP_TPR@2%FPR':round(tpr_at_fpr(fp_p,tp_p,0.02),4),
                'StatInv_TPR@2%FPR':round(tpr_at_fpr(fp_s,tp_s,0.02),4)})
            r = rows[-1]
            print(f"{cond:23s} {atk:10s} AUROC {r['PIP_AUROC']:.4f}->{r['StatInv_AUROC']:.4f} "
                  f"TPR@1% {r['PIP_TPR@1%FPR']:.4f}->{r['StatInv_TPR@1%FPR']:.4f} "
                  f"TPR@2% {r['PIP_TPR@2%FPR']:.4f}->{r['StatInv_TPR@2%FPR']:.4f}", flush=True)
    json.dump({'n_common_test':len(common),'rows':rows},
              open(ROOT/'pipbench/results_paper/statinv_grid/matched_fpr.json','w'), indent=2)


if __name__ == '__main__':
    main()
