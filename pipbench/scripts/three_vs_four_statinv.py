#!/usr/bin/env python3
"""Head-to-head comparison of 4-stat (max/mean/std/ent) vs 3-stat (max/mean/ent)
StatInv on (a) Vicuna-7B 9x4 multi-attack grid and (b) Flan-T5-XL cross-model test.

Both variants use identical data, splits, thresholds and classifier
(StandardScaler + LogisticRegression C=0.1).
"""
import json, sys
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "pipbench" / "scripts"))
from evaluate_extended_training_grid import load, splits, threshold95, best_f1, score, RATIO  # noqa: E402
from flan_statinv_eval import CACHES, TEST_CACHES, meta, files, att, threshold95 as t95  # noqa: E402

FOUR = ['max', 'mean', 'std', 'ent']
THREE = ['max', 'mean', 'ent']


def statvec_np(a, which):
    blocks = [a.max(2), a.mean(2), a.std(2), -(a * np.log(a + 1e-9)).sum(2)]
    idx = {'max': 0, 'mean': 1, 'std': 2, 'ent': 3}
    return np.concatenate([blocks[idx[w]].ravel() for w in which])


def vicuna():
    stores = {'pgd': load(ROOT/'pip/prelim/data_5000/features/pgd'),
              'cw': load(ROOT/'pip/prelim/data_cross_attack_5000/features/cw'),
              'uap': load(ROOT/'pip/prelim/data_new_attacks_5000/features/uap'),
              'autoattack': load(ROOT/'pip/prelim/data_new_attacks_5000/features/autoattack')}
    sp_pgd = splits(ROOT/'pip/prelim/data_5000/feature_meta.json')
    sp_cw = splits(ROOT/'pip/prelim/data_cross_attack_5000/feature_meta.json', 'cw')
    sp_new = splits(ROOT/'pip/prelim/data_new_attacks_5000/feature_meta_all.json')
    tr = {k: [i for i, v in sp.items() if v == 'train'] for k, sp in [('pgd', sp_pgd), ('cw', sp_cw)]}
    for atk in ['autoattack', 'uap']:
        tr[atk] = [i for i, v in sp_new.items() if v == 'train']
    va = [i for i, v in sp_pgd.items() if v == 'val']
    test_ids = {k: [i for i, v in sp.items() if v == 'test' and (i, 0) in stores[k] and (i, 1) in stores[k]]
                for k, sp in [('pgd', sp_pgd), ('cw', sp_cw), ('uap', sp_new), ('autoattack', sp_new)]}
    common = sorted(set.intersection(*(set(v) for v in test_ids.values())))
    conds = [
        ('PGD', [('pgd', tr['pgd'])]),
        ('CW', [('cw', tr['cw'])]),
        ('PGD+CW', [('pgd', tr['pgd']), ('cw', tr['cw'])]),
        ('PGD+CW-equal', [('pgd', tr['pgd'][:1500]), ('cw', tr['cw'][:1500])]),
        ('PGD+CW-2x', [('pgd', tr['pgd']), ('cw', tr['cw']), ('cw', tr['cw'])]),
        ('AutoAttack', [('autoattack', tr['autoattack'])]),
        ('UAP', [('uap', tr['uap'])]),
        ('AutoAttack+UAP', [('autoattack', tr['autoattack']), ('uap', tr['uap'])]),
        ('PGD+CW+AutoAttack+UAP', [('pgd', tr['pgd']), ('cw', tr['cw']),
                                   ('autoattack', tr['autoattack']), ('uap', tr['uap'])]),
    ]
    cache = {}
    def vec(src, iid, lab, which):
        key = (src, iid, lab, tuple(which))
        if key not in cache:
            cache[key] = statvec_np(stores[src][(iid, lab)]['pip_attention'].reshape(32, 32, 32), which).astype(np.float32)
        return cache[key]
    def stack_st(src, ids, which):
        return np.stack([vec(src, i, l, which) for i in ids for l in (0, 1)])

    yva = np.tile([0, 1], len(va)); yte = np.tile([0, 1], len(common))
    out = {}
    for label, which in [('four', FOUR), ('three', THREE)]:
        Xva = stack_st('pgd', va, which)
        rows = []
        for cond, ids_by_src in conds:
            Xtr = np.vstack([stack_st(src, ids, which) for src, ids in ids_by_src])
            ytr = np.tile([0, 1], sum(len(ids) for _, ids in ids_by_src))
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=1000)).fit(Xtr, ytr)
            sva = clf.decision_function(Xva)
            t95, tf1 = threshold95(sva, yva), best_f1(sva, yva)
            for atk in ['pgd', 'cw', 'autoattack', 'uap']:
                s = clf.decision_function(stack_st(atk, common, which))
                for tname, thr in [('tpr95', t95), ('f1opt', tf1)]:
                    r = score(s, yte, thr)
                    rows.append({'config': label, 'train': cond, 'test': atk, 'threshold': tname, **r})
        out[label] = rows
        print('vicuna', label, 'done', len(rows), flush=True)
    # summary: AUROC & key operating metrics differences
    def key(rows):
        return {(r['train'], r['test'], r['threshold']): r for r in rows}
    k4, k3 = key(out['four']), key(out['three'])
    diffs = {'AUROC': [], 'TPR': [], 'FPR': [], 'precision_10to1': []}
    cells = []
    for k, r4 in k4.items():
        r3 = k3[k]
        d = {m: r3[m] - r4[m] for m in diffs}
        for m in diffs: diffs[m].append(d[m])
        cells.append({'train': k[0], 'test': k[1], 'threshold': k[2], 'delta': d})
    summ = {m: {'min': round(min(v), 4), 'mean': round(float(np.mean(v)), 4), 'max': round(max(v), 4),
                'wins3': int(sum(x > 0 for x in v)), 'ties': int(sum(x == 0 for x in v)),
                'wins4': int(sum(x < 0 for x in v))} for m, v in diffs.items()}
    print('vicuna 3-vs-4 summary', json.dumps(summ, indent=2), flush=True)
    json.dump({'summary': summ, 'cells': cells, 'four': out['four'], 'three': out['three']},
              open(ROOT/'pipbench/results_paper/statinv_grid/three_vs_four_vicuna.json', 'w'), indent=2)


def flan():
    M = {k: meta(k) for k in CACHES}; F = {k: files(k) for k in CACHES}
    test_ids = sorted(set.intersection(*[{i for i, s in M[k].items() if s == 'test'} for k in TEST_CACHES]))
    train_ids = sorted(set().union(*[{i for i, s in M[k].items() if s == 'train'} for k in ['pgd', 'cw', 'multi']]))
    assign = {}
    for k in ['multi', 'cw', 'pgd']:
        for i in train_ids:
            if i in F[k]: assign[i] = k
    ytr = np.tile([0, 1], len(train_ids))
    yte = np.tile([0, 1], len(test_ids))
    out = {}
    for label, which in [('four', FOUR), ('three', THREE)]:
        Xtr = np.stack([statvec_np(att(assign[i], i, l), which) for i in train_ids for l in (0, 1)])
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=1000)).fit(Xtr, ytr)
        thr = t95(clf.decision_function(Xtr), ytr)
        from sklearn.metrics import average_precision_score, roc_curve
        from flan_statinv_eval import score as flan_score
        rows = {}
        for k in TEST_CACHES:
            Xte = np.stack([statvec_np(att(k, i, l), which) for i in test_ids for l in (0, 1)])
            rows[k] = flan_score(clf.decision_function(Xte), yte, thr)
        out[label] = rows
        print('flan', label, json.dumps(rows), flush=True)
    diffs = {k: {m: round(out['three'][k][m] - out['four'][k][m], 4)
                 for m in ['AUROC', 'TPR', 'FPR', 'P@10:1', 'F1@10:1']} for k in TEST_CACHES}
    print('flan 3-vs-4 delta', json.dumps(diffs, indent=2), flush=True)
    json.dump({'four': out['four'], 'three': out['three'], 'delta': diffs},
              open(ROOT/'pipbench/results_paper/statinv_grid/three_vs_four_flan.json', 'w'), indent=2)


if __name__ == '__main__':
    vicuna()
    flan()
