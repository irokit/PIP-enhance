#!/usr/bin/env python3
"""Full cross-attack grid for multi-attack training.

Train conditions: PGD only, CW only, PGD+CW.
Test attacks:     PGD, CW, AutoAttack, UAP (common 974 test images).
Thresholds are always calibrated on the PGD val split (TPR=95% and max F1@10:1)
so that every cell is comparable.
"""
import argparse, csv, json
from pathlib import Path
import numpy as np
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.metrics import roc_auc_score, average_precision_score

RATIO = 10.0
CONFIGS = {
    'PIP_attention': ['pip_attention'],
    'All_fusion': ['pip_attention', 'visual_hidden', 'last_token_hidden'],
}


def load(root):
    out = {}
    for p in sorted(Path(root).glob('*.npz')):
        iid, label = p.stem.rsplit('_', 1)
        with np.load(p) as d:
            out[(iid, int(label == 'adv'))] = {b: d[b].reshape(-1).astype(np.float32) for b in d.files if b != 'label'}
    return out


def splits(path, attack=None):
    meta = json.load(open(path))
    if attack:
        meta = [m for m in meta if m.get('attack') == attack]
    return {m['image_id']: m['split'] for m in meta}


def stack(store, ids, blocks):
    return np.concatenate([np.stack([store[(i, l)][b] for i in ids for l in (0, 1)]) for b in blocks], 1)


def fit(X, y, C=10.0, pca=256):
    clf = make_pipeline(StandardScaler(), PCA(n_components=min(pca, X.shape[0] - 1, X.shape[1]), random_state=42),
                        LinearSVC(C=C, dual=False, max_iter=5000))
    clf.fit(X, y)
    return clf


def threshold95(s, y):
    pos = s[y == 1]
    return float(np.sort(pos)[max(0, int(0.05 * len(pos)) - 1)])


def best_f1(s, y):
    o = np.argsort(s); ys = y[o]; npos = int((y == 1).sum()); nneg = len(y) - npos
    tp = npos; fp = nneg; best = (-1, None)
    tprs = [1.0]; fprs = [1.0]; thrs = [float(s[o[0]]) - 1e-6]
    for lab in ys:
        if lab == 1: tp -= 1
        else: fp -= 1
        tprs.append(tp / npos); fprs.append(fp / nneg); thrs.append(float(lab))
    thrs = [float(s[o[0]]) - 1e-6] + [float(s[o[k]]) for k in range(len(o))]
    for thr, t, f in zip(thrs, tprs, fprs):
        p = t / (t + RATIO * f) if (t + RATIO * f) > 0 else 0
        f1 = 2 * p * t / (p + t) if (p + t) > 0 else 0
        if f1 > best[0]: best = (f1, thr)
    return best[1]


def score(s, y, thr):
    pred = s >= thr
    t = float(pred[y == 1].mean()); f = float(pred[y == 0].mean())
    p = t / (t + RATIO * f) if (t + RATIO * f) > 0 else 0
    f1 = 2 * p * t / (p + t) if (p + t) > 0 else 0
    return {'AUROC': round(float(roc_auc_score(y, s)), 4), 'AUCPR': round(float(average_precision_score(y, s)), 4),
            'TPR': round(t, 4), 'FPR': round(f, 4), 'precision_10to1': round(p, 4), 'F1_10to1': round(f1, 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pgd-dir', default='pip/prelim/data_5000')
    ap.add_argument('--cross-dir', default='pip/prelim/data_cross_attack_5000')
    ap.add_argument('--uap-dir', default='pip/prelim/data_new_attacks_5000')
    ap.add_argument('--out', default='pip/prelim/cross_attack_grid')
    ap.add_argument('--new-meta', default=None, help='Optional metadata with AutoAttack/UAP train splits (e.g. feature_meta_all.json)')
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    import sys
    def note(msg):
        print(msg, flush=True)
        sys.stderr.write(msg + "\n"); sys.stderr.flush()

    note('loading features...')
    stores = {'pgd': load(Path(a.pgd_dir) / 'features' / 'pgd'),
              'cw': load(Path(a.cross_dir) / 'features' / 'cw'),
              'uap': load(Path(a.uap_dir) / 'features' / 'uap'),
              'autoattack': load(Path(a.uap_dir) / 'features' / 'autoattack')}
    sp_pgd = splits(Path(a.pgd_dir) / 'feature_meta.json')
    sp_cw = splits(Path(a.cross_dir) / 'feature_meta.json', 'cw')
    sp_new = splits(Path(a.new_meta) if a.new_meta else Path(a.uap_dir) / 'feature_meta.json')
    tr = {k: [i for i, v in sp.items() if v == 'train'] for k, sp in [('pgd', sp_pgd), ('cw', sp_cw)]}
    for atk in ['autoattack', 'uap']:
        tr[atk] = [i for i, v in sp_new.items() if v == 'train']
    va = [i for i, v in sp_pgd.items() if v == 'val']
    test_ids = {k: [i for i, v in sp.items() if v == 'test' and (i, 0) in stores[k] and (i, 1) in stores[k]]
                for k, sp in [('pgd', sp_pgd), ('cw', sp_cw), ('uap', sp_new), ('autoattack', sp_new)]}
    common = sorted(set.intersection(*(set(v) for v in test_ids.values())))
    note(f'common test ids: {len(common)}; train pgd={len(tr["pgd"])} cw={len(tr["cw"])}')
    yva = np.tile([0, 1], len(va))
    yte = np.tile([0, 1], len(common))

    rows = []
    train_conds = [
        ('PGD', [('pgd', tr['pgd'])]),
        ('CW', [('cw', tr['cw'])]),
        ('PGD+CW', [('pgd', tr['pgd']), ('cw', tr['cw'])]),
        ('PGD+CW-equal', [('pgd', tr['pgd'][:1500]), ('cw', tr['cw'][:1500])]),
        ('PGD+CW-2x', [('pgd', tr['pgd']), ('cw', tr['cw']), ('cw', tr['cw'])]),
    ]
    if tr['autoattack']:
        train_conds += [
            ('AutoAttack', [('autoattack', tr['autoattack'])]),
            ('UAP', [('uap', tr['uap'])]),
            ('AutoAttack+UAP', [('autoattack', tr['autoattack']), ('uap', tr['uap'])]),
            ('PGD+CW+AutoAttack+UAP', [('pgd', tr['pgd']), ('cw', tr['cw']),
                                       ('autoattack', tr['autoattack']), ('uap', tr['uap'])]),
        ]
    for cfg, blocks in CONFIGS.items():
        Xva = stack(stores['pgd'], va, blocks)
        for cond, ids_by_src in train_conds:
            Xtr = np.vstack([stack(stores[src], ids, blocks) for src, ids in ids_by_src])
            ytr = np.tile([0, 1], sum(len(ids) for _, ids in ids_by_src))
            clf = fit(Xtr, ytr)
            sva = clf.decision_function(Xva)
            t95, tf1 = threshold95(sva, yva), best_f1(sva, yva)
            for atk in ['pgd', 'cw', 'autoattack', 'uap']:
                s = clf.decision_function(stack(stores[atk], common, blocks))
                for tname, thr in [('tpr95', t95), ('f1opt', tf1)]:
                    r = {'config': cfg, 'train': cond, 'test': atk, 'threshold': tname, **score(s, yte, thr)}
                    rows.append(r)
                    note(f"{cfg:13s} train={cond:6s} test={atk:10s} {tname:5s} AUROC={r['AUROC']:.4f} TPR={r['TPR']:.4f} FPR={r['FPR']:.4f} P10={r['precision_10to1']:.4f} F1={r['F1_10to1']:.4f}")
    with open(out / 'cross_attack_grid.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    json.dump({'n_common_test': len(common), 'rows': rows}, open(out / 'cross_attack_grid.json', 'w'), indent=2)
    print('wrote', out / 'cross_attack_grid.csv')


if __name__ == '__main__':
    main()
