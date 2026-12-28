#!/usr/bin/env python3
"""Equal-budget multi-attack training grid (RQ2).

Every training condition uses the SAME number of image pairs (3000 clean +
3000 adversarial); multi-attack conditions split the 3000 adversarial pairs
equally among their constituent attack types:
  - 1 attack: 3000
  - 2 attacks: 1500 + 1500
  - 3 attacks: 1000 x 3
  - 4 attacks: 750 x 4

Four single-attack conditions + all 11 non-trivial attack subsets = 15
conditions x 4 test attacks x 2 detectors (StatInv, PIP-SVM) x 2 thresholds
(tpr95, f1opt).  Thresholds are calibrated only on the PGD validation split.

Loads the cached .npz attention files ONCE and keeps them in memory for all
fits/evaluations/bootstraps.
"""
import csv, json, sys, time
from pathlib import Path
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve, average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'pipbench' / 'scripts'))
from three_vs_four_statinv import statvec_np, THREE  # noqa: E402

RATIO = 10.0
ATTACKS = ['pgd', 'cw', 'autoattack', 'uap']
ATTACK_LABEL = {'pgd': 'PGD', 'cw': 'C&W', 'autoattack': 'AutoAttack', 'uap': 'UAP'}
PAIRS = 3000
OUT = ROOT / 'pipbench' / 'results_paper' / 'equal_budget_grid'
OUT.mkdir(parents=True, exist_ok=True)


def note(msg):
    print(msg, flush=True)


def load_attention(roots, tr_ids, va_ids, test_ids):
    """Load pip_attention once per (attack, image_id, label) actually needed."""
    need = {}
    for a in ATTACKS:
        ids = set(tr_ids[a]) | set(va_ids) | set(test_ids[a])
        need[a] = {f'{i}_{lab}': (i, int(lab == 'adv'))
                   for i in ids for lab in ('clean', 'adv')}
    raw, stat = {}, {}
    for a in ATTACKS:
        t = time.time()
        fp = {}
        for p in Path(roots[a]).glob('*.npz'):
            if p.stem in need[a]:
                fp[p.stem] = p
        d_raw, d_stat = {}, {}
        for stem, key in need[a].items():
            p = fp.get(stem)
            if p is None:
                continue
            with np.load(p) as z:
                v = z['pip_attention'].astype(np.float32)
            d_raw[key] = v.reshape(-1)
            d_stat[key] = statvec_np(v.reshape(32, 32, 32), THREE).astype(np.float32)
        raw[a], stat[a] = d_raw, d_stat
        note(f'  loaded {a}: {len(d_raw)} arrays in {time.time()-t:.1f}s')
    return raw, stat


def stack(d, ids):
    return np.stack([d[(i, l)] for i in ids for l in (0, 1)])


def threshold95(s, y):
    pos = s[y == 1]
    return float(np.sort(pos)[max(0, int(0.05 * len(pos)) - 1)])


def best_f1(s, y):
    o = np.argsort(s); ys = y[o]; npos = int((y == 1).sum()); nneg = len(y) - npos
    tp = npos; fp = nneg; best = (-1, None)
    thrs = [float(s[o[0]]) - 1e-6] + [float(s[o[k]]) for k in range(len(o))]
    for k, thr in enumerate(thrs):
        if k > 0:
            if ys[k - 1] == 1: tp -= 1
            else: fp -= 1
        p = tp / (tp + RATIO * fp) if (tp + RATIO * fp) > 0 else 0
        f1 = 2 * p * tp / (p + tp) if (p + tp) > 0 else 0
        if f1 > best[0]: best = (f1, thr)
    return best[1]


def score(s, y, thr):
    pred = s >= thr
    t = float(pred[y == 1].mean()); f = float(pred[y == 0].mean())
    p = t / (t + RATIO * f) if (t + RATIO * f) > 0 else 0
    f1 = 2 * p * t / (p + t) if (p + t) > 0 else 0
    return {'AUROC': round(float(roc_auc_score(y, s)), 4),
            'AUCPR': round(float(average_precision_score(y, s)), 4),
            'TPR': round(t, 4), 'FPR': round(f, 4),
            'precision_10to1': round(p, 4), 'F1_10to1': round(f1, 4)}


def tpr_at_fpr(y, s, fpr=0.01):
    fprs, tprs, _ = roc_curve(y, s)
    ok = np.where(fprs <= fpr)[0]
    return float(tprs[ok[-1]]) if len(ok) else 0.0


def paired_ci(sa, sb, n, metric='auroc', nb=1000, seed=42):
    """Paired-image bootstrap (image k -> indices 2k, 2k+1)."""
    y = np.tile([0, 1], n)
    def val(ii):
        if metric == 'auroc':
            return roc_auc_score(y[ii], sa[ii]) - roc_auc_score(y[ii], sb[ii])
        return tpr_at_fpr(y[ii], sa[ii]) - tpr_at_fpr(y[ii], sb[ii])
    obs = val(np.arange(2 * n))
    rng = np.random.default_rng(seed)
    vals = [val(np.r_[2 * (idx := rng.integers(0, n, n)), 2 * idx + 1]) for _ in range(nb)]
    lo, hi = np.percentile(vals, [2.5, 97.5])
    shift = obs - float(np.mean(vals))
    return [round(float(lo + shift), 4), round(float(hi + shift), 4)]


def conditions():
    """All 15 equal-budget conditions; each sums to PAIRS adversarial pairs."""
    from itertools import combinations
    out = []
    for k in range(1, 5):
        for comb in combinations(ATTACKS, k):
            per = PAIRS // k
            name = '+'.join(ATTACK_LABEL[a] for a in comb)
            out.append((name, list(comb), per))
    return out


def main():
    t_start = time.time()
    roots = {
        'pgd': ROOT / 'pip/prelim/data_5000/features/pgd',
        'cw': ROOT / 'pip/prelim/data_cross_attack_5000/features/cw',
        'autoattack': ROOT / 'pip/prelim/data_new_attacks_5000/features/autoattack',
        'uap': ROOT / 'pip/prelim/data_new_attacks_5000/features/uap',
    }
    meta = {
        'pgd': json.load(open(ROOT / 'pip/prelim/data_5000/feature_meta.json')),
        'cw': [m for m in json.load(open(ROOT / 'pip/prelim/data_cross_attack_5000/feature_meta.json')) if m['attack'] == 'cw'],
        'new': json.load(open(ROOT / 'pip/prelim/data_new_attacks_5000/feature_meta_all.json')),
    }
    def ids(seq, split):
        return list(dict.fromkeys(m['image_id'] for m in seq if m['split'] == split))
    tr = {a: ids(meta['pgd'] if a == 'pgd' else meta['cw'] if a == 'cw' else meta['new'], 'train')[:PAIRS]
          for a in ATTACKS}
    va = ids(meta['pgd'], 'val')
    test_all = {a: ids(meta['pgd'] if a == 'pgd' else meta['cw'] if a == 'cw' else meta['new'], 'test')
                for a in ATTACKS}
    common = sorted(set.intersection(*(set(v) for v in test_all.values())))
    # restrict to pairs where all four attacks have both clean and adv cached
    note(f'common test ids before cache check: {len(common)}; train per attack: {[len(tr[a]) for a in ATTACKS]}')
    note('loading attention features once...')
    raw, stat = load_attention(roots, tr, va, test_all)
    common = [i for i in common if all((i, 0) in raw[a] and (i, 1) in raw[a] for a in ATTACKS)]
    n_test = len(common)
    note(f'common test ids after cache check: {n_test}')

    yva = np.tile([0, 1], len(va))
    yte = np.tile([0, 1], n_test)
    Xva_s = stack(stat['pgd'], va)
    Xva_r = stack(raw['pgd'], va)
    Xte_r = {a: stack(raw[a], common) for a in ATTACKS}
    Xte_s = {a: stack(stat[a], common) for a in ATTACKS}

    conds = conditions()
    rows, scores = [], {}
    for cond, atk_list, per in conds:
        t0 = time.time()
        parts_s, parts_r, ids_used = [], [], []
        for a in atk_list:
            sel = tr[a][:per]
            parts_s.append(stack(stat[a], sel))
            parts_r.append(stack(raw[a], sel))
            ids_used.append(len(sel))
        Xtr_s = np.vstack(parts_s)
        Xtr_r = np.vstack(parts_r)
        ytr = np.tile([0, 1], len(ids_used) * per)
        assert Xtr_s.shape[0] == Xtr_r.shape[0] == 2 * PAIRS

        clf_s = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=1000)).fit(Xtr_s, ytr)
        clf_p = make_pipeline(StandardScaler(), PCA(n_components=256, random_state=42),
                              LinearSVC(C=10.0, dual=False, max_iter=5000)).fit(Xtr_r, ytr)
        t95_s = threshold95(clf_s.decision_function(Xva_s), yva)
        tf1_s = best_f1(clf_s.decision_function(Xva_s), yva)
        t95_p = threshold95(clf_p.decision_function(Xva_r), yva)
        tf1_p = best_f1(clf_p.decision_function(Xva_r), yva)
        scores[cond] = {}
        for a in ATTACKS:
            ss = clf_s.decision_function(Xte_s[a])
            sp = clf_p.decision_function(Xte_r[a])
            scores[cond][a] = {'stat': ss, 'pip': sp}
            for tname, ts, tp in [('tpr95', t95_s, t95_p), ('f1opt', tf1_s, tf1_p)]:
                for cfg, s, thr in [('StatInv', ss, ts), ('PIP-SVM', sp, tp)]:
                    r = {'config': cfg, 'train': cond, 'n_adv': PAIRS, 'per_attack': per,
                         'test': a, 'threshold': tname, **score(s, yte, thr)}
                    rows.append(r)
        note(f'  {cond:26s} per={per:4d} done in {time.time()-t0:.1f}s')

    def fieldnames(rows):
        return list(rows[0].keys())
    with open(OUT / 'cross_attack_grid.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames(rows)); w.writeheader(); w.writerows(rows)
    json.dump({'n_common_test': n_test, 'n_pairs': PAIRS, 'conditions': conds, 'rows': rows},
              open(OUT / 'cross_attack_grid.json', 'w'), indent=2)

    # Paired bootstrap CIs for all 15 conditions x 4 attacks
    ci = {}
    for i, (cond, _, per) in enumerate(conds):
        ci[cond] = {}
        for k, a in enumerate(ATTACKS):
            ss, sp = scores[cond][a]['stat'], scores[cond][a]['pip']
            ci[cond][a] = {
                'ci_AUROC_delta': paired_ci(ss, sp, n_test, 'auroc', seed=100 + 10 * i + k),
                'ci_TPR1_delta': paired_ci(ss, sp, n_test, 'tpr1', seed=300 + 10 * i + k),
            }
    json.dump({'n_common_test': n_test, 'nboot': 1000, 'ci': ci},
              open(OUT / 'bootstrap_ci.json', 'w'), indent=2)

    # Paired bootstrap CIs: four-attack equal-budget vs best single attack, on UAP etc.
    gain_ci = {}
    singles = {a: '+'.join(ATTACK_LABEL[x] for x in [a]) for a in ATTACKS}
    four = '+'.join(ATTACK_LABEL[a] for a in ATTACKS)
    for k, a in enumerate(ATTACKS):
        gain_ci[a] = {}
        # best single per test attack is the one trained on the same attack
        s_base = scores[singles[a]][a]['stat']
        s_four = scores[four][a]['stat']
        gain_ci[a]['four_minus_single_same'] = paired_ci(s_four, s_base, n_test, 'auroc', seed=500 + k)
        gain_ci[a]['four_minus_single_pgd'] = paired_ci(s_four, scores[singles['pgd']][a]['stat'],
                                                        n_test, 'auroc', seed=520 + k)
    json.dump(gain_ci, open(OUT / 'gain_ci.json', 'w'), indent=2)
    note(f'ALL DONE in {time.time()-t_start:.1f}s')


if __name__ == '__main__':
    main()
