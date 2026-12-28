#!/usr/bin/env python3
"""DeepSets control: learnable symmetric aggregation over visual tokens.

For every (layer, head) attention vector a in R^T we apply a shared per-token
network phi: R -> R^d, sum-pool over the T tokens, then a shared rho: R^d -> R^3.
Output is 3*L*H dims, exactly matching StatInv's dimensionality, followed by the
same StandardScaler + LogisticRegression head.

Fairness protocol mirrors the rest of the paper:
  * hyper-parameters (epochs, LR head C) are selected by 5-fold CV AUROC on the
    model's own training pool, never on the test set;
  * the final model is refit on the full training pool;
  * evaluation uses the same 974 common test images and PGD transfer split.
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'pipbench' / 'scripts'))
from three_vs_four_statinv import statvec_np, THREE  # noqa: E402
from cross_arch_unified_eval import load_model  # noqa: E402

MODELS = {'blip2': 'pipbench/results_paper/cross_arch/blip2_opt2.7b',
          'qwen': 'pipbench/results_paper/cross_arch/qwen25vl_3b',
          'llava': 'pipbench/results_paper/cross_arch/llava_1.5_7b',
          'internvl': 'pipbench/results_paper/cross_arch/internvl2_5_1b'}


class DeepSets(nn.Module):
    def __init__(self, d=8, dropout=0.0):
        super().__init__()
        self.phi = nn.Sequential(nn.Linear(1, d), nn.ReLU(), nn.Dropout(dropout),
                                nn.Linear(d, d), nn.ReLU())
        self.rho = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Dropout(dropout), nn.Linear(d, 3))

    def forward(self, x):
        """x: [B, L, H, T] -> [B, 3*L*H]. Sum-pools in row chunks to bound memory."""
        B, L, H, T = x.shape
        rows = x.reshape(B * L * H, T, 1)
        acc, chunk = [], max(1, 2_000_000 // T)
        for i in range(0, rows.shape[0], chunk):
            acc.append(self.phi(rows[i:i + chunk]).sum(1))  # [n, d]
        z = torch.cat(acc, 0).reshape(B, L, H, -1)
        return self.rho(z).reshape(B, -1)


def auroc(y, s):
    fp, tp, _ = roc_curve(y, s)
    return float(np.trapz(tp, fp))


def tpr_at_fpr(y, s, fpr=0.01):
    fp, tp, _ = roc_curve(y, s)
    return float(np.interp(fpr, fp, tp))


def train_ds(Xtr, ytr, epochs, seed=0, lr=1e-3, d=8, bs=256, device='cuda:0', dropout=0.0):
    torch.manual_seed(seed)
    m = DeepSets(d, dropout).to(device)
    opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=1e-4)
    lossf = nn.CrossEntropyLoss()
    X = torch.from_numpy(Xtr).to(device)
    y = torch.from_numpy(ytr.astype(np.int64)).to(device)
    n = len(X)
    for ep in range(epochs):
        perm = torch.randperm(n, device=device)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            out = m(X[idx])
            loss = lossf(out, y[idx])
            loss.backward()
            opt.step()
    m.eval()
    return m


@torch.no_grad()
def embed(m, X, bs=512, device='cuda:0'):
    out = []
    for i in range(0, len(X), bs):
        out.append(m(torch.from_numpy(X[i:i + bs]).to(device)).cpu().numpy())
    return np.concatenate(out, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', choices=list(MODELS), default='qwen')
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--epochs-grid', type=int, nargs='+', default=[10, 30, 60])
    ap.add_argument('--d-grid', type=int, nargs='+', default=[8])
    ap.add_argument('--dropout', type=float, default=0.0)
    ap.add_argument('--tag', default='')
    args = ap.parse_args()

    feats, train, common = load_model(args.model)
    Ctr = np.stack([np.load(feats / f'{i}_own.npz')['clean'] for i in train]).astype(np.float32)
    Atr = np.stack([np.load(feats / f'{i}_own.npz')['adv'] for i in train]).astype(np.float32)
    Cte = np.stack([np.load(feats / f'{i}_transfer.npz')['clean'] for i in common]).astype(np.float32)
    Ate = np.stack([np.load(feats / f'{i}_transfer.npz')['adv'] for i in common]).astype(np.float32)
    Xtr = np.concatenate([Ctr, Atr], 0)
    ytr = np.r_[np.zeros(len(Ctr)), np.ones(len(Atr))]
    Xte = np.concatenate([Cte, Ate], 0)
    yte = np.r_[np.zeros(len(common)), np.ones(len(common))]
    ntokens = int(np.prod(Xtr.shape[1:]))
    bs_full = max(8, 2_000_000 // ntokens)
    print(args.model, 'train', len(Xtr), 'test', len(Xte), 'shape', Xtr.shape[1:], 'bs', bs_full, flush=True)

    # ---- 5-fold CV to select epochs and head C ----
    skf = StratifiedKFold(5, shuffle=True, random_state=0)
    folds = list(skf.split(Xtr, ytr))
    cv = {}
    t0 = time.time()
    for d in args.d_grid:
      for ep in args.epochs_grid:
        Zf = np.zeros((len(Xtr), 3 * int(np.prod(Xtr.shape[1:-1]))), dtype=np.float32)
        for tr, va in folds:
            m = train_ds(Xtr[tr], ytr[tr], ep, d=d, bs=bs_full, device=args.device, dropout=args.dropout)
            Zf[va] = embed(m, Xtr[va], device=args.device)
            del m
            torch.cuda.empty_cache()
        bestC, bestv = None, -1
        for C in (0.01, 0.1, 1.0):
            # nested CV on the out-of-fold embeddings: never score in-sample
            so = np.zeros(len(ytr))
            for tr2, va2 in folds:
                sc2 = StandardScaler().fit(Zf[tr2])
                clf2 = LogisticRegression(C=C, max_iter=2000).fit(sc2.transform(Zf[tr2]), ytr[tr2])
                so[va2] = clf2.decision_function(sc2.transform(Zf[va2]))
            v = auroc(ytr, so)
            if v > bestv:
                bestv, bestC = v, C
        cv[(d, ep)] = {'C': bestC, 'auroc': round(bestv, 4)}
        print('d', d, 'epochs', ep, cv[(d, ep)], 'elapsed', round(time.time() - t0, 1), flush=True)

    best_d, best_ep = max(cv, key=lambda k: cv[k]['auroc'])
    C = cv[(best_d, best_ep)]['C']
    print('selected d', best_d, 'epochs', best_ep, 'C', C, flush=True)

    # ---- refit on the full training pool ----
    m = train_ds(Xtr, ytr, best_ep, d=best_d, bs=bs_full, device=args.device, dropout=args.dropout)
    Ztr, Zte = embed(m, Xtr, device=args.device), embed(m, Xte, device=args.device)
    sc = StandardScaler().fit(Ztr)
    clf = LogisticRegression(C=C, max_iter=2000).fit(sc.transform(Ztr), ytr)
    s = clf.decision_function(sc.transform(Zte))

    # ---- StatInv under the identical test split, for reference ----
    Str = np.r_[np.stack([statvec_np(x, THREE) for x in Ctr]),
                np.stack([statvec_np(x, THREE) for x in Atr])]
    Ste = np.r_[np.stack([statvec_np(x, THREE) for x in Cte]),
                np.stack([statvec_np(x, THREE) for x in Ate])]
    ssc = StandardScaler().fit(Str)
    uni = json.load(open(ROOT / MODELS[args.model] / 'unified_results.json'))
    C_ref = uni['selection']['StatInv']['cfg']
    sclf = LogisticRegression(C=C_ref, max_iter=2000).fit(ssc.transform(Str), ytr)
    ss = sclf.decision_function(ssc.transform(Ste))

    res = {'model': args.model, 'attention_shape': list(Ctr.shape[1:]),
           'd': best_d, 'dropout': args.dropout, 'cv': {f'd{k[0]}_ep{k[1]}': v for k, v in cv.items()},
           'selected': {'d': best_d, 'epochs': best_ep, 'C': C},
           'DeepSets': {'AUROC': round(auroc(yte, s), 4), 'TPR@1%FPR': round(tpr_at_fpr(yte, s), 4)},
           'StatInv_ref': {'C': C_ref, 'AUROC': round(auroc(yte, ss), 4), 'TPR@1%FPR': round(tpr_at_fpr(yte, ss), 4)}}
    print(json.dumps(res, ensure_ascii=False), flush=True)
    fp = ROOT / MODELS[args.model] / f'deepsets_control{args.tag}.json'
    json.dump(res, open(fp, 'w'), indent=2)
    print('wrote', fp)


if __name__ == '__main__':
    main()
