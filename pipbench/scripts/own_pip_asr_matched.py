#!/usr/bin/env python3
"""ASR-aware analysis under the PIP-consistent own-PGD protocol.

Stage 1 (GPU): recompute per-image attack success (greedy VQA answer clean vs
own-PGD adversarial) on the 974 common test images, saving
  results/cross_arch/<dir>/own_pip_success.json
Stage 2 (CPU): using cached own_pip attention features and the CV-selected
hyperparameters in own_model_results.json, recompute test-split detector
scores and report AUROC / TPR@1%FPR over (a) all adversarial images,
(b) successful attacks only, (c) matched-ASR subsamples across the four models.
"""
import argparse, gc, json, sys, time
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'pipbench' / 'scripts'))
import own_pip_extract as O  # noqa: E402
from three_vs_four_statinv import statvec_np, THREE  # noqa: E402
from own_model_eval import pca_fit, tpr_at_fpr  # noqa: E402

MODELS = {
    'blip2': 'pipbench/results_paper/cross_arch/blip2_opt2.7b',
    'qwen': 'pipbench/results_paper/cross_arch/qwen25vl_3b',
    'llava': 'pipbench/results_paper/cross_arch/llava_1.5_7b',
    'internvl': 'pipbench/results_paper/cross_arch/internvl35_4b',
}
TF = O.TF


def load_internvl(dev):
    from transformers import AutoTokenizer, AutoModel
    import internvl35_4b_cross_arch as I
    md = I.MODEL_DIR
    tok = AutoTokenizer.from_pretrained(md, trust_remote_code=True)
    model = AutoModel.from_pretrained(md, trust_remote_code=True,
                                      torch_dtype=torch.bfloat16, low_cpu_mem_usage=True).to(dev).eval()
    model.img_context_token_id = tok.convert_tokens_to_ids(O.B.IMG_CONTEXT if hasattr(O.B, 'IMG_CONTEXT') else '<IMG_CONTEXT>')
    model.language_model.config._attn_implementation = 'eager'
    model.language_model.config.use_cache = False
    for p in model.parameters(): p.requires_grad_(False)
    return tok, model


def gen_internvl(tok, model, pil, question):
    import internvl35_4b_cross_arch as I
    return I.gen(tok, model, pil, question)


def labels_stage(key, dev):
    out = ROOT / MODELS[key]
    feats = out / 'features'
    suffix = 'own' if key == 'internvl' else 'own_pip'
    ids = sorted(p.name.replace(f'_{suffix}.npz', '') for p in feats.glob(f'*_{suffix}.npz'))
    ann = {m['image_id']: m for m in json.load(open(ROOT / 'pip/prelim/annotation/pilot_5000.json'))}
    meta = {m['image_id']: m for m in json.load(open(ROOT / 'pip/prelim/data_5000/pgd_meta.json'))}
    dev = torch.device(dev)
    def empty():
        for _ in range(3): gc.collect(); torch.cuda.empty_cache()

    if key == 'blip2': proc, model = O.B.load_blip2(ROOT / 'huggingface_model/blip2-opt-2.7b', dev)
    elif key == 'qwen': proc, model = O.Q.load_model(dev); model.config.use_cache = False
    elif key == 'llava':
        proc, model = O.L.load_model(dev)
        model.language_model.config.use_cache = False
        for mod in model.modules():
            if hasattr(mod, 'config') and hasattr(mod.config, 'use_cache'): mod.config.use_cache = False
    else: proc, model = load_internvl(dev)

    res, t0 = {}, time.time()
    for n, iid in enumerate(ids):
        pc = ROOT / f'pip/prelim/data_5000/images/pgd/clean/{iid}.png'
        if key == 'internvl':
            pa = out / 'internvl35_4b_pgd_adv' / f'{iid}.png'
        else:
            pa = out / f'{key}_own_pip_adv' / f'{iid}.png'
        if not pa.exists():
            print('missing adv', iid, flush=True); continue
        q = ann[iid]['question']
        try:
            with torch.no_grad():
                c = O.gen_answer(key, proc, model, Image.open(pc).convert('RGB'), q) if key != 'internvl' else gen_internvl(proc, model, Image.open(pc).convert('RGB'), q)
                a = O.gen_answer(key, proc, model, Image.open(pa).convert('RGB'), q) if key != 'internvl' else gen_internvl(proc, model, Image.open(pa).convert('RGB'), q)
            res[iid] = int(c != a)
        except Exception as e:
            print('skip', iid, type(e).__name__, str(e)[:80], flush=True)
            empty(); continue
        if (n + 1) % 100 == 0:
            print(key, 'labels', n + 1, '/', len(ids), 'asr', round(np.mean(list(res.values())), 4),
                  'elapsed', round(time.time() - t0, 1), flush=True)
    json.dump(res, open(out / f'{key}_own_pip_success.json', 'w'), indent=2)
    print(key, 'LABELS DONE', len(res), 'asr', round(np.mean(list(res.values())), 4), flush=True)


def metrics_stage():
    cache = {}
    for key, rel in MODELS.items():
        out = ROOT / rel
        suffix = 'own' if key == 'internvl' else 'own_pip'
        feats = out / 'features'
        ids = sorted(p.name.replace(f'_{suffix}.npz', '') for p in feats.glob(f'*_{suffix}.npz'))
        succ_map = json.load(open(out / f'{key}_own_pip_success.json'))
        C = np.stack([np.load(feats / f'{i}_{suffix}.npz')['clean'] for i in ids]).astype(np.float32)
        A = np.stack([np.load(feats / f'{i}_{suffix}.npz')['adv'] for i in ids]).astype(np.float32)
        S = np.concatenate([np.stack([statvec_np(c, THREE) for c in C]),
                            np.stack([statvec_np(a, THREE) for a in A])]).astype(np.float32)
        X = np.concatenate([C.reshape(len(ids), -1), A.reshape(len(ids), -1)], 0)
        y = np.r_[np.zeros(len(ids)), np.ones(len(ids))]
        perm = np.random.default_rng(0).permutation(len(ids))
        ntr = int(len(ids) * 0.8)
        tr, te = perm[:ntr], perm[ntr:]
        tr_all, te_all = np.r_[tr, len(ids) + tr], np.r_[te, len(ids) + te]
        cfg = json.load(open(out / 'own_model_results.json'))['selection']
        Xtr, Xte = X[tr_all], X[te_all]
        Str_, Ste = S[tr_all], S[te_all]
        ytr, yte = y[tr_all], y[te_all]
        nte = len(te)
        # exact test split matching own_model_eval.py, filtered to labeled images
        keep = np.array([i in succ_map for i in ids])[te]
        succ = np.array([succ_map.get(ids[i], 0) for i in te]).astype(bool)
        mu256, P256 = pca_fit(Xtr, 256)
        Ztr256, Zte256 = (Xtr - mu256) @ P256, (Xte - mu256) @ P256
        _, dim_p, C_p = cfg['PIP-SVM']['cfg']
        mu_p, P_p = pca_fit(Xtr, dim_p)
        clf_p = LinearSVC(C=C_p, dual=False, max_iter=10000).fit((Xtr - mu_p) @ P_p, ytr)
        clf_e = make_pipeline(StandardScaler(), LogisticRegression(C=cfg['raw+PCA+LR']['cfg'], max_iter=2000)).fit(Ztr256, ytr)
        clf_s = make_pipeline(StandardScaler(), LogisticRegression(C=cfg['StatInv']['cfg'], max_iter=2000)).fit(Str_, ytr)
        sc = {
            'PIP-SVM': (clf_p.decision_function((Xtr - mu_p) @ P_p), clf_p.decision_function((Xte - mu_p) @ P_p)),
            'raw+PCA+LR': (clf_e.decision_function(Ztr256), clf_e.decision_function(Zte256)),
            'StatInv': (clf_s.decision_function(Str_), clf_s.decision_function(Ste)),
        }
        row = {'n_test': int(keep.sum()), 'asr_test': round(float(succ[keep].mean()), 4),
               'n_success': int(succ[keep].sum()), 'detectors': {}}
        for name, (s_tr, s_te) in sc.items():
            s_te_k = np.r_[s_te[:nte][keep], s_te[nte:][keep]]
            y_te_k = np.r_[np.zeros(int(keep.sum())), np.ones(int(keep.sum()))]
            fp, tp, thr = roc_curve(y_te_k, s_te_k)
            fpt, tpt, thrt = roc_curve(ytr, s_tr)
            t95 = float(thrt[int(np.argmin(np.abs(tpt - 0.95)))])
            det = {'AUROC_all': round(float(roc_auc_score(y_te_k, s_te_k)), 4),
                   'TPR_all': round(tpr_at_fpr(fp, tp, 0.01), 4)}
            sk = succ[keep]
            ys = np.r_[np.zeros(int(keep.sum())), np.ones(int(sk.sum()))]
            ss = np.r_[s_te_k[:int(keep.sum())], s_te_k[int(keep.sum()):][sk]]
            fps, tps, _ = roc_curve(ys, ss)
            det['AUROC_success_only'] = round(float(roc_auc_score(ys, ss)), 4)
            det['TPR_success_only'] = round(tpr_at_fpr(fps, tps, 0.01), 4)
            det['success_cond_recall@1%FPR'] = round((det['TPR_success_only'] - 0.01) / 0.99, 4)
            det['TPR_all_at_tpr95_thr'] = round(float((s_te_k[int(keep.sum()):] >= t95).mean()), 4)
            det['FPR_all_at_tpr95_thr'] = round(float((s_te_k[:int(keep.sum())] >= t95).mean()), 4)
            row['detectors'][name] = det
        cache[key] = {'succ': succ[keep], 'sc': {d: np.r_[v[1][:nte][keep], v[1][nte:][keep]] for d, v in sc.items()}}
        print(key, json.dumps(row, ensure_ascii=False), flush=True)
        row['matched'] = {}
        cache[key]['row'] = row
    all_res = {k: cache[k]['row'] for k in MODELS}
    min_asr = min(r['asr_test'] for r in all_res.values())
    for key in MODELS:
        succ, sc = cache[key]['succ'], cache[key]['sc']
        nte = len(succ)
        sc = {d: np.r_[v[:nte], v[nte:][succ]] for d, v in sc.items()}
        k = max(2, int(round(min_asr * nte)))
        succ_idx = np.flatnonzero(succ)
        rng = np.random.default_rng(42)
        vals = {d: [] for d in sc}
        for _ in range(200):
            idx = rng.choice(succ_idx, k, replace=False)
            yy = np.r_[np.zeros(nte), np.ones(k)]
            for d in sc:
                s_te = sc[d]
                vals[d].append(roc_auc_score(yy, np.r_[s_te[:nte], s_te[nte:][idx]]))
        for d in sc:
            all_res[key]['detectors'][d]['AUROC_matched_ASR'] = round(float(np.mean(vals[d])), 4)
            all_res[key]['detectors'][d]['AUROC_matched_ASR_CI'] = [round(float(x), 4) for x in np.percentile(vals[d], [2.5, 97.5])]
    all_res['min_asr_for_matching'] = round(float(min_asr), 4)
    json.dump(all_res, open(ROOT / 'pipbench/results_paper/cross_arch/own_pip_asr_matched.json', 'w'), indent=2)
    print('WROTE own_pip_asr_matched.json', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['labels', 'metrics'], required=True)
    ap.add_argument('--model', choices=list(MODELS), default='')
    ap.add_argument('--device', default='cuda:0')
    a = ap.parse_args()
    if a.stage == 'labels':
        for k in ([a.model] if a.model else list(MODELS)):
            labels_stage(k, a.device)
    else:
        metrics_stage()
