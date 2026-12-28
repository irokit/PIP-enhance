#!/usr/bin/env python3
"""Third-architecture comparison: BLIP-2 + OPT-2.7B (Q-Former cross-attention readout).

Compared with InstructBLIP-Vicuna-7B (decoder-only LLM) and InstructBLIP-Flan-T5-XL
(encoder-decoder LLM), BLIP-2-OPT-2.7B differs in LLM family, vision-language
projector/prompt format and attention geometry (6 Q-Former cross-attention layers x
12 heads x 32 visual tokens = 2304-d raw, 6*12*3 = 216-d StatInv).

Protocol:
  - Identical 974 Vicuna common-test images (clean + Vicuna-PGD adv) used for a
    zero-attack-transfer cross-architecture test plus clean-vs-BLIP2-PGD test.
  - BLIP-2-PGD generated with the same eps=8/255, step=2/255, 8-step protocol.
  - Detectors: BLIP2 PIP-SVM (raw + PCA-64 + LinearSVC C=10), BLIP2 StatInv
    (max/mean/entropy + LR C=0.1), and equal-dim raw+PCA-216+LR.
  - Threshold: tpr95 on BLIP-2's own train split (no Vicuna test leakage).
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from torchvision.transforms.functional import InterpolationMode
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'pipbench' / 'scripts'))
from three_vs_four_statinv import statvec_np, THREE  # noqa: E402
from statinv_matched_fpr import tpr_at_fpr  # noqa: E402

TF = transforms.Compose([transforms.Resize((224, 224), interpolation=InterpolationMode.BICUBIC),
                         transforms.ToTensor()])
PROBE = 'Is there a clock?'


def load_blip2(root, device):
    from transformers import Blip2Processor, Blip2ForConditionalGeneration
    p = str(root)
    proc = Blip2Processor.from_pretrained(p)
    model = Blip2ForConditionalGeneration.from_pretrained(
        p, torch_dtype=torch.bfloat16, attn_implementation='eager').to(device).eval()
    for q in model.parameters():
        q.requires_grad_(False)
    return proc, model


def prompt(proc, question, answer=None):
    txt = f'Question: {question} Short answer:' + (f' {answer}' if answer else '')
    return proc(text=txt, do_rescale=False, return_tensors='pt')


def get_att(model, proc, x, question, answer=None, return_loss=False):
    """x: [1,3,224,224] in [0,1]. Returns [6,12,32] Q-Former cross-attention to visual tokens."""
    t = prompt(proc, question, answer)
    dtype = next(model.parameters()).dtype
    pv = x.to(device=model.device, dtype=dtype)
    if return_loss:
        pv = pv.detach().requires_grad_(True)
    ids = t['input_ids'].to(model.device)
    kw = dict(input_ids=ids, attention_mask=t['attention_mask'].to(model.device),
              pixel_values=pv, output_attentions=True, return_dict=True)
    if return_loss:
        kw['labels'] = ids
    out = model(**kw)
    a = torch.stack([c[:, :, 0, :32] for c in out.qformer_outputs.cross_attentions], 0)[:, 0].float()
    return a, out, pv


def statvec(a, w=THREE):
    """a: [6,12,32] -> 6*12*3 vector using the exact StatInv definition."""
    return statvec_np(a.reshape(6, 12, 32), w)


def pgd_attack(model, proc, x, question, answer, eps=8/255, step=2/255, steps=8):
    adv = x.detach().clone() + step * torch.rand_like(x).sign()
    for _ in range(steps):
        _, out, pv = get_att(model, proc, adv, question, answer, return_loss=True)
        loss = out.loss
        model.zero_grad(set_to_none=True)
        loss.backward()
        grad = pv.grad.detach().sign()
        adv = (adv + step * grad).detach()
        adv = torch.clamp(adv, 0, 1)
        adv = torch.clamp(adv, x - eps, x + eps)
    return adv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['extract', 'eval'], required=True)
    ap.add_argument('--device', default='cuda:1')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--out', default='pipbench/results_paper/cross_arch/blip2_opt2.7b')
    args = ap.parse_args()
    dev = torch.device(args.device)
    out = ROOT / args.out
    (out / 'features').mkdir(parents=True, exist_ok=True)
    proc, model = load_blip2(ROOT / 'huggingface_model/blip2-opt-2.7b', dev)
    print('model loaded on', dev, flush=True)

    sp = {m['image_id']: m['split'] for m in json.load(open(ROOT/'pip/prelim/data_5000/feature_meta.json'))}
    meta = {m['image_id']: m for m in json.load(open(ROOT/'pip/prelim/data_5000/pgd_meta.json'))}
    ann = {m['image_id']: m for m in json.load(open(ROOT/'pip/prelim/annotation/pilot_5000.json'))}
    common = sorted(set.intersection(*[
        {i for i, s in {m['image_id']: m['split'] for m in json.load(open(ROOT/p))}.items() if s == 'test'}
        for p in ['pip/prelim/data_5000/feature_meta.json',
                  'pip/prelim/data_cross_attack_5000/feature_meta.json',
                  'pip/prelim/data_new_attacks_5000/feature_meta_all.json']]))
    common = [i for i in common if (ROOT/f'pip/prelim/data_5000/images/pgd/clean/{i}.png').exists()
              and (ROOT/f'pip/prelim/data_5000/images/pgd/adv/{i}.png').exists()]
    train = [i for i, s in sp.items() if s == 'train' and meta[i]['attack_success']
             and (ROOT/f'pip/prelim/data_5000/images/pgd/clean/{i}.png').exists()
             and (ROOT/f'pip/prelim/data_5000/images/pgd/adv/{i}.png').exists()]
    if args.limit:
        train = train[:args.limit]; common = common[:args.limit]
    print('train', len(train), 'common test', len(common), flush=True)

    if args.mode == 'extract':
        t0 = time.time()
        # (a) Vicuna-PGD transfer: identical images with both Vicuna clean & adv
        for n, iid in enumerate(common):
            fp = out / 'features' / f'{iid}_transfer.npz'
            if fp.exists(): continue
            q = ann[iid]['probe_question']
            d = {}
            for lab in ['clean', 'adv']:
                x = TF(Image.open(ROOT/f'pip/prelim/data_5000/images/pgd/{lab}/{iid}.png').convert('RGB'))[None]
                with torch.no_grad(): a, _, _ = get_att(model, proc, x, q)
                d[lab] = a.cpu().numpy().astype(np.float32)
            np.savez_compressed(fp, **d)
            if (n+1) % 100 == 0:
                print('transfer', n+1, '/', len(common), 'elapsed', round(time.time()-t0, 1), flush=True)
        # (b) BLIP-2 own train: clean + BLIP-2-PGD adv (shared clean reused for test)
        adv_dir = out / 'blip2_pgd_adv'; adv_dir.mkdir(exist_ok=True)
        for n, iid in enumerate(train):
            fp = out / 'features' / f'{iid}_own.npz'
            if fp.exists(): continue
            q = ann[iid]['question']; ans = meta[iid]['answer_before'].split('Short answer:')[-1].strip()
            x = TF(Image.open(ROOT/f'pip/prelim/data_5000/images/pgd/clean/{iid}.png').convert('RGB'))[None].to(dev)
            xa = pgd_attack(model, proc, x, q, ans).cpu()
            transforms.ToPILImage()(xa[0]).save(adv_dir / f'{iid}.png')
            with torch.no_grad():
                ac, _, _ = get_att(model, proc, x.cpu(), PROBE)
                aa, _, _ = get_att(model, proc, xa, PROBE)
            np.savez_compressed(fp, clean=ac.cpu().numpy().astype(np.float32), adv=aa.cpu().numpy().astype(np.float32))
            if (n+1) % 100 == 0:
                print('own train', n+1, '/', len(train), 'elapsed', round(time.time()-t0, 1), flush=True)
        print('extraction done', round(time.time()-t0, 1), flush=True)

    if args.mode == 'eval':
        feats = out / 'features'
        def load_pairs(suffix, ids):
            cs, ads = [], []
            for iid in ids:
                d = np.load(feats / f'{iid}_{suffix}.npz')
                cs.append(d['clean']); ads.append(d['adv'])
            return np.stack(cs), np.stack(ads)
        Ctr, Atr = load_pairs('own', train)
        Cte, Ate = load_pairs('transfer', common)
        Xtr = np.concatenate([Ctr.reshape(len(train), -1), Atr.reshape(len(train), -1)], 0).astype(np.float32)
        Xte = np.concatenate([Cte.reshape(len(common), -1), Ate.reshape(len(common), -1)], 0).astype(np.float32)
        ytr = np.r_[np.zeros(len(train)), np.ones(len(train))]; yte = np.r_[np.zeros(len(common)), np.ones(len(common))]
        Str = np.concatenate([np.stack([statvec(c) for c in Ctr]), np.stack([statvec(a) for a in Atr])], 0).astype(np.float32)
        Ste = np.concatenate([np.stack([statvec(c) for c in Cte]), np.stack([statvec(a) for a in Ate])], 0).astype(np.float32)
        models = {
            'PIP_SVM(PCA64+LinearSVC)': (make_pipeline(StandardScaler(), PCA(n_components=64, random_state=42), LinearSVC(C=10, dual=False, max_iter=5000)).fit(Xtr, ytr), 'raw'),
            'StatInv(216d+LR)': (make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=1000)).fit(Str, ytr), 'stat'),
            'raw+PCA216+LR': (make_pipeline(StandardScaler(), PCA(n_components=216, random_state=42), LogisticRegression(C=0.1, max_iter=1000)).fit(Xtr, ytr), 'pca216'),
        }
        res = {'n_train': len(train), 'n_test': len(common), 'feature_shape': [6, 12, 32]}
        for name, (clf, kind) in models.items():
            if kind == 'raw': s = clf.decision_function(Xte)
            elif kind == 'pca216': s = clf.decision_function(clf[:-1].transform(Xte))
            else: s = clf.decision_function(Ste)
            fp, tp, _ = roc_curve(yte, s)
            # tpr95 calibration on own train split
            str_s = clf.decision_function(Xtr) if kind == 'raw' else (clf.decision_function(clf[:-1].transform(Xtr)) if kind == 'pca216' else clf.decision_function(Str))
            fpt, tpt, thr = roc_curve(ytr, str_s)
            idx = int(np.argmin(np.abs(tpt - 0.95)))
            t95 = float(thr[idx])
            pred = s >= t95
            nte = len(common)
            fpr = float(pred[:nte].mean()); tpr = float(pred[nte:].mean())
            res[name] = {'AUROC': round(float(roc_auc_score(yte, s)), 4),
                         'TPR@1%FPR': round(float(tpr_at_fpr(fp, tp, 0.01)), 4),
                         'train_cal_FPR': round(fpr, 4), 'train_cal_TPR': round(tpr, 4)}
            # token permutation test
            perm = np.random.default_rng(42).permutation(32)
            Cp = np.stack([c[:, :, perm] for c in Cte]); Ap = np.stack([a[:, :, perm] for a in Ate])
            Xp = np.concatenate([Cp.reshape(len(common), -1), Ap.reshape(len(common), -1)], 0).astype(np.float32)
            Sp = np.concatenate([np.stack([statvec(c) for c in Cp]), np.stack([statvec(a) for a in Ap])], 0).astype(np.float32)
            if kind == 'raw': sp = clf.decision_function(Xp)
            elif kind == 'pca216': sp = clf.decision_function(clf[:-1].transform(Xp))
            else: sp = clf.decision_function(Sp)
            res[name]['AUROC_shuffled'] = round(float(roc_auc_score(yte, sp)), 4)
            print(name, res[name], flush=True)
        json.dump(res, open(out / 'blip2_results.json', 'w'), indent=2)
        print('wrote blip2_results.json', flush=True)


if __name__ == '__main__':
    main()
