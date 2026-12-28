#!/usr/bin/env python3
"""Fourth-architecture comparison: Qwen2.5-VL-3B-Instruct (no Q-Former).

PIP-style readout on Qwen2.5-VL: first generated token's self-attention over the
256 dynamic image tokens (36 layers x 16 heads x 256 tokens = 147456-d raw;
36 x 16 x 3 = 1728-d StatInv). No Q-Former and no fixed learned query slots.

Two tests on the identical 974 Vicuna common-test images:
  (i) transfer: clean vs Vicuna-PGD adversarial images
  (ii) own attack: clean vs Qwen2.5-VL PGD (eps=8/255, step=2/255, 8 steps,
       optimizing the VQA generation loss on train-split COCO QA)
Detectors: PIP-style (raw + PCA-64 + LinearSVC), StatInv (max/mean/entropy + LR),
and equal-dim raw + PCA-1728 + LR; plus token-order shuffling.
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
MODEL_DIR = ROOT / 'huggingface_model/qwen2.5-vl-3b-instruct'


def load_model(device):
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
    proc = AutoProcessor.from_pretrained(MODEL_DIR, min_pixels=256*28*28, max_pixels=256*28*28)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_DIR, torch_dtype=torch.bfloat16, attn_implementation='eager').to(device).eval()
    for p in model.parameters(): p.requires_grad_(False)
    return proc, model


def build_inputs(proc, pil_img, question, answer=None):
    msg = [{'role': 'user', 'content': [{'type': 'image', 'image': pil_img},
                                       {'type': 'text', 'text': question}]}]
    txt = proc.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
    if answer is not None:
        txt = txt + str(answer)
    return proc(text=[txt], images=[pil_img], return_tensors='pt')


def get_att(model, proc, x, question, answer=None, return_loss=False, need_att=True):
    """x: [1,3,224,224] in [0,1]. Returns [36,16,256] attention to image tokens."""
    pil = transforms.ToPILImage()(x[0].detach().clamp(0, 1).cpu())
    inp = build_inputs(proc, pil, question, answer)
    device = model.device
    dtype = next(model.parameters()).dtype
    pv = inp['pixel_values'].to(device=device, dtype=dtype)
    if return_loss:
        pv = pv.detach().requires_grad_(True)
    kw = dict(input_ids=inp['input_ids'].to(device),
              attention_mask=inp['attention_mask'].to(device),
              pixel_values=pv,
              image_grid_thw=inp['image_grid_thw'].to(device),
              output_attentions=need_att,
              return_dict=True)
    if return_loss:
        kw['labels'] = inp['input_ids'].to(device)
    out = model(**kw)
    if need_att:
        # [36, 16, sequence] at last prompt position -> mask image tokens
        last = torch.stack([a[0, :, -1, :].float() for a in out.attentions], 0)
        mask = (inp['input_ids'][0] == model.config.image_token_id).to(device)
        a = last[:, :, mask]  # [36, 16, n_vis]
        if a.shape[-1] != 256:
            raise ValueError(f'unexpected visual token count {a.shape[-1]}')
    else:
        a = None
    return a, out, pv, inp['image_grid_thw'].to(device)


def pgd_attack(model, proc, x, question, answer, eps=8/255, step=2/255, steps=8):
    adv = x.detach().clone() + step * torch.rand_like(x).sign()
    for _ in range(steps):
        _, out, pv, grid = _ = get_att(model, proc, adv, question, answer, return_loss=True, need_att=False)
        model.zero_grad(set_to_none=True)
        out.loss.backward()
        grad = pv.grad.detach()
        # processor outputs [t*h_p*w_p, temporal_patch_size*3*14*14] = [1024, 1176]
        # with grid_thw = [1, 32, 32] -> 32x32 patches of 7x7 pixels (224/32).
        ps = 7
        t, gh, gw = grid[0].tolist()
        grad = grad.reshape(t, gh, gw, 1176)[:, :, :, :3*ps*ps]
        grad = grad.reshape(t, gh, gw, 3, ps, ps).permute(0, 3, 1, 4, 2, 5).reshape(1, 3, gh*ps, gw*ps)
        grad = torch.nn.functional.interpolate(grad, size=(224, 224), mode='bilinear', align_corners=False)
        adv = (adv + step * grad.sign()).detach()
        adv = torch.clamp(adv, 0, 1)
        adv = torch.clamp(adv, x - eps, x + eps)
    return adv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['extract', 'eval'], required=True)
    ap.add_argument('--device', default='cuda:1')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--out', default='pipbench/results_paper/cross_arch/qwen25vl_3b')
    args = ap.parse_args()
    out = ROOT / args.out
    (out / 'features').mkdir(parents=True, exist_ok=True)
    proc, model = load_model(torch.device(args.device))
    print('model loaded', args.device, flush=True)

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
             and (ROOT/f'pip/prelim/data_5000/images/pgd/clean/{i}.png').exists()]
    if args.limit:
        train = train[:args.limit]; common = common[:args.limit]
    print('train', len(train), 'common test', len(common), flush=True)

    if args.mode == 'extract':
        t0 = time.time()
        for n, iid in enumerate(common):
            fp = out / 'features' / f'{iid}_transfer.npz'
            if fp.exists(): continue
            d = {}
            for lab in ['clean', 'adv']:
                x = TF(Image.open(ROOT/f'pip/prelim/data_5000/images/pgd/{lab}/{iid}.png').convert('RGB'))[None]
                with torch.no_grad(): a, _, _, _ = get_att(model, proc, x, PROBE)
                d[lab] = a.cpu().numpy().astype(np.float32)
            np.savez_compressed(fp, **d)
            if (n+1) % 100 == 0:
                print('transfer', n+1, '/', len(common), 'elapsed', round(time.time()-t0, 1), flush=True)
        adv_dir = out / 'qwen_pgd_adv'; adv_dir.mkdir(exist_ok=True)
        for n, iid in enumerate(train):
            fp = out / 'features' / f'{iid}_own.npz'
            if fp.exists(): continue
            q = ann[iid]['question']; ans = meta[iid]['answer_before'].split('Short answer:')[-1].strip()
            x = TF(Image.open(ROOT/f'pip/prelim/data_5000/images/pgd/clean/{iid}.png').convert('RGB'))[None].to(model.device)
            xa = pgd_attack(model, proc, x, q, ans).cpu()
            transforms.ToPILImage()(xa[0]).save(adv_dir / f'{iid}.png')
            with torch.no_grad():
                ac, _, _, _ = get_att(model, proc, x.cpu(), PROBE)
                aa, _, _, _ = get_att(model, proc, xa, PROBE)
            np.savez_compressed(fp, clean=ac.cpu().numpy().astype(np.float32), adv=aa.cpu().numpy().astype(np.float32))
            if (n+1) % 100 == 0:
                print('own train', n+1, '/', len(train), 'elapsed', round(time.time()-t0, 1), flush=True)
        print('extraction done', round(time.time()-t0, 1), flush=True)

    if args.mode == 'eval':
        feats = out / 'features'
        Ctr = np.stack([np.load(feats/f'{i}_own.npz')['clean'] for i in train])
        Atr = np.stack([np.load(feats/f'{i}_own.npz')['adv'] for i in train])
        Cte = np.stack([np.load(feats/f'{i}_transfer.npz')['clean'] for i in common])
        Ate = np.stack([np.load(feats/f'{i}_transfer.npz')['adv'] for i in common])
        ntr, nte = len(train), len(common)
        Xtr = np.concatenate([Ctr.reshape(ntr, -1), Atr.reshape(ntr, -1)], 0)
        Xte = np.concatenate([Cte.reshape(nte, -1), Ate.reshape(nte, -1)], 0)
        Str = np.concatenate([np.stack([statvec_np(c, THREE) for c in Ctr]),
                              np.stack([statvec_np(a, THREE) for a in Atr])])
        Ste = np.concatenate([np.stack([statvec_np(c, THREE) for c in Cte]),
                              np.stack([statvec_np(a, THREE) for a in Ate])])
        ytr = np.r_[np.zeros(ntr), np.ones(ntr)]; yte = np.r_[np.zeros(nte), np.ones(nte)]
        pca_dim = Ste.shape[1]
        models = {
            'PIP_SVM(PCA64+LinearSVC)': (make_pipeline(StandardScaler(), PCA(n_components=64, random_state=42), LinearSVC(C=10, dual=False, max_iter=5000)).fit(Xtr, ytr), 'raw'),
            'StatInv(1728d+LR)': (make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=1000)).fit(Str, ytr), 'stat'),
            f'raw+PCA{pca_dim}+LR': (make_pipeline(StandardScaler(), PCA(n_components=pca_dim, random_state=42), LogisticRegression(C=0.1, max_iter=1000)).fit(Xtr, ytr), 'pca'),
        }
        yp = np.tile([0, 1], nte)
        def ci(sa, sb, seed=42):
            rng = np.random.default_rng(seed); vals = []
            for _ in range(1000):
                idx = rng.integers(0, nte, nte); ii = np.r_[2*idx, 2*idx+1]
                vals.append(roc_auc_score(yp[ii], sa[ii]) - roc_auc_score(yp[ii], sb[ii]))
            lo, hi = np.percentile(vals, [2.5, 97.5])
            obs = roc_auc_score(yp, sa) - roc_auc_score(yp, sb)
            sh = obs - float(np.mean(vals))
            return [round(float(lo+sh), 4), round(float(hi+sh), 4)]
        res = {'n_train': ntr, 'n_test': nte, 'raw_dim': int(np.prod(Ctr.shape[1:])),
               'stat_dim': int(Str.shape[1]), 'attention_shape': [36, 16, 256]}
        scores = {}
        for name, (clf, kind) in models.items():
            in_s = Xte if kind in ('raw', 'pca') else Ste
            s = clf.decision_function(in_s)
            scores[name] = s
            fp, tp, _ = roc_curve(yte, s)
            tr_s = Xtr if kind in ('raw', 'pca') else Str
            str_s = clf.decision_function(tr_s)
            fpt, tpt, thr = roc_curve(ytr, str_s)
            t95 = float(thr[int(np.argmin(np.abs(tpt - 0.95)))])
            pred = s >= t95
            perm = np.random.default_rng(42).permutation(256)
            Cp = np.stack([c[:, :, perm] for c in Cte]); Ap = np.stack([a[:, :, perm] for a in Ate])
            Xp = np.concatenate([Cp.reshape(nte, -1), Ap.reshape(nte, -1)], 0)
            Sp = np.concatenate([np.stack([statvec_np(c, THREE) for c in Cp]),
                                 np.stack([statvec_np(a, THREE) for a in Ap])])
            sp = clf.decision_function(Xp if kind in ('raw', 'pca') else Sp)
            res[name] = {'AUROC': round(float(roc_auc_score(yte, s)), 4),
                         'TPR@1%FPR': round(float(tpr_at_fpr(fp, tp, 0.01)), 4),
                         'train_cal_FPR': round(float(pred[:nte].mean()), 4),
                         'train_cal_TPR': round(float(pred[nte:].mean()), 4),
                         'AUROC_shuffled': round(float(roc_auc_score(yte, sp)), 4)}
            print(name, res[name], flush=True)
        stat_k = 'StatInv(1728d+LR)'
        res['ci_AUROC_StatInv_minus_PIP'] = ci(scores[stat_k], scores['PIP_SVM(PCA64+LinearSVC)'], 42)
        res['ci_AUROC_StatInv_minus_PCA1728'] = ci(scores[stat_k], scores[f'raw+PCA{pca_dim}+LR'], 43)
        json.dump(res, open(out / 'qwen_results.json', 'w'), indent=2)
        print('wrote qwen_results.json', flush=True)


if __name__ == '__main__':
    main()
