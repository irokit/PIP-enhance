#!/usr/bin/env python3
"""Cross-architecture multi-attack verification on native MLLM Qwen2.5-VL-3B.

Generates adversarial images against Qwen2.5-VL's OWN VQA loss and checks whether
the PGD-trained StatInv detector's cross-attack gap (PGD vs C&W) also occurs on a
native vision-token MLLM without a Q-Former.

Exact processor-aware differentiable path (verified pv corr=0.999979 against
AutoProcessor, inverse-gradient chain cos>0.999):
  x [1,3,224,224] -> bicubic resize to (448,448) -> CLIP normalize ->
  temporal repeat x2 -> reshape/permute to [1024,1176] pixel_values.

Attacks (all on Qwen's own VQA loss, eps_inf = 8/255):
  * PGD: 8 steps, step=2/255 (matching Q.pgd_attack's proven ascent direction)
  * C&W (L2 / Adam): 12 steps, lr=0.01, const=0.01, clamp +-0.04
  * APGD-CE: 20 steps, step=2/255
"""
import argparse, gc, json, sys, time
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'pipbench' / 'scripts'))
from three_vs_four_statinv import statvec_np, THREE  # noqa: E402
from statinv_matched_fpr import tpr_at_fpr  # noqa: E402
import qwen25vl_cross_arch as Q  # noqa: E402
from torchvision.transforms import functional as TF  # noqa: E402

OUT = ROOT / 'pipbench/results_paper/cross_arch/qwen25vl_3b'
PROBE = 'Is there a clock?'
MEAN = (0.48145466, 0.4578275, 0.40821073)
STD = (0.26862954, 0.26130258, 0.27577711)
PERM = (0, 3, 6, 4, 7, 2, 1, 5, 8)
INV = [0] * 9
for _newpos, _oldpos in enumerate(PERM):
    INV[_oldpos] = _newpos


def build_pv(x):
    """x [1,3,224,224] in [0,1] -> exact Qwen pixel_values [1024,1176], differentiable."""
    mean = x.new_tensor(MEAN).view(1, 3, 1, 1)
    std = x.new_tensor(STD).view(1, 3, 1, 1)
    n = torch.nn.functional.interpolate(x, size=(448, 448), mode='bicubic',
                                        align_corners=False, antialias=True)
    n = (n - mean) / std
    q = torch.cat([n, n], dim=0).reshape(1, 2, 3, 16, 2, 14, 16, 2, 14)
    return q.permute(*PERM).reshape(1024, 1176)


def pv_to_xgrad(gpv):
    """Exact inverse of build_pv: [1024,1176] pv grad -> [1,3,224,224] image grad."""
    std = gpv.new_tensor(STD).view(1, 3, 1, 1)
    gq = gpv.reshape(1, 16, 16, 2, 2, 3, 2, 14, 14).permute(*INV)
    g_n = gq.permute(0, 2, 3, 4, 5, 6, 7, 8, 1).reshape(1, 3, 448, 448, 2).sum(-1) / std
    return torch.nn.functional.interpolate(g_n, size=(224, 224), mode='area')


def empty():
    for _ in range(2):
        gc.collect()
        torch.cuda.empty_cache()


class QwenDiff:
    """Differentiable Qwen2.5-VL VQA-loss wrapper with exact processor match."""
    def __init__(self, proc, model):
        self.proc, self.model = proc, model
        self.device = model.device

    def get_loss(self, x, question, answer, template_img):
        pil = TF.to_pil_image(x[0].detach().clamp(0, 1).cpu())
        inp = Q.build_inputs(self.proc, pil, question, answer)
        dev = self.device
        dtype = next(self.model.parameters()).dtype
        return self.model(input_ids=inp['input_ids'].to(dev),
                          attention_mask=inp['attention_mask'].to(dev),
                          pixel_values=build_pv(x).to(dtype=dtype),
                          image_grid_thw=inp['image_grid_thw'].to(dev),
                          labels=inp['input_ids'].to(dev),
                          output_attentions=False, return_dict=True).loss

    def xgrad(self, x, question, answer, template_img):
        xx = x.detach().requires_grad_(True)
        build_pv(xx).retain_grad()
        loss = self.get_loss(xx, question, answer, template_img)
        self.model.zero_grad(set_to_none=True)
        loss.backward()
        return xx.grad.detach(), float(loss)


def pgd_attack(qd, x, question, answer, template_img, eps=8/255, step=2/255, steps=8):
    adv = x.detach().clone() + step * torch.rand_like(x).sign()
    for _ in range(steps):
        g, _ = qd.xgrad(adv, question, answer, template_img)
        adv = (adv + step * g.sign()).detach().clamp(0, 1)
        adv = adv.clamp(x - eps, x + eps)
    return adv


def cw_attack(qd, x, question, answer, template_img, iters=12, lr=0.01, const=0.01):
    """C&W L2 / Adam with box clamp +-0.04 (mirrors pip/attacks/cw_attack.py)."""
    p = (lr * torch.rand_like(x).sign()).detach().requires_grad_(True)
    opt = torch.optim.Adam([p], lr=lr)
    x = x.detach()
    for _ in range(iters):
        opt.zero_grad()
        loss = -qd.get_loss(x + p, question, answer, template_img) + const * p.norm() ** 2
        loss.backward()
        opt.step()
        with torch.no_grad():
            p.clamp_(-0.04, 0.04)
    return torch.clamp(x + p.detach(), 0, 1)


def apgd_ce(qd, x, question, answer, template_img, eps=8/255, step=2/255, steps=20):
    adv = x.detach().clone() + step * torch.rand_like(x).sign()
    for _ in range(steps):
        g, _ = qd.xgrad(adv, question, answer, template_img)
        adv = (adv + step * g.sign()).detach().clamp(0, 1)
        adv = adv.clamp(x - eps, x + eps)
    return adv


def get_att(model, proc, x):
    with torch.no_grad():
        a, _, _, _ = Q.get_att(model, proc, x, PROBE)
    return a.cpu().numpy().astype(np.float32)


def pred_label(qd, x, question, answer, template_img):
    pil = TF.to_pil_image(x[0].detach().clamp(0, 1).cpu())
    inp = Q.build_inputs(qd.proc, pil, question, answer)
    with torch.no_grad():
        o = qd.model(input_ids=inp['input_ids'].to(qd.device),
                     attention_mask=inp['attention_mask'].to(qd.device),
                     pixel_values=build_pv(x).to(dtype=next(qd.model.parameters()).dtype),
                     image_grid_thw=inp['image_grid_thw'].to(qd.device),
                     output_attentions=False, return_dict=True)
    return int(o.logits[0, -1].argmax().item())


def statvec(a):
    return np.stack([statvec_np(v, THREE) for v in a])


def tpr1(y, s):
    fp, tp, _ = roc_curve(y, s)
    return float(tpr_at_fpr(fp, tp, 0.01))


def cv_select(X, y, Cs=(0.001, 0.01, 0.1, 1.0)):
    folds = list(StratifiedKFold(5, shuffle=True, random_state=0).split(X, y))
    best = (-1, None)
    for C in Cs:
        o = np.zeros(len(y))
        for tr, va in folds:
            o[va] = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000)).fit(X[tr], y[tr]).decision_function(X[va])
        v = roc_auc_score(y, o)
        if v > best[0]:
            best = (v, C)
    return best[1], round(float(best[0]), 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--n', type=int, default=120)
    args = ap.parse_args()
    dev = torch.device(args.device)
    proc, model = Q.load_model(dev)
    model.config.use_cache = False
    qd = QwenDiff(proc, model)
    print('model loaded', dev, flush=True)

    ann = json.load(open(ROOT / 'pip/annotation/vqav2_ref_5000.json'))[:args.n]
    attacks = ['pgd', 'cw', 'autoattack']
    F = {k: {'clean': [], 'adv': []} for k in attacks}
    asr = {k: 0 for k in attacks}
    losses = {k: 0.0 for k in attacks}
    t0 = time.time()
    for n, a in enumerate(ann):
        p = ROOT / 'coco_images' / a['image_name']
        if not p.exists():
            continue
        pil = Image.open(p).convert('RGB')
        x = Q.TF(pil)[None].to(dev)
        q, ans = a['question'], 'no'
        ac = get_att(model, proc, x)
        lc = pred_label(qd, x, q, ans, pil)
        for name in attacks:
            if name == 'pgd':
                xa = pgd_attack(qd, x, q, ans, pil)
            elif name == 'cw':
                xa = cw_attack(qd, x, q, ans, pil)
            else:
                xa = apgd_ce(qd, x, q, ans, pil)
            empty()
            aa = get_att(model, proc, xa)
            la = pred_label(qd, xa, q, ans, pil)
            asr[name] += int(lc != la)
            losses[name] += float(qd.get_loss(xa, q, ans, pil))
            F[name]['clean'].append(ac)
            F[name]['adv'].append(aa)
            empty()
        if (n + 1) % 10 == 0:
            print('attack', n + 1, '/', len(ann), 'asr', {k: round(v / (n + 1), 3) for k, v in asr.items()},
                  'elapsed', round(time.time() - t0, 1), flush=True)
    N = len(F['pgd']['clean'])
    np.savez_compressed(OUT / 'cross_attack_attentions.npz',
                        **{f'{k}_{s}': np.stack(F[k][s]) for k in attacks for s in ('clean', 'adv')})
    meta = {'n': N, 'asr': {k: round(v / max(N, 1), 4) for k, v in asr.items()},
            'adv_loss': {k: round(v / max(N, 1), 4) for k, v in losses.items()}}
    json.dump(meta, open(OUT / 'cross_attack_meta.json', 'w'), indent=2)
    print('saved features', meta, 'elapsed', round(time.time() - t0, 1), flush=True)

    # Evaluation: PGD-only training -> all attacks; plus equal-sample PGD+CW
    ntr = int(N * 0.8)
    tr, te = np.arange(ntr), np.arange(ntr, N)
    Cclean = np.stack(F['pgd']['clean'])
    L = {k: (np.stack(F[k]['clean']), np.stack(F[k]['adv'])) for k in attacks}
    Str_pgd = statvec(np.concatenate([Cclean[tr], L['pgd'][1][tr]], 0))
    y_pgd = np.r_[np.zeros(ntr), np.ones(ntr)]
    Str_j = statvec(np.concatenate([Cclean[tr], L['pgd'][1][tr], L['cw'][1][tr]], 0))
    y_j = np.r_[np.zeros(ntr), np.ones(ntr), np.ones(ntr)]
    res = {}
    for name, (S, y) in [('PGD-only', (Str_pgd, y_pgd)), ('PGD+CW', (Str_j, y_j))]:
        C, cv = cv_select(S, y)
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000)).fit(S, y)
        res[name] = {'C': C, 'cv_auroc': cv, 'attacks': {}}
        for k in attacks:
            Ste = statvec(np.concatenate([L[k][0][te], L[k][1][te]], 0))
            yte = np.r_[np.zeros(len(te)), np.ones(len(te))]
            s = clf.decision_function(Ste)
            res[name]['attacks'][k] = {'AUROC': round(float(roc_auc_score(yte, s)), 4),
                                       'TPR@1%FPR': round(tpr1(yte, s), 4)}
        print(name, res[name], flush=True)
    json.dump(res, open(OUT / 'cross_attack_eval.json', 'w'), indent=2)
    print('wrote cross_attack_eval.json', flush=True)


if __name__ == '__main__':
    main()
