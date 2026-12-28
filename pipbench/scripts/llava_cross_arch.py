#!/usr/bin/env python3
"""Fifth-architecture comparison: LLaVA-1.5-7B (no Q-Former, 576 image tokens).

PIP-style readout on LLaVA-1.5: last prompt position self-attention over the
576 image tokens (24x24 patches of 14x14 px at 336 input; 32 layers x 32 heads
x 576 tokens = 589824-d raw; 32 x 32 x 3 = 3072-d StatInv).

Two tests on the identical 974 Vicuna common-test images:
  (i) transfer: clean vs Vicuna-PGD adversarial images
  (ii) own attack: clean vs LLaVA PGD (eps=8/255, step=2/255, 8 steps,
       optimizing the VQA generation loss on train-split COCO QA)
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'pipbench' / 'scripts'))
from three_vs_four_statinv import statvec_np, THREE  # noqa: E402

TF = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor()])
PROBE = 'Is there a clock?'
MODEL_DIR = ROOT / 'huggingface_model/llava-1.5-7b'


def load_model(device):
    from transformers import LlavaForConditionalGeneration, AutoProcessor
    proc = AutoProcessor.from_pretrained(MODEL_DIR)
    model = LlavaForConditionalGeneration.from_pretrained(
        MODEL_DIR, torch_dtype=torch.bfloat16, attn_implementation='eager').to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return proc, model


def build_inputs(proc, pil_img, question, answer=None):
    msg = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': question}]}]
    txt = proc.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
    if answer is not None:
        txt = txt + ' ' + str(answer)
    return proc(text=[txt], images=[pil_img], return_tensors='pt')


def get_att(model, proc, x, question, answer=None, return_loss=False, need_att=True):
    """x: [1,3,224,224] in [0,1]. Returns [L,H,n_vis] attention to image tokens."""
    pil = transforms.ToPILImage()(x[0].detach().clamp(0, 1).cpu())
    inp = build_inputs(proc, pil, question, answer)
    device = model.device
    dtype = next(model.parameters()).dtype
    pv = inp['pixel_values'].to(device=device, dtype=dtype)
    if return_loss:
        pv = pv.detach().requires_grad_(True)
    ids = inp['input_ids'].to(device)
    kw = dict(input_ids=ids, attention_mask=inp['attention_mask'].to(device),
              pixel_values=pv, output_attentions=need_att, return_dict=True)
    if return_loss:
        labels = ids.clone()
        labels[ids == model.config.image_token_index] = -100
        kw['labels'] = labels
    out = model(**kw)
    a = None
    if need_att:
        last = torch.stack([at[0, :, -1, :].float() for at in out.attentions], 0)  # [L,H,seq]
        mask = (ids[0] == model.config.image_token_index).to(device)
        a = last[:, :, mask].cpu()  # [L,H,n_vis]
    return a, out, pv


def pgd_attack(model, proc, x, question, answer, eps=8 / 255, step=2 / 255, steps=8):
    adv = x.detach().clone() + step * torch.rand_like(x).sign()
    for _ in range(steps):
        _, out, pv = get_att(model, proc, adv, question, answer, return_loss=True, need_att=False)
        model.zero_grad(set_to_none=True)
        out.loss.backward()
        g = pv.grad.detach()
        # pixel_values is [1,3,336,336]; upsample gradient to 224 input grid
        g = torch.nn.functional.interpolate(g, size=(224, 224), mode='bilinear', align_corners=False)
        adv = (adv + step * g.sign()).detach().clamp(0, 1).clamp(x - eps, x + eps)
    return adv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['extract', 'eval_asr'], required=True)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--out', default='pipbench/results_paper/cross_arch/llava_1.5_7b')
    args = ap.parse_args()
    out = ROOT / args.out
    (out / 'features').mkdir(parents=True, exist_ok=True)
    proc, model = load_model(torch.device(args.device))
    print('model loaded', args.device, flush=True)

    sp = {m['image_id']: m['split'] for m in json.load(open(ROOT / 'pip/prelim/data_5000/feature_meta.json'))}
    meta = {m['image_id']: m for m in json.load(open(ROOT / 'pip/prelim/data_5000/pgd_meta.json'))}
    ann = {m['image_id']: m for m in json.load(open(ROOT / 'pip/prelim/annotation/pilot_5000.json'))}
    common = sorted(set.intersection(*[
        {i for i, s in {m['image_id']: m['split'] for m in json.load(open(ROOT / p))}.items() if s == 'test'}
        for p in ['pip/prelim/data_5000/feature_meta.json',
                  'pip/prelim/data_cross_attack_5000/feature_meta.json',
                  'pip/prelim/data_new_attacks_5000/feature_meta_all.json']]))
    common = [i for i in common if (ROOT / f'pip/prelim/data_5000/images/pgd/clean/{i}.png').exists()
              and (ROOT / f'pip/prelim/data_5000/images/pgd/adv/{i}.png').exists()]
    train = [i for i, s in sp.items() if s == 'train' and meta[i]['attack_success']
             and (ROOT / f'pip/prelim/data_5000/images/pgd/clean/{i}.png').exists()]
    if args.limit:
        train = train[:args.limit]; common = common[:args.limit]
    print('train', len(train), 'common test', len(common), flush=True)

    if args.mode == 'extract':
        t0 = time.time()
        for n, iid in enumerate(common):
            fp = out / 'features' / f'{iid}_transfer.npz'
            if fp.exists():
                continue
            d = {}
            for lab in ['clean', 'adv']:
                x = TF(Image.open(ROOT / f'pip/prelim/data_5000/images/pgd/{lab}/{iid}.png').convert('RGB'))[None]
                with torch.no_grad():
                    a, _, _ = get_att(model, proc, x, PROBE)
                d[lab] = a.cpu().numpy().astype(np.float32)
            np.savez_compressed(fp, **d)
            if (n + 1) % 100 == 0:
                print('transfer', n + 1, '/', len(common), 'elapsed', round(time.time() - t0, 1), flush=True)
        adv_dir = out / 'llava_pgd_adv'; adv_dir.mkdir(exist_ok=True)
        succ = []
        for n, iid in enumerate(train):
            fp = out / 'features' / f'{iid}_own.npz'
            if fp.exists():
                continue
            q = ann[iid]['question']; ans = meta[iid]['answer_before'].split('Short answer:')[-1].strip()
            x = TF(Image.open(ROOT / f'pip/prelim/data_5000/images/pgd/clean/{iid}.png').convert('RGB'))[None].to(model.device)
            xa = pgd_attack(model, proc, x, q, ans).cpu()
            transforms.ToPILImage()(xa[0]).save(adv_dir / f'{iid}.png')
            with torch.no_grad():
                ac, _, _ = get_att(model, proc, x.cpu(), PROBE)
                aa, _, _ = get_att(model, proc, xa, PROBE)
            np.savez_compressed(fp, clean=ac.cpu().numpy().astype(np.float32), adv=aa.cpu().numpy().astype(np.float32))
            if (n + 1) % 100 == 0:
                print('own train', n + 1, '/', len(train), 'elapsed', round(time.time() - t0, 1), flush=True)
        print('extraction done', round(time.time() - t0, 1), flush=True)

    if args.mode == 'eval_asr':
        # attack success rate of LLaVA's own PGD: generated answer differs from clean answer
        adv_dir = out / 'llava_pgd_adv'
        succ = 0; tot = 0
        for iid in train:
            fp = adv_dir / f'{iid}.png'
            if not fp.exists():
                continue
            q = ann[iid]['question']
            xc = TF(Image.open(ROOT / f'pip/prelim/data_5000/images/pgd/clean/{iid}.png').convert('RGB'))[None].to(model.device)
            xa = TF(Image.open(fp).convert('RGB'))[None].to(model.device)

            def gen(x):
                inp = build_inputs(proc, transforms.ToPILImage()(x[0].clamp(0, 1).cpu()), q)
                with torch.no_grad():
                    o = model.generate(**{k: v.to(model.device) for k, v in inp.items()},
                                      max_new_tokens=8, do_sample=False)
                return proc.batch_decode(o[:, inp['input_ids'].shape[1]:], skip_special_tokens=True)[0].strip()

            c, a = gen(xc), gen(xa)
            tot += 1; succ += int(c != a)
        json.dump({'n': tot, 'asr': round(succ / max(tot, 1), 4)},
                  open(out / 'llava_pgd_asr.json', 'w'), indent=2)
        print('LLaVA own-PGD ASR', succ, '/', tot, flush=True)


if __name__ == '__main__':
    main()
