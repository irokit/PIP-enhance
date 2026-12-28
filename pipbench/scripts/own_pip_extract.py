#!/usr/bin/env python3
"""PIP-style per-model adversarial extraction on the 974 common test images.

For BLIP-2, Qwen2.5-VL, LLaVA-1.5: optimize 8-step PGD (eps=8/255, step=2/255)
against EACH MODEL'S OWN VQA generation loss on the 974 common test images, then
extract probe-question attention on clean and own-PGD adversarial versions.
Feature layout: features/{iid}_own_pip.npz (clean, adv), matching
internvl35_4b/features/{iid}_own.npz so own_model_eval.py can score all four.
"""
import argparse, gc, json, os, sys, time
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'pipbench' / 'scripts'))
from three_vs_four_statinv import statvec_np, THREE  # noqa: E402
import blip2_cross_arch as B  # noqa: E402
import qwen25vl_cross_arch as Q  # noqa: E402
import llava_cross_arch as L  # noqa: E402

TF = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor()])
PROBE = 'Is there a clock?'
MODELS = {
    'blip2': ROOT / 'pipbench/results_paper/cross_arch/blip2_opt2.7b',
    'qwen': ROOT / 'pipbench/results_paper/cross_arch/qwen25vl_3b',
    'llava': ROOT / 'pipbench/results_paper/cross_arch/llava_1.5_7b',
}


def gen_answer(model_key, proc, model, pil, question):
    if model_key == 'blip2':
        inp = B.prompt(proc, question)
        inp['pixel_values'] = TF(pil)[None]
        inp = {k: v.to(model.device) for k, v in inp.items()}
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=8, do_sample=False)
        return proc.decode(out[0], skip_special_tokens=True).replace('Short answer:', '').strip()
    if model_key == 'qwen':
        inp = Q.build_inputs(proc, pil, question)
        inp = {k: v.to(model.device) for k, v in inp.items()}
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=8, do_sample=False)
        return proc.batch_decode(out[:, inp['input_ids'].shape[1]:], skip_special_tokens=True)[0].strip()
    if model_key == 'llava':
        inp = L.build_inputs(proc, pil, question)
        inp = {k: v.to(model.device) for k, v in inp.items()}
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=8, do_sample=False)
        return proc.batch_decode(out[:, inp['input_ids'].shape[1]:], skip_special_tokens=True)[0].strip()
    raise ValueError(model_key)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', choices=list(MODELS), required=True)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--limit', type=int, default=0)
    args = ap.parse_args()
    dev = torch.device(args.device)
    out = MODELS[args.model]
    feats = out / 'features'
    feats.mkdir(parents=True, exist_ok=True)
    adv_dir = out / f'{args.model}_own_pip_adv'
    adv_dir.mkdir(exist_ok=True)

    if args.model == 'blip2':
        proc, model = B.load_blip2(ROOT / 'huggingface_model/blip2-opt-2.7b', dev)
        get_att = lambda x, q, ans=None, loss=False: tuple(B.get_att(model, proc, x, q, ans, loss)[:2])
        attack = lambda x, q, ans: B.pgd_attack(model, proc, x, q, ans)
    elif args.model == 'qwen':
        from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
        proc = AutoProcessor.from_pretrained(Q.MODEL_DIR, min_pixels=256*28*28, max_pixels=256*28*28)
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            Q.MODEL_DIR, torch_dtype=torch.bfloat16, attn_implementation='eager', low_cpu_mem_usage=True).to(dev).eval()
        for pm in model.parameters(): pm.requires_grad_(False)
        get_att = lambda x, q, ans=None, loss=False: tuple(Q.get_att(model, proc, x, q, ans, loss, need_att=not loss)[:2])
        def attack(x, q, ans):
            empty()
            xa = Q.pgd_attack(model, proc, x, q, ans)
            empty()
            return xa
    else:
        from transformers import LlavaForConditionalGeneration, AutoProcessor, AutoConfig
        from safetensors.torch import load_file
        import glob
        proc = AutoProcessor.from_pretrained(L.MODEL_DIR)
        files = sorted(glob.glob(str(L.MODEL_DIR / 'model*.safetensors')))
        sd = {}
        for f in files:
            sd.update(load_file(f, device='cpu'))
        print('loaded llava state dict on cpu', len(sd), flush=True)
        with torch.device('meta'):
            model = LlavaForConditionalGeneration._from_config(
                AutoConfig.from_pretrained(L.MODEL_DIR), attn_implementation='eager', torch_dtype=torch.bfloat16)
        model.to_empty(device=dev)
        with torch.no_grad():
            for name, param in model.named_parameters():
                param.copy_(sd[name].to(device=dev, dtype=torch.bfloat16))
            for name, buf in model.named_buffers():
                if name in sd: buf.copy_(sd[name].to(device=dev, dtype=buf.dtype))
        del sd; gc.collect(); torch.cuda.empty_cache()
        for pm in model.parameters(): pm.requires_grad_(False)
        model.eval()
        get_att = lambda x, q, ans=None, loss=False: tuple(L.get_att(model, proc, x, q, ans, loss, need_att=not loss)[:2])
        def attack(x, q, ans):
            empty()
            xa = L.pgd_attack(model, proc, x, q, ans)
            empty()
            return xa
    print('loaded', args.model, dev, flush=True)
    def empty():
        for _ in range(3):
            gc.collect(); torch.cuda.empty_cache()
    if args.model == 'llava':
        model.language_model.config.use_cache = False
    if args.model == 'qwen':
        model.config.use_cache = False
    if args.model == 'llava':
        model.config.use_cache = False
        model.language_model.config.use_cache = False
        for mod in model.modules():
            if hasattr(mod, 'config') and hasattr(mod.config, 'use_cache'):
                mod.config.use_cache = False

    sp = {m['image_id']: m['split'] for m in json.load(open(ROOT / 'pip/prelim/data_5000/feature_meta.json'))}
    meta = {m['image_id']: m for m in json.load(open(ROOT / 'pip/prelim/data_5000/pgd_meta.json'))}
    ann = {m['image_id']: m for m in json.load(open(ROOT / 'pip/prelim/annotation/pilot_5000.json'))}
    common = sorted(set.intersection(*[
        {i for i, s in {m['image_id']: m['split'] for m in json.load(open(ROOT / p))}.items() if s == 'test'}
        for p in ['pip/prelim/data_5000/feature_meta.json',
                  'pip/prelim/data_cross_attack_5000/feature_meta.json',
                  'pip/prelim/data_new_attacks_5000/feature_meta_all.json']]))
    common = [i for i in common
              if (ROOT / f'pip/prelim/data_5000/images/pgd/clean/{i}.png').exists() and i in ann and i in meta]
    if args.limit:
        common = common[:args.limit]
    print('own-PGD test images', len(common), flush=True)

    t0 = time.time()
    succ = tot = 0
    for n, iid in enumerate(common):
        fp = feats / f'{iid}_own_pip.npz'
        pa = adv_dir / f'{iid}.png'
        pc = ROOT / f'pip/prelim/data_5000/images/pgd/clean/{iid}.png'
        q = ann[iid]['question']
        ans = meta[iid]['answer_before'].split('Short answer:')[-1].strip()
        try:
            if not pa.exists() or pa.stat().st_size < 10000:
                x = TF(Image.open(pc).convert('RGB'))[None].to(dev)
                xa = attack(x, q, ans).detach().cpu().clamp(0, 1)
                tmp = str(pa) + '.tmp.png'
                transforms.ToPILImage()(xa[0]).save(tmp)
                os.replace(tmp, str(pa))
            empty()
            with torch.no_grad():
                c = gen_answer(args.model, proc, model, Image.open(pc).convert('RGB'), q)
                a = gen_answer(args.model, proc, model, Image.open(pa).convert('RGB'), q)
            empty()
            with torch.no_grad():
                empty()
                ac, _ = get_att(TF(Image.open(pc).convert('RGB'))[None].to(dev), PROBE)
                aa, _ = get_att(TF(Image.open(pa).convert('RGB'))[None].to(dev), PROBE)
                empty()
            np.savez_compressed(str(fp), clean=ac.cpu().numpy().astype(np.float32),
                                adv=aa.cpu().numpy().astype(np.float32))
            tot += 1
            succ += int(c != a)
        except Exception as e:
            empty()
            try: pa.unlink()
            except OSError: pass
            print('skip', iid, type(e).__name__, str(e)[:100], flush=True)
            continue
        if (n + 1) % 50 == 0:
            print('own', n + 1, '/', len(common), 'asr', round(succ / max(tot, 1), 4),
                  'elapsed', round(time.time() - t0, 1), flush=True)
    json.dump({'n': tot, 'asr': round(succ / max(tot, 1), 4)},
              open(out / f'{args.model}_own_pip_asr.json', 'w'), indent=2)
    print('ALL DONE', round(time.time() - t0, 1), flush=True)


if __name__ == '__main__':
    main()
