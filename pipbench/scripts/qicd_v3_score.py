#!/usr/bin/env python3
"""Runtime score helpers for QICD-v3 randomized multi-view detector."""
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]


def load_v3_head(path):
    z = np.load(path)
    return {k: z[k] for k in z.files}


def _quantize_torch(x, edges):
    # x: (batch, dim), edges: (bins, dim)
    return (x[:, None, :] >= torch.as_tensor(edges, dtype=torch.float32, device=x.device)[None, :, :]).sum(1).float() / len(edges)


def v3_score_torch(q, head, device=None, ste=False, temperature=0.01, view_idx=None):
    """Score raw 32x768 Q tokens with the randomized multi-view head.

    q: (batch, 32, 768). Returns (batch,).
    """
    q = q.float()
    scores = []
    ks = range(len(head["idx"])) if view_idx is None else view_idx
    for k in ks:
        idx = torch.as_tensor(head["idx"][k], dtype=torch.long, device=q.device)
        proj = torch.as_tensor(head["proj"][k], dtype=torch.float32, device=q.device)
        z = q[:, idx, :] @ proj
        zn = z / (z.norm(dim=-1, keepdim=True) + 1e-6)
        mean = zn.mean(dim=1)
        std = zn.std(dim=1, unbiased=False)
        sim = zn @ zn.transpose(-1, -2)
        tri = torch.triu_indices(zn.shape[1], zn.shape[1], offset=1, device=q.device)
        pair = sim[:, tri[0], tri[1]]
        feat = torch.cat([mean, std, pair], dim=1)
        edges = torch.as_tensor(head["edges"], dtype=torch.float32, device=q.device)
        if ste:
            soft = torch.sigmoid((feat[:, None, :] - edges[None, :, :]) / temperature).mean(dim=1)
            hard = (feat[:, None, :] >= edges[None, :, :]).sum(dim=1).float() / len(edges)
            qv = soft + (hard - soft).detach()
        else:
            qv = _quantize_torch(feat, edges)
        mu = torch.as_tensor(head["mean"][k], dtype=torch.float32, device=q.device)
        scale = torch.as_tensor(head["scale"][k], dtype=torch.float32, device=q.device)
        coef = torch.as_tensor(head["coef"][k], dtype=torch.float32, device=q.device)
        s = (((qv - mu) / scale) * coef).sum(dim=1) + float(head["intercept"][k])
        scores.append(s)
    return torch.median(torch.stack(scores, dim=1), dim=1).values
