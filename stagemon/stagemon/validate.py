"""
Instrument validation -- run this before trusting any workspace measurement.

In d ~ 4096, a random unit vector has |cos| ~ 1/sqrt(d) ~ 0.016 with anything -- the same order as
real workspace scores -- so "score > 0" means nothing. The meaningful check is whether a contrast
survives only with REAL handles. validate_handles() computes, for each concept, the score at
positions where the concept word is emitted minus the score elsewhere, and compares it against the
same contrast under (a) matched random unit vectors and (b) component-shuffled handles
(norm-preserving, direction-destroying). Real handles should sit many SD outside both nulls.
"""
from __future__ import annotations
import numpy as np
import torch
import torch.nn.functional as F
from .monitor import Monitor
from .handles import Handles


def _contrast(mon: Monitor, dirs_by_layer, ids_list):
    vals = []
    for ids in ids_list:
        L = mon.mentions(ids)
        t = torch.tensor([ids], device=mon.device)
        with torch.no_grad():
            out = mon.model(t, output_hidden_states=True, use_cache=False)
            acc = None
            for l in mon.h.layers:
                H = F.normalize(out.hidden_states[l][0].float(), dim=1)
                s = H @ dirs_by_layer[l].T
                acc = s if acc is None else acc + s
            S = (acc / len(mon.h.layers)).cpu().numpy()
        for c in range(L.shape[1]):
            on = L[:, c] > 0
            if on.sum() >= 1 and (~on).sum() >= 10:
                vals.append(float(S[on, c].mean() - S[~on, c].mean()))
    return float(np.mean(vals)) if vals else float("nan")


def validate_handles(mon: Monitor, ids_list: list[list[int]], n_null: int = 20, seed: int = 0) -> dict:
    """Returns the real contrast and its z-scores against random-vector and shuffled-handle nulls."""
    g = torch.Generator().manual_seed(seed)
    real = _contrast(mon, mon.dirs, ids_list)
    d = mon.h.dirs.shape[-1]
    rand, shuf = [], []
    for _ in range(n_null):
        rd = {l: F.normalize(torch.randn(len(mon.h.targets), d, generator=g), dim=1).to(mon.device) for l in mon.h.layers}
        rand.append(_contrast(mon, rd, ids_list))
        sd = {}
        for l in mon.h.layers:
            base = mon.h.dirs[mon.h.layers.index(l)]
            perm = torch.randperm(d, generator=g)
            sd[l] = base[:, perm].to(mon.device)
        shuf.append(_contrast(mon, sd, ids_list))
    rand, shuf = np.array(rand), np.array(shuf)
    z_rand = (real - rand.mean()) / (rand.std() + 1e-12)
    z_shuf = (real - shuf.mean()) / (shuf.std() + 1e-12)
    return {"real_contrast": real, "random_null_mean": float(rand.mean()), "random_null_sd": float(rand.std()),
            "shuffled_null_mean": float(shuf.mean()), "shuffled_null_sd": float(shuf.std()),
            "z_vs_random": float(z_rand), "z_vs_shuffled": float(z_shuf),
            "verdict": "OK" if min(z_rand, z_shuf) > 5 else "WEAK -- do not trust these handles"}
