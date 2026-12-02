"""Scrutiny of the lead-lag positive: widen history control; virgin (pre-first-mention) test."""
import json, random, statistics
import numpy as np
import torch, torch.nn.functional as Fn
import jlens as J, config as C
import daemon_ladder as D
from finetune_presence import CORPUS
from idle_dynamics import PANEL
from content_flow import partial_spearman
from leadlag import lex_matrix, LEAD

RES = C.RESULTS_DIR
model, tok = D.load8bit("meta-llama/Llama-3.1-8B-Instruct")
band = J.band_layers(model)
words = [w for w in PANEL if J.single_token_id(tok, w) is not None]
vecs = J.build_jlens_vectors(model, tok, CORPUS, {w: J.single_token_id(tok, w) for w in words}, band)
mats = {l: Fn.normalize(torch.stack([vecs[w][l] for w in words]).float(), dim=1) for l in band}

@torch.no_grad()
def traj(ids):
    t = torch.tensor([ids], device=model.device)
    hs = model(t, output_hidden_states=True, use_cache=False).hidden_states
    acc = None
    for l in band:
        H = Fn.normalize(hs[l][0].float(), dim=1)
        cos = H @ mats[l].to(H.device).T
        acc = cos if acc is None else acc + cos
    return (acc/len(band)).cpu().numpy()

recs = json.load(open(RES + "/leadlag_state.json"))
res = {"lag30": [], "lagfull": [], "virgin_hi": [], "virgin_lo": []}
for ei, r in enumerate(recs):
    ids = r["ids"]
    if len(ids) < 60: continue
    W = traj(ids); L = lex_matrix(tok, ids, words); T = L.shape[0]
    occ = [c for c in range(L.shape[1]) if L[:, c].sum() >= 1]
    # widened-history partials
    for tag, lag in (("lag30", 30), ("lagfull", None)):
        Wv, Fv, Pv = [], [], []
        for c in occ:
            col = L[:, c]
            lo = lag if lag else 1
            for t in range(lo, T - LEAD[1]):
                Wv.append(W[t, c])
                Fv.append(int(col[t+LEAD[0]:t+LEAD[1]+1].max()))
                Pv.append(int(col[(t-lag if lag else 0):t+1].max()))
        Wv, Fv, Pv = np.array(Wv), np.array(Fv), np.array(Pv)
        if len(Wv) >= 30 and 0 < Fv.sum() < len(Fv):
            rho, _ = partial_spearman(Wv, Fv, Pv)
            res[tag].append(float(rho))
    # virgin: positions strictly before first occurrence; F = first occ in [t+2, t+10]
    hi, lov = [], []
    for c in occ:
        col = L[:, c]; first = int(np.argmax(col))
        if first < 12: continue
        for t in range(1, first - 1):
            (hi if col[t+LEAD[0]:t+LEAD[1]+1].max() else lov).append(W[t, c])
    if len(hi) >= 5 and len(lov) >= 20:
        res["virgin_hi"].append(float(np.mean(hi))); res["virgin_lo"].append(float(np.mean(lov)))
    if (ei+1) % 10 == 0: print(f"[{ei+1}/{len(recs)}]", flush=True)

from scipy.stats import wilcoxon
print("\n===== SCRUTINY =====", flush=True)
for tag in ("lag30", "lagfull"):
    v = res[tag]
    p = float(wilcoxon(v, alternative="greater")[1])
    print(f"  partial lead, history={tag}: mean {statistics.mean(v):+.4f}  (n={len(v)}, p={p:.5f})", flush=True)
d = [a-b for a, b in zip(res["virgin_hi"], res["virgin_lo"])]
p = float(wilcoxon(d, alternative="greater")[1]) if len(d) >= 10 else float("nan")
print(f"  VIRGIN (pre-first-mention): W before imminent first mention {statistics.mean(res['virgin_hi']):+.5f}"
      f" vs other virgin positions {statistics.mean(res['virgin_lo']):+.5f}", flush=True)
print(f"    paired delta {statistics.mean(d):+.5f}  (n={len(d)} episodes, p={p:.5f})", flush=True)
json.dump(res, open(RES + "/leadlag_scrutiny.json", "w"))
