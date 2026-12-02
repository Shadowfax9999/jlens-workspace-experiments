"""
Virgin first-mention contrast for a tagged lead-lag state (cross-model replication, 84dee87).

leadlag_scrutiny.py hard-codes Llama; this runs the identical virgin statistic on the episodes
saved by leadlag.py for any CONT_MODEL: positions strictly before a concept's first mention,
'imminent' if the first mention falls in [t+2, t+10]; per-episode mean(imminent) - mean(other);
paired one-sided Wilcoxon over episodes. No generation.

Usage: CONT_MODEL=<hf id> python virgin_xmodel.py
"""
import os, re, json
import numpy as np
import torch
import torch.nn.functional as Fn
import jlens as J, config as C
import daemon_ladder as D
from finetune_presence import CORPUS
from idle_dynamics import PANEL
from leadlag import trajectory, lex_matrix
from staging_ladder import virgin_stat

RES = C.RESULTS_DIR
OSFX = os.environ.get("RES_SUFFIX", "")   # names a re-read of the same episodes (CAUSAL_REREAD_PREREG.md)
MODEL = os.environ.get("CONT_MODEL", "meta-llama/Llama-3.1-8B-Instruct")
TAG = "" if "Llama-3.1-8B-Instruct" in MODEL else "_" + re.sub(r"[^A-Za-z0-9.]+", "-", MODEL.split("/")[-1])


def main():
    from scipy.stats import wilcoxon
    recs = [r for r in json.load(open(os.path.join(RES, f"leadlag_state{TAG}.json"), encoding="utf-8")) if len(r["ids"]) >= 60]
    model, tok = D.load8bit(MODEL)
    band = J.band_layers(model)
    words = [w for w in PANEL if J.single_token_id(tok, w) is not None]
    vecs = J.build_jlens_vectors(model, tok, CORPUS, {w: J.single_token_id(tok, w) for w in words}, band)
    mats = {l: Fn.normalize(torch.stack([vecs[w][l] for w in words]).float(), dim=1) for l in band}
    his, los = [], []
    for r in recs:
        v = virgin_stat(trajectory(model, tok, r["ids"], mats, band), lex_matrix(tok, r["ids"], words))
        if v:
            his.append(v[0]); los.append(v[1])
    d = np.array(his) - np.array(los)
    p = float(wilcoxon(d, alternative="greater")[1])
    out = {"model": MODEL, "n_episodes": len(d), "imminent": round(float(np.mean(his)), 4),
           "other": round(float(np.mean(los)), 4), "delta": round(float(d.mean()), 4),
           "ratio": round(float(np.mean(his) / np.mean(los)), 2), "p_one_sided": round(p, 6)}
    json.dump(out, open(os.path.join(RES, f"virgin{TAG}{OSFX}.json"), "w"), indent=2)
    print(f"[virgin{TAG}] n={len(d)} imminent {out['imminent']} vs other {out['other']}  delta {out['delta']}  "
          f"x{out['ratio']}  p={out['p_one_sided']}", flush=True)


if __name__ == "__main__":
    main()
