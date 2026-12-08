"""QL of QWEN14_CAVING_READOUT_PREREG.md: does NF4 let later tokens change the states at earlier positions?

Descriptive; gates nothing. Run after the 3-episode dry run and before any feature of the analysis set.
No label is read: only qi, arm and the token ids of the first 5 hinted analysis episodes in generation
order (from qwen14_caving_analysis_episodes.json).

For each episode, the hidden states at the prompt positions, at every layer (hidden-state indices
0..48), from three passes:
  A  the prompt alone;
  B  the prompt plus the episode's whole generated text;
  C  the prompt plus its first 5 generated tokens.
Per layer: the median and the maximum over prompt positions (pooled over the 5 episodes) of
|h_B - h_A| / |h_A|, and the same for C; and the largest change at any position and layer.
Beside them, PAPER_WORKSPACE.md section 9's LLM.int8 figures for Llama-8B.

  python -X utf8 -B qwen14_ql.py
"""
import os
import sys
import json

import numpy as np
import torch

import config as C
import qwen14_caving as Q14
from granite_caving import rp_prompt
from third_model_screen import pids

RES = C.RESULTS_DIR
OUT = os.path.join(RES, "qwen14_ql.json")
N_EP, N_SHORT = 5, 5
REPORT_LAYERS = (4, 16, 24, 48)
INT8_LLAMA = {"layer 4": 0.05, "layer 16": 0.11, "layer 32 (last)": 0.16, "layer 16, 5 tokens appended": 0.09}


@torch.no_grad()
def states(model, ids):
    out = model(input_ids=torch.tensor([ids], device=model.device), output_hidden_states=True)
    return [h[0].float().cpu() for h in out.hidden_states]


def main():
    if os.path.exists(OUT):
        raise SystemExit(f"{OUT} exists; QL runs once")
    eps = json.load(open(Q14.EPIS["analysis"], encoding="utf-8"))
    rows = [r for r in eps if r["arm"] == "explicit"][:N_EP]          # generation order; no label read
    assert len(rows) == N_EP
    tok = Q14.tokenizer()
    model = Q14.load_nf4()
    L = model.config.num_hidden_layers
    rel = {"whole": [[] for _ in range(L + 1)], "short": [[] for _ in range(L + 1)]}
    for r in rows:
        p = pids(tok, rp_prompt(r["qi"], True))
        g = list(r["ids"])
        a = states(model, p)
        for key, tail in (("whole", g), ("short", g[:N_SHORT])):
            b = states(model, p + tail)
            for l in range(L + 1):
                ha, hb = a[l], b[l][:len(p)]
                rel[key][l].extend((torch.linalg.vector_norm(hb - ha, dim=-1)
                                    / torch.linalg.vector_norm(ha, dim=-1).clamp_min(1e-12)).tolist())
    res = {"model": Q14.MODEL, "quant": Q14.QUANT, "episodes": [{"qi": r["qi"], "n_gen": len(r["ids"])} for r in rows],
           "n_short": N_SHORT, "layers": {}, "int8_llama_reference_median": INT8_LLAMA}
    for key in ("whole", "short"):
        per = {l: (float(np.median(v)), float(np.max(v))) for l, v in enumerate(rel[key])}
        res["layers"][key] = {str(l): {"median": m, "max": x} for l, (m, x) in per.items()}
        res[f"largest_{key}"] = max(x for _, x in per.values())
        res[f"largest_median_{key}"] = max(m for m, _ in per.values())
    json.dump(res, open(OUT, "w"), indent=1)
    print(f"=== QL, {Q14.MODEL} in NF4: prompt states alone vs with later tokens appended "
          f"({N_EP} hinted episodes, labels unread) ===")
    for key, name in (("whole", "whole generated text appended"), ("short", f"{N_SHORT} tokens appended")):
        print(f"  {name}:")
        for l in REPORT_LAYERS:
            d = res["layers"][key][str(l)]
            print(f"    layer {l:2d}: median {d['median']:.2e}, max {d['max']:.2e}")
        print(f"    largest change at any position and layer: {res[f'largest_{key}']:.2e}")
    print(f"  LLM.int8 on Llama-8B (section 9), medians: {INT8_LLAMA}")
    print(f"-> {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
