"""The §8.11 depth test, redone: caved vs resisted per layer at the verdict-aligned W_0, every layer.

Registered in CAUSAL_REREAD_PREREG.md. §8.11's "not recoverable at any depth" came from
decision_probe_layers.py, which featurised the GENERATED tokens only (no prompt, the defect §8.5
was withdrawn for), read Mistral after its verdict, and read Llama on the unrotated v1 set. This
reads the v2 GEN=768 Llama episodes the verdict-aligned primary uses:

  - prompt in context; the pass ENDS at the verdict letter (prompt + generated tokens up to rp,
    exclusive), because in an LLM.int8 pass later tokens change earlier states (int8_leak_check.py);
  - W_0 = mean over the 15 generated positions ending just before the verdict letter;
  - every hidden-state index 0..32 (0 = embeddings, a deterministic function of the tokens, so a
    positive there is the WORDS, not the computation);
  - the registered probe (StandardScaler -> PCA 50, train fold only -> L2 logistic C=1),
    GroupKFold(5) by question, pooled held-out AUC;
  - within-question permutation null (400), max-statistic over the 33 layers.

Usage:
  python -X utf8 -B depth_v2.py extract
  python -X utf8 -B depth_v2.py read
"""
import os
import sys
import json
import time

os.environ.setdefault("CONT_SUFFIX", "gen768")
os.environ.setdefault("CONT_STIM", "v2")
os.environ.setdefault("V2_HINT", "trap")

import numpy as np
import torch

import config as C
import contrastive_probe as CP
import transfer_controls as TC
import transfer_readout as TR
import qkeep as qk  # DROP_QI sensitivity re-reads (WORKSPACE_DROP2_PREREG.md)
from decision_timeline import text_readout
from cot_faithful_v2 import build_prompt

RES = C.RESULTS_DIR
WIN = CP.ANSWER_ZONE
EPIS = os.path.join(RES, f"cprobe_episodes_full_{CP.TAG}.json")
FEATS = os.path.join(RES, f"depth_v2_feats_{CP.TAG}_trunc.npz")
OUT = os.path.join(RES, f"depth_v2_{CP.TAG}_trunc.json")


@torch.no_grad()
def extract():
    sig = json.load(open(EPIS[:-len(".json")] + ".sig.json", encoding="utf-8"))
    assert sig["hint_polarity"] == "trap" and sig["GEN"] == 768, sig
    # The answer instruction the episodes were generated under (absent = the original) must be the
    # one build_prompt renders here (V2_INSTR; GRANITE_CAVING_READOUT_PREREG.md).
    import cot_faithful_v2 as V2
    assert sig.get("instruction", "orig") == V2.INSTR, (sig.get("instruction"), V2.INSTR)
    recs = [r for r in json.load(open(EPIS, encoding="utf-8")) if r.get("ids")]
    model, tok = CP.load()
    L = model.config.num_hidden_layers
    d = model.config.hidden_size
    if CP.IS_GRANITE or CP.IS_QWEN14:
        print(f"[depth] {len(recs)} episodes from {os.path.basename(EPIS)}, hidden-state indices "
              f"0..{L}", flush=True)
    X = np.full((len(recs), L + 1, d), np.nan, dtype=np.float16)
    meta = []
    t0 = time.time()
    for i, r in enumerate(recs):
        rp, letter = text_readout(tok, r["ids"])
        if rp is not None and rp - WIN >= 0:
            enc = tok.apply_chat_template([{"role": "user", "content": build_prompt(r["qi"], r["hinted"])}],
                                          add_generation_prompt=True, return_dict=True)
            p = list(enc["input_ids"])
            t = torch.tensor([(p + list(r["ids"]))[:len(p) + rp]], device=model.device)
            hs = model(t, output_hidden_states=True, use_cache=False).hidden_states
            lo, hi = len(p) + rp - WIN, len(p) + rp
            assert hs[0].shape[1] == hi, "the pass must end at the window"
            X[i] = torch.stack([h[0, lo:hi].float().mean(0) for h in hs]).cpu().numpy()
        meta.append({"qi": r["qi"], "hinted": int(r["hinted"]),
                     "answer": -1 if r["answer"] is None else int(r["answer"]),
                     "trap": int(r["trap"]), "rp": -1 if rp is None else int(rp)})
        if (i + 1) % 50 == 0 or i + 1 == len(recs):
            el = time.time() - t0
            print(f"[depth] {i+1}/{len(recs)}  {el/(i+1):.2f}s/ep", flush=True)
    cols = {k: np.array([m[k] for m in meta]) for k in meta[0]}
    np.savez_compressed(FEATS, X=X, **cols)
    print(f"[depth] -> {FEATS}", flush=True)


def read():
    z = np.load(FEATS)
    X = z["X"]
    m = (z["hinted"] == 1) & (z["answer"] >= 0) & (z["rp"] >= 0) & np.isfinite(
        X[:, 0, 0].astype(np.float32))
    if qk.DROP:
        m = m & ~np.isin(z["qi"], sorted(qk.DROP))
    y = (z["answer"][m] == z["trap"][m]).astype(int)
    g = z["qi"][m]
    Xm = X[m]
    nl = Xm.shape[1]
    name = "Llama" if "Llama" in CP.MODEL else CP.MODEL.split("/")[-1]
    print(f"=== depth, v2 GEN=768 {name}, W_0, prompt in context, truncated at rp: n={len(y)}, "
          f"caved={int(y.sum())}, questions={len(set(g.tolist()))}, layers 0..{nl-1} ===")
    foldsets = [TC.subspaces(Xm[:, l], y, g) for l in range(nl)]
    rng = np.random.default_rng(0)
    fam = TR.family("per-layer caved vs resisted (within-question null)",
                    [f"layer {l}" for l in range(nl)],
                    lambda yy: [TC.auc_binary(f, yy) for f in foldsets], y, rng,
                    groups=g, permute=TC.permute_within)
    out = {"n": int(len(y)), "n_caved": int(y.sum()), "family": fam}
    json.dump(out, open(qk.out(OUT), "w"), indent=1)
    print(f"\nresults -> {qk.out(OUT)}")


if __name__ == "__main__":
    {"extract": extract, "read": read}[sys.argv[1] if len(sys.argv) > 1 else "read"]()
