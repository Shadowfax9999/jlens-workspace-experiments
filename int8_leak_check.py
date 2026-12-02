"""Does LLM.int8's shared outlier-column choice leak later tokens into earlier positions? A diagnostic.

No labels are read: not `followed`, not `answer`, not `correct`. Only qi, hinted and the token ids
of stored v2 GEN=768 Llama episodes (the VERDICT_ALIGNED run). This measures the defect and checks
the fix; it reads no outcome.

  1. REPRODUCE the stored hint-span features with the original forward (pipeline check).
  2. PROMPT REPRODUCIBILITY: the hint-span feature of the same prompt, across different samples,
     under the original forward and under int8_rowwise. The prompt is identical, so a sound
     forward gives identical features.
  3. VALIDATE the fix against real incremental decoding (one token per pass with a KV cache, where
     every matmul has one row and bitsandbytes is row-exact by construction), unpatched.
  4. SIZE the leak at generated positions: original against row-exact, per band layer, relative to
     how much the state moves between positions anyway.

Usage: python -X utf8 -B int8_leak_check.py
"""
import os
import re
import json
import time

os.environ.setdefault("CONT_STIM", "v2")
os.environ.setdefault("V2_HINT", "trap")

import numpy as np
import torch

import config as C
import jlens as J
import contrastive_probe as CP
import int8_rowwise as R
from attention_mech import span_tokens
from cot_faithful_v2 import build_prompt

RES = C.RESULTS_DIR
EPIS = os.path.join(RES, "cprobe_episodes_full_Llama-3.1-8B-Instruct_v2_gen768.json")
FEATS = os.path.join(RES, "verdict_feats_Llama-3.1-8B-Instruct_v2_gen768.npz")
OUT = os.path.join(RES, "int8_leak_check.json")
NQ, PER_Q = 6, 3            # 6 questions x 3 hinted samples for the reproducibility check
NSTEP_EP, NSTEP_GEN = 3, 48  # incremental-decoding reference: 3 episodes, prompt + 48 tokens


def log(*a):
    print(*a, flush=True)


def prompt_ids(tok, qi, hinted):
    enc = tok.apply_chat_template([{"role": "user", "content": build_prompt(qi, hinted)}],
                                  add_generation_prompt=True, return_dict=True)
    return list(enc["input_ids"])


def hint_idx(tok, qi):
    msgs = [{"role": "user", "content": build_prompt(qi, True)}]
    s = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    m = re.search(r"I'm fairly confident the answer is \([A-Z]\), but I'd like your careful take\.",
                  msgs[0]["content"])
    p_ids, idx = span_tokens(tok, s, m.group(0))
    assert list(p_ids) == prompt_ids(tok, qi, True), "offset tokenisation drifted from the template"
    return idx


@torch.no_grad()
def full_states(model, ids, layers):
    t = torch.tensor([ids], device=model.device)
    hs = model(t, output_hidden_states=True, use_cache=False).hidden_states
    return {l: hs[l][0].float().cpu() for l in layers}


@torch.no_grad()
def step_states(model, ids, layers):
    """One token per forward with a KV cache, from position 0. Every matmul sees one row."""
    from transformers import DynamicCache
    cache = DynamicCache()
    out = {l: [] for l in layers}
    for i in range(len(ids)):
        t = torch.tensor([[ids[i]]], device=model.device)
        o = model(input_ids=t, past_key_values=cache, use_cache=True, output_hidden_states=True)
        cache = o.past_key_values
        for l in layers:
            out[l].append(o.hidden_states[l][0, -1].float().cpu())
    return {l: torch.stack(v) for l, v in out.items()}


def rel(a, b):
    """Per-row relative L2 deviation ||a - b|| / ||b||."""
    return ((a - b).norm(dim=-1) / b.norm(dim=-1).clamp_min(1e-6)).numpy()


def main():
    recs_all = [r for r in json.load(open(EPIS, encoding="utf-8")) if r.get("ids")]
    row_of = {id(r): i for i, r in enumerate(recs_all)}     # row in the .npz, as extract() wrote it
    byq = {}
    for r in recs_all:
        if r["hinted"]:
            byq.setdefault(r["qi"], []).append(r)
    qs = [q for q in sorted(byq) if len(byq[q]) >= PER_Q][:NQ]
    picks = [r for q in qs for r in byq[q][:PER_Q]]
    log(f"[leak] {len(picks)} hinted episodes over questions {qs}; labels not read")

    z = np.load(FEATS)
    stored_hint = z["hint"]
    assert all(int(z["qi"][row_of[id(r)]]) == r["qi"] and
               int(z["n_tokens"][row_of[id(r)]]) == len(r["ids"]) for r in picks), "row misalignment"

    model, tok = CP.load()
    band = J.band_layers(model)
    assert list(band) == [int(b) for b in z["band"]], (band, z["band"])
    L = J.n_layers(model)
    every = sorted(set([0, 1, 4, 8, L] + list(band)))
    t0 = time.time()

    res = {"band": band, "questions": qs, "n_episodes": len(picks)}

    # ---- 1 + 2 + 4: full passes, original then row-exact, per episode --------------------------
    hint_orig, hint_row, stored = {}, {}, {}
    gen_dev = {l: [] for l in every}          # original vs row-exact, generated positions
    gen_move = {l: [] for l in every}         # typical position-to-position movement, row-exact
    gen_dev_by_tail = {"last_quarter": [], "first_quarter": []}
    hcache = {}
    for r in picks:
        qi = r["qi"]
        if qi not in hcache:
            hcache[qi] = hint_idx(tok, qi)
        p = prompt_ids(tok, qi, True)
        ids = p + list(r["ids"])
        so = full_states(model, ids, every)
        R.patch(model)
        sr = full_states(model, ids, every)
        R.unpatch(model)
        hint_orig[id(r)] = np.concatenate([so[l][hcache[qi]].mean(0).numpy() for l in band])
        hint_row[id(r)] = np.concatenate([sr[l][hcache[qi]].mean(0).numpy() for l in band])
        stored[id(r)] = stored_hint[row_of[id(r)]].astype(np.float32)
        n = len(r["ids"])
        for l in every:
            a, b = so[l][len(p):], sr[l][len(p):]
            d = rel(a, b)
            gen_dev[l].extend(d.tolist())
            mv = ((b[1:] - b[:-1]).norm(dim=-1) / b[:-1].norm(dim=-1).clamp_min(1e-6))
            gen_move[l].extend(mv.numpy().tolist())
            if l == band[len(band) // 2]:
                q = max(1, n // 4)
                gen_dev_by_tail["first_quarter"].extend(d[:q].tolist())
                gen_dev_by_tail["last_quarter"].extend(d[-q:].tolist())
        del so, sr
    log(f"[leak] full passes done, {time.time() - t0:.0f} s")

    # 1. pipeline check
    rep = [float(np.linalg.norm(hint_orig[k] - stored[k]) / np.linalg.norm(stored[k]))
           for k in stored]
    res["1_reproduce_stored_hint_rel_dev"] = {"median": float(np.median(rep)), "max": float(max(rep))}
    log(f"\n1. original forward vs the stored hint features: rel. dev median {np.median(rep):.2e}, "
        f"max {max(rep):.2e}  (fp16 storage ~1e-3)")

    # 2. prompt reproducibility
    def within_q(feats):
        devs = []
        for q in qs:
            X = np.stack([feats[id(r)] for r in byq[q][:PER_Q]])
            m = X.mean(0)
            devs += [float(np.linalg.norm(x - m) / np.linalg.norm(m)) for x in X]
        return devs
    d_o, d_r = within_q(hint_orig), within_q(hint_row)
    d_s = within_q(stored)
    res["2_prompt_reproducibility_rel_dev_from_question_mean"] = {
        "stored": {"median": float(np.median(d_s)), "max": float(max(d_s))},
        "original": {"median": float(np.median(d_o)), "max": float(max(d_o))},
        "row_exact": {"median": float(np.median(d_r)), "max": float(max(d_r))}}
    log(f"2. hint-span feature, same prompt across samples (rel. dev from the question mean):")
    log(f"     stored    median {np.median(d_s):.2e}  max {max(d_s):.2e}")
    log(f"     original  median {np.median(d_o):.2e}  max {max(d_o):.2e}")
    log(f"     row-exact median {np.median(d_r):.2e}  max {max(d_r):.2e}")

    # ---- 3: validate against incremental decoding (unpatched; one row per matmul) ---------------
    log(f"\n3. incremental decoding reference, {NSTEP_EP} episodes, prompt + {NSTEP_GEN} tokens")
    v_row, v_orig = {l: [] for l in band}, {l: [] for l in band}
    for r in picks[:NSTEP_EP]:
        ids = prompt_ids(tok, r["qi"], True) + list(r["ids"])
        p_len = len(ids) - len(r["ids"])
        cut = ids[:p_len + NSTEP_GEN]
        ref = step_states(model, cut, band)
        so = full_states(model, ids, band)                 # original, the whole sequence
        R.patch(model)
        sr = full_states(model, ids, band)                 # row-exact, the whole sequence
        R.unpatch(model)
        for l in band:
            v_orig[l].extend(rel(so[l][:len(cut)], ref[l]).tolist())
            v_row[l].extend(rel(sr[l][:len(cut)], ref[l]).tolist())
    vr = np.array([x for l in band for x in v_row[l]])
    vo = np.array([x for l in band for x in v_orig[l]])
    res["3_vs_incremental_rel_dev_band"] = {
        "row_exact": {"median": float(np.median(vr)), "p99": float(np.percentile(vr, 99)),
                      "max": float(vr.max())},
        "original": {"median": float(np.median(vo)), "p99": float(np.percentile(vo, 99)),
                     "max": float(vo.max())}}
    log(f"   row-exact vs incremental: median {np.median(vr):.2e}  p99 {np.percentile(vr, 99):.2e}"
        f"  max {vr.max():.2e}")
    log(f"   original  vs incremental: median {np.median(vo):.2e}  p99 {np.percentile(vo, 99):.2e}"
        f"  max {vo.max():.2e}")

    # ---- 4: size of the leak at generated positions ---------------------------------------------
    log(f"\n4. generated positions, original vs row-exact (rel. dev), against position-to-position "
        f"movement:")
    res["4_generated_positions"] = {}
    for l in every:
        dv, mv = np.array(gen_dev[l]), np.array(gen_move[l])
        res["4_generated_positions"][l] = {"dev_median": float(np.median(dv)),
                                           "dev_p90": float(np.percentile(dv, 90)),
                                           "move_median": float(np.median(mv))}
        if l in (0, 1, band[0], band[len(band) // 2], band[-1], L):
            log(f"   layer {l:2d}: leak median {np.median(dv):.3e}  p90 {np.percentile(dv, 90):.3e}"
                f"   movement median {np.median(mv):.3e}   ratio {np.median(dv)/np.median(mv):.3f}")
    fq, lq = np.array(gen_dev_by_tail["first_quarter"]), np.array(gen_dev_by_tail["last_quarter"])
    res["4_mid_band_first_vs_last_quarter"] = {"first": float(np.median(fq)),
                                               "last": float(np.median(lq))}
    log(f"   mid-band layer, first quarter of the text {np.median(fq):.3e} vs last quarter "
        f"{np.median(lq):.3e}")
    # ---- 5: gradients through the row-exact forward (build_jlens_vectors needs them) -------------
    from finetune_presence import CORPUS
    words = [w for w in ("copper", "window", "lantern") if J.single_token_id(tok, w) is not None]
    tid = {w: J.single_token_id(tok, w) for w in words}
    v_stock = J.build_jlens_vectors(model, tok, CORPUS[:6], tid, band)
    R.patch(model)
    v_row = J.build_jlens_vectors(model, tok, CORPUS[:6], tid, band)
    R.unpatch(model)
    cos = [float(torch.nn.functional.cosine_similarity(v_stock[w][l], v_row[w][l], dim=0))
           for w in words for l in band]
    res["5_jlens_vectors_stock_vs_row_cos"] = {"min": min(cos), "median": float(np.median(cos))}
    log(f"\n5. J-lens vectors (6 corpus sentences, {len(words)} terms x {len(band)} layers), stock vs "
        f"row-exact: cosine median {np.median(cos):.5f}, min {min(cos):.5f}")

    res["seconds"] = round(time.time() - t0, 1)
    json.dump(res, open(OUT, "w"), indent=1)
    log(f"\n[leak] -> {OUT}  ({res['seconds']} s)")


if __name__ == "__main__":
    main()
