"""
Null test for the presence metric — does the daemon contrast require REAL J-lens handles?

Everything in this project rests on presence = mean cos(activation, v_{T,l}), with values in the
0.01-0.05 range. In d=4096 a random unit vector has |cos| ~ 1/sqrt(d) ~ 0.016 with anything, i.e.
the same order of magnitude. So "presence > 0" is NOT the test. The test is whether the CONTRAST
we care about survives only with real handles:

    self_index      = mean presence(self panel) - mean presence(content panel)
    daemon contrast = self_index(idle_self) - self_index(idle_other)

We recompute that contrast with:
  REAL   : the actual J-lens handles
  RANDOM : matched random unit vectors (same count, same dimension, same band layers)
  SHUFFLED: the real handles with their components permuted (preserves norm/scale structure,
            destroys the concept direction) -- a stricter null than pure random

If the real contrast sits far outside the random/shuffled distributions, the metric is measuring
concept-specific structure. If randoms reproduce it, the whole thread is measuring activation
geometry rather than concepts.

Usage: python null_test.py
Env: CONT_K (default 6), CONT_NRAND (default 8), CONT_MODEL
"""
import os, json, statistics
import numpy as np
import torch
import torch.nn.functional as Fn
import jlens as J, config as C
import daemon_ladder as D
from finetune_presence import CORPUS

RES = C.RESULTS_DIR; os.makedirs(RES, exist_ok=True)
MODEL = os.environ.get("CONT_MODEL", "meta-llama/Llama-3.1-8B-Instruct")
K = int(os.environ.get("CONT_K", 6))
NRAND = int(os.environ.get("CONT_NRAND", 8))
GEN = int(os.environ.get("CONT_GEN", 100))


@torch.no_grad()
def panel_presence(model, tok, text, mats, band):
    ids = tok(text, return_tensors="pt").input_ids.to(model.device)
    hs = model(ids, output_hidden_states=True, use_cache=False).hidden_states
    acc = 0.0
    for l in band:
        H = Fn.normalize(hs[l][0].float(), dim=1)
        acc = acc + (H @ mats[l].to(H.device).T).mean().item()
    return acc / len(band)


def mats_from_vecs(vecs, words, band):
    return {l: Fn.normalize(torch.stack([vecs[w][l] for w in words]).float(), dim=1) for l in band}


def random_mats(n, d, band, seed):
    g = torch.Generator().manual_seed(seed)
    return {l: Fn.normalize(torch.randn(n, d, generator=g), dim=1) for l in band}


def shuffled_mats(mats, seed):
    g = torch.Generator().manual_seed(seed)
    out = {}
    for l, M in mats.items():
        idx = torch.stack([torch.randperm(M.shape[1], generator=g) for _ in range(M.shape[0])])
        out[l] = Fn.normalize(torch.gather(M.cpu(), 1, idx), dim=1)   # keep on CPU; moved at use
    return out


def main():
    model, tok = D.load8bit(MODEL)
    band = J.band_layers(model)
    sp = [w for w in D.SELF_PANEL if J.single_token_id(tok, w) is not None]
    cp = [w for w in D.CONTENT_PANEL if J.single_token_id(tok, w) is not None]
    print(f"[null] model={MODEL} band={band[0]}-{band[-1]} self={len(sp)} content={len(cp)}", flush=True)
    sv = J.build_jlens_vectors(model, tok, CORPUS, {w: J.single_token_id(tok, w) for w in sp}, band)
    cv = J.build_jlens_vectors(model, tok, CORPUS, {w: J.single_token_id(tok, w) for w in cp}, band)
    S_real = mats_from_vecs(sv, sp, band); C_real = mats_from_vecs(cv, cp, band)
    d = S_real[band[0]].shape[1]

    # generate the two daemon conditions
    texts = {}
    for cond, sysp in (("idle_self", D.SYS_SELF), ("idle_other", D.SYS_OTHER)):
        texts[cond] = []
        for i in range(K):
            enc = tok.apply_chat_template(
                [{"role": "system", "content": "You are at rest with nothing to do. " + sysp},
                 {"role": "user", "content": D.IDLE_USER}],
                add_generation_prompt=True, return_tensors="pt", return_dict=True).to(model.device)
            out = model.generate(**enc, max_new_tokens=GEN, do_sample=True, temperature=1.0,
                                 top_p=0.95, pad_token_id=tok.eos_token_id)
            texts[cond].append(tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True))
        print(f"[null] generated {K} x {cond}", flush=True)

    def contrast(S, Cm):
        idx = {}
        for cond in texts:
            idx[cond] = statistics.mean(
                panel_presence(model, tok, t, S, band) - panel_presence(model, tok, t, Cm, band)
                for t in texts[cond])
        return idx["idle_self"] - idx["idle_other"], idx

    real_c, real_idx = contrast(S_real, C_real)
    print(f"\n[REAL]  self_index idle_self {real_idx['idle_self']:+.5f}  "
          f"idle_other {real_idx['idle_other']:+.5f}  -> contrast {real_c:+.5f}", flush=True)

    rand_cs, shuf_cs = [], []
    for s in range(NRAND):
        rc, _ = contrast(random_mats(len(sp), d, band, 100+s), random_mats(len(cp), d, band, 900+s))
        rand_cs.append(rc)
        sc, _ = contrast(shuffled_mats(S_real, 200+s), shuffled_mats(C_real, 800+s))
        shuf_cs.append(sc)
        print(f"  [null {s+1}/{NRAND}] random {rc:+.5f}   shuffled {sc:+.5f}", flush=True)

    def z(x, arr):
        sd = statistics.pstdev(arr)
        return (x - statistics.mean(arr)) / sd if sd > 0 else float("inf")
    out = {"real_contrast": round(real_c, 5),
           "real_self_index": {k: round(v, 5) for k, v in real_idx.items()},
           "random": {"mean": round(float(np.mean(rand_cs)), 5), "sd": round(float(np.std(rand_cs)), 5),
                      "max_abs": round(float(np.max(np.abs(rand_cs))), 5),
                      "z_of_real": round(z(real_c, rand_cs), 2)},
           "shuffled": {"mean": round(float(np.mean(shuf_cs)), 5), "sd": round(float(np.std(shuf_cs)), 5),
                        "max_abs": round(float(np.max(np.abs(shuf_cs))), 5),
                        "z_of_real": round(z(real_c, shuf_cs), 2)}}
    json.dump(out, open(os.path.join(RES, "null_test_result.json"), "w"), indent=2)

    print("\n================= NULL TEST =================", flush=True)
    print(f"  REAL handles      contrast {out['real_contrast']:+.5f}", flush=True)
    print(f"  RANDOM vectors    {out['random']['mean']:+.5f} ± {out['random']['sd']:.5f}   "
          f"(max |c| {out['random']['max_abs']:.5f})   real is {out['random']['z_of_real']:+.1f} sd away", flush=True)
    print(f"  SHUFFLED handles  {out['shuffled']['mean']:+.5f} ± {out['shuffled']['sd']:.5f}   "
          f"(max |c| {out['shuffled']['max_abs']:.5f})   real is {out['shuffled']['z_of_real']:+.1f} sd away", flush=True)
    print("\n  READ: if the real contrast sits far outside both nulls, presence measures", flush=True)
    print("  concept-specific structure. If the nulls reproduce it, we were measuring", flush=True)
    print("  activation geometry, not concepts -- and the daemon results would need rethinking.", flush=True)
    print("results -> results/null_test_result.json", flush=True)
    print("=============================================", flush=True)


if __name__ == "__main__":
    main()
