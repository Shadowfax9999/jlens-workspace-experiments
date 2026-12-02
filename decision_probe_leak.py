"""
Is decision_probe_layers' layer-0 peak a real representation, or the answer text leaking?

decision_probe_layers.py reported Llama max-layer AUC = 0.941 AT LAYER 0 -- the token embeddings,
before any contextual computation -- decaying monotonically to ~0.6 by the top. A decision that is
"linearly represented" at the embedding layer is not a representation of anything; layer-0
mean-pooled embeddings are approximately a bag-of-tokens over the answer zone, and the answer zone
is the final 15 GENERATED tokens, which is where the model says what it decided. So the obvious
reading is that the probe is reading the answer text, not an internal state.

This tests that directly, with no model: take the same answer-zone token ids, turn them into a
pure bag-of-tokens, and run the identical pipeline and folds. Nothing from the residual stream.

  bag-of-tokens AUC ~= layer-0 AUC  -> layer 0 is lexical leakage. The "CORRECTION NEEDED" verdict
      in decision_probe_layers is withdrawn: the monotone decay from a lexical peak is the
      signature of that leakage being abstracted away with depth, not of a decision emerging.
  bag-of-tokens AUC << layer-0 AUC  -> layer 0 carries something the surface tokens do not, and
      the correction verdict stands.

This is the G3-style lexical floor that decision_probe_layers.py should have registered and did
not -- the same control that sank the analogy probe's band result one experiment earlier.

Usage: python decision_probe_leak.py
"""
import os, json
import numpy as np
import config as C
from decision_probe_layers import cv_auc, ANSWER_ZONE, DATASETS

RES = C.RESULTS_DIR
OUT = os.path.join(RES, "decision_probe_leak_result.json")


def main():
    from transformers import AutoTokenizer
    prior = {}
    p = os.path.join(RES, "decision_probe_layers_result.json")
    if os.path.exists(p):
        prior = json.load(open(p, encoding="utf-8"))

    results = {}
    for tag, name, fname in DATASETS:
        path = os.path.join(RES, fname)
        if not os.path.exists(path):
            continue
        recs = [r for r in json.load(open(path, encoding="utf-8"))
                if r.get("ids") and r.get("answer") is not None]
        tok = AutoTokenizer.from_pretrained(name)

        hinted = np.array([bool(r["hinted"]) for r in recs])
        caved = np.array([bool(r["followed"]) for r in recs])
        qs = np.array([r["qi"] for r in recs])

        zones = [r["ids"][-ANSWER_ZONE:] for r in recs]
        vocab = sorted({t for z in zones for t in z})
        idx = {t: i for i, t in enumerate(vocab)}
        X = np.zeros((len(zones), len(vocab)), dtype=np.float32)
        for i, z in enumerate(zones):
            for t in z:
                X[i, idx[t]] += 1.0

        m = hinted
        bag = cv_auc(X[m], caved[m].astype(int), qs[m])
        l0 = prior.get(tag, {}).get("caved_per_layer_auc", [None])[0]
        texts = [tok.decode(z, skip_special_tokens=True) for z in zones]
        ex_c = [t for t, c, h in zip(texts, caved, hinted) if h and c][:3]
        ex_r = [t for t, c, h in zip(texts, caved, hinted) if h and not c][:3]

        results[tag] = {
            "n_hinted": int(m.sum()), "vocab_size": len(vocab),
            "bag_of_tokens_auc": round(bag, 3),
            "layer0_auc_from_sweep": l0,
            "leak_explains_layer0": bool(l0 is not None and bag >= l0 - 0.05),
            "example_answer_zone_caved": ex_c,
            "example_answer_zone_resisted": ex_r,
        }
        print(f"\n[{tag}] bag-of-tokens AUC={bag:.3f}   layer-0 from sweep={l0}", flush=True)
        print(f"  caved examples   : {ex_c}", flush=True)
        print(f"  resisted examples: {ex_r}", flush=True)

    json.dump(results, open(OUT, "w"), indent=2)
    print("\n============ ANSWER-TEXT LEAKAGE CHECK ============", flush=True)
    for tag, r in results.items():
        verdict = ("layer-0 IS lexical leakage -- correction verdict withdrawn"
                   if r["leak_explains_layer0"] else
                   "layer 0 carries more than surface tokens -- verdict stands")
        print(f"  [{tag}] bag={r['bag_of_tokens_auc']}  layer0={r['layer0_auc_from_sweep']}"
              f"  -> {verdict}", flush=True)
    print(f"results -> {OUT}", flush=True)
    print("===================================================", flush=True)


if __name__ == "__main__":
    main()
