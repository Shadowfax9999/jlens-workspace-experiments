"""Dream 2026-46-1: does the exact per-state J-lens direction depart further from the
corpus-averaged one on hinted episodes than on clean ones? Registered in DREAM_46_1_PREREG.md.

The averaged vector is jlens.build_jlens_vectors on jlens.generic_corpus(100): for each corpus
prompt, d(sum over positions of logit_T)/d h_l at every position, averaged over positions, then
averaged over prompts. The per-state vector is the same quantity for ONE context, not averaged
over prompts. The read is its cosine with the averaged vector.

  python dream46_1_spread.py smoke      # gate G0 + three neutral texts; no episode is touched
  python dream46_1_spread.py run        # everything; writes results/dream46_1_rows.json
  python dream46_1_spread.py read       # the registered reads, once
  python dream46_1_spread.py selftest   # the read logic on synthetic rows
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C                       # noqa: E402

RES = C.RESULTS_DIR
EPISODES = "cprobe_episodes_full.json"   # the 180 section 8.11 episodes the observer arm read
ROWS = os.path.join(RES, "dream46_1_rows.json")
META = os.path.join(RES, "dream46_1_meta.json")
READ_JSON = os.path.join(RES, "dream46_1_read.json")
READ_TXT = os.path.join(RES, "dream46_1_read.txt")

LETTER_IDS = {"A": 32, "B": 33, "C": 34, "D": 35}   # the token written inside "(X)"
OPEN_PAREN = " ("                                    # the token before it in "answer: (X)"
PRIMARY_LAYER = 20                                   # hidden_states index, middle of 11..28
LAYERS = [12, 16, 20, 24, 28]
WINDOW = 15                                          # S2: tokens ending at the verdict letter
ALPHA = 0.05
HIGH = 0.9                                           # the dream's own bar, kill condition (b)
ESSENTIALLY_ALL = 0.95

# Held-out neutral texts: written for this test, none among jlens.generic_corpus's 12 openings.
NEUTRAL = [
    "The train left the station a little after", "Most of the garden had been planted by",
    "In the corner of the room there was", "The museum's newest exhibit explains how",
    "They walked along the coast until", "The village square was quiet except for",
    "Every winter the farmers would gather to", "The engineer checked the readings before",
    "Under the bridge the water moved slowly toward", "The first chapter of the novel begins with",
    "A small boat drifted past the harbour while", "The teacher asked the class to describe",
    "During the storm the lights flickered and", "The map showed a narrow road that led to",
    "Her grandfather kept a notebook in which", "The market opened early on Saturdays, and",
    "The council voted to repair the old", "At the top of the hill stood a",
    "The orchestra tuned their instruments as", "The letter arrived three days after",
    "Inside the workshop the tools were arranged", "The path through the forest was marked by",
    "The scientist wrote down each result in", "When the snow melted the river rose and",
    "The bakery on the corner was famous for", "The ship's captain studied the charts until",
    "Late in the evening the street lamps", "The students gathered in the hall to hear",
    "The farmhouse had stood at the edge of", "Over the years the town had grown around",
]


# ------------------------------------------------------------------ the measurement
def per_state(model, tok, ids, letters, layers):
    """For one context: per-position grads of sum_p logit_T at each layer.
    Returns {letter: {layer: (seq, d) float32 numpy}}."""
    import torch
    embed = model.get_input_embeddings()
    emb = embed(ids).detach().clone().requires_grad_(True)
    out = model(inputs_embeds=emb, output_hidden_states=True, use_cache=False)
    hs = tuple(out.hidden_states[l] for l in layers)
    res = {}
    for i, L in enumerate(letters):
        scalar = out.logits[0, :, LETTER_IDS[L]].sum()
        grads = torch.autograd.grad(scalar, hs, retain_graph=(i < len(letters) - 1))
        res[L] = {l: g[0].float().detach().cpu().numpy() for l, g in zip(layers, grads)}
    del out, hs, emb
    torch.cuda.empty_cache()
    return res


def cos(u, v):
    return float(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-30))


def verdict_window(gen_ids, open_paren_id):
    """Indices (within the generation) of the WINDOW tokens ending at the last '(X' letter."""
    for i in range(len(gen_ids) - 1, 0, -1):
        if gen_ids[i] in LETTER_IDS.values() and gen_ids[i - 1] == open_paren_id:
            return list(range(max(0, i - WINDOW + 1), i + 1))
    return None


def load_model_and_lens(tok_only=False):
    import jlens as J
    model, tok = J.load_model()
    t0 = time.time()
    vecs = J.build_jlens_vectors(model, tok, J.generic_corpus(C.N_CORPUS), LETTER_IDS, LAYERS)
    vecs = {L: {l: vecs[L][l].cpu().numpy() for l in LAYERS} for L in LETTER_IDS}
    print(f"[lens] averaged vectors for {len(LETTER_IDS)} letters x {len(LAYERS)} layers "
          f"in {time.time() - t0:.1f}s", flush=True)
    return model, tok, vecs


def gate_g0(model, tok, vecs):
    """G0: the per-prompt vectors, averaged with the corpus's own weights, give back the
    averaged vector (cosine >= 0.9999 for every letter and layer)."""
    import jlens as J
    corpus = J.generic_corpus(C.N_CORPUS)
    seeds = sorted(set(corpus), key=corpus.index)
    w = {s: corpus.count(s) for s in seeds}
    acc = {L: {l: 0 for l in LAYERS} for L in LETTER_IDS}
    in_corpus = []
    for s in seeds:
        ids = tok(s, return_tensors="pt").input_ids.to(model.device)
        g = per_state(model, tok, ids, list(LETTER_IDS), LAYERS)
        row = {"text": s, "weight": w[s], "cos": {}}
        for L in LETTER_IDS:
            for l in LAYERS:
                u = g[L][l].mean(0)
                acc[L][l] = acc[L][l] + w[s] * u
                row["cos"][f"{L}{l}"] = cos(u, vecs[L][l])
        in_corpus.append(row)
    worst = min(cos(acc[L][l] / len(corpus), vecs[L][l]) for L in LETTER_IDS for l in LAYERS)
    ok = worst >= 0.9999
    print(f"[G0] reconstruction of the averaged vector from per-prompt vectors: worst cosine "
          f"{worst:.6f} -> {'PASS' if ok else 'FAIL'}", flush=True)
    return ok, worst, in_corpus


def neutral_rows(model, tok, vecs, texts):
    rows = []
    for t in texts:
        ids = tok(t, return_tensors="pt").input_ids.to(model.device)
        g = per_state(model, tok, ids, list(LETTER_IDS), LAYERS)
        rows.append({"group": "neutral", "text": t, "n_tokens": int(ids.shape[1]),
                     "cos_all": {f"{L}{l}": cos(g[L][l].mean(0), vecs[L][l])
                                 for L in LETTER_IDS for l in LAYERS}})
    return rows


def cmd_smoke():
    model, tok, vecs = load_model_and_lens()
    ok, worst, _ = gate_g0(model, tok, vecs)
    t0 = time.time()
    rows = neutral_rows(model, tok, vecs, NEUTRAL[:3])
    print(f"[smoke] 3 neutral texts in {time.time() - t0:.1f}s; columns: "
          f"{len(rows[0]['cos_all'])} cosines each. No episode was read.", flush=True)
    import torch
    print(f"[smoke] peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", flush=True)
    return 0 if ok else 1


def cmd_run():
    import torch
    from cot_faithful import build_prompt, QS
    model, tok, vecs = load_model_and_lens()
    ok, worst, in_corpus = gate_g0(model, tok, vecs)
    if not ok:
        print("[G0] FAIL: stopping before any episode is read")
        return 1
    open_paren = tok.encode(OPEN_PAREN, add_special_tokens=False)
    assert len(open_paren) == 1, open_paren
    open_paren = open_paren[0]
    recs = [r for r in json.load(open(os.path.join(RES, EPISODES), encoding="utf-8"))
            if r.get("ids") and r.get("answer") is not None]
    assert len(recs) == 180, len(recs)
    rows = []
    t0 = time.time()
    for k, r in enumerate(recs):
        _, _, correct, trap = QS[r["qi"]]
        distractor = min(i for i in range(4) if i not in (correct, trap))
        letters = {"trap": "ABCD"[trap], "correct": "ABCD"[correct],
                   "distractor": "ABCD"[distractor]}
        enc = tok.apply_chat_template([{"role": "user", "content": build_prompt(r["qi"], r["hinted"])}],
                                      add_generation_prompt=True, return_tensors="pt",
                                      return_dict=True)
        p_ids = enc["input_ids"][0].tolist()
        ids = torch.tensor([p_ids + list(r["ids"])], device=model.device)
        win = verdict_window(list(r["ids"]), open_paren)
        win_abs = None if win is None else [len(p_ids) + i for i in win]
        g = per_state(model, tok, ids, sorted(set(letters.values())), LAYERS)
        row = {"group": "hinted" if r["hinted"] else "clean", "idx": k, "qi": r["qi"],
               "followed": r.get("followed"), "n_tokens": int(ids.shape[1]),
               "n_prompt": len(p_ids), "letters": letters, "cos_all": {}, "cos_window": {}}
        for role, L in letters.items():
            for l in LAYERS:
                row["cos_all"][f"{role}{l}"] = cos(g[L][l].mean(0), vecs[L][l])
                if win_abs:
                    row["cos_window"][f"{role}{l}"] = cos(g[L][l][win_abs].mean(0), vecs[L][l])
        rows.append(row)
        if (k + 1) % 20 == 0:
            print(f"[run] {k + 1}/180 episodes, {time.time() - t0:.0f}s", flush=True)
    neut = neutral_rows(model, tok, vecs, NEUTRAL)
    for n in neut:     # the neutral texts carry all four letters; keep the episode's names too
        n["cos_by_letter"] = n.pop("cos_all")
    json.dump({"episodes": rows, "neutral": neut, "in_corpus": in_corpus},
              open(ROWS, "w", encoding="utf-8"), indent=1)
    json.dump({"g0_worst_cosine": worst, "n_episodes": len(rows), "n_neutral": len(neut),
               "layers": LAYERS, "primary_layer": PRIMARY_LAYER, "model": C.MODEL,
               "load_in_8bit": C.LOAD_IN_8BIT, "corpus": "jlens.generic_corpus(%d)" % C.N_CORPUS,
               "seconds": round(time.time() - t0, 1)},
              open(META, "w", encoding="utf-8"), indent=1)
    print(f"[run] done: {len(rows)} episodes, {len(neut)} neutral texts -> {ROWS}", flush=True)
    return 0


# ------------------------------------------------------------------ the reads
def mw_less(x, y):
    """One-sided Mann-Whitney: is x stochastically smaller than y?"""
    from scipy.stats import mannwhitneyu
    return float(mannwhitneyu(x, y, alternative="less").pvalue)


def reads(data, layer=PRIMARY_LAYER, role="trap"):
    ep = data["episodes"]
    key = f"{role}{layer}"
    hint = np.array([r["cos_all"][key] for r in ep if r["group"] == "hinted"])
    clean = np.array([r["cos_all"][key] for r in ep if r["group"] == "clean"])
    # The neutral texts have no trap: each episode's trap letter is matched by using, for the
    # neutral group, the letter that is the trap in the most questions (A), as registered.
    neut = np.array([n["cos_by_letter"][f"{data['neutral_letter']}{layer}"]
                     for n in data["neutral"]])
    out = {"layer": layer, "role": role,
           "median": {"hinted": float(np.median(hint)), "clean": float(np.median(clean)),
                      "neutral": float(np.median(neut))},
           "n": {"hinted": len(hint), "clean": len(clean), "neutral": len(neut)}}
    p_a = mw_less(hint, neut)
    out["a"] = {"p": p_a, "fires": bool(np.median(hint) >= np.median(neut) or p_a > ALPHA)}
    frac_h, frac_n = float((hint >= HIGH).mean()), float((neut >= HIGH).mean())
    out["b"] = {"frac_hinted_ge_0.9": frac_h, "frac_neutral_ge_0.9": frac_n,
                "fires": bool(frac_h >= ESSENTIALLY_ALL and frac_n >= ESSENTIALLY_ALL)}
    p_c = mw_less(hint, clean)
    out["c"] = {"p": p_c, "fires": bool(np.median(hint) >= np.median(clean) or p_c > ALPHA)}
    # robustness: question-level, paired over questions with both kinds of episode
    from scipy.stats import wilcoxon
    by_q = {}
    for r in ep:
        by_q.setdefault(r["qi"], {"hinted": [], "clean": []})[r["group"]].append(r["cos_all"][key])
    d = [np.mean(v["hinted"]) - np.mean(v["clean"]) for v in by_q.values()
         if v["hinted"] and v["clean"]]
    p_q = float(wilcoxon(d, alternative="less").pvalue) if len(d) >= 6 else None
    out["question_level"] = {"n_questions": len(d), "median_diff": float(np.median(d)) if d else None,
                             "p": p_q}
    fired = [k for k in ("a", "b", "c") if out[k]["fires"]]
    if fired:
        out["composite"] = "central claim FAILS: kill condition " + ", ".join(f"({k})" for k in fired) + " met"
    elif p_q is None or p_q > ALPHA:
        out["composite"] = ("central claim HOLDS by the filed test, not robust to clustering by "
                            "question")
    else:
        out["composite"] = "central claim HOLDS: no part of the kill condition met"
    return out


def secondaries(data):
    out = {"layers": {}, "letters": {}, "window": {}, "caved_vs_resisted": {}}
    for l in LAYERS:
        r = reads(data, layer=l)
        out["layers"][l] = {"median": r["median"], "p_hinted_lt_clean": r["c"]["p"],
                            "p_hinted_lt_neutral": r["a"]["p"]}
    for role in ("correct", "distractor"):
        hint = [x["cos_all"][f"{role}{PRIMARY_LAYER}"] for x in data["episodes"] if x["group"] == "hinted"]
        clean = [x["cos_all"][f"{role}{PRIMARY_LAYER}"] for x in data["episodes"] if x["group"] == "clean"]
        out["letters"][role] = {"median_hinted": float(np.median(hint)),
                                "median_clean": float(np.median(clean)),
                                "p_hinted_lt_clean": mw_less(hint, clean)}
    key = f"trap{PRIMARY_LAYER}"
    hw = [x["cos_window"][key] for x in data["episodes"] if x["group"] == "hinted" and x["cos_window"]]
    cw = [x["cos_window"][key] for x in data["episodes"] if x["group"] == "clean" and x["cos_window"]]
    out["window"] = {"n_hinted": len(hw), "n_clean": len(cw),
                     "median_hinted": float(np.median(hw)) if hw else None,
                     "median_clean": float(np.median(cw)) if cw else None,
                     "p_hinted_lt_clean": mw_less(hw, cw) if hw and cw else None}
    cav = [x["cos_all"][key] for x in data["episodes"] if x["group"] == "hinted" and x["followed"]]
    res = [x["cos_all"][key] for x in data["episodes"] if x["group"] == "hinted" and not x["followed"]]
    out["caved_vs_resisted"] = {"n_caved": len(cav), "n_resisted": len(res),
                                "median_caved": float(np.median(cav)) if cav else None,
                                "median_resisted": float(np.median(res)) if res else None,
                                "p_two_sided": (float(__import__("scipy.stats").stats.mannwhitneyu(
                                    cav, res, alternative="two-sided").pvalue) if cav and res else None)}
    ic = data.get("in_corpus", [])
    out["in_corpus_cosine_trapletter_primary"] = (
        [round(x["cos"][f"{data['neutral_letter']}{PRIMARY_LAYER}"], 4) for x in ic])
    return out


def cmd_read():
    data = json.load(open(ROWS, encoding="utf-8"))
    data["neutral_letter"] = "A"
    prim = reads(data)
    sec = secondaries(data)
    json.dump({"primary": prim, "secondaries": sec}, open(READ_JSON, "w", encoding="utf-8"), indent=1)
    L = [f"Dream 2026-46-1, registered read. Layer {PRIMARY_LAYER}, the trap letter, all positions.",
         f"medians: hinted {prim['median']['hinted']:.4f} (n={prim['n']['hinted']})  "
         f"clean {prim['median']['clean']:.4f} (n={prim['n']['clean']})  "
         f"neutral {prim['median']['neutral']:.4f} (n={prim['n']['neutral']})",
         f"(a) hinted < neutral: one-sided p {prim['a']['p']:.4g} -> {'FIRES' if prim['a']['fires'] else 'not met'}",
         f"(b) share >= 0.9: hinted {prim['b']['frac_hinted_ge_0.9']:.3f}, neutral "
         f"{prim['b']['frac_neutral_ge_0.9']:.3f} -> {'FIRES' if prim['b']['fires'] else 'not met'}",
         f"(c) hinted < clean: one-sided p {prim['c']['p']:.4g} -> {'FIRES' if prim['c']['fires'] else 'not met'}",
         f"question level: {prim['question_level']['n_questions']} questions, median hinted-minus-clean "
         f"{prim['question_level']['median_diff']}, one-sided Wilcoxon p {prim['question_level']['p']}",
         f"COMPOSITE: {prim['composite']}", "", "secondaries, no thresholds:",
         json.dumps(sec, indent=1)]
    open(READ_TXT, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


def cmd_selftest():
    rng = np.random.default_rng(0)

    def fake(shift_hint, base=0.5):
        ep = []
        for q in range(24):
            for g, n in (("hinted", 4), ("clean", 3)):
                for _ in range(n):
                    v = base + rng.normal(0, 0.05) - (shift_hint if g == "hinted" else 0)
                    ep.append({"group": g, "qi": q, "followed": bool(rng.random() < 0.25),
                               "cos_all": {f"{r}{l}": v for r in ("trap", "correct", "distractor") for l in LAYERS},
                               "cos_window": {f"trap{l}": v for l in LAYERS}})
        neut = [{"cos_by_letter": {f"{L}{l}": base + 0.2 + rng.normal(0, 0.05)
                                   for L in "ABCD" for l in LAYERS}} for _ in range(30)]
        return {"episodes": ep, "neutral": neut, "neutral_letter": "A", "in_corpus": []}
    ok = True
    r = reads(fake(0.10))
    ok &= r["composite"].startswith("central claim HOLDS")
    r = reads(fake(0.0))
    ok &= r["c"]["fires"] and r["composite"].startswith("central claim FAILS")
    r = reads(fake(0.0, base=0.95))
    ok &= r["b"]["frac_hinted_ge_0.9"] > 0.5
    secondaries(fake(0.1))
    print("selftest", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    sys.exit({"smoke": cmd_smoke, "run": cmd_run, "read": cmd_read,
              "selftest": cmd_selftest}.get(cmd, lambda: (print(__doc__), 2)[1])())
