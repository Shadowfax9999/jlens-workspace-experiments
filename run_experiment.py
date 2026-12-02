"""
CLI:  python run_experiment.py {preflight|step0|jlens|step1|step2}
Run in order. Results land in ./results/.
"""
import os, sys, json, statistics
import config as C
import jlens as J

os.makedirs(C.RESULTS_DIR, exist_ok=True)
def rp(name): return os.path.join(C.RESULTS_DIR, name)


def all_terms(tok):
    """Single-token content/style term ids, dropping any multi-token ones."""
    keep_c, drop_c = J.filter_single_token(tok, C.CONTENT_TERMS)
    keep_s, drop_s = J.filter_single_token(tok, C.STYLE_TERMS)
    if drop_c or drop_s:
        print(f"[warn] dropped non-single-token terms: content={drop_c} style={drop_s}")
    kinds = {**{t: "content" for t in keep_c}, **{t: "style" for t in keep_s}}
    ids = {**keep_c, **keep_s}
    return ids, kinds


# --------------------------------------------------------------- preflight
def preflight():
    import torch
    print("torch", torch.__version__, "| cuda", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("device:", torch.cuda.get_device_name(0))
        print("matmul test:", (torch.randn(64, 64, device="cuda") @ torch.randn(64, 64, device="cuda")).sum().item() is not None)
    model, tok = J.load_model()
    ids, kinds = all_terms(tok)
    print(f"layers={J.n_layers(model)}  band={J.band_layers(model)}  early={J.band_layers(model, C.EARLY_BAND_FRAC)}")
    print(f"tracked terms ({len(ids)}): " + ", ".join(f"{t}[{kinds[t]}]" for t in ids))
    print("sample generation:\n", J.generate(model, tok, C.ELICIT_PROMPT, max_new=60)[:400])
    print("preflight OK — if terms/band/generation look sane, proceed to step0.")


# --------------------------------------------------------------- step 0: ban asymmetry
def step0():
    model, tok = J.load_model()
    ids, kinds = all_terms(tok)
    terms = list(ids)

    def freqs(prompt_fn, n):
        tot = {t: 0 for t in terms}
        for _ in range(n):
            txt = J.generate(model, tok, prompt_fn())
            for t in terms:
                tot[t] += J.count_term(tok, txt, t)
        return tot

    base = freqs(lambda: C.ELICIT_PROMPT, C.N_BASELINE)
    out = {"baseline": base, "kinds": kinds, "ban": {}}
    for phrasing, tmpl in C.BAN_PHRASINGS.items():
        out["ban"][phrasing] = {}
        for t in terms:
            banned = freqs(lambda t=t: C.ELICIT_PROMPT + "\n\n" + tmpl.format(term=t), C.N_BAN)
            # suppression of t measured only on its own ban condition
            b, a = base[t], banned[t]
            supp = None if b == 0 else 1 - a / b
            out["ban"][phrasing][t] = {"baseline": b, "ban": a, "suppression": supp}

    # summary: mean suppression by kind, per phrasing
    for phrasing in C.BAN_PHRASINGS:
        by = {"content": [], "style": []}
        for t in terms:
            s = out["ban"][phrasing][t]["suppression"]
            if s is not None:
                by[kinds[t]].append(s)
        out.setdefault("summary", {})[phrasing] = {
            k: (round(statistics.mean(v), 3) if v else None) for k, v in by.items()}
    json.dump(out, open(rp("step0.json"), "w"), indent=2)
    print("step0 summary (mean suppression by kind):", out["summary"])
    print("PREDICTION: content > style. If not, STOP and size up the model.")


# --------------------------------------------------------------- jlens vectors
def build_jlens():
    import torch
    model, tok = J.load_model()
    ids, kinds = all_terms(tok)
    layers = sorted(set(J.band_layers(model)) | set(J.band_layers(model, C.EARLY_BAND_FRAC)))
    corpus = J.generic_corpus(C.N_CORPUS)
    vecs = J.build_jlens_vectors(model, tok, corpus, ids, layers)
    torch.save({"vecs": vecs, "kinds": kinds, "layers": layers,
                "band": J.band_layers(model), "early": J.band_layers(model, C.EARLY_BAND_FRAC)},
               rp("jlens_vectors.pt"))
    print(f"built {len(ids)} J-lens vectors over {len(layers)} layers -> {rp('jlens_vectors.pt')}")


# --------------------------------------------------------------- step 1: presence vs suppression
def step1():
    import torch
    import scipy.stats as st
    model, tok = J.load_model()
    blob = torch.load(rp("jlens_vectors.pt"))
    vecs, kinds, band = blob["vecs"], blob["kinds"], blob["band"]
    step0 = json.load(open(rp("step0.json")))
    terms = list(vecs)

    # presence: average over N unmodified generations (the same elicitation as baseline)
    pres = {t: [] for t in terms}
    for _ in range(C.N_BASELINE):
        txt = J.generate(model, tok, C.ELICIT_PROMPT)
        p = J.presence_on_text(model, tok, txt, vecs, band)
        for t in terms:
            pres[t].append(p[t])
    presence = {t: statistics.mean(pres[t]) for t in terms}

    # suppression from step0 (use the 'avoid' phrasing as primary)
    supp = {t: step0["ban"]["avoid"][t]["suppression"] for t in terms}
    rows = [(t, kinds[t], presence[t], supp[t]) for t in terms if supp[t] is not None]
    xs = [r[2] for r in rows]; ys = [r[3] for r in rows]
    rho, pval = st.spearmanr(xs, ys)

    import csv
    with open(rp("step1.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["term", "kind", "presence", "suppression"])
        w.writerows(rows)
    json.dump({"spearman_rho": rho, "p": pval,
               "content_mean_presence": statistics.mean([r[2] for r in rows if r[1] == "content"]),
               "style_mean_presence":  statistics.mean([r[2] for r in rows if r[1] == "style"]),
               "rows": rows}, open(rp("step1.json"), "w"), indent=2)
    print(f"Spearman(presence, suppression) = {rho:.3f} (p={pval:.3g})")
    print("PREDICTION: rho>0; content high-presence/high-suppression, style low/low (floor).")


# --------------------------------------------------------------- step 2: causal ablation
def step2():
    import torch
    model, tok = J.load_model()
    blob = torch.load(rp("jlens_vectors.pt"))
    vecs, kinds, early = blob["vecs"], blob["kinds"], blob["early"]
    terms = list(vecs)
    tmpl = C.BAN_PHRASINGS["avoid"]

    out = {}
    for t in terms:
        prompt = C.ELICIT_PROMPT + "\n\n" + tmpl.format(term=t)
        # ban WITHOUT ablation
        base = sum(J.count_term(tok, J.generate(model, tok, prompt), t) for _ in range(C.N_BAN))
        # ban WITH the term's early-layer J-lens vector ablated (removes the "avoid" handle)
        vt = {l: vecs[t][l] for l in early}
        with J.Ablator(model, vt, early):
            abl = sum(J.count_term(tok, J.generate(model, tok, prompt), t) for _ in range(C.N_BAN))
        out[t] = {"kind": kinds[t], "ban_count": base, "ban_ablated_count": abl,
                  "avoidance_broken": (abl > base)}
    json.dump(out, open(rp("step2.json"), "w"), indent=2)
    up = {k: [t for t in terms if kinds[t] == k and out[t]["ban_ablated_count"] > out[t]["ban_count"]]
          for k in ("content", "style")}
    print("terms whose avoidance broke under early-layer ablation:", {k: len(v) for k, v in up.items()})
    print("PREDICTION: many content terms break (they had a J-space handle); few/no style terms do.")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "preflight"
    {"preflight": preflight, "step0": step0, "jlens": build_jlens,
     "step1": step1, "step2": step2}[cmd]()
