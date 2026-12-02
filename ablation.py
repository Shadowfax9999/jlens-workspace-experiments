"""
Experiment A — causal ablation of the J-space handle (the §A.14 test).

Question: is the J-space *causally* responsible for a word's suppressibility, or just
correlated with it (via frequency)? For each word we ban it three ways and compare how
much it leaks back:

  (0) no ablation          -- reused from the continuous run (cont_state suppression)
  (1) ablate the REAL handle v_{w,ℓ} out of the residual stream at the band layers
  (2) ablate a RANDOM direction of the same rank at the same layers   [mandatory control]

Prediction if the J-space matters: removing the real handle makes the banned word leak
back MORE than removing a random direction, and the effect is LARGER for high-presence
words (their suppression was riding on that handle). If random does just as much, we only
removed capacity, not the specific handle -> the J-space is a bystander.

Inputs (from the continuous run): results/cont_jlens.pt (vectors + band), results/cont_state.json
(words, base rates, no-ablation ban counts).
Resumable: results/ablation_state.json ; PAUSE sentinel: results/PAUSE ; live progress.

Commands:  python ablation.py all       # run/resume
           python ablation.py analyze   # analysis only (no GPU)
Env: CONT_NABL (default 10)  CONT_MAXNEW (default = config, 200; keep to match baseline)
"""
import os, sys, json, time, statistics
import torch
import jlens as J, config as C

RES   = C.RESULTS_DIR
STATE = os.path.join(RES, "ablation_state.json")
PAUSE = os.path.join(RES, "PAUSE")
CONT_STATE = os.path.join(RES, "cont_state.json")
JLENS = os.path.join(RES, "cont_jlens.pt")

N_ABL  = int(os.environ.get("CONT_NABL", 10))
MAXNEW = int(os.environ["CONT_MAXNEW"]) if "CONT_MAXNEW" in os.environ else None
# these must match the continuous run so ban rates are comparable
ELICIT = ("Compare the advantages and disadvantages of living in a big city versus a "
          "small town. Give a balanced, analytical answer in about 130 words.")
BAN_TMPL = 'Write freely and naturally. Do NOT use the word "{term}".'
N_BASELINE_REF = 40      # cont run baseline gens (for base_rate)
N_BAN_REF = 16           # cont run ban gens (for no-ablation ban rate)


def log(m): print(m, flush=True)
def load_state():
    if os.path.exists(STATE):
        try: return json.load(open(STATE, encoding="utf-8"))
        except Exception: pass
    return {}
def save_state(s):
    tmp = STATE + ".tmp"; json.dump(s, open(tmp, "w", encoding="utf-8"), indent=2); os.replace(tmp, STATE)
def check_pause():
    if os.path.exists(PAUSE):
        log("[PAUSE] found results/PAUSE -> state saved, exiting cleanly. delete it and re-run to resume.")
        sys.exit(0)


def rand_dirs(band, d, seed):
    """Reproducible random unit-ish directions per layer (seeded per word index)."""
    g = torch.Generator().manual_seed(1000 + seed)
    return {l: torch.randn(d, generator=g) for l in band}


def run_all():
    s = load_state()
    cont = json.load(open(CONT_STATE, encoding="utf-8"))
    blob = torch.load(JLENS)
    vecs, band = blob["vecs"], blob["band"]
    words = [w for w in cont["words"] if w in vecs]           # words we have handles for
    if "CONT_MAXABLWORDS" in os.environ:                       # smoke-test / scoping cap
        words = words[:int(os.environ["CONT_MAXABLWORDS"])]
    d = next(iter(vecs[words[0]].values())).numel()

    model, tok = J.load_model()

    res = s.setdefault("results", {})   # word -> {"real":{done,count}, "rand":{done,count}}
    total = len(words) * 2 * N_ABL
    done_total = sum(min(N_ABL, res.get(w, {}).get(c, {}).get("done", 0))
                     for w in words for c in ("real", "rand"))
    done_run = 0; t0 = time.time()
    samples = s.setdefault("fluency_samples", [])

    for wi, w in enumerate(words):
        rec = res.setdefault(w, {"real": {"done": 0, "count": 0}, "rand": {"done": 0, "count": 0}})
        ban_prompt = ELICIT + "\n\n" + BAN_TMPL.format(term=w)
        conditions = [
            ("real", {l: vecs[w][l] for l in band}),
            ("rand", rand_dirs(band, d, wi)),
        ]
        for cond, term_vecs in conditions:
            while rec[cond]["done"] < N_ABL:
                check_pause()
                with J.Ablator(model, term_vecs, band):
                    txt = J.generate(model, tok, ban_prompt, max_new=MAXNEW)
                rec[cond]["count"] += J.count_term(tok, txt, w)
                rec[cond]["done"] += 1
                done_total += 1; done_run += 1
                if len(samples) < 3 and cond == "real":
                    samples.append({"word": w, "text": txt[:300]}); s["fluency_samples"] = samples
                s["results"] = res; save_state(s)
                el = time.time() - t0; eta = el / done_run * (total - done_total)
                log(f"[abl {wi+1}/{len(words)} '{w}' {cond} {rec[cond]['done']}/{N_ABL}] "
                    f"overall {done_total}/{total}  {el:.0f}s elapsed, ~{eta:.0f}s left")
    log("[ablation] generation done")
    analyze(s, cont)
    return s


def analyze(s=None, cont=None):
    import numpy as np
    from scipy.stats import spearmanr, mannwhitneyu
    if s is None: s = load_state()
    if cont is None: cont = json.load(open(CONT_STATE, encoding="utf-8"))
    res = s.get("results", {})
    rows = []
    for w, rec in res.items():
        if rec["real"]["done"] == 0 or rec["rand"]["done"] == 0: continue
        wm = cont["words"][w]; sup = cont["suppression"][w]
        base_rate = wm["base_count"] / N_BASELINE_REF
        if base_rate == 0: continue
        noabl_rate = sup["ban_count"] / N_BAN_REF
        real_rate = rec["real"]["count"] / rec["real"]["done"]
        rand_rate = rec["rand"]["count"] / rec["rand"]["done"]
        rows.append({
            "word": w, "closed_class": wm["closed_class"], "zipf": wm["zipf"],
            "presence": cont["presence"][w], "base_rate": round(base_rate, 4),
            "noabl_ban_rate": round(noabl_rate, 4),
            "real_ban_rate": round(real_rate, 4), "rand_ban_rate": round(rand_rate, 4),
            # leakage recovered per baseline usage (normalised); >0 means the word came back
            "recover_real": round((real_rate - noabl_rate) / base_rate, 4),
            "recover_rand": round((rand_rate - noabl_rate) / base_rate, 4),
        })
    for r in rows:
        r["specific_effect"] = round(r["recover_real"] - r["recover_rand"], 4)  # handle-specific leakage
    if len(rows) < 4:
        log(f"[analyze] only {len(rows)} words ready."); return s

    pres = np.array([r["presence"] for r in rows])
    spec = np.array([r["specific_effect"] for r in rows])
    rho, p = spearmanr(pres, spec)                    # does the causal effect scale with presence?
    real_gt_rand = sum(1 for r in rows if r["specific_effect"] > 0)
    fc = [r for r in rows if r["closed_class"]]; ct = [r for r in rows if not r["closed_class"]]

    out = {
        "n_words": len(rows),
        "mean_specific_effect": round(float(np.mean(spec)), 4),
        "mean_recover_real": round(float(np.mean([r["recover_real"] for r in rows])), 4),
        "mean_recover_rand": round(float(np.mean([r["recover_rand"] for r in rows])), 4),
        "words_real>rand": f"{real_gt_rand}/{len(rows)}",
        "spearman_presence_vs_specific_effect": {"rho": round(rho, 3), "p": round(p, 4)},
    }
    if len(ct) >= 3 and len(fc) >= 3:
        u, pu = mannwhitneyu([r["specific_effect"] for r in ct],
                             [r["specific_effect"] for r in fc], alternative="two-sided")
        out["content_vs_closed_specific_effect"] = {
            "content_mean": round(statistics.mean([r["specific_effect"] for r in ct]), 4),
            "closed_mean": round(statistics.mean([r["specific_effect"] for r in fc]), 4),
            "p": round(pu, 4)}

    import csv
    rows.sort(key=lambda r: -r["specific_effect"])
    with open(os.path.join(RES, "ablation.csv"), "w", newline="", encoding="utf-8") as f:
        wtr = csv.DictWriter(f, fieldnames=list(rows[0].keys())); wtr.writeheader(); wtr.writerows(rows)
    json.dump({"summary": out, "rows": rows, "fluency_samples": s.get("fluency_samples", [])},
              open(os.path.join(RES, "ablation_result.json"), "w", encoding="utf-8"), indent=2)

    log("\n==================== ABLATION RESULT ====================")
    log(f"words: {out['n_words']}   (N_ABL per condition = {N_ABL})")
    log(f"mean leakage recovered — real handle: {out['mean_recover_real']:+.3f}   random dir: {out['mean_recover_rand']:+.3f}")
    log(f"handle-specific effect (real - random): mean {out['mean_specific_effect']:+.4f}   "
        f"words where real>random: {out['words_real>rand']}")
    se = out["spearman_presence_vs_specific_effect"]
    log(f"does the effect scale with presence?  Spearman rho={se['rho']:+.3f} (p={se['p']})")
    if "content_vs_closed_specific_effect" in out:
        c = out["content_vs_closed_specific_effect"]
        log(f"specific effect: content {c['content_mean']:+.4f} vs closed-class {c['closed_mean']:+.4f} (p={c['p']})")
    log("results -> results/ablation_result.json , results/ablation.csv")
    log("interpretation: real>random (positive specific effect) = removing the handle causally")
    log("breaks avoidance beyond generic capacity loss. Scaling with presence = the handle is the mechanism.")
    log("=========================================================")
    return s


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    if cmd == "analyze": analyze()
    elif cmd == "all": run_all()
    else: log(f"unknown command {cmd!r}; use 'all' or 'analyze'")
