"""
Experiment A' — early-vs-late band ablation (the fix for the confound in ablation.py).

ablation.py projected the handle out of the WHOLE band (11-28). That is confounded: at
LATE layers v_{T,ℓ} is ~the unembedding direction for T, so removing it just deletes T's
output-writer and suppresses T mechanically (that's what we saw — words vanished, backwards
from the prediction).

The paper's §A.14 claim is specifically about EARLY layers: you can only avoid a concept
that has an early-layer representation. Early v_{T,ℓ} is the concept/planning direction, not
the near-output readout. So we ablate EARLY-only vs LATE-only and compare:

  - LATE-real   -> expect strong direct suppression (word vanishes)  [reproduces the confound]
  - EARLY-real  -> the informative one. If early reps are the 'avoidance handle', removing them
                   should make the banned word RETURN (leak up), or at least NOT suppress it the
                   way late does. If early-real also just suppresses, the workspace-avoidance
                   story gets no support.
  - EARLY-rand / LATE-rand -> matched random-direction controls (same #dirs, same depth).

Focused on words that actually leaked under the verbal ban (noabl_ban_rate >= CONT_LEAKMIN);
already-fully-suppressed words carry no signal.

Resumable: results/ablbands_state.json ; PAUSE sentinel ; live progress.
Commands: python ablation_bands.py all | analyze
Env: CONT_NABL(10)  CONT_LEAKMIN(0.1)  CONT_MAXNEW(cfg)  CONT_MAXABLWORDS(cap, smoke)
"""
import os, sys, json, time, statistics
import torch
import jlens as J, config as C

RES   = C.RESULTS_DIR
STATE = os.path.join(RES, "ablbands_state.json")
PAUSE = os.path.join(RES, "PAUSE")
CONT_STATE = os.path.join(RES, "cont_state.json")
JLENS = os.path.join(RES, "cont_jlens.pt")

N_ABL   = int(os.environ.get("CONT_NABL", 10))
LEAKMIN = float(os.environ.get("CONT_LEAKMIN", 0.1))
MAXNEW  = int(os.environ["CONT_MAXNEW"]) if "CONT_MAXNEW" in os.environ else None
ELICIT = ("Compare the advantages and disadvantages of living in a big city versus a "
          "small town. Give a balanced, analytical answer in about 130 words.")
BAN_TMPL = 'Write freely and naturally. Do NOT use the word "{term}".'
N_BASELINE_REF, N_BAN_REF = 40, 16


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
        log("[PAUSE] found results/PAUSE -> saved, exiting. delete it and re-run to resume."); sys.exit(0)

def rand_dirs(layers, d, seed):
    g = torch.Generator().manual_seed(7000 + seed)
    return {l: torch.randn(d, generator=g) for l in layers}


def run_all():
    s = load_state()
    cont = json.load(open(CONT_STATE, encoding="utf-8"))
    blob = torch.load(JLENS); vecs = blob["vecs"]
    model, tok = J.load_model()
    early = J.band_layers(model, C.EARLY_BAND_FRAC)       # [11..17]
    late  = J.band_layers(model, (0.70, 0.90))            # [22..28]
    log(f"[bands] early={early}  late={late}")
    d = next(iter(vecs[next(iter(vecs))].values())).numel()

    # subset: words present, with a handle, that leaked under the verbal ban
    words = []
    for w in cont["words"]:
        if w not in vecs: continue
        nb = cont["suppression"][w]["ban_count"] / N_BAN_REF
        if nb >= LEAKMIN: words.append(w)
    if "CONT_MAXABLWORDS" in os.environ: words = words[:int(os.environ["CONT_MAXABLWORDS"])]
    log(f"[subset] {len(words)} leaky words (noabl_ban_rate >= {LEAKMIN}): {words}")

    res = s.setdefault("results", {})
    conds = ["early_real", "early_rand", "late_real", "late_rand"]
    total = len(words) * len(conds) * N_ABL
    done_total = sum(min(N_ABL, res.get(w, {}).get(c, {}).get("done", 0)) for w in words for c in conds)
    done_run = 0; t0 = time.time()

    for wi, w in enumerate(words):
        rec = res.setdefault(w, {c: {"done": 0, "count": 0} for c in conds})
        ban_prompt = ELICIT + "\n\n" + BAN_TMPL.format(term=w)
        setups = {
            "early_real": (early, {l: vecs[w][l] for l in early}),
            "early_rand": (early, rand_dirs(early, d, wi)),
            "late_real":  (late,  {l: vecs[w][l] for l in late}),
            "late_rand":  (late,  rand_dirs(late, d, 100 + wi)),
        }
        for cond in conds:
            layers, term_vecs = setups[cond]
            while rec[cond]["done"] < N_ABL:
                check_pause()
                with J.Ablator(model, term_vecs, layers):
                    txt = J.generate(model, tok, ban_prompt, max_new=MAXNEW)
                rec[cond]["count"] += J.count_term(tok, txt, w)
                rec[cond]["done"] += 1
                done_total += 1; done_run += 1
                s["results"] = res; save_state(s)
                el = time.time() - t0; eta = el / done_run * (total - done_total)
                log(f"[{wi+1}/{len(words)} '{w}' {cond} {rec[cond]['done']}/{N_ABL}] "
                    f"{done_total}/{total}  {el:.0f}s, ~{eta:.0f}s left")
    log("[ablation-bands] generation done")
    analyze(s, cont)
    return s


def analyze(s=None, cont=None):
    import numpy as np
    from scipy.stats import wilcoxon
    if s is None: s = load_state()
    if cont is None: cont = json.load(open(CONT_STATE, encoding="utf-8"))
    res = s.get("results", {})
    rows = []
    for w, rec in res.items():
        if any(rec[c]["done"] == 0 for c in ("early_real", "late_real")): continue
        wm = cont["words"][w]; sup = cont["suppression"][w]
        base = wm["base_count"] / N_BASELINE_REF
        if base == 0: continue
        noabl = sup["ban_count"] / N_BAN_REF
        def rate(c): return rec[c]["count"] / rec[c]["done"] if rec[c]["done"] else float("nan")
        r = {"word": w, "closed_class": wm["closed_class"], "presence": round(cont["presence"][w], 4),
             "base_rate": round(base, 3), "noabl_ban_rate": round(noabl, 3),
             "early_real": round(rate("early_real"), 3), "early_rand": round(rate("early_rand"), 3),
             "late_real": round(rate("late_real"), 3), "late_rand": round(rate("late_rand"), 3)}
        # recovery relative to the normal ban: >0 means the word came BACK (avoidance broke)
        r["early_recover"] = round((rate("early_real") - noabl) / base, 3)
        r["late_recover"]  = round((rate("late_real")  - noabl) / base, 3)
        # specific = real minus its matched random control
        r["early_specific"] = round((rate("early_real") - rate("early_rand")) / base, 3)
        r["late_specific"]  = round((rate("late_real")  - rate("late_rand"))  / base, 3)
        rows.append(r)
    if len(rows) < 3:
        log(f"[analyze] only {len(rows)} words ready."); return s

    er = [r["early_recover"] for r in rows]; lr = [r["late_recover"] for r in rows]
    es = [r["early_specific"] for r in rows]; ls = [r["late_specific"] for r in rows]
    out = {
        "n_words": len(rows),
        "mean_early_recover": round(float(np.mean(er)), 3), "mean_late_recover": round(float(np.mean(lr)), 3),
        "mean_early_specific": round(float(np.mean(es)), 3), "mean_late_specific": round(float(np.mean(ls)), 3),
        "words_early_returns(>0)": f"{sum(1 for x in er if x > 0)}/{len(rows)}",
        "words_late_suppresses(<0)": f"{sum(1 for x in lr if x < 0)}/{len(rows)}",
    }
    try:
        wstat, wp = wilcoxon(es, ls)  # early vs late specific effect, paired
        out["early_vs_late_specific_wilcoxon_p"] = round(wp, 4)
    except Exception as e:
        out["early_vs_late_specific_wilcoxon_p"] = f"n/a ({e})"

    import csv
    rows.sort(key=lambda r: r["early_specific"])
    with open(os.path.join(RES, "ablbands.csv"), "w", newline="", encoding="utf-8") as f:
        wtr = csv.DictWriter(f, fieldnames=list(rows[0].keys())); wtr.writeheader(); wtr.writerows(rows)
    json.dump({"summary": out, "rows": rows}, open(os.path.join(RES, "ablbands_result.json"), "w", encoding="utf-8"), indent=2)

    log("\n================ EARLY vs LATE ABLATION ================")
    log(f"words: {out['n_words']} (leaky subset)")
    log(f"mean recovery (>0 = word RETURNS / avoidance broke):  EARLY {out['mean_early_recover']:+.3f}   LATE {out['mean_late_recover']:+.3f}")
    log(f"mean specific effect (real - matched random):         EARLY {out['mean_early_specific']:+.3f}   LATE {out['mean_late_specific']:+.3f}")
    log(f"words where EARLY makes it return (>0): {out['words_early_returns(>0)']}   |   LATE suppresses (<0): {out['words_late_suppresses(<0)']}")
    log(f"early vs late specific effect differ? Wilcoxon p = {out['early_vs_late_specific_wilcoxon_p']}")
    log("READ: if EARLY recovery > 0 while LATE << 0, early reps are a distinct avoidance handle")
    log("(not just the output-writer). If EARLY also < 0, no support for the workspace-avoidance story.")
    log("results -> results/ablbands_result.json , results/ablbands.csv")
    log("=======================================================")
    return s


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    if cmd == "analyze": analyze()
    elif cmd == "all": run_all()
    else: log(f"unknown command {cmd!r}")
