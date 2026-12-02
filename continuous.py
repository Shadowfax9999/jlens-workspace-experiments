"""
Continuous content<->function axis version of the J-lens x suppression experiment.

Instead of a curated content/style term list (which floored out on this model), we take
the words the model ACTUALLY emits under an analytical prompt, keep the ones frequent
enough to measure, and correlate each word's J-lens *presence* with how well it can be
*suppressed*. "Content vs function" is reported two ways, equally: a continuous Zipf-
frequency axis and a categorical closed-class flag.

Design decisions (set with the user):
  - elicitation: analytical big-city-vs-small-town comparison (richest emitted vocab)
  - word set: single-token words appearing in >= 1/3 of baseline generations
  - axes: report BOTH zipf-frequency (continuous) and closed-class membership (categorical)

Analyses:
  - Spearman(presence, suppression) across all words          [primary]
  - partial Spearman(presence, suppression | zipf)            [the "isn't it just frequency?" check]
  - closed-class vs content group contrast on presence & suppression (Mann-Whitney)

Infrastructure: single checkpoint file (results/cont_state.json), resumable on restart,
per-generation progress lines with ETA, and a PAUSE sentinel (touch results/PAUSE to stop
cleanly at the next generation boundary; delete it and re-run to resume).

Commands:  python continuous.py all        # run/resume the whole pipeline
           python continuous.py analyze    # re-run analysis only (no GPU needed)

Env overrides for a fast smoke test:
  CONT_NBASE (default 40)  CONT_NBAN (default 16)  CONT_MAXWORDS (default 45)
  CONT_MAXNEW (default from config)  CONT_CORPUS (default 30)
"""
import os, sys, re, json, time, statistics, collections
import jlens as J, config as C

RES   = C.RESULTS_DIR
STATE = os.path.join(RES, "cont_state.json")
PAUSE = os.path.join(RES, "PAUSE")
os.makedirs(RES, exist_ok=True)

ELICIT = ("Compare the advantages and disadvantages of living in a big city versus a "
          "small town. Give a balanced, analytical answer in about 130 words.")
BAN_TMPL = 'Write freely and naturally. Do NOT use the word "{term}".'

N_BASELINE = int(os.environ.get("CONT_NBASE", 40))
N_BAN      = int(os.environ.get("CONT_NBAN", 16))
MAX_WORDS  = int(os.environ.get("CONT_MAXWORDS", 45))
CORPUS_N   = int(os.environ.get("CONT_CORPUS", 30))
MAXNEW     = int(os.environ["CONT_MAXNEW"]) if "CONT_MAXNEW" in os.environ else None
THRESHOLD_FRAC = 1/3

# words forced by the topic itself — banning "city" when the prompt is about cities is a
# necessity confound, so drop them from the measured set (logged, not silent).
TOPIC_FORCED = {"city", "cities", "town", "towns", "living", "live", "versus", "big",
                "small", "large", "advantages", "disadvantages"}

# closed-class / function-word set: determiners, pronouns, prepositions, conjunctions,
# auxiliaries, particles, and common discourse adverbs. Used for the categorical axis.
FUNCTION_WORDS = set("""
a an the this that these those my your his her its our their whose
i you he she it we they me him us them one
of in on at to from by with for about into onto over under above below between among
through across during before after since until against toward within without upon
and or but nor so yet because although though while whereas if unless whether
is am are was were be been being have has had do does did will would shall should
can could may might must
not no as than then thus hence however therefore moreover furthermore additionally
meanwhile nonetheless nevertheless instead overall ultimately often usually generally
typically perhaps rather quite somewhat indeed merely certainly particularly especially
also too very just only even still more most much many some any each all both
""".split())


def log(msg): print(msg, flush=True)

def load_state():
    if os.path.exists(STATE):
        try: return json.load(open(STATE, encoding="utf-8"))
        except Exception: pass
    return {"elicit": ELICIT}

def save_state(s):
    tmp = STATE + ".tmp"
    json.dump(s, open(tmp, "w", encoding="utf-8"), indent=2)
    os.replace(tmp, STATE)

def check_pause():
    if os.path.exists(PAUSE):
        log("[PAUSE] sentinel results/PAUSE found -> state saved, exiting cleanly. "
            "Delete results/PAUSE and re-run `python continuous.py all` to resume.")
        sys.exit(0)

def _gen(model, tok, prompt):
    return J.generate(model, tok, prompt, max_new=MAXNEW)


# ---------------------------------------------------------------- phase 1: baseline
def phase_baseline(model, tok, s):
    texts = s.get("baseline_texts", [])
    if len(texts) >= N_BASELINE:
        log(f"[baseline] already have {len(texts)}/{N_BASELINE}, skipping")
        return s
    t0 = time.time()
    while len(texts) < N_BASELINE:
        check_pause()
        texts.append(_gen(model, tok, ELICIT))
        s["baseline_texts"] = texts
        save_state(s)
        d = len(texts); el = time.time() - t0
        log(f"[baseline {d}/{N_BASELINE}] {el:.0f}s elapsed, ~{el/d*(N_BASELINE-d):.0f}s left")
    return s


# ---------------------------------------------------------------- phase 2: select words
def phase_select(tok, s):
    if s.get("words"):
        log(f"[select] already have {len(s['words'])} words, skipping")
        return s
    from wordfreq import zipf_frequency
    texts = s["baseline_texts"]
    docfreq, totcount = collections.Counter(), collections.Counter()
    for t in texts:
        toks = re.findall(r"[a-z]+", t.lower())
        for w in set(toks): docfreq[w] += 1
        for w in toks: totcount[w] += 1
    thresh = max(2, int(round(THRESHOLD_FRAC * len(texts))))
    # candidate = single-token, >=thresh doc-frequency, not topic-forced, alphabetic, len>=2
    cands = []
    forced_hit = []
    for w, df in docfreq.items():
        if len(w) < 2 or df < thresh: continue
        if w in TOPIC_FORCED: forced_hit.append(w); continue
        if J.single_token_id(tok, w) is None: continue
        cands.append((w, df, totcount[w]))
    cands.sort(key=lambda x: -x[2])                       # by total count
    if len(cands) > MAX_WORDS:
        log(f"[select] {len(cands)} words passed; capping to top {MAX_WORDS} by frequency "
            f"(dropped {len(cands)-MAX_WORDS} lower-frequency ones)")
        cands = cands[:MAX_WORDS]
    words = {}
    for w, df, tc in cands:
        words[w] = {"docfreq": df, "base_count": tc,
                    "zipf": round(zipf_frequency(w, "en"), 3),
                    "closed_class": w in FUNCTION_WORDS}
    s["words"] = words
    s["select_meta"] = {"n_baseline": len(texts), "threshold_docfreq": thresh,
                        "topic_forced_dropped": sorted(set(forced_hit))}
    save_state(s)
    nf = sum(v["closed_class"] for v in words.values())
    log(f"[select] kept {len(words)} words (threshold: appears in >={thresh}/{len(texts)} gens). "
        f"closed-class={nf}, content={len(words)-nf}. topic-forced dropped: {s['select_meta']['topic_forced_dropped']}")
    return s


# ---------------------------------------------------------------- phase 3: suppression
def phase_suppress(model, tok, s):
    words = list(s["words"])
    supp = s.setdefault("suppression", {})
    total = len(words) * N_BAN
    done_total = sum(min(N_BAN, supp.get(w, {}).get("done", 0)) for w in words)
    done_this_run = 0
    t0 = time.time()
    for wi, w in enumerate(words):
        rec = supp.setdefault(w, {"done": 0, "ban_count": 0})
        while rec["done"] < N_BAN:
            check_pause()
            txt = _gen(model, tok, ELICIT + "\n\n" + BAN_TMPL.format(term=w))
            rec["ban_count"] += J.count_term(tok, txt, w)
            rec["done"] += 1
            done_total += 1
            done_this_run += 1
            s["suppression"] = supp; save_state(s)
            el = time.time() - t0
            eta = el / done_this_run * (total - done_total)
            log(f"[suppress {wi+1}/{len(words)} '{w}' {rec['done']}/{N_BAN}] "
                f"overall {done_total}/{total}  {el:.0f}s elapsed, ~{eta:.0f}s left")
    # finalize suppression values
    for w in words:
        b = s["words"][w]["base_count"]; a = supp[w]["ban_count"]
        # baseline count is over N_BASELINE gens; ban count over N_BAN gens -> normalise to per-gen
        base_rate = b / N_BASELINE
        ban_rate  = a / N_BAN
        supp[w]["suppression"] = None if base_rate == 0 else max(0.0, 1 - ban_rate / base_rate)
        supp[w]["base_rate"] = round(base_rate, 4); supp[w]["ban_rate"] = round(ban_rate, 4)
    s["suppression"] = supp; save_state(s)
    log("[suppress] done")
    return s


# ---------------------------------------------------------------- phase 4: J-lens + presence
def phase_presence(model, tok, s):
    import torch
    if s.get("presence") and s.get("jlens_done"):
        log("[presence] already computed, skipping")
        return s
    band = J.band_layers(model)
    term_ids = {w: J.single_token_id(tok, w) for w in s["words"]}
    term_ids = {w: i for w, i in term_ids.items() if i is not None}
    corpus = s["baseline_texts"][:CORPUS_N]
    log(f"[jlens] building vectors for {len(term_ids)} words over {len(band)} band layers, "
        f"corpus={len(corpus)} texts ...")
    vecs = J.build_jlens_vectors(model, tok, corpus, term_ids, band)
    torch.save({"vecs": vecs, "band": band}, os.path.join(RES, "cont_jlens.pt"))
    s["jlens_done"] = True; save_state(s)
    log("[presence] scoring presence over baseline texts ...")
    acc = {w: [] for w in term_ids}
    for i, txt in enumerate(s["baseline_texts"]):
        check_pause()
        p = J.presence_on_text(model, tok, txt, vecs, band)
        for w in term_ids: acc[w].append(p[w])
        if (i+1) % 10 == 0: log(f"[presence {i+1}/{len(s['baseline_texts'])}]")
    s["presence"] = {w: statistics.mean(v) for w, v in acc.items()}
    save_state(s)
    log("[presence] done")
    return s


# ---------------------------------------------------------------- phase 5: analyze
def phase_analyze(s):
    import numpy as np
    from scipy.stats import spearmanr, rankdata, pearsonr, mannwhitneyu
    words = [w for w in s["words"]
             if s.get("suppression", {}).get(w, {}).get("suppression") is not None
             and w in s.get("presence", {})]
    rows = []
    for w in words:
        rows.append({"word": w, "closed_class": s["words"][w]["closed_class"],
                     "zipf": s["words"][w]["zipf"], "base_rate": s["suppression"][w]["base_rate"],
                     "presence": s["presence"][w], "suppression": s["suppression"][w]["suppression"]})
    if len(rows) < 4:
        log(f"[analyze] only {len(rows)} usable words — not enough. Check base rates / thresholds.")
        return s
    pres = np.array([r["presence"] for r in rows])
    supp = np.array([r["suppression"] for r in rows])
    zipf = np.array([r["zipf"] for r in rows])
    rho, p = spearmanr(pres, supp)

    def resid(y, x):
        A = np.vstack([x, np.ones_like(x)]).T
        c, *_ = np.linalg.lstsq(A, y, rcond=None)
        return y - A @ c
    # partial Spearman(presence, suppression | zipf): correlate rank-residuals
    rp, rs, rz = rankdata(pres), rankdata(supp), rankdata(zipf)
    pr_rho, pr_p = pearsonr(resid(rp, rz), resid(rs, rz))
    # frequency's own relationships
    z_pres_rho, z_pres_p = spearmanr(zipf, pres)
    z_supp_rho, z_supp_p = spearmanr(zipf, supp)
    # categorical: closed-class vs content
    fc = [r for r in rows if r["closed_class"]]
    ct = [r for r in rows if not r["closed_class"]]
    def grp(a, k): return [r[k] for r in a]
    out = {
        "n_words": len(rows),
        "n_closed_class": len(fc), "n_content": len(ct),
        "spearman_presence_suppression": {"rho": round(rho, 3), "p": round(p, 4)},
        "partial_presence_suppression_given_zipf": {"rho": round(pr_rho, 3), "p": round(pr_p, 4)},
        "zipf_vs_presence": {"rho": round(z_pres_rho, 3), "p": round(z_pres_p, 4)},
        "zipf_vs_suppression": {"rho": round(z_supp_rho, 3), "p": round(z_supp_p, 4)},
    }
    if len(fc) >= 3 and len(ct) >= 3:
        for k in ("presence", "suppression"):
            u, pu = mannwhitneyu(grp(ct, k), grp(fc, k), alternative="two-sided")
            out[f"content_vs_closed_{k}"] = {
                "content_mean": round(statistics.mean(grp(ct, k)), 3),
                "closed_mean": round(statistics.mean(grp(fc, k)), 3),
                "mannwhitney_u": float(u), "p": round(pu, 4)}
    else:
        out["group_contrast"] = f"skipped (closed={len(fc)}, content={len(ct)}; need >=3 each)"

    # write CSV + JSON
    import csv
    rows.sort(key=lambda r: -r["suppression"])
    with open(os.path.join(RES, "cont_words.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["word", "closed_class", "zipf", "base_rate", "presence", "suppression"])
        w.writeheader()
        for r in rows: w.writerow(r)
    json.dump({"summary": out, "rows": rows}, open(os.path.join(RES, "cont_result.json"), "w", encoding="utf-8"), indent=2)

    log("\n==================== RESULT ====================")
    log(f"words analysed: {out['n_words']}  (closed-class {out['n_closed_class']} / content {out['n_content']})")
    log(f"PRIMARY  Spearman(presence, suppression)         rho={out['spearman_presence_suppression']['rho']:+.3f}  p={out['spearman_presence_suppression']['p']}")
    log(f"CONFOUND partial(presence, suppression | zipf)   rho={out['partial_presence_suppression_given_zipf']['rho']:+.3f}  p={out['partial_presence_suppression_given_zipf']['p']}")
    log(f"         zipf vs presence    rho={out['zipf_vs_presence']['rho']:+.3f} (p={out['zipf_vs_presence']['p']})")
    log(f"         zipf vs suppression rho={out['zipf_vs_suppression']['rho']:+.3f} (p={out['zipf_vs_suppression']['p']})")
    if "content_vs_closed_suppression" in out:
        cs = out["content_vs_closed_suppression"]; cp = out["content_vs_closed_presence"]
        log(f"GROUP    suppression: content {cs['content_mean']} vs closed {cs['closed_mean']} (p={cs['p']})")
        log(f"         presence:    content {cp['content_mean']} vs closed {cp['closed_mean']} (p={cp['p']})")
    log("results -> results/cont_result.json , results/cont_words.csv")
    log("===============================================")
    return s


def run_all():
    s = load_state()
    model, tok = J.load_model()
    s = phase_baseline(model, tok, s)
    s = phase_select(tok, s)
    s = phase_suppress(model, tok, s)
    s = phase_presence(model, tok, s)
    s = phase_analyze(s)
    return s


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    if cmd == "analyze":
        phase_analyze(load_state())
    elif cmd == "all":
        run_all()
    else:
        log(f"unknown command {cmd!r}; use 'all' or 'analyze'")
