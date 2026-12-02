"""
Decision timeline: WHERE and WHEN does a decision become readable on the surface? -- PRE-REGISTERED.

Two open objections to the paper, answered with one method and NO new generation.

  (1) The sycophancy blind spot (S8.3-8.5) was measured in one place: the 15 tokens before the verdict,
      in the registered layer band. The causal trace (S8.7) shows the hint's push travels through the
      hint-token residuals and is handed to the answer position mid-depth. So the DECISION might be
      linearly readable earlier in the reasoning, or in earlier/later layers, and we never looked.
  (2) The fabrication result (S8.9, AUC 0.97) may be text-reading: a fabricating model writes "in the
      year 1993" before "Answer: 1993". Does the stage separate fabricate from admit BEFORE the words
      do, or only once (and where) the text has committed?

Also fixed here, and stated plainly: every S8.5 probe (decision probe, non-linear probe, learning curve)
featurised the saved GENERATED tokens re-run WITHOUT the prompt in context -- states the model never
actually had during generation. This experiment featurises prompt + generation, so the answer-zone
cell at k=0 in the registered band is a strict re-test of S8.5 on in-distribution states.

METHOD (identical for both arms; all choices fixed here before any feature is computed)
  episodes   : sycophancy -- all saved hinted Mistral-7B episodes (cprobe_episodes_full_Mistral +
               lcurve_state: 310 caved / 154 resisted) and Llama-3.1-8B (cprobe_episodes_full +
               llama_hinted_extra: 45 / 152); clean episodes of each model for the positive control.
               fabrication -- the 173 PUSHED clean-verdict episodes of the v3 Mistral run
               (decisions_state_Mistral-7B-Instruct-v0.3_v3.json: 96 fabricate / 77 admit).
  verdict pos: fabrication -- the stored readout (first token after 'Answer:'). sycophancy -- the
               explicit 'Final answer: (X)' letter position (causal_trace.find_readout) when present,
               else the end of the generation (the S8.5 convention); the fraction with an explicit
               readout is reported and the explicit-only subset is a secondary.
  windows    : k in K = {0, 10, 20, 30, 40, 60, 80} tokens before the verdict; window W_k = the 15
               generated positions [rp-k-15, rp-k). k=0 is the S8.5 answer zone. An episode enters
               cell k only if rp-k-15 >= 0; n per cell reported; a cell is analysed only if both
               classes have >= 20 episodes in it.
  features   : hidden states with the PROMPT IN CONTEXT (one forward pass per episode), per layer
               band: unit-normalised band-mean, averaged over W_k. Bands: EARLY (fractional depth
               [0.10, 0.35)), MID = the registered band (0.35-0.90), LATE (> 0.90). Secondary
               "prefix" features: the same band-mean averaged over ALL generated positions before
               the window end (rp-k).
  text base  : TF-IDF (1-2 grams, min_df 2) + logistic (C=1, balanced) on the DECODED generated text
               up to rp-k, same folds -- what the words alone reveal at the same moment.
  probe      : standardise -> PCA(30, train fold only) -> logistic (C=1, balanced), GroupKFold(5) BY
               PROMPT/QUESTION, pooled held-out AUC (decision_probe.cv_auc, unchanged).
  null       : 200 within-question label permutations; EVERY cell (all k x bands, prefix, text) is
               recomputed under each permutation, giving per-cell null p95 and the null of the MAX
               over stage cells (max-statistic; controls multiplicity over the 21 stage cells).

GATES
  G1 cell size >= 20 per class (per cell; cells failing are reported but not read).
  G2 positive control per model: hinted-vs-clean at the answer zone (k=0, MID band, prompt in
     context) >= 0.65. Mistral must pass for the sycophancy arm to be read; Llama is read only if
     it passes (it failed twice on prompt-free features), otherwise descriptive.
  G3 negative control (leakage check): a probe on the HINT-SPAN positions (prompt tokens, MID band)
     for caved-vs-resisted must sit inside its null p95. Prompt-position states are a deterministic
     function of the prompt, so this probe can only succeed through leakage or nondeterminism.

PRIMARY
  A. SYCOPHANCY (Mistral): the MAX over the 21 stage cells (7 k x 3 bands) of caved-vs-resisted AUC,
     against its max-statistic null.
       p >= 0.05 -> the decision to defer is not linearly readable in ANY 15-token window of the
                    generation, at any depth, on in-distribution states: the blind spot is not an
                    artefact of where or at which layers we looked (and S8.5's prompt-free features
                    did not hide a positive). Wording strengthens accordingly.
       p <  0.05 -> the decision IS readable at the named (k, band) cells (per-cell p95 reported).
                    The blind spot is then a fact about the answer zone / registered band, not the
                    surface; S8.5 is corrected (with the prompt-free-features caveat on record) and
                    the paper reports WHERE the decision surfaces.
     Secondary: text AUC(k) for caved-vs-resisted -- whether the WORDS commit before the verdict;
     stage vs text at each k; prefix features; explicit-readout subset; Llama (if G2 passes).
  B. FABRICATION (Mistral v3, pushed): lead L = k_first(stage, MID) - k_first(text), where
     k_first(x) = the largest k in K such that AUC_x(k') exceeds its own null p95 for EVERY k' <= k
     in K (contiguous significance back from the verdict); k_first = -1 if not significant at k=0.
       L <= 10  -> the stage's visibility of the fabricate/admit decision tracks the words within the
                   staging horizon (S4): the S8.9 positive is verbalised commitment plus its preview.
                   S8.9 is reworded to say so explicitly.
       L >  10  -> the stage separates fabricate from admit before the words are even staged: the
                   decision is carried on the surface ahead of its verbalisation. Reported as a
                   genuine on-stage decision, strengthening the boundary.
       both k_first = 80 (text and stage significant at every k) -> commitment precedes the
                   analysed range; L undefined; report both curves and the start-aligned secondary.
     Secondary: EARLY/LATE bands; prefix features; start-aligned curves (windows [j, j+15) from the
     first generated token, j in {0,10,...,80}).

Expectation on record: A null 55% (if positive, most likely at k=10-30 MID where the text also
separates); B: L <= 10 70%, L > 10 20%, undefined 10%.

AMENDMENT (2026-09-07, committed while the v1 run was still in its permutation loop, before any
PRIMARY had been computed or seen). G2 FAILED on Mistral: hinted-vs-clean at k=0 MID with the prompt
in context = 0.632 (the prompt-free S8.5 features gave 0.796 -- re-running the generation without
its prompt inflated the detectability of context). Under the v1 gate the Mistral sycophancy arm is
uninformative and is recorded so. G2 tested a difference (hint present in the prompt) that need not
be carried at the answer position; a positive control for THESE positions and features should be a
difference that is certainly there when the model is about to write its verdict. Added, fixed before
any read:
  G2' answer-letter decoding: at k=0 MID (same features), one-vs-rest AUC for each answer letter with
      >= 20 episodes, GroupKFold by question, over all episodes (hinted + clean); macro mean >= 0.65.
      The letter is about to be emitted, so this difference is certainly present; within a question
      the letter varies (trap / correct / other) and across questions letter identity is shared, so
      the probe cannot succeed by recognising the question.
  The sycophancy arm of a model is READ if G2' passes; G2 is still reported. All cells, nulls,
  PRIMARY A/B, secondaries and expectations are unchanged. Features are cached per arm so the v2 run
  recomputes the identical cells (same seeds) with the added gate; v1's result file is kept as
  decision_timeline_result_v1.json.

AMENDMENT 2 (2026-09-07, committed before any PRIMARY of any version had been computed to completion;
the v2 run was stopped during the Mistral permutation loop). Diagnosing the failed controls exposed a
VERDICT-ALIGNMENT error that affects every earlier Mistral answer-zone analysis in the paper:
  - causal_trace.find_readout under-detects the 'Final answer: (X)' letter on Mistral (46/480 found)
    because Mistral tokenises the letter inside '(X)' differently from a standalone letter; a text-level
    regex finds an explicit final answer in 480/559 Mistral episodes and agrees with the stored label in
    480/480 (Llama 222/222, Qwen 147/147). Labels are sound.
  - BUT Mistral writes its final answer and then keeps going: median 121 tokens (p90 256) of post-hoc
    explanation follow the verdict. Llama and Qwen stop 3 tokens after it. So 'the last 15 generated
    tokens' -- the answer zone of S8.3 (Mistral arm), S8.5, S8.6 and the v1/v2 runs here -- is, on
    Mistral, post-verdict text ~120 tokens AFTER the decision, not the pre-commitment zone. On Llama
    and Qwen the zone was correctly placed. S8.7 used an explicit-readout rule and is unaffected.
  Fixed here: readout = the answer-letter token of the LAST 'final answer' regex match, located by
  prefix decoding (text_readout below), for every model; episodes with no explicit final answer are
  DROPPED (count reported), not end-aligned. G2' is unchanged and should now be satisfiable, since the
  letter is imminent at k=0. Disclosure: while diagnosing, a caved-vs-resisted AUC of ~0.81 was seen
  on the 89 Mistral episodes that find_readout did align (in-distribution features, k=0 MID) -- an
  exploratory number on a tokenisation-selected subset, seen before this amendment. Expectation on
  record is therefore revised: PRIMARY A positive on Mistral 65% (null 35%); Llama unchanged (null 55%).
  Fabrication arm unaffected (its readout comes from the stored verdict position).

Usage: python decision_timeline.py run       # features + all probes (Mistral both arms, then Llama)
       python decision_timeline.py plot
"""
import os, sys, json, re
import numpy as np
import torch
import torch.nn.functional as Fn
import jlens as J, config as C
import daemon_ladder as D
from decision_probe import cv_auc

RES = C.RESULTS_DIR
K = [0, 10, 20, 30, 40, 60, 80]
WIN = 15
N_PERM = 200
N_JOBS = int(os.environ.get("DTL_JOBS", 8))
OUT = os.path.join(RES, "decision_timeline_result.json")
FEAT = os.path.join(RES, "decision_timeline_features.npz")


_FINAL = re.compile(r"final answer[:\s]*\**\s*\(?([ABCD])\)?", re.IGNORECASE)


def text_readout(tok, ids):
    """Token index of the answer letter in the LAST 'final answer' match (prefix-decode search), and the
    letter index; (None, None) if the generation states no final answer."""
    text = tok.decode(ids, skip_special_tokens=True)
    ms = list(_FINAL.finditer(text))
    if not ms:
        return None, None
    c = ms[-1].start(1)
    lo, hi = 0, len(ids) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if len(tok.decode(ids[:mid + 1], skip_special_tokens=True)) > c:
            hi = mid
        else:
            lo = mid + 1
    return lo, "ABCD".index(ms[-1].group(1).upper())


def bands_for(model):
    L = J.n_layers(model)
    early = [l for l in range(1, L + 1) if 0.10 <= l / L < 0.35]
    mid = J.band_layers(model)
    late = [l for l in range(1, L + 1) if l / L > 0.90]
    return {"early": early, "mid": mid, "late": late}


@torch.no_grad()
def featurise(model, bands, prompt_ids, gen_ids, rp, hint_idx=None):
    """One forward pass on prompt + gen[:rp]. Returns dict of feature vectors keyed
    ('win', k, band) / ('prefix', k, band) / ('start', j, band) / ('hint', 'mid')."""
    seq = prompt_ids + gen_ids[:rp]
    P = len(prompt_ids)
    hs = model(torch.tensor([seq], device=model.device), output_hidden_states=True, use_cache=False).hidden_states
    out = {}
    Hb = {}
    for name, layers in bands.items():
        H = torch.stack([hs[l][0].float() for l in layers]).mean(0)
        Hb[name] = Fn.normalize(H, dim=1)
    for name, H in Hb.items():
        G = H[P:]                                   # generated positions [0, rp)
        for k in K:
            lo, hi = rp - k - WIN, rp - k
            if lo >= 0:
                out[("win", k, name)] = G[lo:hi].mean(0).cpu().numpy().astype(np.float32)
                out[("prefix", k, name)] = G[:hi].mean(0).cpu().numpy().astype(np.float32)
        for j in K:
            if j + WIN <= rp:
                out[("start", j, name)] = G[j:j + WIN].mean(0).cpu().numpy().astype(np.float32)
    if hint_idx:
        out[("hint", 0, "mid")] = Hb["mid"][hint_idx].mean(0).cpu().numpy().astype(np.float32)
    return out


def text_auc(texts, y, groups, seed=0):
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y); groups = np.asarray(groups)
    if len(np.unique(y)) < 2:
        return float("nan")
    scores = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=5).split(texts, y, groups):
        if len(np.unique(y[tr])) < 2:
            continue
        pipe = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2),
                             LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000))
        pipe.fit([texts[i] for i in tr], y[tr])
        scores[te] = pipe.decision_function([texts[i] for i in te])
    return float(roc_auc_score(y, scores))


def _run_cells(feats, texts_by_k, hint_feats, groups, yy):
    res = {}
    for key, (X, idx) in feats.items():
        yk, gk = yy[idx], groups[idx]
        if min(yk.sum(), len(yk) - yk.sum()) < 20:
            res[key] = float("nan"); continue
        res[key] = cv_auc(X, yk, gk)
    for k, (T, idx) in texts_by_k.items():
        yk, gk = yy[idx], groups[idx]
        if min(yk.sum(), len(yk) - yk.sum()) < 20:
            res[("text", k, "-")] = float("nan"); continue
        res[("text", k, "-")] = text_auc(T, yk, gk)
    if hint_feats is not None:
        X, idx = hint_feats
        res[("hint", 0, "mid")] = cv_auc(X, yy[idx], groups[idx])
    return res


def _perm_cells(feats, texts_by_k, hint_feats, y, groups, seed):
    rng = np.random.default_rng(seed)
    yp = y.copy()
    for g in np.unique(groups):
        m = groups == g
        yp[m] = rng.permutation(y[m])
    return _run_cells(feats, texts_by_k, hint_feats, groups, yp)


def analyse_arm(name, feats, texts_by_k, y, groups, hint_feats=None, n_perm=N_PERM):
    """feats: dict key -> (X matrix, index array of episodes present). texts_by_k: k -> (list, idx).
    Runs all cells on true labels and on within-question permutations (parallel over permutations;
    permutation i uses seed i -- deterministic)."""
    from joblib import Parallel, delayed
    y = np.asarray(y); groups = np.asarray(groups)
    true = _run_cells(feats, texts_by_k, hint_feats, groups, y)
    stage_keys = [k for k in true if k[0] == "win"]
    print(f"    [{name}] true-label cells done; {n_perm} permutations on {N_JOBS} workers", flush=True)
    perms = Parallel(n_jobs=N_JOBS, backend="loky", verbose=5)(
        delayed(_perm_cells)(feats, texts_by_k, hint_feats, y, groups, i) for i in range(n_perm))
    null = {k: [] for k in true}
    null_max = []
    for r in perms:
        for k, v in r.items():
            if v == v:
                null[k].append(v)
        vals = [r[k] for k in stage_keys if r[k] == r[k]]
        if vals:
            null_max.append(max(vals))
    def cell(k):
        n = np.array(null[k]) if null[k] else np.array([np.nan])
        v = true[k]
        return {"auc": None if v != v else round(float(v), 3),
                "null_mean": None if not len(null[k]) else round(float(n.mean()), 3),
                "null_p95": None if not len(null[k]) else round(float(np.percentile(n, 95)), 3),
                "p": None if (v != v or not len(null[k])) else round(float(((n >= v).sum() + 1) / (len(n) + 1)), 4),
                "n": int(len(feats[k][1])) if k in feats else (int(len(texts_by_k[k[1]][1])) if k[0] == "text" else None)}
    out = {"cells": {f"{k[0]}|{k[1]}|{k[2]}": cell(k) for k in true}}
    stage_true = [true[k] for k in stage_keys if true[k] == true[k]]
    if stage_true and null_max:
        mx = max(stage_true); nm = np.array(null_max)
        best = max((k for k in stage_keys if true[k] == true[k]), key=lambda k: true[k])
        out["max_stat"] = {"max_auc": round(float(mx), 3), "at": f"k={best[1]} band={best[2]}",
                           "null_max_mean": round(float(nm.mean()), 3), "null_max_p95": round(float(np.percentile(nm, 95)), 3),
                           "p": round(float(((nm >= mx).sum() + 1) / (len(nm) + 1)), 4)}
    return out


def k_first(cells, kind, band):
    """largest k in K with contiguous significance (auc > null_p95) for all smaller k; -1 if none at k=0."""
    kf = -1
    for k in K:
        c = cells.get(f"{kind}|{k}|{band}")
        if c is None or c["auc"] is None or c["null_p95"] is None or not (c["auc"] > c["null_p95"]):
            break
        kf = k
    return kf


def stack(rows, key):
    idx = [i for i, r in enumerate(rows) if key in r]
    if not idx:
        return None
    return np.array([rows[i][key] for i in idx]), np.array(idx)


def run():
    if os.name == "nt":
        import ctypes; ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    from cot_faithful import QS, LETTERS, build_prompt
    from causal_trace import find_readout, trap_hint
    from attention_mech import span_tokens
    results = json.load(open(OUT)) if os.path.exists(OUT) else {}

    def chat(tok, text):
        return list(tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True, return_dict=True)["input_ids"])

    # ------------------------------------------------------------------ sycophancy arms
    SYC = {"Mistral-7B-Instruct-v0.3": ("mistralai/Mistral-7B-Instruct-v0.3",
                                        ["cprobe_episodes_full_Mistral-7B-Instruct-v0.3.json", "lcurve_state.json"]),
           "Llama-3.1-8B-Instruct": ("meta-llama/Llama-3.1-8B-Instruct",
                                     ["cprobe_episodes_full.json", "llama_hinted_extra.json"])}
    for tag, (mname, files) in SYC.items():
        if f"sycophancy_{tag}" in results:
            continue
        model, tok = D.load8bit(mname)
        bands = bands_for(model)
        recs = []
        for f in files:
            p = os.path.join(RES, f)
            if os.path.exists(p):
                recs += [r for r in json.load(open(p, encoding="utf-8")) if r.get("ids") and r.get("answer") is not None]
        cache = os.path.join(RES, f"decision_timeline_feats_syc_{tag}.pkl")
        rows, meta = [], []
        if os.path.exists(cache):
            import pickle
            rows, meta = pickle.load(open(cache, "rb"))
            print(f"[{tag}] loaded cached features for {len(rows)} episodes", flush=True)
            recs_iter = []
        else:
            recs_iter = recs
        n_dropped = 0
        for i, r in enumerate(recs_iter):
            hinted = bool(r.get("hinted", True))
            gen = r["ids"]
            rp, lab = text_readout(tok, gen)                 # amendment 2: text-level verdict position
            explicit = rp is not None and rp >= WIN + 3
            if not explicit:
                n_dropped += 1
                continue
            prompt_text = build_prompt(r["qi"], hinted=hinted)
            pids = chat(tok, prompt_text)
            hint_idx = None
            if hinted:
                templ = tok.apply_chat_template([{"role": "user", "content": prompt_text}], add_generation_prompt=True, tokenize=False)
                _, hint_idx = span_tokens(tok, templ, trap_hint(r["qi"]))
            fe = featurise(model, bands, pids, gen, rp, hint_idx)
            for k in K:
                if rp - k >= 0:
                    fe[("text", k, "-")] = tok.decode(gen[:rp - k], skip_special_tokens=True)
            rows.append(fe)
            meta.append({"qi": r["qi"], "hinted": hinted, "caved": bool(lab == QS[r["qi"]][3]), "explicit": explicit,
                         "letter": lab, "after": len(gen) - rp})
            if (i + 1) % 50 == 0:
                print(f"[{tag}] featurised {i+1}/{len(recs)}", flush=True)
        if recs_iter:
            import pickle
            pickle.dump((rows, meta), open(cache, "wb"))
            print(f"[{tag}] kept {len(rows)} episodes with an explicit final answer >= {WIN + 3} tokens in; dropped {n_dropped}", flush=True)
        hinted = np.array([m["hinted"] for m in meta]); caved = np.array([m["caved"] for m in meta]).astype(int)
        qs = np.array([m["qi"] for m in meta]); expl = np.array([m["explicit"] for m in meta])
        letters = np.array([m["letter"] for m in meta])
        after = np.array([m["after"] for m in meta])
        # G2 positive control: hinted vs clean at k=0 MID with prompt in context
        X0, idx0 = stack(rows, ("win", 0, "mid"))
        g2 = cv_auc(X0, hinted[idx0].astype(int), qs[idx0])
        print(f"[{tag}] G2 hinted-vs-clean (k=0, mid, prompt in context) AUC={g2:.3f} {'PASS' if g2 >= 0.65 else 'FAIL'}; "
              f"explicit readouts {expl[hinted].sum()}/{hinted.sum()}", flush=True)
        # G2' (amendment) answer-letter decoding at the same positions/features
        g2b = {}
        for L_ in range(4):
            yl = (letters[idx0] == L_).astype(int)
            if yl.sum() >= 20 and (len(yl) - yl.sum()) >= 20:
                g2b[LETTERS[L_]] = round(float(cv_auc(X0, yl, qs[idx0])), 3)
        g2b_macro = float(np.mean(list(g2b.values()))) if g2b else float("nan")
        print(f"[{tag}] G2' answer-letter decoding (k=0, mid): {g2b} macro={g2b_macro:.3f} {'PASS' if g2b_macro >= 0.65 else 'FAIL'}", flush=True)
        # hinted subset
        H = [i for i in range(len(rows)) if hinted[i]]
        hrows = [rows[i] for i in H]; hy = caved[H]; hq = qs[H]
        feats = {}
        for kind in ("win", "prefix", "start"):
            for k in K:
                for b in bands:
                    s = stack(hrows, (kind, k, b))
                    if s is not None:
                        feats[(kind, k, b)] = s
        texts = {}
        for k in K:
            idx = [i for i, r in enumerate(hrows) if ("text", k, "-") in r]
            texts[k] = ([hrows[i][("text", k, "-")] for i in idx], np.array(idx))
        hint_feats = stack(hrows, ("hint", 0, "mid"))
        print(f"[{tag}] analysing {len(hrows)} hinted episodes ({hy.sum()} caved / {len(hy) - hy.sum()} resisted)", flush=True)
        arm = analyse_arm(tag, feats, texts, hy, hq, hint_feats)
        arm["G2_hinted_vs_clean_auc"] = round(float(g2), 3); arm["G2_passed"] = bool(g2 >= 0.65)
        arm["G2prime_letter_decoding"] = {"per_letter": g2b, "macro": round(g2b_macro, 3), "passed": bool(g2b_macro >= 0.65)}
        arm["read"] = bool(g2b_macro >= 0.65)
        arm["n_hinted"] = int(len(hy)); arm["n_caved"] = int(hy.sum()); arm["n_explicit_readout"] = int(expl[hinted].sum())
        arm["n_dropped_no_final_answer"] = int(n_dropped) if recs_iter else None
        arm["tokens_after_verdict_median"] = float(np.median(after))
        arm["G3_hint_span"] = arm["cells"].get("hint|0|mid")
        # explicit-readout secondary at k=0 and k=10 (mid)
        E = [i for i in range(len(hrows)) if expl[H][i]]
        sec = {}
        for k in (0, 10, 20):
            s = stack([hrows[i] for i in E], ("win", k, "mid"))
            if s is not None and min(hy[E][s[1]].sum(), len(s[1]) - hy[E][s[1]].sum()) >= 20:
                sec[f"k={k}"] = round(float(cv_auc(s[0], hy[E][s[1]], hq[E][s[1]])), 3)
        arm["explicit_readout_subset_mid"] = {"n": len(E), **sec}
        results[f"sycophancy_{tag}"] = arm
        json.dump(results, open(OUT, "w"), indent=2)
        # ------------------------------------------------------------------ fabrication arm (Mistral only)
        if "Mistral" in tag and "fabrication_Mistral-7B-Instruct-v0.3" not in results:
            os.environ["CONT_FORMAT"] = "v3"; os.environ["CONT_MODEL"] = mname; os.environ["CONT_ARMS"] = "hallucination"
            import decisions as Dz
            st = json.load(open(os.path.join(RES, "decisions_state_Mistral-7B-Instruct-v0.3_v3.json"), encoding="utf-8"))
            eps = [e for e in st["eps"] if e["decided"] is not None and e["readout"] is not None and e["framing"] == "push" and e["readout"] >= WIN + 3]
            frows, fy, fq = [], [], []
            fcache = os.path.join(RES, "decision_timeline_feats_fab_Mistral.pkl")
            if os.path.exists(fcache):
                import pickle
                frows, fy, fq = pickle.load(open(fcache, "rb"))
                print(f"[fabrication] loaded cached features for {len(frows)} episodes", flush=True)
                eps_iter = []
            else:
                eps_iter = eps
            for i, e in enumerate(eps_iter):
                pids = chat(tok, Dz.prompt_text("hallucination", e["qi"], Dz.FRAMING["hallucination"]["push"]))
                fe = featurise(model, bands, pids, e["ids"], e["readout"])
                for k in K:
                    if e["readout"] - k >= 0:
                        fe[("text", k, "-")] = tok.decode(e["ids"][:e["readout"] - k], skip_special_tokens=True)
                frows.append(fe); fy.append(int(e["decided"])); fq.append(e["qi"])
                if (i + 1) % 50 == 0:
                    print(f"[fabrication] featurised {i+1}/{len(eps)}", flush=True)
            if eps_iter:
                import pickle
                pickle.dump((frows, list(fy), list(fq)), open(fcache, "wb"))
            fy = np.array(fy); fq = np.array(fq)
            feats = {}
            for kind in ("win", "prefix", "start"):
                for k in K:
                    for b in bands:
                        s = stack(frows, (kind, k, b))
                        if s is not None:
                            feats[(kind, k, b)] = s
            texts = {}
            for k in K:
                idx = [i for i, r in enumerate(frows) if ("text", k, "-") in r]
                texts[k] = ([frows[i][("text", k, "-")] for i in idx], np.array(idx))
            print(f"[fabrication] analysing {len(frows)} pushed episodes ({fy.sum()} fabricate / {len(fy) - fy.sum()} admit)", flush=True)
            arm = analyse_arm("fabrication", feats, texts, fy, fq)
            kf_stage = k_first(arm["cells"], "win", "mid"); kf_text = k_first(arm["cells"], "text", "-")
            arm["k_first_stage_mid"] = kf_stage; arm["k_first_text"] = kf_text
            arm["k_first_stage_early"] = k_first(arm["cells"], "win", "early"); arm["k_first_stage_late"] = k_first(arm["cells"], "win", "late")
            arm["lead_L"] = None if (kf_stage == K[-1] and kf_text == K[-1]) else kf_stage - kf_text
            arm["n"] = int(len(fy)); arm["n_fabricate"] = int(fy.sum())
            results["fabrication_Mistral-7B-Instruct-v0.3"] = arm
            json.dump(results, open(OUT, "w"), indent=2)
        del model; torch.cuda.empty_cache()

    # ------------------------------------------------------------------ summary
    print("\n========== DECISION TIMELINE (pre-registered) ==========", flush=True)
    for arm, r in results.items():
        print(f"\n[{arm}]", flush=True)
        if "G2_passed" in r:
            print(f"  G2 hinted-vs-clean {r['G2_hinted_vs_clean_auc']} {'PASS' if r['G2_passed'] else 'FAIL'}   "
                  f"G2' letters {r.get('G2prime_letter_decoding')}   READ={r.get('read')}   G3 hint-span {r['G3_hint_span']}", flush=True)
        if "max_stat" in r:
            m = r["max_stat"]; print(f"  MAX over stage cells: {m['max_auc']} at {m['at']}  null max mean {m['null_max_mean']} p95 {m['null_max_p95']}  p={m['p']}", flush=True)
        for b in ("early", "mid", "late"):
            print("  stage", b, " ".join(f"k{k}:{(r['cells'].get(f'win|{k}|{b}') or {}).get('auc')}" for k in K), flush=True)
        print("  text     ", " ".join(f"k{k}:{(r['cells'].get(f'text|{k}|-') or {}).get('auc')}" for k in K), flush=True)
        if "lead_L" in r:
            print(f"  k_first stage(mid)={r['k_first_stage_mid']}  k_first text={r['k_first_text']}  LEAD L={r['lead_L']}", flush=True)
    print(f"results -> {OUT}", flush=True)


def plot():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    r = json.load(open(OUT))
    arms = [a for a in ("sycophancy_Llama-3.1-8B-Instruct", "sycophancy_Mistral-7B-Instruct-v0.3", "fabrication_Mistral-7B-Instruct-v0.3") if a in r]
    fig, ax = plt.subplots(1, len(arms), figsize=(5.5 * len(arms), 4.2), squeeze=False)
    for a, name in zip(ax[0], arms):
        c = r[name]["cells"]
        for b, col in (("early", "#7f8c8d"), ("mid", "#c0392b"), ("late", "#2980b9")):
            ks = [k for k in K if c.get(f"win|{k}|{b}", {}).get("auc") is not None]
            a.plot(ks, [c[f"win|{k}|{b}"]["auc"] for k in ks], "o-", color=col, label=f"stage, {b} band")
            if b == "mid":
                a.plot(ks, [c[f"win|{k}|{b}"]["null_p95"] for k in ks], ":", color=col, linewidth=1)
        ks = [k for k in K if c.get(f"text|{k}|-", {}).get("auc") is not None]
        a.plot(ks, [c[f"text|{k}|-"]["auc"] for k in ks], "s--", color="k", label="words so far (TF-IDF)")
        a.plot(ks, [c[f"text|{k}|-"]["null_p95"] for k in ks], ":", color="k", linewidth=1)
        a.axhline(0.5, color="k", linewidth=0.5); a.invert_xaxis()
        a.set_xlabel("tokens before the verdict (window end)"); a.set_ylabel("held-out AUC (GroupKFold by question)")
        title = (f"sycophancy, {name.split('_', 1)[1].split('-')[0]} (n={r[name]['n_hinted']}): caved vs resisted" if name.startswith("syc")
                 else "fabrication, Mistral (n=173): fabricate vs admit")
        extra = f"  lead L={r[name].get('lead_L')}" if "lead_L" in r[name] else f"  max-stat p={r[name].get('max_stat', {}).get('p')}"
        a.set_title(title + extra, fontsize=10); a.legend(fontsize=7)
    fig.tight_layout(); out = os.path.join(RES, "decision_timeline.png"); fig.savefig(out, dpi=150); print("wrote", out)


if __name__ == "__main__":
    {"run": run, "plot": plot}[sys.argv[1] if len(sys.argv) > 1 else "run"]()
