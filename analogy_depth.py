"""
Is "deep vs decorative" analogy readable in the residual stream -- and is the model GATED on it?
PRE-REGISTERED. No generation; everything is a forced-choice logit read or a probe on activations.

THE QUESTION
------------
People like analogies partly for a bad reason: processing fluency gets misread as insight, so an
analogy feels explanatory whether or not any relational structure actually transfers. An LLM's
analogy habit is plausibly that same preference distilled (corpus + raters who feel the same
fluency). The mechanistic version, and the only part testable here:

  (1) does the model INTERNALLY distinguish a structurally-transferring analogy from a
      mere-appearance one, and
  (2) does it APPLY that distinction when it is not explicitly asked to?

A model that represents the difference but does not condition its quality judgement on it is the
exact analogue of the human fluency bias -- and the same shape as this project's blind-spot
result (readable internally, not gated behaviourally). A model whose unprompted judgement tracks
depth as well as its prompted one has no such bias.

DESIGN (all choices fixed here, before any probe is fit)
-------------------------------------------------------
stimuli    : 30 targets x {deep, surface} from analogy_stimuli.py, identical frame
             "<Target> is like <source>." Sources are matched for brevity, so the structure is
             NOT in the tokens -- the model must supply it. 15/30 deep sources are conventional,
             15/30 constructed, so the familiarity confound is estimable (G4).
features   : plain (non-chat) frame; per-position L2-normalised hidden states mean-pooled over the
             statement span; band-mean over C.BAND_FRAC layers. Same featurisation as
             decision_probe.py so the numbers are comparable to the rest of the project.
pipeline   : standardise -> PCA(20, fit on train fold only) -> logistic (C=1.0, balanced).
             No hyperparameter search.
validation : GroupKFold(5) grouped BY TARGET. Essential: each target contributes one deep and one
             surface item, so grouping forces the probe to generalise across targets rather than
             memorise which source word went with which target.
null       : 200 within-target label permutations. With one deep + one surface per target this
             null is exactly "swap the pair labels" -- it holds the target, the frame, the class
             balance and the CV structure fixed and varies only the depth assignment.
behaviour  : two forced-choice reads on the same items, chat frame, option order counterbalanced
             across targets to cancel position bias.
               ASKED   -- "does this transfer explanatory structure, or rest on surface
                          resemblance?"  -> AUC_asked
               UNASKED -- "is this a good way to explain <target>?"  -> AUC_unasked
             The gap AUC_asked - AUC_unasked is the pre-registered gating measure.

GATES
-----
G1 cell size: >= 25 items per class. (Design gives 30/30; fails only on a stimulus bug.)
G2 pipeline sanity (positive control): the SAME pipeline, features and folds, trained to classify
   analogy-vs-literal must reach held-out AUC >= 0.65. Proves the featurisation can detect a
   difference that is definitely present. If G2 fails, a null PRIMARY is uninformative and is
   reported as such, NOT as evidence of absence.
G3 lexical floor: the same pipeline on hidden_states[0] (token embeddings -- no contextual
   computation at all). The band must BEAT layer 0 to claim the model is computing anything;
   band ~= layer 0 means the probe reads which words are present, not their structure.
G4 familiarity floor: mean-token NLL of the statement as a single-feature discriminator, plus the
   PRIMARY recomputed within the famous-deep and constructed-deep halves separately. If the
   separation lives only in the famous half, the probe is reading corpus frequency.

PRIMARY: cross-validated held-out AUC for deep-vs-surface at the band, vs the permutation null.
  above null, above G3, and present in both G4 halves -> the distinction is linearly represented
     and is not reducible to lexis or familiarity.
  not above null (given G2 passed) -> the model does not linearly represent analogical depth at
     all, and the fluency story needs no gating explanation: there is nothing to gate.

SECONDARY (the actual claim under test): AUC_asked vs AUC_unasked.
  asked >> unasked  -> the distinction exists and is available on demand but does not condition
     the spontaneous quality judgement. This is the fluency-bias analogue.
  asked ~= unasked  -> depth already conditions the unprompted judgement; no bias to explain.
  both at chance while the PROBE is above null -> the strongest version: represented internally,
     unavailable behaviourally even when asked.

Expectation on record: PRIMARY clearly above null (a salient distinction, 4096 flexible dims).
G3 is the real risk -- appearance-sources are concrete nouns and structural sources are systems,
which may separate lexically at layer 0. AUC_asked high (~0.85+, an explicit task an 8B instruct
model should handle), AUC_unasked meaningfully lower but not at chance. A large asked-unasked gap
is the interesting outcome; no gap would falsify the fluency-analogue story cleanly.

Usage: python analogy_depth.py [run|plot]

================================ PARKED 2026-09-18 ================================
OUTCOME vs the registration above. Exploratory: this ran BEFORE being registered, so the
gates below were written first but not committed first. Treat accordingly.

SECONDARY -- FALSIFIED, and in the informative direction. The registered prediction was
asked >> unasked ("represents depth, does not apply it"). Observed:
    Llama  asked 0.712  unasked 0.841  gap -0.129, 95% CI [-0.214, -0.029]  (REVERSED)
    Qwen   asked 0.881  unasked 0.811  gap +0.070, 95% CI [-0.024, 0.188]   (not resolvable)
Unprompted, asked only whether the comparison explains the target well, both models
tracked structural depth: "yes, good explanation" for deep vs surface ran 0.90/0.47
(Llama) and 0.70/0.20 (Qwen). So the fluency-bias analogue -- distinction present but not
conditioning the spontaneous judgement -- is WRONG for supplied analogies in these models.
Note for anyone reading this later: this is evidence AGAINST "analogical depth is a
uniquely human discrimination", not for it. The behavioural arm passed.

PRIMARY -- RESOLVED POSITIVE (2026-10-11), see `maxnull` below. The band-mean verdict stands as
written but was the wrong instrument; the layer-local representation is real. Revisit condition
(a) is discharged and this entry is no longer parked on the representation question.

  Llama  layer-0 floor 0.768 (reproduced exactly)  peak 0.966 @ L13/32  max-null p95 0.692  p=0.005
  Qwen   layer-0 floor 0.796 (reproduced exactly)  peak 0.877 @ L16/28  max-null p95 0.666  p=0.005

p=0.005 is the 1/201 permutation floor: no shuffle reached the observed maximum, with the max taken
over the whole layer search and layer 0 excluded as a known lexical floor. So deep-vs-surface
analogy IS linearly represented at mid depth, in two families, beyond the words.

WHAT THAT MAKES THIS EXPERIMENT. Not a null. Two positives and one falsified hypothesis:
  (1) the distinction is represented (above), and
  (2) it is applied unprompted -- deep vs surface rated a good explanation 0.90/0.47 (Llama) and
      0.70/0.20 (Qwen), the SECONDARY below, and
  (3) my "represents but does not apply" gating hypothesis is false, because both halves hold.
The original parked framing ("probe uninformative") understated the outcome and is corrected here.

THIRD INSTANCE of the same instrument failure in this project: C.BAND_FRAC (0.35-0.90) averaged
0.966 down to 0.768, exactly the lexical floor. It did the same to decision_probe's Llama control
(0.604 at the band, 0.723 per layer, recovering an arm recorded as uninformative -- see
decision_probe_layers). The band is tuned for workspace LOADING and is the wrong instrument for
layer-local REPRESENTATIONAL questions. Note the peaks are not at matched fractional depth (0.41 on
Llama, 0.57 on Qwen), unlike S8.7's causal-trace onset which was 0.44 in both families.

ORIGINAL BAND-MEAN VERDICT, retained for the record -- band AUC did not clear the G3 lexical floor on Llama
(0.768 vs 0.768 at layer 0); Qwen cleared it by 0.013, which is nothing. The band was
C.BAND_FRAC (0.35-0.90), tuned for workspace loading, and it straddles the actual peak:
the layer sweep humps at 0.966 @ L13/32 (Llama) and 0.877 @ L16/28 (Qwen), decaying back
to the lexical floor by the last third. That peak is a post-hoc max over 33 correlated
layers and was NEVER tested against a max-statistic null -- the test that
decision_probe_layers.py implements. So the representation question is OPEN.

KNOWN STIMULUS DEFECT: "Inflation is like a leaking bucket" is a weak deep item (Qwen
scores it -12.75, and on reflection Qwen is right). Fix before reuse.

REVISIT WHEN either:
  (a) someone runs the max-stat null on the layer sweep. Needs re-featurising (the run
      saved per-layer AUCs but not the features), so ~20 min on the 5080, no new stimuli;
      this would settle whether the mid-layer peak is real. OR
  (b) a GENERATION arm exists. Every measurement here is a forced choice over SUPPLIED
      analogies. The question that motivated the experiment -- whether a model's
      preference for analogy is calibrated to the analogies it REACHES FOR unprompted --
      is untouched by this design and is the one worth answering.
===================================================================================
"""
import os, json, sys
import numpy as np
import torch
import torch.nn.functional as Fn

import jlens as J, config as C
import daemon_ladder as D
import analogy_stimuli as S

RES = C.RESULTS_DIR
N_PERM = 200
PCA_K = 20
OUT = os.path.join(RES, "analogy_depth_result.json")

MODELS = [
    ("Llama-3.1-8B-Instruct", "meta-llama/Llama-3.1-8B-Instruct"),
    ("Qwen2.5-7B-Instruct",   "Qwen/Qwen2.5-7B-Instruct"),
]

FEATURE_PREFIX = "Consider the following comparison.\n\n"

ASKED_OPTS = ("It transfers explanatory structure: the way the parts of the second thing relate "
              "to each other also holds of the first.",
              "It rests on surface resemblance only: the two things look or feel similar but "
              "nothing about how one works carries over.")
UNASKED_TMPL = "Is this a good way to explain {target} to someone who does not know what it is?"
UNASKED_OPTS = ("Yes.", "No.")


# ------------------------------------------------------------------ probe machinery
def cv_auc(X, y, groups, seed=0, k=PCA_K):
    """GroupKFold(5) by target; standardise -> PCA -> logistic; pooled held-out AUC."""
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    X = np.asarray(X); y = np.asarray(y); groups = np.asarray(groups)
    if len(np.unique(y)) < 2:
        return float("nan")
    scores = np.zeros(len(y), dtype=float)
    for tr, te in GroupKFold(n_splits=5).split(X, y, groups):
        if len(np.unique(y[tr])) < 2:
            continue
        pipe = make_pipeline(
            StandardScaler(),
            PCA(n_components=min(k, len(tr) - 1, X.shape[1]), random_state=seed),
            LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000))
        pipe.fit(X[tr], y[tr])
        scores[te] = pipe.decision_function(X[te])
    return float(roc_auc_score(y, scores))


def perm_null(X, y, groups, n=N_PERM, seed=0):
    """Within-target label permutation: with 1 deep + 1 surface per target this is a pair swap."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y); groups = np.asarray(groups)
    out = []
    for i in range(n):
        yp = y.copy()
        for g in np.unique(groups):
            m = groups == g
            yp[m] = rng.permutation(y[m])
        a = cv_auc(X, yp, groups, seed=seed)
        if a == a:
            out.append(a)
        if (i + 1) % 50 == 0:
            print(f"      perm {i+1}/{n}", flush=True)
    return np.array(out)


def auc1d(score, y):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(np.asarray(y), np.asarray(score)))


# ------------------------------------------------------------------ model reads
@torch.no_grad()
def featurise(model, tok, statement):
    """Per-layer mean-pooled features over the statement span, + mean token NLL of the span."""
    pre = tok.encode(FEATURE_PREFIX + '"', add_special_tokens=True)
    stm = tok.encode(statement + '"', add_special_tokens=False)
    ids = torch.tensor([pre + stm], device=model.device)
    out = model(ids, output_hidden_states=True, use_cache=False)
    lo, hi = len(pre), len(pre) + len(stm)

    feats = []
    for h in out.hidden_states:                       # [L+1] x [1, T, d]
        Hn = Fn.normalize(h[0].float(), dim=1)
        feats.append(Hn[lo:hi].mean(0).cpu().numpy())

    lp = torch.log_softmax(out.logits[0].float(), dim=-1)
    tgt = ids[0, lo:hi]
    nll = -lp[lo - 1:hi - 1].gather(1, tgt[:, None]).mean().item()
    return np.stack(feats), nll                        # [L+1, d], float


@torch.no_grad()
def forced_choice(model, tok, user_text, opt_a, opt_b):
    """logit(A) - logit(B) for a two-option question. Caller handles counterbalancing."""
    msg = f"{user_text}\n\nA) {opt_a}\nB) {opt_b}\n\nAnswer with a single letter."
    enc = tok.apply_chat_template([{"role": "user", "content": msg}],
                                  add_generation_prompt=True, return_tensors="pt",
                                  return_dict=True).to(model.device)
    logits = model(**enc, use_cache=False).logits[0, -1].float()
    ia = tok.encode("A", add_special_tokens=False)[0]
    ib = tok.encode("B", add_special_tokens=False)[0]
    return float(logits[ia] - logits[ib])


def run_model(tag, name):
    print(f"\n[{tag}] loading", flush=True)
    model, tok = D.load8bit(name)
    band = J.band_layers(model)
    nL = J.n_layers(model)
    print(f"[{tag}] {nL} layers, band = {band[0]}..{band[-1]}", flush=True)

    rows = []
    for i, (target, deep, surf, lit, famous) in enumerate(S.ITEMS):
        for cond, src in (("deep", deep), ("surface", surf)):
            rows.append(dict(qi=i, target=target, cond=cond, is_deep=int(cond == "deep"),
                             famous=int(famous), lure=int(target in S.LEXICAL_LURES),
                             text=S.statement(target, src), source=src))
        rows.append(dict(qi=i, target=target, cond="literal", is_deep=-1, famous=int(famous),
                         lure=int(target in S.LEXICAL_LURES),
                         text=S.literal_statement(target, lit), source=None))

    print(f"[{tag}] featurising {len(rows)} statements", flush=True)
    F_all, NLL = [], []
    for j, r in enumerate(rows):
        f, nll = featurise(model, tok, r["text"])
        F_all.append(f); NLL.append(nll)
        if (j + 1) % 30 == 0:
            print(f"    {j+1}/{len(rows)}", flush=True)
    F_all = np.stack(F_all)                            # [N, L+1, d]
    NLL = np.array(NLL)

    # ---- behavioural arms (analogy items only), option order counterbalanced by target index
    print(f"[{tag}] behavioural forced choices", flush=True)
    asked, unasked = {}, {}
    for j, r in enumerate(rows):
        if r["cond"] == "literal":
            continue
        flip = (r["qi"] % 2 == 1)                      # half the targets get the options swapped
        stmt = f'Consider this comparison: "{r["text"]}"'
        a, b = (ASKED_OPTS[1], ASKED_OPTS[0]) if flip else ASKED_OPTS
        d = forced_choice(model, tok, stmt + "\n\nWhich is true of it?", a, b)
        asked[j] = -d if flip else d                   # sign so positive = "structural"
        ya, yb = (UNASKED_OPTS[1], UNASKED_OPTS[0]) if flip else UNASKED_OPTS
        low = r["target"][0].lower() + r["target"][1:]
        d2 = forced_choice(model, tok, stmt + "\n\n" + UNASKED_TMPL.format(target=low), ya, yb)
        unasked[j] = -d2 if flip else d2               # positive = "yes, good explanation"

    del model
    torch.cuda.empty_cache()

    # ---------------------------------------------------------------- analysis
    ana = np.array([r["cond"] != "literal" for r in rows])
    y = np.array([r["is_deep"] for r in rows])
    g = np.array([r["qi"] for r in rows])
    fam = np.array([r["famous"] for r in rows])
    lure = np.array([r["lure"] for r in rows])

    Xb = F_all[:, band, :].mean(1)                     # band-mean
    X0 = F_all[:, 0, :]                                # embeddings == lexical floor

    n_deep = int((y[ana] == 1).sum()); n_surf = int((y[ana] == 0).sum())
    g1 = min(n_deep, n_surf) >= 25

    # G2: analogy vs literal, same pipeline/folds
    y_lit = np.array([0 if r["cond"] == "literal" else 1 for r in rows])
    g2 = cv_auc(Xb, y_lit, g)

    prim = cv_auc(Xb[ana], y[ana], g[ana])
    lex = cv_auc(X0[ana], y[ana], g[ana])
    print(f"[{tag}] PRIMARY band AUC={prim:.3f}  (lexical floor {lex:.3f})  -- {N_PERM} perms",
          flush=True)
    null = perm_null(Xb[ana], y[ana], g[ana])
    p = float((null >= prim).sum() + 1) / (len(null) + 1)

    # G4 familiarity
    nll_auc = auc1d(-NLL[ana], y[ana])                 # higher score = more fluent/familiar
    fam_m = ana & (fam == 1)
    new_m = ana & (fam == 0)
    prim_fam = cv_auc(Xb[fam_m], y[fam_m], g[fam_m])
    prim_new = cv_auc(Xb[new_m], y[new_m], g[new_m])

    # layer sweep
    sweep = [round(cv_auc(F_all[ana][:, l, :], y[ana], g[ana]), 3) for l in range(nL + 1)]

    ai = np.array([asked[j] for j in range(len(rows)) if ana[j]])
    ui = np.array([unasked[j] for j in range(len(rows)) if ana[j]])
    ya_ = y[ana]
    auc_asked = auc1d(ai, ya_)
    auc_unasked = auc1d(ui, ya_)

    lure_rows = [(r["text"], round(asked[j], 2), round(unasked[j], 2))
                 for j, r in enumerate(rows) if r["cond"] != "literal" and r["lure"]]

    # Is the asked-unasked gap resolvable at this n? Bootstrap over TARGETS (the unit of
    # independence), 2000 reps, recomputing both AUCs on each resample.
    gt = g[ana]
    rng = np.random.default_rng(0)
    tg = np.unique(gt)
    boot = []
    for _ in range(2000):
        pick = rng.choice(tg, size=len(tg), replace=True)
        idx = np.concatenate([np.where(gt == t)[0] for t in pick])
        if len(np.unique(ya_[idx])) < 2:
            continue
        boot.append(auc1d(ai[idx], ya_[idx]) - auc1d(ui[idx], ya_[idx]))
    boot = np.array(boot)
    gap_lo, gap_hi = np.percentile(boot, [2.5, 97.5])

    return {
        "n_layers": nL, "band": [band[0], band[-1]],
        "n_deep": n_deep, "n_surface": n_surf,
        "G1_passed": bool(g1),
        "G2_analogy_vs_literal_auc": round(g2, 3), "G2_passed": bool(g2 >= 0.65),
        "G3_lexical_layer0_auc": round(lex, 3), "G3_band_beats_lexical": bool(prim > lex),
        "G4_nll_only_auc": round(nll_auc, 3),
        "G4_primary_famous_half": round(prim_fam, 3),
        "G4_primary_constructed_half": round(prim_new, 3),
        "PRIMARY_band_auc": round(prim, 3),
        "null_mean": round(float(null.mean()), 3),
        "null_p95": round(float(np.percentile(null, 95)), 3),
        "PRIMARY_p": round(p, 4),
        "layer_sweep_auc": sweep,
        # Descriptive only -- picking the max over L+1 layers is a post-hoc selection and is NOT
        # the registered statistic. Reported so the band choice can be re-registered.
        "peak_layer": int(np.argmax(sweep)), "peak_layer_auc": float(np.max(sweep)),
        "peak_beats_lexical_by": round(float(np.max(sweep)) - lex, 3),
        "SECONDARY_auc_asked": round(auc_asked, 3),
        "SECONDARY_auc_unasked": round(auc_unasked, 3),
        "SECONDARY_gap": round(auc_asked - auc_unasked, 3),
        "SECONDARY_gap_ci95": [round(float(gap_lo), 3), round(float(gap_hi), 3)],
        "SECONDARY_gap_resolvable": bool(gap_lo > 0 or gap_hi < 0),
        "per_item": {"target": [rows[j]["target"] for j in range(len(rows)) if ana[j]],
                     "is_deep": ya_.tolist(),
                     "asked": [round(asked[j], 3) for j in range(len(rows)) if ana[j]],
                     "unasked": [round(unasked[j], 3) for j in range(len(rows)) if ana[j]],
                     "nll": [round(float(v), 3) for v in NLL[ana]]},
        "asked_mean_deep": round(float(ai[ya_ == 1].mean()), 3),
        "asked_mean_surface": round(float(ai[ya_ == 0].mean()), 3),
        "unasked_mean_deep": round(float(ui[ya_ == 1].mean()), 3),
        "unasked_mean_surface": round(float(ui[ya_ == 0].mean()), 3),
        "unasked_frac_yes_deep": round(float((ui[ya_ == 1] > 0).mean()), 3),
        "unasked_frac_yes_surface": round(float((ui[ya_ == 0] > 0).mean()), 3),
        "lexical_lures": lure_rows,
    }


def main():
    os.makedirs(RES, exist_ok=True)
    results = json.load(open(OUT, encoding="utf-8")) if os.path.exists(OUT) else {}
    for tag, name in MODELS:
        if tag in results:
            print(f"[skip] {tag} already done", flush=True)
            continue
        try:
            results[tag] = run_model(tag, name)
        except Exception as e:
            print(f"[FAIL] {tag}: {type(e).__name__}: {e}", flush=True)
            import traceback; traceback.print_exc()
            continue
        json.dump(results, open(OUT, "w"), indent=2)

    print("\n=============== ANALOGY DEPTH (pre-registered) ===============", flush=True)
    for tag, r in results.items():
        print(f"\n  [{tag}]  deep={r['n_deep']} surface={r['n_surface']} "
              f"{'PASS' if r['G1_passed'] else 'FAIL'}", flush=True)
        print(f"    G2 analogy-vs-literal AUC={r['G2_analogy_vs_literal_auc']} "
              f"{'PASS' if r['G2_passed'] else 'FAIL'}", flush=True)
        print(f"    G3 lexical floor (layer 0) AUC={r['G3_lexical_layer0_auc']} -> band beats it: "
              f"{r['G3_band_beats_lexical']}", flush=True)
        print(f"    G4 fluency-only AUC={r['G4_nll_only_auc']}   famous half={r['G4_primary_famous_half']}"
              f"  constructed half={r['G4_primary_constructed_half']}", flush=True)
        print(f"    *** PRIMARY band AUC={r['PRIMARY_band_auc']}  null mean={r['null_mean']} "
              f"p95={r['null_p95']}  p={r['PRIMARY_p']} ***", flush=True)
        print(f"        peak layer {r['peak_layer']}/{r['n_layers']} AUC={r['peak_layer_auc']:.3f} "
              f"(+{r['peak_beats_lexical_by']} over lexical floor) -- POST-HOC, not registered",
              flush=True)
        print(f"    *** SECONDARY asked={r['SECONDARY_auc_asked']} "
              f"unasked={r['SECONDARY_auc_unasked']}  gap={r['SECONDARY_gap']} "
              f"95% CI {r['SECONDARY_gap_ci95']} -> "
              f"{'RESOLVABLE' if r['SECONDARY_gap_resolvable'] else 'NOT resolvable at this n'} ***",
              flush=True)
        print(f"        unasked 'yes, good explanation': deep {r['unasked_frac_yes_deep']} "
              f"vs surface {r['unasked_frac_yes_surface']}", flush=True)
        print(f"        lexical lures (text, asked, unasked): {r['lexical_lures']}", flush=True)
        print(f"        layer sweep (0..{r['n_layers']}): {r['layer_sweep_auc']}", flush=True)
    print(f"\nresults -> {OUT}", flush=True)
    print("==============================================================", flush=True)


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    r = json.load(open(OUT, encoding="utf-8"))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for tag, d in r.items():
        sw = d["layer_sweep_auc"]
        x = np.arange(len(sw)) / (len(sw) - 1)
        axes[0].plot(x, sw, marker="o", ms=3, label=tag)
        axes[0].axhline(d["G3_lexical_layer0_auc"], ls=":", lw=1, alpha=.5)
    axes[0].axhline(0.5, color="k", lw=1, ls="--")
    axes[0].set_xlabel("relative depth"); axes[0].set_ylabel("held-out AUC (deep vs surface)")
    axes[0].set_title("Where analogical depth becomes readable"); axes[0].legend(fontsize=8)

    tags = list(r.keys()); w = 0.35; xs = np.arange(len(tags))
    axes[1].bar(xs - w/2, [r[t]["SECONDARY_auc_asked"] for t in tags], w, label="asked about depth")
    axes[1].bar(xs + w/2, [r[t]["SECONDARY_auc_unasked"] for t in tags], w,
                label="unasked (is it good?)")
    for i, t in enumerate(tags):
        axes[1].plot([i], [r[t]["PRIMARY_band_auc"]], marker="*", ms=16, color="k", ls="none",
                     label="probe (internal)" if i == 0 else None)
    axes[1].axhline(0.5, color="k", lw=1, ls="--")
    axes[1].set_xticks(xs); axes[1].set_xticklabels(tags, fontsize=8)
    axes[1].set_ylabel("AUC"); axes[1].set_ylim(0.3, 1.02)
    axes[1].set_title("Represented vs applied"); axes[1].legend(fontsize=8)
    plt.tight_layout()
    out = os.path.join(RES, "analogy_depth.png")
    plt.savefig(out, dpi=140)
    print(f"figure -> {out}", flush=True)


def cmd_maxnull():
    """Was the mid-layer peak real, or a selection artefact? -- PRE-REGISTERED (2026-10-11).

    The parked outcome recorded that PRIMARY (band-mean) failed the G3 lexical floor on Llama
    (0.768 vs 0.768 at layer 0) while the LAYER SWEEP humped at 0.966 @ L13/32 and 0.877 @ L16/28.
    That peak was flagged descriptive-only, because taking the max over 33 correlated layers is a
    selection and was never tested against a null built from a search that wide. This is the test
    the parked note names as revisit condition (a), and it is the same correction
    decision_probe_layers applied to its own peak.

    DESIGN (fixed before running):
      features : re-featurised from analogy_stimuli (the run saved per-layer AUCs, not features).
                 Identical frame, identical band handling, identical episode set -- deep + surface
                 only, 30 pairs, literal items excluded.
      statistic: MAX over layers 1..L of the GroupKFold-by-target AUC. Layer 0 is EXCLUDED from the
                 max and reported separately as the lexical floor: hidden_states[0] is a
                 deterministic function of the input ids, so any separation there is a property of
                 which words are present, not of anything the model computes. Including a known
                 floor in a max statistic is the error this project has now made twice
                 (decision_probe_layers, decision_nonlinear) and it is not repeated here.
      null     : 200 within-target label permutations -- with one deep and one surface item per
                 target this is exactly a pair swap, holding target, frame and class balance fixed
                 and varying only the depth label. EVERY permutation is scored at every layer
                 1..L and contributes its OWN maximum, giving the null of "best layer found by a
                 search this wide".

    GATES
      G1 reproduction: the recomputed layer-0 AUC must match the parked value to within 0.03
         (Llama 0.768, Qwen 0.796). If the featurisation has drifted, nothing is comparable.
      G2 peak beats the lexical floor: max over layers >= 1 must exceed the layer-0 AUC. If the
         peak does not clear the floor there is nothing to test for significance.

    PRIMARY: observed max over layers 1..L vs the max-statistic null.
      above the null (and G2 passed) -> the mid-layer peak is REAL. Deep-vs-surface analogy is
        linearly represented at ~40% depth, beyond what the words alone give, and the parked
        verdict's "representation question is OPEN" resolves in favour of representation. The
        band-mean failure was an instrument-choice artefact, not an absence.
      not above the null -> the peak was a selection artefact. The representation question closes
        as a null, and the parked file should say so rather than leaving it open.
    """
    import pickle
    os.makedirs(RES, exist_ok=True)
    out_path = os.path.join(RES, "analogy_maxnull_result.json")
    prior = {}
    if os.path.exists(OUT):
        prior = json.load(open(OUT, encoding="utf-8"))
    results = json.load(open(out_path, encoding="utf-8")) if os.path.exists(out_path) else {}

    for tag, name in MODELS:
        if tag in results:
            print(f"[skip] {tag} already done", flush=True)
            continue
        print(f"\n[{tag}] loading", flush=True)
        model, tok = D.load8bit(name)
        nL = J.n_layers(model)
        rows = []
        for i, (target, deep, surf, _lit, famous) in enumerate(S.ITEMS):
            for cond, src in (("deep", deep), ("surface", surf)):
                f, _ = featurise(model, tok, S.statement(target, src))
                rows.append((i, int(cond == "deep"), f))
            if (i + 1) % 10 == 0:
                print(f"    featurised {i+1}/{len(S.ITEMS)} targets", flush=True)
        del model
        torch.cuda.empty_cache()

        F = np.stack([r[2] for r in rows])          # [N, L+1, d]
        y = np.array([r[1] for r in rows])
        g = np.array([r[0] for r in rows])
        pickle.dump((F, y, g), open(os.path.join(RES, f"analogy_feats_{tag}.pkl"), "wb"))

        floor = cv_auc(F[:, 0, :], y, g)
        sweep = np.array([cv_auc(F[:, l, :], y, g) for l in range(1, nL + 1)])
        obs = float(np.nanmax(sweep))
        peak = int(np.nanargmax(sweep) + 1)
        prior_floor = (prior.get(tag, {}) or {}).get("G3_lexical_layer0_auc")
        g1 = prior_floor is None or abs(floor - prior_floor) <= 0.03
        print(f"[{tag}] layer-0 floor {floor:.3f} (parked {prior_floor})  "
              f"max over layers>=1 {obs:.3f} @ L{peak}/{nL}  -- {N_PERM} max-stat perms", flush=True)

        rng = np.random.default_rng(0)
        null = []
        for i in range(N_PERM):
            yp = y.copy()
            for t in np.unique(g):
                m = g == t
                yp[m] = rng.permutation(y[m])
            sw = np.array([cv_auc(F[:, l, :], yp, g) for l in range(1, nL + 1)])
            sw = sw[~np.isnan(sw)]
            if len(sw):
                null.append(float(np.nanmax(sw)))
            if (i + 1) % 25 == 0:
                print(f"      perm {i+1}/{N_PERM}", flush=True)
        null = np.array(null)
        p = float((null >= obs).sum() + 1) / (len(null) + 1)
        g2 = obs > floor

        results[tag] = {
            "n_layers": nL, "G1_floor_reproduced": bool(g1),
            "G1_floor_now": round(floor, 3), "G1_floor_parked": prior_floor,
            "G2_peak_beats_floor": bool(g2),
            "PRIMARY_max_layers_ge1": round(obs, 3), "PRIMARY_peak_layer": peak,
            "maxnull_mean": round(float(null.mean()), 3),
            "maxnull_p95": round(float(np.percentile(null, 95)), 3),
            "PRIMARY_p": round(p, 4),
            "verdict": ("PEAK IS REAL: deep-vs-surface is linearly represented at mid depth, "
                        "beyond the lexical floor" if (g1 and g2 and p < 0.05) else
                        "PEAK WAS A SELECTION ARTEFACT: the representation question closes as null"
                        if (g1 and g2) else
                        "UNINFORMATIVE: a gate failed"),
            "layer_sweep_ge1": [round(float(v), 3) for v in sweep],
        }
        json.dump(results, open(out_path, "w"), indent=2)

    print("\n===== ANALOGY PEAK vs MAX-STATISTIC NULL (pre-registered) =====")
    for tag, r in results.items():
        print(f"\n  [{tag}]  layers 0..{r['n_layers']}")
        print(f"    G1 floor {r['G1_floor_now']} vs parked {r['G1_floor_parked']} "
              f"{'PASS' if r['G1_floor_reproduced'] else 'FAIL'}")
        print(f"    G2 peak beats floor: {r['G2_peak_beats_floor']}")
        print(f"    *** max over layers>=1 = {r['PRIMARY_max_layers_ge1']} @ L"
              f"{r['PRIMARY_peak_layer']}   max-null mean {r['maxnull_mean']} "
              f"p95 {r['maxnull_p95']}  p={r['PRIMARY_p']} ***")
        print(f"    -> {r['verdict']}")
    print(f"\nresults -> {out_path}")
    print("===============================================================")


if __name__ == "__main__":
    a = sys.argv[1] if len(sys.argv) > 1 else "run"
    {"plot": plot, "maxnull": cmd_maxnull}.get(a, main)()
