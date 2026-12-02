"""
Is the staging lead PRE-CACHING or BREADCRUMBS? -- PRE-REGISTERED.

WHY THIS EXISTS
---------------
S4 shows workspace loading leads first mention by 2-10 tokens and calls the workspace a staging
buffer. "Staging" is a PRE-CACHING reading: the model computes something at t that is useful later.
Wu, Morris & Levine (2024, arXiv 2404.00859) name the rival and test it by changing the training
objective (myopic training): BREADCRUMBS, where the features most useful at t simply happen to also
help at t+tau. Their autoregressive result leans breadcrumbs, with pre-caching growing with scale.

This matters because S5 is what breadcrumbs predicts: presence correlates rho=0.93 with surface
lexical content, is ~93% predictable from the text, and is observationally inert for output. A
referee who knows Wu et al. will say the negative anatomy supports breadcrumbs and "staging"
overreads it.

The virgin design does NOT settle this. It excludes ECHO by construction -- an unmentioned concept
cannot be an echo. Breadcrumbs is a different confound: if local context makes a concept likely,
features encoding that context serve the current token AND predict the coming mention. First-mention
restriction cannot separate incidental from preparatory.

WHAT DISTINGUISHES THEM AT INFERENCE
------------------------------------
Breadcrumbs says the future-predictive features ARE features serving the current prediction. So
remove them and the CURRENT prediction should suffer. Pre-caching says they are surplus to the
present, so removing them should cost the present little while costing the future mention.

Ablating any direction perturbs the current distribution, so the test is SELECTIVITY against a
matched control direction, not magnitude.

DESIGN (fixed before any data)
------------------------------
episodes   : results/leadlag_state.json (+ _extra) -- the saved S4 generations, ids only, so no new
             generation. Analysed as standalone sequences exactly as leadlag.py does.
handles    : J-lens vectors for the single-token PANEL concepts, rebuilt per model (jlens.build_jlens_vectors)
triples    : for each episode x concept T with a first mention at position m, ONE position
             t = m - 5 (the median lead measured in S8.8). One offset, fixed, no search.
control C  : a panel concept that appears NOWHERE in the episode, chosen as the one whose presence
             at t is closest to T's presence at t -- magnitude-matched, so "ablating a strongly
             loaded direction perturbs more" is controlled.
ablation   : v out of the residual stream at ONE position only (t), across the band layers. The
             existing jlens.Ablator hooks all positions; PositionAblator below restricts to t.
             Effects reach m because position m attends to position t's K/V.
measures   : per triple, teacher-forced, deterministic, three forward passes (clean once per
             episode, then ablate-T and ablate-C):
               d_future  = logP_clean(ids[m]) - logP_abl(ids[m])     > 0 means ablation hurt the
                           future mention
               d_current = KL( p_clean(.|<=t) || p_abl(.|<=t) )      cost to the CURRENT prediction
tests      : Wilcoxon paired, T vs C, on each measure.

GATES
-----
G2 ablation works (positive control): at t = m - 1 -- the definitional position, where h computes
   the logits for ids[m], and which S4 EXCLUDES from its anticipation window for exactly that
   reason -- d_future(T) must be large and significantly above d_future(C). If ablation cannot
   break the mention one token before it, the mechanism is broken and everything below is void.
G1 there is a future effect to test: at t = m - 5, d_future(T) significantly > d_future(C),
   Wilcoxon p < 0.05. If not, see the read -- this is NOT a failure, it is one of the answers.
G3 cell size: >= 40 usable triples.

PRIMARY: the pair (G1 outcome, d_current(T) vs d_current(C)).
  G1 passes, d_current comparable (p >= 0.05)  -> PRE-CACHING signature. The lead is causally
     connected to the future mention and surplus to the present. "Staging" is earned, and Wu et
     al.'s breadcrumbs reading does not cover this regime.
  G1 passes, d_current(T) > d_current(C)       -> BREADCRUMBS. The direction serves the present
     too; the lead is incidental. S4's interpretation must be reworded from preparation to
     correlation.
  G1 fails (given G2 passes)                   -> the lead is causally DISCONNECTED from emission
     at 5 tokens out. Neither story applies: there is nothing being prepared, and "buffer" is the
     right word rather than "staging". This would also explain S5's inertness and S6's
     capacity-without-role as one fact rather than three.

Expectation on record: G1 fails, ~50/50. S5 found the spontaneous workspace observationally inert
for output and S6 found injected directions steer while spontaneous ones never get the chance; both
point at a lead that does not drive emission. A G1 failure is the most likely and most informative
outcome, which is why it is written as an answer rather than a dead end.

AMENDMENT (2026-10-05, after the first run; the first run's numbers are kept, see below)
----------------------------------------------------------------------------------------
The first run's G1 held robustly -- ablating v_T at t=m-5 cost the future mention more than a
matched control, +0.0829 vs +0.0064 nats, p~0 clustered by episode, 47/62 episodes T>C. That
survives and is not re-litigated here.

The DISCRIMINATING half was broken, and the fault was in the registered read, not the data. It
declared pre-caching when d_current showed "p >= 0.05", i.e. it treated failure-to-reject as
evidence of equivalence. The numbers show exactly why that is not safe: clustered d_current was
T 0.14827 vs C 0.14652 (p=0.19, 35/62 episodes T>C, a coin flip) but the bootstrap CI on the
difference was [-0.035, +0.074] against a mean near 0.1 -- consistent with anything from no extra
cost to a 50% extra cost. Underpowered, and KL over the full next-token distribution is a
high-variance estimator.

TWO CHANGES:

1. d_current is now measured the same way as d_future -- the change in logP of the ACTUAL next
   token, ids[t+1], rather than KL over the whole distribution. Same units (nats), directly
   comparable, far lower variance. The KL is retained as a descriptive secondary.

2. The PRIMARY becomes a DIRECTIONAL test on the difference-of-differences, which needs no
   equivalence margin and cannot repeat the failure-to-reject error. Per triple:

     sel = [d_future(T) - d_future(C)] - [d_current(T) - d_current(C)]

   Both brackets are in nats on an actual emitted token, so they subtract meaningfully.
     sel > 0 significantly -> ablating v_T costs the FUTURE mention more than it costs the
        PRESENT prediction, relative to a matched control. That is the pre-caching signature
        stated as a comparison the data can actually support.
     sel ~ 0 or < 0        -> the direction serves the present at least as much as the future.
        BREADCRUMBS: the lead is incidental, and S4's wording must move from preparation to
        correlation.
   Tested paired and CLUSTERED BY EPISODE (episode means, then Wilcoxon), because triples share
   episodes; the first run's triple-level test ignored that, and although clustering happened not
   to change G1 it should not have been left to luck.

Gates G1/G2/G3 unchanged. Expectation on record for the amended primary: genuinely uncertain. G1's
survival already argues against the lead being inert, but a breadcrumbs direction would also show a
specific future effect -- what it should NOT show is the future cost exceeding the present cost.

AMENDMENT 2 (2026-10-08, after the amended run; prior numbers kept)
-------------------------------------------------------------------
The amended run gave SEL = +0.1397 (p=0.0267, 40/62 episodes) against the concept control, which
read as pre-caching. But the decomposition exposed a control-selection confound:

  SEL = [d_future(T) - d_future(C)]  -  [d_current(T) - d_current(C)]
      =       +0.0765               -        (-0.0631)

Roughly half came from the SECOND bracket -- ablating T cost the present LESS than ablating the
control. That direction is suspicious. Controls are matched on PRESENCE MAGNITUDE at t, not on
relevance to the current prediction. T's presence is elevated because it is pre-loading, so the
matcher picks an absent concept with similarly elevated presence -- and the usual reason a
never-mentioned concept has high presence is that it is contextually relevant RIGHT NOW. That
plausibly makes concept controls more entangled with the present token than T is, inflating SEL
exactly where it was inflated.

Fix: a third arm R, a RANDOM direction per layer, which carries no semantic content and so cannot
be contextually entangled. Note PositionAblator normalises to a unit vector, so norm-matching is
irrelevant -- projecting out a unit direction removes the component along it regardless of the
source vector's scale. Seeded per (episode, concept, offset) for reproducibility.

PRIMARY is now SEL vs RANDOM. SEL vs concept is retained as a secondary that carries the confound,
so the two can be compared rather than one quietly replacing the other.

Note on G2: at t = m-1 the "next token" IS the mention, so d_future and d_current measure the same
quantity and SEL is structurally 0.0000 there. That is a property of the offset, not a finding, and
is now labelled as such in the output. G2's job is only to show ablation works, which it does
(+10.02 vs +0.26 nats, 63/63 episodes).

Usage: python staging_selectivity.py [probe|run]      probe = G2 + G3 only, no primary
"""
import os, sys, json, math
import numpy as np
import torch
import torch.nn.functional as Fn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jlens as J, config as C                      # noqa: E402
import daemon_ladder as D                           # noqa: E402
from idle_dynamics import PANEL                     # noqa: E402

RES = C.RESULTS_DIR
OUT = os.path.join(RES, "staging_selectivity_result.json")
MODEL = "meta-llama/Llama-3.1-8B-Instruct"
PRIMARY_OFFSET = 5        # t = m - 5, the median lead measured in S8.8
CONTROL_OFFSET = 1        # t = m - 1, the definitional position, G2 only
MIN_TRIPLES = 40
MAX_TRIPLES = 240         # cap for tractability; episodes taken in file order, no selection


class PositionAblator:
    """jlens.Ablator, restricted to a single sequence position."""

    def __init__(self, model, term_vecs, layers, pos):
        self.model, self.layers, self.pos = model, layers, pos
        self.units = {l: Fn.normalize(term_vecs[l].float(), dim=0) for l in layers}
        self.handles = []

    def _mk_hook(self, l):
        u, p = self.units[l], self.pos

        def hook(module, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            if p >= h.shape[1]:
                return out
            u_ = u.to(h.device, h.dtype)
            col = h[:, p, :]
            proj = (col * u_).sum(-1, keepdim=True) * u_
            h = h.clone()
            h[:, p, :] = col - proj
            return (h,) + out[1:] if isinstance(out, tuple) else h
        return hook

    def __enter__(self):
        dec = self.model.model.layers
        for l in self.layers:
            self.handles.append(dec[l - 1].register_forward_hook(self._mk_hook(l)))
        return self

    def __exit__(self, *a):
        for h in self.handles:
            h.remove()
        self.handles = []


@torch.no_grad()
def forward_logprobs(model, ids):
    t = torch.tensor([ids], device=model.device)
    out = model(t, output_hidden_states=True, use_cache=False)
    return out.logits[0].float(), out.hidden_states


def kl_at(logits_a, logits_b, pos):
    la = torch.log_softmax(logits_a[pos], -1)
    lb = torch.log_softmax(logits_b[pos], -1)
    return float((la.exp() * (la - lb)).sum())


def main(probe_only=False):
    recs = []
    for f in ("leadlag_state.json", "leadlag_state_extra.json"):
        p = os.path.join(RES, f)
        if os.path.exists(p):
            recs += [r for r in json.load(open(p, encoding="utf-8")) if len(r.get("ids", [])) >= 60]
    print(f"[episodes] {len(recs)} with >=60 tokens", flush=True)

    model, tok = D.load8bit(MODEL)
    band = J.band_layers(model)
    words = [w for w in PANEL if J.single_token_id(tok, w) is not None]
    wid = {w: J.single_token_id(tok, w) for w in words}
    print(f"[setup] band {band[0]}-{band[-1]}, panel {len(words)} single-token concepts", flush=True)
    vecs = J.build_jlens_vectors(model, tok, J.generic_corpus(C.N_CORPUS), wid, band)
    mats = {l: Fn.normalize(torch.stack([vecs[w][l] for w in words]).float(), dim=1) for l in band}

    rows = []
    for ei, r in enumerate(recs):
        ids = r["ids"]
        present = {w for w in words if wid[w] in ids}
        absent = [w for w in words if wid[w] not in ids]
        if not absent:
            continue
        clean_logits, clean_hs = forward_logprobs(model, ids)
        # presence of every panel concept at every position, band-mean (same metric as leadlag)
        H = torch.stack([Fn.normalize(clean_hs[l][0].float(), dim=1) for l in band])   # [B, T, d]
        cos = torch.stack([H[i] @ mats[l].T for i, l in enumerate(band)]).mean(0)      # [T, n_words]
        widx = {w: i for i, w in enumerate(words)}

        for w in sorted(present):
            m = ids.index(wid[w])
            for offset, kind in ((PRIMARY_OFFSET, "primary"), (CONTROL_OFFSET, "g2")):
                t = m - offset
                if t < 1 or m >= len(ids):
                    continue
                pT = float(cos[t, widx[w]])
                ctrl = min(absent, key=lambda c: abs(float(cos[t, widx[c]]) - pT))
                out_row = {"ep": ei, "concept": w, "ctrl": ctrl, "m": m, "t": t, "kind": kind,
                           "presence_T": round(pT, 5),
                           "presence_C": round(float(cos[t, widx[ctrl]]), 5)}
                base_fut = float(torch.log_softmax(clean_logits[m - 1], -1)[ids[m]])
                # AMENDED: the present cost, in the same units as the future cost -- logP of the
                # token actually emitted next. The KL is kept as a descriptive secondary.
                base_now = float(torch.log_softmax(clean_logits[t], -1)[ids[t + 1]])
                g = torch.Generator().manual_seed(abs(hash((ei, w, offset))) % (2 ** 31))
                rand_vec = {l: torch.randn(vecs[w][l].shape, generator=g).to(vecs[w][l].device)
                            for l in band}
                for tag, vd in (("T", vecs[w]), ("C", vecs[ctrl]), ("R", rand_vec)):
                    with PositionAblator(model, vd, band, t):
                        abl_logits, _ = forward_logprobs(model, ids)
                    out_row[f"d_future_{tag}"] = base_fut - float(
                        torch.log_softmax(abl_logits[m - 1], -1)[ids[m]])
                    out_row[f"d_current_{tag}"] = base_now - float(
                        torch.log_softmax(abl_logits[t], -1)[ids[t + 1]])
                    out_row[f"kl_current_{tag}"] = kl_at(clean_logits, abl_logits, t)
                    del abl_logits
                rows.append(out_row)
        del clean_logits, clean_hs, H, cos
        torch.cuda.empty_cache()
        n_prim = sum(1 for x in rows if x["kind"] == "primary")
        print(f"  ep {ei+1}/{len(recs)}: {n_prim} primary triples", flush=True)
        if n_prim >= MAX_TRIPLES:
            print(f"[cap] {MAX_TRIPLES} primary triples reached", flush=True)
            break

    del model
    torch.cuda.empty_cache()
    json.dump(rows, open(os.path.join(RES, "staging_selectivity_rows.json"), "w"), indent=2)
    analyse(rows, probe_only)


def _by_episode(sub, key):
    """Episode means, so triples sharing an episode do not count as independent."""
    eps = sorted({r["ep"] for r in sub})
    return np.array([np.mean([r[key] for r in sub if r["ep"] == e]) for e in eps]), eps


def analyse(rows, probe_only=False):
    from scipy.stats import wilcoxon
    res = {}
    for kind in ("g2", "primary"):
        sub = [r for r in rows if r["kind"] == kind]
        if not sub:
            continue
        agg = {}
        for key in ("d_future_T", "d_future_C", "d_future_R",
                    "d_current_T", "d_current_C", "d_current_R",
                    "kl_current_T", "kl_current_C", "kl_current_R"):
            if key in sub[0]:
                agg[key], eps = _by_episode(sub, key)
        n_ep = len(eps)

        def pw(a, b):
            return float(wilcoxon(a, b).pvalue) if n_ep > 5 else float("nan")

        # The amended PRIMARY: does ablation cost the FUTURE more than the PRESENT, vs control?
        def _sel(ctl):
            if f"d_future_{ctl}" not in agg:
                return None, float("nan")
            v = ((agg["d_future_T"] - agg[f"d_future_{ctl}"])
                 - (agg["d_current_T"] - agg[f"d_current_{ctl}"]))
            pv = (float(wilcoxon(v, np.zeros_like(v), alternative="greater").pvalue)
                  if n_ep > 5 and np.any(v != 0) else float("nan"))
            return v, pv

        sel_r, p_sel_r = _sel("R")      # PRIMARY: random direction, no semantic entanglement
        sel, p_sel = _sel("C")          # SECONDARY: concept control, carries the confound
        # A failed one-sided test for SEL>0 does NOT establish breadcrumbs -- that would be
        # failure-to-reject standing in for evidence, the error this script already made once
        # (amendment 1). Test the opposite direction explicitly so the three outcomes are
        # distinguishable: pre-caching supported / breadcrumbs supported / neither.
        p_sel_r_neg = (float(wilcoxon(sel_r, np.zeros_like(sel_r), alternative="less").pvalue)
                       if sel_r is not None and n_ep > 5 and np.any(sel_r != 0) else float("nan"))
        res[kind] = {
            "n_triples": len(sub), "n_episodes": n_ep,
            "d_future_T": round(float(agg["d_future_T"].mean()), 4),
            "d_future_C": round(float(agg["d_future_C"].mean()), 4),
            "p_future": round(pw(agg["d_future_T"], agg["d_future_C"]), 6),
            "eps_future_T_gt_C": int((agg["d_future_T"] > agg["d_future_C"]).sum()),
            "d_current_T": round(float(agg["d_current_T"].mean()), 4),
            "d_current_C": round(float(agg["d_current_C"].mean()), 4),
            "p_current": round(pw(agg["d_current_T"], agg["d_current_C"]), 6),
            "kl_current_T": round(float(agg.get("kl_current_T", np.array([np.nan])).mean()), 5),
            "kl_current_C": round(float(agg.get("kl_current_C", np.array([np.nan])).mean()), 5),
            "d_future_R": round(float(agg["d_future_R"].mean()), 4) if "d_future_R" in agg else None,
            "d_current_R": round(float(agg["d_current_R"].mean()), 4) if "d_current_R" in agg else None,
            # PRIMARY: random direction -- no semantic entanglement with the present token.
            "SEL_vs_random": round(float(sel_r.mean()), 4) if sel_r is not None else None,
            "SEL_vs_random_p": round(p_sel_r, 6),
            "SEL_vs_random_p_negative": round(p_sel_r_neg, 6),
            "eps_SEL_vs_random_positive": int((sel_r > 0).sum()) if sel_r is not None else None,
            # SECONDARY: concept control, which carries the entanglement confound.
            "SEL_vs_concept": round(float(sel.mean()), 4) if sel is not None else None,
            "SEL_vs_concept_p": round(p_sel, 6),
            "eps_SEL_vs_concept_positive": int((sel > 0).sum()) if sel is not None else None,
            "future_effect_specific": bool(
                pw(agg["d_future_T"], agg["d_future_C"]) < 0.05
                and agg["d_future_T"].mean() > agg["d_future_C"].mean()),
        }

    g2, pr = res.get("g2", {}), res.get("primary", {})
    g2_ok = bool(g2.get("future_effect_specific"))
    g3_ok = pr.get("n_triples", 0) >= MIN_TRIPLES
    g1_ok = bool(pr.get("future_effect_specific"))
    sel_pos = bool((pr.get("SEL_vs_random_p") or 1) < 0.05)
    sel_neg = bool((pr.get("SEL_vs_random_p_negative") or 1) < 0.05)

    if not g2_ok:
        verdict = "VOID: ablation cannot break the mention even one token before it (G2 failed)"
    elif not g3_ok:
        verdict = f"UNINFORMATIVE: only {pr.get('n_triples',0)} primary triples (<{MIN_TRIPLES})"
    elif not g1_ok:
        verdict = ("LEAD IS CAUSALLY DISCONNECTED at 5 tokens out -- neither pre-caching nor "
                   "breadcrumbs; 'buffer' not 'staging'")
    elif sel_pos:
        verdict = ("PRE-CACHING: ablating the handle costs the future mention MORE than the "
                   "present prediction, relative to a random direction")
    elif sel_neg:
        verdict = ("BREADCRUMBS: the handle demonstrably costs the PRESENT more than the future "
                   "-- S4 must say correlation, not preparation")
    else:
        verdict = ("PRE-CACHING NOT SUPPORTED, breadcrumbs not demonstrated either. SEL vs random "
                   "is a null; the point estimate leans breadcrumbs but is not distinguishable "
                   "from zero. S4 cannot claim preparation on this evidence.")

    res["gates"] = {"G1_future_effect": g1_ok, "G2_ablation_works": g2_ok,
                    "G3_cell_size": g3_ok, "SEL_vs_random_positive": sel_pos,
                    "SEL_vs_random_negative": sel_neg}
    res["verdict"] = verdict
    json.dump(res, open(OUT, "w"), indent=2)

    print("\n===== STAGING SELECTIVITY: pre-caching vs breadcrumbs (amended) =====")
    for kind, label in (("g2", "G2 t=m-1 (definitional)"), ("primary", "PRIMARY t=m-5")):
        if kind not in res:
            continue
        d = res[kind]
        print(f"\n  [{label}]  {d['n_triples']} triples / {d['n_episodes']} episodes")
        print(f"    d_future   T {d['d_future_T']:+.4f} vs C {d['d_future_C']:+.4f}   "
              f"p={d['p_future']:.3g}   eps T>C {d['eps_future_T_gt_C']}/{d['n_episodes']}")
        print(f"    d_current  T {d['d_current_T']:+.4f} vs C {d['d_current_C']:+.4f}   "
              f"p={d['p_current']:.3g}      (KL secondary: {d['kl_current_T']:.5f} / "
              f"{d['kl_current_C']:.5f})")
        print(f"    d_random   T {d['d_future_T']:+.4f} fut / {d['d_current_T']:+.4f} now   vs "
              f"R {d['d_future_R']:+.4f} fut / {d['d_current_R']:+.4f} now")
        if kind == "g2":
            print("    [SEL is structurally 0 at t=m-1: the 'next token' IS the mention, so the")
            print("     future and present measures are the same quantity. Not a result.]")
        else:
            print(f"    *** SEL vs RANDOM (primary)  = {d['SEL_vs_random']:+.4f}  "
                  f"p={d['SEL_vs_random_p']:.3g}  positive in "
                  f"{d['eps_SEL_vs_random_positive']}/{d['n_episodes']} eps ***")
            print(f"        SEL vs concept (secondary) = {d['SEL_vs_concept']:+.4f}  "
                  f"p={d['SEL_vs_concept_p']:.3g}  positive in "
                  f"{d['eps_SEL_vs_concept_positive']}/{d['n_episodes']} eps")
    print(f"\n  gates: {res['gates']}")
    print(f"  -> {res['verdict']}")
    print(f"results -> {OUT}")
    print("=====================================================================")


if __name__ == "__main__":
    main(probe_only=(len(sys.argv) > 1 and sys.argv[1] == "probe"))
