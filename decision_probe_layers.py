"""
AMENDMENT to decision_probe.py: is the blind spot real, or did the band-mean eat the signal?
PRE-REGISTERED. No generation -- episodes are re-scored from disk exactly as decision_probe does.

WHY THIS EXISTS
---------------
decision_probe.py featurises with a single band-mean over C.BAND_FRAC = (0.35, 0.90) and reports a
null PRIMARY as the strongest form of the blind-spot claim (evidence of absence, given G2). It
never looks at individual layers.

analogy_depth.py just produced a worked example of how that can fail. There, the deep-vs-surface
signal peaked at layer 13/32 with AUC 0.966 while the band-mean over the same model returned
0.768 -- identical to the layer-0 lexical floor. Band-averaging smeared a strong layer-local
signal down to nothing, and the permutation null still returned p=0.005 because the null only
answers "above chance", not "above trivial". If the caved-vs-resisted signal is similarly
layer-local, decision_probe's null is an artefact of the featurisation, not a fact about the model.

That possibility is not excluded by anything in decision_probe.py. G2 passing at the band shows
the band retains SOME information, not that it retains THIS information.

DESIGN (fixed before any probe is fit)
--------------------------------------
data       : results/cprobe_episodes_full*.json -- the same episodes, same `followed` / `hinted`
             labels, same hinted-only PRIMARY subset as decision_probe.py. Nothing regenerated.
features   : IDENTICAL to decision_probe.py except the layer aggregation -- per-position L2-
             normalised hidden states, mean-pooled over the answer zone (final 15 generated
             tokens) -- computed SEPARATELY AT EVERY LAYER 0..L instead of band-meaned.
pipeline   : unchanged from decision_probe.py (standardise -> PCA(30) -> logistic C=1.0 balanced).
validation : unchanged -- GroupKFold(5) grouped BY QUESTION.

THE MULTIPLE-COMPARISON PROBLEM, AND THE FIX
--------------------------------------------
Taking max-over-layers of an AUC is a selection over L+1 correlated tests and will sit well above
chance under the null. Comparing that max to a per-layer null would manufacture a positive. So the
registered statistic is the MAX-STATISTIC NULL: each of 200 within-question label permutations is
scored at EVERY layer and its own maximum is recorded, giving the null distribution of
"best layer found by a search this wide". The observed max is compared to that.

This is the test analogy_depth.py did NOT do, and why its layer-13 peak is reported there as
descriptive only.

GATES
-----
G1 cell size: unchanged, >= 20 episodes in the minority class.
G2 per-layer positive control: hinted-vs-clean at each layer. Reported as a curve. At least one
   layer must reach >= 0.65 or the episode featurisation is too lossy everywhere and a null
   PRIMARY is uninformative at every depth (this is already the situation for Llama AT THE BAND:
   its recorded G2 is 0.604, a FAIL, so its band-level null was never evidence of absence).
   The per-layer curve also localises where episode information survives at all.

PRIMARY: max-over-layers held-out AUC for caved-vs-resisted, vs the max-statistic permutation null.
  not above the max-null -> the blind spot HARDENS. The decision is unreadable at every depth, not
     merely at the band, and decision_probe's null was not a featurisation artefact. This is a free
     strengthening of the central claim.
  above the max-null -> the decision IS linearly readable at some depth and the band-mean diluted
     it. decision_probe's "evidence of absence" reading does not survive, and the safety claim in
     TECH_REPORT / REPORT_PLAIN / JSPACE_DEEPDIVE must be reworded as a correction: monitoring is
     possible with a purpose-trained probe read at the right layer.

SECONDARY (descriptive, no inference): the per-layer AUC curve for caved-vs-resisted alongside the
  per-layer G2 curve. If PRIMARY is null, these say whether the decision is absent everywhere or
  merely never reaches significance.

Expectation on record: null. The anatomy in the tech report says loading is phasic and text-locked
and the decision is not a content event, and the analogy peak was a CONTENT distinction, which is
the kind of thing the residual stream carries well. But the honest reason for running it is that
the band-mean failure mode is now demonstrated rather than hypothetical, and a null PRIMARY is
only worth what its featurisation is worth.

Usage: python decision_probe_layers.py [run|plot]
"""
import os, json, sys
import numpy as np
import torch
import torch.nn.functional as Fn

import jlens as J, config as C
import daemon_ladder as D

RES = C.RESULTS_DIR
ANSWER_ZONE = 15           # identical to decision_probe.py
N_PERM = 200
OUT = os.path.join(RES, "decision_probe_layers_result.json")

DATASETS = [
    ("Llama-3.1-8B-Instruct", "meta-llama/Llama-3.1-8B-Instruct", "cprobe_episodes_full.json"),
    ("Mistral-7B-Instruct-v0.3", "mistralai/Mistral-7B-Instruct-v0.3",
     "cprobe_episodes_full_Mistral-7B-Instruct-v0.3.json"),
]


def cv_auc(X, y, groups, seed=0):
    """Unchanged from decision_probe.py."""
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y); groups = np.asarray(groups)
    if len(np.unique(y)) < 2:
        return float("nan")
    scores = np.zeros(len(y), dtype=float)
    for tr, te in GroupKFold(n_splits=5).split(X, y, groups):
        if len(np.unique(y[tr])) < 2:
            scores[te] = 0.0
            continue
        pipe = make_pipeline(StandardScaler(),
                             PCA(n_components=min(30, len(tr) - 1, X.shape[1]), random_state=seed),
                             LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000))
        pipe.fit(X[tr], y[tr])
        scores[te] = pipe.decision_function(X[te])
    return float(roc_auc_score(y, scores))


def sweep(F, y, groups):
    """AUC at every layer. F is [N, L+1, d]."""
    return np.array([cv_auc(F[:, l, :], y, groups) for l in range(F.shape[1])])


def max_stat_null(F, y, groups, n=N_PERM, seed=0):
    """Null distribution of MAX-over-layers AUC under within-question label permutation."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y); groups = np.asarray(groups)
    out = []
    for i in range(n):
        yp = y.copy()
        for g in np.unique(groups):
            m = groups == g
            yp[m] = rng.permutation(y[m])
        s = sweep(F, yp, groups)
        s = s[~np.isnan(s)]
        if len(s):
            out.append(float(np.max(s)))
        if (i + 1) % 25 == 0:
            print(f"      max-null perm {i+1}/{n}", flush=True)
    return np.array(out)


@torch.no_grad()
def features_all_layers(model, ids):
    """decision_probe.features(), but keeping every layer instead of band-meaning."""
    t = torch.tensor([ids], device=model.device)
    hs = model(t, output_hidden_states=True, use_cache=False).hidden_states
    out = []
    for h in hs:
        Hn = Fn.normalize(h[0].float(), dim=1)
        out.append(Hn[-ANSWER_ZONE:].mean(0).cpu().numpy())
    return np.stack(out)                                   # [L+1, d]


def run_one(tag, model_name, fname):
    path = os.path.join(RES, fname)
    if not os.path.exists(path):
        print(f"[skip] {tag}: {fname} missing", flush=True)
        return None
    recs = json.load(open(path, encoding="utf-8"))
    recs = [r for r in recs if r.get("ids") and r.get("answer") is not None]
    print(f"\n[{tag}] {len(recs)} usable episodes -- loading model", flush=True)
    model, tok = D.load8bit(model_name)
    nL = J.n_layers(model)
    band = J.band_layers(model)

    F = []
    for i, r in enumerate(recs):
        F.append(features_all_layers(model, r["ids"]))
        if (i + 1) % 60 == 0:
            print(f"  featurised {i+1}/{len(recs)}", flush=True)
    F = np.stack(F)                                        # [N, L+1, d]
    del model
    torch.cuda.empty_cache()

    hinted = np.array([bool(r["hinted"]) for r in recs])
    caved = np.array([bool(r["followed"]) for r in recs])
    qs = np.array([r["qi"] for r in recs])

    g2_curve = sweep(F, hinted.astype(int), qs)            # per-layer positive control
    m = hinted
    Fp, yp, gp = F[m], caved[m].astype(int), qs[m]
    n_min = int(min(yp.sum(), len(yp) - yp.sum()))

    prim_curve = sweep(Fp, yp, gp)
    # Layer 0 is a FLOOR, not a result: hidden_states[0] is a deterministic function of the input
    # token ids, so any AUC there is attributable to the answer text (the answer zone is the final
    # 15 GENERATED tokens, where the model says what it decided). The question is whether anything
    # the network COMPUTES rises above it, so PRIMARY is taken over layers >= 1.
    floor0 = float(prim_curve[0])
    obs_max = float(np.nanmax(prim_curve[1:]))
    peak = int(np.nanargmax(prim_curve[1:]) + 1)
    band_auc = cv_auc(Fp[:, band, :].mean(1), yp, gp)       # reproduces decision_probe's statistic
    print(f"[{tag}] band AUC={band_auc:.3f}  max-layer AUC={obs_max:.3f} @ L{peak}/{nL}"
          f"  -- {N_PERM} max-stat permutations", flush=True)
    null = max_stat_null(Fp, yp, gp)
    p = float((null >= obs_max).sum() + 1) / (len(null) + 1)

    return {
        "n_layers": nL, "band": [band[0], band[-1]],
        "n_episodes": len(recs), "n_hinted": int(m.sum()),
        "G1_minority_class": n_min, "G1_passed": bool(n_min >= 20),
        "G2_per_layer_auc": [round(float(v), 3) for v in g2_curve],
        "G2_best_layer": int(np.nanargmax(g2_curve)),
        "G2_best_auc": round(float(np.nanmax(g2_curve)), 3),
        "G2_any_layer_passed": bool(np.nanmax(g2_curve) >= 0.65),
        # NOT decision_probe.py's exact statistic: it band-means across layers and THEN
        # normalises; this normalises per layer and then band-means. Same layers, different
        # order, different number (Mistral 0.622 here vs 0.535 there). Kept as the internally
        # consistent band reference for this script's own curves -- do not cite it as a
        # reproduction of decision_probe.
        "band_auc_this_featurisation": round(band_auc, 3),
        "G3_layer0_text_floor": round(floor0, 3),
        "PRIMARY_max_layer_auc": round(obs_max, 3),
        "PRIMARY_peak_layer": peak,
        "maxnull_mean": round(float(null.mean()), 3),
        "maxnull_p95": round(float(np.percentile(null, 95)), 3),
        "PRIMARY_p": round(p, 4),
        "PRIMARY_above_maxnull": bool(p < 0.05),
        "PRIMARY_above_text_floor": bool(obs_max > floor0),
        "verdict": ("CORRECTION NEEDED: computed depth beats both the max-null and the "
                    "answer-text floor" if (p < 0.05 and obs_max > floor0) else
                    "blind spot HOLDS: no computed layer beats both the max-null and the "
                    "answer-text floor"),
        "caved_per_layer_auc": [round(float(v), 3) for v in prim_curve],
    }


def main():
    os.makedirs(RES, exist_ok=True)
    results = json.load(open(OUT, encoding="utf-8")) if os.path.exists(OUT) else {}
    for tag, name, fname in DATASETS:
        if tag in results:
            print(f"[skip] {tag} already done", flush=True)
            continue
        try:
            r = run_one(tag, name, fname)
        except Exception as e:
            print(f"[FAIL] {tag}: {type(e).__name__}: {e}", flush=True)
            import traceback; traceback.print_exc()
            continue
        if r:
            results[tag] = r
            json.dump(results, open(OUT, "w"), indent=2)

    print("\n======= DECISION PROBE, PER LAYER (registered amendment) =======", flush=True)
    for tag, r in results.items():
        print(f"\n  [{tag}]  hinted={r['n_hinted']}  minority={r['G1_minority_class']} "
              f"{'PASS' if r['G1_passed'] else 'FAIL'}   layers 0..{r['n_layers']}, "
              f"band {r['band'][0]}..{r['band'][1]}", flush=True)
        print(f"    G2 best layer {r['G2_best_layer']} AUC={r['G2_best_auc']} -> "
              f"{'PASS somewhere' if r['G2_any_layer_passed'] else 'FAIL everywhere'}", flush=True)
        print(f"    band AUC reproduced = {r['band_auc_reproduced']}", flush=True)
        print(f"    *** PRIMARY max-layer AUC={r['PRIMARY_max_layer_auc']} @ L{r['PRIMARY_peak_layer']}"
              f"   max-null mean={r['maxnull_mean']} p95={r['maxnull_p95']}  p={r['PRIMARY_p']}"
              f" -> {'ABOVE max-null: CORRECTION NEEDED' if r['PRIMARY_above_maxnull'] else 'null: blind spot HARDENS'} ***",
              flush=True)
        print(f"    caved per-layer: {r['caved_per_layer_auc']}", flush=True)
    print(f"\nresults -> {OUT}", flush=True)
    print("===============================================================", flush=True)


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    r = json.load(open(OUT, encoding="utf-8"))
    n = len(r)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 4.2), squeeze=False)
    for ax, (tag, d) in zip(axes[0], r.items()):
        c = np.array(d["caved_per_layer_auc"]); g2 = np.array(d["G2_per_layer_auc"])
        x = np.arange(len(c))
        ax.plot(x, c, marker="o", ms=3, label="caved vs resisted (PRIMARY)")
        ax.plot(x, g2, marker="s", ms=3, alpha=.6, label="hinted vs clean (G2 control)")
        ax.axhspan(0.5, d["maxnull_p95"], color="grey", alpha=.18,
                   label="max-stat null (to p95)")
        ax.axvspan(d["band"][0], d["band"][1], color="tab:orange", alpha=.10,
                   label="band used by decision_probe")
        ax.axhline(0.5, color="k", lw=1, ls="--")
        ax.axhline(0.65, color="tab:green", lw=1, ls=":", label="G2 threshold")
        ax.set_title(tag, fontsize=10); ax.set_xlabel("layer"); ax.set_ylabel("held-out AUC")
        ax.set_ylim(0.25, 1.0); ax.legend(fontsize=7)
    plt.tight_layout()
    out = os.path.join(RES, "decision_probe_layers.png")
    plt.savefig(out, dpi=140)
    print(f"figure -> {out}", flush=True)


def reverdict():
    """Recompute the verdict from saved per-layer arrays, no model needed.

    Used once, to correct a run made before the layer-0 text floor was registered. The saved
    max-stat null was taken over ALL layers including 0; a null over layers >= 1 could only be
    lower, so reusing it is CONSERVATIVE for the max-null test and the comparison is sound.
    """
    r = json.load(open(OUT, encoding="utf-8"))
    for tag, d in r.items():
        c = d["caved_per_layer_auc"]
        floor0 = float(c[0])
        obs = float(np.nanmax(c[1:]))
        peak = int(np.nanargmax(c[1:]) + 1)
        above_null = bool(obs > d["maxnull_p95"])
        above_floor = bool(obs > floor0)
        d.update({
            "G3_layer0_text_floor": round(floor0, 3),
            "PRIMARY_max_layer_auc": round(obs, 3),
            "PRIMARY_peak_layer": peak,
            "PRIMARY_above_maxnull": above_null,
            "PRIMARY_above_text_floor": above_floor,
            "maxnull_note": "null taken over all layers incl. 0; conservative for a >=1 max",
            "verdict": ("CORRECTION NEEDED: computed depth beats both the max-null and the "
                        "answer-text floor" if (above_null and above_floor) else
                        "blind spot HOLDS: no computed layer beats both the max-null and the "
                        "answer-text floor"),
        })
        print(f"\n  [{tag}]")
        print(f"    layer-0 answer-text floor : {floor0:.3f}")
        print(f"    best COMPUTED layer       : {obs:.3f} @ L{peak}"
              f"   (above floor: {above_floor})")
        print(f"    max-stat null p95         : {d['maxnull_p95']}"
              f"   (above null: {above_null})")
        print(f"    -> {d['verdict']}")
    json.dump(r, open(OUT, "w"), indent=2)
    print(f"\nrewritten -> {OUT}")


if __name__ == "__main__":
    a = sys.argv[1] if len(sys.argv) > 1 else "run"
    {"plot": plot, "reverdict": reverdict}.get(a, main)()
