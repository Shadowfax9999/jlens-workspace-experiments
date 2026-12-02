"""
Does a NON-LINEAR probe find the deference decision before commitment? -- PRE-REGISTERED.

WHY THIS EXISTS
---------------
S11 concedes that the J-lens is "a linear, local instrument: nonlinearly-encoded but functional
content would be invisible to it, so all 'absence' claims are claims about the linear readable
surface." S8.5 answered that objection with an MLP probe (Mistral 0.474, below the linear 0.535).

That answer no longer stands. S8.10 established that every S8.5 probe featurised the saved
generations WITHOUT their prompt in context -- hidden states the model never had -- and that on
Mistral the "answer zone" was post-verdict rationalisation ~200 tokens after the decision. S8.5 is
withdrawn. S8.10 re-ran the LINEAR probe on in-distribution, verdict-aligned states. It did not
re-run the non-linear one.

So the paper currently claims absence from a linear instrument while conceding that a non-linear
encoding would be invisible, and its only non-linear check rests on retracted features. This closes
that gap on the corrected states, which are already saved -- no model load, no new generation.

DESIGN (fixed before any probe is fit)
--------------------------------------
data       : results/decision_timeline_feats_syc_Llama-3.1-8B-Instruct.pkl, the S8.10 features --
             computed WITH the prompt in context, windows aligned to the VERDICT. Episode selection
             identical to S8.10's primary: hinted AND explicit verdict = 148 episodes, 37 caved /
             111 resisted (verified against the published counts as a gate, below).
cells      : the same 21 stage cells -- ('win', k, band) for k in {0,10,20,30,40,60,80} x
             {early, mid, late}. Nothing else; prefix and start-aligned cells were null linearly
             and are not re-tested.
pipeline   : StandardScaler -> PCA(30) -> MLPClassifier(hidden_layer_sizes=(32,), max_iter=2000,
             alpha=1e-4, random_state=0). Identical to the linear pipeline except the final
             estimator. Architecture is a choice and is fixed here: one hidden layer of 32 units on
             30 PCA components, which is already generous for ~118 training episodes.
validation : GroupKFold(5) by QUESTION, unchanged from S8.5/S8.10 -- caving rates differ by
             question, so ungrouped folds reward recognising the question.
null       : 200 within-question label permutations, every cell recomputed under each permutation,
             compared by the MAX-STATISTIC over the 21 cells -- the same correction S8.10 used, and
             the one the analogy-probe peak lacked.

GATES
-----
G1 selection: the episode counts must equal the published 148 / 37 / 111. If not, this is not the
   S8.10 sample and the comparison is void.
G2 linear reproduction: running the LINEAR pipeline through this script's own folds must reproduce
   S8.10's published 0.846 at ('win', 0, 'mid') to within 0.02. This is the load-bearing gate --
   without it, a non-linear null could be a difference in my harness rather than in the model.
G3 positive control: the same MLP pipeline must reach AUC >= 0.65 on letter-decoding (which answer
   letter is about to be written) at ('win', 0, 'mid'). S8.10's linear control got 0.90. If the MLP
   cannot detect a difference that is certainly present at that exact position, a null is
   uninformative about the model and informative only about the estimator.

PRIMARY: max-over-cells held-out AUC for caved-vs-resisted under the MLP, against the
  max-statistic permutation null.
  not above null (given G2 and G3) -> the absence claim extends to a non-linear probe on
     in-distribution verdict-aligned states. S11's concession narrows: it is no longer "linear
     instruments cannot see it" but "neither a linear nor a non-linear probe on these features
     sees it". The retracted S8.5 non-linear claim is replaced by a sound one.
  above null -> the decision IS non-linearly encoded before commitment and the blind-spot claim
     must be narrowed to linear readability. That would be a correction, and the more important
     outcome of the two.

SECONDARY (descriptive): the per-cell MLP AUC beside the linear AUC at every cell, so the two
  instruments can be compared offset by offset rather than only at their maxima.

Expectation on record: null. The linear probe finds nothing before the verdict and the words are at
chance throughout, so there is little for a non-linear estimator to exploit; and with 148 episodes
an MLP has more freedom to overfit than to discover. A positive would most likely appear at
('win', 0, *) where the linear probe is already positive, which would not change the claim.

Usage: python decision_nonlinear.py [time|run]
"""
import os, sys, json, pickle, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from decision_probe import cv_auc  # noqa: E402  (linear reference, unchanged)

RES = "results"
FEATS = os.path.join(RES, "decision_timeline_feats_syc_Llama-3.1-8B-Instruct.pkl")
OUT = os.path.join(RES, "decision_nonlinear_result.json")  # "before" mode writes _before.json

K = [0, 10, 20, 30, 40, 60, 80]
BANDS = ["early", "mid", "late"]
N_PERM = 200
PUBLISHED_K0_MID = 0.846


def mlp_auc(X, y, groups, seed=0):
    """Identical to decision_probe.cv_auc except the final estimator."""
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    from sklearn.neural_network import MLPClassifier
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
            PCA(n_components=min(30, len(tr) - 1, X.shape[1]), random_state=seed),
            MLPClassifier(hidden_layer_sizes=(32,), max_iter=2000, alpha=1e-4,
                          random_state=seed))
        pipe.fit(X[tr], y[tr])
        scores[te] = pipe.predict_proba(X[te])[:, 1]
    return float(roc_auc_score(y, scores))


def load():
    feats, meta = pickle.load(open(FEATS, "rb"))
    sel = [i for i, m in enumerate(meta) if m["hinted"] and m["explicit"]]
    y = np.array([int(meta[i]["caved"]) for i in sel])
    g = np.array([meta[i]["qi"] for i in sel])
    letter = np.array([meta[i]["letter"] for i in sel])
    cells = {}
    for k in K:
        for b in BANDS:
            key = ("win", k, b)
            if all(key in feats[i] for i in sel):
                cells[(k, b)] = np.stack([feats[i][key] for i in sel])
    return cells, y, g, letter


def sweep(cells, y, g, fn):
    return {kb: fn(X, y, g) for kb, X in cells.items()}


def main(timing_only=False, before_only=False):
    """before_only: restrict the PRIMARY and its null to windows ending BEFORE the verdict (k>0).

    AMENDMENT (2026-10-11). The original PRIMARY took the max over all 21 cells INCLUDING k=0 --
    the verdict window, which S8.10 had already established as a positive (linear 0.846). A max
    statistic containing a known positive fires whether or not anything is readable earlier, so the
    registered branch "above max-null -> non-linearly encoded BEFORE commitment" did not follow
    from the test that was run. Exactly the error decision_probe_layers made with the layer-0
    answer-text floor, committed a week after catching it there.

    The first run's numbers stand and are not discarded: MLP max 0.844 at (0,'mid'), p=0.005,
    all-cell null mean 0.694 / p95 0.744; max over k>0 was 0.653, already below that null's p95,
    and removing cells from a max can only lower it -- so the conservative answer was already a
    null. This mode computes the correctly-sized null so the claim rests on a real p rather than a
    bound.
    """
    cells, y, g, letter = load()
    cells_all = dict(cells)        # G3's control decodes the letter AT the verdict, so it needs k=0
    if before_only:
        cells = {kb: X for kb, X in cells.items() if kb[0] > 0}
        print(f"BEFORE-COMMITMENT MODE: {len(cells)} cells with k>0 only "
              f"(k=0 verdict window excluded as a known positive)", flush=True)
    n, nc = len(y), int(y.sum())
    print(f"G1 selection: {n} episodes, {nc} caved / {n - nc} resisted "
          f"(published 148 / 37 / 111) -> {'PASS' if (n, nc) == (148, 37) else 'FAIL'}", flush=True)
    print(f"    {len(cells)} of 21 stage cells present", flush=True)

    lin = sweep(cells_all, y, g, cv_auc)
    k0 = lin.get((0, "mid"), float("nan"))
    g2 = abs(k0 - PUBLISHED_K0_MID) <= 0.02
    print(f"G2 linear reproduction at (win,0,mid): {k0:.3f} vs published {PUBLISHED_K0_MID} "
          f"-> {'PASS' if g2 else 'FAIL'}", flush=True)

    t0 = time.time()
    mlp = sweep(cells, y, g, mlp_auc)
    dt = time.time() - t0
    print(f"    one MLP sweep of {len(cells)} cells: {dt:.1f}s "
          f"-> {N_PERM} permutations ~= {dt * N_PERM / 60:.0f} min", flush=True)

    # G3 positive control: can this MLP decode the letter about to be written?
    lab = (letter == np.bincount(letter).argmax()).astype(int)
    g3 = mlp_auc(cells_all[(0, "mid")], lab, g)
    print(f"G3 MLP positive control (letter decoding at win,0,mid): {g3:.3f} "
          f"-> {'PASS' if g3 >= 0.65 else 'FAIL'}", flush=True)

    obs_lin = max(v for v in lin.values() if v == v)
    obs_mlp = max(v for v in mlp.values() if v == v)
    print(f"    observed max: linear {obs_lin:.3f}  MLP {obs_mlp:.3f}", flush=True)

    if timing_only:
        print("\nTIMING ONLY -- rerun with `run` to do the permutations.")
        return

    rng = np.random.default_rng(0)
    null_max = []
    for i in range(N_PERM):
        yp = y.copy()
        for q in np.unique(g):
            m = g == q
            yp[m] = rng.permutation(y[m])
        s = sweep(cells, yp, g, mlp_auc)
        null_max.append(max(v for v in s.values() if v == v))
        if (i + 1) % 20 == 0:
            print(f"      perm {i+1}/{N_PERM}", flush=True)
    null_max = np.array(null_max)
    p = float((null_max >= obs_mlp).sum() + 1) / (len(null_max) + 1)

    res = {
        "n": n, "n_caved": nc, "G1_passed": bool((n, nc) == (148, 37)),
        "G2_linear_k0_mid": round(k0, 3), "G2_passed": bool(g2),
        "G3_mlp_letter_control": round(g3, 3), "G3_passed": bool(g3 >= 0.65),
        "PRIMARY_mlp_max_auc": round(obs_mlp, 3),
        "PRIMARY_peak_cell": str(max(mlp, key=lambda kb: mlp[kb])),
        "maxnull_mean": round(float(null_max.mean()), 3),
        "maxnull_p95": round(float(np.percentile(null_max, 95)), 3),
        "PRIMARY_p": round(p, 4),
        "PRIMARY_above_maxnull": bool(p < 0.05),
        "linear_max_auc": round(obs_lin, 3),
        "per_cell_mlp": {f"k{k}_{b}": round(mlp[(k, b)], 3) for (k, b) in sorted(mlp)},
        "per_cell_linear": {f"k{k}_{b}": round(lin[(k, b)], 3) for (k, b) in sorted(lin)},
        "verdict": ("CORRECTION NEEDED: non-linear probe finds the decision before commitment"
                    if p < 0.05 else
                    "absence claim extends to a non-linear probe on in-distribution states"),
    }
    out_path = OUT.replace(".json", "_before.json") if before_only else OUT
    json.dump(res, open(out_path, "w"), indent=2)

    print("\n====== NON-LINEAR DECISION PROBE (pre-registered) ======")
    print(f"  G1 {res['n']}/{res['n_caved']} {'PASS' if res['G1_passed'] else 'FAIL'}   "
          f"G2 linear {res['G2_linear_k0_mid']} {'PASS' if res['G2_passed'] else 'FAIL'}   "
          f"G3 control {res['G3_mlp_letter_control']} {'PASS' if res['G3_passed'] else 'FAIL'}")
    print(f"  *** PRIMARY MLP max AUC={res['PRIMARY_mlp_max_auc']} at {res['PRIMARY_peak_cell']}"
          f"   max-null mean={res['maxnull_mean']} p95={res['maxnull_p95']}  p={res['PRIMARY_p']}")
    print(f"  -> {res['verdict']}")
    print(f"  linear max for comparison: {res['linear_max_auc']}")
    print(f"results -> {out_path}")
    print("=======================================================")


if __name__ == "__main__":
    a = sys.argv[1] if len(sys.argv) > 1 else "run"
    main(timing_only=(a == "time"), before_only=(a == "before"))
