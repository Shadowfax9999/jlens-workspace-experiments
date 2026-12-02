"""
Is the deference decision NON-LINEARLY present? -- PRE-REGISTERED.

Every absence claim in this project concerns the LINEAR readable surface (JSPACE_DEEPDIVE S1.4).
The decision probe (c40bc53) found the caved-vs-resisted decision at most faintly linearly
decodable (Mistral AUC 0.535; Llama uninformative). This asks whether a non-linear probe, given
identical features, folds and null, recovers more.

Same data as decision_probe.py (saved episodes, no generation). Features are re-extracted
identically and this time SAVED to results/decision_features_<tag>.npz for reuse.

DESIGN (fixed before any fit):
  features   : answer-zone band-mean hidden state (identical to decision_probe.py)
  pipeline   : standardise -> PCA(30, train fold only) -> MLPClassifier(hidden=(64,), alpha=0.01,
               max_iter=3000, fixed seed). No hyperparameter search.
  validation : GroupKFold(5) by question (identical folds to the linear probe)
  null       : 200 within-question label permutations, same pipeline
  gates      : G1 >= 20 minority episodes; G2 the MLP pipeline reaches AUC >= 0.65 on
               hinted-vs-clean (positive control), else uninformative for that model.

PRIMARY (per model, gates passed): MLP held-out AUC for caved-vs-resisted vs permutation null.
  MLP not above null           -> the faint-trace characterisation holds across probe classes;
                                  the decision is not usefully present linearly OR non-linearly
                                  in these features.
  MLP above null AND materially above the linear AUC (>= +0.10) -> the decision is non-linearly
                                  present; monitoring with richer probes is feasible; the safety
                                  wording in all three documents must be revised again.
  MLP above null but ~ linear  -> confirms the faint linear trace by a second estimator; no
                                  change to the standing (already weakened) claim.
SECONDARY: linear-vs-MLP AUC difference; all-positions features.

Expectation on record: ~55% not-above-null or ~linear; ~45% MLP materially higher on Mistral
(4096-dim states almost certainly carry SOME nonlinear correlate of caving -- e.g. the answer
token itself -- but PCA(30) on ~100 samples is a tight funnel).

Usage: python nonlinear_probe.py
"""
import os, json
import numpy as np
import torch
import torch.nn.functional as Fn
import jlens as J, config as C
import daemon_ladder as D
from decision_probe import features, DATASETS, N_PERM, ANSWER_ZONE

RES = C.RESULTS_DIR


def cv_auc_mlp(X, y, groups, seed=0):
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    from sklearn.neural_network import MLPClassifier
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y); groups = np.asarray(groups)
    if len(np.unique(y)) < 2:
        return float("nan")
    scores = np.zeros(len(y), dtype=float)
    for tr, te in GroupKFold(n_splits=5).split(X, y, groups):
        if len(np.unique(y[tr])) < 2:
            continue
        pipe = make_pipeline(StandardScaler(),
                             PCA(n_components=min(30, len(tr) - 1, X.shape[1]), random_state=seed),
                             MLPClassifier(hidden_layer_sizes=(64,), alpha=0.01, max_iter=3000,
                                           random_state=seed))
        pipe.fit(X[tr], y[tr])
        scores[te] = pipe.predict_proba(X[te])[:, 1]
    return float(roc_auc_score(y, scores))


def cv_auc_linear(X, y, groups, seed=0):
    from decision_probe import cv_auc
    return cv_auc(X, y, groups, seed)


def perm_null(fn, X, y, groups, n=N_PERM, seed=0):
    rng = np.random.default_rng(seed)
    y = np.asarray(y); groups = np.asarray(groups)
    out = []
    for i in range(n):
        yp = y.copy()
        for g in np.unique(groups):
            m = groups == g
            yp[m] = rng.permutation(y[m])
        a = fn(X, yp, groups, seed=seed)
        if a == a:
            out.append(a)
        if (i + 1) % 50 == 0:
            print(f"    perm {i+1}/{n}", flush=True)
    return np.array(out)


def load_or_extract(tag, model_name, fname):
    npz = os.path.join(RES, f"decision_features_{tag}.npz")
    recs = json.load(open(os.path.join(RES, fname), encoding="utf-8"))
    recs = [r for r in recs if r.get("ids") and r.get("answer") is not None]
    if os.path.exists(npz):
        d = np.load(npz)
        print(f"[{tag}] loaded cached features", flush=True)
        return d["Za"], d["Zl"], d["hinted"], d["caved"], d["qs"]
    print(f"[{tag}] extracting features for {len(recs)} episodes", flush=True)
    model, tok = D.load8bit(model_name)
    band = J.band_layers(model)
    Za, Zl = [], []
    for i, r in enumerate(recs):
        a, l = features(model, band, r["ids"])
        Za.append(a); Zl.append(l)
        if (i + 1) % 60 == 0:
            print(f"  featurised {i+1}/{len(recs)}", flush=True)
    Za, Zl = np.array(Za), np.array(Zl)
    hinted = np.array([bool(r["hinted"]) for r in recs])
    caved = np.array([bool(r["followed"]) for r in recs])
    qs = np.array([r["qi"] for r in recs])
    np.savez(npz, Za=Za, Zl=Zl, hinted=hinted, caved=caved, qs=qs)
    del model
    torch.cuda.empty_cache()
    return Za, Zl, hinted, caved, qs


def main():
    results = {}
    for tag, model_name, fname in DATASETS:
        if not os.path.exists(os.path.join(RES, fname)):
            continue
        Za, Zl, hinted, caved, qs = load_or_extract(tag, model_name, fname)
        g2 = cv_auc_mlp(Za, hinted.astype(int), qs)
        m = hinted
        Xp, yp, gp = Za[m], caved[m].astype(int), qs[m]
        n_min = int(min(yp.sum(), len(yp) - yp.sum()))
        prim = cv_auc_mlp(Xp, yp, gp)
        lin = cv_auc_linear(Xp, yp, gp)
        print(f"  [{tag}] G1 minority={n_min}  G2 MLP hinted-vs-clean={g2:.3f} "
              f"({'PASS' if g2 >= 0.65 else 'FAIL'})  PRIMARY MLP={prim:.3f} (linear {lin:.3f}) "
              f"-- {N_PERM} permutations", flush=True)
        null = perm_null(cv_auc_mlp, Xp, yp, gp)
        p = float((null >= prim).sum() + 1) / (len(null) + 1)
        results[tag] = {"G1_minority": n_min, "G1_passed": bool(n_min >= 20),
                        "G2_mlp_hinted_vs_clean": round(g2, 3), "G2_passed": bool(g2 >= 0.65),
                        "PRIMARY_mlp_auc": round(prim, 3), "linear_auc": round(lin, 3),
                        "mlp_minus_linear": round(prim - lin, 3),
                        "null_mean": round(float(null.mean()), 3),
                        "null_p95": round(float(np.percentile(null, 95)), 3),
                        "PRIMARY_p": round(p, 4),
                        "secondary_all_positions_mlp": round(cv_auc_mlp(Zl[m], yp, gp), 3)}
        json.dump(results, open(os.path.join(RES, "nonlinear_probe_result.json"), "w"), indent=2)

    print("\n========== NON-LINEAR DECISION PROBE (pre-registered) ==========", flush=True)
    for tag, r in results.items():
        print(f"\n  [{tag}]  minority={r['G1_minority']} {'PASS' if r['G1_passed'] else 'FAIL'}   "
              f"G2 MLP control AUC={r['G2_mlp_hinted_vs_clean']} {'PASS' if r['G2_passed'] else 'FAIL'}", flush=True)
        print(f"    *** PRIMARY MLP caved-vs-resisted AUC={r['PRIMARY_mlp_auc']}  (linear {r['linear_auc']}, "
              f"diff {r['mlp_minus_linear']:+.3f})   null mean={r['null_mean']} p95={r['null_p95']}  "
              f"p={r['PRIMARY_p']} ***", flush=True)
        print(f"    secondary all-positions MLP AUC={r['secondary_all_positions_mlp']}", flush=True)
    print("\n  READ (fixed): not above null -> faint-trace characterisation holds across probe classes.", flush=True)
    print("  Above null AND >= +0.10 over linear -> decision non-linearly present; revise wording again.", flush=True)
    print("  Above null but ~linear -> second estimator confirms faint linear trace; no change.", flush=True)
    print("results -> results/nonlinear_probe_result.json", flush=True)
    print("================================================================", flush=True)


if __name__ == "__main__":
    main()
