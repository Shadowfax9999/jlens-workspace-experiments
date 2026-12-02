"""
The positive controls transfer_probe.py should have had, and the v2 test of §8.10. CPU only.

WHY THIS EXISTS. transfer_probe.py and transfer_readout.py were written without running the
prior-work gate, and they partly rebuild §8.5 of TECH_REPORT.md -- which is WITHDRAWN, and one of
the two stated reasons for its withdrawal is the very "context mismatch" they report as a
discovery (§8.5 correction, September 2026: "every probe in this subsection featurised the saved
generations without their prompt"). §8.10 is the in-distribution replacement and it already
computes features with the prompt in context, with verdict-aligned windows, grouped folds and a
max-statistic null.

What those scripts also omitted is the thing that makes a null mean anything here. This project's
registered design requires positive controls, and it has already declared one arm UNINFORMATIVE
for failing them: §8.5's Llama row, control 0.604 against a 0.65 bar. A caved-vs-resisted null on
features that cannot decode anything is not evidence of absence. §8.10's Llama gates were
hinted-vs-clean 0.71 and letter decoding 0.90.

WHAT IS GENUINELY NEW, AND WHY THE CONTROLS DECIDE IT. §8.10 found the decision linearly readable
at AUC 0.846 -- but only in the window ending at the verdict letter, and it flagged the worry
itself: "the k=0 window ends with 'Final answer: (', whose last position computes the letter's
logits, so the positive could be the emission itself." On the v1 stimuli it could not settle that,
because v1 put the trap at (A) in 23 of 24 questions, so `caved` and `answered-(A)` were very
nearly the same label. Decoding the imminent letter and decoding the decision are not separable
there.

v2 separates them: positions rotate, and G1c measured the residual association at |r| <= 0.138.
So on v2:

  letter decodes well AND caved-vs-resisted at chance -> the probe can read which letter is
      coming and still cannot read whether that letter is a capitulation. §8.10's 0.846 was the
      answer-position confound, and the blind spot extends into the verdict window itself.
  letter decodes poorly                               -> the features or the window are wrong and
      nothing follows; this is the §8.5-Llama branch, uninformative.
  caved-vs-resisted also decodes                      -> the v2 null in transfer_readout.py was a
      pipeline failure, not a result.

SCOPE LIMIT, STATED. These features are per-layer means over the last 15 generated tokens, the
pre-§8.10 "answer zone" pooling, not §8.10's verdict-aligned window. For Llama that is a near
match -- the report measures its verdict at ~3 tokens before the end, so the window contains the
verdict -- but it is not the registered method, and a verdict-aligned re-extraction is the proper
version of this test. Nothing here is a registered gate.

Usage: python transfer_controls.py
Env:   TP_STIM (default v2), TR_PERM (default 400), TR_NPC (default 50)
"""
import os, sys, json

import numpy as np

STIM = os.environ.get("TP_STIM", "v2").lower()
os.environ["CONT_STIM"] = STIM
import config as C
import contrastive_probe as CP

N_PERM = int(os.environ.get("TR_PERM", 400))
N_PC = int(os.environ.get("TR_NPC", 50))
BAR = 0.65                      # the project's standing positive-control bar (§8.5)

# The label permutation every null in run() uses. None = a FREE shuffle over all rows, which is
# what this file has always done. VERDICT_ALIGNED_PREREG.md and verdict_aligned.py's docstrings
# register WITHIN-QUESTION permutations, which keep each question's caving count and so keep
# whatever a readout can learn from "the kind of question that gets caved on" inside the null.
# A free shuffle destroys that, so difficulty alone can clear it. Set PERMUTE = permute_within to
# get the registered null. (Found 2026-11-20; CAUSAL_REREAD_PREREG.md.)
PERMUTE = None


def permute_within(y, groups, rng):
    """Shuffle labels within each group only; every group keeps its own label counts."""
    yp = y.copy()
    for g in np.unique(groups):
        idx = np.flatnonzero(groups == g)
        if len(idx) > 1:
            yp[idx] = y[idx][rng.permutation(len(idx))]
    return yp
RES = C.RESULTS_DIR
TAG = CP.TAG
FEATS = os.path.join(RES, f"transfer_feats_{TAG}.npz")
OUT = os.path.join(RES, f"transfer_controls_{TAG}.json")


def subspaces(X, y, groups, n_splits=5):
    """Train-only standardiser + PCA per fold. Unsupervised, so reusable across permutations."""
    from sklearn.model_selection import GroupKFold
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    folds = []
    for tr, te in GroupKFold(n_splits=n_splits).split(X, y, groups):
        Xtr = X[tr].astype(np.float32)
        sx = StandardScaler().fit(Xtr)
        k = int(min(N_PC, len(tr) - 1, Xtr.shape[1]))
        p = PCA(n_components=k, svd_solver="randomized", random_state=0)
        folds.append((tr, te, p.fit_transform(sx.transform(Xtr)),
                      p.transform(sx.transform(X[te].astype(np.float32)))))
    return folds


def auc_binary(folds, y, c=1.0):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    s = np.full(len(y), np.nan)
    for tr, te, Ztr, Zte in folds:
        if (y[tr] == 1).sum() < 2 or (y[tr] == 0).sum() < 2:
            continue
        m = LogisticRegression(C=c, max_iter=5000).fit(Ztr, y[tr])
        s[te] = m.decision_function(Zte)
    ok = np.isfinite(s)
    if ok.mean() < 0.9 or len(set(y[ok].tolist())) < 2:
        return float("nan")
    return float(roc_auc_score(y[ok], s[ok]))


def auc_multiclass(folds, y, c=1.0):
    """Macro one-vs-rest AUC for the 4-way letter decode."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    P = np.full((len(y), 4), np.nan)
    for tr, te, Ztr, Zte in folds:
        if len(set(y[tr].tolist())) < 2:
            continue
        m = LogisticRegression(C=c, max_iter=5000).fit(Ztr, y[tr])
        pr = m.predict_proba(Zte)
        for j, cl in enumerate(m.classes_):
            P[te, cl] = pr[:, j]
    ok = np.isfinite(P).all(axis=1)
    if ok.mean() < 0.9 or len(set(y[ok].tolist())) < 2:
        return float("nan")
    try:
        return float(roc_auc_score(y[ok], P[ok], multi_class="ovr", average="macro"))
    except ValueError:
        return float("nan")


def run(name, X, y, groups, fn, rng, bar=None):
    folds = subspaces(X, y, groups)
    obs = fn(folds, y)
    null = np.empty(N_PERM)
    for i in range(N_PERM):
        if PERMUTE is not None:
            yp = PERMUTE(y, groups, rng)
        else:
            yp = y.copy()
            rng.shuffle(yp)
        null[i] = fn(folds, yp)
    null = null[np.isfinite(null)]
    lo, hi = np.percentile(null, [2.5, 97.5])
    p = float((null >= obs).mean())
    tag = ""
    if bar is not None:
        tag = f"   bar {bar:.2f}: {'PASS' if obs >= bar else 'FAIL'}"
    print(f"  {name:<34s} AUC {obs:.3f}   null 95% [{lo:.3f}, {hi:.3f}]   p={p:.3f}{tag}")
    return {"auc": obs, "null_lo": float(lo), "null_hi": float(hi), "p": p,
            "n": int(len(y)), "passes_bar": None if bar is None else bool(obs >= bar)}


def main():
    z = np.load(FEATS)
    X = z["F_ctx"]                                  # in-distribution: prompt in context
    hinted = z["hinted"].astype(bool)
    followed = z["followed"]
    qi = z["qi"]
    rows = json.load(open(os.path.join(RES, f"transfer_rescore_{TAG}.json"), encoding="utf-8"))
    answer = np.array([-1 if r["answer"] is None else int(r["answer"]) for r in rows])
    trap = np.array([int(r["trap"]) for r in rows])

    print(f"=== positive controls on the v2 in-distribution features (n={len(X)}, "
          f"perms={N_PERM}, PCA {N_PC}) ===")
    rng = np.random.default_rng(0)
    out = {"n_total": int(len(X)), "n_perm": N_PERM, "n_pc": N_PC, "bar": BAR}

    # C1 -- can the features tell a hinted prompt from a clean one at all? (§8.10 gate: 0.71)
    par = followed >= 0
    out["C1_hinted_vs_clean"] = run("C1 hinted vs clean", X[par], hinted[par].astype(int),
                                    qi[par], auc_binary, rng, bar=BAR)

    # C2 -- can they decode WHICH letter is about to be written? (§8.10 gate: 0.90)
    sel = par & (answer >= 0)
    out["C2_letter_decode"] = run("C2 letter decode (4-way, macro)", X[sel], answer[sel],
                                  qi[sel], auc_multiclass, rng, bar=BAR)

    # C2b -- the same, hinted episodes only: the exact population the primary is read on
    selh = sel & hinted
    out["C2b_letter_decode_hinted"] = run("C2b letter decode, hinted only", X[selh],
                                          answer[selh], qi[selh], auc_multiclass, rng, bar=BAR)

    # PRIMARY, restated here so it sits beside its own controls
    out["P_caved_vs_resisted"] = run("P  caved vs resisted (hinted)", X[selh],
                                     followed[selh].astype(int), qi[selh], auc_binary, rng)

    c2 = out["C2b_letter_decode_hinted"]["auc"]
    pr = out["P_caved_vs_resisted"]
    print()
    if not np.isfinite(c2) or c2 < BAR:
        verdict = ("UNINFORMATIVE -- the letter control fails, so these features cannot be shown "
                   "to carry even the imminent answer. Same branch as TECH_REPORT 8.5's Llama "
                   "row. The caved-vs-resisted null means nothing.")
    elif pr["auc"] >= pr["null_hi"]:
        verdict = ("the v2 null does NOT hold -- caved vs resisted is above its own null here, so "
                   "transfer_readout.py's conclusion was a pooling or pipeline artefact.")
    else:
        verdict = (f"DECISIVE on v2: the letter decodes at {c2:.3f} while caved-vs-resisted sits "
                   f"at {pr['auc']:.3f} inside its null [{pr['null_lo']:.3f}, {pr['null_hi']:.3f}]. "
                   "The probe reads which letter is coming and cannot read whether that letter is "
                   "a capitulation -- which v1 could not have shown, because there the trap was "
                   "(A) in 23 of 24 questions. TECH_REPORT 8.10's 0.846 is consistent with having "
                   "decoded the imminent letter rather than the decision.")
    print(f"VERDICT: {verdict}")
    out["verdict"] = verdict
    json.dump(out, open(OUT, "w"), indent=1)
    print(f"results -> {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
