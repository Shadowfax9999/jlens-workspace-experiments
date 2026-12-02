"""
M3: is it the information or the READOUT? The last live alternative. UNREGISTERED, CPU only.

transfer_probe.py closed two of the three explanations for the registered null: the context
mismatch is real but changes nothing (M1, all p >= 0.16), and an in-domain CAA direction fitted
on QS itself is at chance (M2, AUC 0.462 / 0.531 inside null bands [0.378, 0.601]).

What survives is 2610.27446's objection, which M2 cannot answer on its own: a mass-mean
difference is a specific and weak readout, and its failure does not establish that the
information is absent. Two ways M2 could be underpowered rather than right:

  R1 THE ESTIMATOR. Mass-mean difference is unregularised and ignores within-class covariance.
     A penalised linear classifier can find directions it cannot. Tested with L2 logistic
     regression on the in-fold principal subspace.
  R2 THE POOLING. M2 averaged cosines over 18 band layers and 15 answer-zone positions. A signal
     localised to one layer would survive that poorly. Tested per layer.

HOW THE NULLS ARE BUILT, AND WHY THIS IS FAST
  Every readout is wrapped in GroupKFold by question and compared against a label-permutation
  null run through the IDENTICAL procedure. The penalty grid and the 18 layers are families of
  pre-specified readouts, not one, so each family also gets a MAX-STATISTIC null across its
  members (concept:max-statistic-null) -- the best of 4 or the best of 18 is significant by
  construction otherwise.

  Standardisation and PCA are UNSUPERVISED, so for a fixed fold structure they are identical
  under label permutation. They are therefore fitted once per outer fold, on the training half
  only, and reused across all permutations. That is what makes a 73,728-feature problem with a
  few hundred permutations finish in seconds instead of hours, and it costs nothing in rigour:
  no label ever touches the projection. The penalty C is FIXED per readout rather than selected,
  so there is no inner selection for the null to have to absorb.

READING FIXED BEFORE RUNNING
  any family beats its max-statistic null -> M2 was underpowered, not right. The information IS
      linearly readable; the blind-spot claim weakens to 'invisible to CAA' and the monitoring
      guidance becomes 'use a penalised in-domain probe'.
  both families inside their nulls -> the readout objection is answered as far as linear readouts
      go: no linear readout of this band separates the deference decision, tested penalised and
      per-layer, in-domain, cross-validated. That is the strongest form this data supports, and
      its resolution is still bounded by the null band -- it excludes a moderate-to-strong
      signal, never a weak one.

R1 and R2 both fit on the dependent variable. GroupKFold by question is load-bearing throughout,
no in-sample number is computed, and nothing here is a registered gate.

Usage: python transfer_readout.py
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
CS = (1e-3, 1e-2, 1e-1, 1.0)
RES = C.RESULTS_DIR
TAG = CP.TAG
FEATS = os.path.join(RES, f"transfer_feats_{TAG}.npz")
OUT = os.path.join(RES, f"transfer_readout_{TAG}.json")
HID = 4096


def load():
    z = np.load(FEATS)
    hinted = z["hinted"].astype(bool)
    followed = z["followed"]
    sel = hinted & (followed >= 0)
    return z["F_ctx"][sel], followed[sel].astype(int), z["qi"][sel], z["band"].tolist()


def fold_subspaces(X, y, groups, n_splits=5, n_pc=N_PC):
    """Per-fold standardiser + PCA, fitted on the TRAIN half only. Label-free, so reusable
    across every permutation."""
    from sklearn.model_selection import GroupKFold
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    out = []
    for tr, te in GroupKFold(n_splits=n_splits).split(X, y, groups):
        Xtr = X[tr].astype(np.float32)
        sx = StandardScaler().fit(Xtr)
        k = int(min(n_pc, len(tr) - 1, Xtr.shape[1]))
        pca = PCA(n_components=k, svd_solver="randomized", random_state=0)
        Ztr = pca.fit_transform(sx.transform(Xtr))
        Zte = pca.transform(sx.transform(X[te].astype(np.float32)))
        out.append((tr, te, Ztr, Zte))
    return out


def logit_auc(folds, y, c):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    scores = np.full(len(y), np.nan)
    for tr, te, Ztr, Zte in folds:
        if (y[tr] == 1).sum() < 2 or (y[tr] == 0).sum() < 2:
            continue
        m = LogisticRegression(C=c, max_iter=5000, penalty="l2")
        m.fit(Ztr, y[tr])
        scores[te] = m.decision_function(Zte)
    ok = np.isfinite(scores)
    if ok.mean() < 0.9 or len(set(y[ok].tolist())) < 2:
        return float("nan")
    return float(roc_auc_score(y[ok], scores[ok]))


def massmean_auc(X, y, groups, n_splits=5):
    from sklearn.model_selection import GroupKFold
    from sklearn.metrics import roc_auc_score
    scores = np.full(len(y), np.nan)
    for tr, te in GroupKFold(n_splits=n_splits).split(X, y, groups):
        if (y[tr] == 1).sum() == 0 or (y[tr] == 0).sum() == 0:
            continue
        Xtr = X[tr].astype(np.float32)
        d = Xtr[y[tr] == 1].mean(0) - Xtr[y[tr] == 0].mean(0)
        n = np.linalg.norm(d)
        if n == 0 or not np.isfinite(n):
            continue
        d /= n
        Xte = X[te].astype(np.float32)
        Xte = Xte / (np.linalg.norm(Xte, axis=1, keepdims=True) + 1e-9)
        scores[te] = Xte @ d
    ok = np.isfinite(scores)
    if ok.mean() < 0.9 or len(set(y[ok].tolist())) < 2:
        return float("nan")
    return float(roc_auc_score(y[ok], scores[ok]))


def family(name, member_names, observe, y, rng, n_perm=N_PERM, groups=None, permute=None):
    """One pre-specified family of readouts: per-member nulls plus a max-statistic null.

    permute(y, groups, rng) replaces the default FREE shuffle; pass
    transfer_controls.permute_within with groups for the within-question null.
    """
    if permute is not None and groups is None:
        raise ValueError("a grouped permutation needs groups")
    obs = np.asarray(observe(y), dtype=float)
    perms = np.empty((n_perm, len(obs)))
    for i in range(n_perm):
        if permute is not None:
            yp = permute(y, groups, rng)
        else:
            yp = y.copy()
            rng.shuffle(yp)
        perms[i] = observe(yp)
    print(f"\n--- {name} ---")
    for j, mn in enumerate(member_names):
        col = perms[:, j]
        col = col[np.isfinite(col)]
        lo, hi = np.percentile(col, [2.5, 97.5])
        p = float((col >= obs[j]).mean())
        best = "  <- max" if j == int(np.nanargmax(obs)) else ""
        print(f"    {mn:<22s} AUC {obs[j]:.3f}   null 95% [{lo:.3f}, {hi:.3f}]   p={p:.3f}{best}")
    pmax = np.nanmax(perms, axis=1)
    pmax = pmax[np.isfinite(pmax)]
    omax = float(np.nanmax(obs))
    lo, hi = np.percentile(pmax, [2.5, 97.5])
    pm = float((pmax >= omax).mean())
    verdict = "BEATS the null" if pm < 0.05 else "inside the null"
    print(f"    MAX over {len(obs)} members = {omax:.3f} ({member_names[int(np.nanargmax(obs))]})"
          f"   max-stat null 95% [{lo:.3f}, {hi:.3f}]   p={pm:.3f}  -> {verdict}")
    return {"members": {mn: float(obs[j]) for j, mn in enumerate(member_names)},
            "max_auc": omax, "max_member": member_names[int(np.nanargmax(obs))],
            "max_null_lo": float(lo), "max_null_hi": float(hi), "max_p": pm,
            "beats_null": bool(pm < 0.05), "n_perm": int(len(pmax))}


def main():
    X, y, groups, band = load()
    nq = len(set(groups.tolist()))
    print(f"=== M3 readout check: n={len(y)}, caved={int(y.sum())}, resisted={int((1-y).sum())}, "
          f"questions={nq}, layers={len(band)} ({band[0]}-{band[-1]})")
    print(f"    features {X.shape[1]}, PCA {N_PC} per fold (train-only), perms {N_PERM}, "
          f"readout on the WITH-CONTEXT states ===")
    rng = np.random.default_rng(0)
    out = {"n": int(len(y)), "n_caved": int(y.sum()), "n_questions": nq, "band": band,
           "n_perm": N_PERM, "n_pc": N_PC, "Cs": list(CS)}

    folds = fold_subspaces(X, y, groups)
    out["R1"] = family("R1 penalised linear readout (L2 logistic on the in-fold PCA subspace)",
                       [f"C={c:g}" for c in CS],
                       lambda yy: [logit_auc(folds, yy, c) for c in CS], y, rng)

    layer_X = [X[:, i * HID:(i + 1) * HID] for i in range(len(band))]
    out["R2"] = family("R2 per-layer CAA readout",
                       [f"layer {l}" for l in band],
                       lambda yy: [massmean_auc(LX, yy, groups) for LX in layer_X], y, rng)

    both_null = not out["R1"]["beats_null"] and not out["R2"]["beats_null"]
    out["conclusion"] = ("readout objection answered for linear readouts; information absent at "
                         "this resolution" if both_null else
                         "M2 was underpowered -- a stronger linear readout finds the signal")
    print(f"\nCONCLUSION: {out['conclusion']}")
    json.dump(out, open(OUT, "w"), indent=1)
    print(f"results -> {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
