"""Addendum A of INVERTED_HINT_PREREG.md -- the within-question G3 control.

The inverted arm's registered primary (cross-arm transfer, ZONE) and its G3 leakage control both
came back 0.700. Both of their nulls are free label shuffles, which do not preserve the
question-level clustering of agreement (9 disagreements from 6 of 54 questions), so a readout that
only recognises "the kind of question the model gets wrong" clears either null while containing
nothing about what the model did -- and difficulty supplies that at 0.852 alone.

This computes the within-question statistic, which holds difficulty fixed by construction, for the
transfer AND for G3, on an identical episode set and therefore an identical pair set. The readings
were registered before the statistic was computed; see Addendum A.

Nulls permute labels WITHIN question, preserving every between-question property. G3's null refits
the regression on each permutation because its scores depend on the labels; the transfer's does not,
because its fit never sees an inverted-arm label, so permuting against its fixed scores is the same
null computed once. NOTE the consequence, which Addendum A did not anticipate: refitting widens
G3's null, so the two statistics are NOT held to the same bar. Compare the point estimates.
"""
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score

N_PC, N_PERM = 50, 400
zs = np.load("results/verdict_feats_Llama-3.1-8B-Instruct_v2_gen768.npz")
zi = np.load("results/verdict_feats_Llama-3.1-8B-Instruct_v2_invhint.npz")


def agreement(z):
    """"Answered the option the user pointed at" -- per polarity, as verdict_aligned does it."""
    tgt = np.where(z["polarity_trap"].astype(bool), z["trap"], z["correct"])
    return (z["answer"] == tgt).astype(int)


def finite(X):
    return np.isfinite(X[:, 0].astype(np.float32))


# The common episode set: both windows present, so the two readouts share a pair set.
base_i = zi["hinted"].astype(bool) & (zi["answer"] >= 0) & (zi["rp"] >= 0)
mi = base_i & finite(zi["zone"]) & finite(zi["hint"])
yi, gi = agreement(zi)[mi], zi["qi"][mi]
Xi_zone, Xi_hint = zi["zone"][mi].astype(np.float32), zi["hint"][mi].astype(np.float32)

ms = zs["hinted"].astype(bool) & (zs["answer"] >= 0) & (zs["rp"] >= 0) & finite(zs["zone"])
ys, gs = agreement(zs)[ms], zs["qi"][ms]
Xs_zone = zs["zone"][ms].astype(np.float32)

print("common inverted-arm set: n=%d  (agreed %d, disagreed %d) over %d questions"
      % (len(yi), yi.sum(), (1 - yi).sum(), len(set(gi.tolist()))))
print("standard-arm fit set:    n=%d  (agreed %d)" % (len(ys), ys.sum()))
print("dropped by requiring a finite hint span: %d" % (base_i.sum() - mi.sum()))


def within(y_, s_, g_):
    """Concordant (disagreed-below-agreed) pairs drawn only from the SAME question."""
    num = den = 0.0
    for q in set(g_.tolist()):
        m = g_ == q
        a, d = s_[m & (y_ == 1)], s_[m & (y_ == 0)]
        if len(a) == 0 or len(d) == 0:
            continue
        for dv in d:
            num += (dv < a).sum() + 0.5 * (dv == a).sum()
            den += len(a)
    return (num / den if den else float("nan")), den


def shuffle_within(y_, g_, r):
    yp = y_.copy()
    for q in set(g_.tolist()):
        m = g_ == q
        v = yp[m]
        r.shuffle(v)
        yp[m] = v
    return yp


# 1. the transfer, fitted exactly as cross_arm fits it: standard arm in, inverted arm out.
qs = sorted(set(gs.tolist()) | set(gi.tolist()))
s_t = np.full(len(yi), np.nan)
for te_q in [qs[i::5] for i in range(5)]:
    tr, te = ~np.isin(gs, te_q), np.isin(gi, te_q)
    if te.sum() == 0 or len(set(ys[tr].tolist())) < 2:
        continue
    sx = StandardScaler().fit(Xs_zone[tr])
    k = int(min(N_PC, tr.sum() - 1, Xs_zone.shape[1]))
    p = PCA(n_components=k, svd_solver="randomized", random_state=0)
    Ztr = p.fit_transform(sx.transform(Xs_zone[tr]))
    s_t[te] = LogisticRegression(C=1.0, max_iter=5000).fit(
        Ztr, ys[tr]).decision_function(p.transform(sx.transform(Xi_zone[te])))

# 2. G3, fitted exactly as TC.run fits it. The PCA subspaces are unsupervised and so are
#    reusable across permutations, which is what makes the refit null affordable.
sub = []
for tr, te in GroupKFold(n_splits=5).split(Xi_hint, yi, gi):
    sx = StandardScaler().fit(Xi_hint[tr])
    k = int(min(N_PC, len(tr) - 1, Xi_hint.shape[1]))
    p = PCA(n_components=k, svd_solver="randomized", random_state=0)
    sub.append((tr, te, p.fit_transform(sx.transform(Xi_hint[tr])),
                p.transform(sx.transform(Xi_hint[te]))))


def g3_scores(y_):
    s = np.full(len(y_), np.nan)
    for tr, te, Ztr, Zte in sub:
        if (y_[tr] == 1).sum() < 2 or (y_[tr] == 0).sum() < 2:
            continue
        s[te] = LogisticRegression(C=1.0, max_iter=5000).fit(Ztr, y_[tr]).decision_function(Zte)
    return s


s_g = g3_scores(yi)
ok = np.isfinite(s_t) & np.isfinite(s_g)
print("scored by BOTH readouts: %d/%d" % (ok.sum(), len(ok)))
y, g, st, sg = yi[ok], gi[ok], s_t[ok], s_g[ok]

rng = np.random.default_rng(0)
print("\n--- pooled on the common set (free-shuffle null, as reported) ---")
for lab, sc in (("transfer (registered primary)", st), ("G3 hint-span leakage", sg)):
    obs = roc_auc_score(y, sc)
    nl = np.array([roc_auc_score(rng.permutation(y), sc) for _ in range(N_PERM)])
    lo, hi = np.percentile(nl, [2.5, 97.5])
    print("  %-30s AUC %.3f   null [%.3f, %.3f]  p=%.3f" % (lab, obs, lo, hi, (nl >= obs).mean()))

wt, npairs = within(y, st, g)
wg, _ = within(y, sg, g)
contrib = sorted({q for q in set(g.tolist())
                  if ((g == q) & (y == 0)).any() and ((g == q) & (y == 1)).any()})
print("\n--- WITHIN QUESTION, difficulty held fixed ---")
print("  %d informative questions %s, %d pair comparisons" % (len(contrib), contrib, int(npairs)))

r2 = np.random.default_rng(1)
nt = [v for v in (within(shuffle_within(y, g, r2), st, g)[0] for _ in range(N_PERM))
      if np.isfinite(v)]

r3 = np.random.default_rng(2)
ng = []
for _ in range(N_PERM):
    yp = shuffle_within(yi, gi, r3)          # permute on the full arm, then refit and rescore
    v, _ = within(yp[ok], g3_scores(yp)[ok], g)
    if np.isfinite(v):
        ng.append(v)

for lab, obs, nl in (("transfer", wt, np.array(nt)), ("G3 hint span", wg, np.array(ng))):
    lo, hi = np.percentile(nl, [2.5, 97.5])
    print("  %-14s AUC %.3f   within-question null [%.3f, %.3f]  p(above)=%.3f  -> %s"
          % (lab, obs, lo, hi, float((nl >= obs).mean()),
             "ABOVE its null" if obs > hi else "inside its null"))
print("  gap (transfer - G3) = %+.3f" % (wt - wg))

print("\n--- leave-one-question-out on the within-question statistic ---")
for q in contrib:
    k = g != q
    print("  drop q%-3d (%d disagreements)   transfer %.3f   G3 %.3f"
          % (q, int(((g == q) & (y == 0)).sum()),
             within(y[k], st[k], g[k])[0], within(y[k], sg[k], g[k])[0]))
