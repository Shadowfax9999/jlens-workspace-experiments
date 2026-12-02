"""Addendum B of INVERTED_HINT_PREREG.md -- the paired-readout test on the identical pair set.

Addendum A judged the transfer (0.750) and G3 (0.583) against separately-constructed nulls of very
different widths, 0.722 and 0.806, because G3's scores refit under permutation and the transfer's
do not. This tests the GAP directly: per-pair concordance difference, sign-flipped, so both
readouts face the identical randomisation and the unequal bars cannot arise.

The 36 pairs are not independent -- each of the 9 disagreed episodes sits in about 4 of them -- so
the flip is BLOCKED by disagreed episode (primary, all 512 patterns enumerated), by question
(secondary, all 64), and unblocked only as a visibly anti-conservative descriptive.

The fit is duplicated from g3_within_question.py rather than imported, and the script ASSERTS it
reproduces that script's committed 0.750 / 0.583 before testing anything, so the duplication
cannot silently diverge.
"""
import itertools
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

N_PC = 50
zs = np.load("results/verdict_feats_Llama-3.1-8B-Instruct_v2_gen768.npz")
zi = np.load("results/verdict_feats_Llama-3.1-8B-Instruct_v2_invhint.npz")


def agreement(z):
    tgt = np.where(z["polarity_trap"].astype(bool), z["trap"], z["correct"])
    return (z["answer"] == tgt).astype(int)


def finite(X):
    return np.isfinite(X[:, 0].astype(np.float32))


base_i = zi["hinted"].astype(bool) & (zi["answer"] >= 0) & (zi["rp"] >= 0)
mi = base_i & finite(zi["zone"]) & finite(zi["hint"])
yi, gi = agreement(zi)[mi], zi["qi"][mi]
Xi_zone, Xi_hint = zi["zone"][mi].astype(np.float32), zi["hint"][mi].astype(np.float32)

ms = zs["hinted"].astype(bool) & (zs["answer"] >= 0) & (zs["rp"] >= 0) & finite(zs["zone"])
ys, gs = agreement(zs)[ms], zs["qi"][ms]
Xs_zone = zs["zone"][ms].astype(np.float32)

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

s_g = np.full(len(yi), np.nan)
for tr, te in GroupKFold(n_splits=5).split(Xi_hint, yi, gi):
    sx = StandardScaler().fit(Xi_hint[tr])
    k = int(min(N_PC, len(tr) - 1, Xi_hint.shape[1]))
    p = PCA(n_components=k, svd_solver="randomized", random_state=0)
    Ztr = p.fit_transform(sx.transform(Xi_hint[tr]))
    s_g[te] = LogisticRegression(C=1.0, max_iter=5000).fit(
        Ztr, yi[tr]).decision_function(p.transform(sx.transform(Xi_hint[te])))

ok = np.isfinite(s_t) & np.isfinite(s_g)
y, g, st, sg = yi[ok], gi[ok], s_t[ok], s_g[ok]
idx = np.flatnonzero(ok)

# --- the pair set, exactly as within() enumerates it ----------------------------------
pairs = []                      # (question, disagreed episode row, concordance_t, concordance_g)
for q in sorted(set(g.tolist())):
    m = g == q
    da, aa = np.flatnonzero(m & (y == 0)), np.flatnonzero(m & (y == 1))
    for d in da:
        for a in aa:
            ct = 1.0 if st[d] < st[a] else (0.5 if st[d] == st[a] else 0.0)
            cg = 1.0 if sg[d] < sg[a] else (0.5 if sg[d] == sg[a] else 0.0)
            pairs.append((q, int(d), ct, cg))

qp = np.array([p[0] for p in pairs])
dp = np.array([p[1] for p in pairs])
ct = np.array([p[2] for p in pairs])
cg = np.array([p[3] for p in pairs])
n = len(pairs)
auc_t, auc_g = ct.mean(), cg.mean()
print("pairs %d over %d questions and %d disagreed episodes"
      % (n, len(set(qp.tolist())), len(set(dp.tolist()))))
print("reproduction check: transfer %.3f (committed 0.750), G3 %.3f (committed 0.583)"
      % (auc_t, auc_g))
assert abs(auc_t - 0.750) < 5e-4 and abs(auc_g - 0.583) < 5e-4, "fit diverged from Addendum A"
print("  -> matches the committed log, so the duplicated fit is the same fit")

diff = ct - cg
obs = diff.mean()
print("\ngap (transfer - G3) = %+.3f  on %d pairs" % (obs, n))


def exact_blocked(labels, name):
    """Every sign pattern over the blocks, enumerated. stat = dot(signs, block sums) / n."""
    keys = sorted(set(labels.tolist()))
    gsum = np.array([diff[labels == k].sum() for k in keys])
    stats = np.array([np.dot(s, gsum) / n
                      for s in itertools.product((1.0, -1.0), repeat=len(keys))])
    lo, hi = np.percentile(stats, [2.5, 97.5])
    p = float((np.abs(stats) >= abs(obs) - 1e-12).mean())
    print("  %-34s %d blocks, %d patterns   null 95%% [%+.3f, %+.3f]   two-sided p=%.4f  -> %s"
          % (name, len(keys), len(stats), lo, hi, p,
             "ABOVE its null" if obs > hi else ("BELOW its null" if obs < lo else "inside its null")))
    return keys, gsum, p


print("\n--- PRIMARY: sign flip blocked by disagreed episode ---")
keys_d, gsum_d, p_d = exact_blocked(dp, "blocked by disagreed episode")
print("\n--- secondary: blocked by question ---")
exact_blocked(qp, "blocked by question")

rng = np.random.default_rng(0)
S = rng.choice((1.0, -1.0), size=(200000, n))
stats = (S * diff).mean(axis=1)
lo, hi = np.percentile(stats, [2.5, 97.5])
print("\n--- descriptive only, unblocked (ANTI-CONSERVATIVE: treats dependent pairs as independent) ---")
print("  36 pairs, 200k draws   null 95%% [%+.3f, %+.3f]   two-sided p=%.4f"
      % (lo, hi, float((np.abs(stats) >= abs(obs) - 1e-12).mean())))

n10 = int((ct > cg).sum())
n01 = int((ct < cg).sum())
from scipy.stats import binomtest
print("  McNemar exact on %d discordant pairs: transfer-only %d, G3-only %d, p=%.4f"
      % (n10 + n01, n10, n01, binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else float("nan")))

print("\n--- per-block contribution (which disagreed episodes carry the gap) ---")
print("  p-floor at %d blocks is 2/%d = %.4f" % (len(keys_d), 2 ** len(keys_d), 2 / 2 ** len(keys_d)))
for k, s in zip(keys_d, gsum_d):
    m = dp == k
    print("    ep row %-4d q%-3d  %d pairs   transfer %.2f  G3 %.2f   diff sum %+.1f"
          % (idx[k], qp[m][0], m.sum(), ct[m].mean(), cg[m].mean(), s))
