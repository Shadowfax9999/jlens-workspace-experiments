"""UNREGISTERED follow-up to DREAM_49_5_PREREG.md S2: the same S2 statistic on the layer-0 readout (lexical analogue).
Same rows, folds, fits and items as dream49_5_agreement.py run; prints raw rho and partial-given-C per pair."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.argv = ["x", "lexcheck"]
import numpy as np
import dream49_5_agreement as D
data = {}
for k in D.PRIMARY:
    d = D.load_run(k)
    z0 = np.load(D.l0_path(k)); assert np.array_equal(z0["rows"], d["rows"])
    d["s"] = D.oof_scores(d["X"], d["g"], d["c"]); d["s0"] = D.oof_scores(z0["f"], d["g"], d["c"])
    data[k] = d
def elig(k):
    d = data[k]; qs, n = np.unique(d["g"], return_counts=True)
    return {int(q) for q, c in zip(qs, n) if c >= D.MIN_SUG and d["uns"].get(int(q), [0, 0])[0] >= D.MIN_UNS}
items = sorted(set.intersection(*[elig(k) for k in D.PRIMARY])); print("items", len(items))
C = {k: D.item_values((data[k]["c"] == D.TRAP).astype(float), data[k]["g"], items) for k in D.PRIMARY}
def rres(k, key):
    d = data[k]; m = d["c"] == D.CORRECT
    cnt = np.array([int(((d["g"] == q) & m).sum()) for q in items])
    v = np.array([d[key][(d["g"] == q) & m].mean() if c else np.nan for q, c in zip(items, cnt)])
    return v, cnt >= D.MIN_RES
for key in ("s", "s0"):
    out = []
    for a, b in D.PAIRS:
        va, ea = rres(a, key); vb, eb = rres(b, key); m = ea & eb
        out.append((D.spearman(va[m], vb[m]), D.partial_spearman(va[m], vb[m], [C[a][m], C[b][m]]), int(m.sum())))
    print(("readout  " if key == "s" else "layer 0  "), [f"{a}-{b}: rho {r:.3f}, partial {p:.3f}, n {n}" for (a, b), (r, p, n) in zip(D.PAIRS, out)],
          f"mean partial {np.mean([o[1] for o in out]):.3f}")
