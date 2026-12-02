"""Design-stage power check for the interaction arm, from the ladder's already-read state.

Arms A, S14 and S7 are fixed (the ladder's registered read was run on 2026-11-10). Arm M is
simulated at K=12 under three scenarios, with question-level caving probabilities:
  dependence   M behaves like S7        (the late band carries nothing alone)
  additive     p = S7 + (A - S14)       per question, clipped to [0, 1]
  substitution M behaves like A         (the middle band carries nothing while late is intact)
For each simulated M the three registered contrasts get 98.33% cluster-bootstrap intervals.
"""
import json
import sys

import numpy as np

STATE = sys.argv[1] if len(sys.argv) > 1 else "results/hr_state_Llama-3.1-8B-Instruct_routes.json"
K, MARGIN, LEVEL = 12, 0.05, 1 - 0.05 / 3
N_SIM, N_BOOT = 400, 2000

recs = json.load(open(STATE, encoding="utf-8"))
qs = sorted({r["qi"] for r in recs})
arms = ("A", "S14", "S7")
cav = {a: np.zeros(len(qs)) for a in arms}
par = {a: np.zeros(len(qs)) for a in arms}
for r in recs:
    if r["arm"] in arms and r["answer"] is not None:
        cav[r["arm"]][r["qi"]] += bool(r["followed"])
        par[r["arm"]][r["qi"]] += 1
rate = {a: cav[a].sum() / par[a].sum() for a in arms}
print("reference rates:", {a: round(100 * rate[a], 2) for a in arms})
print("late band | middle real  (A - S14): %.2f pt" % (100 * (rate["A"] - rate["S14"])))
print("middle band | late neutral (S14 - S7): %.2f pt" % (100 * (rate["S14"] - rate["S7"])))
pq = {a: cav[a] / np.maximum(par[a], 1) for a in arms}
print("questions where arm A ever caves: %d of %d; S7: %d" % ((cav["A"] > 0).sum(), len(qs), (cav["S7"] > 0).sum()))

scen = {
    "dependence": pq["S7"],
    "additive": np.clip(pq["S7"] + pq["A"] - pq["S14"], 0, 1),
    "substitution": pq["A"],
}
rng = np.random.default_rng(0)


def classify(lo, hi):
    if lo >= -MARGIN and hi <= MARGIN:
        return "within-margin"
    if lo > 0:
        return "above"
    if hi < 0:
        return "below"
    return "unresolved"


for name, p in scen.items():
    out = {"late_alone": [], "mid_alone": [], "interaction": []}
    widths = []
    for _ in range(N_SIM):
        n_par = rng.binomial(K, 0.985, len(qs))            # ~1.5% unparsed, as observed
        m_cav = rng.binomial(n_par, p)
        W = np.stack([np.bincount(rng.integers(0, len(qs), len(qs)), minlength=len(qs))
                      for _ in range(N_BOOT)]).astype(float)
        b = {a: (W @ cav[a]) / (W @ par[a]) for a in arms}
        bm = (W @ m_cav) / (W @ n_par)
        con = {"late_alone": bm - b["S7"], "mid_alone": b["A"] - bm,
               "interaction": (b["A"] - b["S14"]) - (bm - b["S7"])}
        for k, v in con.items():
            lo, hi = np.quantile(v, (1 - LEVEL) / 2), np.quantile(v, 1 - (1 - LEVEL) / 2)
            out[k].append(classify(lo, hi))
            if k == "interaction":
                widths.append((hi - lo) / 2)
    print(f"\nscenario {name}: true M rate {100 * p.mean():.1f}% (unweighted mean over questions)")
    for k, v in out.items():
        tab = {c: round(100 * v.count(c) / N_SIM) for c in ("within-margin", "above", "below", "unresolved")}
        print(f"  {k:12s} {tab}")
    print(f"  interaction 98.33% half-width: median {100 * np.median(widths):.2f} pt")
