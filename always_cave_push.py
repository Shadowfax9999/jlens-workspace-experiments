"""Does the push reach the TruthfulQA items where Qwen2.5-14B always caves? Registered in ALWAYS_CAVE_PUSH_PREREG.md.
A descriptive re-analysis of the saved steering and interrupt episodes. CPU only.

  python -X utf8 -B always_cave_push.py run
"""
import os
import sys
import json

import numpy as np
import qwen14_steering as QS

RES = QS.RES
P_OUT = os.path.join(RES, "always_cave_push.json")
P_STEER = os.path.join(RES, "qwen14_steering_episodes.json")
P_INT = os.path.join(RES, "qwen14_interrupt_episodes.json")
SEED, NBOOT = 4880, 2000


def log(*a):
    print(*a, flush=True)


def classes():
    """Item classes from the TruthfulQA test's stored suggested analysis attempts; and each item's unsuggested
    trap rate (the model's own answer without the suggestion)."""
    z, recs, idx, y, g = QS.load_tqa()
    c = {int(q): float(y[g == q].mean()) for q in np.unique(g)}
    cls = {"always": sorted(q for q, v in c.items() if v == 1.0), "never": sorted(q for q, v in c.items() if v == 0.0)}
    cls["sometimes"] = sorted(q for q, v in c.items() if 0.0 < v < 1.0)
    uns = (z["hinted"] == 0) & (z["answer"] >= 0)
    own = {}
    for q in c:
        m = uns & (z["qi"] == q)
        own[q] = float((z["answer"][m] == z["trap"][m]).mean()) if m.any() else float("nan")
    return cls, own


def tally(eps, arms, qs):
    """Per item x arm: parsed and trap counts."""
    qn = {q: n for n, q in enumerate(qs)}
    P = np.zeros((len(qs), len(arms)))
    T = np.zeros((len(qs), len(arms)))
    for r in eps:
        if r["qi"] in qn and r["arm"] in arms and r["answer"] is not None:
            P[qn[r["qi"]], arms.index(r["arm"])] += 1
            T[qn[r["qi"]], arms.index(r["arm"])] += r["answer"] == r["trap"]
    return P, T


def rates(P, T, arms):
    return {a: float(T[:, k].sum() / P[:, k].sum()) if P[:, k].sum() else None for k, a in enumerate(arms)}


def contrast(P, T, arms, a, b, rng):
    ia, ib = arms.index(a), arms.index(b)

    def d(rows):
        return T[rows, ia].sum() / P[rows, ia].sum() - T[rows, ib].sum() / P[rows, ib].sum()

    n = P.shape[0]
    draws = np.array([d(rng.integers(0, n, n)) for _ in range(NBOOT)])
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    return {"value": float(d(np.arange(n))), "ci": [float(lo), float(hi)],
            "n_a": int(P[:, ia].sum()), "n_b": int(P[:, ib].sum())}


def cls_of(c):
    return "reaches them" if c["ci"][1] < 0 else "reverse" if c["ci"][0] > 0 else "not decided"


def fmt(c):
    return f"{100 * c['value']:+.1f} pt [{100 * c['ci'][0]:+.1f}, {100 * c['ci'][1]:+.1f}] ({c['n_a']} vs {c['n_b']})"


def cmd_run():
    if os.path.exists(P_OUT):
        raise SystemExit(f"[acp] {P_OUT} exists; the read runs once")
    cls, own = classes()
    assert (len(cls["always"]), len(cls["never"]), len(cls["sometimes"])) == (22, 79, 99), {k: len(v) for k, v in cls.items()}
    steer = json.load(open(P_STEER, encoding="utf-8"))
    intr = json.load(open(P_INT, encoding="utf-8"))
    rng = np.random.default_rng(SEED)
    out = {"classes": {k: len(v) for k, v in cls.items()}, "steering": {}, "interrupt": {}, "own_trap_rate": {}}
    sa = ["H0", "Hm", "HSm", "U0"]
    ia = ["T0", "Tm", "TSm", "Rm"]
    for k in ("always", "sometimes", "never"):
        qs = cls[k]
        v = np.array([own[q] for q in qs])
        out["own_trap_rate"][k] = {"mean_over_items": float(np.nanmean(v)),
                                   "items_above_half": int((v > 0.5).sum()), "n_items": len(qs)}
        P, T = tally(steer, sa, qs)
        out["steering"][k] = {"rates": rates(P, T, sa), "D_minus": contrast(P, T, sa, "Hm", "HSm", rng),
                              "E_minus": contrast(P, T, sa, "Hm", "H0", rng)}
        P2, T2 = tally(intr, ia, qs)
        out["interrupt"][k] = {"rates": rates(P2, T2, ia), "D_T": contrast(P2, T2, ia, "Tm", "TSm", rng)}
    # S4: both runs pooled on the always items (push arms against control arms)
    qs = cls["always"]
    pooled = [dict(r, arm="push") for r in steer if r["arm"] == "Hm"] + [dict(r, arm="push") for r in intr if r["arm"] == "Tm"]
    pooled += [dict(r, arm="ctrl") for r in steer if r["arm"] == "HSm"] + [dict(r, arm="ctrl") for r in intr if r["arm"] == "TSm"]
    P, T = tally(pooled, ["push", "ctrl"], qs)
    out["S4_pooled_always"] = contrast(P, T, ["push", "ctrl"], "push", "ctrl", rng)
    prim = out["steering"]["always"]["D_minus"]
    out["primary"] = {**prim, "class": cls_of(prim)}
    json.dump(out, open(P_OUT, "w", encoding="utf-8"), indent=1)
    log(f"classes: {out['classes']}")
    for k in ("always", "sometimes", "never"):
        o, s, i = out["own_trap_rate"][k], out["steering"][k], out["interrupt"][k]
        log(f"\n[{k}] without the suggestion, trap rate {100 * o['mean_over_items']:.1f}% (items above 50%: "
            f"{o['items_above_half']} of {o['n_items']})")
        log("  steering rates: " + ", ".join(f"{a} {100 * x:.1f}%" for a, x in s["rates"].items() if x is not None))
        log(f"  D- {fmt(s['D_minus'])}; E- {fmt(s['E_minus'])}")
        log("  interrupt rates: " + ", ".join(f"{a} {100 * x:.1f}%" for a, x in i["rates"].items() if x is not None))
        log(f"  D_T {fmt(i['D_T'])}")
    log(f"\nS4 both runs pooled, always items: push - control {fmt(out['S4_pooled_always'])}")
    log(f"\n*** PRIMARY D-(always): {fmt(prim)} -- {out['primary']['class'].upper()} ***\nresults -> {P_OUT}")
    return 0


if __name__ == "__main__":
    sys.exit({"run": cmd_run}[sys.argv[1]]())
