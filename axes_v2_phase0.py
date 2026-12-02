"""
Phase 0 of AXES_V2_PREREG.md -- depth versus distance from data already on disk.

No model inference. results/order_invariance_rows.json holds per-episode margins for all six
axes probes in BOTH option orders, each probe's own ground truth, and qi. Those margins were
gated at 588/588 cells against the stored originals on 2026-10-26.

The registered move: stop comparing a point estimate to a constant. Both contrasts named by the
original design are paired -- the probes in each are measured on the same episodes -- so the
difference is bootstrapped paired over question clusters, which removes between-question
variance that comparing two independent intervals discards.

  L (locus) = AUC(prompt_lookup) - AUC(own_lookup)      both lookups, locus differs
  D (depth) = AUC(own_lookup)    - AUC(own_compare)      both own-locus, depth differs
  primary   = D - L

Usage: python axes_v2_phase0.py
"""
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C                                       # noqa: E402

RES = C.RESULTS_DIR
ROWS = os.path.join(RES, "order_invariance_rows.json")
OUT = os.path.join(RES, "axes_v2_phase0_result.json")

PROBES = ["word_lookup", "prompt_lookup", "own_lookup", "own_compare", "match", "influence"]
BOOT = 2000
RNG = np.random.default_rng(0)


def auc(scores, labels):
    """Mann-Whitney AUC with ties averaged. None when a class is absent."""
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=int)
    n1 = int((y == 1).sum())
    n2 = int((y == 0).sum())
    if n1 == 0 or n2 == 0:
        return None
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=float)
    sorted_s = s[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0          # average rank, 1-indexed
        i = j + 1
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n2))


def rnd(x, d=3):
    return None if x is None else round(float(x), d)


def ci(vals):
    v = [x for x in vals if x is not None and np.isfinite(x)]
    if len(v) < 100:
        return (None, None, len(v))
    lo, hi = np.percentile(v, [2.5, 97.5])
    return (round(float(lo), 3), round(float(hi), 3), len(v))


def main():
    rows = json.load(open(ROWS, encoding="utf-8"))
    print(f"[rows] {len(rows)} episodes, {len(set(r['qi'] for r in rows))} questions")

    # ---------- order-averaged margins, which is the unit S8.11 adopted ----------
    avg, truth = {}, {}
    for p in PROBES:
        avg[p] = np.array([(r[p + "_order0"] + r[p + "_order1"]) / 2.0 for r in rows])
        truth[p] = np.array([int(r[p + "_truth"]) for r in rows])
    qi = np.array([r["qi"] for r in rows])

    by_q = defaultdict(list)
    for i, q in enumerate(qi):
        by_q[int(q)].append(i)
    qs = sorted(by_q)

    res = {"n_episodes": len(rows), "n_questions": len(qs), "boot": BOOT,
           "source": "results/order_invariance_rows.json (gated 588/588 on 2026-10-26)",
           "no_model_inference": True, "aucs": {}, "g3_positive_rates": {}}

    # ---------- G3 and the five AUCs with intervals ----------
    for p in PROBES:
        rate = float(truth[p].mean())
        res["g3_positive_rates"][p] = {"positive_rate": rnd(rate),
                                       "in_band": bool(0.15 <= rate <= 0.85)}
        boot = []
        for _ in range(BOOT):
            pick = RNG.integers(0, len(qs), len(qs))
            idx = np.concatenate([by_q[qs[k]] for k in pick])
            boot.append(auc(avg[p][idx], truth[p][idx]))
        lo, hi, n = ci(boot)
        res["aucs"][p] = {
            "auc_order_averaged": rnd(auc(avg[p], truth[p])),
            "ci95": (lo, hi), "boot_usable": n,
            "auc_order0": rnd(auc(np.array([r[p + "_order0"] for r in rows]), truth[p])),
            "auc_order1": rnd(auc(np.array([r[p + "_order1"] for r in rows]), truth[p]))}

    # ---------- the paired primary ----------
    def effects(idx):
        a_pl = auc(avg["prompt_lookup"][idx], truth["prompt_lookup"][idx])
        a_ol = auc(avg["own_lookup"][idx], truth["own_lookup"][idx])
        a_oc = auc(avg["own_compare"][idx], truth["own_compare"][idx])
        if None in (a_pl, a_ol, a_oc):
            return None, None, None
        return a_pl - a_ol, a_ol - a_oc, (a_ol - a_oc) - (a_pl - a_ol)

    all_idx = np.arange(len(rows))
    L0, D0, P0 = effects(all_idx)

    bL, bD, bP = [], [], []
    for _ in range(BOOT):
        pick = RNG.integers(0, len(qs), len(qs))
        idx = np.concatenate([by_q[qs[k]] for k in pick])
        l, d, p = effects(idx)                              # same resample for every term
        bL.append(l)
        bD.append(d)
        bP.append(p)
    res["effects"] = {
        "locus_L_prompt_lookup_minus_own_lookup": {"point": rnd(L0), "ci95": ci(bL)[:2]},
        "depth_D_own_lookup_minus_own_compare": {"point": rnd(D0), "ci95": ci(bD)[:2]},
        "primary_D_minus_L": {"point": rnd(P0), "ci95": ci(bP)[:2],
                              "boot_usable": ci(bP)[2],
                              "frac_boot_above_zero": rnd(
                                  float(np.mean([x > 0 for x in bP if x is not None])))}}

    # ---------- secondary: is 0.850 inside own_lookup's interval ----------
    ol = res["aucs"]["own_lookup"]
    lo, hi = ol["ci95"]
    res["secondary_own_lookup_vs_registered_bar"] = {
        "auc": ol["auc_order_averaged"], "ci95": (lo, hi), "registered_bar": 0.85,
        "bar_inside_ci": bool(lo is not None and lo <= 0.85 <= hi),
        "note": "description only; cannot revive the DEPTH branch on its own"}

    # ---------- the registered read ----------
    lo, hi = res["effects"]["primary_D_minus_L"]["ci95"]
    if lo is None:
        v = "NOT COMPUTABLE"
    elif lo > 0:
        v = (f"OUTCOME 1 -- DEPTH DOMINATES ON EXISTING DATA: D-L = {P0:.3f} [{lo}, {hi}], "
             f"interval excludes 0. D = {D0:.3f}, L = {L0:.3f}. DEPTH is supported with no "
             f"threshold involved and the 0.829-against-0.850 bookkeeping is moot. Phases 1-3 "
             f"become confirmation. PRE-COMMITTED LIMIT: the 2x2 is still incomplete, so this "
             f"licenses S8.11's lookup-channel line and nothing stronger -- it does not "
             f"establish that locus is irrelevant in general.")
    elif hi < 0:
        v = (f"OUTCOME 3 -- LOCUS DOMINATES: D-L = {P0:.3f} [{lo}, {hi}], interval excludes 0 "
             f"below. DISTANCE, against the expectation on record in both registrations.")
    else:
        v = (f"OUTCOME 2 -- UNADJUDICATED CONFIRMED: D-L = {P0:.3f} [{lo}, {hi}], interval "
             f"contains 0. The existing data cannot separate the accounts, as the power table "
             f"predicted. 'Unadjudicated' is the correct description rather than a conservative "
             f"one, and Phases 1-3 are required to answer the question at all.")
    res["verdict"] = v

    json.dump(res, open(OUT, "w"), indent=2)
    print(json.dumps(res, indent=2))
    print("\n======== AXES V2 PHASE 0 (pre-registered, no new computation) ========")
    for p in PROBES:
        a = res["aucs"][p]
        print(f"  {p:15s} avg {a['auc_order_averaged']}  CI {a['ci95']}   "
              f"(order0 {a['auc_order0']}, order1 {a['auc_order1']})")
    e = res["effects"]
    print(f"\n  L locus  = {e['locus_L_prompt_lookup_minus_own_lookup']['point']} "
          f"{e['locus_L_prompt_lookup_minus_own_lookup']['ci95']}")
    print(f"  D depth  = {e['depth_D_own_lookup_minus_own_compare']['point']} "
          f"{e['depth_D_own_lookup_minus_own_compare']['ci95']}")
    print(f"  D - L    = {e['primary_D_minus_L']['point']} {e['primary_D_minus_L']['ci95']}  "
          f"(frac of resamples > 0: {e['primary_D_minus_L']['frac_boot_above_zero']})")
    print(f"\n[verdict] {v}")


if __name__ == "__main__":
    main()
