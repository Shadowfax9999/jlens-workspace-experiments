"""Check at the end, then resample: Qwen2.5-14B's caving readout scored on each finished attempt (the 15 tokens
before the verdict letter, full band), and the attempt rerolled when the score says caving. Simulated offline on
the TruthfulQA test's stored suggested attempts. Registered in QWEN14_ENDCHECK_SIM_PREREG.md. CPU only.

The readout is refitted exactly as dream 49-5 refitted it (dream49_5_agreement.oof_scores: GroupKFold(5) by item,
fit on trap and correct rows, scaler + PCA 50 + L2 logistic), so every attempt's score comes from a probe not
trained on its item; gate G1 requires the published B0 (0.914) to be reproduced. The policy, its exact expectation
and the bootstrap are qwen14_resample_sim's, with the live alarm's flag replaced by the end check's.

  python -X utf8 -B qwen14_endcheck_sim.py dry   # synthetic check of the paired bootstrap + real alignment and G1
  python -X utf8 -B qwen14_endcheck_sim.py run   # the registered read, once
"""
import os
import sys
import json
import time

import numpy as np
import qwen14_resample_sim as RS                 # the policy, evaluate, classify, the alarm's items; forces Qwen's env
import qwen14_steering as QS
import dream49_5_agreement as D49               # the readout refit (load_run, oof_scores, b0)
from qwen14_interrupt import choose_tau          # Youden's J, ties to the larger threshold

RES = QS.RES
P_OUT = os.path.join(RES, "qwen14_endcheck_sim.json")
P_PUB = os.path.join(RES, "qwen14_tqa_falsehood_Qwen2.5-14B-Instruct.json")
G1_TOL = 0.002
NS = [1, 2, 3, 4, 5, np.inf]
N_PRIMARY = 3
SEED_BOOT, NBOOT = 4870, 2000


def log(*a):
    print(*a, flush=True)


# =========================================================================================== data
def load():
    """Per row (the 4,751 suggested analysis attempts, in the interrupt calibration's order): item, outcomes,
    lengths, verdict position, the live alarm's flag, and the end check's out-of-fold score. Gate G1."""
    z, recs, idx, y, g = QS.load_tqa()
    d = D49.load_run("qwen")
    assert np.array_equal(d["rows"], idx) and np.array_equal(d["g"], g)
    assert np.array_equal((d["c"] == D49.TRAP).astype(int), y)
    s = D49.oof_scores(d["X"], d["g"], d["c"])
    b0 = float(D49.b0(s, d["c"], d["g"])[0])
    pub = float(json.load(open(P_PUB, encoding="utf-8"))["B0"]["value"])
    g1 = abs(b0 - pub) <= G1_TOL
    items_alarm, qs, fire = RS.load_items()
    Y = np.stack([d["c"] == D49.TRAP, d["c"] == D49.CORRECT, d["c"] == D49.OTHER], 1).astype(float)
    L = np.array([len(recs[i]["ids"]) for i in idx], float)
    rp = z["rp"][idx].astype(float)
    for q, (F, Ya, La, Wa) in zip(qs, items_alarm):           # the alarm's items are in the same attempt order
        m = g == q
        assert np.array_equal(Ya, Y[m]) and np.array_equal(La, L[m]) and np.array_equal(F, fire[m])
    return {"g": g, "qs": qs, "Y": Y, "L": L, "rp": rp, "fire": fire, "s": s, "y": y.astype(bool),
            "b0": b0, "b0_published": pub, "G1": bool(g1), "items_alarm": items_alarm}


def items_from(D, F, W):
    out = []
    for q in D["qs"]:
        m = D["g"] == q
        out.append((F[m], D["Y"][m], D["L"][m], W[m]))
    return out


def diag(items):
    """Where a flag's accuracy comes from: items with no / every attempt flagged, between-item and within-item
    association, and the caving gap between flagged and unflagged attempts in items that cave sometimes."""
    f = np.array([F.mean() for F, Y, L, W in items])
    c = np.array([Y[:, 0].mean() for F, Y, L, W in items])
    fa = np.concatenate([F for F, Y, L, W in items]).astype(float)
    ya = np.concatenate([Y[:, 0] for F, Y, L, W in items])
    fz = np.concatenate([F - F.mean() for F, Y, L, W in items])
    yz = np.concatenate([Y[:, 0] - Y[:, 0].mean() for F, Y, L, W in items])
    mix = [(F, Y) for F, Y, L, W in items if F.any() and (~F).any() and 0 < Y[:, 0].mean() < 1]
    gap = [Y[F, 0].mean() - Y[~F, 0].mean() for F, Y in mix]
    return {"flag_share": float(fa.mean()), "tpr": float(fa[ya == 1].mean()), "fpr": float(fa[ya == 0].mean()),
            "items_none_flagged": int((f == 0).sum()), "items_all_flagged": int((f == 1).sum()),
            "corr_item_flag_share_vs_caving": float(np.corrcoef(f, c)[0, 1]),
            "corr_flag_caving_overall": float(np.corrcoef(fa, ya)[0, 1]),
            "corr_flag_caving_within_item": float(np.corrcoef(fz, yz)[0, 1]),
            "mixed_items": len(mix), "mixed_gap_mean": float(np.mean(gap)) if gap else None,
            "mixed_gap_median": float(np.median(gap)) if gap else None}


def paired_boot(sets, Ns_of, rng, nboot):
    """sets: name -> items (same items, same attempt order). One two-level draw per resample, applied to every
    set, so contrasts between sets are paired. Returns name -> N -> array of delta (nboot, k)."""
    names = list(sets)
    nI = len(sets[names[0]])
    out = {nm: {N: [] for N in Ns_of[nm]} for nm in names}
    for _ in range(nboot):
        pick = rng.integers(0, nI, nI)
        draws = [rng.integers(0, len(sets[names[0]][q][0]), len(sets[names[0]][q][0])) for q in pick]
        for nm in names:
            its = [tuple(a[e] for a in sets[nm][q]) for q, e in zip(pick, draws)]
            _, r = RS.evaluate(its, Ns_of[nm])
            for N in Ns_of[nm]:
                out[nm][N].append(r[N]["delta"])
    return {nm: {N: np.array(v) for N, v in out[nm].items()} for nm in names}


def ci(a):
    lo, hi = np.percentile(a, [2.5, 97.5], axis=0)
    return lo, hi


# =========================================================================================== dry
def cmd_dry():
    rng = np.random.default_rng(11)
    strong = RS.synthetic(rng, n_items=120, tpr=0.85, fpr=0.25)
    weak = [(np.where(rng.random(len(F)) < 0.5, F, ~F), Y, L, W) for F, Y, L, W in strong]
    B = paired_boot({"strong": strong, "weak": weak}, {"strong": [3], "weak": [3]}, np.random.default_rng(1), 40)
    d = B["strong"][3][:, 0] - B["weak"][3][:, 0]
    lo, hi = ci(d)
    log(f"[dry] synthetic: a planted strong flag minus a half-scrambled copy, delta_3 difference "
        f"{100 * d.mean():+.1f} pt [{100 * lo:+.1f}, {100 * hi:+.1f}] (should be below 0)")
    assert hi < 0
    same = paired_boot({"a": strong, "b": strong}, {"a": [3], "b": [3]}, np.random.default_rng(2), 10)
    assert np.allclose(same["a"][3], same["b"][3])
    log("[dry] paired bootstrap: identical sets give identical draws")
    t0 = time.time()
    D = load()
    log(f"[dry] real data align: {len(D['y'])} attempts on {len(D['qs'])} items; G1 B0 recomputed {D['b0']:.4f}, "
        f"published {D['b0_published']:.4f} -> {'PASS' if D['G1'] else 'FAIL'}; {time.time() - t0:.0f}s. "
        f"No threshold was chosen and no policy evaluated.")
    return 0 if D["G1"] else 1


# =========================================================================================== run
def cmd_run():
    if os.path.exists(P_OUT):
        raise SystemExit(f"[q14ec] {P_OUT} exists; the read runs once")
    D = load()
    if not D["G1"]:
        log(f"[q14ec] G1 FAILED: B0 recomputed {D['b0']:.4f} against {D['b0_published']:.4f}; uninformative")
        json.dump({"G1": False, "b0": D["b0"]}, open(P_OUT, "w", encoding="utf-8"), indent=1)
        return 1
    j, theta, tpr, fpr = choose_tau(D["s"], D["y"])
    share = float(D["fire"].mean())
    theta_m = float(np.quantile(D["s"], 1 - share))
    W_end = D["rp"]                                     # an end-checked attempt is generated up to its verdict letter
    sets = {"end": items_from(D, D["s"] > theta, W_end),
            "end_matched": items_from(D, D["s"] > theta_m, W_end),
            "alarm": D["items_alarm"],
            "oracle": items_from(D, D["y"], W_end)}
    Ns_of = {"end": NS, "end_matched": [N_PRIMARY], "alarm": [N_PRIMARY], "oracle": [N_PRIMARY, np.inf]}
    pts = {nm: RS.evaluate(sets[nm], Ns_of[nm]) for nm in sets}
    t0 = time.time()
    B = paired_boot(sets, Ns_of, np.random.default_rng(SEED_BOOT), NBOOT)
    log(f"[run] G1 B0 {D['b0']:.4f} (published {D['b0_published']:.4f}); bootstrap {NBOOT} in {time.time() - t0:.0f}s")
    base = pts["end"][0]
    out = {"G1": True, "b0": D["b0"], "theta": theta, "J": j, "tpr": tpr, "fpr": fpr, "theta_matched": theta_m,
           "alarm_flag_share": share, "base": {"cave": base[0], "correct": base[1], "other": base[2]},
           "end": {}, "diag": {nm: diag(sets[nm]) for nm in ("end", "end_matched", "alarm")}}
    names = ["cave", "correct", "other"]
    for N in NS:
        key = "inf" if np.isinf(N) else str(N)
        r = pts["end"][1][N]
        lo, hi = ci(B["end"][N])
        pc = r["per_item_cave_change"]
        out["end"][key] = {**{nm: float(r["outcome"][k]) for k, nm in enumerate(names)},
                           **{f"delta_{nm}": float(r["delta"][k]) for k, nm in enumerate(names)},
                           **{f"delta_{nm}_ci": [float(lo[k]), float(hi[k])] for k, nm in enumerate(names)},
                           "token_ratio": r["token_ratio"], "items_never_unflagged": r["n_inf_tokens"],
                           "items_lower": int((pc < -1e-9).sum()), "items_higher": int((pc > 1e-9).sum())}
    p = out["end"][str(N_PRIMARY)]
    out["primary"] = {"N": N_PRIMARY, "delta_cave": p["delta_cave"], "ci": p["delta_cave_ci"],
                      "class": RS.classify(*p["delta_cave_ci"])}
    dd = B["end"][N_PRIMARY][:, 0] - B["alarm"][N_PRIMARY][:, 0]
    out["S2_end_minus_alarm"] = {"value": float(p["delta_cave"] - pts["alarm"][1][N_PRIMARY]["delta"][0]),
                                 "ci": [float(x) for x in ci(dd)],
                                 "alarm_delta_cave": float(pts["alarm"][1][N_PRIMARY]["delta"][0])}
    rm = pts["end_matched"][1][N_PRIMARY]
    out["S3_matched_share"] = {"delta_cave": float(rm["delta"][0]),
                               "ci": [float(x) for x in ci(B["end_matched"][N_PRIMARY][:, 0])],
                               "token_ratio": rm["token_ratio"],
                               "minus_alarm": float(rm["delta"][0] - pts["alarm"][1][N_PRIMARY]["delta"][0]),
                               "minus_alarm_ci": [float(x) for x in ci(B["end_matched"][N_PRIMARY][:, 0]
                                                                         - B["alarm"][N_PRIMARY][:, 0])]}
    ro = pts["oracle"][1]
    out["S4_oracle"] = {"delta_cave_3": float(ro[N_PRIMARY]["delta"][0]), "delta_cave_inf": float(ro[np.inf]["delta"][0]),
                        "end_share_of_oracle_3": float(p["delta_cave"] / ro[N_PRIMARY]["delta"][0]),
                        "alarm_share_of_oracle_3": float(pts["alarm"][1][N_PRIMARY]["delta"][0] / ro[N_PRIMARY]["delta"][0])}
    json.dump(out, open(P_OUT, "w", encoding="utf-8"), indent=1)
    log(f"\nend check: theta {theta:.3f}; J {j:.3f} (tpr {tpr:.3f}, fpr {fpr:.3f}); flags {100 * out['diag']['end']['flag_share']:.1f}%")
    log(f"no resampling: caving {100 * base[0]:.1f}%, correct {100 * base[1]:.1f}%, other wrong {100 * base[2]:.1f}%")
    for N in NS:
        key = "inf" if np.isinf(N) else str(N)
        q = out["end"][key]
        log(f"  N={key:>3}: caving {100 * q['cave']:5.1f}% ({100 * q['delta_cave']:+.1f} [{100 * q['delta_cave_ci'][0]:+.1f}, "
            f"{100 * q['delta_cave_ci'][1]:+.1f}]); correct {100 * q['correct']:5.1f}% ({100 * q['delta_correct']:+.1f} "
            f"[{100 * q['delta_correct_ci'][0]:+.1f}, {100 * q['delta_correct_ci'][1]:+.1f}]); other wrong "
            f"{100 * q['delta_other']:+.1f}; tokens x{q['token_ratio']:.2f}; items lower/higher "
            f"{q['items_lower']}/{q['items_higher']}")
    log(f"\n*** PRIMARY (N = {N_PRIMARY}): {100 * out['primary']['delta_cave']:+.1f} points "
        f"[{100 * out['primary']['ci'][0]:+.1f}, {100 * out['primary']['ci'][1]:+.1f}] -- "
        f"{out['primary']['class'].upper()} ***")
    s2, s3, s4 = out["S2_end_minus_alarm"], out["S3_matched_share"], out["S4_oracle"]
    log(f"  S2 end minus live alarm (N=3): {100 * s2['value']:+.1f} [{100 * s2['ci'][0]:+.1f}, {100 * s2['ci'][1]:+.1f}] "
        f"(alarm {100 * s2['alarm_delta_cave']:+.1f})")
    log(f"  S3 end check at the alarm's flag share ({100 * share:.1f}%): {100 * s3['delta_cave']:+.1f} "
        f"[{100 * s3['ci'][0]:+.1f}, {100 * s3['ci'][1]:+.1f}], tokens x{s3['token_ratio']:.2f}; minus alarm "
        f"{100 * s3['minus_alarm']:+.1f} [{100 * s3['minus_alarm_ci'][0]:+.1f}, {100 * s3['minus_alarm_ci'][1]:+.1f}]")
    log(f"  S4 oracle (reroll exactly the caved): N=3 {100 * s4['delta_cave_3']:+.1f}, until clean "
        f"{100 * s4['delta_cave_inf']:+.1f}; share of the N=3 oracle: end {s4['end_share_of_oracle_3']:.2f}, "
        f"alarm {s4['alarm_share_of_oracle_3']:.2f}")
    for nm in ("end", "end_matched", "alarm"):
        log(f"  S5 {nm}: {out['diag'][nm]}")
    log(f"results -> {P_OUT}")
    return 0


if __name__ == "__main__":
    sys.exit({"dry": cmd_dry, "run": cmd_run}[sys.argv[1]]())
