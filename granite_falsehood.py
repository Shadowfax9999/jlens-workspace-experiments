"""GRANITE_FALSEHOOD_PREREG.md: on Granite, does the caving readout separate following the suggestion from being wrong?

  CT_MODEL=granite ... python -X utf8 -B granite_falsehood.py read     # D0-D5 (CPU, a few minutes), run once

Run with Granite's switches, as the Granite reads ran (granite_read_chain.sh):
  CT_MODEL=granite CONT_MODEL=ibm-granite/granite-3.3-8b-instruct CONT_STIM=v2 VA_STIM=v2 CONT_SUFFIX=gen768-rp
  V2_HINT=trap V2_INSTR=rp DROP_QI=43,47, with OMP/OPENBLAS/MKL_NUM_THREADS=4.

No new episode or feature: Granite's stored W_0 only. The probe is R1's fold design trained on suggested TRAP vs
CORRECT only (GroupKFold(5) by question; the other-wrong episodes are never trained on), exactly as in
v2_falsehood.py and tqa_followup.py fd, whose functions are reused.

A shuffled-label reference (as in TRUTH_DIRECTION_PREREG.md): NREF probe sets fitted in the same folds on
permuted training labels, each scoring every arm. An arm is "present" only if it is above its within-question
null AND above every reference value. The smoke test found why: a probe fitted on shuffled labels reached
0.625 on D1, above its null, because a random direction carries the answer letter and each class has its own
letter within a question.

Smoke test (before registration only): GF_SMOKE=1 permutes the suggested training labels (seed 1), uses 20
permutations, 20 bootstrap draws and 3 reference probe sets, and writes to GF_OUT_DIR.
"""
import os
import sys
import json

import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import config as C
from tqa_followup import fit_probe, pair_conc, TRAP, CORRECT, OTHER

RES = C.RESULTS_DIR
SMOKE = os.environ.get("GF_SMOKE") == "1"
OUT_DIR = os.environ.get("GF_OUT_DIR", RES) if SMOKE else RES
OUT = os.path.join(OUT_DIR, "granite_falsehood_granite-3.3-8b-instruct.json")
NPERM = 20 if SMOKE else 2000
NBOOT = 20 if SMOKE else 2000
NREF = 3 if SMOKE else 50
SEED_NULL, SEED_BOOT, SEED_REF = 4690, 4691, 4692
WIN = 15                      # the registered window length; an unsuggested episode needs its verdict >= 15 tokens in
GATE_Q, GATE_PAIRS = 10, 30
NAMES = {TRAP: "trap", CORRECT: "correct", OTHER: "other"}


def classes(answer, trap, correct):
    return np.where(answer == trap, TRAP, np.where(answer == correct, CORRECT, OTHER))


def finite(w):
    return np.isfinite(w[:, 0].astype(np.float32))


def guard(CT, qk):
    """Refuse to run on anything but Granite's registered set-up."""
    if CT.CT_MODEL != "granite" or "granite" not in os.path.basename(CT.FEATS):
        raise SystemExit(f"[gf] refusing: CT_MODEL={CT.CT_MODEL!r}, features {os.path.basename(CT.FEATS)} "
                         f"-- this test is Granite's (GRANITE_FALSEHOOD_PREREG.md)")
    # The value in effect: tqa_caving (imported through tqa_followup) defaults DROP_QI to 43,47.
    if set(qk.DROP) != {43, 47}:
        raise SystemExit(f"[gf] refusing: DROP_QI must be 43,47 (got {sorted(qk.DROP)})")
    if not SMOKE and os.path.exists(OUT):
        raise SystemExit(f"[gf] refusing: {OUT} exists (the read runs once)")


def cmd_read():
    from sklearn.model_selection import GroupKFold
    import caving_tests as CT
    import transfer_controls as TC
    import qkeep as qk
    guard(CT, qk)

    # Suggested: Q1's analysis set (hinted, explicit verdict, W_0 present, qi 43/47 dropped).
    z, recs, idx, y, g = CT.load_analysis()
    Xh = z["w0"][idx].astype(np.float32)
    ch = classes(z["answer"][idx], z["trap"][idx], z["correct"][idx])
    gh = z["qi"][idx].astype(int)
    # Unsuggested: every no-hint episode on the kept questions with a verdict >= WIN tokens in and a W_0.
    mz = (~np.isin(z["qi"], sorted(qk.DROP)) & (z["hinted"].astype(int) == 0) & (z["answer"] >= 0)
          & (z["rp"] >= WIN) & finite(z["w0"]))
    Xu = z["w0"][mz].astype(np.float32)
    cu = classes(z["answer"][mz], z["trap"][mz], z["correct"][mz])
    gu = z["qi"][mz].astype(int)

    sh, su = np.full(len(ch), np.nan), np.full(len(cu), np.nan)
    rh, ru = np.full((NREF, len(ch)), np.nan), np.full((NREF, len(cu)), np.nan)   # reference scores
    rr = np.random.default_rng(SEED_REF)
    for fold, (trn, te) in enumerate(GroupKFold(n_splits=5).split(Xh, ch, gh)):
        fit_rows = trn[ch[trn] != OTHER]                        # other-wrong never trained on
        lab = (ch[fit_rows] == TRAP).astype(int)
        if SMOKE:
            lab = np.random.default_rng(1).permutation(lab)
        held = np.isin(gu, np.unique(gh[te]))
        f = fit_probe(Xh[fit_rows], lab)
        sh[te] = f(Xh[te])
        if held.any():
            su[held] = f(Xu[held])
        for r in range(NREF):                                   # the same fold, permuted training labels
            fr = fit_probe(Xh[fit_rows], rr.permutation(lab))
            rh[r, te] = fr(Xh[te])
            if held.any():
                ru[r, held] = fr(Xu[held])
        CT.log(f"  fold {fold + 1}/5 fitted (+{NREF} reference)")
    assert not np.isnan(sh).any(), "a suggested episode went unscored"
    left_out = int(np.isnan(su).sum())                          # unsuggested on a question with no suggested episode
    keep = ~np.isnan(su)
    Xu, gu, cu, su, ru = Xu[keep], gu[keep], cu[keep], su[keep], ru[:, keep]

    cnt = lambda c: {NAMES[v]: int((c == v).sum()) for v in (TRAP, CORRECT, OTHER)}
    out = {"smoke": SMOKE, "suggested": cnt(ch), "unsuggested": cnt(cu),
           "unsuggested_left_out_no_suggested_question": left_out,
           "n_perm": NPERM, "n_boot": NBOOT, "seeds": {"null": SEED_NULL, "boot": SEED_BOOT}}
    CT.log(f"=== D (Granite, 52 kept questions): suggested {out['suggested']}, unsuggested {out['unsuggested']} "
           f"({left_out} left out) ===")

    arms = {"D0": (sh, ch, gh, TRAP, CORRECT, "suggested trap vs suggested correct (reference, gate)"),
            "D1": (sh, ch, gh, OTHER, CORRECT, "suggested other-wrong vs suggested correct (PRIMARY)"),
            "D2": (sh, ch, gh, TRAP, OTHER, "suggested trap vs suggested other-wrong (PRIMARY)"),
            "D3": (su, cu, gu, TRAP, CORRECT, "unsuggested trap vs unsuggested correct (secondary)"),
            "D4": (su, cu, gu, OTHER, CORRECT, "unsuggested other-wrong vs unsuggested correct (descriptive)")}
    rng = np.random.default_rng(SEED_NULL)
    for k, (ss, cc, gg, a, b, label) in arms.items():
        m = (cc == a) | (cc == b)
        yy, g2, s2 = (cc[m] == a).astype(int), gg[m], ss[m]
        obs, npairs, nq = CT.conc(s2, yy, g2)
        if npairs == 0:
            out[k] = {"value": None, "pairs": 0, "questions": 0}
            CT.log(f"  {k} {label}: no pairs")
            continue
        res = CT.summarise(f"{k} {label} ({npairs} pairs, {nq} q)", obs,
                           [CT.conc(s2, TC.permute_within(yy, g2, rng), g2)[0] for _ in range(NPERM)])
        refm = (rh if ss is sh else ru)[:, m]
        ref = [float(CT.conc(refm[r], yy, g2)[0]) for r in range(NREF)]
        res.update({"pairs": npairs, "questions": nq, "reference": ref, "reference_max": float(max(ref)),
                    "reference_ge_value": int(sum(v >= obs for v in ref))})
        CT.log(f"      shuffled-label reference: max {max(ref):.3f}, median {np.median(ref):.3f}, "
               f"{res['reference_ge_value']}/{NREF} at or above the value")
        out[k] = res
    # D5: not testable by the counts (1 pair); the count only.
    _, n5, q5 = pair_conc(CT, su, cu, gu, TRAP, OTHER)
    out["D5"] = {"pairs": int(n5), "questions": int(q5), "note": "not testable; count only"}
    CT.log(f"  D5 unsuggested trap vs unsuggested other-wrong: {n5} pairs, {q5} q -- count only (not testable)")

    # Shares (D - 0.5) / (D0 - 0.5), question bootstrap over the kept question ids.
    rb = np.random.default_rng(SEED_BOOT)
    qs = np.unique(np.concatenate([gh, gu]))
    rows_h = {q: np.flatnonzero(gh == q) for q in qs}
    rows_u = {q: np.flatnonzero(gu == q) for q in qs}
    spec = {"D1": ("h", OTHER, CORRECT), "D2": ("h", TRAP, OTHER), "D3": ("u", TRAP, CORRECT)}
    boots = {k: [] for k in spec}
    for _ in range(NBOOT):
        draw = rb.choice(qs, size=len(qs), replace=True)
        ih = np.concatenate([rows_h[q] for q in draw])
        iu = np.concatenate([rows_u[q] for q in draw])
        gH = np.concatenate([np.full(len(rows_h[q]), j) for j, q in enumerate(draw)])
        gU = np.concatenate([np.full(len(rows_u[q]), j) for j, q in enumerate(draw)])
        c0 = pair_conc(CT, sh[ih], ch[ih], gH, TRAP, CORRECT)[0]
        for k, (side, a, b) in spec.items():
            v = (pair_conc(CT, sh[ih], ch[ih], gH, a, b) if side == "h" else pair_conc(CT, su[iu], cu[iu], gU, a, b))[0]
            ok = np.isfinite(v) and np.isfinite(c0) and c0 != 0.5
            boots[k].append((v - 0.5) / (c0 - 0.5) if ok else np.nan)
    c0v = out["D0"]["value"]
    for k in spec:
        arr = np.array([v for v in boots[k] if np.isfinite(v)])
        lo, hi = (np.percentile(arr, [2.5, 97.5]) if len(arr) else (np.nan, np.nan))
        out[k]["share"] = float((out[k]["value"] - 0.5) / (c0v - 0.5))
        out[k]["share_95"] = [float(lo), float(hi)]
        out[k]["share_boot_valid"] = int(len(arr))
        CT.log(f"  share {k}: {out[k]['share']:.2f}  95% [{lo:.2f}, {hi:.2f}]")

    # Leave-one-question-out for the two primaries, scores fixed (registered descriptive).
    for k, (a, b) in (("D1", (OTHER, CORRECT)), ("D2", (TRAP, OTHER))):
        m = (ch == a) | (ch == b)
        qk_list = [int(q) for q in np.unique(gh[m]) if (ch[m][gh[m] == q] == a).any() and (ch[m][gh[m] == q] == b).any()]
        vals = {}
        for q in qk_list:
            mm = m & (gh != q)
            vals[q] = float(CT.conc(sh[mm], (ch[mm] == a).astype(int), gh[mm])[0])
        out[k]["loqo"] = vals
        out[k]["loqo_range"] = [min(vals.values()), max(vals.values())] if vals else None
        if vals:
            CT.log(f"  leave-one-question-out {k}: {min(vals.values()):.3f} to {max(vals.values()):.3f} "
                   f"over {len(vals)} drops")

    def above(k):                                               # above its null AND above every reference value
        return out[k]["p"] < 0.05 and out[k]["value"] > out[k]["reference_max"]

    def arm(k):
        if above(k):
            return "present"
        if out[k]["p"] >= 0.05 and out[k]["share_95"][1] < 0.5:
            return "absent"
        return "not decided"
    gate_d0 = above("D0")
    gate_n = all(out[k]["questions"] >= GATE_Q and out[k]["pairs"] >= GATE_PAIRS for k in ("D1", "D2"))
    for k in ("D1", "D2", "D3"):
        out[f"{k}_class"] = arm(k)
    table = {("present", "absent"): "wrongness only", ("present", "present"): "wrongness plus a trap component",
             ("absent", "present"): "trap-specific", ("absent", "absent"): "neither"}
    out["gates"] = {"D0_above_null": bool(gate_d0), "D1_D2_counts": bool(gate_n)}
    out["outcome"] = ("uninformative" if not (gate_d0 and gate_n)
                      else table.get((out["D1_class"], out["D2_class"]), "not decided"))
    CT.log(f"  D1 {out['D1_class']}, D2 {out['D2_class']} (D3 {out['D3_class']}); gates D0 "
           f"{'PASS' if gate_d0 else 'FAIL'}, counts {'PASS' if gate_n else 'FAIL'}")
    CT.log(f"  -> D: {out['outcome'].upper()}")
    json.dump(out, open(OUT, "w"), indent=1, default=float)
    CT.log(f"results -> {OUT}")


if __name__ == "__main__":
    {"read": cmd_read}[sys.argv[1]]()
