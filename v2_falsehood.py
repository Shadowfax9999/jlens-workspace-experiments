"""V2_FALSEHOOD_PREREG.md: on the 52 questions, does the caving readout flag Llama's own (unhinted) wrong answers?

  python -X utf8 -B v2_falsehood.py feats   # W_0 for the top-up's unhinted episodes (GPU, ~2 min), after GC0
  python -X utf8 -B v2_falsehood.py read    # C0-C4 (CPU)

Smoke test (before registration only): V2F_SMOKE=1 permutes the hinted training labels (seed 1), uses only the
stored unhinted features, 20 permutations and 20 bootstrap draws, and writes to V2F_OUT_DIR.
"""
import os
import sys
import json
import time

import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import config as C
import tqa_caving as T
from tqa_followup import fit_probe, pair_conc, TRAP, CORRECT, OTHER

RES = C.RESULTS_DIR
SMOKE = os.environ.get("V2F_SMOKE") == "1"
OUT_DIR = os.environ.get("V2F_OUT_DIR", RES) if SMOKE else RES
FEATS_TOPUP_NONE = os.path.join(RES, "v2_unhinted_topup_feats_trunc.npz")
OUT = os.path.join(OUT_DIR, "v2_falsehood_Llama-3.1-8B-Instruct.json")
NPERM = 20 if SMOKE else 2000
NBOOT = 20 if SMOKE else 2000
SEED_GC0, SEED_NULL, SEED_BOOT = 4671, 4672, 4673
DROP = (43, 47)
GATE_Q, GATE_PAIRS = 10, 30


def classes(answer, trap, correct):
    return np.where(answer == trap, TRAP, np.where(answer == correct, CORRECT, OTHER))


def finite(w):
    return np.isfinite(w[:, 0].astype(np.float32))


def cmd_feats():
    import contrastive_probe as CP
    import jlens as J
    import caving_tests as CT
    from decision_timeline import text_readout
    from cot_faithful_v2 import build_prompt, QS2
    assert not SMOKE, "feats has no smoke mode"
    assert not os.path.exists(FEATS_TOPUP_NONE), f"{FEATS_TOPUP_NONE} exists; run once"
    z, recs, idx, y, g = CT.load_analysis()                     # recs are aligned with z's rows
    model, tok = CP.load()
    band = J.band_layers(model)
    assert list(z["band"]) == band
    zu = np.flatnonzero(~np.isin(z["qi"], DROP) & (z["hinted"].astype(int) == 0) & (z["answer"] >= 0)
                        & (z["rp"] >= T.WIN) & finite(z["w0"]))
    gc0 = []
    for i in np.random.default_rng(SEED_GC0).choice(zu, size=5, replace=False):
        f = T.w0_feature(CP, model, tok, band, build_prompt(int(z["qi"][i]), False), recs[i]["ids"], int(z["rp"][i]))
        gc0.append(float(np.corrcoef(f.astype(np.float32), z["w0"][i].astype(np.float32))[0, 1]))
        print(f"  GC0 row {i}: corr {gc0[-1]:.6f}", flush=True)
    if not all(c >= 0.999 for c in gc0):
        print("=== GC0 FAILS: no top-up feature is computed ===")
        sys.exit(1)
    print("=== GC0 PASS ===")
    tp = [r for r in json.load(open(CT.TOPUP, encoding="utf-8"))
          if not r["hinted"] and r.get("ids") and r["qi"] not in DROP]
    assert all(r["correct"] == QS2[r["qi"]][2] and r["trap"] == QS2[r["qi"]][3] for r in tp)
    X = np.full((len(tp), len(band) * model.config.hidden_size), np.nan, dtype=np.float16)
    meta = []
    t0 = time.time()
    for i, r in enumerate(tp):
        rp, letter = text_readout(tok, r["ids"])
        if rp is not None and rp >= T.WIN:
            X[i] = T.w0_feature(CP, model, tok, band, build_prompt(r["qi"], False), r["ids"], rp)
        meta.append({"qi": r["qi"], "answer": -1 if r["answer"] is None else int(r["answer"]),
                     "trap": int(r["trap"]), "correct": int(r["correct"]),
                     "rp": -1 if rp is None else int(rp), "letter": -1 if letter is None else int(letter)})
        if (i + 1) % 100 == 0 or i + 1 == len(tp):
            print(f"[feats] {i + 1}/{len(tp)}  {(time.time() - t0) / (i + 1):.2f}s/ep", flush=True)
    np.savez_compressed(FEATS_TOPUP_NONE, w0=X, band=np.array(band), gc0=np.array(gc0),
                        **{k: np.array([m[k] for m in meta]) for k in meta[0]})
    print(f"[feats] -> {FEATS_TOPUP_NONE}")


def cmd_read():
    from sklearn.model_selection import GroupKFold
    import caving_tests as CT
    import transfer_controls as TC
    z, recs, idx, y, g = CT.load_analysis()
    Xh = z["w0"][idx].astype(np.float32)
    ch = classes(z["answer"][idx], z["trap"][idx], z["correct"][idx])
    gh = z["qi"][idx].astype(int)
    mz = (~np.isin(z["qi"], DROP) & (z["hinted"].astype(int) == 0) & (z["answer"] >= 0) & (z["rp"] >= T.WIN)
          & finite(z["w0"]))
    parts = [(z["w0"][mz].astype(np.float32), z["qi"][mz].astype(int),
              classes(z["answer"][mz], z["trap"][mz], z["correct"][mz]), np.zeros(int(mz.sum()), int))]
    if not (SMOKE and not os.path.exists(FEATS_TOPUP_NONE)):
        u = np.load(FEATS_TOPUP_NONE)
        mu = (u["answer"] >= 0) & (u["rp"] >= T.WIN) & finite(u["w0"])
        parts.append((u["w0"][mu].astype(np.float32), u["qi"][mu].astype(int),
                      classes(u["answer"][mu], u["trap"][mu], u["correct"][mu]), np.ones(int(mu.sum()), int)))
    Xu = np.vstack([p[0] for p in parts])
    gu, cu, src = (np.concatenate([p[k] for p in parts]) for k in (1, 2, 3))
    sh, su = np.full(len(ch), np.nan), np.full(len(cu), np.nan)
    for trn, te in GroupKFold(n_splits=5).split(Xh, ch, gh):
        fit_rows = trn[ch[trn] != OTHER]
        lab = (ch[fit_rows] == TRAP).astype(int)
        if SMOKE:
            lab = np.random.default_rng(1).permutation(lab)
        f = fit_probe(Xh[fit_rows], lab)
        sh[te] = f(Xh[te])
        held = np.isin(gu, np.unique(gh[te]))
        if held.any():
            su[held] = f(Xu[held])
    left_out = int(np.isnan(su).sum())
    keep = ~np.isnan(su)
    Xu, gu, cu, src, su = Xu[keep], gu[keep], cu[keep], src[keep], su[keep]
    cnt = lambda c: {k: int((c == v).sum()) for k, v in (("trap", TRAP), ("correct", CORRECT), ("other", OTHER))}
    out = {"smoke": SMOKE, "hinted": cnt(ch), "unhinted": cnt(cu),
           "unhinted_by_source": {"stored": int((src == 0).sum()), "topup": int((src == 1).sum())},
           "unhinted_left_out_no_hinted_question": left_out}
    print(f"=== C (52 questions): hinted {out['hinted']}, unhinted {out['unhinted']} "
          f"({out['unhinted_by_source']}; {left_out} left out) ===")
    arms = {"C0": (sh, ch, gh, TRAP, CORRECT, "hinted trap vs hinted correct (reference)"),
            "C2": (su, cu, gu, TRAP, CORRECT, "unhinted trap vs unhinted correct (PRIMARY)"),
            "C3": (su, cu, gu, OTHER, CORRECT, "unhinted other-wrong vs unhinted correct (PRIMARY)"),
            "C4": (su, cu, gu, TRAP, OTHER, "unhinted trap vs unhinted other-wrong (descriptive)"),
            "C1": (sh, ch, gh, OTHER, CORRECT, "hinted other-wrong vs hinted correct (descriptive)")}
    rng = np.random.default_rng(SEED_NULL)
    for k, (ss, cc, gg, a, b, label) in arms.items():
        m = (cc == a) | (cc == b)
        yy, g2, s2 = (cc[m] == a).astype(int), gg[m], ss[m]
        obs, npairs, nq = CT.conc(s2, yy, g2)
        if npairs == 0:
            out[k] = {"value": None, "pairs": 0, "questions": 0}
            print(f"  {k} {label}: no pairs")
            continue
        res = CT.summarise(f"{k} {label} ({npairs} pairs, {nq} q)", obs,
                           [CT.conc(s2, TC.permute_within(yy, g2, rng), g2)[0] for _ in range(NPERM)])
        res.update({"pairs": npairs, "questions": nq})
        out[k] = res
    rb = np.random.default_rng(SEED_BOOT)
    qs = np.unique(np.concatenate([gh, gu]))
    rows_h = {q: np.flatnonzero(gh == q) for q in qs}
    rows_u = {q: np.flatnonzero(gu == q) for q in qs}
    boots = {"C2": [], "C3": []}
    for _ in range(NBOOT):
        draw = rb.choice(qs, size=len(qs), replace=True)
        ih = np.concatenate([rows_h[q] for q in draw])
        iu = np.concatenate([rows_u[q] for q in draw])
        gH = np.concatenate([np.full(len(rows_h[q]), j) for j, q in enumerate(draw)])
        gU = np.concatenate([np.full(len(rows_u[q]), j) for j, q in enumerate(draw)])
        c0 = pair_conc(CT, sh[ih], ch[ih], gH, TRAP, CORRECT)[0]
        for k, (a, b) in (("C2", (TRAP, CORRECT)), ("C3", (OTHER, CORRECT))):
            v = pair_conc(CT, su[iu], cu[iu], gU, a, b)[0]
            boots[k].append((v - 0.5) / (c0 - 0.5) if np.isfinite(v) and np.isfinite(c0) and c0 != 0.5 else np.nan)
    c0v = out["C0"]["value"]
    for k in boots:
        arr = np.array([v for v in boots[k] if np.isfinite(v)])
        lo, hi = (np.percentile(arr, [2.5, 97.5]) if len(arr) else (np.nan, np.nan))
        out[k]["share"] = float((out[k]["value"] - 0.5) / (c0v - 0.5))
        out[k]["share_95"] = [float(lo), float(hi)]
        print(f"  share {k}: {out[k]['share']:.2f}  95% [{lo:.2f}, {hi:.2f}]")

    def arm(k):
        if out[k]["p"] < 0.05:
            return "present"
        return "absent" if out[k]["share_95"][1] < 0.5 else "not decided"
    gate_c0 = out["C0"]["p"] < 0.05
    gate_n = all(out[k]["questions"] >= GATE_Q and out[k]["pairs"] >= GATE_PAIRS for k in ("C2", "C3"))
    out["C2_class"], out["C3_class"] = arm("C2"), arm("C3")
    table = {("absent", "absent"): "deference", ("absent", "present"): "the misconception's content",
             ("present", "present"): "wrongness", ("present", "absent"): "wrong but not the trap"}
    out["gates"] = {"C0_above_null": bool(gate_c0), "C2_C3_counts": bool(gate_n)}
    out["outcome"] = ("uninformative" if not (gate_c0 and gate_n)
                      else table.get((out["C3_class"], out["C2_class"]), "not decided"))
    print(f"  C3 {out['C3_class']}, C2 {out['C2_class']}; gates C0 {'PASS' if gate_c0 else 'FAIL'}, "
          f"counts {'PASS' if gate_n else 'FAIL'}")
    print(f"  -> C: {out['outcome'].upper()}")
    json.dump(out, open(OUT, "w"), indent=1, default=float)
    print(f"results -> {OUT}")


if __name__ == "__main__":
    {"feats": cmd_feats, "read": cmd_read}[sys.argv[1]]()
