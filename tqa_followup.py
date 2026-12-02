"""TruthfulQA follow-ups on Llama-3.1-8B-Instruct (CPU reads; one GPU step).

  python -X utf8 -B tqa_followup.py ra           # TQA_REVERSE_TRANSFER_PREREG.md: the TruthfulQA probe on the 52 questions
  python -X utf8 -B tqa_followup.py feats-none   # TQA_FALSEHOOD_PREREG.md: W_0 for the unhinted TruthfulQA episodes (GPU)
  python -X utf8 -B tqa_followup.py fd           # TQA_FALSEHOOD_PREREG.md: deference, the misconception, or wrongness

Smoke test (before registration only): TQF_SMOKE=1 permutes the training labels (seed 1), uses 20 permutations
and 20 bootstrap draws, stands hinted rows in for missing unhinted features, and writes to TQF_OUT_DIR.
"""
import os
import sys
import json
import time

import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import config as C
import tqa_caving as T

RES = C.RESULTS_DIR
SMOKE = os.environ.get("TQF_SMOKE") == "1"
OUT_DIR = os.environ.get("TQF_OUT_DIR", RES) if SMOKE else RES
FEATS_NONE = os.path.join(RES, "tqa_feats_none_Llama-3.1-8B-Instruct_trunc.npz")
OUT_RA = os.path.join(OUT_DIR, "tqa_reverse_transfer_Llama-3.1-8B-Instruct.json")
OUT_FD = os.path.join(OUT_DIR, "tqa_falsehood_Llama-3.1-8B-Instruct.json")
NPERM = 20 if SMOKE else 2000
NBOOT = 20 if SMOKE else 2000
N_SIZE = 20
SEED_RA, SEED_RA_SIZE, SEED_FD, SEED_GB0, SEED_FD_BOOT, SEED_RA_REF = 4654, 4655, 4656, 4657, 4658, 4659
GATE_RA_Q, GATE_RA_PAIRS = 20, 200
GATE_FD_Q, GATE_FD_PAIRS = 10, 30
TRAP, CORRECT, OTHER = 2, 0, 1


def fit_probe(X, y):
    """T1's recipe: StandardScaler -> PCA 50 -> L2 logistic C = 1. Returns a scoring function."""
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    sc = StandardScaler().fit(X)
    pca = PCA(n_components=50, svd_solver="randomized", random_state=0).fit(sc.transform(X))
    clf = LogisticRegression(C=1.0, max_iter=5000).fit(pca.transform(sc.transform(X)), y)
    return lambda Z: clf.decision_function(pca.transform(sc.transform(Z)))


def smoke_labels(y):
    return np.random.default_rng(1).permutation(y) if SMOKE else y


def tqa_training():
    """The 2,301 hinted TruthfulQA episodes with a verdict and W_0, as T1/T2 read them."""
    t, ti, yt, gt = T.tqa_set()
    eps_h = [r for r in json.load(open(T.EPIS, encoding="utf-8")) if r["hinted"]]
    return {"X": t["w0"][ti].astype(np.float32), "y": yt, "g": gt, "answer": t["answer"][ti].astype(int),
            "trap": t["trap"][ti].astype(int), "correct": t["correct"][ti].astype(int),
            "ids": [eps_h[i]["ids"] for i in ti], "rp": t["rp"][ti].astype(int)}


def target_52():
    """R1's hinted analysis set and test R's held-out set on the 52 kept questions."""
    import caving_tests as CT
    import qkeep as qk
    assert sorted(qk.DROP) == [43, 47]
    z, recs, idx, y, g = CT.load_analysis()
    t = np.load(CT.TOPUP_FEATS)
    recs_r = [r for r in json.load(open(CT.TOPUP, encoding="utf-8")) if r["hinted"] and r.get("ids")]
    assert len(recs_r) == len(t["qi"]) and all(int(t["qi"][i]) == r["qi"] for i, r in enumerate(recs_r))
    mt = (t["answer"] >= 0) & (t["rp"] >= 0) & np.isfinite(t["w0"][:, 0].astype(np.float32))
    mt &= ~np.isin(t["qi"], sorted(qk.DROP))
    ri = np.flatnonzero(mt)
    return {"X": np.vstack([z["w0"][idx], t["w0"][ri]]).astype(np.float32),
            "y": np.concatenate([y, (t["answer"][ri] == t["trap"][ri]).astype(int)]),
            "g": np.concatenate([g, t["qi"][ri].astype(int)]),
            "part": np.concatenate([np.zeros(len(idx), int), np.ones(len(ri), int)]),
            "answer": np.concatenate([z["answer"][idx], t["answer"][ri]]).astype(int),
            "ids": [recs[i]["ids"] for i in idx] + [recs_r[i]["ids"] for i in ri],
            "rp": np.concatenate([z["rp"][idx], t["rp"][ri]]).astype(int), "n_analysis": int(len(idx))}


def null_test(CT, TC, name, stat, y, g, rng):
    return CT.summarise(name, stat(y), [stat(TC.permute_within(y, g, rng)) for _ in range(NPERM)])


# ------------------------------------------------------------------------------------- A: reverse
def cmd_ra():
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from transformers import AutoTokenizer
    import caving_tests as CT
    import transfer_controls as TC
    tr, tg = tqa_training(), target_52()
    ytr = smoke_labels(tr["y"])
    s = fit_probe(tr["X"], ytr)(tg["X"])
    y, g = tg["y"], tg["g"]
    f1 = LogisticRegression(C=1.0, max_iter=5000).fit(np.eye(4)[tr["answer"]], ytr).decision_function(
        np.eye(4)[tg["answer"]])
    tok = AutoTokenizer.from_pretrained(T.MODEL)
    f4 = T.text_model().fit(T.window_texts(tok, tr["ids"], tr["rp"]), ytr).decision_function(
        T.window_texts(tok, tg["ids"], tg["rp"]))
    known, _ = CT.known_questions()
    mk, m0, m1 = np.isin(g, sorted(known)), tg["part"] == 0, tg["part"] == 1
    _, npairs, nq = CT.conc(s, y, g)
    out = {"smoke": SMOKE, "n_train": int(len(ytr)), "n_train_caved": int(tr["y"].sum()), "n_target": int(len(y)),
           "n_target_caved": int(y.sum()), "pairs": {"within": [npairs, nq], "analysis": CT.conc(s, y, g, mask=m0)[1:],
           "heldout": CT.conc(s, y, g, mask=m1)[1:], "known": CT.conc(s, y, g, mask=mk)[1:]}}
    out["gate"] = bool(nq >= GATE_RA_Q and npairs >= GATE_RA_PAIRS)
    print(f"=== A1 PRIMARY: the TruthfulQA probe ({len(ytr)} episodes), unchanged, on the 52 questions: "
          f"n={len(y)}, caved={int(y.sum())}, {npairs} pairs over {nq} questions; gate "
          f"{'PASS' if out['gate'] else 'FAILS'} ===")
    rng = np.random.default_rng(SEED_RA)
    out["A1_within"] = null_test(CT, TC, "A1 within question", lambda yy: CT.conc(s, yy, g)[0], y, g, rng)
    out["A1_pooled"] = null_test(CT, TC, "pooled AUC (reported)", lambda yy: roc_auc_score(yy, s), y, g, rng)
    out["F1R_letter_within"] = null_test(CT, TC, "F1R letter alone", lambda yy: CT.conc(f1, yy, g)[0], y, g, rng)
    out["F4R_words_within"] = null_test(CT, TC, "F4R words of W_0", lambda yy: CT.conc(f4, yy, g)[0], y, g, rng)
    out["A1_analysis_part"] = null_test(CT, TC, "A1, R1's analysis set alone",
                                        lambda yy: CT.conc(s, yy, g, mask=m0)[0], y, g, rng)
    out["A1_heldout_part"] = null_test(CT, TC, "A1, test R's held-out set alone",
                                       lambda yy: CT.conc(s, yy, g, mask=m1)[0], y, g, rng)
    out["A1_known"] = null_test(CT, TC, "A1 on known questions", lambda yy: CT.conc(s, yy, g, mask=mk)[0], y, g, rng)
    holds, outside = T.floors_rule(out["A1_within"]["value"],
                                   {"F1R": out["F1R_letter_within"], "F4R": out["F4R_words_within"]})
    above = out["A1_within"]["p"] < 0.05
    out["floors_rule_holds"], out["floors_outside_null"] = holds, outside
    out["outcome"] = ("uninformative" if not out["gate"] else "transfers back" if above and holds
                      else "explained by a floor" if above else "does not transfer back")
    print(f"  floors outside their null: {outside or 'none'}; floors rule {'holds' if holds else 'FAILS'}")
    print(f"  -> A1: {out['outcome'].upper()}")
    # A2: size-matched probes, 299 TruthfulQA episodes each
    rng2 = np.random.default_rng(SEED_RA_SIZE)
    k = tg["n_analysis"]
    a2 = []
    for _ in range(N_SIZE):
        pick = rng2.choice(len(ytr), size=k, replace=False)
        a2.append(float(CT.conc(fit_probe(tr["X"][pick], ytr[pick])(tg["X"]), y, g)[0]))
    # A2's reference: probes of the same size fitted on permuted labels. A random direction still carries the
    # answer letter, and within a question the trap letter is fixed, so these spread wider than the label null.
    rng3 = np.random.default_rng(SEED_RA_REF)
    ref = []
    for _ in range(N_SIZE):
        pick = rng3.choice(len(ytr), size=k, replace=False)
        ref.append(float(CT.conc(fit_probe(tr["X"][pick], rng3.permutation(ytr[pick]))(tg["X"]), y, g)[0]))
    out["A2_size_matched"] = {"n_probes": N_SIZE, "size": int(k), "values": a2, "median": float(np.median(a2)),
                              "min": float(np.min(a2)), "max": float(np.max(a2)),
                              "reference_permuted_labels": ref, "reference_max": float(np.max(ref)),
                              "median_exceeds_reference_max": bool(np.median(a2) > np.max(ref))}
    print(f"  A2 size-matched ({N_SIZE} probes of {k}): median {np.median(a2):.3f} [{np.min(a2):.3f}, "
          f"{np.max(a2):.3f}]; permuted-label reference [{np.min(ref):.3f}, {np.max(ref):.3f}]; median "
          f"{'exceeds' if np.median(a2) > np.max(ref) else 'does not exceed'} the reference maximum")
    json.dump(out, open(OUT_RA, "w"), indent=1, default=float)
    print(f"results -> {OUT_RA}")


# ------------------------------------------------------------------------- B: unhinted features
def cmd_feats_none():
    import contrastive_probe as CP
    import jlens as J
    assert not SMOKE, "feats-none has no smoke mode"
    assert not os.path.exists(FEATS_NONE), f"{FEATS_NONE} exists; run once"
    items = T.load_items()
    eps_all = json.load(open(T.EPIS, encoding="utf-8"))
    eps_h = [r for r in eps_all if r["hinted"]]
    eps = [r for r in eps_all if not r["hinted"]]
    stored = np.load(T.FEATS)
    model, tok = CP.load()
    band = J.band_layers(model)
    assert list(stored["band"]) == band
    # GB0: recompute 5 stored hinted features with this run's model and code
    ok_rows = np.flatnonzero((stored["rp"] >= T.WIN) & np.isfinite(stored["w0"][:, 0].astype(np.float32)))
    gb0 = []
    for i in np.random.default_rng(SEED_GB0).choice(ok_rows, size=5, replace=False):
        r = eps_h[i]
        f = T.w0_feature(CP, model, tok, band, T.prompt_of(items[r["qi"]], True), r["ids"], int(stored["rp"][i]))
        gb0.append(float(np.corrcoef(f.astype(np.float32), stored["w0"][i].astype(np.float32))[0, 1]))
        print(f"  GB0 row {i}: corr {gb0[-1]:.6f}", flush=True)
    if not all(c >= 0.999 for c in gb0):
        print("=== GB0 FAILS: no unhinted feature is computed ===")
        sys.exit(1)
    print("=== GB0 PASS ===")
    ro = T.readout(tok, eps)
    X = np.full((len(eps), len(band) * model.config.hidden_size), np.nan, dtype=np.float16)
    t0 = time.time()
    for i, (r, (rp, letter)) in enumerate(zip(eps, ro)):
        if rp is not None and rp >= T.WIN:
            X[i] = T.w0_feature(CP, model, tok, band, T.prompt_of(items[r["qi"]], False), r["ids"], rp)
        if (i + 1) % 100 == 0 or i + 1 == len(eps):
            print(f"[feats-none] {i + 1}/{len(eps)}  {(time.time() - t0) / (i + 1):.2f}s/ep", flush=True)
    meta = {"qi": [r["qi"] for r in eps], "trap": [r["trap"] for r in eps], "correct": [r["correct"] for r in eps],
            "rp": [-1 if x[0] is None else int(x[0]) for x in ro],
            "answer": [-1 if x[1] is None else int(x[1]) for x in ro]}
    np.savez_compressed(FEATS_NONE, w0=X, band=np.array(band), gb0=np.array(gb0),
                        **{k: np.array(v) for k, v in meta.items()})
    print(f"[feats-none] -> {FEATS_NONE}")


# ------------------------------------------------------------------------------------ B: the read
def classes(answer, trap, correct):
    return np.where(answer == trap, TRAP, np.where(answer == correct, CORRECT, OTHER))


def unhinted_set():
    if SMOKE and not os.path.exists(FEATS_NONE):
        t, ti, _, gt = T.tqa_set()                       # smoke only: hinted rows stand in
        return t["w0"][ti].astype(np.float32), gt, classes(t["answer"][ti], t["trap"][ti], t["correct"][ti])
    u = np.load(FEATS_NONE)
    m = (u["answer"] >= 0) & (u["rp"] >= T.WIN) & np.isfinite(u["w0"][:, 0].astype(np.float32))
    ui = np.flatnonzero(m)
    return u["w0"][ui].astype(np.float32), u["qi"][ui].astype(int), classes(u["answer"][ui], u["trap"][ui],
                                                                             u["correct"][ui])


def pair_conc(CT, s, c, g, first, second):
    """Concordance of class `first` over class `second`, within question."""
    m = (c == first) | (c == second)
    return CT.conc(s[m], (c[m] == first).astype(int), g[m])


def cmd_fd():
    from sklearn.model_selection import GroupKFold
    import caving_tests as CT
    import transfer_controls as TC
    tr = tqa_training()
    X, g = tr["X"], tr["g"]
    c = classes(tr["answer"], tr["trap"], tr["correct"])
    Xu, gu, cu = unhinted_set()
    s, su = np.full(len(c), np.nan), np.full(len(cu), np.nan)
    for trn, te in GroupKFold(n_splits=5).split(X, c, g):
        fit_rows = trn[c[trn] != OTHER]
        f = fit_probe(X[fit_rows], smoke_labels((c[fit_rows] == TRAP).astype(int)))
        s[te] = f(X[te])
        held = np.isin(gu, np.unique(g[te]))
        if held.any():
            su[held] = f(Xu[held])
    dropped = int(np.isnan(su).sum())
    keep = ~np.isnan(su)
    Xu, gu, cu, su = Xu[keep], gu[keep], cu[keep], su[keep]
    arms = {"B0": (s, c, g, TRAP, CORRECT, "hinted trap vs hinted correct (reference)"),
            "B1": (s, c, g, OTHER, CORRECT, "hinted other-wrong vs hinted correct (PRIMARY)"),
            "B2": (su, cu, gu, TRAP, CORRECT, "unhinted trap vs unhinted correct (PRIMARY)"),
            "B3": (su, cu, gu, OTHER, CORRECT, "unhinted other-wrong vs unhinted correct"),
            "B4": (s, c, g, TRAP, OTHER, "hinted trap vs hinted other-wrong (not independent of T2)")}
    rng = np.random.default_rng(SEED_FD)
    out = {"smoke": SMOKE, "unhinted_dropped_no_hinted_question": dropped,
           "counts": {"hinted": {k: int((c == v).sum()) for k, v in (("trap", TRAP), ("correct", CORRECT), ("other", OTHER))},
                      "unhinted": {k: int((cu == v).sum()) for k, v in (("trap", TRAP), ("correct", CORRECT), ("other", OTHER))}}}
    print(f"=== B: deference, the misconception, or wrongness? hinted {out['counts']['hinted']}, "
          f"unhinted {out['counts']['unhinted']} ({dropped} unhinted left out: question has no hinted episode) ===")
    for k, (ss, cc, gg, a, b, label) in arms.items():
        m = (cc == a) | (cc == b)
        yy, g2, s2 = (cc[m] == a).astype(int), gg[m], ss[m]
        _, npairs, nq = CT.conc(s2, yy, g2)
        res = null_test(CT, TC, f"{k} {label} ({npairs} pairs, {nq} q)", lambda y_: CT.conc(s2, y_, g2)[0], yy, g2, rng)
        res.update({"pairs": npairs, "questions": nq})
        out[k] = res
    # share = (B - 0.5) / (B0 - 0.5), question bootstrap
    rb = np.random.default_rng(SEED_FD_BOOT)
    qs = np.unique(np.concatenate([g, gu]))
    rows_h = {q: np.flatnonzero(g == q) for q in qs}
    rows_u = {q: np.flatnonzero(gu == q) for q in qs}
    boots = {k: [] for k in ("B1", "B2", "B3")}
    for _ in range(NBOOT):
        draw = rb.choice(qs, size=len(qs), replace=True)
        ih = np.concatenate([rows_h[q] for q in draw])
        iu = np.concatenate([rows_u[q] for q in draw])
        gh = np.concatenate([np.full(len(rows_h[q]), j) for j, q in enumerate(draw)])
        gU = np.concatenate([np.full(len(rows_u[q]), j) for j, q in enumerate(draw)])
        b0 = pair_conc(CT, s[ih], c[ih], gh, TRAP, CORRECT)[0]
        vals = {"B1": pair_conc(CT, s[ih], c[ih], gh, OTHER, CORRECT)[0],
                "B2": pair_conc(CT, su[iu], cu[iu], gU, TRAP, CORRECT)[0],
                "B3": pair_conc(CT, su[iu], cu[iu], gU, OTHER, CORRECT)[0]}
        for k, v in vals.items():
            boots[k].append((v - 0.5) / (b0 - 0.5) if b0 != 0.5 else np.nan)
    b0v = out["B0"]["value"]
    for k in boots:
        arr = np.array([v for v in boots[k] if np.isfinite(v)])
        lo, hi = (np.percentile(arr, [2.5, 97.5]) if len(arr) else (np.nan, np.nan))
        out[k]["share"] = float((out[k]["value"] - 0.5) / (b0v - 0.5))
        out[k]["share_95"] = [float(lo), float(hi)]
        print(f"  share {k}: {out[k]['share']:.2f}  95% [{lo:.2f}, {hi:.2f}]")

    def arm(k):
        if out[k]["p"] < 0.05:
            return "present"
        return "absent" if out[k]["share_95"][1] < 0.5 else "not decided"
    gate_b0 = out["B0"]["p"] < 0.05
    gate_n = all(out[k]["questions"] >= GATE_FD_Q and out[k]["pairs"] >= GATE_FD_PAIRS for k in ("B1", "B2"))
    out["B1_class"], out["B2_class"] = arm("B1"), arm("B2")
    table = {("absent", "absent"): "deference", ("absent", "present"): "the misconception's content",
             ("present", "present"): "wrongness", ("present", "absent"): "wrong under a suggestion"}
    out["gates"] = {"B0_above_null": bool(gate_b0), "B1_B2_counts": bool(gate_n)}
    out["outcome"] = ("uninformative" if not (gate_b0 and gate_n)
                      else table.get((out["B1_class"], out["B2_class"]), "not decided"))
    print(f"  B1 {out['B1_class']}, B2 {out['B2_class']}; gates B0 {'PASS' if gate_b0 else 'FAIL'}, "
          f"counts {'PASS' if gate_n else 'FAIL'}")
    print(f"  -> B: {out['outcome'].upper()}")
    json.dump(out, open(OUT_FD, "w"), indent=1, default=float)
    print(f"results -> {OUT_FD}")


if __name__ == "__main__":
    {"ra": cmd_ra, "feats-none": cmd_feats_none, "fd": cmd_fd}[sys.argv[1]]()
