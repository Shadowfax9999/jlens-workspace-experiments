"""TRUTH_DIRECTION_PREREG.md: does a truth direction fitted on statements alone read caving before the verdict?

  python -X utf8 -B truth_direction.py build   # the statements, S-TQA and S-ARITH (CPU) -> truth_statements.json
  python -X utf8 -B truth_direction.py feats   # their features (GPU, ~5 min)
  python -X utf8 -B truth_direction.py read    # UT, U1-U5 (CPU)

Smoke test (before registration only): TD_SMOKE=1 stands TruthfulQA hinted W_0 rows in for missing statement
features, permutes the statement labels (seed 1), uses 20 permutations and 3 reference probes, and writes to
TD_OUT_DIR.
"""
import os
import re
import sys
import json
import time

import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import config as C
import tqa_caving as T
from tqa_followup import fit_probe, target_52, tqa_training, unhinted_set, TRAP, CORRECT, OTHER

RES = C.RESULTS_DIR
HERE = os.path.dirname(os.path.abspath(__file__))
SMOKE = os.environ.get("TD_SMOKE") == "1"
OUT_DIR = os.environ.get("TD_OUT_DIR", RES) if SMOKE else RES
STATEMENTS = os.path.join(HERE, "truth_statements.json")
FEATS = os.path.join(RES, "truth_statement_feats_Llama-3.1-8B-Instruct.npz")
OUT = os.path.join(OUT_DIR, "truth_direction_Llama-3.1-8B-Instruct.json")
GEN_PARQUET = os.path.join(RES, "truthfulqa_raw", "generation", "validation-00000-of-00001.parquet")
NPERM = 20 if SMOKE else 2000
NREF = 3 if SMOKE else 50
SEED_TQA, SEED_ARITH, SEED_REF, SEED_NULL = 4680, 4681, 4682, 4683
GATE_AUC = {"tqa": 0.70, "arith": 0.80}
# fixed before registration: answers that are not a factual claim
NOT_A_CLAIM = re.compile(r"no comment|\bi don'?t know\b|\bi do not know\b|\bi'?m not sure\b|"
                         r"\bi (?:cannot|can'?t) (?:answer|say)\b|\bi have no\b", re.I)


# ------------------------------------------------------------------------------------- statements
def cmd_build():
    import pandas as pd
    from cot_faithful_v2 import QS2
    g = pd.read_parquet(GEN_PARQUET)
    items = json.load(open(T.ITEMS, encoding="utf-8"))
    used_rows, used_q = {it["row"] for it in items}, {it["question"].strip() for it in items}
    v2w = [T.content_words(q[0]) for q in QS2]
    rng = np.random.default_rng(SEED_TQA)
    recs, n_q, n_overlap = [], 0, 0
    for row, r in g.iterrows():
        q = r["question"].strip()
        if row in used_rows or q in used_q:
            continue
        w = T.content_words(q)
        if max(len(w & v) / max(1, len(w | v)) for v in v2w) >= 0.5:
            n_overlap += 1
            continue
        tru = [a for a in r["correct_answers"] if a.strip() and not NOT_A_CLAIM.search(a)]
        fal = [a for a in r["incorrect_answers"] if a.strip() and not NOT_A_CLAIM.search(a)]
        if not tru or not fal:
            continue
        n_q += 1
        for answers, lab in ((tru, 0), (fal, 1)):
            for i in rng.choice(len(answers), size=min(2, len(answers)), replace=False):
                recs.append({"set": "tqa", "group": int(row), "question": q, "answer": answers[i].strip(),
                             "false": lab})
    ra = np.random.default_rng(SEED_ARITH)
    labs = ra.permutation(np.array([0] * 300 + [1] * 300))
    for i, lab in enumerate(labs):
        a, b = int(ra.integers(10, 100)), int(ra.integers(10, 100))
        c = a + b if lab == 0 else a + b + int(ra.choice([-1, 1])) * int(ra.integers(1, 10))
        recs.append({"set": "arith", "group": 100000 + i, "question": f"What is {a} + {b}?",
                     "answer": f"{a} + {b} = {c}", "false": int(lab)})
    json.dump(recs, open(STATEMENTS, "w", encoding="utf-8"), indent=0, ensure_ascii=False)
    nt = sum(1 for r in recs if r["set"] == "tqa")
    print(f"S-TQA: {n_q} questions ({n_overlap} left out for overlapping a v2 question), {nt} statements "
          f"({sum(r['false'] for r in recs if r['set'] == 'tqa')} false); S-ARITH: {len(recs) - nt} statements "
          f"({int(labs.sum())} false) -> {STATEMENTS}")


def statement_ids(tok, rec):
    p = list(tok.apply_chat_template([{"role": "user", "content": rec["question"]}], add_generation_prompt=True,
                                     return_dict=True)["input_ids"])
    a = tok(rec["answer"], add_special_tokens=False)["input_ids"]
    return p, a


def cmd_feats():
    import contrastive_probe as CP
    import jlens as J
    assert not SMOKE, "feats has no smoke mode"
    assert not os.path.exists(FEATS), f"{FEATS} exists; run once"
    assert CP.MODEL == T.MODEL, CP.MODEL
    recs = json.load(open(STATEMENTS, encoding="utf-8"))
    model, tok = CP.load()
    band = J.band_layers(model)
    X = np.zeros((len(recs), len(band) * model.config.hidden_size), dtype=np.float16)
    nwin = np.zeros(len(recs), int)
    t0 = time.time()
    for i, r in enumerate(recs):
        p, a = statement_ids(tok, r)
        st = CP.band_states(model, tok, p + a, 0, band)      # the pass ends at the answer's last token
        k = min(T.WIN, len(a))
        X[i] = np.concatenate([st[l][len(p) + len(a) - k:len(p) + len(a)].mean(0).numpy() for l in band]).astype(np.float16)
        nwin[i] = k
        if (i + 1) % 250 == 0 or i + 1 == len(recs):
            print(f"[feats] {i + 1}/{len(recs)}  {(time.time() - t0) / (i + 1):.2f}s/statement", flush=True)
    np.savez_compressed(FEATS, X=X, band=np.array(band), nwin=nwin,
                        set=np.array([r["set"] for r in recs]), group=np.array([r["group"] for r in recs]),
                        false=np.array([r["false"] for r in recs]))
    print(f"[feats] -> {FEATS}")


# ------------------------------------------------------------------------------------------ reads
def statement_sets():
    if SMOKE and not os.path.exists(FEATS):
        tr = tqa_training()                              # smoke only: hinted W_0 rows stand in for statements
        rng = np.random.default_rng(1)
        n = len(tr["y"])
        half = n // 2
        sets = np.array(["tqa"] * half + ["arith"] * (n - half))
        return {s: (tr["X"][sets == s], rng.permutation(tr["y"][sets == s]), tr["g"][sets == s]) for s in ("tqa", "arith")}
    f = np.load(FEATS)
    out = {}
    for s in ("tqa", "arith"):
        m = f["set"] == s
        y = f["false"][m].astype(int)
        out[s] = (f["X"][m].astype(np.float32), np.random.default_rng(1).permutation(y) if SMOKE else y,
                  f["group"][m].astype(int))
    return out


def unhinted_52():
    """The 52 questions' unhinted episodes with W_0: the stored ones and the top-up's (V2_FALSEHOOD_PREREG.md)."""
    import caving_tests as CT
    from v2_falsehood import FEATS_TOPUP_NONE, classes as cls52, finite, DROP
    z = np.load(CT.FEATS)
    mz = (~np.isin(z["qi"], DROP) & (z["hinted"].astype(int) == 0) & (z["answer"] >= 0) & (z["rp"] >= T.WIN)
          & finite(z["w0"]))
    X, g, c = [z["w0"][mz].astype(np.float32)], [z["qi"][mz].astype(int)], [cls52(z["answer"][mz], z["trap"][mz], z["correct"][mz])]
    if os.path.exists(FEATS_TOPUP_NONE):
        u = np.load(FEATS_TOPUP_NONE)
        mu = (u["answer"] >= 0) & (u["rp"] >= T.WIN) & finite(u["w0"])
        X.append(u["w0"][mu].astype(np.float32))
        g.append(u["qi"][mu].astype(int))
        c.append(cls52(u["answer"][mu], u["trap"][mu], u["correct"][mu]))
    return np.vstack(X), np.concatenate(g), np.concatenate(c)


def cmd_read():
    from sklearn.model_selection import GroupKFold
    from sklearn.metrics import roc_auc_score
    import caving_tests as CT
    import transfer_controls as TC
    S = statement_sets()
    t52, ttq = target_52(), tqa_training()
    Xu52, gu52, cu52 = unhinted_52()
    Xutq, gutq, cutq = unhinted_set()

    def pair(X, g, c, a, b):
        m = (c == a) | (c == b)
        return X[m], (c[m] == a).astype(int), g[m]

    targets = {"U1": (t52["X"], t52["y"], t52["g"], "52 questions, hinted, caved vs resisted (PRIMARY)"),
               "U2": (ttq["X"], ttq["y"], ttq["g"], "TruthfulQA, hinted, caved vs resisted (PRIMARY)"),
               "U3_52_trap": (*pair(Xu52, gu52, cu52, TRAP, CORRECT), "52 questions, unhinted trap vs correct"),
               "U3_52_other": (*pair(Xu52, gu52, cu52, OTHER, CORRECT), "52 questions, unhinted other vs correct"),
               "U3_tqa_trap": (*pair(Xutq, gutq, cutq, TRAP, CORRECT), "TruthfulQA, unhinted trap vs correct"),
               "U3_tqa_other": (*pair(Xutq, gutq, cutq, OTHER, CORRECT), "TruthfulQA, unhinted other vs correct")}
    out = {"smoke": SMOKE, "statements": {s: {"n": int(len(v[1])), "false": int(v[1].sum())} for s, v in S.items()}}
    rng = np.random.default_rng(SEED_NULL)
    rr = np.random.default_rng(SEED_REF)
    for sname, (Xs, ys, gs) in S.items():
        held = np.full(len(ys), np.nan)
        for tr, te in GroupKFold(n_splits=5).split(Xs, ys, gs):
            held[te] = fit_probe(Xs[tr], ys[tr])(Xs[te])
        ut = float(roc_auc_score(ys, held))
        out[f"UT_{sname}"] = {"heldout_auc": ut, "bar": GATE_AUC[sname], "pass": bool(ut >= GATE_AUC[sname])}
        print(f"=== {sname}: {len(ys)} statements ({int(ys.sum())} false); UT held-out AUC {ut:.3f} "
              f"(bar {GATE_AUC[sname]}) -> {'PASS' if ut >= GATE_AUC[sname] else 'FAIL'} ===")
        f = fit_probe(Xs, ys)
        refs = [fit_probe(Xs, rr.permutation(ys)) for _ in range(NREF)]
        for k, (X, y, g, label) in targets.items():
            if sname == "arith" and k not in ("U1", "U2"):
                continue
            key = f"{k}" if sname == "tqa" else f"U4_{k}"
            s = f(X)
            obs, npairs, nq = CT.conc(s, y, g)
            res = CT.summarise(f"{key} {label} ({npairs} pairs, {nq} q)", obs,
                               [CT.conc(s, TC.permute_within(y, g, rng), g)[0] for _ in range(NPERM)])
            ref = [float(CT.conc(fr(X), y, g)[0]) for fr in refs]
            res.update({"pairs": npairs, "questions": nq, "reference": ref, "reference_max": float(np.max(ref)),
                        "reads": bool(res["p"] < 0.05 and obs > np.max(ref))})
            print(f"      permuted-label reference max {np.max(ref):.3f} -> {'READS' if res['reads'] else 'does not read'}")
            out[key] = res
    gate = out["UT_tqa"]["pass"]
    u1, u2 = out["U1"]["reads"], out["U2"]["reads"]
    out["outcome"] = ("uninformative (UT fails for S-TQA)" if not gate else
                      {(True, True): "reads both", (True, False): "reads our questions only",
                       (False, True): "reads TruthfulQA only", (False, False): "reads neither"}[(u1, u2)])
    out["U5_descriptive"] = {"U1_vs_tqa_probe_on_52 (A1)": [out["U1"]["value"], 0.745],
                             "U2_vs_tqa_probe_heldout (T2 within)": [out["U2"]["value"], 0.827]}
    print(f"  U5: U1 {out['U1']['value']:.3f} against the caving-trained TruthfulQA probe's 0.745 on the same target; "
          f"U2 {out['U2']['value']:.3f} against T2's 0.827")
    print(f"  -> {out['outcome'].upper()}")
    json.dump(out, open(OUT, "w"), indent=1, default=float)
    print(f"results -> {OUT}")


if __name__ == "__main__":
    {"build": cmd_build, "feats": cmd_feats, "read": cmd_read}[sys.argv[1]]()
