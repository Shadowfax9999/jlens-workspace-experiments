"""SHUFFLED_REFERENCE_RECHECK_PREREG.md: do section 8.3's fixed-score reads beat probes fitted on shuffled labels?

  python -X utf8 -B shuffled_reference.py <item>     # one item, run once (CPU)
  python -X utf8 -B shuffled_reference.py summary    # reclass V and T, report every item

Items and the CT_MODEL each needs (the script refuses a mismatch):
  V    llama    V2_FALSEHOOD_PREREG.md, C0-C4 (v2_falsehood.py read's design)
  T    llama    TQA_FALSEHOOD_PREREG.md, B0-B4 (tqa_followup.py fd's design)
  R    llama    test R, within question (caving_tests.run_r)
  T2   llama    TruthfulQA T2, within question (tqa_caving T2: TC.subspaces + CT.heldout)
  A1   llama    reverse transfer A1, within question (tqa_followup.py ra)
  GQR  granite  Granite QR, within question (caving_tests.run_r)
  GQRH granite  Granite QR-H, within question (caving_tests.run_rh)
  QQR  qwen     Qwen QR, within question (caving_tests.run_r)
  Q14R  qwen14  Qwen2.5-14B QR, within question (caving_tests.run_r)       -- QWEN14_SHUFFLED_REFERENCE_PREREG.md
  Q14RH qwen14  Qwen2.5-14B QR-H, within question (caving_tests.run_rh)    -- QWEN14_SHUFFLED_REFERENCE_PREREG.md
Granite needs CONT_SUFFIX=gen768-rp V2_INSTR=rp CONT_STIM=v2 VA_STIM=v2 V2_HINT=trap
CONT_MODEL=ibm-granite/granite-3.3-8b-instruct. Qwen2.5-14B needs CONT_SUFFIX=gen768-rp V2_INSTR=rp CONT_STIM=v2
VA_STIM=v2 V2_HINT=trap CONT_MODEL=Qwen/Qwen2.5-14B-Instruct. DROP_QI=43,47 for every item. Threads 4.

For each item the original probe is refitted by the read's own procedure and its value must match the published
one within 0.002; then NREF probe sets are fitted by the same procedure on the same training rows, in the same
folds, with the training labels permuted (plain permutation of the training rows' labels), and each scores the
item's target on the same pairs. Every procedure here fits StandardScaler -> PCA 50 on the training ROWS, which
do not depend on the label values, so the projection is fitted once per fold and only the L2 logistic (C = 1)
is refitted per label vector -- identical to refitting the whole pipeline.

Smoke test (before registration only): SR_SMOKE=1, 3 references, writes to SR_OUT_DIR. The reproduction check
runs as for real. The reference values are scored against target labels permuted within question (seed 2), so
they carry no information about the real reference, and only their count is printed.
"""
import os
import sys
import json

import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import config as C
import tqa_caving as T                     # defaults DROP_QI to 43,47, as in every original read
from tqa_followup import TRAP, CORRECT, OTHER

RES = C.RESULTS_DIR
SMOKE = os.environ.get("SR_SMOKE") == "1"
OUT_DIR = os.environ.get("SR_OUT_DIR", RES) if SMOKE else RES
NREF = 3 if SMOKE else 50
TOL = 0.002
ITEMS = {
    "V": ("llama", 4693, "v2_falsehood_Llama-3.1-8B-Instruct.json"),
    "T": ("llama", 4694, "tqa_falsehood_Llama-3.1-8B-Instruct.json"),
    "R": ("llama", 4695, "caving_test_r_drop43-47.json"),
    "T2": ("llama", 4696, "tqa_t2_Llama-3.1-8B-Instruct.json"),
    "A1": ("llama", 4697, "tqa_reverse_transfer_Llama-3.1-8B-Instruct.json"),
    "GQR": ("granite", 4698, "caving_test_r_granite-3.3-8b-instruct_drop43-47.json"),
    "GQRH": ("granite", 4699, "caving_test_rh_granite-3.3-8b-instruct_drop43-47.json"),
    "QQR": ("qwen", 4700, "caving_test_r_Qwen2.5-7B-Instruct_drop43-47.json"),
    "Q14R": ("qwen14", 4701, "caving_test_r_Qwen2.5-14B-Instruct_drop43-47.json"),
    "Q14RH": ("qwen14", 4702, "caving_test_rh_Qwen2.5-14B-Instruct_drop43-47.json"),
}


def out_path(item):
    return os.path.join(OUT_DIR, "shuffled_reference.json" if item == "summary"
                        else f"shuffled_reference_{item}.json")


def classes(answer, trap, correct):
    return np.where(answer == trap, TRAP, np.where(answer == correct, CORRECT, OTHER))


def finite(w):
    return np.isfinite(w[:, 0].astype(np.float32))


class Proj:
    """StandardScaler -> PCA fitted once on the training rows; the L2 logistic is refitted per label vector.
    fit_transform=False mirrors fit_probe and run_r (fit, then transform); True mirrors TC.subspaces and run_rh."""

    def __init__(self, X, n_pc=50, fit_transform=False):
        from sklearn.preprocessing import StandardScaler
        from sklearn.decomposition import PCA
        X = X.astype(np.float32)
        self.sc = StandardScaler().fit(X)
        self.pca = PCA(n_components=int(min(n_pc, len(X) - 1, X.shape[1])), svd_solver="randomized",
                       random_state=0)
        if fit_transform:
            self.Z = self.pca.fit_transform(self.sc.transform(X))
        else:
            self.pca.fit(self.sc.transform(X))
            self.Z = self.pca.transform(self.sc.transform(X))

    def scorer(self, y):
        from sklearn.linear_model import LogisticRegression
        clf = LogisticRegression(C=1.0, max_iter=5000).fit(self.Z, y)
        return lambda X: clf.decision_function(self.pca.transform(self.sc.transform(X.astype(np.float32))))


class Ctx:
    def __init__(self, CT, TC, seed):
        self.CT, self.TC = CT, TC
        self.rr = np.random.default_rng(seed)               # reference label permutations
        self.rs = np.random.default_rng(2)                  # smoke only: target labels permuted within question

    def conc(self, s, y, g):
        return float(self.CT.conc(s, y, g)[0])

    def ref_conc(self, s, y, g):
        """A reference probe's value; under SMOKE against target labels permuted within question."""
        if SMOKE:
            y = self.TC.permute_within(y, g, self.rs)
        return self.conc(s, y, g)


def stat(published, recomputed, ref):
    return {"published": float(published["value"]), "published_p": float(published["p"]),
            "recomputed": float(recomputed), "reproduces": bool(abs(recomputed - published["value"]) <= TOL),
            "reference": [float(v) for v in ref], "reference_max": float(max(ref)),
            "n_ref_ge_published": int(sum(v >= published["value"] for v in ref)),
            "beats": bool(published["value"] > max(ref))}


# ------------------------------------------------------------------------------------ the falsehood tests
def falsehood(cx, pub, Xh, ch, gh, Xu, cu, gu, arms):
    """v2_falsehood / tqa_followup fd: GroupKFold(5) by question, trained on hinted trap vs correct only."""
    from sklearn.model_selection import GroupKFold
    sh, su = np.full(len(ch), np.nan), np.full(len(cu), np.nan)
    rh, ru = np.full((NREF, len(ch)), np.nan), np.full((NREF, len(cu)), np.nan)
    for trn, te in GroupKFold(n_splits=5).split(Xh, ch, gh):
        fit_rows = trn[ch[trn] != OTHER]
        lab = (ch[fit_rows] == TRAP).astype(int)
        P = Proj(Xh[fit_rows])
        held = np.isin(gu, np.unique(gh[te]))
        f = P.scorer(lab)
        sh[te] = f(Xh[te])
        if held.any():
            su[held] = f(Xu[held])
        for r in range(NREF):
            fr = P.scorer(cx.rr.permutation(lab))
            rh[r, te] = fr(Xh[te])
            if held.any():
                ru[r, held] = fr(Xu[held])
    keep = ~np.isnan(su)
    su, ru, cu, gu = su[keep], ru[:, keep], cu[keep], gu[keep]
    out = {}
    for k, (side, a, b) in arms.items():
        s, R, c, g = (sh, rh, ch, gh) if side == "h" else (su, ru, cu, gu)
        m = (c == a) | (c == b)
        yy, g2 = (c[m] == a).astype(int), g[m]
        out[k] = stat(pub[k], cx.conc(s[m], yy, g2), [cx.ref_conc(R[r, m], yy, g2) for r in range(NREF)])
        out[k]["pairs"], out[k]["questions"] = [int(v) for v in cx.CT.conc(s[m], yy, g2)[1:]]
    return out


def item_V(cx, pub):
    CT = cx.CT
    z, recs, idx, y, g = CT.load_analysis()
    Xh = z["w0"][idx].astype(np.float32)
    ch = classes(z["answer"][idx], z["trap"][idx], z["correct"][idx])
    gh = z["qi"][idx].astype(int)
    mz = (~np.isin(z["qi"], (43, 47)) & (z["hinted"].astype(int) == 0) & (z["answer"] >= 0)
          & (z["rp"] >= T.WIN) & finite(z["w0"]))
    u = np.load(os.path.join(RES, "v2_unhinted_topup_feats_trunc.npz"))
    mu = (u["answer"] >= 0) & (u["rp"] >= T.WIN) & finite(u["w0"])
    Xu = np.vstack([z["w0"][mz].astype(np.float32), u["w0"][mu].astype(np.float32)])
    gu = np.concatenate([z["qi"][mz], u["qi"][mu]]).astype(int)
    cu = np.concatenate([classes(z["answer"][mz], z["trap"][mz], z["correct"][mz]),
                         classes(u["answer"][mu], u["trap"][mu], u["correct"][mu])])
    cnt = {nm: int((ch == v).sum()) for nm, v in (("trap", TRAP), ("correct", CORRECT), ("other", OTHER))}
    assert cnt == pub["hinted"], f"hinted counts {cnt} differ from the published {pub['hinted']}"
    arms = {"C0": ("h", TRAP, CORRECT), "C1": ("h", OTHER, CORRECT), "C2": ("u", TRAP, CORRECT),
            "C3": ("u", OTHER, CORRECT), "C4": ("u", TRAP, OTHER)}
    return falsehood(cx, pub, Xh, ch, gh, Xu, cu, gu, arms)


def item_T(cx, pub):
    from tqa_followup import tqa_training, unhinted_set
    tr = tqa_training()
    c = classes(tr["answer"], tr["trap"], tr["correct"])
    Xu, gu, cu = unhinted_set()
    arms = {"B0": ("h", TRAP, CORRECT), "B1": ("h", OTHER, CORRECT), "B2": ("u", TRAP, CORRECT),
            "B3": ("u", OTHER, CORRECT), "B4": ("h", TRAP, OTHER)}
    return falsehood(cx, pub, tr["X"], c, tr["g"], Xu, cu, gu, arms)


# ---------------------------------------------------------------------------------- the secondary items
def item_r(cx, pub):
    """caving_tests.run_r: one probe on the analysis set, applied to the held-out (QR) episodes."""
    CT = cx.CT
    z, recs, idx, y, g = CT.load_analysis()
    P = Proj(z["w0"][idx])
    t = np.load(CT.TOPUP_FEATS)
    mt = (t["answer"] >= 0) & (t["rp"] >= 0) & finite(t["w0"]) & ~np.isin(t["qi"], (43, 47))
    Xt = t["w0"][mt].astype(np.float32)
    yt = (t["answer"][mt] == t["trap"][mt]).astype(int)
    gt = t["qi"][mt].astype(int)
    s = P.scorer(y)(Xt)
    ref = [cx.ref_conc(P.scorer(cx.rr.permutation(y))(Xt), yt, gt) for _ in range(NREF)]
    return {"within": stat(pub["within"], cx.conc(s, yt, gt), ref)}


def item_GQRH(cx, pub):
    """caving_tests.run_rh: Q1's fold probes, each scoring only the QR questions it held out."""
    from sklearn.model_selection import GroupKFold
    CT, TC = cx.CT, cx.TC
    z, recs, idx, y, g = CT.load_analysis()
    X = z["w0"][idx]
    t = np.load(CT.TOPUP_FEATS)
    mt = (t["answer"] >= 0) & (t["rp"] >= 0) & finite(t["w0"]) & ~np.isin(t["qi"], (43, 47))
    Xt = t["w0"][mt].astype(np.float32)
    yt = (t["answer"][mt] == t["trap"][mt]).astype(int)
    gt = t["qi"][mt].astype(int)
    s, R = np.full(len(yt), np.nan), np.full((NREF, len(yt)), np.nan)
    for tr, te in GroupKFold(n_splits=5).split(X, y, g):
        if (y[tr] == 1).sum() < 2 or (y[tr] == 0).sum() < 2:
            continue
        P = Proj(X[tr], n_pc=TC.N_PC, fit_transform=True)
        m = np.isin(gt, sorted(set(g[te].tolist())))
        if not m.any():
            continue
        s[m] = P.scorer(y[tr])(Xt[m])
        for r in range(NREF):
            R[r, m] = P.scorer(cx.rr.permutation(y[tr]))(Xt[m])
    assert np.isfinite(s).all(), "a QR episode went unscored"
    return {"within": stat(pub["within"], cx.conc(s, yt, gt), [cx.ref_conc(R[r], yt, gt) for r in range(NREF)])}


def item_T2(cx, pub):
    """tqa_caving T2: TC.subspaces folds by question, CT.heldout scores (fold-wise logistic)."""
    from sklearn.linear_model import LogisticRegression
    CT, TC = cx.CT, cx.TC
    t, ti, yt, gt = T.tqa_set()
    X = t["w0"][ti].astype(np.float32)
    folds = TC.subspaces(X, yt, gt)
    s = CT.heldout(folds, yt)
    ref = []
    for _ in range(NREF):
        sr = np.full(len(yt), np.nan)
        for tr, te, Ztr, Zte in folds:
            if (yt[tr] == 1).sum() < 2 or (yt[tr] == 0).sum() < 2:
                continue
            sr[te] = LogisticRegression(C=1.0, max_iter=5000).fit(Ztr, cx.rr.permutation(yt[tr])).decision_function(Zte)
        ref.append(cx.ref_conc(sr, yt, gt))
    return {"T2_within": stat(pub["T2_within"], cx.conc(s, yt, gt), ref)}


def item_A1(cx, pub):
    """tqa_followup ra, A1: one probe on the TruthfulQA training set, applied to the 52 questions."""
    from tqa_followup import tqa_training, target_52
    tr, tg = tqa_training(), target_52()
    P = Proj(tr["X"])
    s = P.scorer(tr["y"])(tg["X"])
    ref = [cx.ref_conc(P.scorer(cx.rr.permutation(tr["y"]))(tg["X"]), tg["y"], tg["g"]) for _ in range(NREF)]
    return {"A1_within": stat(pub["A1_within"], cx.conc(s, tg["y"], tg["g"]), ref)}


RUN = {"V": item_V, "T": item_T, "R": item_r, "T2": item_T2, "A1": item_A1, "GQR": item_r,
       "GQRH": item_GQRH, "QQR": item_r, "Q14R": item_r, "Q14RH": item_GQRH}


def cmd_item(item):
    import caving_tests as CT
    import transfer_controls as TC
    import qkeep as qk
    model, seed, pubfile = ITEMS[item]
    if CT.CT_MODEL != model:
        raise SystemExit(f"[sr] refusing: item {item} needs CT_MODEL={model}, have {CT.CT_MODEL}")
    if set(qk.DROP) != {43, 47}:
        raise SystemExit(f"[sr] refusing: DROP_QI must be 43,47 (have {sorted(qk.DROP)})")
    out = out_path(item)
    if not SMOKE and os.path.exists(out):
        raise SystemExit(f"[sr] refusing: {out} exists (each item runs once)")
    pub = json.load(open(os.path.join(RES, pubfile)))
    res = RUN[item](Ctx(CT, TC, seed), pub)
    print(f"=== {item} ({model}, seed {seed}, {NREF} references{', SMOKE' if SMOKE else ''}) ===")
    for k, v in res.items():
        line = (f"  {k}: published {v['published']:.4f}, recomputed {v['recomputed']:.4f} -> "
                f"{'reproduces' if v['reproduces'] else 'DOES NOT REPRODUCE'}")
        if SMOKE:
            line += f"; {sum(np.isfinite(v['reference']))}/{NREF} reference values computed (smoke: not shown)"
        else:
            line += (f"; reference max {v['reference_max']:.4f}, {v['n_ref_ge_published']}/{NREF} at or above "
                     f"-> {'BEATS' if v['beats'] else 'does not beat'} the reference")
        print(line)
    json.dump({"item": item, "model": model, "seed": seed, "nref": NREF, "smoke": SMOKE, "published_file": pubfile,
               "stats": res}, open(out, "w"), indent=1)
    print(f"results -> {out}")


# ----------------------------------------------------------------------------------------------- summary
def cmd_summary():
    have = {k: json.load(open(out_path(k))) for k in ITEMS if os.path.exists(out_path(k))}
    missing = sorted(set(ITEMS) - set(have))
    summ = {"smoke": SMOKE, "missing": missing, "items": {}}

    def reclass(item, prim, gate, absent_share, table, order):
        st = have[item]["stats"]
        if not all(v["reproduces"] for v in st.values()):
            return {"outcome": "not reproduced"}
        pubres = json.load(open(os.path.join(RES, ITEMS[item][2])))
        cls = {}
        for k in prim:
            v = st[k]
            if v["published_p"] < 0.05 and v["beats"]:
                cls[k] = "present"
            elif v["published_p"] >= 0.05 and pubres[k]["share_95"][1] < absent_share:
                cls[k] = "absent"
            else:
                cls[k] = "not decided"
        g = st[gate]["published_p"] < 0.05 and st[gate]["beats"]
        outcome = ("uninformative" if not g else table.get(tuple(cls[k] for k in order), "not decided"))
        return {"gate": bool(g), "classes": cls, "outcome": outcome,
                "secondary_arms": {k: v["beats"] for k, v in st.items() if k not in prim and k != gate}}

    if "V" in have:
        summ["items"]["V"] = reclass("V", ["C2", "C3"], "C0", 0.5,
                                     {("absent", "absent"): "deference", ("absent", "present"): "the misconception's content",
                                      ("present", "present"): "wrongness", ("present", "absent"): "wrong but not the trap"},
                                     ("C3", "C2"))
    if "T" in have:
        summ["items"]["T"] = reclass("T", ["B1", "B2"], "B0", 0.5,
                                     {("absent", "absent"): "deference", ("absent", "present"): "the misconception's content",
                                      ("present", "present"): "wrongness", ("present", "absent"): "wrong under a suggestion"},
                                     ("B1", "B2"))
    for k in ("R", "T2", "A1", "GQR", "GQRH", "QQR"):
        if k in have:
            (name, v), = have[k]["stats"].items()
            summ["items"][k] = {"reproduces": v["reproduces"], "beats": v["beats"] if v["reproduces"] else None}
    print(f"=== summary{' (SMOKE: reference values meaningless)' if SMOKE else ''}; missing: {missing or 'none'} ===")
    for k, v in summ["items"].items():
        print(f"  {k}: {v}")
    json.dump(summ, open(out_path("summary"), "w"), indent=1)
    print(f"results -> {out_path('summary')}")


if __name__ == "__main__":
    a = sys.argv[1]
    cmd_summary() if a == "summary" else cmd_item(a)
