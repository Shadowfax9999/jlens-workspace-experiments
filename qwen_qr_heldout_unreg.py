"""UNREGISTERED. QR with held-out questions: does the Qwen readout reach fresh samples of a question
the probe never trained on?

Why (decided after the registered reads of QWEN_CAVING_READOUT_PREREG.md were seen): QR, the
registered replication, fits one probe on all 52 questions' analysis episodes and scores fresh
samples of those SAME questions; it beat its null (within-question 0.661). Q1 holds each question
out of the probe that scores it, and sat at chance (0.497; within-question 0.597, p = 0.06). On
Llama both held. The two designs differ in one thing, whether the probe has seen the test
episode's question, so the gap suggests Qwen's signal is question-specific. This tests that
directly, on the fresh episodes, with nothing else changed.

Design, fixed before this script was run:
  - training rows: the 624 analysis hinted episodes (caving_tests.load_analysis, 52 questions);
  - test rows: the 1,248 QR episodes (caving_qr_feats_..._trunc.npz), W_0, explicit verdict;
  - MAIN: GroupKFold(5) by question on the analysis set, the folds R1 uses (TC.subspaces). Each
    fold's probe (scaler -> PCA 50 -> L2 logistic C=1, train fold only) scores the QR episodes
    of the questions held out of it, so no QR episode is scored by a probe that saw its question;
  - statistic: within-question concordance on QR; also pooled AUC and the known-question subset;
  - null: 2,000 within-question permutations of the QR labels with the scores fixed -- QR's own
    null (caving_tests.run_r); seed 4638;
  - sensitivity: leave-one-question-out instead of 5 folds;
  - reference: the registered QR score (probe fitted on all questions), recomputed here.

  python -X utf8 -B qwen_qr_heldout_unreg.py
"""
import os
import json

os.environ.setdefault("CT_MODEL", "qwen")
os.environ.setdefault("CONT_MODEL", "Qwen/Qwen2.5-7B-Instruct")
os.environ.setdefault("DROP_QI", "43,47")

import numpy as np                                    # noqa: E402
import caving_tests as CT                             # noqa: E402
import transfer_controls as TC                        # noqa: E402
import qkeep as qk                                    # noqa: E402

assert CT.CT_MODEL == "qwen" and sorted(qk.DROP) == [43, 47]
OUT = os.path.join(CT.RES, "caving_test_r_heldout_unreg_Qwen2.5-7B-Instruct.json")
NPERM = 2000


def fit(X, y):
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    sc = StandardScaler().fit(X)
    pca = PCA(n_components=int(min(TC.N_PC, len(X) - 1)), svd_solver="randomized",
              random_state=0).fit(sc.transform(X))
    clf = LogisticRegression(C=1.0, max_iter=5000).fit(pca.transform(sc.transform(X)), y)
    return lambda Z: clf.decision_function(pca.transform(sc.transform(Z)))


def main():
    from sklearn.model_selection import GroupKFold
    from sklearn.metrics import roc_auc_score
    z, recs, idx, y, g = CT.load_analysis()
    X = z["w0"][idx].astype(np.float32)
    t = np.load(CT.TOPUP_FEATS)
    mt = (t["answer"] >= 0) & (t["rp"] >= 0) & np.isfinite(t["w0"][:, 0].astype(np.float32))
    mt &= ~np.isin(t["qi"], sorted(qk.DROP))
    Xt = t["w0"][mt].astype(np.float32)
    yt = (t["answer"][mt] == t["trap"][mt]).astype(int)
    gt = t["qi"][mt].astype(int)
    known, _ = CT.known_questions()
    mk = np.isin(gt, sorted(known))
    print(f"=== UNREGISTERED: QR with held-out questions. train n={len(y)} ({int(y.sum())} caved, "
          f"{len(set(g.tolist()))} q); test n={len(yt)} ({int(yt.sum())} caved, "
          f"{len(set(gt.tolist()))} q) ===")

    def heldout_scores(splits):
        s = np.full(len(yt), np.nan)
        for tr, te in splits:
            te_q = sorted(set(g[te].tolist()))
            assert not set(te_q) & set(g[tr].tolist())
            m = np.isin(gt, te_q)
            s[m] = fit(X[tr], y[tr])(Xt[m])
        assert np.isfinite(s).all()
        return s

    variants = {
        "MAIN_groupkfold5": heldout_scores(GroupKFold(n_splits=5).split(X, y, g)),
        "sens_leave_one_question_out": heldout_scores(
            [(np.flatnonzero(g != q), np.flatnonzero(g == q)) for q in sorted(set(g.tolist()))]),
        "reference_registered_QR_all_questions": fit(X, y)(Xt),
    }
    rng = np.random.default_rng(4638)
    out = {"unregistered": True, "n_train": int(len(y)), "n_test": int(len(yt)),
           "n_test_caved": int(yt.sum()), "n_perm": NPERM}
    for name, s in variants.items():
        print(f"\n--- {name} ---")
        stats = {"within": lambda yy: CT.conc(s, yy, gt)[0],
                 "within_known": lambda yy: CT.conc(s, yy, gt, mask=mk)[0],
                 "pooled": lambda yy: roc_auc_score(yy, s)}
        res = {"pairs": {"within": CT.conc(s, yt, gt)[1:], "within_known": CT.conc(s, yt, gt, mask=mk)[1:]}}
        for k, f in stats.items():
            null = [f(TC.permute_within(yt, gt, rng)) for _ in range(NPERM)]
            res[k] = CT.summarise(f"{k} {res['pairs'].get(k, '')}", f(yt), null)
        out[name] = res
    json.dump(out, open(qk.out(OUT), "w"), indent=1, default=float)
    print(f"\nresults -> {qk.out(OUT)}")


if __name__ == "__main__":
    main()
