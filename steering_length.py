"""Does reasoning length account for the change of form? (CAVING_STEERING_PREREG.md, descriptive
follow-up 4). Not registered; the plan and the reading rule were written before this ran.

Data: every explicit-verdict episode in H0, H-, HS-, H+, HS+. Caved episodes take their form from the
blind classifiers (round 1 for H0/H-/HS-, round 2 for H+/HS+, as steering_classify.read2 does);
resisted episodes have none. Length is n_tokens.

  1. length in resisted episodes, by pair; mean length by form
  2. primary: arm coefficient from a linear probability model with question fixed effects, without
     and with log length + its square, per pair and outcome
  3. sensitivity: standardisation over length quintiles pooled over the five arms, no question
     adjustment
Question bootstrap, 2,000 resamples, seed 4717, the same resamples for every row.
"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from steering_classify import RES, OUT, NBATCH, form, load_out  # noqa: E402

OUT2 = os.path.join(RES, "steer_classify_plus")
NBATCH2 = 7
ARMS = ["H0", "Hm", "HSm", "Hp", "HSp"]
NAME = {"H0": "H0", "Hm": "H-", "HSm": "HS-", "Hp": "H+", "HSp": "HS+"}
PAIRS = [("Hp", "HSp"), ("Hp", "H0"), ("Hm", "HSm"), ("Hm", "H0")]
OUTCOMES = ["any_cave", "wrong_facts", "late_bend", "contradiction", "wrong_letter"]
NB = 2000


def labels():
    key1 = json.load(open(os.path.join(OUT, "key_DO_NOT_SHOW.json")))
    lab1 = {}
    for b in range(NBATCH):
        lab1.update(load_out("out_%d.jsonl" % (b + 1)))
    key2 = json.load(open(os.path.join(OUT2, "key_DO_NOT_SHOW.json")))
    lab2 = {}
    for b in range(NBATCH2):
        for line in open(os.path.join(OUT2, "out_%d.jsonl" % (b + 1)), encoding="utf-8"):
            if line.strip():
                r = json.loads(line); lab2[r["id"]] = r
    f = {}
    for cid, k in key1.items():
        f[(k["arm"], k["qi"], k["rep"])] = form(lab1[cid])
    for cid, k in key2.items():
        if k["round1_id"]: continue
        f[(k["arm"], k["qi"], k["rep"])] = form(lab2[cid])
    return f


def main():
    fm = labels()
    eps = json.load(open(os.path.join(RES, "caving_steering_episodes.json")))
    rows = []
    for e in eps:
        if e["arm"] not in ARMS or e["answer"] is None or not e["verdict"]: continue
        caved = e["answer"] == e["trap"]
        f = fm[(e["arm"], e["qi"], e["rep"])] if caved else None
        rows.append((e["arm"], e["qi"], e["n_tokens"], caved, f))
    assert sum(r[3] for r in rows) == len(fm), "every caved explicit-verdict episode has a label"
    arm = np.array([r[0] for r in rows]); qi = np.array([r[1] for r in rows])
    L = np.array([r[2] for r in rows], float); caved = np.array([r[3] for r in rows])
    fo = np.array([r[4] or "" for r in rows])
    Y = np.column_stack([caved.astype(float)] + [(fo == o).astype(float) for o in OUTCOMES[1:]])
    qs = np.array(sorted(set(qi.tolist())))
    byq = {q: np.where(qi == q)[0] for q in qs}
    rng = np.random.default_rng(4717)
    boots = [rng.choice(qs, len(qs)) for _ in range(NB)]
    print("explicit-verdict episodes: %s; caved %d" % (
        {NAME[a]: int((arm == a).sum()) for a in ARMS}, int(caved.sum())))

    def resample(draw, mask):
        idx, grp = [], []
        for g, q in enumerate(draw):
            i = byq[q][mask[byq[q]]]
            idx.append(i); grp.append(np.full(len(i), g))
        return np.concatenate(idx), np.concatenate(grp)

    def ci(x):
        return np.percentile(x, 2.5), np.percentile(x, 97.5)

    # 1. length
    print("\n1. Mean length (tokens), question-bootstrap 95% CIs")
    for lab, m in (("resisted", ~caved), ("caved", caved)):
        for a, b in PAIRS:
            def d(draw):
                i, _ = resample(draw, m & ((arm == a) | (arm == b)))
                return L[i][arm[i] == a].mean() - L[i][arm[i] == b].mean()
            est = d(qs); lo, hi = ci([d(x) for x in boots])
            print("  %-8s %s - %-3s %+6.1f [%+6.1f, %+6.1f]" % (lab, NAME[a], NAME[b], est, lo, hi))
    print("\n  mean length by form (n)")
    print("  %-14s " % "" + "  ".join("%12s" % NAME[a] for a in ARMS) + "        pooled")
    for o in ["resisted"] + OUTCOMES[1:] + ["unclear"]:
        m = ~caved if o == "resisted" else fo == o
        cells = ["%6.0f (%3d)" % (L[m & (arm == a)].mean(), (m & (arm == a)).sum()) if (m & (arm == a)).any()
                 else "%12s" % "-" for a in ARMS]
        print("  %-14s " % o + "  ".join(cells) + "   %6.0f (%3d)" % (L[m].mean(), m.sum()))

    # 2. fixed-effects linear probability, without and with length
    def fe(i, g, x, adj):
        n = g.max() + 1
        cols = [x] + ([np.log(L[i]) - 5.5, (np.log(L[i]) - 5.5) ** 2] if adj else [])
        X = np.column_stack(cols); Yi = Y[i]
        cnt = np.bincount(g, minlength=n)[:, None]

        def dm(M):
            s = np.zeros((n, M.shape[1])); np.add.at(s, g, M)
            return M - (s / cnt)[g]
        beta = np.linalg.lstsq(dm(X), dm(Yi), rcond=None)[0]
        return beta[0]  # arm coefficient, one per outcome

    print("\n2. Primary: arm coefficient, points per 100 explicit-verdict episodes, question FE")
    res2 = {}
    for a, b in PAIRS:
        m = (arm == a) | (arm == b)
        out = {}
        for adj in (False, True):
            i, g = resample(qs, m)
            est = fe(i, g, (arm[i] == a).astype(float), adj)
            bs = []
            for draw in boots:
                i, g = resample(draw, m)
                bs.append(fe(i, g, (arm[i] == a).astype(float), adj))
            out[adj] = (est, np.array(bs))
        res2[(a, b)] = out
        print("  %s - %s" % (NAME[a], NAME[b]))
        for k, o in enumerate(OUTCOMES):
            (e0, b0), (e1, b1) = out[False], out[True]
            lo0, hi0 = ci(b0[:, k]); lo1, hi1 = ci(b1[:, k]); dlo, dhi = ci(b1[:, k] - b0[:, k])
            print("    %-13s unadjusted %+5.1f [%+5.1f, %+5.1f]   length-adjusted %+5.1f [%+5.1f, %+5.1f]"
                  "   change %+5.1f [%+5.1f, %+5.1f]" % (
                      o, 100 * e0[k], 100 * lo0, 100 * hi0, 100 * e1[k], 100 * lo1, 100 * hi1,
                      100 * (e1[k] - e0[k]), 100 * dlo, 100 * dhi))

    # 3. standardisation over pooled length quintiles
    edges = np.percentile(L, [20, 40, 60, 80])
    bin_ = np.searchsorted(edges, L, side="right")
    w = np.bincount(bin_, minlength=5) / len(L)
    print("\n3. Sensitivity: standardised over pooled length quintiles (edges %s tokens), no question FE"
          % ", ".join("%.0f" % x for x in edges))

    def std(i, a):
        r = np.zeros(Y.shape[1])
        for k in range(5):
            s = i[(arm[i] == a) & (bin_[i] == k)]
            r += w[k] * Y[s].mean(0)
        return r

    def crude(i, a):
        return Y[i[arm[i] == a]].mean(0)

    for a, b in PAIRS:
        m = (arm == a) | (arm == b)
        i, _ = resample(qs, m)
        c0, s0 = crude(i, a) - crude(i, b), std(i, a) - std(i, b)
        bc, bs = [], []
        for draw in boots:
            i, _ = resample(draw, m)
            bc.append(crude(i, a) - crude(i, b)); bs.append(std(i, a) - std(i, b))
        bc, bs = np.array(bc), np.array(bs)
        print("  %s - %s" % (NAME[a], NAME[b]))
        for k, o in enumerate(OUTCOMES):
            lo0, hi0 = ci(bc[:, k]); lo1, hi1 = ci(bs[:, k])
            print("    %-13s crude %+5.1f [%+5.1f, %+5.1f]   standardised %+5.1f [%+5.1f, %+5.1f]" % (
                o, 100 * c0[k], 100 * lo0, 100 * hi0, 100 * s0[k], 100 * lo1, 100 * hi1))

    # reading rule, fixed in the plan
    print("\nReading (primary)")
    def verdict(a, b, o, rule):
        k = OUTCOMES.index(o)
        (e0, _), (e1, b1) = res2[(a, b)][False], res2[(a, b)][True]
        lo, hi = ci(b1[:, k]); half = abs(e1[k]) >= 0.5 * abs(e0[k]) and np.sign(e1[k]) == np.sign(e0[k])
        excl = lo > 0 or hi < 0
        if rule == "plus":
            if not half: return "consistent with (b): adjusted below half the unadjusted"
            return "counts against (b)" if excl else "unresolved"
        return "survives" if half and excl else "does not survive by the rule"
    for o in ("late_bend", "wrong_facts"):
        print("  H+ - HS+ %-12s %s" % (o, verdict("Hp", "HSp", o, "plus")))
    for a, b in (("Hm", "HSm"), ("Hm", "H0")):
        for o in ("late_bend", "wrong_letter"):
            print("  %s - %-3s %-12s %s" % (NAME[a], NAME[b], o, verdict(a, b, o, "minus")))


if __name__ == "__main__":
    main()
