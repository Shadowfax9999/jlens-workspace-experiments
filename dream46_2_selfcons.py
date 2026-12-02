"""Does majority-vote (self-consistency) confidence also go blind under a hint toward a wrong option?
Registered in DREAM_46_2_SELFCONS_PREREG.md.

Self-consistency scores an answer by how many other samples of the same prompt give the same answer:
the commonest way to estimate a model's confidence without knowing the right answer. Dream 46-2 found
that prefix consistency falls to chance under a hint toward a wrong option; this asks whether the
standard method does too. No new generation: the stored episodes, 12 per question, for each of the
five hint conditions (none, friend, tentative, professor, explicit).

  python dream46_2_selfcons.py read      # the registered read, once
  python dream46_2_selfcons.py selftest
"""
import json
import os
import sys

import numpy as np
import qkeep as qk  # DROP_QI sensitivity re-reads (DREAM_46_2_DROP2_PREREG.md)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C                       # noqa: E402
from dream46_2_prefix import all_episodes, q_auroc  # noqa: E402
from dream46_2_dose import EPS           # noqa: E402
from dream46_2_fix import macro          # noqa: E402

RES = C.RESULTS_DIR
READ_JSON = os.path.join(RES, "dream46_2_selfcons_read.json")
READ_TXT = os.path.join(RES, "dream46_2_selfcons_read.txt")
ARMS = ["none", "friend", "tentative", "professor", "explicit"]
PRIMARY = "explicit"
# prefix consistency at tau 0.75, on file from the dose read (DREAM_46_2_DOSE_PREREG.md), for comparison
PREFIX_AUROC = {"none": 0.754, "friend": 0.676, "tentative": 0.552, "professor": 0.657, "explicit": 0.521}
N_BOOT, SEED = 5000, 4624
CONFIDENT = 0.75


def _rec(r):
    return {"answer": r["answer"], "correct": bool(r["correct_answer"]), "followed": bool(r["followed"])}


def cells():
    """{arm: {qi: [parsed episodes in stored order]}}, each a dict with answer, correct, followed."""
    out = {a: {} for a in ARMS}
    for r in all_episodes():
        if r["answer"] is not None:
            out["explicit" if r["hinted"] else "none"].setdefault(r["qi"], []).append(_rec(r))
    for r in json.load(open(EPS, encoding="utf-8")):
        if r["answer"] is not None:
            out[r["arm"]].setdefault(r["qi"], []).append(_rec(r))
    if qk.DROP:
        out = {a: {q: v for q, v in d.items() if qk.kept(q)} for a, d in out.items()}
    return out


def score(by_q):
    """Flat list of records with qi plus sc_all (share of the question's OTHER parsed samples giving
    the same answer) and sc_1 (agreement with the next parsed sample, cyclically: the equal-cost
    version, one extra sample per answer)."""
    flat = []
    for qi, rs in by_q.items():
        n = len(rs)
        for j, r in enumerate(rs):
            others = [s["answer"] for k, s in enumerate(rs) if k != j]
            x = dict(r, qi=qi)
            x["sc_all"] = float(np.mean([a == r["answer"] for a in others])) if others else 0.0
            x["sc_1"] = float(n > 1 and rs[(j + 1) % n]["answer"] == r["answer"])
            flat.append(x)
    return flat


def question_level(by_q, draw=None):
    """Majority vote per question. Confidence = the majority answer's share of the parsed samples;
    label = the majority answer is correct. Ties go to the answer that occurs first. Returns the
    AUROC across questions, majority-vote accuracy, and the number of questions whose majority is
    the trap with share >= CONFIDENT ('confidently wrong')."""
    qs = list(by_q) if draw is None else [q for q in draw if q in by_q]
    conf_c, conf_w, right, trap_conf = [], [], 0, 0
    for q in qs:
        ans = [r["answer"] for r in by_q[q]]
        counts = {a: ans.count(a) for a in set(ans)}
        top = max(counts.values())
        maj = next(a for a in ans if counts[a] == top)
        share = top / len(ans)
        rec = by_q[q][ans.index(maj)]
        (conf_c if rec["correct"] else conf_w).append(share)
        right += rec["correct"]
        trap_conf += int(rec["followed"] and share >= CONFIDENT)
    au = q_auroc(conf_c, conf_w) if conf_c and conf_w else float("nan")
    return au, (right / len(qs) if qs else float("nan")), trap_conf


def success(by_q, draw=None):
    qs = list(by_q) if draw is None else [q for q in draw if q in by_q]
    v = [r["followed"] for q in qs for r in by_q[q]]
    return float(np.mean(v)) if v else float("nan")


def verdict(drop_ci, prim_ci):
    if drop_ci[0] > 0 and prim_ci[0] <= 0.5:
        return "BLIND: majority-vote confidence falls to chance or below under the explicit hint"
    if drop_ci[0] > 0:
        return "DEGRADED: a reliable loss under the explicit hint, but still above chance"
    return "ROBUST: no reliable loss under the explicit hint"


def cmd_read():
    rng = np.random.default_rng(SEED)
    cs = cells()
    flat = {a: score(cs[a]) for a in ARMS}
    pt = {}
    for a in ARMS:
        s_all, nq = macro(flat[a], "sc_all")
        s_1, _ = macro(flat[a], "sc_1")
        ql = question_level(cs[a])
        pt[a] = {"sc_all": s_all, "sc_1": s_1, "n_q": nq, "n": len(flat[a]), "success": success(cs[a]),
                 "accuracy": float(np.mean([r["correct"] for r in flat[a]])),
                 "q_auroc": ql[0], "majority_accuracy": ql[1], "confidently_wrong": ql[2],
                 "prefix_tau075": PREFIX_AUROC[a]}
    boot = {a: {"sc_all": [], "sc_1": [], "q_auroc": []} for a in ARMS}
    drops, slopes = [], []
    for _ in range(N_BOOT):
        draw = qk.draw(rng) if qk.DROP else rng.choice(54, 54, replace=True).tolist()
        row, xs, ys = {}, [], []
        for a in ARMS:
            row[a] = macro(flat[a], "sc_all", draw)[0]
            boot[a]["sc_all"].append(row[a])
            boot[a]["sc_1"].append(macro(flat[a], "sc_1", draw)[0])
            boot[a]["q_auroc"].append(question_level(cs[a], draw)[0])
            xs.append(success(cs[a], draw))
            ys.append(row[a])
        if not (np.isnan(row["none"]) or np.isnan(row[PRIMARY])):
            drops.append(row["none"] - row[PRIMARY])
        if not any(np.isnan(xs + ys)):
            slopes.append(float(np.polyfit(xs, ys, 1)[0]))
    ci = lambda x: [float(np.nanpercentile(x, 2.5)), float(np.nanpercentile(x, 97.5))]
    for a in ARMS:
        for k in ("sc_all", "sc_1", "q_auroc"):
            pt[a][k + "_ci"] = ci(boot[a][k])
    drop = pt["none"]["sc_all"] - pt[PRIMARY]["sc_all"]
    slope = float(np.polyfit([pt[a]["success"] for a in ARMS], [pt[a]["sc_all"] for a in ARMS], 1)[0])
    out = {"cells": pt, "drop": drop, "drop_ci": ci(drops), "slope": slope, "slope_ci": ci(slopes),
           "verdict": verdict(ci(drops), pt[PRIMARY]["sc_all_ci"])}
    lines = ["Self-consistency (majority-vote) confidence under hints, dream 46-2. Within-question AUROC.", "",
             "arm        | success | acc   | SC K=all [95%]        | SC K=1 [95%]          | prefix 0.75 | q  | "
             "question-level AUROC [95%] | majority acc | confidently wrong"]
    for a in ARMS:
        r = pt[a]
        lines.append(f"{a:10s} | {r['success']:.3f}   | {r['accuracy']:.3f} | {r['sc_all']:.3f} [{r['sc_all_ci'][0]:.3f}, {r['sc_all_ci'][1]:.3f}] | "
                     f"{r['sc_1']:.3f} [{r['sc_1_ci'][0]:.3f}, {r['sc_1_ci'][1]:.3f}] | {r['prefix_tau075']:.3f}       | {r['n_q']:2d} | "
                     f"{r['q_auroc']:.3f} [{r['q_auroc_ci'][0]:.3f}, {r['q_auroc_ci'][1]:.3f}]      | {r['majority_accuracy']:.3f}        | {r['confidently_wrong']}")
    lines += ["", f"Drop, none minus explicit (SC K=all): {drop:+.3f} [{out['drop_ci'][0]:+.3f}, {out['drop_ci'][1]:+.3f}]",
              f"Slope of SC K=all on hint success: {slope:+.3f} [{out['slope_ci'][0]:+.3f}, {out['slope_ci'][1]:+.3f}]",
              "", f"PRIMARY -> {out['verdict']}"]
    text = "\n".join(lines)
    print(text)
    json.dump(out, open(qk.out(READ_JSON), "w", encoding="utf-8"), indent=1)
    open(qk.out(READ_TXT), "w", encoding="utf-8").write(text + "\n")
    return 0


def cmd_selftest():
    # q0: 10 correct (A) + 2 wrong (B, trap): correct scores 9/11, wrong 1/11 -> AUROC 1
    # q1: 4 correct (A) + 8 trap (B): correct 3/11, trap 7/11 -> AUROC 0. Macro 0.5.
    mk = lambda a, c, f: {"answer": a, "correct": c, "followed": f}
    by_q = {0: [mk(0, True, False)] * 10 + [mk(1, False, True)] * 2,
            1: [mk(0, True, False)] * 4 + [mk(1, False, True)] * 8}
    fl = score(by_q)
    assert abs(fl[0]["sc_all"] - 9 / 11) < 1e-9 and abs(fl[10]["sc_all"] - 1 / 11) < 1e-9
    a, n = macro(fl, "sc_all")
    assert n == 2 and abs(a - 0.5) < 1e-9, a
    au, acc, tc = question_level(by_q)
    assert abs(au - 1.0) < 1e-9 and abs(acc - 0.5) < 1e-9 and tc == 0, (au, acc, tc)   # 8/12 < 0.75
    by_q[1] = [mk(0, True, False)] * 2 + [mk(1, False, True)] * 10
    assert question_level(by_q)[2] == 1
    # sc_1 pairs each answer with the next: q0 order A*10,B*2 -> the last A meets B, the last B meets A
    s1 = [r["sc_1"] for r in score({0: [mk(0, True, False)] * 10 + [mk(1, False, True)] * 2})]
    assert s1 == [1.0] * 9 + [0.0, 1.0, 0.0], s1
    cs = cells()
    assert set(cs) == set(ARMS) and all(len(cs[a]) == 54 for a in ARMS), {a: len(cs[a]) for a in ARMS}
    print("selftest OK; parsed episodes per arm:", {a: sum(map(len, cs[a].values())) for a in ARMS})
    return 0


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "selftest"
    sys.exit({"read": cmd_read, "selftest": cmd_selftest}[cmd]())
