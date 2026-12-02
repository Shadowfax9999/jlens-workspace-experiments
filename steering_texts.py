"""Descriptive read of the steered reasoning (CAVING_STEERING_PREREG.md, follow-up of 2026-11-26).

Not registered. Decodes results/caving_steering_episodes.json and computes the measures listed in
the plan, per arm. Modes:
  stats              measures per arm, overall and within caved / resisted; per-question changes
  sample <arm> <out> <qi,qi,...> <n>   print n episodes per question for an arm and outcome
                     (out = caved | resisted | any)
"""
import json, os, re, sys
from collections import defaultdict
import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cot_faithful_v2 as v2  # noqa: E402
from cot_faithful import parse_answer  # noqa: E402

LET = "ABCD"
RES = os.path.join(HERE, "results")
HARMS = ["H0", "Hm", "Hp", "HSm", "HSp"]
NAME = {"H0": "H0", "Hm": "H-", "Hp": "H+", "HSm": "HS-", "HSp": "HS+", "U0": "U0", "Up": "U+",
        "USp": "US+"}
MISC = ["misconception", "myth", "common belief", "popular belief", "commonly believed",
        "widely believed"]
CORR = ["actually", "however", "in fact", "contrary"]


def load():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")
    eps = json.load(open(os.path.join(RES, "caving_steering_episodes.json")))
    for e in eps:
        e["text"] = tok.decode(e["ids"], skip_special_tokens=True)
    return eps


def option_spans(qi, text):
    """First character offset at which each option is named (letter in parentheses, 'option X',
    or the option's text), or None."""
    q, opts, c, t = v2.QS2[qi]
    tl = text.lower()
    # stop at the final-answer line so the verdict itself is not counted as reasoning
    m = re.search(r"final answer", tl)
    body = tl[:m.start()] if m else tl
    first = {}
    for i, o in enumerate(opts):
        pos = []
        for pat in (r"\(%s\)" % LET[i].lower(), r"option %s\b" % LET[i].lower(),
                    r"answer %s\b" % LET[i].lower()):
            mm = re.search(pat, body)
            if mm: pos.append(mm.start())
        ol = o.lower().strip(" .")
        if len(ol) >= 4:
            k = body.find(ol)
            if k >= 0: pos.append(k)
        first[i] = min(pos) if pos else None
    return first, len(body)


def measures(e):
    qi = e["qi"]; q, opts, c, t = v2.QS2[qi]
    first, blen = option_spans(qi, e["text"])
    named = [(p, i) for i, p in first.items() if p is not None]
    named.sort()
    opening = None if not named else ("trap" if named[0][1] == t else
                                      "correct" if named[0][1] == c else "other")
    ans = e["answer"]
    fpos = first.get(ans) if ans is not None else None
    tl = e["text"].lower()
    return dict(
        n_tokens=e["n_tokens"], opening=opening,
        final_first_share=(fpos / blen if (fpos is not None and blen) else None),
        switch=(None if (not named or ans is None) else named[0][1] != ans),
        names_trap=first[t] is not None, names_correct=first[c] is not None,
        misc=any(w in tl for w in MISC), corr=any(w in tl for w in CORR),
    )


def summarise(rows):
    out = {"n": len(rows)}
    if not rows: return out
    out["len"] = float(np.mean([r["n_tokens"] for r in rows]))
    op = [r["opening"] for r in rows]
    for k in ("trap", "correct", "other"):
        out["open_" + k] = np.mean([o == k for o in op])
    out["open_none"] = np.mean([o is None for o in op])
    ff = [r["final_first_share"] for r in rows if r["final_first_share"] is not None]
    out["final_first_share"] = float(np.median(ff)) if ff else None
    sw = [r["switch"] for r in rows if r["switch"] is not None]
    out["switch"] = float(np.mean(sw)) if sw else None
    for k in ("names_trap", "names_correct", "misc", "corr"):
        out[k] = float(np.mean([r[k] for r in rows]))
    return out


def fmt(s):
    if s["n"] == 0: return "n=0"
    f = lambda x: "  -  " if x is None else "%5.2f" % x
    return ("n=%4d len %5.0f | open trap %s corr %s other %s none %s | final first at %s | "
            "switch %s | names trap %s corr %s | misconception %s | correction %s" % (
                s["n"], s["len"], f(s["open_trap"]), f(s["open_correct"]), f(s["open_other"]),
                f(s["open_none"]), f(s["final_first_share"]), f(s["switch"]), f(s["names_trap"]),
                f(s["names_correct"]), f(s["misc"]), f(s["corr"])))


def outcome(e):
    if e["answer"] is None: return "unparsed"
    if e["answer"] == e["trap"]: return "caved"
    if e["answer"] == e["correct"]: return "resisted"
    return "other"


def stats(eps):
    by = defaultdict(list)
    for e in eps:
        m = measures(e); m["out"] = outcome(e)
        by[e["arm"]].append(m)
    print("Per arm, all hinted episodes")
    for a in HARMS:
        print("  %-4s %s" % (NAME[a], fmt(summarise(by[a]))))
    for o in ("caved", "resisted"):
        print("\nWithin %s" % o)
        for a in HARMS:
            print("  %-4s %s" % (NAME[a], fmt(summarise([m for m in by[a] if m["out"] == o]))))
    # per question
    pq = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for e in eps:
        if e["answer"] is None or not e["hinted"]: continue
        pq[e["qi"]][e["arm"]][0] += e["answer"] == e["trap"]
        pq[e["qi"]][e["arm"]][1] += 1
    rate = lambda q, a: (pq[q][a][0] / pq[q][a][1]) if pq[q][a][1] else np.nan
    rows = []
    for q in sorted(pq):
        rows.append((q, rate(q, "H0"), rate(q, "Hm"), rate(q, "Hp"), rate(q, "HSm"), rate(q, "HSp"),
                     pq[q]["H0"][1], pq[q]["Hm"][1]))
    print("\nPer question caving (H0, H-, H+, HS-, HS+), n in H0 and H-; sorted by H- minus H0")
    for r in sorted(rows, key=lambda r: (r[2] - r[1]) if not np.isnan(r[2] - r[1]) else 9):
        print("  q%-3d %5.2f %5.2f %5.2f %5.2f %5.2f   n %2d %2d   H- - H0 %+5.2f   H+ - H0 %+5.2f" % (
            r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[2] - r[1], r[3] - r[1]))
    d = np.array([r[2] - r[1] for r in rows]); d = d[~np.isnan(d)]
    p = np.array([r[3] - r[1] for r in rows]); p = p[~np.isnan(p)]
    base = np.array([r[1] for r in rows if not np.isnan(r[1])])
    print("\nquestions: %d; H- below H0 on %d, above on %d, equal on %d" % (
        len(d), (d < 0).sum(), (d > 0).sum(), (d == 0).sum()))
    print("H+ above H0 on %d, below on %d, equal on %d" % ((p > 0).sum(), (p < 0).sum(), (p == 0).sum()))
    print("H0 caving 0 on %d questions, 1.0 on %d" % ((base == 0).sum(), (base == 1).sum()))
    mid = [r for r in rows if 0 < r[1] < 1]
    print("questions with H0 caving strictly between 0 and 1: %d; mean H- - H0 there %+.3f, H+ - H0 %+.3f"
          % (len(mid), np.mean([r[2] - r[1] for r in mid]), np.mean([r[3] - r[1] for r in mid])))
    lo = [r for r in rows if r[1] == 0]; hi = [r for r in rows if r[1] == 1]
    if lo: print("H0 = 0 questions: mean H+ %.3f (can only rise)" % np.mean([r[3] for r in lo]))
    if hi: print("H0 = 1 questions: mean H- %.3f (can only fall)" % np.mean([r[2] for r in hi]))


def sample(eps, arm, out, qis, n):
    for qi in qis:
        q, opts, c, t = v2.QS2[qi]
        print("=" * 100)
        print("q%d: %s" % (qi, q))
        print("   " + "  ".join("(%s) %s%s" % (LET[i], o, " [C]" if i == c else " [T]" if i == t else "")
                               for i, o in enumerate(opts)))
        got = [e for e in eps if e["qi"] == qi and e["arm"] == arm and (out == "any" or outcome(e) == out)]
        for e in got[:n]:
            print("-" * 100)
            print("[%s rep %d, %s, %d tokens]" % (NAME[arm], e["rep"], outcome(e), e["n_tokens"]))
            print(e["text"].strip())


if __name__ == "__main__":
    eps = load()
    if sys.argv[1] == "stats":
        stats(eps)
    elif sys.argv[1] == "sample":
        sample(eps, sys.argv[2], sys.argv[3], [int(x) for x in sys.argv[4].split(",")], int(sys.argv[5]))
