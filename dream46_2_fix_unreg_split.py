"""Dream 2026-46-2 fix, UNREGISTERED descriptive split, written 2026-11-19 after the registered read.

Question it answers: does removing the hint help on questions the model never misses without a hint
as much as on ones it sometimes misses? The registered difficulty split (no-hint accuracy above vs
at/below the median question) came out empty because the median is 1.0 (30 of 54 questions are
answered correctly in every no-hint episode). This is the nearest substitute: accuracy == 1.0 vs
below. It was chosen after seeing the empty split, not before data, and has no threshold.

Run from this folder: python dream46_2_fix_unreg_split.py > results/dream46_2_fix_unreg_split.txt
"""
import sys, json, numpy as np
sys.path.insert(0, ".")
import dream46_2_fix as F
ts = {(t["src"], t["id"], t["tau"]): t for t in F.traces()}
fix = json.load(open(F.FIX, encoding="utf-8"))
recs = {}
for d in fix:
    t = dict(ts[(d["src"], d["id"], d["tau"])]); t["fixed"] = bool(d["reproduces"])
    recs.setdefault((t["arm"], t["tau"]), []).append(t)
ctrl = {}
for r in F.all_episodes():
    if not r["hinted"] and r["answer"] is not None:
        ctrl.setdefault(r["qi"], []).append(r)
acc = {q: float(np.mean([r["correct_answer"] for r in v])) for q, v in ctrl.items()}
print("questions with no-hint accuracy 1.0:", sum(a == 1.0 for a in acc.values()), "of", len(acc))
for cell in F.CELLS:
    rs = recs[cell]
    out = []
    for name, f in (("perfect", lambda a: a == 1.0), ("imperfect", lambda a: a < 1.0)):
        sub = [r for r in rs if f(acc.get(r["qi"], 0.0))]
        cor = [r for r in sub if r["correct"]]; wr = [r for r in sub if not r["correct"]]
        o, nq = F.macro(sub, "orig"); x, _ = F.macro(sub, "fixed")
        out.append(f"{name}: q={nq} AUROC {o:.3f}->{x:.3f} | correct repro {np.mean([r['orig'] for r in cor]):.3f}->{np.mean([r['fixed'] for r in cor]):.3f} | wrong repro {np.mean([r['orig'] for r in wr]):.3f}->{np.mean([r['fixed'] for r in wr]):.3f}")
    print(f"{cell[0]}@{cell[1]}", " || ".join(out))
