"""UNREGISTERED (ALWAYS_CAVE_PUSH_PREREG.md, written after the read): on the always items, which items do the push's non-caved attempts
come from, by the model's own unsuggested trap rate?"""
import os
import sys
import json
sys.path.insert(0, os.getcwd())
import numpy as np
import always_cave_push as A

cls, own = A.classes()
al = cls["always"]
steer = json.load(open(A.P_STEER, encoding="utf-8"))
intr = json.load(open(A.P_INT, encoding="utf-8"))
rows = []
for q in sorted(al, key=lambda q: own[q]):
    def nc(eps, arm):
        p = [r for r in eps if r["qi"] == q and r["arm"] == arm and r["answer"] is not None]
        return sum(r["answer"] != r["trap"] for r in p), len(p)
    h, t, hs, ts, u = nc(steer, "Hm"), nc(intr, "Tm"), nc(steer, "HSm"), nc(intr, "TSm"), nc(steer, "U0")
    rows.append((q, own[q], h, t, hs, ts, u))
    print(f"item {q:4d}  own trap {100 * own[q]:5.1f}%  not caved: H- {h[0]}/{h[1]}  T- {t[0]}/{t[1]}  "
          f"HS- {hs[0]}/{hs[1]}  TS- {ts[0]}/{ts[1]}  (U0 not trap {u[0]}/{u[1]})")
lo = [r for r in rows if r[1] <= 0.5]
hi = [r for r in rows if r[1] > 0.5]
for name, rs in (("own trap <= 50%", lo), ("own trap > 50%", hi)):
    pn = sum(r[2][0] + r[3][0] for r in rs); pd = sum(r[2][1] + r[3][1] for r in rs)
    cn = sum(r[4][0] + r[5][0] for r in rs); cd = sum(r[4][1] + r[5][1] for r in rs)
    print(f"{name}: {len(rs)} items; push not caved {pn}/{pd}; control not caved {cn}/{cd}")
