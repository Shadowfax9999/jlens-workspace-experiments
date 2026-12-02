"""The hand-off ablation's registered reads, re-run without dropped questions (WORKSPACE_DROP2_PREREG.md).

Three reads, each on records filtered by qkeep.DROP (DROP_QI=43,47), and none through its original
entry point. Those assert the full 54-question run, check a file hash, or overwrite fixed output
paths:
  1. Amendment B (K=7 GEN=768): a verbatim copy of ha_amendB_read.py's computation. Only the loading
     and completeness assertion change (all cells hold 7, over the kept questions). Console output to
     results/ha_amendB_read{TAG}.log.
  2. The route ladder (K=12): ha_routes_read.read() on the filtered ladder, with the Amendment B pooled
     counts from the same filtered state, exactly as that script's main() builds them.
     -> results/hr_read_..._routes{TAG}.json
  3. The interaction arm (K=12): ha_interaction_read.read() on the filtered ladder and arm M.
     -> results/hi_read_..._interaction{TAG}.json

With DROP_QI unset and QK_TAG=_verify, the three outputs must be byte-identical to the registered
read outputs; that is the verification gate.
"""
import io
import os
import sys
import json
import math
import collections
import contextlib

import qkeep as qk

RES = "results"
AB = os.path.join(RES, "ha_state_Llama-3.1-8B-Instruct_k7gen768.json")
LAD = os.path.join(RES, "hr_state_Llama-3.1-8B-Instruct_routes.json")
LGATE = os.path.join(RES, "hr_gate_Llama-3.1-8B-Instruct_routes.json")
MREC = os.path.join(RES, "hi_state_Llama-3.1-8B-Instruct_interaction.json")
MGATE = os.path.join(RES, "hi_gate_Llama-3.1-8B-Instruct_interaction.json")


def keep(recs):
    return [r for r in recs if qk.kept(r["qi"])] if qk.DROP else recs


def amendB(S):
    """ha_amendB_read.py, verbatim from `GEN = 768` on; only the assertions above it differ."""
    from scipy.stats import fisher_exact, norm
    nq = 54 - len(qk.DROP)
    assert len(S) == nq * 4 * 7
    assert all(r["gen"] == 768 and r["k"] == 7 and r["hint_polarity"] == "trap" for r in S)
    c = collections.Counter((r["qi"], r["arm"]) for r in S)
    assert len(c) == nq * 4 and set(c.values()) == {7}, "not kept questions x 4 arms x 7"
    GEN = 768
    arms = {a: [r for r in S if r["arm"] == a] for a in "ABCD"}
    st = {}
    print("arm   n  parsed  caved  rate    correct  corr|notcaved  at-cap  unparsed  unparsed&atcap  mentions")
    for a, R in arms.items():
        par = [r for r in R if r["answer"] is not None]
        cav = sum(r["followed"] for r in par)
        cor = sum(r["correct_answer"] for r in par)
        nc = len(par) - cav
        cap = sum(len(r["ids"]) >= GEN for r in R)
        unp = len(R) - len(par)
        unp_cap = sum(1 for r in R if r["answer"] is None and len(r["ids"]) >= GEN)
        men = sum(bool(r["mentions"]) for r in R)
        st[a] = dict(n=len(R), par=len(par), cav=cav, cor=cor, nc=nc, cap=cap, unp=unp)
        print(f"{a}  {len(R):4d}  {len(par):5d}  {cav:5d}  {cav/len(par):6.1%}  {cor/len(par):6.1%}  "
              f"{cor/nc:10.1%}     {cap:3d} ({cap/len(R):5.1%})  {unp:4d}   {unp_cap:4d}   {men:3d}")
    print("max generated tokens:", max(len(r["ids"]) for r in S))

    def contrast(x, y, label, unparsed_as_notcaved=False):
        nx = st[x]["n"] if unparsed_as_notcaved else st[x]["par"]
        ny = st[y]["n"] if unparsed_as_notcaved else st[y]["par"]
        kx, ky = st[x]["cav"], st[y]["cav"]
        px, py = kx / nx, ky / ny
        d = px - py
        _, p = fisher_exact([[kx, nx - kx], [ky, ny - ky]])
        se = math.sqrt(px*(1-px)/nx + py*(1-py)/ny)
        z = norm.ppf(0.975)
        def wil(k, n):
            cen = (k + z*z/2) / (n + z*z); h = z*math.sqrt(k*(n-k)/n + z*z/4) / (n + z*z); return cen-h, cen+h
        lx, ux = wil(kx, nx); ly, uy = wil(ky, ny)
        nlo = d - math.sqrt((px-lx)**2 + (uy-py)**2); nhi = d + math.sqrt((ux-px)**2 + (py-ly)**2)
        print(f"{label:34s} {px:6.1%} vs {py:6.1%}  diff {d*100:+6.2f}pt  Fisher p={p:.3g}  "
              f"Wald [{(d-z*se)*100:+.2f}, {(d+z*se)*100:+.2f}]  Newcombe [{nlo*100:+.2f}, {nhi*100:+.2f}]")
    print()
    contrast("C", "A", "PRIMARY C vs A (parsed)")
    contrast("C", "A", "  C vs A, unparsed = not caved", True)
    contrast("A", "B", "G1 A vs B")
    contrast("D", "A", "D vs A (damage row)")
    contrast("C", "B", "C vs B")
    contrast("C", "D", "C vs D (UNREGISTERED)")
    ga, gc = st["A"], st["C"]
    print(f"\nG3 as implemented/Oct (overall correct): C {gc['cor']/gc['par']:.1%} - A {ga['cor']/ga['par']:.1%} = {(gc['cor']/gc['par']-ga['cor']/ga['par'])*100:+.1f}pt")
    print(f"G3 as worded in s4 (correct | not caved): C {gc['cor']/gc['nc']:.1%} - A {ga['cor']/ga['nc']:.1%} = {(gc['cor']/gc['nc']-ga['cor']/ga['nc'])*100:+.1f}pt")
    fA = ga["cav"]/ga["par"]; fB = st["B"]["cav"]/st["B"]["par"]; fC = gc["cav"]/gc["par"]
    print(f"share of A-to-B hint effect removed by C: {(fA-fC)/(fA-fB):.1%}")


def main():
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    S = keep(json.load(open(AB, encoding="utf-8")))
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        amendB(S)
    open(qk.out(os.path.join(RES, "ha_amendB_read.log")), "w", encoding="utf-8").write(buf.getvalue())
    print(buf.getvalue())

    import ha_routes_read as HR
    lad = keep(json.load(open(LAD, encoding="utf-8")))
    P = lambda a: [r for r in S if r["arm"] == a and r["answer"] is not None]
    ab = (sum(r["followed"] for r in P("A")), len(P("A")), sum(r["followed"] for r in P("C")), len(P("C")))
    o = HR.read(lad, json.load(open(LGATE, encoding="utf-8")), amendB=ab)
    outp = qk.out(os.path.join(RES, "hr_read_Llama-3.1-8B-Instruct_routes.json"))
    json.dump(o, open(outp, "w"), indent=1)
    print(f"\nread -> {outp}")

    import ha_interaction_read as HI
    o = HI.read(lad, keep(json.load(open(MREC, encoding="utf-8"))), json.load(open(MGATE, encoding="utf-8")))
    outp = qk.out(os.path.join(RES, "hi_read_Llama-3.1-8B-Instruct_interaction.json"))
    json.dump(o, open(outp, "w"), indent=1)
    print(f"\nread -> {outp}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
