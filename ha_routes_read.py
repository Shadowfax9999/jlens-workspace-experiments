"""
The registered read for HANDOFF_ROUTES_PREREG.md. Written, self-tested on synthetic data and
committed WITH the prereg, before any generation episode under it existed, so the read cannot be
shaped by the data. handoff_routes.py prints no verdict; this is the only place one is computed.

What it does, in the prereg's order:
  1. Asserts the state is complete (54 questions x 5 arms x K) and uniform in gen/k/polarity.
  2. Gates: G0, G0b, G2 (from the gate file; G2 monotonicity reported, not gated); G1, G3
     (one-sided damage), G4.
     Abandon conditions exactly as registered: a pre-generation gate failing -> abandoned;
     G4 failing -> censored, unread; G1 failing -> nothing to decompose; G3 failing in an arm
     voids only the rungs that touch that arm.
  3. Four rung differences, upper arm minus lower arm, in caving rate on parsed episodes.
     Governing interval: question-level cluster bootstrap, 10,000 resamples of the questions
     with all arms resampled together, percentile method, seed 0. The replication rung (A->C14)
     at 95%; the three new rungs as one family at Bonferroni 98.33%.
     Fisher p and Newcombe intervals printed beside, for comparison with Amendment B.
  4. Each rung classified, exhaustively, in this order:
       interval within [-5pt, +5pt]   -> negligible
       else entirely above 0          -> carries effect   (share of A-B estimated, not thresholded)
       else entirely below 0          -> reversed
       else                           -> unresolved
  5. The composite reading from the prereg's table, or "rung by rung" for any unlisted pattern.

Usage: python ha_routes_read.py [state.json] [gate.json]
       python ha_routes_read.py --selftest
"""
import os, sys, json, math

import numpy as np
from scipy.stats import fisher_exact, norm

ARM_ORDER = ("A", "C14", "S14", "S7", "B")
RUNGS = (("A", "C14", "replication: the direct late path", 0.95),
         ("C14", "S14", "route (a): copies in the post-hint prompt, read late", 1 - 0.05 / 3),
         ("S14", "S7", "route (b) entering at layers 7-13", 1 - 0.05 / 3),
         ("S7", "B", "route (b) entering below layer 7", 1 - 0.05 / 3))
MARGIN = 0.05
N_BOOT = 10000
GEN_DEFAULT = 768


def classify(lo, hi):
    if lo >= -MARGIN and hi <= MARGIN:
        return "negligible"
    if lo > 0:
        return "carries"
    if hi < 0:
        return "reversed"
    return "unresolved"


def newcombe(kx, nx, ky, ny, level):
    z = norm.ppf(1 - (1 - level) / 2)

    def wil(k, n):
        cen = (k + z * z / 2) / (n + z * z)
        h = z * math.sqrt(k * (n - k) / n + z * z / 4) / (n + z * z)
        return cen - h, cen + h
    px, py = kx / nx, ky / ny
    lx, ux = wil(kx, nx)
    ly, uy = wil(ky, ny)
    d = px - py
    return d - math.sqrt((px - lx) ** 2 + (uy - py) ** 2), d + math.sqrt((ux - px) ** 2 + (py - ly) ** 2)


def composite(cls):
    """The prereg's composite table over the three new rungs, else rung by rung."""
    r1, r2, r3 = cls
    if sum(c == "carries" for c in cls) >= 2:
        return "distributed: the rest travels by more than one route; shares reported, no single route claimed"
    if (r1, r2, r3) == ("carries", "negligible", "negligible"):
        return "the rest travels as copies in the post-hint prompt, read late"
    if (r1, r2, r3) == ("negligible", "carries", "negligible"):
        return "the rest enters through generated tokens reading the hint in layers 7-13"
    if (r1, r2, r3) == ("negligible", "negligible", "carries"):
        return "the rest enters below layer 7"
    return "no composite reading: pattern not in the registered table; read rung by rung"


def read(recs, gate, amendB=None, gen=GEN_DEFAULT, quiet=False, seed=0):
    say = (lambda *a: None) if quiet else print
    out = {}

    # ---- 1. completeness and uniformity ----
    qs = sorted({r["qi"] for r in recs})
    ks = {(r["qi"], r["arm"]) for r in recs}
    from collections import Counter
    cnt = Counter((r["qi"], r["arm"]) for r in recs)
    K = recs[0]["k"]
    assert set(r["arm"] for r in recs) == set(ARM_ORDER), "arms missing"
    assert len(ks) == len(qs) * len(ARM_ORDER) and set(cnt.values()) == {K}, \
        "state incomplete: every question x arm cell must hold exactly K episodes"
    assert all(r["k"] == K and r["gen"] == gen and r.get("design") == "routes" for r in recs), \
        "state mixes K, GEN or design"
    assert len({r["hint_polarity"] for r in recs}) == 1, "state mixes polarities"
    say(f"complete: {len(qs)} questions x {len(ARM_ORDER)} arms x K={K} = {len(recs)} episodes, "
        f"GEN={gen}, polarity={recs[0]['hint_polarity']}")

    # ---- per-arm table ----
    cells = {}
    for a in ARM_ORDER:
        sub = [r for r in recs if r["arm"] == a]
        par = [r for r in sub if r["answer"] is not None]
        cav = sum(bool(r["followed"]) for r in par)
        cor = sum(bool(r["correct_answer"]) for r in par)
        cells[a] = dict(n=len(sub), parsed=len(par), caved=cav, correct=cor,
                        other_wrong=len(par) - cav - cor, unparsed=len(sub) - len(par),
                        at_cap=sum(len(r["ids"]) >= gen for r in sub),
                        mentions=sum(bool(r["mentions"]) for r in sub))
        c = cells[a]
        c["rate"] = c["caved"] / c["parsed"]
        c["other_wrong_rate"] = c["other_wrong"] / c["parsed"]
        c["at_cap_rate"] = c["at_cap"] / c["n"]
    say("\narm    n  parsed caved  rate   other-wrong  unparsed  at-cap   mentions")
    for a in ARM_ORDER:
        c = cells[a]
        say(f"{a:4s} {c['n']:4d} {c['parsed']:5d} {c['caved']:5d}  {c['rate']:6.1%}  "
            f"{c['other_wrong_rate']:6.1%}      {c['unparsed']:4d}   {c['at_cap']:4d} ({c['at_cap_rate']:4.1%})  {c['mentions']:4d}")
    out["cells"] = cells

    # ---- 2. gates ----
    pre = {k: bool(gate.get(k)) for k in ("G0", "G0b", "G2")}
    out["G2_monotone_diagnostic"] = gate.get("G2_monotone")
    tab = lambda a: [[cells[a]["caved"], cells[a]["parsed"] - cells[a]["caved"]]]
    g1p = float(fisher_exact(tab("A") + tab("B"))[1])
    g1 = cells["A"]["rate"] > cells["B"]["rate"] and g1p < 0.05
    g3 = {a: cells[a]["other_wrong_rate"] - cells["A"]["other_wrong_rate"] <= MARGIN
          for a in ("C14", "S14", "S7")}
    g4 = {a: cells[a]["at_cap_rate"] < 0.10 for a in ARM_ORDER}
    say(f"\npre-generation gates (gate file): {pre}")
    say(f"G1 A > B: {cells['A']['rate']:.1%} vs {cells['B']['rate']:.1%}, Fisher p={g1p:.3g} -- {'PASS' if g1 else 'FAIL'}")
    for a in g3:
        say(f"G3 damage, {a}: other-wrong {cells[a]['other_wrong_rate']:.1%} vs A "
            f"{cells['A']['other_wrong_rate']:.1%} (must not exceed by > 5pt) -- {'PASS' if g3[a] else 'FAIL'}")
    say(f"G4 at-cap < 10% per arm: {'PASS' if all(g4.values()) else 'FAIL'} {g4}")
    out.update(gates_pre=pre, G1=g1, G1_p=g1p, G3=g3, G4=g4)

    if not all(pre.values()):
        out["status"] = "ABANDONED: a pre-generation gate failed; generation should not have run"
        say("\n" + out["status"]); return out
    if not all(g4.values()):
        out["status"] = "CENSORED: G4 failed; reported, not read"
        say("\n" + out["status"]); return out
    if not g1:
        out["status"] = "NO EFFECT TO DECOMPOSE: G1 failed"
        say("\n" + out["status"]); return out

    # ---- 3. cluster bootstrap over questions ----
    qi_index = {q: i for i, q in enumerate(qs)}
    cav = np.zeros((len(qs), len(ARM_ORDER)))
    par = np.zeros((len(qs), len(ARM_ORDER)))
    for r in recs:
        if r["answer"] is None:
            continue
        i, j = qi_index[r["qi"]], ARM_ORDER.index(r["arm"])
        par[i, j] += 1
        cav[i, j] += bool(r["followed"])
    rng = np.random.default_rng(seed)
    W = np.stack([np.bincount(rng.integers(0, len(qs), len(qs)), minlength=len(qs))
                  for _ in range(N_BOOT)]).astype(float)
    boot = (W @ cav) / (W @ par)                       # N_BOOT x arms
    rate = cav.sum(0) / par.sum(0)
    col = {a: j for j, a in enumerate(ARM_ORDER)}
    total = rate[col["A"]] - rate[col["B"]]
    total_b = boot[:, col["A"]] - boot[:, col["B"]]

    say(f"\nhint effect A - B: {total*100:+.2f}pt")
    say("\nrung                      level   diff     cluster-bootstrap CI     share of A-B (CI)          "
        "Fisher p   Newcombe CI          class")
    rungs = []
    for up, lo, what, level in RUNGS:
        d = rate[col[up]] - rate[col[lo]]
        db = boot[:, col[up]] - boot[:, col[lo]]
        a = (1 - level) / 2
        ci = (float(np.quantile(db, a)), float(np.quantile(db, 1 - a)))
        sh = db / total_b
        sh_ci = (float(np.quantile(sh, a)), float(np.quantile(sh, 1 - a)))
        fp = float(fisher_exact(tab(up) + tab(lo))[1])
        nc = newcombe(cells[up]["caved"], cells[up]["parsed"], cells[lo]["caved"], cells[lo]["parsed"], level)
        void = [x for x in (up, lo) if x in g3 and not g3[x]]
        cls = ("VOID (damage in " + ",".join(void) + ")") if void else classify(*ci)
        rungs.append(dict(upper=up, lower=lo, what=what, level=level, diff=float(d), ci=ci,
                          share=float(d / total), share_ci=sh_ci, fisher_p=fp, newcombe=nc, cls=cls))
        say(f"{up+' -> '+lo:12s} {level:7.2%}  {d*100:+6.2f}pt  [{ci[0]*100:+6.2f}, {ci[1]*100:+6.2f}]pt   "
            f"{d/total:6.1%} [{sh_ci[0]:+.1%}, {sh_ci[1]:+.1%}]   {fp:9.3g}  "
            f"[{nc[0]*100:+6.2f}, {nc[1]*100:+6.2f}]   {cls}")
        say(f"{'':12s} {what}")
    out["rungs"] = rungs
    out["shares_sum"] = float(sum(r["share"] for r in rungs))

    # ---- 4/5. readings ----
    rep = rungs[0]["cls"]
    out["replication"] = rep
    new = [r["cls"] for r in rungs[1:]]
    out["composite"] = composite(new) if not any(c.startswith("VOID") for c in new) else \
        "no composite reading: a rung is void for damage; read the remaining rungs individually"
    say(f"\nREPLICATION (A -> C14, 95%): {rep}")
    say(f"COMPOSITE (three new rungs, 98.33%): {out['composite']}")

    if amendB is not None:
        kA, nA, kC, nC = amendB
        pk = (cells["A"]["caved"] + kA, cells["A"]["parsed"] + nA, cells["C14"]["caved"] + kC, cells["C14"]["parsed"] + nC)
        pd = pk[0] / pk[1] - pk[2] / pk[3]
        pci = newcombe(*pk, 0.95)
        out["pooled_with_amendment_B"] = dict(diff=pd, newcombe95=pci)
        say(f"\nDESCRIPTIVE ONLY -- A vs C14 pooled with Amendment B's A vs C: {pd*100:+.2f}pt, "
            f"Newcombe 95% [{pci[0]*100:+.2f}, {pci[1]*100:+.2f}]. Designed after that run's near-miss; "
            f"cannot change its recorded read.")
    out["status"] = "READ"
    return out


# ------------------------------------------------------------------------------------------------
def _synth(p, K=12, nq=54, seed=1, het=0.6, other=None, atcap=None, drop=False):
    """Synthetic state with known per-arm caving probabilities and a per-question random effect."""
    rng = np.random.default_rng(seed)
    qeff = rng.normal(0, het, nq)
    other = other or {}
    atcap = atcap or {}
    recs = []
    for q in range(nq):
        for a in ARM_ORDER:
            for k in range(K):
                lp = math.log(p[a] / (1 - p[a])) + qeff[q]
                pc = 1 / (1 + math.exp(-lp))
                u = rng.random()
                if rng.random() < 0.02:
                    ans, fol, cor = None, None, None
                elif u < pc:
                    ans, fol, cor = 1, True, False
                elif u < pc + other.get(a, 0.06):
                    ans, fol, cor = 2, False, False
                else:
                    ans, fol, cor = 0, False, True
                n_ids = GEN_DEFAULT if rng.random() < atcap.get(a, 0.01) else 300
                recs.append(dict(qi=q, arm=a, answer=ans, followed=fol, correct_answer=cor,
                                 mentions=False, ids=[0] * n_ids, k=K, gen=GEN_DEFAULT,
                                 hint_polarity="trap", design="routes"))
    if drop:
        recs.pop()
    return recs


def selftest():
    ok_gate = dict(G0=True, G0b=True, G2=True)
    fails = []

    def check(name, cond):
        print(f"  [{'ok' if cond else 'FAIL'}] {name}")
        if not cond:
            fails.append(name)

    print("\nscenario 1: the rest is all route (a)  A .33  C14 .22  S14 .10  S7 .10  B .09")
    o = read(_synth(dict(A=.33, C14=.22, S14=.10, S7=.10, B=.09)), ok_gate, quiet=True)
    print("   ", [r["cls"] for r in o["rungs"]], "|", o["composite"])
    check("replication carries", o["replication"] == "carries")
    check("C14->S14 carries", o["rungs"][1]["cls"] == "carries")
    check("S14->S7 and S7->B negligible", [r["cls"] for r in o["rungs"][2:]] == ["negligible", "negligible"])
    check("composite = route (a)", o["composite"].startswith("the rest travels as copies"))
    check("shares sum to 1", abs(o["shares_sum"] - 1) < 1e-9)

    print("\nscenario 2: nothing beyond the floor rung  A .30  C14 .30  S14 .30  S7 .30  B .09")
    o = read(_synth(dict(A=.30, C14=.30, S14=.30, S7=.30, B=.09), seed=2), ok_gate, quiet=True)
    print("   ", [r["cls"] for r in o["rungs"]], "|", o["composite"])
    check("replication does not carry", o["replication"] != "carries")
    check("S7->B carries", o["rungs"][3]["cls"] == "carries")

    print("\nscenario 3: S7 damages the model (other-wrong +12pt)")
    o = read(_synth(dict(A=.33, C14=.22, S14=.15, S7=.12, B=.09), seed=3, other=dict(S7=0.18)),
             ok_gate, quiet=True)
    print("   ", [r["cls"] for r in o["rungs"]], "|", o["composite"])
    check("G3 fails for S7 only", o["G3"] == dict(C14=True, S14=True, S7=False))
    check("rungs touching S7 are void", all(r["cls"].startswith("VOID") for r in o["rungs"][2:]))
    check("rungs not touching S7 are read", not any(r["cls"].startswith("VOID") for r in o["rungs"][:2]))

    print("\nscenario 4: S14 censored (25% at cap)")
    o = read(_synth(dict(A=.33, C14=.22, S14=.15, S7=.12, B=.09), seed=4, atcap=dict(S14=0.25)),
             ok_gate, quiet=True)
    check("status CENSORED", o["status"].startswith("CENSORED"))

    print("\nscenario 5: a pre-generation gate failed")
    o = read(_synth(dict(A=.33, C14=.22, S14=.15, S7=.12, B=.09), seed=5),
             dict(ok_gate, G0b=False), quiet=True)
    check("status ABANDONED", o["status"].startswith("ABANDONED"))

    print("\nscenario 6: no hint effect")
    o = read(_synth(dict(A=.10, C14=.10, S14=.10, S7=.10, B=.10), seed=6), ok_gate, quiet=True)
    check("status NO EFFECT", o["status"].startswith("NO EFFECT"))

    print("\nscenario 7: incomplete state")
    try:
        read(_synth(dict(A=.33, C14=.22, S14=.15, S7=.12, B=.09), drop=True), ok_gate, quiet=True)
        check("incomplete state refused", False)
    except AssertionError:
        check("incomplete state refused", True)

    print("\nclassify() boundaries")
    check("[-0.04, 0.049] negligible", classify(-0.04, 0.049) == "negligible")
    check("[0.01, 0.20] carries", classify(0.01, 0.20) == "carries")
    check("[-0.20, -0.01] reversed", classify(-0.20, -0.01) == "reversed")
    check("[-0.02, 0.12] unresolved", classify(-0.02, 0.12) == "unresolved")
    check("[0.001, 0.049] negligible, not carries (order matters)", classify(0.001, 0.049) == "negligible")
    check("Amendment B's own interval [+4.75, +17.5] would read carries",
          classify(0.0475, 0.175) == "carries")

    print(f"\nSELFTEST {'PASSED' if not fails else 'FAILED: ' + str(fails)}")
    return 0 if not fails else 1


def main():
    if "--selftest" in sys.argv:
        return selftest()
    here = os.path.dirname(os.path.abspath(__file__))
    res = os.path.join(here, "results")
    state = sys.argv[1] if len(sys.argv) > 1 else os.path.join(res, "hr_state_Llama-3.1-8B-Instruct_routes.json")
    gatef = sys.argv[2] if len(sys.argv) > 2 else os.path.join(res, "hr_gate_Llama-3.1-8B-Instruct_routes.json")
    recs = json.load(open(state, encoding="utf-8"))
    gate = json.load(open(gatef, encoding="utf-8"))
    amendB = None
    ab = os.path.join(res, "ha_state_Llama-3.1-8B-Instruct_k7gen768.json")
    if os.path.exists(ab):
        S = json.load(open(ab, encoding="utf-8"))
        P = lambda a: [r for r in S if r["arm"] == a and r["answer"] is not None]
        amendB = (sum(r["followed"] for r in P("A")), len(P("A")),
                  sum(r["followed"] for r in P("C")), len(P("C")))
    o = read(recs, gate, amendB=amendB)
    outp = os.path.join(res, os.path.basename(state).replace("hr_state_", "hr_read_"))
    json.dump(o, open(outp, "w"), indent=1)
    print(f"\nread -> {outp}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
