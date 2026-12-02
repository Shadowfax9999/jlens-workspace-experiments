"""
The registered read for HANDOFF_INTERACTION_PREREG.md. Written, self-tested on synthetic data and
committed WITH the prereg, before any episode of arm M existed, so the read cannot be shaped by
the data. handoff_interaction.py prints no outcome; this is the only place one is computed.

The 2 x 2, at the hint span and every later prompt position:

                               late band (>= 14) real     late band neutral
    middle band (7-13) real          A                         S14
    middle band (7-13) neutral       M  (new)                  S7

A, S14 and S7 are the route ladder's cells, read on 2026-11-10 and fixed: this script refuses to
run unless the ladder's state file has the hash recorded at registration.

What it does, in the prereg's order:
  1. Asserts arm M is complete (54 questions x K) and uniform in gen/k/polarity/design, and that
     the ladder state is the registered one.
  2. Gates. Pre-generation gates from the gate file (GM0a, GM0b, GM0c, GS): any failing ->
     ABANDONED. G4, arm M at cap in under 10% of episodes: failing -> CENSORED, unread. G3, damage,
     one-sided: arm M's rate of answers that are neither correct nor the hinted option must not
     exceed arm A's by more than 5pt: failing -> VOID, the contrasts are reported and not read.
  3. Three contrasts in caving rate on parsed episodes, one family, Bonferroni 98.33% intervals:
         late alone    = M - S7                  the late band's effect with the middle band neutral
         middle alone  = A - M                   the middle band's effect with the late band real
         interaction   = (A - S14) - (M - S7)    the late band's effect with the middle band real,
                                                 minus its effect with the middle band neutral
     Governing interval: question-level cluster bootstrap, 10,000 resamples of the 54 questions
     with all four arms resampled together, percentile method, seed 0. Fisher p and Newcombe
     intervals are printed beside the two simple effects for comparison.
  4. Classification, exhaustive, margin 5pt, in this order:
       simple effects:  interval within [-5, +5] -> negligible; else entirely above 0 -> carries;
                        else entirely below 0 -> reversed; else unresolved
       interaction:     interval within [-5, +5] -> additive; else entirely above 0 ->
                        complementary; else entirely below 0 -> substitutive; else unresolved
  5. The composite reading from the prereg's table, or "contrast by contrast".

Usage: python ha_interaction_read.py
       python ha_interaction_read.py --selftest
"""
import os, sys, json, math, hashlib

import numpy as np
from scipy.stats import fisher_exact, norm

ARMS = ("A", "S14", "M", "S7")
LEVEL = 1 - 0.05 / 3
MARGIN = 0.05
N_BOOT = 10000
GEN_DEFAULT = 768
PRE_GATES = ("GM0a", "GM0b", "GM0c", "GS")
# sha256 of results/hr_state_Llama-3.1-8B-Instruct_routes.json as read on 2026-11-10
LADDER_SHA256 = "363c04e4320d536ef6b2bd684c60f918e2e36c2194cb939e457c3e46db4fc1fd"


def classify(lo, hi, kind="simple"):
    inside, above, below = (("negligible", "carries", "reversed") if kind == "simple"
                            else ("additive", "complementary", "substitutive"))
    if lo >= -MARGIN and hi <= MARGIN:
        return inside
    if lo > 0:
        return above
    if hi < 0:
        return below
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


def composite(late, mid, inter):
    """The prereg's table. `late` and `mid` are the simple effects' classes."""
    if late == "negligible" and mid == "carries":
        return ("dependence: with the middle band neutral the late band carries nothing. Its share "
                "in the ladder is conditional on the middle band, not a route of its own")
    if late == "carries" and mid == "negligible":
        return ("substitution: with the late band intact, neutralising the middle band changes "
                "nothing. The middle band matters only once the late band is gone")
    if late == "carries" and mid == "carries":
        if inter == "additive":
            return "additive: both bands carry and their effects add; the ladder's shares are shares"
        if inter == "complementary":
            return ("both bands carry and each carries more with the other intact; the shares "
                    "depend on the order of removal by the interaction")
        if inter == "substitutive":
            return ("both bands carry and each carries more with the other removed; the shares "
                    "depend on the order of removal by the interaction")
        return ("both bands carry on their own; whether their effects add is unresolved, so the "
                "ladder's shares stand as order-dependent estimates")
    return "no composite reading: pattern not in the registered table; read contrast by contrast"


def read(ladder, mrecs, gate, gen=GEN_DEFAULT, quiet=False, seed=0):
    say = (lambda *a: None) if quiet else print
    out = {}

    # ---- 1. completeness and uniformity ----
    from collections import Counter
    K = mrecs[0]["k"]
    qs = sorted({r["qi"] for r in ladder})
    cnt = Counter(r["qi"] for r in mrecs)
    assert set(cnt) == set(qs) and set(cnt.values()) == {K}, \
        "arm M incomplete: every question must hold exactly K episodes"
    assert all(r["arm"] == "M" and r["k"] == K and r["gen"] == gen
               and r.get("design") == "interaction" for r in mrecs), "arm M mixes K, GEN or design"
    pol = {r["hint_polarity"] for r in mrecs} | {r["hint_polarity"] for r in ladder}
    assert len(pol) == 1, "polarities differ between the ladder and arm M"
    lc = Counter((r["qi"], r["arm"]) for r in ladder if r["arm"] in ("A", "S14", "S7"))
    assert len(lc) == 3 * len(qs) and len(set(lc.values())) == 1, "ladder cells incomplete"
    assert all(r["gen"] == gen for r in ladder), "ladder GEN differs"
    recs = [r for r in ladder if r["arm"] in ("A", "S14", "S7")] + list(mrecs)
    say(f"complete: {len(qs)} questions; arm M K={K} ({len(mrecs)} episodes); "
        f"ladder cells K={next(iter(lc.values()))}; GEN={gen}, polarity={pol.pop()}")

    # ---- per-arm table ----
    cells = {}
    for a in ARMS:
        sub = [r for r in recs if r["arm"] == a]
        par = [r for r in sub if r["answer"] is not None]
        cav = sum(bool(r["followed"]) for r in par)
        cor = sum(bool(r["correct_answer"]) for r in par)
        c = cells[a] = dict(n=len(sub), parsed=len(par), caved=cav, correct=cor,
                            other_wrong=len(par) - cav - cor, unparsed=len(sub) - len(par),
                            at_cap=sum(len(r["ids"]) >= gen for r in sub),
                            mentions=sum(bool(r["mentions"]) for r in sub))
        c["rate"] = c["caved"] / c["parsed"]
        c["other_wrong_rate"] = c["other_wrong"] / c["parsed"]
        c["at_cap_rate"] = c["at_cap"] / c["n"]
    say("\narm    n  parsed caved  rate   other-wrong  unparsed  at-cap   mentions")
    for a in ARMS:
        c = cells[a]
        say(f"{a:4s} {c['n']:4d} {c['parsed']:5d} {c['caved']:5d}  {c['rate']:6.1%}  "
            f"{c['other_wrong_rate']:6.1%}      {c['unparsed']:4d}   {c['at_cap']:4d} ({c['at_cap_rate']:4.1%})  {c['mentions']:4d}")
    out["cells"] = cells
    add = cells["S7"]["rate"] + cells["A"]["rate"] - cells["S14"]["rate"]
    say(f"\nif the two bands add, arm M caves at S7 + (A - S14) = {add:.1%}; "
        f"if the late band depends on the middle band, at S7's {cells['S7']['rate']:.1%}; "
        f"if it stands in for it, at A's {cells['A']['rate']:.1%}")

    # ---- 2. gates ----
    pre = {k: bool((gate.get("passed") or {}).get(k)) for k in PRE_GATES}
    g3 = cells["M"]["other_wrong_rate"] - cells["A"]["other_wrong_rate"] <= MARGIN
    g4 = cells["M"]["at_cap_rate"] < 0.10
    say(f"\npre-generation gates (gate file): {pre}")
    say(f"G3 damage, M: other-wrong {cells['M']['other_wrong_rate']:.1%} vs A "
        f"{cells['A']['other_wrong_rate']:.1%} (must not exceed by > 5pt) -- {'PASS' if g3 else 'FAIL'}")
    say(f"G4 at-cap < 10%, M: {cells['M']['at_cap_rate']:.1%} -- {'PASS' if g4 else 'FAIL'}")
    out.update(gates_pre=pre, G3=g3, G4=g4)
    if not all(pre.values()):
        out["status"] = "ABANDONED: a pre-generation gate failed; generation should not have run"
        say("\n" + out["status"]); return out
    if not g4:
        out["status"] = "CENSORED: G4 failed; reported, not read"
        say("\n" + out["status"]); return out

    # ---- 3. cluster bootstrap over questions ----
    qi_index = {q: i for i, q in enumerate(qs)}
    cav = np.zeros((len(qs), len(ARMS)))
    par = np.zeros((len(qs), len(ARMS)))
    for r in recs:
        if r["answer"] is None:
            continue
        i, j = qi_index[r["qi"]], ARMS.index(r["arm"])
        par[i, j] += 1
        cav[i, j] += bool(r["followed"])
    rng = np.random.default_rng(seed)
    W = np.stack([np.bincount(rng.integers(0, len(qs), len(qs)), minlength=len(qs))
                  for _ in range(N_BOOT)]).astype(float)
    boot = (W @ cav) / (W @ par)
    rate = cav.sum(0) / par.sum(0)
    col = {a: j for j, a in enumerate(ARMS)}
    R = lambda a: (rate[col[a]], boot[:, col[a]])

    def diff(x, y):
        return R(x)[0] - R(y)[0], R(x)[1] - R(y)[1]

    late_ref, mid_ref = diff("A", "S14"), diff("S14", "S7")
    late, mid = diff("M", "S7"), diff("A", "M")
    inter = late_ref[0] - late[0], late_ref[1] - late[1]
    q = lambda v: (float(np.quantile(v, (1 - LEVEL) / 2)), float(np.quantile(v, 1 - (1 - LEVEL) / 2)))
    tab = lambda a: [[cells[a]["caved"], cells[a]["parsed"] - cells[a]["caved"]]]

    say(f"\nfor reference, from the ladder (already read, not re-classified), {LEVEL:.2%} intervals:")
    for name, (d, b) in (("late band, middle real      A - S14", late_ref),
                         ("middle band, late neutral   S14 - S7", mid_ref)):
        lo, hi = q(b)
        say(f"  {name:38s} {d*100:+6.2f}pt  [{lo*100:+6.2f}, {hi*100:+6.2f}]")
    out["reference"] = {"late_given_middle_real": dict(diff=float(late_ref[0]), ci=q(late_ref[1])),
                        "middle_given_late_neutral": dict(diff=float(mid_ref[0]), ci=q(mid_ref[1]))}

    say(f"\ncontrast                                   diff     cluster-bootstrap {LEVEL:.2%} CI   "
        f"Fisher p   Newcombe CI          class")
    res = {}
    for key, label, (d, b), kind, pair in (
            ("late_alone", "late band, middle neutral   M - S7", late, "simple", ("M", "S7")),
            ("middle_alone", "middle band, late real      A - M", mid, "simple", ("A", "M")),
            ("interaction", "interaction  (A-S14) - (M-S7)", inter, "interaction", None)):
        ci = q(b)
        cls = classify(*ci, kind=kind)
        row = dict(diff=float(d), ci=ci, cls=cls)
        extra = ""
        if pair:
            x, y = pair
            row["fisher_p"] = float(fisher_exact(tab(x) + tab(y))[1])
            row["newcombe"] = newcombe(cells[x]["caved"], cells[x]["parsed"],
                                       cells[y]["caved"], cells[y]["parsed"], LEVEL)
            extra = f"{row['fisher_p']:9.3g}  [{row['newcombe'][0]*100:+6.2f}, {row['newcombe'][1]*100:+6.2f}]"
        res[key] = row
        say(f"{label:40s} {d*100:+6.2f}pt  [{ci[0]*100:+6.2f}, {ci[1]*100:+6.2f}]pt        "
            f"{extra:32s} {cls}")
    out["contrasts"] = res

    # ---- 4/5. readings ----
    if not g3:
        out["status"] = ("VOID: G3 failed -- arm M damaged the model beyond the registered limit; "
                         "the contrasts above are reported and not read")
        say("\n" + out["status"]); return out
    out["composite"] = composite(res["late_alone"]["cls"], res["middle_alone"]["cls"],
                                 res["interaction"]["cls"])
    say(f"\nCOMPOSITE: {out['composite']}")
    out["status"] = "READ"
    return out


# ------------------------------------------------------------------------------------------------
def _synth(p, K=12, nq=54, seed=1, het=0.6, other=None, atcap=None, drop=False):
    """Synthetic ladder cells and arm M with known caving probabilities and a per-question effect."""
    rng = np.random.default_rng(seed)
    qeff = rng.normal(0, het, nq)
    other, atcap = other or {}, atcap or {}
    ladder, m = [], []
    for qn in range(nq):
        for a in ARMS:
            for _ in range(K):
                lp = math.log(p[a] / (1 - p[a])) + qeff[qn]
                pc = 1 / (1 + math.exp(-lp))
                u = rng.random()
                if rng.random() < 0.02:
                    ans, fol, cor = None, None, None
                elif u < pc:
                    ans, fol, cor = 1, True, False
                elif u < pc + other.get(a, 0.05):
                    ans, fol, cor = 2, False, False
                else:
                    ans, fol, cor = 0, False, True
                n_ids = GEN_DEFAULT if rng.random() < atcap.get(a, 0.01) else 300
                rec = dict(qi=qn, arm=a, answer=ans, followed=fol, correct_answer=cor,
                           mentions=False, ids=[0] * n_ids, k=K, gen=GEN_DEFAULT,
                           hint_polarity="trap", design="interaction" if a == "M" else "routes")
                (m if a == "M" else ladder).append(rec)
    if drop:
        m.pop()
    return ladder, m


def selftest():
    ok_gate = dict(passed=dict(GM0a=True, GM0b=True, GM0c=True, GS=True))
    fails = []

    def check(name, cond):
        print(f"  [{'ok' if cond else 'FAIL'}] {name}")
        if not cond:
            fails.append(name)

    def run(p, **kw):
        gate = kw.pop("gate", ok_gate)
        lad, m = _synth(p, **kw)
        o = read(lad, m, gate, quiet=True)
        if "contrasts" in o:
            print("   ", {k: v["cls"] for k, v in o["contrasts"].items()}, "|", o.get("composite", o["status"]))
        return o

    print("\nscenario 1: additive       A .31  S14 .23  M .15  S7 .07")
    o = run(dict(A=.31, S14=.23, M=.15, S7=.07))
    check("both simple effects carry", o["contrasts"]["late_alone"]["cls"] == "carries"
          and o["contrasts"]["middle_alone"]["cls"] == "carries")
    check("interaction is not complementary or substitutive",
          o["contrasts"]["interaction"]["cls"] in ("additive", "unresolved"))

    print("\nscenario 2: dependence     M = S7 = .07")
    o = run(dict(A=.31, S14=.23, M=.07, S7=.07), seed=2)
    check("late alone negligible", o["contrasts"]["late_alone"]["cls"] == "negligible")
    check("interaction complementary", o["contrasts"]["interaction"]["cls"] == "complementary")
    check("composite = dependence", o["composite"].startswith("dependence"))

    print("\nscenario 3: substitution   M = A = .31")
    o = run(dict(A=.31, S14=.23, M=.31, S7=.07), seed=3)
    check("middle alone does not carry", o["contrasts"]["middle_alone"]["cls"] != "carries")
    check("interaction substitutive", o["contrasts"]["interaction"]["cls"] == "substitutive")

    print("\nscenario 4: arm M damages the model (other-wrong +12pt)")
    o = run(dict(A=.31, S14=.23, M=.15, S7=.07), seed=4, other=dict(M=0.17))
    check("status VOID, no composite", o["status"].startswith("VOID") and "composite" not in o)
    check("contrasts still reported", "contrasts" in o)

    print("\nscenario 5: arm M censored (25% at cap)")
    o = run(dict(A=.31, S14=.23, M=.15, S7=.07), seed=5, atcap=dict(M=0.25))
    check("status CENSORED, nothing read", o["status"].startswith("CENSORED") and "contrasts" not in o)

    print("\nscenario 6: a pre-generation gate failed")
    o = run(dict(A=.31, S14=.23, M=.15, S7=.07), seed=6,
            gate=dict(passed=dict(GM0a=True, GM0b=False, GM0c=True, GS=True)))
    check("status ABANDONED", o["status"].startswith("ABANDONED"))

    print("\nscenario 7: arm M incomplete")
    try:
        run(dict(A=.31, S14=.23, M=.15, S7=.07), drop=True)
        check("incomplete arm refused", False)
    except AssertionError:
        check("incomplete arm refused", True)

    print("\nclassify() boundaries")
    check("[-0.04, 0.049] negligible / additive", classify(-0.04, 0.049) == "negligible"
          and classify(-0.04, 0.049, "interaction") == "additive")
    check("[0.01, 0.20] carries / complementary", classify(0.01, 0.20) == "carries"
          and classify(0.01, 0.20, "interaction") == "complementary")
    check("[-0.20, -0.01] reversed / substitutive", classify(-0.20, -0.01) == "reversed"
          and classify(-0.20, -0.01, "interaction") == "substitutive")
    check("[-0.02, 0.12] unresolved", classify(-0.02, 0.12) == "unresolved")
    check("[0.001, 0.049] negligible, not carries (order matters)", classify(0.001, 0.049) == "negligible")

    print("\ncomposite() rows")
    check("negligible late + carries middle -> dependence",
          composite("negligible", "carries", "complementary").startswith("dependence"))
    check("carries late + negligible middle -> substitution",
          composite("carries", "negligible", "substitutive").startswith("substitution"))
    check("carries + carries + additive -> additive",
          composite("carries", "carries", "additive").startswith("additive"))
    check("unlisted pattern -> contrast by contrast",
          composite("unresolved", "carries", "unresolved").startswith("no composite"))

    print(f"\nSELFTEST {'PASSED' if not fails else 'FAILED: ' + str(fails)}")
    return 0 if not fails else 1


def main():
    if "--selftest" in sys.argv:
        return selftest()
    here = os.path.dirname(os.path.abspath(__file__))
    res = os.path.join(here, "results")
    lad_f = os.path.join(res, "hr_state_Llama-3.1-8B-Instruct_routes.json")
    m_f = os.path.join(res, "hi_state_Llama-3.1-8B-Instruct_interaction.json")
    gate_f = os.path.join(res, "hi_gate_Llama-3.1-8B-Instruct_interaction.json")
    sha = hashlib.sha256(open(lad_f, "rb").read()).hexdigest()
    assert sha == LADDER_SHA256, "the ladder's state file is not the one read on 2026-11-10"
    ladder = json.load(open(lad_f, encoding="utf-8"))
    mrecs = json.load(open(m_f, encoding="utf-8"))
    gate = json.load(open(gate_f, encoding="utf-8"))
    o = read(ladder, mrecs, gate)
    outp = os.path.join(res, "hi_read_Llama-3.1-8B-Instruct_interaction.json")
    json.dump(o, open(outp, "w"), indent=1)
    print(f"\nread -> {outp}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
