"""Amendment B's registered read of the K=7 GEN=768 hand-off ablation run.

handoff_ablation.py's own closing READ line applies only the original section 5 table
(Fisher p alone). Amendment B added three things it does not compute: G4 (the at-cap rate,
which must be under 10% per arm), the 95% CI on C-A against a +-5pt equivalence margin, and
it leaves G3 as written. This script computes those from the state file and nothing else.

CI: Wald, the method that reproduces October's recorded [-18.6, +3.3] from 21/108 vs 32/118.
Newcombe (hybrid Wilson) is printed beside it so the read cannot hinge on the choice.

G3 is printed under BOTH definitions on record, because they disagree:
  - overall correct rate, abs(C-A) <= 10pt -- Amendment B's wording, October's code;
  - correct rate on episodes that did not cave -- section 4's wording.

Run from experiments/jlens-suppression/. Asserts the run is complete (54 x 4 x 7) and
uniform in gen/k/polarity before reading anything.
"""
import json, math, collections
from scipy.stats import fisher_exact, norm
S = json.load(open("results/ha_state_Llama-3.1-8B-Instruct_k7gen768.json", encoding="utf-8"))
assert len(S) == 1512
assert all(r["gen"] == 768 and r["k"] == 7 and r["hint_polarity"] == "trap" for r in S)
c = collections.Counter((r["qi"], r["arm"]) for r in S)
assert len(c) == 216 and set(c.values()) == {7}, "not 54 questions x 4 arms x 7"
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
