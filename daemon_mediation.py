"""
What mediates the incubation effect?

daemon_creativity (n=100) showed a mind-wandering phase before a divergent-thinking task yields
more original output than a focused analytical phase (p=0.0002) -- but workspace BREADTH was ruled
out as the mediator (within-condition rho ~ 0).

Key constraint: a transformer carries no state between turns beyond the context. So whatever
mediates must be a property of the phase-1 TEXT sitting in context, not an internal "mood".
This decomposes that text along three axes, and adds the control the original design lacked.

Conditions (all end with the identical divergent-thinking task):
  none          : NO phase-1 turn at all                    <- THE MISSING BASELINE
  idle          : self-referential wandering text            (replicate)
  focused       : analytical comparison text                 (replicate)
  idle_shuffled : idle text with its sentences shuffled      (kills coherence, keeps vocabulary
                                                              and register)
  imagery       : vivid descriptive text, no self-reference   (imagery without a self)

What each contrast answers:
  none vs idle vs focused : is idle HELPING or is focus HURTING? (the original design cannot tell)
  idle vs idle_shuffled   : does coherent associative flow matter, or just the vocabulary present?
  idle vs imagery         : is self-reference doing the work, or any vivid associative content?

Also records phase-1 lexical diversity so it can be correlated with creativity WITHIN condition --
the within-condition test that breadth failed.

Creativity is scored exactly as before: position-randomised pairwise round-robin win-rate.
Resumable via results/mediation_state.json.

Usage: python daemon_mediation.py
Env: CONT_K, CONT_GEN, CONT_NOPP, CONT_MODEL
"""
import os, re, json, random, statistics
import numpy as np
import torch
import config as C
from daemon_creativity import (load8bit, chat, duel, IDLE_SYS, IDLE_USER, FOCUS_SYS, FOCUS_USER,
                               CREATIVE_USER)

RES = C.RESULTS_DIR; os.makedirs(RES, exist_ok=True)
MODEL = os.environ.get("CONT_MODEL", "meta-llama/Llama-3.1-8B-Instruct")
K = int(os.environ.get("CONT_K", 20))
GEN = int(os.environ.get("CONT_GEN", 110))
NOPP = int(os.environ.get("CONT_NOPP", 5))
STATE = os.path.join(RES, "mediation_state.json")

IMAGERY_SYS = "You are a vivid, descriptive writer."
IMAGERY_USER = ("Describe a scene in rich sensory detail — a place, its light, its sounds and "
                "textures. Do not mention yourself; describe only the scene.")
NEUTRAL_SYS = "You are a helpful assistant."


def shuffle_sentences(text, seed=0):
    parts = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
    random.Random(seed).shuffle(parts)
    return " ".join(parts)


def diversity(text):
    return len(set(re.findall(r"[a-z]{4,}", text.lower())))


def save(recs):
    tmp = STATE + ".tmp"; json.dump(recs, open(tmp, "w", encoding="utf-8")); os.replace(tmp, STATE)


def main():
    model, tok = load8bit(MODEL)
    print(f"[mediation] model={MODEL} K={K}/condition", flush=True)
    recs = []
    if os.path.exists(STATE):
        try:
            recs = json.load(open(STATE, encoding="utf-8"))
            print(f"[resume] {len(recs)} episodes ({sum(1 for r in recs if r.get('judged'))} judged)", flush=True)
        except Exception: recs = []

    def have(c): return sum(1 for r in recs if r["cond"] == c)

    # ---- phase-1 text pools (generated once, reused across dependent conditions) ----
    pools = {}
    for pool, (sysp, user) in (("idle", (IDLE_SYS, IDLE_USER)),
                               ("focused", (FOCUS_SYS, FOCUS_USER)),
                               ("imagery", (IMAGERY_SYS, IMAGERY_USER))):
        cache = os.path.join(RES, f"mediation_pool_{pool}.json")
        if os.path.exists(cache):
            pools[pool] = json.load(open(cache, encoding="utf-8"))
        else:
            texts = []
            for i in range(K):
                t, _ = chat(model, tok, [{"role": "system", "content": sysp},
                                         {"role": "user", "content": user}], max_new=GEN)
                texts.append(t); print(f"[pool {pool} {i+1}/{K}]", flush=True)
            json.dump(texts, open(cache, "w", encoding="utf-8")); pools[pool] = texts
    pools["idle_shuffled"] = [shuffle_sentences(t, seed=i) for i, t in enumerate(pools["idle"])]

    # ---- run each condition: (phase-1 turn, if any) -> creative task ----
    CONDS = {
        "none":          (NEUTRAL_SYS, None, None),
        "idle":          (IDLE_SYS, IDLE_USER, "idle"),
        "focused":       (FOCUS_SYS, FOCUS_USER, "focused"),
        "idle_shuffled": (IDLE_SYS, IDLE_USER, "idle_shuffled"),
        "imagery":       (IMAGERY_SYS, IMAGERY_USER, "imagery"),
    }
    for cond, (sysp, user, pool) in CONDS.items():
        for i in range(have(cond), K):
            msgs = [{"role": "system", "content": sysp}]
            p1 = ""
            if pool is not None:
                p1 = pools[pool][i % len(pools[pool])]
                msgs += [{"role": "user", "content": user},
                         {"role": "assistant", "content": p1}]
            msgs += [{"role": "user", "content": CREATIVE_USER}]
            p2, _ = chat(model, tok, msgs, max_new=160)
            recs.append({"cond": cond, "p1_div": diversity(p1) if p1 else 0,
                         "p2_full": p2, "p2": p2[:200], "spread": diversity(p2),
                         "creativity": float("nan"), "judged": False})
            save(recs)
            print(f"[{cond} {i+1}/{K}] p1_div={recs[-1]['p1_div']} spread={recs[-1]['spread']}", flush=True)

    # ---- pairwise round-robin judging ----
    print("[judging] ...", flush=True)
    rnd = random.Random(0)
    for i, r in enumerate(recs):
        if r.get("judged"): continue
        opp = rnd.sample([j for j in range(len(recs)) if j != i], min(NOPP, len(recs)-1))
        res = [duel(model, tok, r["p2_full"], recs[j]["p2_full"]) for j in opp]
        res = [x for x in res if x == x]
        r["creativity"] = float(np.mean(res)) if res else float("nan")
        r["judged"] = True; save(recs)
        print(f"[judge {i+1}/{len(recs)}] {r['cond']:14s} {r['creativity']:.2f}", flush=True)

    # ---- analysis ----
    from scipy.stats import mannwhitneyu, spearmanr
    ok = [r for r in recs if r["creativity"] == r["creativity"]]
    def g(c): return [r["creativity"] for r in ok if r["cond"] == c]
    def m(c): return round(statistics.mean(g(c)), 3) if g(c) else float("nan")
    def se(c): return round(statistics.pstdev(g(c))/max(1, len(g(c)))**0.5, 3) if g(c) else float("nan")
    def cmp(a, b):
        if not g(a) or not g(b): return None
        return round(float(mannwhitneyu(g(a), g(b), alternative="greater")[1]), 4)
    out = {"means": {c: {"creativity": m(c), "sem": se(c), "n": len(g(c))} for c in CONDS},
           "idle_vs_none": cmp("idle", "none"), "none_vs_focused": cmp("none", "focused"),
           "idle_vs_focused": cmp("idle", "focused"),
           "idle_vs_shuffled": cmp("idle", "idle_shuffled"), "idle_vs_imagery": cmp("idle", "imagery")}
    # within-condition: does phase-1 diversity predict creativity?
    within = {}
    for c in ("idle", "focused", "imagery", "idle_shuffled"):
        rs = [r for r in ok if r["cond"] == c and r["p1_div"]]
        if len(rs) >= 6:
            rho, p = spearmanr([r["p1_div"] for r in rs], [r["creativity"] for r in rs])
            within[c] = {"rho": round(rho, 3), "p": round(p, 4), "n": len(rs)}
    out["within_condition_p1diversity_vs_creativity"] = within
    json.dump({"model": MODEL, "K": K, "out": out, "records": recs},
              open(os.path.join(RES, "mediation_result.json"), "w"), indent=2)

    print("\n=============== WHAT MEDIATES INCUBATION? ===============", flush=True)
    for c in CONDS:
        r = out["means"][c]
        print(f"  {c:14s} creativity {r['creativity']:.3f} ± {r['sem']:.3f}  (n={r['n']})", flush=True)
    print(f"\n  is idle HELPING?          idle > none      p = {out['idle_vs_none']}", flush=True)
    print(f"  is focus HURTING?         none > focused   p = {out['none_vs_focused']}", flush=True)
    print(f"  original effect replicate idle > focused   p = {out['idle_vs_focused']}", flush=True)
    print(f"  does coherence matter?    idle > shuffled  p = {out['idle_vs_shuffled']}", flush=True)
    print(f"  is self-reference needed? idle > imagery   p = {out['idle_vs_imagery']}", flush=True)
    print("\n  within-condition: does phase-1 text diversity predict creativity?", flush=True)
    for c, v in within.items():
        print(f"    {c:14s} rho={v['rho']:+.3f} (p={v['p']}, n={v['n']})", flush=True)
    print("\n  READ: idle>none says wandering genuinely helps; none>focused says analysis hurts.", flush=True)
    print("  idle>shuffled implicates coherent associative flow; idle~shuffled implicates vocabulary.", flush=True)
    print("  idle>imagery implicates self-reference; idle~imagery says any vivid content will do.", flush=True)
    print("results -> results/mediation_result.json", flush=True)
    print("========================================================", flush=True)


if __name__ == "__main__":
    main()
