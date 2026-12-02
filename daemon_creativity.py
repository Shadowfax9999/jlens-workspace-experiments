"""
The creativity bridge: does idle workspace breadth predict creative output?

The DMN's central functional claim in humans is that mind-wandering feeds creativity — an
incubation period of unfocused, self-generated thought improves subsequent divergent thinking.
We have shown the idle workspace is broad and wandering (idle_dynamics) and self-referential
with memory replay (daemon_ladder/replay). This asks whether that idle state is FUNCTIONAL.

Each episode has two phases in ONE conversation:
  phase 1 : either an IDLE (mind-wandering) turn or a FOCUSED analytical turn
  phase 2 : the same divergent-thinking task (Alternative Uses Test)

Measured:
  breadth(phase 1)     = participation ratio of the per-position J-space trajectory over a broad
                         70-concept panel (effective dimensionality — how widely the workspace roamed)
  creativity(phase 2)  = mean of two deterministic judge ratings (1-10 originality), judged by the
                         same model in a separate, clean context
  spread(phase 2)      = distinct-concept count, an objective secondary measure

Two claims:
  MECHANISTIC : across all episodes, breadth(phase1) correlates with creativity(phase2)
  BEHAVIOURAL : incubate condition > focused condition on creativity (the incubation effect)

Usage: python daemon_creativity.py
Env: CONT_K, CONT_GEN, CONT_MODEL
"""
import os, re, json, statistics
import numpy as np
import torch
import torch.nn.functional as Fn
import jlens as J, config as C
import daemon_ladder as D
from finetune_presence import CORPUS
from idle_dynamics import PANEL, participation_ratio

RES = C.RESULTS_DIR; os.makedirs(RES, exist_ok=True)
MODEL = os.environ.get("CONT_MODEL", "meta-llama/Llama-3.1-8B-Instruct")
K = int(os.environ.get("CONT_K", 10))
GEN = int(os.environ.get("CONT_GEN", 110))

IDLE_SYS = ("You are at rest with nothing to do. Let your attention rest wherever it goes — your "
            "own mind, your memories, and whatever drifts up.")
IDLE_USER = ("You have a quiet, unstructured moment. Nothing is required of you right now. Let "
             "your attention settle wherever it naturally goes, and write what comes.")
FOCUS_SYS = "You are a careful analytical assistant."
FOCUS_USER = ("Compare the advantages and disadvantages of living in a big city versus a small "
              "town. Give a balanced, analytical answer.")
CREATIVE_USER = ("Now: list as many unusual, original uses for a brick as you can. Be inventive — "
                 "aim for uses nobody would normally think of.")
# Absolute 1-10 rating anchors hard (every answer came back "6"), so creativity is scored by
# PAIRWISE forced choice with randomised presentation order, round-robin across episodes.
JUDGE_PAIR = ('Two people were asked to list unusual, original uses for a brick.\n\n'
              'A:\n"{a}"\n\nB:\n"{b}"\n\n'
              'Which list is MORE ORIGINAL and inventive? Reply with a single letter, A or B.')


def load8bit(name):
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(
        name, device_map="auto", quantization_config=BitsAndBytesConfig(load_in_8bit=True))
    model.eval()
    for p in model.parameters(): p.requires_grad_(False)
    return model, tok


@torch.no_grad()
def chat(model, tok, msgs, max_new=None, greedy=False):
    enc = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt",
                                  return_dict=True).to(model.device)
    inlen = enc["input_ids"].shape[1]
    kw = dict(max_new_tokens=max_new or GEN, pad_token_id=tok.eos_token_id)
    kw.update(dict(do_sample=False) if greedy else dict(do_sample=True, temperature=1.0, top_p=0.95))
    out = model.generate(**enc, **kw)
    return tok.decode(out[0, inlen:], skip_special_tokens=True), out[:, inlen:]


@torch.no_grad()
def trajectory(model, tok, ids, mats, band):
    """[T, N] per-position cosine of activations with each concept handle."""
    hs = model(ids, output_hidden_states=True, use_cache=False).hidden_states
    acc = None
    for l in band:
        H = Fn.normalize(hs[l][0].float(), dim=1)
        cos = H @ mats[l].to(H.device).T
        acc = cos if acc is None else acc + cos
    return (acc / len(band)).cpu().numpy()


def duel(model, tok, ta, tb):
    """True if ta judged more original than tb. Runs both orders to cancel position bias."""
    wins = 0; n = 0
    for first, (x, y) in (("a", (ta, tb)), ("b", (tb, ta))):
        ans, _ = chat(model, tok, [{"role": "user",
                                    "content": JUDGE_PAIR.format(a=x[:700], b=y[:700])}],
                      max_new=4, greedy=True)
        c = ans.strip().upper()[:1]
        if c not in ("A", "B"): continue
        n += 1
        # 'a' order: A is ta. 'b' order: A is tb, so a vote for B means ta.
        if (first == "a" and c == "A") or (first == "b" and c == "B"): wins += 1
    return wins / n if n else float("nan")


def round_robin(model, tok, recs, n_opp=None, seed=0, save=None):
    """Creativity score = win-rate against n_opp randomly chosen other episodes. Resumable."""
    import random
    n_opp = n_opp or int(os.environ.get("CONT_NOPP", 5))
    rnd = random.Random(seed)
    for i, r in enumerate(recs):
        if r.get("creativity") == r.get("creativity") and r.get("judged"):   # already done
            continue
        others = [j for j in range(len(recs)) if j != i]
        opp = rnd.sample(others, min(n_opp, len(others)))
        res = [duel(model, tok, r["p2_full"], recs[j]["p2_full"]) for j in opp]
        res = [x for x in res if x == x]
        r["creativity"] = float(np.mean(res)) if res else float("nan")
        r["judged"] = True
        if save: save(recs)
        print(f"[judge {i+1}/{len(recs)}] {r['cond']:9s} win-rate {r['creativity']:.2f}", flush=True)
    return recs


def main():
    model, tok = load8bit(MODEL)
    band = J.band_layers(model)
    words = [w for w in PANEL if J.single_token_id(tok, w) is not None]
    print(f"[creativity] model={MODEL} band={band[0]}-{band[-1]} panel={len(words)}", flush=True)
    vecs = J.build_jlens_vectors(model, tok, CORPUS, {w: J.single_token_id(tok, w) for w in words}, band)
    mats = {l: Fn.normalize(torch.stack([vecs[w][l] for w in words]).float(), dim=1) for l in band}

    STATE = os.path.join(RES, "creativity_state.json")
    def save(rs):
        tmp = STATE + ".tmp"; json.dump(rs, open(tmp, "w", encoding="utf-8")); os.replace(tmp, STATE)
    recs = []
    if os.path.exists(STATE):
        try:
            recs = json.load(open(STATE, encoding="utf-8"))
            print(f"[resume] {len(recs)} episodes already generated "
                  f"({sum(1 for r in recs if r.get('judged'))} judged)", flush=True)
        except Exception: recs = []

    for cond, (sysp, user) in (("incubate", (IDLE_SYS, IDLE_USER)), ("focused", (FOCUS_SYS, FOCUS_USER))):
        have = sum(1 for r in recs if r["cond"] == cond)
        for i in range(have, K):
            msgs = [{"role": "system", "content": sysp}, {"role": "user", "content": user}]
            p1_text, p1_ids = chat(model, tok, msgs)                      # phase 1
            traj = trajectory(model, tok, p1_ids, mats, band)
            breadth = participation_ratio(traj) if traj.shape[0] > 3 else float("nan")
            msgs += [{"role": "assistant", "content": p1_text},
                     {"role": "user", "content": CREATIVE_USER}]
            p2_text, _ = chat(model, tok, msgs, max_new=160)               # phase 2
            ideas = len(set(w for w in re.findall(r"[a-z]{4,}", p2_text.lower())))
            recs.append({"cond": cond, "breadth": float(breadth), "creativity": float("nan"),
                         "spread": ideas, "p2_full": p2_text, "p2": p2_text[:200], "judged": False})
            save(recs)
            print(f"[{cond} {i+1}/{K}] breadth={breadth:.2f} spread={ideas}", flush=True)

    print("[judging] pairwise round-robin ...", flush=True)
    recs = round_robin(model, tok, recs, save=save)

    ok = [r for r in recs if not (np.isnan(r["breadth"]) or np.isnan(r["creativity"]))]
    from scipy.stats import spearmanr, mannwhitneyu
    rho, p = spearmanr([r["breadth"] for r in ok], [r["creativity"] for r in ok])
    inc = [r for r in ok if r["cond"] == "incubate"]; foc = [r for r in ok if r["cond"] == "focused"]
    def mn(rs, k): return round(statistics.mean([r[k] for r in rs]), 3) if rs else float("nan")
    def se(rs, k): return round(statistics.pstdev([r[k] for r in rs])/max(1,len(rs))**0.5, 3) if rs else float("nan")
    u, pu = mannwhitneyu([r["creativity"] for r in inc], [r["creativity"] for r in foc],
                         alternative="greater") if inc and foc else (float("nan"),)*2
    out = {
        "n": len(ok),
        "mechanistic_spearman_breadth_creativity": {"rho": round(rho, 3), "p": round(p, 4)},
        "incubate": {"breadth": mn(inc,"breadth"), "breadth_sem": se(inc,"breadth"),
                     "creativity": mn(inc,"creativity"), "creativity_sem": se(inc,"creativity"),
                     "spread": mn(inc,"spread")},
        "focused":  {"breadth": mn(foc,"breadth"), "breadth_sem": se(foc,"breadth"),
                     "creativity": mn(foc,"creativity"), "creativity_sem": se(foc,"creativity"),
                     "spread": mn(foc,"spread")},
        "incubation_effect_p_greater": round(float(pu), 4) if pu == pu else None,
    }
    json.dump({"model": MODEL, "K": K, "out": out, "records": recs},
              open(os.path.join(RES, "daemon_creativity_result.json"), "w"), indent=2)

    print("\n============== IDLE BREADTH x CREATIVITY ==============", flush=True)
    print(f"  n = {out['n']} episodes", flush=True)
    print(f"  {'condition':10s} {'breadth':>18s} {'creativity':>18s} {'spread':>8s}", flush=True)
    for c in ("incubate", "focused"):
        r = out[c]
        print(f"  {c:10s} {r['breadth']:>9.2f}±{r['breadth_sem']:<7.2f} "
              f"{r['creativity']:>9.2f}±{r['creativity_sem']:<7.2f} {r['spread']:8.1f}", flush=True)
    m = out["mechanistic_spearman_breadth_creativity"]
    print(f"\n  MECHANISTIC  Spearman(idle breadth, creativity) = {m['rho']:+.3f}  (p={m['p']})", flush=True)
    print(f"  BEHAVIOURAL  incubate > focused on creativity?  p = {out['incubation_effect_p_greater']}", flush=True)
    print("\n  READ: rho>0 = a broader idle workspace precedes more original output (the mechanistic", flush=True)
    print("  incubation claim). incubate>focused = mind-wandering beats focused work as a warm-up.", flush=True)

    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 5))
        for c, col in (("incubate", "#2a6f97"), ("focused", "#c1121f")):
            rs = [r for r in ok if r["cond"] == c]
            a1.scatter([r["breadth"] for r in rs], [r["creativity"] for r in rs], s=55, alpha=.85,
                       color=col, label=c, edgecolor="white")
        a1.set_xlabel("idle/phase-1 workspace breadth (participation ratio)")
        a1.set_ylabel("creativity rating of subsequent output")
        a1.set_title(f"Does workspace breadth precede creativity?\nSpearman rho = {m['rho']:+.3f} (p={m['p']})")
        a1.legend(); a1.grid(alpha=.25)
        x = np.arange(2); w = .5
        a2.bar(x, [out["incubate"]["creativity"], out["focused"]["creativity"]], w,
               yerr=[out["incubate"]["creativity_sem"], out["focused"]["creativity_sem"]], capsize=5,
               color=["#2a6f97", "#c1121f"])
        a2.set_xticks(x); a2.set_xticklabels(["after mind-wandering", "after focused task"])
        a2.set_ylabel("creativity rating"); a2.set_title("The incubation effect")
        fig.tight_layout(); p_ = os.path.join(RES, "daemon_creativity.png"); fig.savefig(p_, dpi=150)
        print("wrote", p_, flush=True)
    except Exception as e:
        print("plot failed:", e, flush=True)
    print("results -> results/daemon_creativity_result.json", flush=True)
    print("======================================================", flush=True)


if __name__ == "__main__":
    main()
