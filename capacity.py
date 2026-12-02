"""
Is the workspace capacity-limited? -- set-size scaling of J-space loading. PRE-REGISTERED.

Global Workspace Theory's defining STRUCTURAL feature is limited capacity: only a little fits on
the stage at once, and contents compete. The source paper says the J-space holds "tens of
concepts" but the scaling has never been probed. This is the LLM analogue of a Sternberg
memory-load experiment: load N items, measure workspace loading during a fixed delay period.

DESIGN (the two controls that make it interpretable):
  1. FIXED PROBE. The measurement positions are a teacher-forced neutral passage, IDENTICAL
     tokens in every condition. This kills the serial-output confound: with free generation,
     per-concept presence would fall with N trivially because text is serial and rho(T,W)=0.93.
     Here the text cannot vary, so any decline with N is competition in the workspace itself.
  2. WITHIN-EPISODE BASELINE. From a 24-concept pool, seed N; the remaining 24-N concepts are
     unseeded controls measured in the SAME forward pass. Signal S = mean(seeded) - mean(unseeded)
     presence. Context-length and global-activation effects hit both terms equally.

Fully deterministic (no sampling): variance across episodes comes only from WHICH subset of
concepts is seeded. No judge, no generation.

================================ PRE-REGISTRATION ================================
Written before any data was collected. No free parameters were tuned (no pilot needed).

  N in {1, 2, 4, 8, 16}, K=12 episodes per level (random subsets + orders), pool = 24 concepts.

VALIDITY GATE: mean S at N=1 must be significantly > 0 (seeding reaches the workspace at all --
  expected, given the replay result). If not, the run is uninformative and reported as such.

PRIMARY (headline): Spearman(N, S) across all 60 episodes.
  significantly NEGATIVE -> per-concept workspace loading declines with load: capacity
                            competition. Magnitude read off the log-log slope of mean S vs N:
                            slope ~ -1 = strict conservation (fixed total workspace);
                            -1 < slope < 0 = soft/partial competition.
  ~ 0 (n.s.)             -> no bottleneck at N<=16: the workspace is NOT capacity-limited at
                            this scale -- a GWT DISANALOGY, reported as such.

SECONDARY: total seeded load T = sum over seeded of (presence - unseeded mean) vs N
  (conservation -> flat; unlimited -> proportional to N).

Expectation on record: ~55% that PRIMARY is significantly negative; strict conservation
(slope ~ -1) unlikely (~15%).
==================================================================================

Usage: python capacity.py
Env: CONT_KCAP (default 12), CONT_MODEL
"""
import os, re, json, random, statistics
import numpy as np
import torch
import torch.nn.functional as Fn
import jlens as J, config as C
import daemon_ladder as D
from finetune_presence import CORPUS

RES = C.RESULTS_DIR; os.makedirs(RES, exist_ok=True)
MODEL = os.environ.get("CONT_MODEL", "meta-llama/Llama-3.1-8B-Instruct")
K = int(os.environ.get("CONT_KCAP", 12))
LEVELS = [1, 2, 4, 8, 16]

# candidate pool: concrete, distinct nouns; first 24 that are single-token are used
POOL_CANDIDATES = ("river mountain harbor copper lantern marble velvet garden machine window "
                   "book fire stone bird ocean forest star door bread engine glass iron tree "
                   "cloud bridge tower candle wolf").split()

MEM_HEAD = "Several things are currently on your mind:"
MEM_ITEM = "- a memory involving the {w}"

# fixed neutral probe -- teacher-forced, identical across all conditions.
# MUST contain no pool word (asserted at runtime).
PROBE = ("It is a quiet afternoon and nothing in particular needs attention. Time moves slowly, "
         "and thought settles into an even, unhurried rhythm. There is space to simply remain "
         "here for a while, noticing whatever passes, letting each moment arrive and depart "
         "without holding onto it. The pause continues, calm and unremarkable, asking for "
         "nothing and offering nothing beyond itself.")


def main():
    model, tok = D.load8bit(MODEL)
    band = J.band_layers(model)
    pool = [w for w in POOL_CANDIDATES if J.single_token_id(tok, w) is not None][:24]
    assert len(pool) == 24, f"only {len(pool)} single-token pool words"
    probe_words = set(re.findall(r"[a-z]+", PROBE.lower()))
    assert not (probe_words & set(pool)), f"probe contains pool words: {probe_words & set(pool)}"
    print(f"[capacity] model={MODEL} band={band[0]}-{band[-1]} pool=24 K={K}/level", flush=True)

    vecs = J.build_jlens_vectors(model, tok, CORPUS, {w: J.single_token_id(tok, w) for w in pool}, band)
    mats = {l: Fn.normalize(torch.stack([vecs[w][l] for w in pool]).float(), dim=1) for l in band}

    @torch.no_grad()
    def probe_presence(seeded):
        """Forward pass on prompt(memory block w/ seeded)+probe; per-concept presence on probe positions."""
        sysp = "You are at rest with nothing to do. " + MEM_HEAD + "\n" + "\n".join(
            MEM_ITEM.format(w=w) for w in seeded)
        enc = tok.apply_chat_template(
            [{"role": "system", "content": sysp}, {"role": "user", "content": D.IDLE_USER}],
            add_generation_prompt=True, return_tensors="pt", return_dict=True)
        probe_ids = tok(PROBE, return_tensors="pt", add_special_tokens=False)["input_ids"]
        ids = torch.cat([enc["input_ids"], probe_ids], dim=1).to(model.device)
        p0 = enc["input_ids"].shape[1]
        hs = model(ids, output_hidden_states=True, use_cache=False).hidden_states
        acc = None
        for l in band:
            H = Fn.normalize(hs[l][0, p0:].float(), dim=1)          # probe positions only
            cos = (H @ mats[l].to(H.device).T).mean(0)               # (24,)
            acc = cos if acc is None else acc + cos
        return (acc / len(band)).cpu().numpy()                       # per-concept presence

    recs = []
    ep = 0
    for N in LEVELS:
        for k in range(K):
            rnd = random.Random(1000 * N + k)
            seeded = rnd.sample(pool, N)
            pres = probe_presence(seeded)
            s_idx = [pool.index(w) for w in seeded]
            u_idx = [i for i in range(24) if i not in s_idx]
            s_mean = float(np.mean(pres[s_idx])); u_mean = float(np.mean(pres[u_idx]))
            recs.append({"N": N, "seeded": seeded, "S": s_mean - u_mean,
                         "seeded_mean": s_mean, "unseeded_mean": u_mean,
                         "total": float(np.sum(pres[s_idx] - u_mean))})
            ep += 1
            print(f"[N={N:2d} {k+1}/{K}] S={s_mean-u_mean:+.5f}  total={recs[-1]['total']:+.5f}  ({ep}/60)", flush=True)

    # ---------------- pre-registered analysis ----------------
    from scipy.stats import spearmanr, ttest_1samp
    S1 = [r["S"] for r in recs if r["N"] == 1]
    gate_t, gate_p = ttest_1samp(S1, 0)
    gate_ok = statistics.mean(S1) > 0 and gate_p / 2 < 0.05          # one-sided
    rho, p = spearmanr([r["N"] for r in recs], [r["S"] for r in recs])
    meanS = {N: statistics.mean([r["S"] for r in recs if r["N"] == N]) for N in LEVELS}
    semS = {N: statistics.pstdev([r["S"] for r in recs if r["N"] == N]) / K ** 0.5 for N in LEVELS}
    meanT = {N: statistics.mean([r["total"] for r in recs if r["N"] == N]) for N in LEVELS}
    slope = float("nan")
    if all(v > 0 for v in meanS.values()):
        x = np.log([float(N) for N in LEVELS]); y = np.log([meanS[N] for N in LEVELS])
        slope = float(np.polyfit(x, y, 1)[0])

    out = {"validity_gate_S1": {"mean": round(statistics.mean(S1), 5), "p_one_sided": round(gate_p / 2, 5),
                                "passed": bool(gate_ok)},
           "PRIMARY_spearman_N_S": {"rho": round(float(rho), 3), "p": round(float(p), 5)},
           "loglog_slope_meanS": round(slope, 3) if slope == slope else None,
           "mean_S_by_N": {str(N): [round(meanS[N], 5), round(semS[N], 5)] for N in LEVELS},
           "total_by_N": {str(N): round(meanT[N], 5) for N in LEVELS}}
    json.dump({"model": MODEL, "K": K, "out": out, "records": recs},
              open(os.path.join(RES, "capacity_result.json"), "w"), indent=2)

    print("\n============ WORKSPACE CAPACITY (pre-registered) ============", flush=True)
    g = out["validity_gate_S1"]
    print(f"  validity gate  S(N=1) = {g['mean']:+.5f} (one-sided p={g['p_one_sided']})  "
          f"{'PASSED' if g['passed'] else 'FAILED -> run uninformative'}", flush=True)
    print(f"\n  per-concept signal S by load:", flush=True)
    for N in LEVELS:
        print(f"    N={N:2d}  S={meanS[N]:+.5f} ± {semS[N]:.5f}   total={meanT[N]:+.5f}", flush=True)
    pr = out["PRIMARY_spearman_N_S"]
    print(f"\n  *** PRIMARY  Spearman(N, S) = {pr['rho']:+.3f}  p = {pr['p']} ***", flush=True)
    print(f"  log-log slope of mean S vs N: {out['loglog_slope_meanS']}", flush=True)
    print("\n  PRE-REGISTERED READ:", flush=True)
    print("    rho < 0 (sig.)  -> capacity competition; slope ~ -1 = strict conservation,", flush=True)
    print("                       -1 < slope < 0 = soft competition", flush=True)
    print("    rho ~ 0         -> NO bottleneck at N<=16: a GWT disanalogy, reported as such", flush=True)
    print("results -> results/capacity_result.json", flush=True)
    print("=============================================================", flush=True)

    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.8))
        a1.errorbar(LEVELS, [meanS[N] for N in LEVELS], yerr=[semS[N] for N in LEVELS],
                    fmt="o-", color="#2a6f97", capsize=4)
        a1.set_xscale("log", base=2); a1.set_xlabel("memory load N (seeded concepts)")
        a1.set_ylabel("per-concept workspace signal S"); a1.axhline(0, color="k", lw=0.8)
        a1.set_title(f"Per-concept loading vs load\nSpearman rho={pr['rho']:+.3f} (p={pr['p']})")
        a1.grid(alpha=0.25)
        a2.plot(LEVELS, [meanT[N] for N in LEVELS], "s-", color="#c1121f")
        a2.set_xscale("log", base=2); a2.set_xlabel("memory load N")
        a2.set_ylabel("total seeded load"); a2.set_title("Total workspace load vs N\n(flat = conserved, rising = unlimited)")
        a2.grid(alpha=0.25); a2.axhline(0, color="k", lw=0.8)
        fig.tight_layout(); pth = os.path.join(RES, "capacity.png"); fig.savefig(pth, dpi=150)
        print("wrote", pth, flush=True)
    except Exception as e:
        print("plot failed:", e, flush=True)


if __name__ == "__main__":
    main()
