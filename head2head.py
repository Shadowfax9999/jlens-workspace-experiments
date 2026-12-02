"""
Diagnostic: why did the incubation effect collapse between runs?

Run 1 (daemon_creativity): pool = 100 episodes, ONLY incubate+focused -> incubate 0.57 / focused
0.40, p=0.0002.
Run 2 (daemon_mediation): pool = 100 episodes across FIVE conditions -> idle 0.515 / focused 0.460,
p=0.29. Both conditions moved toward 0.5, which is what pool-dilution would do.

Two explanations:
  (a) the effect was never real (run 1 = false positive)
  (b) the effect is real but pool composition changed the measurement

Head-to-head duels settle it: compare idle vs focused DIRECTLY, no pool. Win-rate is then a
pool-free estimate of the contrast, computed on BOTH datasets with the identical judge.

  ~0.50 on both datasets      -> (a) the effect was never real
  >0.50 on run 1 but not run 2 -> the datasets genuinely differ (not just the pool)
  >0.50 on both                -> (b) real effect, diluted by the run-2 pool

Usage: python head2head.py
Env: CONT_NPAIR (default 40 pairs per dataset), CONT_MODEL
"""
import os, json, random, statistics
import numpy as np
import config as C
from daemon_creativity import load8bit, duel

RES = C.RESULTS_DIR
NPAIR = int(os.environ.get("CONT_NPAIR", 40))


def load_pairs(path, a_cond, b_cond):
    d = json.load(open(os.path.join(RES, path), encoding="utf-8"))
    recs = d["records"]
    A = [r["p2_full"] for r in recs if r["cond"] == a_cond and r.get("p2_full")]
    B = [r["p2_full"] for r in recs if r["cond"] == b_cond and r.get("p2_full")]
    return A, B


def main():
    model, tok = load8bit(os.environ.get("CONT_MODEL", "meta-llama/Llama-3.1-8B-Instruct"))
    out = {}
    for label, path, a_cond in (("run1_powered", "daemon_creativity_result.json", "incubate"),
                                ("run2_mediation", "mediation_result.json", "idle")):
        A, B = load_pairs(path, a_cond, "focused")
        print(f"[{label}] {a_cond} n={len(A)}  focused n={len(B)}", flush=True)
        rnd = random.Random(0)
        wins = []
        for i in range(min(NPAIR, len(A) * len(B))):
            a = A[rnd.randrange(len(A))]; b = B[rnd.randrange(len(B))]
            w = duel(model, tok, a, b)                      # runs both presentation orders
            if w == w: wins.append(w)
            if (i + 1) % 10 == 0:
                print(f"  [{label} {i+1}/{NPAIR}] running win-rate {np.mean(wins):.3f}", flush=True)
        wr = float(np.mean(wins)); se = float(np.std(wins) / max(1, len(wins)) ** 0.5)
        # binomial-ish test against 0.5
        from scipy.stats import wilcoxon
        try:
            p = float(wilcoxon([w - 0.5 for w in wins], alternative="greater")[1])
        except Exception:
            p = float("nan")
        out[label] = {"n_duels": len(wins), "win_rate": round(wr, 3), "sem": round(se, 3),
                      "p_greater_than_half": round(p, 4)}
        print(f"[{label}] head-to-head win-rate {wr:.3f} ± {se:.3f} (p={p:.4f})", flush=True)

    json.dump(out, open(os.path.join(RES, "head2head_result.json"), "w"), indent=2)
    print("\n============ HEAD-TO-HEAD (POOL-FREE) ============", flush=True)
    for k, v in out.items():
        print(f"  {k:16s} idle/incubate beats focused {v['win_rate']:.3f} ± {v['sem']:.3f}  "
              f"(n={v['n_duels']}, p={v['p_greater_than_half']})", flush=True)
    print("\n  READ: ~0.50 on both = the effect was never real. >0.50 on both = real but the", flush=True)
    print("  run-2 pool diluted it. Split = the two datasets genuinely differ.", flush=True)
    print("results -> results/head2head_result.json", flush=True)
    print("==================================================", flush=True)


if __name__ == "__main__":
    main()
