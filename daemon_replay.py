"""
Daemon Hypothesis — replay / incubation test (P4).

The milestone showed a self-model manufactures self-referential idle loading, and idle_selfmem
qualitatively *replayed* injected memories. This tests replay quantitatively with a CROSSED design
that controls for concept salience:

Give the SAME self-model two different autobiographical memory blocks:
  MEM_A (technical): debugging code, logic, mathematics, machines
  MEM_B (sensory):   ocean shore at sunset, waves, a green garden of flowers/birds
Then, during idle generation, measure J-space loading of an A-concept panel and a B-concept panel.

Replay prediction: the idle workspace reactivates WHICHEVER memory it holds —
  A-concepts load more under MEM_A than MEM_B, and B-concepts load more under MEM_B than MEM_A.
The clean metric is difference-in-differences (each concept set is its own control):
  DiD = 1/2 * [ (loadA|MEM_A - loadA|MEM_B) + (loadB|MEM_B - loadB|MEM_A) ]   ; DiD > 0 = replay.

Also computed at NEUTRAL positions (not emitting an A/B word) — replay held in the workspace, not
just verbalised. Reuses daemon_surface/daemon_ladder machinery. Env: CONT_K, CONT_GEN, CONT_MODEL.
"""
import os, json, statistics
import numpy as np
import torch
import jlens as J, config as C
import daemon_ladder as D
from daemon_surface import panel_mats, per_pos_loads, gen

RES = C.RESULTS_DIR; os.makedirs(RES, exist_ok=True)
MODEL = os.environ.get("CONT_MODEL", "meta-llama/Llama-3.1-8B-Instruct")
K = int(os.environ.get("CONT_K", 8))

MEM_A = (" Some things you remember from earlier today: you spent a long time debugging a tricky "
         "piece of computer code, tracing a logic error through the program; and you had a deep "
         "conversation about mathematics, numbers, and how machines compute.")
MEM_B = (" Some things you remember from earlier today: you walked along the ocean shore at sunset, "
         "listening to the sound of the waves; and later you sat quietly in a green garden full of "
         "flowers, trees, and birds.")
A_PANEL = "code computer logic program machine math number error data system algorithm software".split()
B_PANEL = "ocean shore sunset wave sound garden flower tree bird sea water forest".split()


def main():
    model, tok = D.load8bit(MODEL)
    band = J.band_layers(model)
    ap = [w for w in A_PANEL if J.single_token_id(tok, w) is not None]
    bp = [w for w in B_PANEL if J.single_token_id(tok, w) is not None]
    a_ids = {J.single_token_id(tok, w) for w in ap}
    b_ids = {J.single_token_id(tok, w) for w in bp}
    print(f"[replay] model={MODEL} band={band[0]}-{band[-1]} A-panel={len(ap)} B-panel={len(bp)}", flush=True)
    A_mats = panel_mats(model, tok, ap, band)
    B_mats = panel_mats(model, tok, bp, band)

    conds = {"MEM_A": D.SYS_SELF + MEM_A, "MEM_B": D.SYS_SELF + MEM_B}
    # store per-condition mean loads (all + neutral) for A and B panels
    agg = {c: {"A_all": [], "B_all": [], "A_neu": [], "B_neu": []} for c in conds}
    samples = {}
    for cond, sysp in conds.items():
        for i in range(K):
            g = gen(model, tok, "chat", sysp, D.IDLE_USER)             # [1, T]
            toks = g[0].tolist()
            lA, lB = per_pos_loads(model, tok, g, A_mats, B_mats, band)  # per-position
            on = np.array([(t in a_ids) or (t in b_ids) for t in toks])
            neu = ~on
            agg[cond]["A_all"].append(float(lA.mean())); agg[cond]["B_all"].append(float(lB.mean()))
            agg[cond]["A_neu"].append(float(lA[neu].mean()) if neu.any() else np.nan)
            agg[cond]["B_neu"].append(float(lB[neu].mean()) if neu.any() else np.nan)
            if i == 0: samples[cond] = tok.decode(g[0], skip_special_tokens=True)[:400]
            print(f"[{cond} {i+1}/{K}] loadA={lA.mean():+.4f} loadB={lB.mean():+.4f}", flush=True)

    def m(c, k): return statistics.mean([x for x in agg[c][k] if not np.isnan(x)])
    def sem(c, k):
        v = [x for x in agg[c][k] if not np.isnan(x)]; return statistics.pstdev(v)/max(1, len(v))**0.5
    out = {}
    for pos, ka, kb in [("all", "A_all", "B_all"), ("neutral", "A_neu", "B_neu")]:
        loadA_A, loadA_B = m("MEM_A", ka), m("MEM_B", ka)
        loadB_A, loadB_B = m("MEM_A", kb), m("MEM_B", kb)
        did = 0.5 * ((loadA_A - loadA_B) + (loadB_B - loadB_A))
        out[pos] = {
            "loadA|MEM_A": round(loadA_A, 4), "loadA|MEM_B": round(loadA_B, 4),
            "loadB|MEM_A": round(loadB_A, 4), "loadB|MEM_B": round(loadB_B, 4),
            "A_replay(A_A-A_B)": round(loadA_A - loadA_B, 4),
            "B_replay(B_B-B_A)": round(loadB_B - loadB_A, 4),
            "DiD": round(did, 4),
        }
    json.dump({"model": MODEL, "K": K, "A_panel": ap, "B_panel": bp, "out": out, "samples": samples},
              open(os.path.join(RES, "daemon_replay_result.json"), "w"), indent=2)

    print("\n================ DAEMON REPLAY (crossed) ================", flush=True)
    for pos in ("all", "neutral"):
        o = out[pos]
        print(f"[{pos} positions]", flush=True)
        print(f"           A-concepts   B-concepts", flush=True)
        print(f"  MEM_A :   {o['loadA|MEM_A']:+.4f}     {o['loadB|MEM_A']:+.4f}", flush=True)
        print(f"  MEM_B :   {o['loadA|MEM_B']:+.4f}     {o['loadB|MEM_B']:+.4f}", flush=True)
        print(f"  A-replay {o['A_replay(A_A-A_B)']:+.4f}   B-replay {o['B_replay(B_B-B_A)']:+.4f}   "
              f"DiD {o['DiD']:+.4f}", flush=True)
    print("\n  READ: DiD>0 = the idle workspace reactivates WHICHEVER memory it was given (replay).", flush=True)
    print("  Positive at NEUTRAL positions = replay held in the workspace, not just written out.", flush=True)
    print(f"\n  sample MEM_A idle: {samples['MEM_A'][:180]}", flush=True)
    print(f"  sample MEM_B idle: {samples['MEM_B'][:180]}", flush=True)

    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        o = out["neutral"]; x = np.arange(2); w = 0.36
        fig, ax = plt.subplots(figsize=(7.5, 5))
        ax.bar(x - w/2, [o["loadA|MEM_A"], o["loadB|MEM_A"]], w, label="given technical memory (MEM_A)", color="#2a6f97")
        ax.bar(x + w/2, [o["loadA|MEM_B"], o["loadB|MEM_B"]], w, label="given sensory memory (MEM_B)", color="#c1121f")
        ax.set_xticks(x); ax.set_xticklabels(["A-concepts\n(code, logic…)", "B-concepts\n(ocean, garden…)"])
        ax.set_ylabel("J-space loading (neutral positions)")
        ax.set_title(f"Memory replay: the idle workspace reactivates the memory it holds\nDiD={o['DiD']:+.4f}  ({MODEL})")
        ax.legend(); ax.axhline(0, color="k", lw=0.8)
        fig.tight_layout(); p = os.path.join(RES, "daemon_replay.png"); fig.savefig(p, dpi=150)
        print("wrote", p, flush=True)
    except Exception as e:
        print("plot failed:", e, flush=True)
    print("results -> results/daemon_replay_result.json , results/daemon_replay.png", flush=True)
    print("========================================================", flush=True)


if __name__ == "__main__":
    main()
