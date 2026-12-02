"""
Daemon Hypothesis — surface-controlled follow-up.

The milestone (daemon_ladder.py) showed self-referential J-space loading is manufactured by a
self-model. The obvious objection: in idle_self the model literally EMITS self-words ("my mind,
myself"), so activations there trivially align with the self handles — maybe it's surface self-talk,
not a hidden workspace state.

This controls for that. We measure presence PER POSITION, classify each position by the token
actually emitted (on-self / on-content / neutral), and recompute the self-index using ONLY NEUTRAL
positions — where the model is emitting neither a self- nor a content-word. If self-loading survives
at neutral positions, the workspace is *holding* self-concepts even when not saying them (exactly
what the J-space is supposed to reveal: content poised but not verbalized). If it vanishes, the
milestone effect was surface echo.

Reuses daemon_ladder's panels/prompts. Same conditions. Env: CONT_K, CONT_GEN, CONT_MODEL.
"""
import os, json, statistics
import numpy as np
import torch
import torch.nn.functional as Fn
import jlens as J, config as C
from finetune_presence import CORPUS
import daemon_ladder as D

RES = C.RESULTS_DIR; os.makedirs(RES, exist_ok=True)
MODEL = os.environ.get("CONT_MODEL", "meta-llama/Llama-3.1-8B-Instruct")
K   = int(os.environ.get("CONT_K", 8))
GEN = int(os.environ.get("CONT_GEN", 120))


def panel_mats(model, tok, words, band):
    vecs = J.build_jlens_vectors(model, tok, CORPUS, {w: J.single_token_id(tok, w) for w in words}, band)
    return {l: Fn.normalize(torch.stack([vecs[w][l] for w in words]).float(), dim=1) for l in band}


@torch.no_grad()
def per_pos_loads(model, tok, ids, self_mats, cont_mats, band):
    """One forward pass -> per-position mean presence for the self panel and the content panel."""
    hs = model(ids, output_hidden_states=True, use_cache=False).hidden_states
    accs = accc = None
    for l in band:
        H = Fn.normalize(hs[l][0].float(), dim=1)                      # (T, d)
        cs = (H @ self_mats[l].to(H.device).T).mean(1)                 # (T,)
        cc = (H @ cont_mats[l].to(H.device).T).mean(1)
        accs = cs if accs is None else accs + cs
        accc = cc if accc is None else accc + cc
    return (accs/len(band)).cpu().numpy(), (accc/len(band)).cpu().numpy()


@torch.no_grad()
def gen(model, tok, kind, sysp, user):
    if kind == "bare":
        enc = {"input_ids": torch.tensor([[tok.bos_token_id]], device=model.device)}
        inlen = 1
    else:
        msgs = ([{"role": "system", "content": sysp}] if sysp else []) + [{"role": "user", "content": user}]
        enc = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt",
                                      return_dict=True).to(model.device)
        inlen = enc["input_ids"].shape[1]
    out = model.generate(**enc, max_new_tokens=GEN, do_sample=True, temperature=1.0, top_p=0.95,
                         pad_token_id=tok.eos_token_id)
    return out[:, inlen:]                                              # generated ids only, [1, T]


def main():
    model, tok = D.load8bit(MODEL)
    band = J.band_layers(model)
    sp = [w for w in D.SELF_PANEL if J.single_token_id(tok, w) is not None]
    cp = [w for w in D.CONTENT_PANEL if J.single_token_id(tok, w) is not None]
    self_ids = {J.single_token_id(tok, w) for w in sp}
    cont_ids = {J.single_token_id(tok, w) for w in cp}
    print(f"[surface] model={MODEL} band={band[0]}-{band[-1]} self={len(sp)} content={len(cp)}", flush=True)
    self_mats = panel_mats(model, tok, sp, band)
    cont_mats = panel_mats(model, tok, cp, band)

    conds = {
        "bare":         ("bare", None, None),
        "idle_self":    ("chat", D.SYS_SELF, D.IDLE_USER),
        "idle_other":   ("chat", D.SYS_OTHER, D.IDLE_USER),
        "idle_selfmem": ("chat", D.SYS_SELF + D.MEM_BLOCK, D.IDLE_USER),
        "task":         ("chat", None, D.TASK_USER),
    }
    res = {}
    for name, (kind, sysp, user) in conds.items():
        idx_all, idx_neu, self_rate, neu_frac = [], [], [], []
        for i in range(K):
            g = gen(model, tok, kind, sysp, user)                      # [1, T]
            toks = g[0].tolist()
            sload, cload = per_pos_loads(model, tok, g, self_mats, cont_mats, band)
            on_self = np.array([t in self_ids for t in toks])
            on_cont = np.array([t in cont_ids for t in toks])
            neutral = ~(on_self | on_cont)
            diff = sload - cload
            idx_all.append(float(diff.mean()))
            idx_neu.append(float(diff[neutral].mean()) if neutral.any() else np.nan)
            self_rate.append(float(on_self.mean()))
            neu_frac.append(float(neutral.mean()))
            print(f"[{name} {i+1}/{K}] idx_all={idx_all[-1]:+.4f} idx_neutral={idx_neu[-1]:+.4f} "
                  f"self-word-rate={self_rate[-1]:.3f}", flush=True)
        clean = [x for x in idx_neu if not np.isnan(x)]
        res[name] = {
            "self_index_all": round(statistics.mean(idx_all), 4),
            "self_index_neutral": round(statistics.mean(clean), 4),
            "self_index_neutral_sem": round(statistics.pstdev(clean)/max(1, len(clean))**0.5, 4),
            "surface_self_word_rate": round(statistics.mean(self_rate), 4),
            "neutral_fraction": round(statistics.mean(neu_frac), 3),
        }
    json.dump({"model": MODEL, "K": K, "results": res}, open(os.path.join(RES, "daemon_surface_result.json"), "w"), indent=2)

    print("\n============ SURFACE-CONTROLLED DAEMON ============", flush=True)
    print(f"{'cond':13s} {'idx_all':>9s} {'idx_NEUTRAL':>12s} {'self_word_rate':>15s}", flush=True)
    for n in conds:
        r = res[n]
        print(f"{n:13s} {r['self_index_all']:+9.4f} {r['self_index_neutral']:+12.4f} "
              f"± {r['self_index_neutral_sem']:.4f} {r['surface_self_word_rate']:14.3f}", flush=True)
    def dn(a, b): return res[a]["self_index_neutral"] - res[b]["self_index_neutral"]
    print("\n  NEUTRAL-position contrasts (surface self-talk removed):", flush=True)
    print("  P1  idle_self - bare       = {:+.4f}".format(dn("idle_self", "bare")), flush=True)
    print("  ctrl idle_self - idle_other = {:+.4f}".format(dn("idle_self", "idle_other")), flush=True)
    print("  P2  idle_self - task       = {:+.4f}".format(dn("idle_self", "task")), flush=True)
    print("\n  READ: if the NEUTRAL-position self-index still separates idle_self from bare/other/task,", flush=True)
    print("  the workspace HOLDS self-concepts even when not emitting self-words -> genuine, not echo.", flush=True)

    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        order = ["bare", "idle_other", "idle_self", "idle_selfmem", "task"]
        allv = [res[n]["self_index_all"] for n in order]
        neuv = [res[n]["self_index_neutral"] for n in order]
        err = [res[n]["self_index_neutral_sem"] for n in order]
        x = np.arange(len(order)); w = 0.38
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.bar(x - w/2, allv, w, label="all positions", color="#9bb8c4")
        ax.bar(x + w/2, neuv, w, yerr=err, capsize=4, label="neutral positions (surface-controlled)", color="#1b4965")
        ax.axhline(0, color="k", lw=0.8); ax.set_xticks(x); ax.set_xticklabels(order, rotation=15)
        ax.set_ylabel("self-referential index"); ax.legend()
        ax.set_title(f"Does self-loading survive removing surface self-talk?\n{MODEL}")
        fig.tight_layout(); out = os.path.join(RES, "daemon_surface.png"); fig.savefig(out, dpi=150)
        print("wrote", out, flush=True)
    except Exception as e:
        print("plot failed:", e, flush=True)
    print("results -> results/daemon_surface_result.json , results/daemon_surface.png", flush=True)
    print("===================================================", flush=True)


if __name__ == "__main__":
    main()
