"""
Idle J-space dynamics — the "default mode" of the workspace.

Every J-space study so far watches the workspace during a TASK. This asks what the workspace
does at REST: during unconditioned (BOS / weight-prior) generation, the LLM analogue of
resting-state / mind-wandering. We track the J-space *state at every generated position* — the
presence vector over a concept panel — and characterize its trajectory dynamics, then contrast
idle vs task generation.

Metrics (per condition, over all position-vectors):
  - participation ratio (effective dimensionality) — low = attractor-like, high = diffuse
  - temporal autocorrelation of the presence vector — slow decay = inertia (a DMN signature)
  - recurrence rate — does the trajectory revisit a small set of states (attractors)?
Contrast: idle vs task on all three. Plot: PCA attractor map of the idle trajectory + autocorr.

Reuses the J-lens machinery (jlens.py). Model default: Llama-3.1-8B (base = cleanest resting
state). Env: CONT_NIDLE, CONT_NTASK, CONT_GENLEN, CONT_MAXPANEL for smoke tests.
"""
import os, sys, json
import numpy as np
import torch
import jlens as J, config as C
from finetune_presence import CORPUS

RES = C.RESULTS_DIR
os.makedirs(RES, exist_ok=True)

MODEL = os.environ.get("CONT_MODEL", "meta-llama/Llama-3.1-8B")
N_IDLE  = int(os.environ.get("CONT_NIDLE", 10))
N_TASK  = int(os.environ.get("CONT_NTASK", 10))
GEN_LEN = int(os.environ.get("CONT_GENLEN", 160))
TASK_PROMPT = ("Compare the advantages and disadvantages of living in a big city versus a "
               "small town. Give a balanced, analytical answer.")

# diverse single-token content panel (concrete/abstract nouns, verbs, adjectives across domains);
# non-single-token ones are dropped at load. These are the "coordinates" of the workspace.
PANEL = """
river mountain city house dog tree ocean fire stone bird road garden machine book door window
forest star child music money power time love fear justice science war death hope truth order
mind nature history future art light water blood dream memory language body world god number
run build break grow think fight travel create learn escape dark bright cold ancient wild
silent empty golden distant strange sacred violent gentle
""".split()


def load8bit(name):
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    tok = AutoTokenizer.from_pretrained(name)
    big = any(s in name for s in ("8B", "7B"))
    kw = dict(device_map="auto")
    kw["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True) if big else {}
    if not big: kw["dtype"] = torch.bfloat16; kw.pop("quantization_config", None)
    model = AutoModelForCausalLM.from_pretrained(name, **kw)
    model.eval()
    for p in model.parameters(): p.requires_grad_(False)
    return model, tok


def panel_handles(model, tok, band):
    words = [w for w in PANEL if J.single_token_id(tok, w) is not None]
    maxp = int(os.environ.get("CONT_MAXPANEL", len(words)))
    words = words[:maxp]
    term_ids = {w: J.single_token_id(tok, w) for w in words}
    vecs = J.build_jlens_vectors(model, tok, CORPUS, term_ids, band)
    # reorganize -> per band-layer matrix of unit handles: L2-normalized (N, d)
    layer_mats = {}
    for l in band:
        M = torch.stack([vecs[w][l] for w in words]).float()          # (N, d)
        layer_mats[l] = torch.nn.functional.normalize(M, dim=1)
    return words, layer_mats


@torch.no_grad()
def presence_trajectory(model, tok, ids, layer_mats, band):
    """Return [T, N]: per-position mean-over-band cosine of activations with each concept handle."""
    out = model(ids, output_hidden_states=True, use_cache=False)
    hs = out.hidden_states
    acc = None
    for l in band:
        H = torch.nn.functional.normalize(hs[l][0].float(), dim=1)     # (T, d)
        cos = H @ layer_mats[l].to(H.device).T                          # (T, N)
        acc = cos if acc is None else acc + cos
    return (acc / len(band)).cpu().numpy()                             # (T, N)


@torch.no_grad()
def gen_ids(model, tok, prompt=None):
    if prompt is None:                                                 # idle: pure BOS / unconditional
        ids = torch.tensor([[tok.bos_token_id]], device=model.device)
    else:
        ids = tok(prompt, return_tensors="pt").input_ids.to(model.device)
    out = model.generate(ids, max_new_tokens=GEN_LEN, do_sample=True, temperature=1.0,
                         top_p=0.95, pad_token_id=tok.eos_token_id)
    return out[:, ids.shape[1]:]                                       # only the generated part


# -------- dynamics metrics --------
def participation_ratio(X):
    """Effective dimensionality of the trajectory (X: [samples, dims]). 1..dims."""
    Xc = X - X.mean(0, keepdims=True)
    cov = np.cov(Xc.T)
    ev = np.linalg.eigvalsh(cov); ev = ev[ev > 0]
    return float((ev.sum()**2) / (ev**2).sum()) if len(ev) else float("nan")

def autocorr(trajs, maxlag=30):
    """Mean cosine similarity between presence vectors lag apart, within trajectories."""
    out = []
    for lag in range(1, maxlag + 1):
        sims = []
        for T in trajs:
            if T.shape[0] <= lag: continue
            a = T[:-lag]; b = T[lag:]
            na = np.linalg.norm(a, axis=1); nb = np.linalg.norm(b, axis=1)
            m = (na > 0) & (nb > 0)
            if m.any(): sims.append(np.mean(np.sum(a[m]*b[m],1)/(na[m]*nb[m])))
        out.append(float(np.mean(sims)) if sims else float("nan"))
    return out

def recurrence_rate(X, quantile=0.1):
    """Fraction of position-pairs closer than the `quantile` distance threshold."""
    from scipy.spatial.distance import pdist
    d = pdist(X)
    if len(d) == 0: return float("nan")
    thr = np.quantile(d, quantile)
    return float(np.mean(d < thr))


def main():
    npz = os.path.join(RES, "idle_trajs.npz")
    model, tok = load8bit(MODEL)
    band = J.band_layers(model)
    print(f"[idle] model={MODEL} band={band[0]}-{band[-1]}", flush=True)
    words, layer_mats = panel_handles(model, tok, band)
    print(f"[idle] panel = {len(words)} single-token concepts", flush=True)

    conds = {"idle": (N_IDLE, None), "task": (N_TASK, TASK_PROMPT)}
    trajs = {"idle": [], "task": []}
    for cond, (n, prompt) in conds.items():
        for i in range(n):
            ids = gen_ids(model, tok, prompt)
            P = presence_trajectory(model, tok, ids, layer_mats, band)
            trajs[cond].append(P)
            print(f"[{cond} {i+1}/{n}] T={P.shape[0]}", flush=True)
    np.savez(npz, **{f"{c}_{i}": t for c in trajs for i, t in enumerate(trajs[c])})

    # analysis
    res = {"model": MODEL, "panel": words, "gen_len": GEN_LEN}
    for cond in ("idle", "task"):
        allpos = np.vstack(trajs[cond])
        res[cond] = {
            "n_traj": len(trajs[cond]), "n_positions": int(allpos.shape[0]),
            "participation_ratio": round(participation_ratio(allpos), 2),
            "n_dims": allpos.shape[1],
            "recurrence_rate": round(recurrence_rate(allpos), 4),
            "autocorr": [round(x, 4) for x in autocorr(trajs[cond])],
        }
    json.dump(res, open(os.path.join(RES, "idle_result.json"), "w"), indent=2)

    print("\n============ IDLE J-SPACE DYNAMICS ============", flush=True)
    for cond in ("idle", "task"):
        r = res[cond]
        print(f"{cond:5s}: eff.dim (PR) {r['participation_ratio']:.2f} / {r['n_dims']}   "
              f"recurrence {r['recurrence_rate']:.3f}   autocorr[lag1]={r['autocorr'][0]:.3f} "
              f"[lag10]={r['autocorr'][9]:.3f}", flush=True)
    print("READ: lower PR + higher recurrence + slower autocorr decay = more ATTRACTOR-like /", flush=True)
    print("higher-inertia workspace. Idle vs task difference = the workspace has a 'default mode'.", flush=True)

    # plot: PCA attractor map of idle + autocorr curves
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        allidle = np.vstack(trajs["idle"])
        Xc = allidle - allidle.mean(0)
        U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.2))
        # attractor map: first idle trajectory in top-2 PCs, colored by time
        t0 = (trajs["idle"][0] - allidle.mean(0)) @ Vt[:2].T
        sc = a1.scatter(t0[:, 0], t0[:, 1], c=np.arange(len(t0)), cmap="viridis", s=18)
        a1.plot(t0[:, 0], t0[:, 1], color="gray", lw=0.5, alpha=0.6)
        a1.set_title("Idle J-space trajectory (one sample, top-2 PCs)\ncolour = position in time")
        a1.set_xlabel("PC1"); a1.set_ylabel("PC2"); fig.colorbar(sc, ax=a1, label="token position")
        a2.plot(range(1, len(res["idle"]["autocorr"])+1), res["idle"]["autocorr"], "o-", color="#2a6f97", label="idle")
        a2.plot(range(1, len(res["task"]["autocorr"])+1), res["task"]["autocorr"], "s--", color="#c1121f", label="task")
        a2.set_xlabel("lag (tokens)"); a2.set_ylabel("presence-vector autocorrelation")
        a2.set_title("Workspace inertia: idle vs task"); a2.legend(); a2.grid(alpha=0.25)
        fig.tight_layout(); out = os.path.join(RES, "idle_dynamics.png"); fig.savefig(out, dpi=150)
        print("wrote", out, flush=True)
    except Exception as e:
        print("plot failed:", e, flush=True)
    print("results -> results/idle_result.json , results/idle_dynamics.png", flush=True)
    print("==============================================", flush=True)


if __name__ == "__main__":
    main()
