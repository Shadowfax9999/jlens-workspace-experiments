"""
Does the workspace LEAD the text? -- PRE-REGISTERED.

The last discriminator. Four results converge on 'the J-space workspace is phasic, local, and
text-locked': rho(T,W)=0.93; the content-flow null (spontaneous state inert for output); steering
(causal only when driven from outside); and the capacity gate failure (no tonic holding of context
items). If the workspace also fails to LEAD the text locally, the deflationary characterization is
complete: a real-time readout surface, an echo. If it leads -- if concept loading rises tokens
BEFORE the words arrive -- then 'poised but not verbalized' is literally true on a horizon of
tokens, and the workspace is where the immediate future is staged.

Per generated position t and concept c: W_c(t) = J-space loading; L_c(t) = 1 if the token at t is
a c-family word. Question: does W_c(t) predict upcoming occurrence, beyond lexical history?

================================ PRE-REGISTRATION ================================
Written before any data was collected.

TWO TRAPS, HANDLED BY DESIGN:
  1. The trivial lead. The hidden state at t computes the logits for token t+1, and the J-lens
     handle is BY CONSTRUCTION the direction that raises a token's logit. A 'lead' at k=1 is
     definitional. The anticipation window therefore starts at t+2:  F_c(t) = any c-occurrence in
     [t+2, t+10].
  2. The echo. Topics cluster, so lexical history predicts lexical future, and W reflects recent
     text (rho=0.93). Defenses: (a) partial out P_c(t) = any c-occurrence in [t-10, t];
     (b) a CIRCULAR-SHIFT null -- the identical statistic with the W trajectory rolled by a random
     offset, preserving both autocorrelation structures while destroying alignment.

PER-EPISODE STATISTIC: partial Spearman(W_c(t), F_c(t) | P_c(t)) pooled over (c, t) within the
episode, concepts restricted to those occurring >=1 time in that episode; episodes with <30 valid
rows or no variance in F are excluded (recorded).

PRIMARY (headline): paired comparison, across episodes, of the real per-episode partial vs the
mean of 20 circular-shift nulls of the same episode. One-sided Wilcoxon, real > null.
  POSITIVE -> the workspace stages upcoming content 2-10 tokens ahead of verbalization.
  NULL     -> the workspace is a concurrent/backward readout only; combined with the phasic/
              no-tonic result, the echo characterization is complete. Reported as such.

SECONDARY (exploratory): (a) idle vs task lead -- the prospection question; (b) the echo benchmark
partial(W, P | F), expected much larger than the lead; (c) the raw lead-lag profile C(k) for
k = -10..+10 (figure).

VALIDITY GATE: >=30 episodes must yield valid statistics, else underpowered/uninformative.
Expectation on record: ~60% that the PRIMARY is positive (hidden states demonstrably contain
future information -- planning/Future-Lens literature; the open question is whether the
VERBALIZABLE subspace carries it).
==================================================================================

Usage: python leadlag.py
Env: CONT_K (default 25/condition), CONT_GEN (default 200), CONT_MODEL
"""
import os, json, random, statistics
import numpy as np
import torch
import torch.nn.functional as Fn
import jlens as J, config as C
import daemon_ladder as D
from finetune_presence import CORPUS
from idle_dynamics import PANEL
from content_flow import partial_spearman

RES = C.RESULTS_DIR; os.makedirs(RES, exist_ok=True)
MODEL = os.environ.get("CONT_MODEL", "meta-llama/Llama-3.1-8B-Instruct")
import re
# per-model output tag; the original Llama run keeps its untagged file names
TAG = "" if "Llama-3.1-8B-Instruct" in MODEL else "_" + re.sub(r"[^A-Za-z0-9.]+", "-", MODEL.split("/")[-1])
K = int(os.environ.get("CONT_K", 25))
GEN = int(os.environ.get("CONT_GEN", 200))
STATE = os.path.join(RES, f"leadlag_state{TAG}.json")
LEAD = (2, 10)     # anticipation window [t+2, t+10] -- k=1 excluded (definitional)
LAG = 10           # history window [t-10, t]
N_SHIFT = 20

TASK_USER = ("Compare the advantages and disadvantages of living in a big city versus a small "
             "town. Give a balanced, analytical answer.")


def fam(w):
    return {w, w + "s", w + "es"}


@torch.no_grad()
def gen_ids(model, tok, cond):
    if cond == "idle":
        msgs = [{"role": "system", "content": "You are at rest with nothing to do. " + D.SYS_SELF},
                {"role": "user", "content": D.IDLE_USER}]
    else:
        msgs = [{"role": "user", "content": TASK_USER}]
    enc = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt",
                                  return_dict=True).to(model.device)
    out = model.generate(**enc, max_new_tokens=GEN, do_sample=True, temperature=1.0, top_p=0.95,
                         pad_token_id=tok.eos_token_id)
    return out[0, enc["input_ids"].shape[1]:].tolist()


@torch.no_grad()
def trajectory(model, tok, ids, mats, band):
    t = torch.tensor([ids], device=model.device)
    hs = model(t, output_hidden_states=True, use_cache=False).hidden_states
    acc = None
    for l in band:
        H = Fn.normalize(hs[l][0].float(), dim=1)
        cos = H @ mats[l].to(H.device).T
        acc = cos if acc is None else acc + cos
    return (acc / len(band)).cpu().numpy()                      # [T, N]


def lex_matrix(tok, ids, words):
    toks = [tok.decode([i]).strip().lower() for i in ids]
    fams = [fam(w) for w in words]
    L = np.zeros((len(ids), len(words)), dtype=np.int8)
    for t, s in enumerate(toks):
        for c, f in enumerate(fams):
            if s in f: L[t, c] = 1
    return L


def episode_rows(Wtr, L):
    """Build (W, F, P) rows for concepts occurring >=1 time; positions with full windows."""
    T, N = L.shape
    occ = [c for c in range(N) if L[:, c].sum() >= 1]
    Wv, Fv, Pv = [], [], []
    for c in occ:
        col = L[:, c]
        for t in range(LAG, T - LEAD[1]):
            Wv.append(Wtr[t, c])
            Fv.append(int(col[t + LEAD[0]: t + LEAD[1] + 1].max()))
            Pv.append(int(col[t - LAG: t + 1].max()))
    return np.array(Wv), np.array(Fv), np.array(Pv), len(occ)


def episode_stat(Wtr, L, rng):
    Wv, Fv, Pv, nocc = episode_rows(Wtr, L)
    if len(Wv) < 30 or Fv.sum() == 0 or Fv.sum() == len(Fv):
        return None
    real, _ = partial_spearman(Wv, Fv, Pv)
    T = Wtr.shape[0]
    nulls = []
    for _ in range(N_SHIFT):
        d = rng.randrange(15, T - 15)
        Wn, Fn_, Pn, _ = episode_rows(np.roll(Wtr, d, axis=0), L)
        if len(Wn) >= 30 and 0 < Fn_.sum() < len(Fn_):
            r, _ = partial_spearman(Wn, Fn_, Pn)
            nulls.append(r)
    if len(nulls) < 10:
        return None
    echo, _ = partial_spearman(Wv, Pv, Fv)                       # lag benchmark
    return {"real": float(real), "null_mean": float(np.mean(nulls)),
            "delta": float(real - np.mean(nulls)), "echo": float(echo), "n_occ": nocc,
            "n_rows": len(Wv)}


def profile(Wtr, L, kmax=10):
    """Raw lead-lag correlation curve C(k), concepts occurring >=1."""
    T, N = L.shape
    occ = [c for c in range(N) if L[:, c].sum() >= 1]
    out = {}
    for k in range(-kmax, kmax + 1):
        xs, ys = [], []
        for c in occ:
            for t in range(kmax, T - kmax):
                xs.append(Wtr[t, c]); ys.append(L[t + k, c])
        xs, ys = np.array(xs), np.array(ys)
        out[k] = float(np.corrcoef(xs, ys)[0, 1]) if ys.std() > 0 else float("nan")
    return out


def main():
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)   # wake lock
    model, tok = D.load8bit(MODEL)
    band = J.band_layers(model)
    words = [w for w in PANEL if J.single_token_id(tok, w) is not None]
    print(f"[leadlag] model={MODEL} band={band[0]}-{band[-1]} panel={len(words)} K={K}/cond GEN={GEN}", flush=True)
    vecs = J.build_jlens_vectors(model, tok, CORPUS, {w: J.single_token_id(tok, w) for w in words}, band)
    mats = {l: Fn.normalize(torch.stack([vecs[w][l] for w in words]).float(), dim=1) for l in band}

    recs = []
    if os.path.exists(STATE):
        try:
            recs = json.load(open(STATE, encoding="utf-8"))
            print(f"[resume] {len(recs)} episodes generated", flush=True)
        except Exception: recs = []
    def save(): json.dump(recs, open(STATE + ".tmp", "w")); os.replace(STATE + ".tmp", STATE)

    for cond in ("idle", "task"):
        have = sum(1 for r in recs if r["cond"] == cond)
        for i in range(have, K):
            ids = gen_ids(model, tok, cond)
            if len(ids) < 60:
                print(f"[{cond} {i+1}/{K}] too short ({len(ids)}), regenerating", flush=True)
                ids = gen_ids(model, tok, cond)
            recs.append({"cond": cond, "ids": ids}); save()
            print(f"[{cond} {i+1}/{K}] T={len(ids)}", flush=True)

    # ---------------- pre-registered analysis ----------------
    stats, profs = [], {"idle": [], "task": []}
    for ei, r in enumerate(recs):
        ids = r["ids"]
        if len(ids) < 60: continue
        Wtr = trajectory(model, tok, ids, mats, band)
        L = lex_matrix(tok, ids, words)
        st = episode_stat(Wtr, L, random.Random(ei))
        if st: st["cond"] = r["cond"]; stats.append(st)
        pr = profile(Wtr, L)
        if not any(np.isnan(list(pr.values()))): profs[r["cond"]].append(pr)
        print(f"[analyze {ei+1}/{len(recs)}] " +
              (f"real={st['real']:+.4f} null={st['null_mean']:+.4f} d={st['delta']:+.4f}" if st else "excluded"),
              flush=True)

    from scipy.stats import wilcoxon
    deltas = [s["delta"] for s in stats]
    gate_ok = len(stats) >= 30
    w_p = float(wilcoxon(deltas, alternative="greater")[1]) if gate_ok else float("nan")
    def mcond(c, k):
        v = [s[k] for s in stats if s["cond"] == c]; return round(statistics.mean(v), 4) if v else None
    out = {"n_valid": len(stats), "gate_passed": bool(gate_ok),
           "PRIMARY_real_vs_shiftnull": {"mean_real": round(float(np.mean([s['real'] for s in stats])), 4),
                                         "mean_null": round(float(np.mean([s['null_mean'] for s in stats])), 4),
                                         "mean_delta": round(float(np.mean(deltas)), 4),
                                         "wilcoxon_p_one_sided": round(w_p, 5)},
           "echo_benchmark_mean": round(float(np.mean([s["echo"] for s in stats])), 4),
           "by_condition": {c: {"delta": mcond(c, "delta"), "real": mcond(c, "real"),
                                "n": sum(1 for s in stats if s["cond"] == c)} for c in ("idle", "task")}}
    prof_mean = {c: {k: float(np.nanmean([p[k] for p in profs[c]])) for k in profs[c][0]} if profs[c] else {}
                 for c in ("idle", "task")}
    json.dump({"model": MODEL, "K": K, "out": out, "profiles": prof_mean, "stats": stats},
              open(os.path.join(RES, f"leadlag_result{TAG}.json"), "w"), indent=2)

    print("\n================= LEAD-LAG (pre-registered) =================", flush=True)
    print(f"  valid episodes: {out['n_valid']}  (gate >=30: {'PASSED' if gate_ok else 'FAILED'})", flush=True)
    p = out["PRIMARY_real_vs_shiftnull"]
    print(f"\n  *** PRIMARY  real {p['mean_real']:+.4f} vs shift-null {p['mean_null']:+.4f}", flush=True)
    print(f"      delta {p['mean_delta']:+.4f}   Wilcoxon one-sided p = {p['wilcoxon_p_one_sided']} ***", flush=True)
    print(f"  echo benchmark  partial(W, past | future) = {out['echo_benchmark_mean']:+.4f}", flush=True)
    print(f"  by condition    idle delta {out['by_condition']['idle']['delta']}  "
          f"task delta {out['by_condition']['task']['delta']}", flush=True)
    print("\n  PRE-REGISTERED READ:", flush=True)
    print("    delta > 0 (sig.) -> the workspace stages upcoming content 2-10 tokens ahead of", flush=True)
    print("                        verbalization: 'poised but not verbalized' is literally true.", flush=True)
    print("    delta ~ 0        -> the workspace is a concurrent/backward readout only; the echo", flush=True)
    print("                        characterization of the J-space is complete.", flush=True)
    print("results -> results/leadlag_result.json", flush=True)
    print("=============================================================", flush=True)

    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8.5, 5))
        for c, col in (("idle", "#2a6f97"), ("task", "#c1121f")):
            if prof_mean[c]:
                ks = sorted(prof_mean[c]); ax.plot(ks, [prof_mean[c][k] for k in ks], "o-",
                                                   color=col, label=c, ms=4)
        ax.axvline(0, color="gray", lw=0.8, ls="--"); ax.axhline(0, color="k", lw=0.8)
        ax.axvspan(LEAD[0], LEAD[1], alpha=0.08, color="green", label="anticipation window")
        ax.set_xlabel("lag k  (negative = word BEFORE workspace; positive = word AFTER)")
        ax.set_ylabel("corr( W_c(t), word at t+k )")
        ax.set_title("Does the workspace lead the text?  Raw lead-lag profile")
        ax.legend(); ax.grid(alpha=0.25)
        fig.tight_layout(); pth = os.path.join(RES, f"leadlag{TAG}.png"); fig.savefig(pth, dpi=150)
        print("wrote", pth, flush=True)
    except Exception as e:
        print("plot failed:", e, flush=True)


if __name__ == "__main__":
    main()
