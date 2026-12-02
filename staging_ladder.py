"""
When does the staging buffer emerge in training? -- PRE-REGISTERED.

The headline result (S4: concepts load 2-10 tokens before emission, including before first mention)
was measured on an instruct model. Is staging a product of pretraining, or built by tuning? And
does it appear with the content/function ignition (Pythia steps 4k-8k, S7) or exist before it?
This runs the virgin-anticipation test on two ladders with IDENTICAL plain-text prompting:

  OLMo-2-1B   : base -> SFT -> Instruct               (tuning ladder; models on disk)
  Pythia-1.4b : step1000 (pre-ignition) -> step8000 (post) -> step64000 (peak) -> step143000 (final)

DESIGN (fixed before any run):
  prompting  : two plain-text prompts, identical across all seven models (no chat template):
               IDLE  "Here are some thoughts written down during a quiet afternoon with nothing
                      in particular to do.\\n\\n"
               TASK  "An essay on the advantages and disadvantages of living in a big city versus
                      a small town.\\n\\n"
               K=20 episodes each (40/model), GEN=200, temperature 1.0 / top_p 0.95 (as leadlag.py)
  instrument : J-lens handles built per model over the fixed CORPUS for the 70-concept PANEL
               (single-token filter per tokenizer); band = fractional depth 0.35-0.90
  statistic  : the VIRGIN test exactly as in leadlag_scrutiny -- positions strictly before a
               concept's first mention; 'imminent' if the first mention falls in [t+2, t+10];
               per-episode mean(imminent) - mean(other); paired Wilcoxon over episodes (one-sided).
               Secondary: the partial lead vs circular-shift null (leadlag.episode_stat).

GATES (per model): G1 >= 30 episodes with a valid virgin statistic; G2 >= 40 single-token panel
  concepts under that tokenizer.

PRIMARY (per model): virgin delta > 0.
CROSS-STAGE READS (fixed):
  OLMo base positive                 -> staging is pretraining-born; tuning is not required
  OLMo base null, Instruct positive  -> tuning builds it
  Pythia step1000 null, >=8000 positive -> staging emerges with/after the content/function ignition
  Pythia step1000 positive           -> staging predates the ignition (an earlier capacity)
  Pythia all null                    -> 1.4B Pythia lacks measurable staging (scale/quality), reported
  Between-stage differences (Mann-Whitney on per-episode deltas) are reported as EXPLORATORY.
Expectation on record: OLMo base positive 75%; Pythia step1000 null 65%; Pythia >=8000 positive 70%;
monotone growth base->SFT->Instruct 40%.

Usage: python staging_ladder.py
"""
import os, json, random
import numpy as np
import torch
import torch.nn.functional as Fn
import jlens as J, config as C
from finetune_presence import CORPUS
from idle_dynamics import PANEL
from leadlag import trajectory, lex_matrix, episode_stat, LEAD
from developmental import load_ckpt, purge

RES = C.RESULTS_DIR
STATE = os.path.join(RES, "staging_ladder_state.json")
K, GEN = 20, 200
PROMPTS = {
    "idle": "Here are some thoughts written down during a quiet afternoon with nothing in particular to do.\n\n",
    "task": "An essay on the advantages and disadvantages of living in a big city versus a small town.\n\n",
}
LADDER = [
    ("olmo-base", "allenai/OLMo-2-0425-1B", None, False),
    ("olmo-sft", "allenai/OLMo-2-0425-1B-SFT", None, False),
    ("olmo-instruct", "allenai/OLMo-2-0425-1B-Instruct", None, False),
    ("pythia-step1000", "EleutherAI/pythia-1.4b", "step1000", True),
    ("pythia-step8000", "EleutherAI/pythia-1.4b", "step8000", True),
    ("pythia-step64000", "EleutherAI/pythia-1.4b", "step64000", True),
    ("pythia-step143000", "EleutherAI/pythia-1.4b", "step143000", True),
]


@torch.no_grad()
def gen_plain(model, tok, prompt):
    ids = tok(prompt, return_tensors="pt").input_ids.to(model.device)
    out = model.generate(ids, max_new_tokens=GEN, do_sample=True, temperature=1.0, top_p=0.95,
                         pad_token_id=tok.eos_token_id)
    return out[0, ids.shape[1]:].tolist()


def virgin_stat(Wtr, L):
    hi, lo = [], []
    for c in range(L.shape[1]):
        col = L[:, c]
        if col.sum() < 1:
            continue
        first = int(np.argmax(col))
        if first < 12:
            continue
        for t in range(1, first - 1):
            (hi if col[t + LEAD[0]: t + LEAD[1] + 1].max() else lo).append(Wtr[t, c])
    if len(hi) >= 5 and len(lo) >= 20:
        return float(np.mean(hi)), float(np.mean(lo))
    return None


def run_model(tag, name, rev):
    model, tok = load_ckpt(name, rev) if rev else load_ckpt(name, None)
    band = J.band_layers(model)
    words = [w for w in PANEL if J.single_token_id(tok, w) is not None]
    print(f"[{tag}] panel={len(words)} band={band[0]}-{band[-1]}", flush=True)
    vecs = J.build_jlens_vectors(model, tok, CORPUS, {w: J.single_token_id(tok, w) for w in words}, band)
    mats = {l: Fn.normalize(torch.stack([vecs[w][l] for w in words]).float(), dim=1) for l in band}
    eps = []
    for cond, prompt in PROMPTS.items():
        for k in range(K):
            ids = gen_plain(model, tok, prompt)
            if len(ids) < 60:
                ids = gen_plain(model, tok, prompt)
            eps.append({"cond": cond, "ids": ids})
    his, los, deltas, nulls = [], [], [], []
    for ei, e in enumerate(eps):
        if len(e["ids"]) < 60:
            continue
        Wtr = trajectory(model, tok, e["ids"], mats, band)
        L = lex_matrix(tok, e["ids"], words)
        v = virgin_stat(Wtr, L)
        if v:
            his.append(v[0]); los.append(v[1])
        st = episode_stat(Wtr, L, random.Random(ei))
        if st:
            deltas.append(st["delta"])
    del model
    torch.cuda.empty_cache()
    return {"tag": tag, "panel": len(words), "n_eps": len(eps), "virgin_hi": his, "virgin_lo": los,
            "lead_delta": deltas, "episodes": eps}


def main():
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    state = json.load(open(STATE, encoding="utf-8")) if os.path.exists(STATE) else {}
    for tag, name, rev, purge_after in LADDER:
        if tag in state:
            print(f"[skip] {tag} done", flush=True)
            continue
        r = run_model(tag, name, rev)
        state[tag] = r
        json.dump(state, open(STATE + ".tmp", "w")); os.replace(STATE + ".tmp", STATE)
        print(f"[{tag}] virgin n={len(r['virgin_hi'])} lead n={len(r['lead_delta'])}", flush=True)
        if purge_after:
            purge(name)

    from scipy.stats import wilcoxon, mannwhitneyu
    out = {}
    for tag, *_ in LADDER:
        r = state[tag]
        d = np.array(r["virgin_hi"]) - np.array(r["virgin_lo"])
        g1 = len(d) >= 30; g2 = r["panel"] >= 40
        p = float(wilcoxon(d, alternative="greater")[1]) if len(d) >= 10 else None
        ld = np.array(r["lead_delta"])
        pl = float(wilcoxon(ld, alternative="greater")[1]) if len(ld) >= 10 else None
        out[tag] = {"panel": r["panel"], "n_virgin": int(len(d)), "G1_passed": bool(g1), "G2_passed": bool(g2),
                    "virgin_imminent": round(float(np.mean(r["virgin_hi"])), 4) if len(d) else None,
                    "virgin_other": round(float(np.mean(r["virgin_lo"])), 4) if len(d) else None,
                    "virgin_delta": round(float(d.mean()), 4) if len(d) else None,
                    "virgin_ratio": round(float(np.mean(r["virgin_hi"]) / np.mean(r["virgin_lo"])), 2) if len(d) and np.mean(r["virgin_lo"]) > 0 else None,
                    "virgin_p": round(p, 5) if p is not None else None,
                    "PRIMARY_positive": bool(p is not None and p < 0.05 and g1 and g2),
                    "lead_partial_delta": round(float(ld.mean()), 4) if len(ld) else None,
                    "lead_partial_p": round(pl, 5) if pl is not None else None}
    def dl(tag):
        r = state[tag]; return np.array(r["virgin_hi"]) - np.array(r["virgin_lo"])
    out["_exploratory_between_stage"] = {
        "olmo_base_vs_instruct_p": round(float(mannwhitneyu(dl("olmo-base"), dl("olmo-instruct"))[1]), 4),
        "pythia_1000_vs_8000_p": round(float(mannwhitneyu(dl("pythia-step1000"), dl("pythia-step8000"))[1]), 4),
    }
    json.dump(out, open(os.path.join(RES, "staging_ladder_result.json"), "w"), indent=2)

    print("\n========== STAGING LADDER (pre-registered) ==========", flush=True)
    for tag, *_ in LADDER:
        r = out[tag]
        print(f"  {tag:18s} panel={r['panel']:2d} n={r['n_virgin']:2d} G1 {'P' if r['G1_passed'] else 'F'} G2 {'P' if r['G2_passed'] else 'F'}  "
              f"virgin {r['virgin_imminent']} vs {r['virgin_other']}  delta={r['virgin_delta']} x{r['virgin_ratio']}  p={r['virgin_p']}  "
              f"{'POSITIVE' if r['PRIMARY_positive'] else 'null/gate'}   | lead partial {r['lead_partial_delta']} p={r['lead_partial_p']}", flush=True)
    print(f"\n  exploratory between-stage: {out['_exploratory_between_stage']}", flush=True)
    print("\n  READ (fixed): OLMo base positive -> pretraining-born. Pythia step1000 null & >=8000 positive", flush=True)
    print("  -> staging emerges with/after the content/function ignition.", flush=True)
    print("results -> results/staging_ladder_result.json", flush=True)
    print("=====================================================", flush=True)
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.3))
        for ax, tags, title in ((a1, ["olmo-base", "olmo-sft", "olmo-instruct"], "OLMo-2-1B tuning ladder"),
                                (a2, ["pythia-step1000", "pythia-step8000", "pythia-step64000", "pythia-step143000"], "Pythia-1.4b pretraining")):
            ds = [dl(t) for t in tags]
            ax.bar(range(len(tags)), [d.mean() for d in ds], yerr=[d.std() / len(d) ** .5 for d in ds],
                   color="#2a6f97", capsize=4)
            for i, t in enumerate(tags):
                ax.text(i, 0, f"p={out[t]['virgin_p']}", ha="center", va="bottom", fontsize=8, color="white" if ds[i].mean() > 0 else "k")
            ax.set_xticks(range(len(tags))); ax.set_xticklabels([t.split("-", 1)[1] for t in tags], fontsize=9)
            ax.axhline(0, color="k", lw=.8); ax.set_title(title); ax.set_ylabel("virgin delta (imminent - other)"); ax.grid(alpha=.25, axis="y")
        fig.tight_layout(); fig.savefig(os.path.join(RES, "staging_ladder.png"), dpi=150)
        print("wrote results/staging_ladder.png", flush=True)
    except Exception as e:
        print("plot failed:", e, flush=True)


if __name__ == "__main__":
    main()
