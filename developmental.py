"""
Developmental trajectory: WHEN does the content/function J-space split emerge?

The finetuning runs suggested the split is mostly *pretraining*-built in capable models.
This watches it directly: measure the content-vs-function handle separation across a model's
PRETRAINING checkpoints and plot it vs training step. Pythia is ideal — pure pretraining,
ungated, ~150 saved steps.

For each checkpoint (a HuggingFace `revision`): build J-lens handles for a fixed word set
over the fixed corpus, score presence, and compute scale-invariant separation:
  - Cohen's d (content vs function presence)   [std-unit effect size]
  - rank-AUC = P(content handle > function handle)   [0.5 = none, 1.0 = perfect]

Prediction: at step 0 (random init) AUC ≈ 0.5; it rises over training. Gradual vs sharp
onset is the thing we want to see (the emergence literature reports sharp onsets).

Disk: each checkpoint is a full model; we PURGE it after measuring, so only one is on disk
at a time. Resumable: per-step results cached in results/dev_state.json.

Usage: python developmental.py [model] [step,step,...]
  defaults: EleutherAI/pythia-1.4b  0,512,1000,2000,4000,8000,16000,32000,64000,128000,143000
"""
import os, sys, json, shutil, statistics, math
import torch
import jlens as J
from finetune_presence import CORPUS, word_set

import config as C
RES = C.RESULTS_DIR
STATE = os.path.join(RES, "dev_state.json")
os.makedirs(RES, exist_ok=True)

DEFAULT_MODEL = "EleutherAI/pythia-1.4b"
DEFAULT_STEPS = [0, 512, 1000, 2000, 4000, 8000, 16000, 32000, 64000, 128000, 143000]
HUB = os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub")


def load_state():
    if os.path.exists(STATE):
        try: return json.load(open(STATE, encoding="utf-8"))
        except Exception: pass
    return {"model": None, "steps": {}}

def save_state(s):
    tmp = STATE + ".tmp"; json.dump(s, open(tmp, "w", encoding="utf-8"), indent=2); os.replace(tmp, STATE)

def purge(model_name):
    d = os.path.join(HUB, "models--" + model_name.replace("/", "--"))
    shutil.rmtree(d, ignore_errors=True)

def load_ckpt(name, revision):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(name, revision=revision,
                                                 device_map="auto", dtype=torch.bfloat16)
    model.eval()
    for p in model.parameters(): p.requires_grad_(False)
    return model, tok

def separation(model, tok):
    from scipy.stats import mannwhitneyu
    band = J.band_layers(model)
    words = word_set(tok)
    term_ids = {w: J.single_token_id(tok, w) for w in words}
    vecs = J.build_jlens_vectors(model, tok, CORPUS, term_ids, band)
    acc = {w: [] for w in term_ids}
    for txt in CORPUS:
        p = J.presence_on_text(model, tok, txt, vecs, band)
        for w in term_ids: acc[w].append(p[w])
    pres = {w: statistics.mean(v) for w, v in acc.items()}
    c = [pres[w] for w in words if not words[w]["closed_class"]]
    f = [pres[w] for w in words if words[w]["closed_class"]]
    mc, mf = statistics.mean(c), statistics.mean(f)
    sp = math.sqrt((statistics.pvariance(c)*len(c) + statistics.pvariance(f)*len(f)) / (len(c)+len(f)))
    d = (mc - mf) / sp if sp else float("nan")
    u, _ = mannwhitneyu(c, f, alternative="greater")
    auc = u / (len(c) * len(f))
    return {"n_content": len(c), "n_function": len(f), "content_mean": round(mc, 5),
            "function_mean": round(mf, 5), "cohen_d": round(d, 3), "rank_auc": round(auc, 3)}


def plot(model, steps_done):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    xs = sorted(int(s) for s in steps_done)
    auc = [steps_done[str(s)]["rank_auc"] for s in xs]
    dd  = [steps_done[str(s)]["cohen_d"] for s in xs]
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    xp = [max(x, 1) for x in xs]                          # log axis; step0 -> 1
    ax.plot(xp, auc, "o-", color="#2a6f97", label="rank-AUC (content>function)")
    ax.axhline(0.5, ls="--", color="gray", lw=1, label="AUC 0.5 = no separation")
    ax.set_xscale("log"); ax.set_xlabel("pretraining step (log)"); ax.set_ylabel("rank-AUC")
    ax.set_ylim(0.4, 1.0)
    ax2 = ax.twinx(); ax2.plot(xp, dd, "s--", color="#c1121f", alpha=0.7, label="Cohen's d")
    ax2.set_ylabel("Cohen's d (content vs function)")
    ax.set_title(f"Emergence of the content/function J-space split during pretraining\n{model}")
    l1, la1 = ax.get_legend_handles_labels(); l2, la2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, la1 + la2, loc="lower right", fontsize=9)
    ax.grid(True, alpha=0.25, which="both")
    fig.tight_layout(); out = os.path.join(RES, "developmental.png"); fig.savefig(out, dpi=150)
    print("wrote", out, flush=True)


def main():
    model = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_MODEL
    steps = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else DEFAULT_STEPS
    s = load_state()
    if s.get("model") != model:
        s = {"model": model, "steps": {}}
    done = s["steps"]
    for i, step in enumerate(steps):
        if str(step) in done:
            print(f"[step {step}] cached, skipping", flush=True); continue
        rev = f"step{step}"
        print(f"[{i+1}/{len(steps)} step {step}] loading {model}@{rev} ...", flush=True)
        try:
            model_obj, tok = load_ckpt(model, rev)
        except Exception as e:
            print(f"[step {step}] LOAD FAILED: {str(e).splitlines()[0][:140]}", flush=True); continue
        sep = separation(model_obj, tok)
        done[str(step)] = sep; s["steps"] = done; save_state(s)
        print(f"[step {step}] AUC={sep['rank_auc']}  Cohen_d={sep['cohen_d']}  "
              f"(content {sep['content_mean']} vs function {sep['function_mean']})", flush=True)
        del model_obj; torch.cuda.empty_cache()
        purge(model)                                      # bound disk to one checkpoint
    # summary + plot
    xs = sorted(int(k) for k in done)
    print("\n============ DEVELOPMENTAL TRAJECTORY ============", flush=True)
    print(f"{model}   ({len(xs)} checkpoints)", flush=True)
    print(f"{'step':>8s} {'rankAUC':>8s} {'Cohen_d':>8s}", flush=True)
    for x in xs:
        r = done[str(x)]; print(f"{x:8d} {r['rank_auc']:8.3f} {r['cohen_d']:8.3f}", flush=True)
    print("READ: AUC rising from ~0.5 toward ~0.9 over training = the content/function split", flush=True)
    print("is BUILT during pretraining. Sharp jump vs gradual rise tells us how it emerges.", flush=True)
    json.dump({"model": model, "steps": done}, open(os.path.join(RES, "developmental_result.json"), "w"), indent=2)
    try: plot(model, done)
    except Exception as e: print("plot failed:", e, flush=True)
    print("results -> results/developmental_result.json , results/developmental.png", flush=True)
    print("==================================================", flush=True)


if __name__ == "__main__":
    main()
