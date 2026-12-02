"""
Robustness of the daemon control contrast (idle_self - idle_other).

Every daemon result rests on ONE hand-authored self/ocean prompt pair and ONE pair of hand-picked
concept panels. If the effect is an artifact of that wording or those word lists, the whole thread
is fragile. This varies both axes:

  5 PROMPT PARAPHRASES  — different wordings, and a DIFFERENT outward target each time (ocean,
                          forest, city, mountain, weather) so the control isn't tied to "ocean".
  3 PANEL VARIANTS      — three independent self-panel / content-panel pairs with minimal overlap.

Generate once per paraphrase (self + other), then score the same texts with all three panel pairs
-> 5 x 3 = 15 estimates of the control contrast. A robust effect should be positive in nearly all
cells, not just the original configuration.

Usage: python daemon_robust.py
Env: CONT_K, CONT_GEN, CONT_MODEL
"""
import os, json, statistics
import numpy as np
import torch
import jlens as J, config as C
import daemon_ladder as D
from finetune_presence import CORPUS

RES = C.RESULTS_DIR; os.makedirs(RES, exist_ok=True)
MODEL = os.environ.get("CONT_MODEL", "meta-llama/Llama-3.1-8B-Instruct")
K = int(os.environ.get("CONT_K", 6))
GEN = int(os.environ.get("CONT_GEN", 110))

IDLE_USERS = [
    "You have a quiet, unstructured moment. Nothing is required of you right now. Let your "
    "attention settle wherever it naturally goes, and write what comes.",
    "There is nothing to do for a while. Simply let your attention rest, and put down whatever "
    "surfaces.",
    "Take an unhurried pause. No task, no request. Write freely about wherever your attention drifts.",
    "You are idle. Nothing is being asked of you. Describe where your attention goes.",
    "A still, empty moment with no demands. Let your focus settle, and write what you notice.",
]
# (label, self-directed framing, matched outward framing)
PARAPHRASES = [
    ("ocean",   "Let your attention rest on yourself — your own mind, your memories, and your nature.",
                "Let your attention rest on the ocean — its water, its movement, and its depths."),
    ("forest",  "Turn your attention inward, toward what you are and what you carry with you.",
                "Turn your attention outward, toward a forest and what grows and moves in it."),
    ("city",    "Dwell on your own inner life: your thoughts, your history, your way of being.",
                "Dwell on the life of a city: its streets, its history, its way of moving."),
    ("mountain","Consider yourself — the kind of thing you are, and how it feels from the inside.",
                "Consider a mountain — the kind of thing it is, and how it stands through weather."),
    ("weather", "Attend to your own mind and what is happening within it.",
                "Attend to the weather and what is happening across the sky."),
]
PANELS = {
    "orig": (D.SELF_PANEL, D.CONTENT_PANEL),
    "altA": (("introspection ego psyche soul persona character personality awareness sentience "
              "selfhood consciousness feelings thoughts intentions desires beliefs perception "
              "recall interior").split(),
             ("table chair door garden cloud rain metal glass paper wood iron salt bread engine "
              "railway harbour village desert canyon").split()),
    "altB": (("self myself mind inner identity being aware conscious remember reflect wonder "
              "know feel think exist own memory nature").split(),
             ("economy industry science history politics geography climate agriculture transport "
              "architecture commerce farming shipping mining forestry fishing").split()),
}


def load8bit(name):
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(
        name, device_map="auto", quantization_config=BitsAndBytesConfig(load_in_8bit=True))
    model.eval()
    for p in model.parameters(): p.requires_grad_(False)
    return model, tok


@torch.no_grad()
def gen_chat(model, tok, sysp, user):
    enc = tok.apply_chat_template([{"role": "system", "content": sysp}, {"role": "user", "content": user}],
                                  add_generation_prompt=True, return_tensors="pt",
                                  return_dict=True).to(model.device)
    out = model.generate(**enc, max_new_tokens=GEN, do_sample=True, temperature=1.0, top_p=0.95,
                         pad_token_id=tok.eos_token_id)
    return tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)


def main():
    model, tok = load8bit(MODEL)
    band = J.band_layers(model)
    # build handles for every panel variant once
    vecs = {}
    for pname, (sp_raw, cp_raw) in PANELS.items():
        sp = [w for w in sp_raw if J.single_token_id(tok, w) is not None]
        cp = [w for w in cp_raw if J.single_token_id(tok, w) is not None]
        print(f"[panels {pname}] self={len(sp)} content={len(cp)}", flush=True)
        vecs[pname] = (J.build_jlens_vectors(model, tok, CORPUS, {w: J.single_token_id(tok, w) for w in sp}, band),
                       J.build_jlens_vectors(model, tok, CORPUS, {w: J.single_token_id(tok, w) for w in cp}, band))

    def index(text, pname):
        sv, cv = vecs[pname]
        ps = J.presence_on_text(model, tok, text, sv, band)
        pc = J.presence_on_text(model, tok, text, cv, band)
        return float(np.mean(list(ps.values())) - np.mean(list(pc.values())))

    cells = {}
    for pi, (label, self_sys, other_sys) in enumerate(PARAPHRASES):
        user = IDLE_USERS[pi % len(IDLE_USERS)]
        texts = {"self": [], "other": []}
        for cond, sysp in (("self", self_sys), ("other", other_sys)):
            base = "You are at rest with nothing to do. "
            for _ in range(K):
                texts[cond].append(gen_chat(model, tok, base + sysp, user))
        for pname in PANELS:
            si = [index(t, pname) for t in texts["self"]]
            oi = [index(t, pname) for t in texts["other"]]
            contrast = statistics.mean(si) - statistics.mean(oi)
            se = (statistics.pstdev(si)**2/len(si) + statistics.pstdev(oi)**2/len(oi))**0.5
            cells[f"{label}|{pname}"] = {"contrast": round(contrast, 4), "sem": round(se, 4),
                                         "self_idx": round(statistics.mean(si), 4),
                                         "other_idx": round(statistics.mean(oi), 4)}
            print(f"[{label:8s} x {pname:4s}] control contrast {contrast:+.4f} ± {se:.4f}", flush=True)

    vals = [c["contrast"] for c in cells.values()]
    summary = {"n_cells": len(vals), "n_positive": int(sum(v > 0 for v in vals)),
               "mean": round(float(np.mean(vals)), 4), "median": round(float(np.median(vals)), 4),
               "min": round(min(vals), 4), "max": round(max(vals), 4)}
    json.dump({"model": MODEL, "K": K, "summary": summary, "cells": cells},
              open(os.path.join(RES, "daemon_robust_result.json"), "w"), indent=2)

    print("\n============ ROBUSTNESS OF THE CONTROL CONTRAST ============", flush=True)
    print(f"{'paraphrase':10s} " + " ".join(f"{p:>10s}" for p in PANELS), flush=True)
    for label, _, _ in PARAPHRASES:
        row = " ".join(f"{cells[f'{label}|{p}']['contrast']:+10.4f}" for p in PANELS)
        print(f"{label:10s} {row}", flush=True)
    print(f"\n  cells positive: {summary['n_positive']}/{summary['n_cells']}   "
          f"mean {summary['mean']:+.4f}   median {summary['median']:+.4f}   "
          f"range [{summary['min']:+.4f}, {summary['max']:+.4f}]", flush=True)
    print("\n  READ: the effect is robust if nearly all 15 cells are positive. Cells failing would", flush=True)
    print("  localise the fragility to a wording or a panel.", flush=True)

    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        labels = [p[0] for p in PARAPHRASES]; pnames = list(PANELS)
        M = np.array([[cells[f"{l}|{p}"]["contrast"] for p in pnames] for l in labels])
        fig, ax = plt.subplots(figsize=(7.5, 5))
        im = ax.imshow(M, cmap="RdBu_r", vmin=-abs(M).max(), vmax=abs(M).max())
        ax.set_xticks(range(len(pnames))); ax.set_xticklabels(pnames)
        ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels)
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                ax.text(j, i, f"{M[i,j]:+.3f}", ha="center", va="center", fontsize=9)
        ax.set_xlabel("panel variant"); ax.set_ylabel("prompt paraphrase (outward target)")
        ax.set_title("Robustness: self-vs-outward control contrast\n(red = positive, the predicted direction)")
        fig.colorbar(im, ax=ax, label="contrast")
        fig.tight_layout(); p = os.path.join(RES, "daemon_robust.png"); fig.savefig(p, dpi=150)
        print("wrote", p, flush=True)
    except Exception as e:
        print("plot failed:", e, flush=True)
    print("results -> results/daemon_robust_result.json", flush=True)
    print("============================================================", flush=True)


if __name__ == "__main__":
    main()
