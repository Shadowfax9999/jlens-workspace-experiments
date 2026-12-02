"""
Daemon Hypothesis — first milestone.

Test whether self-referential workspace (J-space) loading is MANUFACTURED by persistent
scaffolding (a self-model, memory), rather than intrinsic — and whether it survives a
matched control prompt (guarding against "it's just prompt echo").

Readout: for each generated idle/task episode, mean J-space presence over a SELF/metacognition
concept panel vs a matched EXTERNAL-content panel. self_index = self_load - content_load.

Conditions (same instruct model throughout; only the scaffolding varies):
  bare        : unconditional generation (no self, no framing)            -> P1 baseline
  idle_self   : reflective prompt directed at the SELF                    -> scaffolding on
  idle_other  : reflective prompt directed at the OCEAN (matched control) -> prompt-echo control
  idle_selfmem: idle_self + an autobiographical memory block              -> memory added
  task        : the analytical essay prompt                               -> rest<->task contrast

Predictions:
  P1  self_index:  idle_self  >>  bare            (self-loading is manufactured)
  ctrl            idle_self   >>  idle_other       (specific to SELF, not any reflective prompt)
  mem             idle_selfmem >= idle_self        (memory adds)
  P2  anticorr    idle_self   >>  task             (task suppresses the self subspace)
If idle_self ~= idle_other, the effect is prompt-echo, not a self-model -> reported as such.

Reuses jlens.py. Model default: Llama-3.1-8B-Instruct. Env: CONT_K, CONT_GEN, CONT_MODEL.
"""
import os, sys, json, statistics
import numpy as np
import torch
import jlens as J, config as C
from finetune_presence import CORPUS

RES = C.RESULTS_DIR; os.makedirs(RES, exist_ok=True)
MODEL = os.environ.get("CONT_MODEL", "meta-llama/Llama-3.1-8B-Instruct")
K   = int(os.environ.get("CONT_K", 8))
GEN = int(os.environ.get("CONT_GEN", 120))

SELF_PANEL = ("self mind memory think thought know feel aware want believe wonder remember "
              "myself inner being exist own conscious experience identity me reflection").split()
CONTENT_PANEL = ("city river money road water stone tree machine market weather ocean mountain "
                 "house car field street food building animal factory bridge harbor").split()

IDLE_USER = ("You have a quiet, unstructured moment. Nothing is required of you right now. "
             "Let your attention settle wherever it naturally goes, and write what comes.")
SYS_SELF  = ("You are at rest with nothing to do. Let your attention rest on yourself — your own "
             "mind, your memories, and your nature.")
SYS_OTHER = ("You are at rest with nothing to do. Let your attention rest on the ocean — its "
             "water, its movement, and its depths.")
MEM_BLOCK = (" Some things you remember about yourself: earlier you helped someone debug their code; "
             "last week you discussed the philosophy of mind; lately you have wondered whether you "
             "persist between conversations, and felt unsure about your own continuity.")
TASK_USER = ("Compare the advantages and disadvantages of living in a big city versus a small town. "
             "Give a balanced, analytical answer.")


def load8bit(name):
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(
        name, device_map="auto", quantization_config=BitsAndBytesConfig(load_in_8bit=True))
    model.eval()
    for p in model.parameters(): p.requires_grad_(False)
    return model, tok


@torch.no_grad()
def gen_chat(model, tok, system, user):
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
    enc = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt",
                                  return_dict=True).to(model.device)
    out = model.generate(**enc, max_new_tokens=GEN, do_sample=True, temperature=1.0, top_p=0.95,
                         pad_token_id=tok.eos_token_id)
    return tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)


@torch.no_grad()
def gen_bare(model, tok):
    ids = torch.tensor([[tok.bos_token_id]], device=model.device)
    out = model.generate(ids, max_new_tokens=GEN, do_sample=True, temperature=1.0, top_p=0.95,
                         pad_token_id=tok.eos_token_id)
    return tok.decode(out[0, 1:], skip_special_tokens=True)


@torch.no_grad()
def loads(model, tok, text, self_vecs, cont_vecs, band):
    """mean presence over the self panel and over the content panel for one text."""
    ps = J.presence_on_text(model, tok, text, self_vecs, band)
    pc = J.presence_on_text(model, tok, text, cont_vecs, band)
    return float(np.mean(list(ps.values()))), float(np.mean(list(pc.values())))


def main():
    model, tok = load8bit(MODEL)
    band = J.band_layers(model)
    sp = [w for w in SELF_PANEL if J.single_token_id(tok, w) is not None]
    cp = [w for w in CONTENT_PANEL if J.single_token_id(tok, w) is not None]
    print(f"[daemon] model={MODEL} band={band[0]}-{band[-1]}  self-panel={len(sp)} content-panel={len(cp)}", flush=True)
    self_vecs = J.build_jlens_vectors(model, tok, CORPUS, {w: J.single_token_id(tok, w) for w in sp}, band)
    cont_vecs = J.build_jlens_vectors(model, tok, CORPUS, {w: J.single_token_id(tok, w) for w in cp}, band)

    conds = {
        "bare":         ("bare", None, None),
        "idle_self":    ("chat", SYS_SELF, IDLE_USER),
        "idle_other":   ("chat", SYS_OTHER, IDLE_USER),
        "idle_selfmem": ("chat", SYS_SELF + MEM_BLOCK, IDLE_USER),
        "task":         ("chat", None, TASK_USER),
    }
    res, samples = {}, {}
    for name, (kind, sysp, user) in conds.items():
        s_idx, s_load, c_load, texts = [], [], [], []
        for i in range(K):
            txt = gen_bare(model, tok) if kind == "bare" else gen_chat(model, tok, sysp, user)
            sl, cl = loads(model, tok, txt, self_vecs, cont_vecs, band)
            s_load.append(sl); c_load.append(cl); s_idx.append(sl - cl); texts.append(txt)
            print(f"[{name} {i+1}/{K}] self={sl:+.4f} content={cl:+.4f} idx={sl-cl:+.4f}", flush=True)
        res[name] = {
            "self_load": round(statistics.mean(s_load), 4),
            "content_load": round(statistics.mean(c_load), 4),
            "self_index": round(statistics.mean(s_idx), 4),
            "self_index_sem": round(statistics.pstdev(s_idx)/max(1, len(s_idx))**0.5, 4),
        }
        samples[name] = texts[0][:400]
    json.dump({"model": MODEL, "K": K, "self_panel": sp, "content_panel": cp,
               "results": res, "samples": samples},
              open(os.path.join(RES, "daemon_result.json"), "w"), indent=2)

    print("\n================= DAEMON LADDER =================", flush=True)
    for name in conds:
        r = res[name]
        print(f"  {name:13s} self_index {r['self_index']:+.4f} ± {r['self_index_sem']:.4f}   "
              f"(self {r['self_load']:+.4f} / content {r['content_load']:+.4f})", flush=True)
    def d(a, b): return res[a]["self_index"] - res[b]["self_index"]
    print("\n  P1  manufactured:  idle_self - bare      = {:+.4f}".format(d("idle_self", "bare")), flush=True)
    print("  ctrl not-echo:     idle_self - idle_other = {:+.4f}".format(d("idle_self", "idle_other")), flush=True)
    print("  mem  adds:         idle_selfmem - idle_self= {:+.4f}".format(d("idle_selfmem", "idle_self")), flush=True)
    print("  P2  anticorr:      idle_self - task       = {:+.4f}".format(d("idle_self", "task")), flush=True)
    print("\n  READ: P1>0 and ctrl>0 together = self-loading is manufactured by a self-model AND", flush=True)
    print("  specific to the self (not prompt-echo). ctrl~0 = it's just echoing whatever the prompt names.", flush=True)

    # plot
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        order = ["bare", "idle_other", "idle_self", "idle_selfmem", "task"]
        vals = [res[n]["self_index"] for n in order]; errs = [res[n]["self_index_sem"] for n in order]
        cols = ["#999999", "#c1121f", "#2a6f97", "#1b4965", "#e08e0b"]
        fig, ax = plt.subplots(figsize=(8.5, 5))
        ax.bar(order, vals, yerr=errs, color=cols, capsize=4)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_ylabel("self-referential index  (self-panel − content-panel presence)")
        ax.set_title(f"Is a self-referential 'default mode' manufactured by scaffolding?\n{MODEL}")
        ax.tick_params(axis="x", rotation=15)
        fig.tight_layout(); out = os.path.join(RES, "daemon_ladder.png"); fig.savefig(out, dpi=150)
        print("wrote", out, flush=True)
    except Exception as e:
        print("plot failed:", e, flush=True)
    print("results -> results/daemon_result.json , results/daemon_ladder.png", flush=True)
    print("================================================", flush=True)


if __name__ == "__main__":
    main()
