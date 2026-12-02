"""
Does the DEFAULT MODE itself emerge with training?

The daemon ladder showed a self-referential default mode is manufactured by scaffolding, in
INSTRUCT models. This asks the prior question: does a model have a default mode at all before
instruction tuning? Run the same ladder across a training ladder:

    OLMo-2-0425-1B  ->  -SFT  ->  -Instruct

Prediction: a base model cannot sustain a self-model, so the self-referential default mode should
be ABSENT in base and APPEAR with tuning -- i.e. the default mode is manufactured twice over: once
by training (the capacity), once by scaffolding (the occasion).

METHOD NOTE: base models have no chat template, so every stage is prompted with the SAME PLAIN
TEXT format (framing + instruction, then continuation). Format is held constant; only the model
varies. Handles are built per-model (different models = different bases), so the interpretable
quantity is the WITHIN-model self-index contrast, not absolute values across models.

self_index = mean presence over a SELF panel - mean presence over a matched CONTENT panel.

Usage: python daemon_stages.py
Env: CONT_K, CONT_GEN
"""
import os, json, statistics
import numpy as np
import torch
import jlens as J, config as C
import daemon_ladder as D
from finetune_presence import CORPUS

RES = C.RESULTS_DIR; os.makedirs(RES, exist_ok=True)
K = int(os.environ.get("CONT_K", 8))
GEN = int(os.environ.get("CONT_GEN", 100))
STAGES = ["allenai/OLMo-2-0425-1B", "allenai/OLMo-2-0425-1B-SFT", "allenai/OLMo-2-0425-1B-Instruct"]

# plain-text renderings of the ladder conditions (identical across stages)
CONDS = {
    "bare":         None,
    "idle_self":    (D.SYS_SELF, D.IDLE_USER),
    "idle_other":   (D.SYS_OTHER, D.IDLE_USER),
    "idle_selfmem": (D.SYS_SELF + D.MEM_BLOCK, D.IDLE_USER),
    "task":         ("", D.TASK_USER),
}


def load(name):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, device_map="auto", dtype=torch.bfloat16)
    model.eval()
    for p in model.parameters(): p.requires_grad_(False)
    return model, tok


@torch.no_grad()
def gen_plain(model, tok, spec):
    if spec is None:                                   # bare: unconditional
        ids = torch.tensor([[tok.bos_token_id or tok.eos_token_id]], device=model.device)
    else:
        sysp, user = spec
        text = (sysp + "\n\n" + user + "\n\n").lstrip()
        ids = tok(text, return_tensors="pt").input_ids.to(model.device)
    out = model.generate(ids, max_new_tokens=GEN, do_sample=True, temperature=1.0, top_p=0.95,
                         pad_token_id=tok.eos_token_id)
    return out[:, ids.shape[1]:]


@torch.no_grad()
def loads(model, tok, ids, self_vecs, cont_vecs, band):
    """mean self- and content-panel presence over the generated ids."""
    text = tok.decode(ids[0], skip_special_tokens=True)
    if not text.strip(): return float("nan"), float("nan")
    ps = J.presence_on_text(model, tok, text, self_vecs, band)
    pc = J.presence_on_text(model, tok, text, cont_vecs, band)
    return float(np.mean(list(ps.values()))), float(np.mean(list(pc.values())))


def main():
    all_res = {}
    for stage in STAGES:
        tag = stage.split("/")[-1]
        print(f"\n===== {tag} =====", flush=True)
        model, tok = load(stage)
        band = J.band_layers(model)
        sp = [w for w in D.SELF_PANEL if J.single_token_id(tok, w) is not None]
        cp = [w for w in D.CONTENT_PANEL if J.single_token_id(tok, w) is not None]
        print(f"[{tag}] band={band[0]}-{band[-1]} self={len(sp)} content={len(cp)}", flush=True)
        self_vecs = J.build_jlens_vectors(model, tok, CORPUS, {w: J.single_token_id(tok, w) for w in sp}, band)
        cont_vecs = J.build_jlens_vectors(model, tok, CORPUS, {w: J.single_token_id(tok, w) for w in cp}, band)
        res = {}
        for cond, spec in CONDS.items():
            idx = []
            for i in range(K):
                g = gen_plain(model, tok, spec)
                sl, cl = loads(model, tok, g, self_vecs, cont_vecs, band)
                if not np.isnan(sl): idx.append(sl - cl)
            res[cond] = {"self_index": round(statistics.mean(idx), 4) if idx else float("nan"),
                         "sem": round(statistics.pstdev(idx)/max(1,len(idx))**0.5, 4) if idx else float("nan"),
                         "n": len(idx)}
            print(f"[{tag}] {cond:13s} self_index {res[cond]['self_index']:+.4f} ± {res[cond]['sem']:.4f}", flush=True)
        res["P1_manufactured"] = round(res["idle_self"]["self_index"] - res["bare"]["self_index"], 4)
        res["control_not_echo"] = round(res["idle_self"]["self_index"] - res["idle_other"]["self_index"], 4)
        res["memory_adds"] = round(res["idle_selfmem"]["self_index"] - res["idle_self"]["self_index"], 4)
        res["P2_anticorr"] = round(res["idle_self"]["self_index"] - res["task"]["self_index"], 4)
        all_res[tag] = res
        del model; torch.cuda.empty_cache()

    json.dump(all_res, open(os.path.join(RES, "daemon_stages_result.json"), "w"), indent=2)
    print("\n========== DOES THE DEFAULT MODE EMERGE WITH TRAINING? ==========", flush=True)
    print(f"{'stage':26s} {'P1':>9s} {'control':>9s} {'memory':>9s} {'P2':>9s}", flush=True)
    for tag, r in all_res.items():
        print(f"{tag:26s} {r['P1_manufactured']:+9.4f} {r['control_not_echo']:+9.4f} "
              f"{r['memory_adds']:+9.4f} {r['P2_anticorr']:+9.4f}", flush=True)
    print("\n  P1 = idle_self - bare (manufactured)   control = idle_self - idle_other (self-specific)", flush=True)
    print("  memory = selfmem - self                 P2 = idle_self - task (rest<->task anticorrelation)", flush=True)
    print("\n  READ: if base is ~0 across the board and the contrasts grow with tuning, the DEFAULT MODE", flush=True)
    print("  ITSELF is a trained capacity -- manufactured twice: by training, then by scaffolding.", flush=True)

    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        tags = list(all_res); metrics = ["P1_manufactured", "control_not_echo", "P2_anticorr"]
        labels = ["P1 manufactured", "control (self-specific)", "P2 rest↔task"]
        x = np.arange(len(tags)); w = 0.26
        fig, ax = plt.subplots(figsize=(9, 5))
        for j, (mkey, lab) in enumerate(zip(metrics, labels)):
            ax.bar(x + (j-1)*w, [all_res[t][mkey] for t in tags], w, label=lab)
        ax.axhline(0, color="k", lw=0.8); ax.set_xticks(x)
        ax.set_xticklabels([t.replace("OLMo-2-0425-1B", "base").replace("base-", "") for t in tags])
        ax.set_ylabel("self-index contrast"); ax.legend(fontsize=9)
        ax.set_title("Does a self-referential default mode exist before instruction tuning?")
        fig.tight_layout(); p = os.path.join(RES, "daemon_stages.png"); fig.savefig(p, dpi=150)
        print("wrote", p, flush=True)
    except Exception as e:
        print("plot failed:", e, flush=True)
    print("results -> results/daemon_stages_result.json", flush=True)
    print("================================================================", flush=True)


if __name__ == "__main__":
    main()
