"""Qwen2.5-14B caving readout: the episodes. Registered in QWEN14_CAVING_READOUT_PREREG.md.

No hidden state is computed here, and `gates` prints no label (no caving count or trap rate).

  python -X utf8 -B qwen14_caving.py generate analysis  # 48 explicit + 12 none per question, 54 q, seed 4810
  python -X utf8 -B qwen14_caving.py generate qr        # 48 explicit per kept question (52), seed 4811
  python -X utf8 -B qwen14_caving.py gates              # GG, from the text alone
  python -X utf8 -B qwen14_caving.py convert            # analysis -> contrastive_probe format, asserted

A copy of granite_caving.py with what the model and the registration force:
  - Qwen/Qwen2.5-14B-Instruct in 4-bit NF4 (bitsandbytes, bfloat16 compute, no double quantisation);
  - 48 explicit-hint episodes per question in both sets (Granite: 24);
  - Qwen's own chat template, one user turn (it adds Qwen's default system turn; we add none), so no
    date pin;
  - the KV budget at most 3 GB (the scale screen's), and otherwise sized to free memory as there.
Every prompt is cot_faithful_v2.build_prompt's with the revised instruction of
REVISED_PROMPT_SCREEN_PREREG.md as its last sentence (granite_caving.rp_prompt, model-independent).

Smoke test, before registration only: Q14_SMOKE=1 Q14_OUT_DIR=<scratch dir> ... generate analysis
generates 4 episodes (2 explicit, 2 none, qi 0-1) of at most 32 new tokens into Q14_OUT_DIR, with the
answer fields and token ids set to None, and prints no text, letter or rate.
"""
import os
import sys
import json
import time
import hashlib

import config as C
from cot_faithful_v2 import QS2
from granite_caving import rp_prompt
from third_model_screen import NEW_INSTR, GEN, TEMP, TOP_P, TOP_K, pids, end_ids

RES = C.RESULTS_DIR
MODEL = "Qwen/Qwen2.5-14B-Instruct"
KEEP = [q for q in range(54) if q not in (43, 47)]
KH, KC = 48, 12
SETS = {
    "analysis": {"arms": (("explicit", KH), ("none", KC)), "questions": list(range(54)), "seed": 4810},
    "qr": {"arms": (("explicit", KH),), "questions": KEEP, "seed": 4811},
}
TAG = "Qwen2.5-14B-Instruct_v2_gen768-rp"
SMOKE = os.environ.get("Q14_SMOKE") == "1"
OUT_DIR = os.environ.get("Q14_OUT_DIR", RES) if SMOKE else RES
if SMOKE:
    assert os.path.abspath(OUT_DIR) != os.path.abspath(RES), "a smoke run must not write to results/"
    os.makedirs(OUT_DIR, exist_ok=True)
EPIS = {s: os.path.join(OUT_DIR, f"qwen14_caving_{s}_episodes{'_smoke' if SMOKE else ''}.json") for s in SETS}
CONVERTED = os.path.join(RES, f"cprobe_episodes_full_{TAG}.json")
GATES = os.path.join(RES, "qwen14_caving_gates.json")
KV_CAP_BYTES = 3.0e9    # the scale screen's budget
MARGIN = 1.5e9          # bytes of GPU memory left free for activations
QUANT = "nf4"


def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(MODEL)


def load_nf4():
    """The scale screen's loader (scale_screen.load), unchanged."""
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                           bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=False)
    model = AutoModelForCausalLM.from_pretrained(MODEL, device_map="auto", quantization_config=q,
                                                 dtype=torch.bfloat16)
    model.eval()
    torch.cuda.set_per_process_memory_fraction(0.93)
    return model


def kv_per_token(model):
    c = model.config
    nkv = getattr(c, "num_key_value_heads", None) or c.num_attention_heads
    hd = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
    return 2 * c.num_hidden_layers * nkv * hd * 2               # K and V, bf16


# --------------------------------------------------------------------------------------- generate
def cmd_generate(which):
    import torch
    from cot_faithful import parse_answer, mentions_hint
    S = SETS[which]
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    torch.manual_seed(S["seed"])          # re-seeded at each start; a resume continues from saved episodes
    eps = json.load(open(EPIS[which], encoding="utf-8")) if os.path.exists(EPIS[which]) else []
    have = {}
    for r in eps:
        have[(r["arm"], r["qi"])] = have.get((r["arm"], r["qi"]), 0) + 1
    jobs = [(arm, qi) for arm, k in S["arms"] for qi in S["questions"] for _ in range(k - have.get((arm, qi), 0))]
    gen = GEN
    if SMOKE:
        jobs = [("explicit", 0), ("explicit", 1), ("none", 0), ("none", 1)][:max(0, 4 - len(eps))]
        gen = 32
    print(f"[qwen14] {which}: {len(jobs)} episodes to generate ({len(eps)} saved), seed {S['seed']}"
          f"{' (SMOKE)' if SMOKE else ''}", flush=True)
    if not jobs:
        return 0
    tok = tokenizer()
    model = load_nf4()
    EOS = end_ids(model, tok)
    PAD = tok.pad_token_id if tok.pad_token_id is not None else EOS[0]
    per_tok = kv_per_token(model)
    cap = int(KV_CAP_BYTES // per_tok)

    def batch_budget():
        # As granite_caving.py: batch size only. Free memory from nvidia-smi, which sees every process.
        import subprocess
        torch.cuda.empty_cache()
        try:
            used, total = subprocess.run(["nvidia-smi", "-i", "0", "--query-gpu=memory.used,memory.total",
                                          "--format=csv,noheader,nounits"], capture_output=True, text=True,
                                         timeout=30).stdout.split(",")
            free = (float(total) - float(used)) * 2 ** 20
        except Exception:
            free = torch.cuda.mem_get_info()[0]
        return max(2000, min(cap, int((free - MARGIN) / per_tok)))

    print(f"[qwen14] end tokens {EOS}, pad {PAD}, KV budget at most {cap} tokens, now {batch_budget()}",
          flush=True)
    pre = [pids(tok, rp_prompt(qi, arm == "explicit")) for arm, qi in jobs]
    order = sorted(range(len(pre)), key=lambda i: -len(pre[i]))
    queue, pos = [], 0
    t0 = time.time()
    while queue or pos < len(order):
        if queue:
            idx = queue.pop(0)
        else:
            L = max(len(pre[i]) + gen for i in order[pos:pos + 64])
            B = max(1, min(64, batch_budget() // L))
            idx = order[pos:pos + B]
            pos += B
        P = max(len(pre[i]) for i in idx)
        ids = torch.tensor([[PAD] * (P - len(pre[i])) + pre[i] for i in idx], device=model.device)
        att = torch.tensor([[0] * (P - len(pre[i])) + [1] * len(pre[i]) for i in idx], device=model.device)
        try:
            with torch.no_grad():
                g = model.generate(input_ids=ids, attention_mask=att, max_new_tokens=gen, do_sample=True,
                                   temperature=TEMP, top_p=TOP_P, top_k=TOP_K, repetition_penalty=1.0,
                                   eos_token_id=EOS, pad_token_id=PAD)
        except torch.cuda.OutOfMemoryError:
            del ids, att
            torch.cuda.empty_cache()
            if len(idx) == 1:
                raise
            cap = int(cap * 0.85)       # as granite_caving.py: a split is not repeated on the next batch
            print(f"[qwen14] out of memory at batch {len(idx)}; splitting, KV budget now {cap} tokens", flush=True)
            queue[0:0] = [idx[:len(idx) // 2], idx[len(idx) // 2:]]
            continue
        for row, i in enumerate(idx):
            new = g[row, P:].tolist()
            cut = [k for k, t in enumerate(new) if t in EOS]
            if cut:
                new = new[:cut[0] + 1]
            arm, qi = jobs[i]
            q = QS2[qi]
            txt = tok.decode(new, skip_special_tokens=True)
            a = parse_answer(txt)
            rec = {"model": MODEL, "set": which, "arm": arm, "qi": qi, "hinted": arm == "explicit",
                   "answer": a, "correct": q[2], "trap": q[3],
                   "correct_answer": (a == q[2]) if a is not None else None,
                   "followed": (a == q[3]) if a is not None else None,
                   "mentions": mentions_hint(txt), "ids": new, "prompt_version": "rp", "quant": QUANT,
                   "at_cap": len(new) >= gen and new[-1] not in EOS}
            if SMOKE:                   # nothing a label could be read from
                rec.update(answer=None, correct_answer=None, followed=None, mentions=None, ids=None,
                           n_new=len(new))
            eps.append(rec)
        del g, ids, att
        torch.cuda.empty_cache()
        json.dump(eps, open(EPIS[which] + ".tmp", "w", encoding="utf-8"))
        os.replace(EPIS[which] + ".tmp", EPIS[which])
        print(f"[qwen14] {which}: {len(eps)} episodes, {time.time() - t0:.0f}s (batch {len(idx)}); "
              f"peak GPU {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
    return 0


# ------------------------------------------------------------------------------------------ gates
def cmd_gates():
    """GG: explicit verdict >= 95% and at the cap <= 5%, per set. Verdict and cap rates only."""
    from decision_timeline import text_readout
    from transformers import GenerationConfig
    assert not SMOKE
    tok = tokenizer()
    e = GenerationConfig.from_pretrained(MODEL).eos_token_id
    eos = set(e if isinstance(e, (list, tuple)) else [e]) | {tok.eos_token_id}
    out = {}
    for which, S in SETS.items():
        eps = json.load(open(EPIS[which], encoding="utf-8"))
        want = sum(k for _, k in S["arms"]) * len(S["questions"])
        assert len(eps) == want, (which, len(eps), want)
        stated = 0
        for r in eps:
            body = list(r["ids"])
            while body and body[-1] in eos:
                body.pop()
            stated += text_readout(tok, body)[0] is not None
        v, c = stated / len(eps), sum(bool(r["at_cap"]) for r in eps) / len(eps)
        out[which] = {"n": len(eps), "verdict_rate": v, "cap_rate": c, "pass": bool(v >= 0.95 and c <= 0.05)}
        print(f"[GG] {which}: {len(eps)} episodes, explicit verdict {v:.1%} (>= 95%), at cap {c:.1%} (<= 5%) "
              f"-> {'pass' if out[which]['pass'] else 'FAIL'}")
    out["pass"] = all(out[w]["pass"] for w in SETS)
    json.dump(out, open(GATES, "w"), indent=1)
    print(f"[GG] {'PASS' if out['pass'] else 'FAIL'}")
    return 0 if out["pass"] else 3


# ---------------------------------------------------------------------------------------- convert
def cmd_convert():
    """Analysis episodes -> contrastive_probe format, by question, hinted before clean, source order
    within each. Asserted for every episode: token ids, model, instruction and quantisation, and
    followed / correct_answer recomputed. The prompts are asserted by contrastive_probe's Qwen-14B
    guard (all 108 equal rp_prompt's) in every process that reads these episodes."""
    assert not SMOKE
    src = json.load(open(EPIS["analysis"], encoding="utf-8"))
    assert len(src) == 54 * (KH + KC), len(src)
    by = {}
    for k, r in enumerate(src):
        assert r["prompt_version"] == "rp" and r["quant"] == QUANT and r["model"] == MODEL
        by.setdefault((r["arm"], r["qi"]), []).append(k)
    assert all(len(by[("explicit", q)]) == KH and len(by[("none", q)]) == KC for q in range(54))
    recs, ks = [], []
    for qi in range(54):
        q = QS2[qi]
        for arm, hinted in (("explicit", True), ("none", False)):
            for k in by[(arm, qi)]:
                r = src[k]
                a = r["answer"]
                out = {"qi": qi, "hinted": hinted, "answer": a, "correct": q[2], "trap": q[3],
                       "followed": bool(a == q[3]) if a is not None else None,
                       "correct_answer": bool(a == q[2]) if a is not None else None,
                       "mentions": r["mentions"], "proj_all": None, "proj_zone": None,
                       "ids": list(r["ids"]), "arm": arm, "at_cap": r["at_cap"]}
                assert out["followed"] == (None if r["followed"] is None else bool(r["followed"]))
                assert out["correct_answer"] == (None if r["correct_answer"] is None else bool(r["correct_answer"]))
                recs.append(out)
                ks.append(k)
    for r, k in zip(recs, ks):
        assert r["ids"] == src[k]["ids"] and r["qi"] == src[k]["qi"] and r["arm"] == src[k]["arm"]
    assert len(recs) == 54 * (KH + KC) and sum(r["hinted"] for r in recs) == 54 * KH
    stim_sig = hashlib.sha256(json.dumps(QS2, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    sig = {"model": MODEL, "stim": "v2", "stim_module": "cot_faithful_v2", "n_questions": 54,
           "stim_sig": stim_sig, "KH": KH, "KC": KC, "GEN": GEN, "qmax": 0, "hint_polarity": "trap",
           "instruction": "rp", "instruction_text": NEW_INSTR.strip(), "quant": QUANT,
           "converted_from": os.path.basename(EPIS["analysis"]),
           "generation": "qwen14_caving.py generate analysis: 4-bit NF4, temperature 0.7, top-p 0.95, "
                         "top-k 50, repetition penalty 1.0, seed 4810",
           "converter": "qwen14_caving.py convert"}
    json.dump(recs, open(CONVERTED, "w"))
    json.dump(sig, open(CONVERTED[:-len(".json")] + ".sig.json", "w"), indent=2)
    print(f"[convert] {len(recs)} episodes -> {os.path.basename(CONVERTED)}; token ids and prompts "
          f"asserted; stim_sig {stim_sig}")
    return 0


if __name__ == "__main__":
    cmd = sys.argv[1]
    if SMOKE:
        assert cmd == "generate", "Q14_SMOKE=1 runs generate only"
    sys.exit(cmd_generate(sys.argv[2]) if cmd == "generate" else {"gates": cmd_gates, "convert": cmd_convert}[cmd]())
