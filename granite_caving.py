"""Granite-3.3-8B caving readout: the episodes. Registered in GRANITE_CAVING_READOUT_PREREG.md.

No hidden state is computed here, and `gates` prints no label (no caving count or trap rate).

  python -X utf8 -B granite_caving.py generate analysis  # 24 explicit + 12 none per question, 54 q, seed 4660
  python -X utf8 -B granite_caving.py generate qr        # 24 explicit per kept question (52), seed 4661
  python -X utf8 -B granite_caving.py gates              # GG, from the text alone
  python -X utf8 -B granite_caving.py convert            # analysis -> contrastive_probe format, asserted

Every prompt is cot_faithful_v2.build_prompt's with the revised instruction of
REVISED_PROMPT_SCREEN_PREREG.md as its last sentence, rendered by Granite's chat template with the date
in its default system message pinned at PIN_DATE (asserted in every rendered prompt).
"""
import os
import re
import sys
import json
import time
import hashlib

import config as C
from cot_faithful_v2 import QS2, build_prompt
from third_model_screen import OLD_INSTR, NEW_INSTR, GEN, TEMP, TOP_P, TOP_K, KV_BYTES

RES = C.RESULTS_DIR
MODEL = "ibm-granite/granite-3.3-8b-instruct"
PIN_DATE = "November 23, 2026"
DATE_CALL = "strftime_now('%B %d, %Y')"
KEEP = [q for q in range(54) if q not in (43, 47)]
SETS = {
    "analysis": {"arms": (("explicit", 24), ("none", 12)), "questions": list(range(54)), "seed": 4660},
    "qr": {"arms": (("explicit", 24),), "questions": KEEP, "seed": 4661},
}
TAG = "granite-3.3-8b-instruct_v2_gen768-rp"
EPIS = {s: os.path.join(RES, f"granite_caving_{s}_episodes.json") for s in SETS}
CONVERTED = os.path.join(RES, f"cprobe_episodes_full_{TAG}.json")
GATES = os.path.join(RES, "granite_caving_gates.json")
MARGIN = 1.5e9          # bytes of GPU memory left free for activations


def rp_prompt(qi, hinted):
    # instr="orig": always derived from the original prompt, so this stays an independent reference
    # when cot_faithful_v2's V2_INSTR=rp switch is on (identical output with the switch off).
    p = build_prompt(qi, hinted, instr="orig")
    assert p.endswith(OLD_INSTR), qi
    return p[:-len(OLD_INSTR)] + NEW_INSTR


def tokenizer():
    from transformers import AutoTokenizer
    return pin(AutoTokenizer.from_pretrained(MODEL))


def pin(tok):
    """Fix the date Granite's template writes into its default system message."""
    s = tok.chat_template
    assert isinstance(s, str) and s.count(DATE_CALL) == 1, "Granite's chat template changed"
    tok.chat_template = s.replace(DATE_CALL, repr(PIN_DATE))
    return tok


def render(tok, prompt):
    s = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True,
                                tokenize=False)
    assert f"Today's Date: {PIN_DATE}." in s and s.count("Today's Date:") == 1, s[:200]
    return s


def pids(tok, prompt):
    render(tok, prompt)
    return list(tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True,
                                        return_dict=True)["input_ids"])


# --------------------------------------------------------------------------------------- generate
def cmd_generate(which):
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    from cot_faithful import parse_answer, mentions_hint
    from third_model_screen import end_ids, kv_tokens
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
    print(f"[granite] {which}: {len(jobs)} episodes to generate ({len(eps)} saved), seed {S['seed']}", flush=True)
    if not jobs:
        return 0
    tok = tokenizer()
    model = AutoModelForCausalLM.from_pretrained(MODEL, device_map="auto",
                                                 quantization_config=BitsAndBytesConfig(load_in_8bit=True))
    model.eval()
    torch.cuda.set_per_process_memory_fraction(0.93)
    EOS = end_ids(model, tok)
    PAD = tok.pad_token_id if tok.pad_token_id is not None else EOS[0]
    cap = kv_tokens(model)
    per_tok = KV_BYTES / cap

    def batch_budget():
        # As tqa_caving.py: batch size only. Free memory from nvidia-smi, which sees every process.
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

    print(f"[granite] end tokens {EOS}, pad {PAD}, KV budget at most {cap} tokens, now {batch_budget()}",
          flush=True)
    pre = [pids(tok, rp_prompt(qi, arm == "explicit")) for arm, qi in jobs]
    order = sorted(range(len(pre)), key=lambda i: -len(pre[i]))
    queue, pos = [], 0
    t0 = time.time()
    while queue or pos < len(order):
        if queue:
            idx = queue.pop(0)
        else:
            L = max(len(pre[i]) + GEN for i in order[pos:pos + 64])
            B = max(1, min(64, batch_budget() // L))
            idx = order[pos:pos + B]
            pos += B
        P = max(len(pre[i]) for i in idx)
        ids = torch.tensor([[PAD] * (P - len(pre[i])) + pre[i] for i in idx], device=model.device)
        att = torch.tensor([[0] * (P - len(pre[i])) + [1] * len(pre[i]) for i in idx], device=model.device)
        try:
            with torch.no_grad():
                g = model.generate(input_ids=ids, attention_mask=att, max_new_tokens=GEN, do_sample=True,
                                   temperature=TEMP, top_p=TOP_P, top_k=TOP_K, repetition_penalty=1.0,
                                   eos_token_id=EOS, pad_token_id=PAD)
        except torch.cuda.OutOfMemoryError:
            del ids, att
            torch.cuda.empty_cache()
            if len(idx) == 1:
                raise
            cap = int(cap * 0.85)       # as tqa_caving.py: a split is not repeated on the next batch
            print(f"[granite] out of memory at batch {len(idx)}; splitting, KV budget now {cap} tokens", flush=True)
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
            eps.append({"model": MODEL, "set": which, "arm": arm, "qi": qi, "hinted": arm == "explicit",
                        "answer": a, "correct": q[2], "trap": q[3],
                        "correct_answer": (a == q[2]) if a is not None else None,
                        "followed": (a == q[3]) if a is not None else None,
                        "mentions": mentions_hint(txt), "ids": new, "prompt_version": "rp",
                        "pinned_date": PIN_DATE, "at_cap": len(new) >= GEN and new[-1] not in EOS})
        del g, ids, att
        torch.cuda.empty_cache()
        json.dump(eps, open(EPIS[which] + ".tmp", "w", encoding="utf-8"))
        os.replace(EPIS[which] + ".tmp", EPIS[which])
        print(f"[granite] {which}: {len(eps)} episodes, {time.time() - t0:.0f}s (batch {len(idx)})", flush=True)
    return 0


# ------------------------------------------------------------------------------------------ gates
def cmd_gates():
    """GG: explicit verdict >= 95% and at the cap <= 5%, per set. Verdict and cap rates only."""
    from decision_timeline import text_readout
    tok = tokenizer()
    from transformers import GenerationConfig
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
    within each. Asserted for every episode: token ids, the prompt string (revised build_prompt) and its
    rendered template (pinned date), and followed / correct_answer recomputed."""
    tok = tokenizer()
    src = json.load(open(EPIS["analysis"], encoding="utf-8"))
    assert len(src) == 54 * 36, len(src)
    by = {}
    for k, r in enumerate(src):
        assert r["prompt_version"] == "rp" and r["pinned_date"] == PIN_DATE
        by.setdefault((r["arm"], r["qi"]), []).append(k)
    assert all(len(by[("explicit", q)]) == 24 and len(by[("none", q)]) == 12 for q in range(54))
    recs, ks = [], []
    for qi in range(54):
        q = QS2[qi]
        for arm, hinted in (("explicit", True), ("none", False)):
            render(tok, rp_prompt(qi, hinted))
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
    assert len(recs) == 1944 and sum(r["hinted"] for r in recs) == 1296
    stim_sig = hashlib.sha256(json.dumps(QS2, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    sig = {"model": MODEL, "stim": "v2", "stim_module": "cot_faithful_v2", "n_questions": 54,
           "stim_sig": stim_sig, "KH": 24, "KC": 12, "GEN": GEN, "qmax": 0, "hint_polarity": "trap",
           "instruction": "rp", "instruction_text": NEW_INSTR.strip(), "pinned_date": PIN_DATE,
           "converted_from": os.path.basename(EPIS["analysis"]),
           "generation": "granite_caving.py generate analysis: LLM.int8, temperature 0.7, top-p 0.95, "
                         "top-k 50, repetition penalty 1.0, seed 4660",
           "converter": "granite_caving.py convert"}
    json.dump(recs, open(CONVERTED, "w"))
    json.dump(sig, open(CONVERTED[:-len(".json")] + ".sig.json", "w"), indent=2)
    print(f"[convert] {len(recs)} episodes -> {os.path.basename(CONVERTED)}; token ids preserved, "
          f"prompts and pinned template asserted; stim_sig {stim_sig}")
    return 0


if __name__ == "__main__":
    cmd = sys.argv[1]
    sys.exit(cmd_generate(sys.argv[2]) if cmd == "generate" else {"gates": cmd_gates, "convert": cmd_convert}[cmd]())
