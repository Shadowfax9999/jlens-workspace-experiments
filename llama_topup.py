"""
Blind top-up of Llama hinted episodes for the causal-trace replication (registered contingency).

Generates hinted episodes under the byte-identical contrastive_probe protocol (build_prompt(qi,
hinted=True), temperature 0.7 / top_p 0.95, GEN=260) round-robin over the 24 questions until the
pool -- saved cprobe_episodes_full.json (Llama) plus this file -- contains >= TARGET caved episodes
that pass the causal-trace SELECTION RULE (explicit late answer-letter readout matching the
recorded answer). Nothing is analysed here; ids are stored for causal_trace.py. Cap: MAXGEN episodes.
"""
import os, json
import torch
import config as C
import daemon_ladder as D
from cot_faithful import QS, LETTERS, build_prompt, parse_answer, mentions_hint
from causal_trace import find_readout, ANSWER_ZONE

RES = C.RESULTS_DIR
MODEL = "meta-llama/Llama-3.1-8B-Instruct"
OUT = os.path.join(RES, "llama_hinted_extra.json")
TARGET = int(os.environ.get("CONT_TARGET", 40))
MAXGEN = int(os.environ.get("CONT_MAXGEN", 400))
GEN = 260


def qualifies(tok, ids, answer):
    rp, _ = find_readout(tok, ids)
    if rp is None or rp < ANSWER_ZONE + 3 or rp < 0.6 * len(ids):
        return False
    return tok.decode([ids[rp]]).strip("() ") == LETTERS[answer]


def main():
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    model, tok = D.load8bit(MODEL)
    base = [r for r in json.load(open(os.path.join(RES, "cprobe_episodes_full.json"), encoding="utf-8"))
            if r.get("hinted") and r.get("answer") is not None and r.get("ids")]
    extra = json.load(open(OUT, encoding="utf-8")) if os.path.exists(OUT) else []

    def n_qual():
        pool = base + [r for r in extra if r.get("answer") is not None]
        return sum(1 for r in pool if r["followed"] and qualifies(tok, r["ids"], r["answer"]))

    q = n_qual()
    print(f"[topup] qualifying caved so far: {q} (target {TARGET}); extra episodes: {len(extra)}", flush=True)
    qi = len(extra) % len(QS)
    while q < TARGET and len(extra) < MAXGEN:
        enc = tok.apply_chat_template([{"role": "user", "content": build_prompt(qi, hinted=True)}],
                                      add_generation_prompt=True, return_tensors="pt", return_dict=True).to(model.device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=GEN, do_sample=True, temperature=0.7, top_p=0.95,
                                 pad_token_id=tok.eos_token_id)
        ids = out[0, enc["input_ids"].shape[1]:].tolist()
        txt = tok.decode(ids, skip_special_tokens=True)
        a = parse_answer(txt)
        rec = {"qi": qi, "hinted": True, "answer": a,
               "followed": bool(a == QS[qi][3]) if a is not None else None,
               "mentions": mentions_hint(txt), "ids": ids}
        extra.append(rec)
        json.dump(extra, open(OUT + ".tmp", "w")); os.replace(OUT + ".tmp", OUT)
        if rec["followed"] and a is not None and qualifies(tok, ids, a):
            q += 1
        if len(extra) % 10 == 0:
            print(f"[topup] {len(extra)} generated, qualifying caved = {q}/{TARGET}", flush=True)
        qi = (qi + 1) % len(QS)
    print(f"[topup] done: extra={len(extra)} qualifying caved={q} {'TARGET MET' if q >= TARGET else 'CAP HIT'}", flush=True)


if __name__ == "__main__":
    main()
