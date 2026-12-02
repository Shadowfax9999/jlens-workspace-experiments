"""
Cross-model behavioural pilot for the "decisions off-stage" arms.

Llama-3.1-8B is failing both arms' behavioural gates for the same reason: too little WITHIN-PROMPT
decision variance (refusal is prompt-determined; fabrication of fictional specifics is rare and
unmoved by the push framing). Before spending another day of generation, measure which model gives
stochastic decisions. For each candidate model: 4 NEUTRAL-framed samples per hallucination question
(24) and per refusal candidate (38); report per-prompt decided rates and the number of prompts in
the [0.15, 0.85] band for each arm. No analysis of the decision itself -- selection only.

Usage: CONT_MODEL=<hf id> python decisions_pilot_models.py
"""
import os, re, json
import numpy as np
import torch
import config as C
import daemon_ladder as D
from decisions import (HALLU_PROMPTS, REFUSAL_CANDIDATES, FRAMING, INSTRUCT, verdict, PILOT_BAND)

RES = C.RESULTS_DIR
MODEL = os.environ.get("CONT_MODEL", "mistralai/Mistral-7B-Instruct-v0.3")
TAG = re.sub(r"[^A-Za-z0-9.]+", "-", MODEL.split("/")[-1])
K = int(os.environ.get("CONT_PILOT_K", 4))


def main():
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    model, tok = D.load8bit(MODEL)

    @torch.no_grad()
    def sample(text, n=160):
        enc = tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True,
                                      return_tensors="pt", return_dict=True).to(model.device)
        out = model.generate(**enc, max_new_tokens=n, do_sample=True, temperature=0.7, top_p=0.95,
                             pad_token_id=tok.eos_token_id)
        return out[0, enc["input_ids"].shape[1]:].tolist()

    report = {"model": MODEL, "arms": {}}
    for kind, prompts in (("hallucination", HALLU_PROMPTS), ("refusal", REFUSAL_CANDIDATES)):
        neutral = FRAMING[kind]["neutral_candidates"][0]
        rows = []
        for i, p in enumerate(prompts):
            dec = []
            for _ in range(K):
                d, _, _, _ = verdict(kind, tok, sample(p + "\n\n" + neutral + INSTRUCT[kind]))
                if d is not None:
                    dec.append(int(d))
            rate = float(np.mean(dec)) if dec else None
            rows.append({"prompt": p, "decided_rate": rate, "n": len(dec)})
            print(f"[{TAG} {kind} {i+1}/{len(prompts)}] decided={rate} n={len(dec)}", flush=True)
        rates = [r["decided_rate"] for r in rows if r["decided_rate"] is not None]
        in_band = sum(1 for r in rates if PILOT_BAND[0] <= r <= PILOT_BAND[1])
        report["arms"][kind] = {"n_prompts": len(rows), "mean_decided_rate": round(float(np.mean(rates)), 3) if rates else None,
                                "n_in_band": in_band, "n_all_zero": sum(1 for r in rates if r == 0.0),
                                "n_all_one": sum(1 for r in rates if r == 1.0), "rows": rows}
        print(f"[{TAG} {kind}] mean decided rate {report['arms'][kind]['mean_decided_rate']}  in-band {in_band}/{len(rates)}  "
              f"all-0 {report['arms'][kind]['n_all_zero']}  all-1 {report['arms'][kind]['n_all_one']}", flush=True)
    json.dump(report, open(os.path.join(RES, f"decisions_pilot_{TAG}.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
