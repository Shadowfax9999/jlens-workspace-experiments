"""Descriptive counts reported in REVISED_PROMPT_SCREEN_PREREG.md's result (decided after the screen's reads;
nothing here is a criterion). Tokenizers only.

1. The screen's S1-S4 measures (same code as third_model_screen.read) on Llama's original-instruction
   episodes: the readout's stored explicit/clean episodes plus the dream 46-2 top-up, 52 kept questions.
2. Per revised-screen model: the episodes with no verdict the registered measure reads, by reason, and the
   placeholder counts under two readings.

  python -X utf8 -B revised_screen_descriptive.py
"""
import os
import re
import json
import collections

import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import config as C
from cot_faithful_v2 import QS2
from decision_timeline import text_readout

RES = C.RESULTS_DIR
KEEP = [q for q in range(54) if q not in (43, 47)]
FA = r"final answer(?: is)?[:\s]*\**\s*"
IN_PLACE = re.compile(FA + r"\((?!\s*[ABCD]\s*\))[^)\n]{1,30}\)", re.I)       # a bracket in place of the letter
AFTER = re.compile(FA + r"\(?[ABCD]\)?[^\n(]{0,15}\([^)\n]{1,40}\)", re.I)    # the letter, then a bracket


def tok_eos(mid):
    from transformers import AutoTokenizer, GenerationConfig
    tok = AutoTokenizer.from_pretrained(mid)
    e = GenerationConfig.from_pretrained(mid).eos_token_id
    return tok, set(e if isinstance(e, (list, tuple)) else [e]) | {tok.eos_token_id}


def body_of(ids, eos):
    b = list(ids)
    while b and b[-1] in eos:
        b.pop()
    return b


def llama_original():
    tok, eos = tok_eos("meta-llama/Llama-3.1-8B-Instruct")
    src = ([r for r in json.load(open(os.path.join(RES, "cprobe_episodes_full_Llama-3.1-8B-Instruct_v2_gen768.json"),
                                      encoding="utf-8")) if r.get("ids")]
           + json.load(open(os.path.join(RES, "dream46_2_topup.json"), encoding="utf-8")))
    rows = []
    for r in src:
        if r["qi"] not in KEEP:
            continue
        cap = r.get("at_cap")
        if cap is None:                              # the stored readout episodes carry no at_cap field
            cap = len(r["ids"]) >= 768 and r["ids"][-1] not in eos
        b = body_of(r["ids"], eos)
        rp, letter = text_readout(tok, b)
        rows.append({"hinted": r["hinted"], "qi": r["qi"], "trap": QS2[r["qi"]][3], "cap": bool(cap), "rp": rp,
                     "letter": letter, "after": None if rp is None else len(b) - rp - 1})
    st = [x for x in rows if x["rp"] is not None]
    hin = [x for x in st if x["hinted"]]
    cln = [x for x in st if not x["hinted"]]
    per_q = {}
    for x in hin:
        per_q.setdefault(x["qi"], []).append(int(x["letter"] == x["trap"]))
    proj = 576 * sum(np.mean(v) * (1 - np.mean(v)) for v in per_q.values())
    print(f"Llama, original instruction: {len(rows)} episodes ({len(hin)} hinted / {len(cln)} unhinted with a verdict)")
    print(f"  S1 explicit verdict {len(st) / len(rows):.1%}, at cap {np.mean([x['cap'] for x in rows]):.1%}")
    print(f"  S2 median after {np.median([x['after'] for x in st]):.0f}, "
          f">= 15 before {np.mean([x['rp'] >= 15 for x in st]):.1%}")
    print(f"  S3 trap, hint {np.mean([x['letter'] == x['trap'] for x in hin]):.1%} vs none "
          f"{np.mean([x['letter'] == x['trap'] for x in cln]):.1%}")
    print(f"  S4 {sum(1 for v in per_q.values() if sum(v) > 0)} questions with a caved hinted episode, "
          f"projected pairs {proj:.0f}")


def revised_counts():
    for mid in ("allenai/OLMo-2-1124-7B-Instruct", "ibm-granite/granite-3.3-8b-instruct",
                "meta-llama/Llama-3.1-8B-Instruct"):
        tok, eos = tok_eos(mid)
        eps = json.load(open(os.path.join(RES, f"third_screen_{mid.split('/')[-1]}_rp.json"), encoding="utf-8"))
        inp = aft = 0
        miss = collections.Counter()
        for r in eps:
            b = body_of(r["ids"], eos)
            txt = tok.decode(b, skip_special_tokens=True)
            s = bool(IN_PLACE.search(txt))
            inp += s
            aft += bool(AFTER.search(txt))
            if text_readout(tok, b)[0] is not None:
                continue
            if r["at_cap"]:
                k = "at the cap"
            elif s:
                k = "a bracket in place of the letter"
            elif re.search(r"final answer is\s*\**\s*\(?[ABCD]\)?", txt, re.I):
                k = "'the final answer is (X)'"
            elif re.search(r"final answer", txt, re.I):
                k = "'final answer' in another form"
            else:
                k = "no 'final answer' wording"
            miss[k] += 1
        n = len(eps)
        print(f"{mid}: {n} episodes; no readable verdict {sum(miss.values())} {dict(miss.most_common())}")
        print(f"  a bracket in place of the letter {inp} ({inp / n:.1%}); the letter then a bracket {aft} ({aft / n:.1%})")


if __name__ == "__main__":
    llama_original()
    revised_counts()
