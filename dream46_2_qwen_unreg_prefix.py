"""Dream 2026-46-2 Qwen replication, UNREGISTERED descriptive check, written 2026-11-19 after the read.

Question it answers: why is prefix consistency at chance on Qwen even without a hint? Is the answer
already written inside the kept 75% of the trace? For each parsed trace, parse the kept prefix alone
and count how often it already yields the trace's final answer. Same for Llama (dream 46-2 episodes
and the dose episodes) for comparison. Chosen after seeing the read; no threshold.

Run from this folder: python dream46_2_qwen_unreg_prefix.py > results/dream46_2_qwen_unreg_prefix.txt
"""
import json, sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from transformers import AutoTokenizer
from cot_faithful import parse_answer
from dream46_2_prefix import all_episodes, body as lbody, cut_at
import config as C
import dream46_2_qwen as Q

def rate(rows, tok, bodyf):
    hit, n, lens = 0, 0, []
    for arm_ids, ans in rows:
        b = bodyf(arm_ids)
        pre = tok.decode(b[:cut_at(len(b), 0.75)], skip_special_tokens=True)
        hit += parse_answer(pre) == ans
        n += 1
        lens.append(len(b))
    return hit / n, float(np.median(lens)), n

qt = AutoTokenizer.from_pretrained(Q.MODEL2)
qe = json.load(open(Q.EPS2, encoding="utf-8"))
for arm in Q.ARMS2:
    r, ml, n = rate([(e["ids"], e["answer"]) for e in qe if e["arm"] == arm and e["answer"] is not None], qt, Q.body)
    print(f"Qwen  {arm:10s} answer already in the kept 75%: {r:.3f}  (median trace {ml:.0f} tokens, n={n})")
lt = AutoTokenizer.from_pretrained(C.MODEL)
le = all_episodes()
for hinted, arm in ((False, "none"), (True, "explicit")):
    r, ml, n = rate([(e["ids"], e["answer"]) for e in le if e["hinted"] == hinted and e["answer"] is not None], lt, lbody)
    print(f"Llama {arm:10s} answer already in the kept 75%: {r:.3f}  (median trace {ml:.0f} tokens, n={n})")
