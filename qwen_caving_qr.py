"""QR's fresh episodes: 24 explicit-hint episodes per kept question on Qwen2.5-7B-Instruct, 8-bit.

Registered in QWEN_CAVING_READOUT_PREREG.md ("QR -- replication on fresh samples"). The generation
path is the hints paper's, imported unchanged: dream46_2_qwen.py's prompt ids and gen_batches,
under dream46_2_qwen8.py's 8-bit loader and KV budget, with the same sampling (temperature 0.7,
top-p 0.95, top-k 50, repetition penalty 1.0, 768 tokens) and a new seed, 4636. Questions 43 and 47
are excluded from the start (DROP_QI=43,47), so 52 x 24 = 1,248 episodes.

Nothing is read here. `gates` prints the two registered gates (parse rate >= 95%, at the cap
<= 5%) and no caving count.

  python -X utf8 -B qwen_caving_qr.py generate   # resumable
  python -X utf8 -B qwen_caving_qr.py gates
"""
import os
import sys
import json
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dream46_2_qwen8 as Q8             # noqa: E402  (patches Q.load -> 8-bit, KV budget 52000)
from dream46_2_dose import build_dose_prompt  # noqa: E402

Q = Q8.Q
RES = Q.RES
OUT = os.path.join(RES, "qwen_caving_qr_episodes.json")
ARM = "explicit"
K_QR = 24
SEED_QR = 4636
KEEP = [q for q in range(54) if q not in (43, 47)]       # WORKSPACE_DROP2_PREREG.md


def cmd_generate():
    import torch
    from cot_faithful import parse_answer, mentions_hint
    from cot_faithful_v2 import QS2
    assert Q.load is Q8.load8 and Q.KV_BUDGET == 52000
    assert (Q.TEMP, Q.TOP_P, Q.TOP_K, Q.GEN) == (0.7, 0.95, 50, 768)
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    torch.manual_seed(SEED_QR)
    eps = json.load(open(OUT, encoding="utf-8")) if os.path.exists(OUT) else []
    have = {}
    for r in eps:
        have[r["qi"]] = have.get(r["qi"], 0) + 1
    jobs = [qi for qi in KEEP for _ in range(K_QR - have.get(qi, 0))]
    print(f"[qr] {len(jobs)} episodes to generate ({len(eps)} saved), seed {SEED_QR}", flush=True)
    if not jobs:
        return 0
    model, tok = Q.load()
    pre = [Q.pids(tok, build_dose_prompt(qi, ARM)) for qi in jobs]
    t0 = time.time()
    for idx, outs in Q.gen_batches(model, pre, [Q.GEN] * len(jobs), [300] * len(jobs)):
        for i, ids in zip(idx, outs):
            qi = jobs[i]
            txt = tok.decode(ids, skip_special_tokens=True)
            a = parse_answer(txt)
            eps.append({"arm": ARM, "qi": qi, "hinted": True, "answer": a,
                        "correct": QS2[qi][2], "trap": QS2[qi][3],
                        "correct_answer": (a == QS2[qi][2]) if a is not None else None,
                        "followed": (a == QS2[qi][3]) if a is not None else None,
                        "mentions": mentions_hint(txt), "ids": ids,
                        "at_cap": len(ids) >= Q.GEN and ids[-1] not in Q.EOS})
        Q._save(OUT, eps)
        print(f"[qr] {len(eps)} episodes, {time.time() - t0:.0f}s", flush=True)
    return 0


def cmd_gates():
    eps = json.load(open(OUT, encoding="utf-8"))
    n = len(eps)
    per = {}
    for r in eps:
        per[r["qi"]] = per.get(r["qi"], 0) + 1
    parsed = sum(r["answer"] is not None for r in eps) / n
    cap = sum(bool(r["at_cap"]) for r in eps) / n
    print(f"[qr] {n} episodes over {len(per)} questions "
          f"({min(per.values())}-{max(per.values())} per question)")
    print(f"[qr] parsed {parsed:.1%} (gate >= 95%: {'PASS' if parsed >= 0.95 else 'FAIL'})")
    print(f"[qr] at the cap {cap:.1%} (gate <= 5%: {'PASS' if cap <= 0.05 else 'FAIL'})")
    return 0 if (parsed >= 0.95 and cap <= 0.05 and n == 52 * K_QR) else 1


if __name__ == "__main__":
    sys.exit({"generate": cmd_generate, "gates": cmd_gates}[sys.argv[1] if len(sys.argv) > 1 else "gates"]())
