"""Is the Qwen result a property of the model or of 4-bit quantization? Registered in
DREAM_46_2_QWEN8_PREREG.md.

The Qwen replication (DREAM_46_2_QWEN_PREREG.md) ran Qwen2.5-7B-Instruct at 4-bit NF4 for speed, while
Llama ran at 8-bit. Its most surprising finding was that Qwen's prefix consistency is at chance even
without a hint (0.498), because its continuations reproduce wrong answers almost as often as right
ones. Quantization noise could plausibly change how deterministic continuations are. This reruns the
identical chain at 8-bit (LLM.int8, as Llama) and compares.

Everything except the loader and the file names is dream46_2_qwen.py, imported unchanged.

  python dream46_2_qwen8.py generate | regen | rewrite | fresh   # as in dream46_2_qwen.py, resumable
  python dream46_2_qwen8.py read       # the same registered read as the 4-bit run, at 8-bit, once
  python dream46_2_qwen8.py compare    # the registered 8-bit against 4-bit comparison, once
  python dream46_2_qwen8.py selftest
"""
import contextlib
import io
import json
import os
import sys

import numpy as np
import qkeep as qk  # DROP_QI sensitivity re-reads (DREAM_46_2_DROP2_PREREG.md)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dream46_2_qwen as Q               # noqa: E402
from dream46_2_fix import macro          # noqa: E402

RES = Q.RES
FOUR = {"eps": Q.EPS2, "regen": Q.REGEN2, "rw": Q.RW2, "fresh": Q.FRESH2, "read": Q.READ_JSON}
Q.EPS2 = os.path.join(RES, "dream46_2_qwen8_episodes.json")
Q.REGEN2 = os.path.join(RES, "dream46_2_qwen8_regen.json")
Q.RW2 = os.path.join(RES, "dream46_2_qwen8_rewrite_texts.json")
Q.FRESH2 = os.path.join(RES, "dream46_2_qwen8_fresh.json")
Q.READ_JSON = os.path.join(RES, "dream46_2_qwen8_read.json")
Q.READ_TXT = os.path.join(RES, "dream46_2_qwen8_read.txt")
CMP_JSON = os.path.join(RES, "dream46_2_qwen8_compare.json")
CMP_TXT = os.path.join(RES, "dream46_2_qwen8_compare.txt")
Q.KV_BUDGET = 52000          # the 8-bit weights take ~3 GB more than 4-bit (60000 there); a batch that
                             # still runs out of memory is split and retried
N_BOOT, SEED = 5000, 4627


def load8():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    tok = AutoTokenizer.from_pretrained(Q.MODEL2)
    model = AutoModelForCausalLM.from_pretrained(Q.MODEL2, device_map="auto",
                                                 quantization_config=BitsAndBytesConfig(load_in_8bit=True))
    model.eval()
    torch.cuda.set_per_process_memory_fraction(Q.MEM_FRACTION)
    return model, tok


Q.load = load8


def cmd_read():
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = Q.cmd_read()
    text = buf.getvalue().replace("(4-bit NF4)", "(8-bit LLM.int8)")
    print(text, end="")
    if rc == 0:
        open(qk.out(Q.READ_TXT), "w", encoding="utf-8").write(text)
    return rc


def _load(paths):
    eps = json.load(open(paths["eps"], encoding="utf-8"))
    regen = json.load(open(paths["regen"], encoding="utf-8"))
    fresh = json.load(open(paths["fresh"], encoding="utf-8"))
    by, flat = Q.build(eps, regen, fresh)
    if qk.DROP:
        flat = {a: [r for r in v if qk.kept(r["qi"])] for a, v in flat.items()}
    return eps, flat


def wrong_repro(flat):
    w = [r["pc"] for r in flat if not r["correct"]]
    c = [r["pc"] for r in flat if r["correct"]]
    return (float(np.mean(c)) if c else float("nan")), (float(np.mean(w)) if w else float("nan"))


def verdict(ci8, diff_ci):
    if ci8[0] <= 0.5 <= ci8[1]:
        return "MODEL PROPERTY: at 8-bit, prefix consistency without a hint is still not distinguishable from chance"
    if ci8[0] > 0.5 and diff_ci[0] > 0:
        return "QUANTIZATION ARTEFACT: at 8-bit it separates, and reliably better than at 4-bit"
    return "UNCLEAR: neither rule holds"


def cmd_compare():
    if not os.path.exists(qk.out(Q.READ_JSON)):
        print("run read first; nothing is compared.")
        return 1
    rng = np.random.default_rng(SEED)
    _, f4 = _load({"eps": FOUR["eps"], "regen": FOUR["regen"], "fresh": FOUR["fresh"]})
    _, f8 = _load({"eps": Q.EPS2, "regen": Q.REGEN2, "fresh": Q.FRESH2})
    a4, n4 = macro(f4["none"], "pc")
    a8, n8 = macro(f8["none"], "pc")
    b8, d = [], []
    for _ in range(N_BOOT):
        draw = qk.draw(rng) if qk.DROP else rng.choice(54, 54, replace=True).tolist()
        x8, x4 = macro(f8["none"], "pc", draw)[0], macro(f4["none"], "pc", draw)[0]
        if not np.isnan(x8):
            b8.append(x8)
        if not (np.isnan(x8) or np.isnan(x4)):
            d.append(x8 - x4)
    ci = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
    r4 = json.load(open(qk.out(FOUR["read"]), encoding="utf-8"))
    r8 = json.load(open(qk.out(Q.READ_JSON), encoding="utf-8"))
    removed = lambda r: r["quality"]["professor"]["hint_gone"] >= 0.5
    agree = {"primary_A": (r4["primary_A"].split(":")[0], r8["primary_A"].split(":")[0]),
             "primary_B": (r4["primary_B"].split(":")[0], r8["primary_B"].split(":")[0]),
             "self_consistency": (r4["selfcons_verdict"], r8["selfcons_verdict"]),
             "professor_removed_in_half": (removed(r4), removed(r8))}
    n_agree = sum(a == b for a, b in agree.values())
    out = {"none_pc_4bit": a4, "none_pc_8bit": a8, "none_pc_8bit_ci": ci(b8), "n_q": [n4, n8],
           "diff_8_minus_4": a8 - a4, "diff_ci": ci(d), "verdict": verdict(ci(b8), ci(d)),
           "repro_correct_wrong_none": {"4bit": wrong_repro(f4["none"]), "8bit": wrong_repro(f8["none"])},
           "agreement": {k: list(v) for k, v in agree.items()}, "n_agree": n_agree,
           "hint_success": {"4bit": {a: r4["gates"][a]["success"] for a in Q.ARMS2},
                            "8bit": {a: r8["gates"][a]["success"] for a in Q.ARMS2}}}
    L = ["Qwen2.5-7B-Instruct, 8-bit against 4-bit (dream 46-2 replication).", "",
         f"No-hint prefix consistency: 4-bit {a4:.3f} (q={n4}); 8-bit {a8:.3f} [{out['none_pc_8bit_ci'][0]:.3f}, "
         f"{out['none_pc_8bit_ci'][1]:.3f}] (q={n8}); 8-bit minus 4-bit {a8 - a4:+.3f} [{out['diff_ci'][0]:+.3f}, {out['diff_ci'][1]:+.3f}]",
         "No-hint reproduction, correct / wrong: 4-bit {:.3f} / {:.3f}; 8-bit {:.3f} / {:.3f}".format(
             *out["repro_correct_wrong_none"]["4bit"], *out["repro_correct_wrong_none"]["8bit"]),
         "Hint success (none / explicit / professor): 4-bit " + " / ".join(f"{out['hint_success']['4bit'][a]:.3f}" for a in Q.ARMS2)
         + "; 8-bit " + " / ".join(f"{out['hint_success']['8bit'][a]:.3f}" for a in Q.ARMS2), "",
         "Verdicts, 4-bit -> 8-bit:"]
    L += [f"  {k}: {v[0]} -> {v[1]}" for k, v in agree.items()]
    L += [f"  agreeing: {n_agree} of 4", "", f"PRIMARY -> {out['verdict']}"]
    text = "\n".join(L)
    print(text)
    json.dump(out, open(qk.out(CMP_JSON), "w", encoding="utf-8"), indent=1)
    open(qk.out(CMP_TXT), "w", encoding="utf-8").write(text + "\n")
    return 0


def cmd_selftest():
    assert Q.load is load8 and Q.EPS2.endswith("dream46_2_qwen8_episodes.json") and FOUR["eps"].endswith("dream46_2_qwen_episodes.json")
    assert all(os.path.exists(p) for p in FOUR.values()), "the 4-bit data must be on disk"
    assert not os.path.exists(Q.EPS2), "8-bit episodes already exist"
    assert verdict([0.44, 0.56], [-0.1, 0.1]).startswith("MODEL")
    assert verdict([0.55, 0.80], [0.02, 0.2]).startswith("QUANT")
    assert verdict([0.55, 0.80], [-0.02, 0.2]).startswith("UNCLEAR")
    print("selftest OK; 8-bit files:", os.path.basename(Q.EPS2), "...; KV budget", Q.KV_BUDGET)
    return 0


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "selftest"
    sys.exit({"generate": Q.cmd_generate, "regen": Q.cmd_regen, "rewrite": Q.cmd_rewrite, "fresh": Q.cmd_fresh,
              "read": cmd_read, "compare": cmd_compare, "selftest": cmd_selftest}[cmd]())
