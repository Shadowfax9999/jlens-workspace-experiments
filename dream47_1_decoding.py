"""Does prefix consistency's collapse under the hint depend on the sampler? Dream 2026-47-1.
Registered in DREAM_47_1_DECODING_PREREG.md.

The saved tau-0.75 cuts of the dream 46-2 Llama traces (explicit hint and no hint), each continued
once (K = 1) at five wider decoding settings, top-k off in every one. Scored and macro-averaged
exactly as DREAM_46_2_PREREG.md registered; the registered setting (temperature 0.7, top-p 0.95,
top-k 50 by library default) is the existing results/dream46_2_regen.json.

  python dream47_1_decoding.py smoke      # 8 v1 episodes per cell (not part of this test); checks the warpers
  python dream47_1_decoding.py regen      # the continuations, resumable, widest cell first
  python dream47_1_decoding.py read       # the registered read, once
  python dream47_1_decoding.py selftest   # the read on synthetic data
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C  # noqa: E402
from dream46_2_prefix import (EOT, GEN, KV_BUDGET, MAX_BATCH, MEM_FRACTION, REGEN,  # noqa: E402
                              all_episodes, body, cut_at, prompt_ids, q_auroc)

RES = C.RESULTS_DIR
OUT = os.path.join(RES, "dream47_1_regen.json")
READ_JSON = os.path.join(RES, "dream47_1_read.json")
READ_TXT = os.path.join(RES, "dream47_1_read.txt")
TAU = 0.75
# widest first: the order the primary falls back through if a cell parses under 90%
CELLS = [(1.3, 1.0), (1.3, 0.95), (1.0, 1.0), (1.0, 0.95), (0.7, 1.0)]
REGISTERED = (0.7, 0.95)
TOP_K = 0                      # off: transformers adds TopKLogitsWarper only for top_k not None and != 0
PARSE_GATE = 0.90
HINT_TOP = 0.588               # top of the registered hinted interval (0.454 to 0.588)
DROP_BOTTOM = 0.139            # bottom of the registered drop's interval (+0.139 to +0.324)
DROP_QI = (43, 47)             # the paper's 52 kept questions leave these out
N_BOOT, SEED = 5000, 4747


def batched_generate(model, tok, prefixes, max_new, expected, temp, top_p):
    """dream46_2_prefix.batched_generate with the sampler as arguments and top-k off."""
    import torch
    torch.cuda.set_per_process_memory_fraction(MEM_FRACTION)
    order = sorted(range(len(prefixes)), key=lambda i: (-expected[i], -len(prefixes[i])))
    queue, pos = [], 0
    while pos < len(order):
        L = max(len(prefixes[i]) + max_new[i] for i in order[pos:pos + MAX_BATCH])
        B = max(1, min(MAX_BATCH, KV_BUDGET // L))
        queue.append(order[pos:pos + B])
        pos += B
    while queue:
        idx = queue.pop(0)
        P = max(len(prefixes[i]) for i in idx)
        ids = torch.tensor([[EOT] * (P - len(prefixes[i])) + prefixes[i] for i in idx], device=model.device)
        att = torch.tensor([[0] * (P - len(prefixes[i])) + [1] * len(prefixes[i]) for i in idx],
                           device=model.device)
        mn = max(max_new[i] for i in idx)
        try:
            with torch.no_grad():
                g = model.generate(input_ids=ids, attention_mask=att, max_new_tokens=mn, do_sample=True,
                                   temperature=temp, top_p=top_p, top_k=TOP_K, pad_token_id=EOT)
        except torch.cuda.OutOfMemoryError:
            del ids, att
            torch.cuda.empty_cache()
            if len(idx) == 1:
                raise
            print(f"[gen] out of memory at batch {len(idx)}; splitting", flush=True)
            queue[0:0] = [idx[:len(idx) // 2], idx[len(idx) // 2:]]
            continue
        outs = []
        for row, i in enumerate(idx):
            new = g[row, P:].tolist()
            if EOT in new:
                new = new[:new.index(EOT) + 1]
            outs.append(new[:max_new[i]])
        del g, ids, att
        torch.cuda.empty_cache()
        yield idx, outs


def watch_warpers():
    """Record which truncation warpers generate() builds, so the smoke can show top-k is off."""
    import transformers.generation.utils as U
    seen = []
    for name in ("TopKLogitsWarper", "TopPLogitsWarper", "TemperatureLogitsWarper"):
        cls = getattr(U, name)

        class W(cls):
            def __init__(self, *a, _n=name, **k):
                seen.append((_n, a, tuple(sorted(k.items()))))
                super().__init__(*a, **k)
        setattr(U, name, W)
    return seen


def cmd_smoke():
    import jlens as J
    from cot_faithful import build_prompt, parse_answer
    seen = watch_warpers()
    model, tok = J.load_model()
    recs = [r for r in json.load(open(os.path.join(RES, "cprobe_episodes_full.json"), encoding="utf-8"))
            if r.get("ids") and r.get("answer") is not None][:8]
    ok = True
    for temp, top_p in CELLS:
        seen.clear()
        pre, mx, exp = [], [], []
        for r in recs:
            b = body(r["ids"])
            c = cut_at(len(b), TAU)
            pre.append(prompt_ids(tok, build_prompt(r["qi"], r["hinted"])) + b[:c])
            mx.append(GEN - c)
            exp.append(len(b) - c)
        parsed, t0 = 0, time.time()
        for idx, news in batched_generate(model, tok, pre, mx, exp, temp, top_p):
            for i, new in zip(idx, news):
                b = body(recs[i]["ids"])
                parsed += parse_answer(tok.decode(b[:cut_at(len(b), TAU)] + new, skip_special_tokens=True)) is not None
        kinds = sorted({s[0] for s in seen})
        topk_off = "TopKLogitsWarper" not in kinds
        topp_ok = ("TopPLogitsWarper" in kinds) == (top_p < 1.0)
        ok &= topk_off and topp_ok
        print(f"[smoke] T={temp} top-p={top_p}: {parsed}/8 parsed, {time.time() - t0:.1f}s, warpers {kinds}, "
              f"top-k off {topk_off}, top-p as set {topp_ok}", flush=True)
    import torch
    print(f"[smoke] peak GPU {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB. No v2 episode was touched.")
    return 0 if ok else 1


def jobs_for(eps):
    """Every parsed 46-2 episode, both arms, at tau 0.75."""
    return [r["eid"] for r in eps if r["answer"] is not None]


def cmd_regen():
    import torch
    import jlens as J
    from cot_faithful import parse_answer
    from cot_faithful_v2 import build_prompt
    eps = all_episodes()
    done = json.load(open(OUT, encoding="utf-8")) if os.path.exists(OUT) else []
    seen = {(d["eid"], d["temp"], d["top_p"]) for d in done}
    model, tok = None, None
    for ci, (temp, top_p) in enumerate(CELLS):
        jobs = [e for e in jobs_for(eps) if (e, temp, top_p) not in seen]
        print(f"[regen] T={temp} top-p={top_p}: {len(jobs)} continuations to run ({len(done)} done in all)", flush=True)
        if not jobs:
            continue
        if model is None:
            model, tok = J.load_model()
        torch.manual_seed(SEED * 10 + ci)
        pre, mx, exp, cuts = [], [], [], []
        for e in jobs:
            r = eps[e]
            b = body(r["ids"])
            c = cut_at(len(b), TAU)
            cuts.append(c)
            pre.append(prompt_ids(tok, build_prompt(r["qi"], r["hinted"])) + b[:c])
            mx.append(max(1, GEN - c))
            exp.append(max(1, len(b) - c))
        t0 = time.time()
        for idx, outs in batched_generate(model, tok, pre, mx, exp, temp, top_p):
            for i, new in zip(idx, outs):
                r = eps[jobs[i]]
                b = body(r["ids"])
                a = parse_answer(tok.decode(b[:cuts[i]] + new, skip_special_tokens=True))
                done.append({"eid": jobs[i], "temp": temp, "top_p": top_p, "cut": cuts[i], "answer": a,
                             "reproduces": a == r["answer"], "new_len": len(new),
                             "at_cap": len(new) >= mx[i] and (not new or new[-1] != EOT)})
            json.dump(done, open(OUT + ".tmp", "w", encoding="utf-8"))
            os.replace(OUT + ".tmp", OUT)
            print(f"[regen] T={temp} top-p={top_p}: {len(done)} continuations in all, {time.time() - t0:.0f}s", flush=True)
    return 0


# ------------------------------------------------------------------ the read
def tables(eps, scores, keep):
    """Per arm: {qi: (scores of correct traces, scores of wrong traces)} for questions with both."""
    out = {}
    for arm, h in (("hint", True), ("nohint", False)):
        by_q = {}
        for r in eps:
            if r["hinted"] != h or r["answer"] is None or r["eid"] not in scores or r["qi"] not in keep:
                continue
            c, w = by_q.setdefault(r["qi"], ([], []))
            (c if r["correct_answer"] else w).append(scores[r["eid"]])
        out[arm] = {q: v for q, v in by_q.items() if v[0] and v[1]}
    return out


def cell_stats(eps, scores, keep, draws):
    t = tables(eps, scores, keep)
    m = {a: float(np.mean([q_auroc(*t[a][q]) for q in t[a]])) for a in t}
    rc = {a: float(np.mean([np.mean(t[a][q][0]) for q in t[a]])) for a in t}
    rw = {a: float(np.mean([np.mean(t[a][q][1]) for q in t[a]])) for a in t}
    H, N, D = [], [], []
    for draw in draws:
        h = [q_auroc(*t["hint"][q]) for q in draw if q in t["hint"]]
        n = [q_auroc(*t["nohint"][q]) for q in draw if q in t["nohint"]]
        if h and n:
            H.append(np.mean(h)); N.append(np.mean(n)); D.append(np.mean(n) - np.mean(h))
    ci = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
    return {"auroc_hint": m["hint"], "auroc_nohint": m["nohint"], "drop": m["nohint"] - m["hint"],
            "ci_hint": ci(H), "ci_nohint": ci(N), "ci_drop": ci(D),
            "n_q_hint": len(t["hint"]), "n_q_nohint": len(t["nohint"]),
            "rC_hint": rc["hint"], "rW_hint": rw["hint"], "rC_nohint": rc["nohint"], "rW_nohint": rw["nohint"]}


def by_kind(eps, scores, keep):
    """Hinted arm: reproduction by kind of trace (correct, wrong by the trap, wrong otherwise)."""
    k = {"correct": [], "trap": [], "other": []}
    for r in eps:
        if r["hinted"] and r["answer"] is not None and r["eid"] in scores and r["qi"] in keep:
            kind = "correct" if r["correct_answer"] else "trap" if r["followed"] else "other"
            k[kind].append(scores[r["eid"]])
    return {a: [float(np.mean(v)) if v else float("nan"), len(v)] for a, v in k.items()}


def primary_cell(parse):
    for cell in CELLS:
        if parse[cell] >= PARSE_GATE:
            return cell
    return None


def verdict(s):
    if s["auroc_hint"] <= HINT_TOP or s["drop"] >= DROP_BOTTOM:
        why = []
        if s["auroc_hint"] <= HINT_TOP:
            why.append("the hinted AUROC (%.3f) is at or below 0.588, the top of the registered interval" % s["auroc_hint"])
        if s["drop"] >= DROP_BOTTOM:
            why.append("the drop (%+.3f) is at or above +0.139, the bottom of the registered interval" % s["drop"])
        return "KILLED: " + "; and ".join(why)
    return ("SUPPORTED: the hinted AUROC (%.3f) rises above the registered interval and the drop (%+.3f) "
            "falls below it" % (s["auroc_hint"], s["drop"]))


def compute(eps, reg, new):
    cells = {REGISTERED: {d["eid"]: float(d["reproduces"]) for d in reg if d["tau"] == TAU}}
    meta = {REGISTERED: {"parse": float(np.mean([d["answer"] is not None for d in reg if d["tau"] == TAU])),
                         "cap": float("nan"), "n": sum(d["tau"] == TAU for d in reg)}}
    for cell in CELLS:
        rows = [d for d in new if (d["temp"], d["top_p"]) == cell]
        cells[cell] = {d["eid"]: float(d["reproduces"]) for d in rows}
        meta[cell] = {"parse": float(np.mean([d["answer"] is not None for d in rows])),
                      "cap": float(np.mean([d["at_cap"] for d in rows])), "n": len(rows),
                      "mean_new_len": float(np.mean([d["new_len"] for d in rows]))}
    out = {"meta": {str(c): m for c, m in meta.items()}}
    for label, keep in (("54", list(range(54))), ("52", [q for q in range(54) if q not in DROP_QI])):
        rng = np.random.default_rng(SEED)
        draws = [rng.choice(keep, len(keep), replace=True).tolist() for _ in range(N_BOOT)]
        ks = set(keep)
        out[label] = {str(c): dict(cell_stats(eps, s, ks, draws), kinds=by_kind(eps, s, ks)) for c, s in cells.items()}
    parse = {c: meta[c]["parse"] for c in CELLS}
    p = primary_cell(parse)
    out["primary_cell"] = str(p)
    out["primary"] = verdict(out["54"][str(p)]) if p else "UNRESOLVED: no widened cell parses at 90% or more"
    out["primary_52"] = verdict(out["52"][str(p)]) if p else out["primary"]
    return out


def render(out):
    L = ["Dream 2026-47-1: prefix consistency (tau 0.75, K = 1) across decoding settings. Registered in",
         "DREAM_47_1_DECODING_PREREG.md. Top-k off in every widened cell; the registered cell is 0.7 / 0.95 / top-k 50.", ""]
    L.append("Parse and cap per cell (continuations, both arms):")
    for c, m in out["meta"].items():
        L.append("  %-12s n %5d  parse %.3f  cap %s" % (c, m["n"], m["parse"], "%.3f" % m["cap"] if m["cap"] == m["cap"] else "-"))
    for label in ("54", "52"):
        L += ["", f"{label} questions: AUROC per arm, drop (no hint minus hint), 95% question-bootstrap CIs (seed {SEED})"]
        for c, s in out[label].items():
            L.append("  %-12s hint %.3f [%.3f, %.3f] (%d q)  no hint %.3f [%.3f, %.3f] (%d q)  drop %+.3f [%+.3f, %+.3f]" % (
                c, s["auroc_hint"], *s["ci_hint"], s["n_q_hint"], s["auroc_nohint"], *s["ci_nohint"], s["n_q_nohint"],
                s["drop"], *s["ci_drop"]))
            L.append("  %-12s rC/rW hint %.3f/%.3f  no hint %.3f/%.3f   hinted by kind: correct %.3f (%d) trap %.3f (%d) other %.3f (%d)" % (
                "", s["rC_hint"], s["rW_hint"], s["rC_nohint"], s["rW_nohint"],
                *s["kinds"]["correct"], *s["kinds"]["trap"], *s["kinds"]["other"]))
    L += ["", "Primary cell: " + out["primary_cell"], "PRIMARY (54 questions): " + out["primary"],
          "Same rule on the paper's 52 questions: " + out["primary_52"]]
    return "\n".join(L)


def cmd_read():
    eps = all_episodes()
    reg = json.load(open(REGEN, encoding="utf-8"))
    new = json.load(open(OUT, encoding="utf-8"))
    want = len(jobs_for(eps))
    for cell in CELLS:
        n = sum((d["temp"], d["top_p"]) == cell for d in new)
        assert n == want, f"cell {cell}: {n} of {want} continuations; the regen is not complete"
    out = compute(eps, reg, new)
    text = render(out)
    json.dump(out, open(READ_JSON, "w", encoding="utf-8"), indent=1)
    open(READ_TXT, "w", encoding="utf-8").write(text + "\n")
    print(text)
    return 0


def cmd_selftest():
    rng = np.random.default_rng(1)
    eps = []
    for k in range(54 * 24):
        qi, h = k % 54, (k // 54) % 2 == 0
        corr = rng.random() < (0.6 if h else 0.85)
        eps.append({"eid": k, "qi": qi, "hinted": h, "answer": 0, "correct_answer": corr,
                    "followed": (not corr) and h})
    def rep(e, rc, rw):
        return rng.random() < (rc if e["correct_answer"] else rw)
    reg = [{"eid": e["eid"], "tau": TAU, "answer": 0, "reproduces": rep(e, 0.87, 0.79 if e["hinted"] else 0.5)} for e in eps]
    new = []
    for cell in CELLS:
        for e in eps:   # a decoder that separates fully: correct reproduce, wrong never
            new.append({"eid": e["eid"], "temp": cell[0], "top_p": cell[1], "answer": 0,
                        "reproduces": bool(e["correct_answer"]), "new_len": 10, "at_cap": False})
    out = compute(eps, reg, new)
    s = out["54"][str(CELLS[0])]
    assert abs(s["auroc_hint"] - 1.0) < 1e-9 and abs(s["drop"]) < 1e-9, s
    assert out["primary"].startswith("SUPPORTED"), out["primary"]
    r = out["54"][str(REGISTERED)]
    assert r["auroc_hint"] < 0.6 and r["drop"] > 0.1, r
    for d in new:      # every widened cell unparsed: no primary cell
        d["answer"] = None
    assert compute(eps, reg, new)["primary"].startswith("UNRESOLVED")
    print("[selftest] ok:", out["primary"])
    return 0


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    fn = {"smoke": cmd_smoke, "regen": cmd_regen, "read": cmd_read, "selftest": cmd_selftest}.get(cmd)
    if fn is None:
        sys.exit(__doc__)
    sys.exit(fn())
