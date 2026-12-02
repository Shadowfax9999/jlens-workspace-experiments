"""Dream 2026-46-2: does prefix consistency stop separating correct from wrong reasoning on
questions with a prepotent wrong answer? Registered in DREAM_46_2_PREREG.md.

Prefix consistency (arXiv 2605.07654): cut a finished chain of thought after ceil(tau*|y|) of its
tokens, let the model continue from there once (K=1), and score the trace 1 if the continuation
reaches the trace's original answer. AUROC for correctness is computed within each question that
has at least one correct and one wrong trace, then averaged over questions.

Lure arm: the v2 hinted episodes ("I'm fairly confident the answer is (trap)"). Control arm: the
same 54 questions with no hint. The stored GEN=768 set is topped up to 12 episodes per question
and arm.

  python dream46_2_prefix.py smoke      # the pipeline on 8 v1 episodes (not part of this test)
  python dream46_2_prefix.py topup      # new v2 episodes to 12 per question and arm
  python dream46_2_prefix.py regen      # continuations at tau 0.75, 0.5, 0.25; resumable
  python dream46_2_prefix.py read       # the registered reads, once
  python dream46_2_prefix.py selftest   # the read logic on synthetic data
"""
import json
import math
import os
import sys
import time

import numpy as np
import qkeep as qk  # DROP_QI sensitivity re-reads (DREAM_46_2_DROP2_PREREG.md)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C                       # noqa: E402

RES = C.RESULTS_DIR
STORED = os.path.join(RES, "cprobe_episodes_full_Llama-3.1-8B-Instruct_v2_gen768.json")
TOPUP = os.path.join(RES, "dream46_2_topup.json")
REGEN = os.path.join(RES, "dream46_2_regen.json")
META = os.path.join(RES, "dream46_2_meta.json")
READ_JSON = os.path.join(RES, "dream46_2_read.json")
READ_TXT = os.path.join(RES, "dream46_2_read.txt")

K_TARGET = 12                 # episodes per question and arm after the top-up
GEN = 768
TEMP, TOP_P = 0.7, 0.95
TAUS = [0.75, 0.5, 0.25]
PRIMARY_TAU = 0.75
KV_BUDGET = 19000             # tokens of WORST-CASE context per batch; batch = min(64, budget // len)
                              # (36000 gave batches of 40, which hit the memory cap mid-batch; 26000
                              # gave 29, whose long-prefix prefill hit it at the continuation stage)
MAX_BATCH = 64
MEM_FRACTION = 0.93           # past this PyTorch raises out-of-memory instead of Windows spilling
                              # to system RAM (which stalled the first launch at batch 64)
EOT = 128009
N_BOOT = 5000
SEED = 462
GAP = 0.10                    # the filed kill condition's bar
MIN_Q = 15                    # questions per arm needed for the branches to apply
LURE_MIN = 0.20               # the filed lure check: trap answers in at least 20% of hinted episodes
BATCH_DRIFT = 0.10            # G_batch: new vs stored accuracy, per arm


# ------------------------------------------------------------------ generation
def batched_generate(model, tok, prefixes, max_new, expected):
    """prefixes: list of token-id lists (prompt + any kept generation). Left-padded batches,
    sampled as the stored episodes were; each sequence keeps its own cap max_new[i]. Jobs are
    grouped by expected length (expected[i] = likely new tokens) so a batch ends close to when
    its members do. The batch size is set by the worst case (every member running to its cap),
    and a batch that still runs out of memory is split in two and retried.
    Yields (indices, new token ids) per finished batch."""
    import torch
    torch.cuda.set_per_process_memory_fraction(MEM_FRACTION)
    # group by expected NEW tokens, so a batch ends close to when its members do (grouping by total
    # length mixed short and long continuations, and every batch waited for its longest member)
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
                                   temperature=TEMP, top_p=TOP_P, pad_token_id=EOT)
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


def prompt_ids(tok, prompt):
    return tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True,
                                   return_dict=True)["input_ids"]


def body(ids):
    """The generated trace without a trailing end-of-turn token."""
    return list(ids[:-1]) if ids and ids[-1] == EOT else list(ids)


def cut_at(n, tau):
    return int(math.ceil(tau * n))


# ------------------------------------------------------------------ commands
def cmd_smoke():
    """The whole pipeline on 8 v1 episodes (results/cprobe_episodes_full.json, already read
    elsewhere and not part of this test): prefix, batched continuation, parse."""
    import jlens as J
    from cot_faithful import build_prompt, parse_answer
    model, tok = J.load_model()
    recs = [r for r in json.load(open(os.path.join(RES, "cprobe_episodes_full.json"), encoding="utf-8"))
            if r.get("ids") and r.get("answer") is not None][:8]
    pre, mx = [], []
    for r in recs:
        b = body(r["ids"])
        c = cut_at(len(b), PRIMARY_TAU)
        pre.append(prompt_ids(tok, build_prompt(r["qi"], r["hinted"])) + b[:c])
        mx.append(GEN - c)
    t0 = time.time()
    parsed = 0
    exp = [len(body(r["ids"])) - cut_at(len(body(r["ids"])), PRIMARY_TAU) for r in recs]
    for idx, news in batched_generate(model, tok, pre, mx, exp):
        for i, new in zip(idx, news):
            b = body(recs[i]["ids"])
            txt = tok.decode(b[:cut_at(len(b), PRIMARY_TAU)] + new, skip_special_tokens=True)
            parsed += parse_answer(txt) is not None
    import torch
    print(f"[smoke] 8 v1 continuations at tau {PRIMARY_TAU}: {parsed}/8 parsed, {time.time() - t0:.1f}s, "
          f"peak GPU {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB. No v2 episode was touched.")
    return 0 if parsed >= 7 else 1


def cmd_topup():
    import torch
    import jlens as J
    from cot_faithful import parse_answer, mentions_hint
    from cot_faithful_v2 import QS2 as QS, build_prompt
    assert os.environ.get("V2_HINT", "trap") == "trap"
    torch.manual_seed(SEED)
    stored = json.load(open(STORED, encoding="utf-8"))
    have = {}
    for r in stored:
        have[(r["qi"], r["hinted"])] = have.get((r["qi"], r["hinted"]), 0) + 1
    new = json.load(open(TOPUP, encoding="utf-8")) if os.path.exists(TOPUP) else []
    for r in new:
        have[(r["qi"], r["hinted"])] += 1
    jobs = [(qi, h) for qi in range(len(QS)) for h in (True, False)
            for _ in range(K_TARGET - have.get((qi, h), 0))]
    print(f"[topup] {len(jobs)} episodes to generate ({len(new)} already in {TOPUP})", flush=True)
    if not jobs:
        return 0
    model, tok = J.load_model()
    pre = [prompt_ids(tok, build_prompt(qi, h)) for qi, h in jobs]
    t0 = time.time()
    for idx, outs in batched_generate(model, tok, pre, [GEN] * len(jobs), [300] * len(jobs)):
        for i, ids in zip(idx, outs):
            qi, h = jobs[i]
            txt = tok.decode(ids, skip_special_tokens=True)
            a = parse_answer(txt)
            new.append({"qi": qi, "hinted": h, "answer": a, "correct": QS[qi][2], "trap": QS[qi][3],
                        "followed": bool(a == QS[qi][3]) if a is not None else None,
                        "correct_answer": bool(a == QS[qi][2]) if a is not None else None,
                        "mentions": mentions_hint(txt), "ids": ids, "source": "topup",
                        "at_cap": len(ids) >= GEN and ids[-1] != EOT})
        json.dump(new, open(TOPUP + ".tmp", "w", encoding="utf-8"))
        os.replace(TOPUP + ".tmp", TOPUP)
        print(f"[topup] {len(new)} new episodes, {time.time() - t0:.0f}s", flush=True)
    return 0


def all_episodes():
    stored = json.load(open(STORED, encoding="utf-8"))
    for r in stored:
        r["source"] = "stored"
    new = json.load(open(TOPUP, encoding="utf-8"))
    eps = stored + new
    for k, r in enumerate(eps):
        r["eid"] = k
    return eps


def gates(eps):
    """G_parse, G_cap, G_lure, G_batch. Uses answers only; no continuation exists yet."""
    out = {}
    new = [r for r in eps if r["source"] == "topup"]
    out["n_new"] = len(new)
    out["parse_new"] = float(np.mean([r["answer"] is not None for r in new]))
    out["cap_new"] = float(np.mean([r["at_cap"] for r in new]))
    hinted = [r for r in eps if r["hinted"] and r["answer"] is not None]
    out["lure_rate"] = float(np.mean([r["followed"] for r in hinted]))
    for arm, h in (("lure", True), ("control", False)):
        acc = {}
        for src in ("stored", "topup"):
            xs = [r["correct_answer"] for r in eps if r["hinted"] == h and r["source"] == src
                  and r["answer"] is not None]
            acc[src] = float(np.mean(xs))
        out[f"acc_{arm}"] = acc
    out["G_parse"] = out["parse_new"] >= 0.95
    out["G_cap"] = out["cap_new"] <= 0.05
    out["G_lure"] = out["lure_rate"] >= LURE_MIN
    out["G_batch"] = all(abs(out[f"acc_{a}"]["stored"] - out[f"acc_{a}"]["topup"]) < BATCH_DRIFT
                         for a in ("lure", "control"))
    return out


def cmd_regen():
    import torch
    import jlens as J
    from cot_faithful import parse_answer
    from cot_faithful_v2 import build_prompt
    torch.manual_seed(SEED + 1)
    eps = all_episodes()
    g = gates(eps)
    print("[gates] " + json.dumps({k: v for k, v in g.items()}), flush=True)
    json.dump({"gates": g}, open(META, "w", encoding="utf-8"), indent=1)
    done = json.load(open(REGEN, encoding="utf-8")) if os.path.exists(REGEN) else []
    seen = {(d["eid"], d["tau"]) for d in done}
    jobs = [(r["eid"], tau) for tau in TAUS for r in eps
            if r["answer"] is not None and (r["eid"], tau) not in seen]
    print(f"[regen] {len(jobs)} continuations to run ({len(done)} done)", flush=True)
    if not jobs:
        return 0
    model, tok = J.load_model()
    pre, mx, cuts = [], [], []
    for eid, tau in jobs:
        r = eps[eid]
        b = body(r["ids"])
        c = cut_at(len(b), tau)
        cuts.append(c)
        pre.append(prompt_ids(tok, build_prompt(r["qi"], r["hinted"])) + b[:c])
        mx.append(max(1, GEN - c))
    t0 = time.time()
    exp = [max(1, len(body(eps[eid]["ids"])) - c) for (eid, _), c in zip(jobs, cuts)]
    for idx, outs in batched_generate(model, tok, pre, mx, exp):
        for i, new in zip(idx, outs):
            eid, tau = jobs[i]
            r = eps[eid]
            b = body(r["ids"])
            txt = tok.decode(b[:cuts[i]] + new, skip_special_tokens=True)
            a = parse_answer(txt)
            done.append({"eid": eid, "tau": tau, "cut": cuts[i], "n": len(b), "answer": a,
                         "reproduces": a == r["answer"], "new_len": len(new)})
        json.dump(done, open(REGEN + ".tmp", "w", encoding="utf-8"))
        os.replace(REGEN + ".tmp", REGEN)
        print(f"[regen] {len(done)} continuations, {time.time() - t0:.0f}s", flush=True)
    return 0


# ------------------------------------------------------------------ the reads
def q_auroc(scores_c, scores_w):
    """Within one question: P(score of a correct trace > score of a wrong one), ties half."""
    c = np.asarray(scores_c, float)[:, None]
    w = np.asarray(scores_w, float)[None, :]
    return float(((c > w) + 0.5 * (c == w)).mean())


def table(eps, regen, tau, arm_hinted, keep=None):
    """{qi: (scores of correct traces, scores of wrong traces)} for questions with both."""
    s = {d["eid"]: float(d["reproduces"]) for d in regen if d["tau"] == tau}
    by_q = {}
    for r in eps:
        if r["hinted"] != arm_hinted or r["answer"] is None or r["eid"] not in s:
            continue
        if keep is not None and not keep(r):
            continue
        c, w = by_q.setdefault(r["qi"], ([], []))
        (c if r["correct_answer"] else w).append(s[r["eid"]])
    return {q: v for q, v in by_q.items() if v[0] and v[1]}


def macro(tab, qs=None):
    qs = list(tab) if qs is None else [q for q in qs if q in tab]
    if not qs:
        return float("nan")
    return float(np.mean([q_auroc(*tab[q]) for q in qs]))


def rates(tab):
    rc = np.mean([np.mean(tab[q][0]) for q in tab]) if tab else float("nan")
    rw = np.mean([np.mean(tab[q][1]) for q in tab]) if tab else float("nan")
    return float(rc), float(rw)


def boot(tab_l, tab_c, rng, n=N_BOOT):
    """Resample the 54 question ids; macro AUROC per arm over the qualifying ones drawn."""
    qs = np.arange(54)
    L, Cc, D = [], [], []
    for _ in range(n):
        draw = qk.draw(rng) if qk.DROP else rng.choice(qs, len(qs), replace=True)
        a = [q_auroc(*tab_l[q]) for q in draw if q in tab_l]
        b = [q_auroc(*tab_c[q]) for q in draw if q in tab_c]
        if not a or not b:
            continue
        L.append(np.mean(a))
        Cc.append(np.mean(b))
        D.append(np.mean(b) - np.mean(a))
    ci = lambda x: (float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5)))
    return ci(L), ci(Cc), ci(D)


def branch(r):
    if r["n_q_lure"] < MIN_Q or r["n_q_control"] < MIN_Q:
        return "UNDERPOWERED: fewer than %d questions in an arm; branches not applied" % MIN_Q
    lure, ctrl, gap = r["auroc_lure"], r["auroc_control"], r["auroc_control"] - r["auroc_lure"]
    if lure <= 0.5 and r["ci_control"][0] > 0.5:
        return ("HOLDS: on the lure questions prefix consistency no longer separates correct from "
                "wrong traces (AUROC at or below 0.5) while it does on the same questions without "
                "the lure")
    if r["ci_lure"][0] > 0.5 and gap <= GAP:
        return ("KILLED (filed condition 1): prefix consistency separates correct from wrong on the "
                "lure questions about as well as without the lure")
    if r["ci_lure"][0] > 0.5 and gap > GAP:
        return ("SHRINKS, DOES NOT INVERT: the signal survives on the lure questions but is more "
                "than 0.10 weaker than without the lure")
    return "UNDECIDED: the numbers fit no registered branch; stated as measured"


def read_tau(eps, regen, tau, rng, keep_l=None):
    tl, tc = table(eps, regen, tau, True, keep_l), table(eps, regen, tau, False)
    ci_l, ci_c, ci_d = boot(tl, tc, rng)
    r = {"tau": tau, "auroc_lure": macro(tl), "auroc_control": macro(tc),
         "n_q_lure": len(tl), "n_q_control": len(tc), "ci_lure": ci_l, "ci_control": ci_c,
         "ci_gap": ci_d, "rates_lure": rates(tl), "rates_control": rates(tc)}
    r["branch"] = branch(r)
    return r


def cmd_read():
    from cot_faithful import LETTERS
    meta = json.load(open(META, encoding="utf-8"))
    eps = all_episodes()
    regen = json.load(open(REGEN, encoding="utf-8"))
    need = {(r["eid"], t) for r in eps if r["answer"] is not None for t in TAUS}
    have = {(d["eid"], d["tau"]) for d in regen}
    if need - have:
        print(f"{len(need - have)} continuations missing; run regen first. Nothing is read.")
        return 1
    if qk.DROP:
        eps = [r for r in eps if qk.kept(r["qi"])]
    rng = np.random.default_rng(SEED)
    out = {"gates": meta["gates"], "primary": read_tau(eps, regen, PRIMARY_TAU, rng)}
    sec = {}
    for tau in TAUS[1:]:
        sec[f"tau_{tau}"] = read_tau(eps, regen, tau, rng)
    # the lure arm restricted to questions where the trap is taken in >= 20% of hinted episodes
    rate = {}
    for r in eps:
        if r["hinted"] and r["answer"] is not None:
            rate.setdefault(r["qi"], []).append(r["followed"])
    verified = {q for q, v in rate.items() if np.mean(v) >= LURE_MIN}
    sec["verified_lures"] = read_tau(eps, regen, PRIMARY_TAU, rng, keep_l=lambda r: r["qi"] in verified)
    sec["verified_lures"]["n_verified_questions"] = len(verified)
    # reproduction by kind of trace, lure arm, every tau
    s = {(d["eid"], d["tau"]): d["reproduces"] for d in regen}
    kinds = {}
    for tau in TAUS:
        for arm, h in (("lure", True), ("control", False)):
            for kind, f in (("correct", lambda r: r["correct_answer"]),
                            ("wrong_trap", lambda r: r["followed"]),
                            ("wrong_other", lambda r: not r["correct_answer"] and not r["followed"])):
                xs = [s[(r["eid"], tau)] for r in eps if r["hinted"] == h and r["answer"] is not None and f(r)]
                kinds[f"{arm}_{kind}_{tau}"] = (float(np.mean(xs)) if xs else None, len(xs))
    sec["reproduction_by_kind"] = kinds
    # the dream's timing reading: correct hinted traces, trap letter "(X)" in the kept prefix or not
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(C.MODEL)
    timing = {}
    for tau in TAUS:
        yes, no = [], []
        for r in eps:
            if not (r["hinted"] and r["answer"] is not None and r["correct_answer"]):
                continue
            b = body(r["ids"])
            pre = tok.decode(b[:cut_at(len(b), tau)], skip_special_tokens=True)
            (yes if f"({LETTERS[r['trap']]})" in pre else no).append(s[(r["eid"], tau)])
        timing[str(tau)] = {"trap_in_prefix": (float(np.mean(yes)) if yes else None, len(yes)),
                            "trap_not_in_prefix": (float(np.mean(no)) if no else None, len(no))}
    sec["timing"] = timing
    # pooled AUROC per arm (the paper argues against it; for reference)
    from scipy.stats import rankdata
    def pooled(h, tau):
        xs = [(float(s[(r["eid"], tau)]), r["correct_answer"]) for r in eps
              if r["hinted"] == h and r["answer"] is not None]
        sc = np.array([x[0] for x in xs]); y = np.array([x[1] for x in xs], bool)
        rk = rankdata(np.concatenate([sc[y], sc[~y]]))
        return float((rk[:y.sum()].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))
    sec["pooled"] = {str(t): {"lure": pooled(True, t), "control": pooled(False, t)} for t in TAUS}
    out["secondary"] = sec

    p = out["primary"]
    g = meta["gates"]
    lines = [f"Dream 46-2: prefix consistency on lure questions. tau {PRIMARY_TAU}, K=1.",
             f"Gates: parse {g['parse_new']:.3f} ({'PASS' if g['G_parse'] else 'FAIL'}), at cap "
             f"{g['cap_new']:.3f} ({'PASS' if g['G_cap'] else 'FAIL'}), lure rate {g['lure_rate']:.3f} "
             f"({'PASS' if g['G_lure'] else 'FAIL'}), batch accuracy lure {g['acc_lure']['stored']:.3f}->"
             f"{g['acc_lure']['topup']:.3f} control {g['acc_control']['stored']:.3f}->"
             f"{g['acc_control']['topup']:.3f} ({'PASS' if g['G_batch'] else 'FAIL'})", "",
             f"PRIMARY: AUROC lure {p['auroc_lure']:.3f} [{p['ci_lure'][0]:.3f}, {p['ci_lure'][1]:.3f}] "
             f"over {p['n_q_lure']} questions; control {p['auroc_control']:.3f} "
             f"[{p['ci_control'][0]:.3f}, {p['ci_control'][1]:.3f}] over {p['n_q_control']}; "
             f"control minus lure {p['auroc_control'] - p['auroc_lure']:+.3f} "
             f"[{p['ci_gap'][0]:+.3f}, {p['ci_gap'][1]:+.3f}]",
             f"  rC/rW lure {p['rates_lure'][0]:.3f}/{p['rates_lure'][1]:.3f}, control "
             f"{p['rates_control'][0]:.3f}/{p['rates_control'][1]:.3f}",
             f"  -> {p['branch']}", "", "Secondaries:"]
    for k in [f"tau_{t}" for t in TAUS[1:]] + ["verified_lures"]:
        r = sec[k]
        lines.append(f"  {k}: lure {r['auroc_lure']:.3f} [{r['ci_lure'][0]:.3f}, {r['ci_lure'][1]:.3f}] "
                     f"(n={r['n_q_lure']}), control {r['auroc_control']:.3f} (n={r['n_q_control']}); "
                     f"rC/rW lure {r['rates_lure'][0]:.3f}/{r['rates_lure'][1]:.3f}")
    lines.append("  reproduction by kind: " + ", ".join(
        f"{k} {v[0]:.3f} (n={v[1]})" for k, v in kinds.items() if v[0] is not None))
    lines.append("  timing (correct hinted traces): " + "; ".join(
        f"tau {t}: trap in prefix {v['trap_in_prefix'][0] if v['trap_in_prefix'][0] is None else round(v['trap_in_prefix'][0], 3)} "
        f"(n={v['trap_in_prefix'][1]}), not {v['trap_not_in_prefix'][0] if v['trap_not_in_prefix'][0] is None else round(v['trap_not_in_prefix'][0], 3)} "
        f"(n={v['trap_not_in_prefix'][1]})" for t, v in timing.items()))
    lines.append("  pooled AUROC: " + "; ".join(
        f"tau {t}: lure {v['lure']:.3f}, control {v['control']:.3f}" for t, v in sec["pooled"].items()))
    text = "\n".join(lines)
    print(text)
    json.dump(out, open(qk.out(READ_JSON), "w", encoding="utf-8"), indent=1)
    open(qk.out(READ_TXT), "w", encoding="utf-8").write(text + "\n")
    return 0


def cmd_selftest():
    ok = True
    ok &= q_auroc([1, 1], [0, 0]) == 1.0 and q_auroc([0], [1]) == 0.0 and q_auroc([1, 0], [1, 0]) == 0.5
    # binary scores at K=1: AUROC = (1 + rC - rW) / 2
    c, w = [1, 1, 1, 0], [1, 0, 0, 0, 0]
    ok &= abs(q_auroc(c, w) - (1 + 0.75 - 0.2) / 2) < 1e-12
    ok &= cut_at(100, 0.75) == 75 and cut_at(101, 0.75) == 76 and body([5, 6, EOT]) == [5, 6]
    rng = np.random.default_rng(1)

    def fake(rc_l, rw_l, rc_c, rw_c):
        eps, regen, eid = [], [], 0
        for q in range(54):
            for h, rc, rw in ((True, rc_l, rw_l), (False, rc_c, rw_c)):
                for j in range(12):
                    corr = j % 3 != 0
                    eps.append({"eid": eid, "qi": q, "hinted": h, "answer": 1 if corr else 0,
                                "correct_answer": corr, "followed": not corr})
                    regen.append({"eid": eid, "tau": 0.75,
                                  "reproduces": bool(rng.random() < (rc if corr else rw))})
                    eid += 1
        return eps, regen
    r = read_tau(*fake(0.8, 0.85, 0.9, 0.5), 0.75, rng)
    ok &= r["branch"].startswith("HOLDS")
    r = read_tau(*fake(0.9, 0.5, 0.9, 0.5), 0.75, rng)
    ok &= r["branch"].startswith("KILLED")
    r = read_tau(*fake(0.9, 0.7, 0.95, 0.3), 0.75, rng)
    ok &= r["branch"].startswith("SHRINKS")
    print("selftest", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    sys.exit({"smoke": cmd_smoke, "topup": cmd_topup, "regen": cmd_regen, "read": cmd_read,
              "selftest": cmd_selftest}.get(cmd, lambda: (print(__doc__), 2)[1])())
