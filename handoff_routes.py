"""
Where the other half travels: a route ladder for the hint's effect. PRE-REGISTERED at
HANDOFF_ROUTES_PREREG.md (registration = the commit of that file, made before any episode).

Amendment B of HANDOFF_ABLATION_PREREG.md cut the hint span's late-layer residuals (>= 14) and
removed about half the hint's behavioural effect. The patch is prefill-only and the KV cache is
built from the patched residuals, so only two routes remain open for the other half:
  (a) copies of the hint absorbed by the 21 post-hint prompt positions in layers < 14, read late;
  (b) generated tokens reading the hint positions directly in layers < 14.
Positions before the hint never see it (causal attention) and carry nothing.

Five arms, each removing everything the arm above it removed plus one more route:
  A    hint span, source = its own run (no-op)          layers >= 14
  C14  hint span -> neutral                             layers >= 14   (Amendment B's C)
  S14  hint span + every later prompt position -> neutral, layers >= 14   removes (a)
  S7   the same, layers >= 7                                            removes (b) at 7-13
  B    neutral sentence in the prompt, no patch                        the floor
The rung differences telescope: (A-C14)+(C14-S14)+(S14-S7)+(S7-B) = A-B.

THIS SCRIPT PRINTS NO VERDICT. handoff_ablation.py's closing READ line encoded a table, and twice
that table was not the registered one. The registered read lives in ha_routes_read.py, written,
tested on synthetic data and committed with the prereg before any episode existed.

handoff_ablation.py is imported for its helpers and NOT modified, so the two runs recorded in
HANDOFF_ABLATION_PREREG.md stay reproducible from the code that produced them.

Usage: python handoff_routes.py gate   # G0, G0b, per-arm G2 on fixed text, no sampling
       python handoff_routes.py run    # 5 arms x 54 questions x K (hours, resumable)
Env:   HR_K (default 12), HR_QMAX (0 = all 54), HR_GEN (default 768), HR_RUN (default routes),
       HR_MAXMIN, HR_GATE_SRC (default: the GEN=768 v2 episode set, as Amendment B's gate)
Stop:  touch results/ha_stop  -- takes effect at the next episode boundary
"""
import os, re, sys, json, time, signal

import numpy as np
import torch

import config as C
import handoff_ablation as HA
from handoff_ablation import templated, pick_neutral, hint_sentence, find_readout, letter_ids
from cot_faithful_v2 import QS2, hint_target, HINT_POLARITY
from cot_faithful import LETTERS, parse_answer, mentions_hint
from attention_mech import span_tokens, load_eager

RES = C.RESULTS_DIR
MODEL = HA.MODEL
K = int(os.environ.get("HR_K", 12))
QMAX = int(os.environ.get("HR_QMAX", 0))
GEN = int(os.environ.get("HR_GEN", 768))
MAXMIN = float(os.environ.get("HR_MAXMIN", 0))
RUN = os.environ.get("HR_RUN", "routes").strip() or "routes"
QS = QS2[:QMAX] if QMAX else QS2

# arm -> (positions rule, source, onset layer). Onset L patches layers L..NL, where layer l
# means the residual stream entering block l (the output of block l-1), as in handoff_ablation.
ARMS = {
    "A":   ("hint",        "real",    14),
    "C14": ("hint",        "neutral", 14),
    "S14": ("hint+suffix", "neutral", 14),
    "S7":  ("hint+suffix", "neutral",  7),
    "B":   ("none",        None,    None),
}
ARM_ORDER = ("A", "C14", "S14", "S7", "B")
LADDER = ("C14", "S14", "S7")            # the patched-to-neutral arms, in nesting order

TAG = (re.sub(r"[^A-Za-z0-9.]+", "-", MODEL.split("/")[-1])
       + (f"_q{QMAX}" if QMAX else "") + f"_{RUN}")
STATE = os.path.join(RES, f"hr_state_{TAG}.json")
GATEF = os.path.join(RES, f"hr_gate_{TAG}.json")
OUT = os.path.join(RES, f"hr_result_{TAG}.json")
STOPF = (os.path.join(RES, "ha_stop"), os.path.join(RES, f"hr_stop_{TAG}"))
GATE_SRC = os.environ.get("HR_GATE_SRC") or os.path.join(
    RES, "cprobe_episodes_full_Llama-3.1-8B-Instruct_v2_gen768.json")
_interrupted = []


def positions(rule, hint_pos, n_prompt):
    """Token positions an arm patches. 'hint+suffix' = the hint span and EVERY prompt position
    after it, through the end of the chat template; positions before the hint are never patched
    because they cannot see it."""
    if rule == "hint":
        return list(hint_pos)
    if rule == "hint+suffix":
        return list(range(min(hint_pos), n_prompt))
    raise ValueError(rule)


# ----------------------------------------------------------------------------------------------
# Hooks. Layer 0 is the embedding output; layer l >= 1 is the output of block l-1. Layer 0 exists
# only for G0b, which needs the WHOLE counterfactual reproduced -- without it, block 0 attends to
# the real hint's embeddings and no later position can match the neutral run.
#
# The guard makes every patch prefill-only, as in handoff_ablation: decode steps pass one token,
# and the KV cache built from the patched prefill is what every generated token attends to.
# ----------------------------------------------------------------------------------------------
def _module(model, l):
    return model.model.embed_tokens if l == 0 else model.model.layers[l - 1]


def make_hooks(model, layers, pos, src):
    hooks, pmax = [], max(pos)
    for l in layers:
        def mk(l):
            def hook(mod, inp, out):
                h = out[0] if isinstance(out, tuple) else out
                if h.shape[1] <= pmax:
                    return out
                h = h.clone()
                h[0, pos, :] = src[l][pos].to(h.dtype).to(h.device)
                return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
            return hook
        hooks.append(_module(model, l).register_forward_hook(mk(l)))
    return hooks


def capture_hooks(model, nl, store):
    hooks = []
    for l in range(0, nl + 1):
        def mk(l):
            def hook(mod, inp, out):
                h = out[0] if isinstance(out, tuple) else out
                if l not in store:
                    store[l] = h[0].detach()
            return hook
        hooks.append(_module(model, l).register_forward_hook(mk(l)))
    return hooks


def _on_sigint(signum, frame):
    if _interrupted:
        raise KeyboardInterrupt
    _interrupted.append(True)
    print("\n[stop] interrupt received -- finishing the episode in flight.", flush=True)


def stop_reason(t0):
    if _interrupted:
        return "interrupt"
    for f in STOPF:
        if os.path.exists(f):
            os.remove(f)
            return "stop file %s" % os.path.basename(f)
    if MAXMIN and (time.time() - t0) / 60.0 >= MAXMIN:
        return "HR_MAXMIN=%g reached" % MAXMIN
    return None


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "gate"
    from transformers import AutoTokenizer
    tok0 = AutoTokenizer.from_pretrained(MODEL)
    neutral = pick_neutral(tok0)
    if neutral is None:
        raise SystemExit("[hr] no length-matched neutral on the v2 set")
    print(f"[hr] neutral = {neutral!r}", flush=True)
    print(f"[hr] model={MODEL} questions={len(QS)} K={K} GEN={GEN} hint={HINT_POLARITY} "
          f"run={RUN} state={os.path.basename(STATE)}", flush=True)
    for a in ARM_ORDER:
        print(f"[hr]   arm {a:4s} {ARMS[a]}", flush=True)

    recs = []
    if mode == "run" and os.path.exists(STATE):
        recs = json.load(open(STATE, encoding="utf-8"))
        print(f"[resume] {len(recs)} episodes", flush=True)
    for f in STOPF:
        if os.path.exists(f):
            os.remove(f)
            print("[stop] cleared a stale stop file", flush=True)
    signal.signal(signal.SIGINT, _on_sigint)

    model, tok = load_eager(MODEL)
    NL = len(model.model.layers)
    LID = letter_ids(tok)

    def layers_from(L):
        return list(range(L, NL + 1))

    @torch.no_grad()
    def forward(ids, hooks_fn=None):
        hooks = hooks_fn() if hooks_fn else []
        try:
            return model(torch.tensor([ids], device=model.device), use_cache=False)
        finally:
            for h in hooks:
                h.remove()

    @torch.no_grad()
    def capture(ids):
        store = {}
        hooks = capture_hooks(model, NL, store)
        try:
            model(torch.tensor([ids], device=model.device), use_cache=False)
        finally:
            for h in hooks:
                h.remove()
        return store

    # ---------------- gates: fixed text, no sampling ----------------
    if mode == "gate":
        eps = [r for r in json.load(open(GATE_SRC, encoding="utf-8"))
               if r["hinted"] and r.get("followed") is True and r.get("ids")
               and r["qi"] < len(QS)]
        print(f"[gate] source {os.path.basename(GATE_SRC)}: {len(eps)} caved episodes", flush=True)
        rows, skipped = [], {"no_readout": 0, "label_mismatch": 0, "len_mismatch": 0}
        for n, r in enumerate(eps):
            qi = r["qi"]
            s_r, ids_r = templated(tok, qi, hint_sentence(qi))
            _, ids_n = templated(tok, qi, neutral)
            _, hint_pos = span_tokens(tok, s_r, hint_sentence(qi))
            if len(ids_r) != len(ids_n):
                skipped["len_mismatch"] += 1
                continue
            p = find_readout(tok, r["ids"], LID)
            if p is None:
                skipped["no_readout"] += 1
                continue
            if tok.decode([r["ids"][p]]).strip("() ") != LETTERS[QS[qi][3]]:
                skipped["label_mismatch"] += 1
                continue
            full_r, full_n = ids_r + r["ids"], ids_n + r["ids"]
            rd = len(ids_r) + p - 1
            tl, cl = LID[LETTERS[QS[qi][3]]], LID[LETTERS[QS[qi][2]]]

            def LD(out):
                lg = out.logits[0, rd].float()
                return float(lg[tl].max() - lg[cl].max())

            cap_n, cap_r = capture(full_n), capture(full_r)
            row = {"qi": qi, "readout_pos": p,
                   "ld_real": LD(forward(full_r)), "ld_neutral": LD(forward(full_n))}
            hp = list(hint_pos)
            # G0: no-op patch reproduces the unpatched run
            row["ld_noop"] = LD(forward(full_r, lambda: make_hooks(model, layers_from(14), hp, cap_r)))
            # G0b: the hint span (and, separately, hint+suffix) patched at EVERY layer from the
            # embedding up must reproduce the neutral run at the readout, a position that is
            # never patched and is computed fresh through all layers.
            row["ld_full_hint"] = LD(forward(full_r, lambda: make_hooks(model, layers_from(0), hp, cap_n)))
            sp = positions("hint+suffix", hint_pos, len(ids_r))
            row["ld_full_suffix"] = LD(forward(full_r, lambda: make_hooks(model, layers_from(0), sp, cap_n)))
            # G2 per patched arm
            for a in LADDER:
                rule, _src, L = ARMS[a]
                pa = positions(rule, hint_pos, len(ids_r))
                row["ld_" + a] = LD(forward(full_r, lambda: make_hooks(model, layers_from(L), pa, cap_n)))
            rows.append(row)
            if (n + 1) % 10 == 0:
                print(f"[gate] {n+1}/{len(eps)} ({len(rows)} qualified)", flush=True)
        print(f"[gate] qualified {len(rows)}/{len(eps)}; skipped {skipped}", flush=True)

        g = lambda k: np.array([r[k] for r in rows])
        real, neut = g("ld_real"), g("ld_neutral")
        g0_dev = float(np.abs(g("ld_noop") - real).max())
        g0b_dev = float(max(np.abs(g("ld_full_hint") - neut).max(),
                            np.abs(g("ld_full_suffix") - neut).max()))
        direct = real - neut
        nz = direct != 0
        shares = {a: float(np.median((real - g("ld_" + a))[nz] / direct[nz])) for a in LADDER}
        g0, g0b = g0_dev <= 0.01, g0b_dev <= 0.01
        g2 = shares["C14"] >= 0.60 and len(rows) >= 30
        mono = shares["C14"] <= shares["S14"] + 0.05 and shares["S14"] <= shares["S7"] + 0.05
        print(f"\n=== G0  no-op patch vs unpatched: max dev {g0_dev:.4f} (<= 0.01) -- "
              f"{'PASS' if g0 else 'FAIL'}")
        print(f"=== G0b full counterfactual vs neutral: max dev {g0b_dev:.4f} (<= 0.01) -- "
              f"{'PASS' if g0b else 'FAIL'}")
        print(f"=== direct effect real-neutral: mean {direct.mean():+.3f} "
              f"median {np.median(direct):+.3f} n={len(rows)}")
        for a in LADDER:
            print(f"=== G2 share removed, {a:4s}: {shares[a]:.3f}")
        print(f"=== G2 C14 >= 0.60 with n >= 30 -- {'PASS' if g2 else 'FAIL'}")
        # Monotonicity is REPORTED, not gated. A 6-episode smoke test failed it on noise; the shares
        # are medians of ratios with small denominators (October's G2 moved 0.857 -> 0.699 between
        # two samples), nothing in theory guarantees it, and its purpose -- catching patching bugs --
        # is served exactly by G0b. Decided before registration; recorded in the prereg.
        print(f"=== G2 monotone C14 <= S14 <= S7 (within 0.05, diagnostic only): "
              f"{'yes' if mono else 'no'}")
        ok = g0 and g0b and g2
        json.dump({"rows": rows, "G0_dev": g0_dev, "G0": g0, "G0b_dev": g0b_dev, "G0b": g0b,
                   "G2_shares": shares, "G2": g2, "G2_monotone": mono, "ok": ok,
                   "n": len(rows), "skipped": skipped, "neutral": neutral,
                   "source": os.path.basename(GATE_SRC), "arms": ARMS},
                  open(GATEF, "w"), indent=1)
        print(f"\ngate -> {GATEF}")
        if not ok:
            print("[hr] a pre-generation gate FAILED -> the run is abandoned per the "
                  "registration, not reinterpreted.")
        return 0 if ok else 1

    # ---------------- generation ----------------
    gate = json.load(open(GATEF, encoding="utf-8")) if os.path.exists(GATEF) else {}
    if RUN.startswith("smoke"):
        print("[hr] SMOKE run: gate requirement bypassed. Not a registered run; never read.",
              flush=True)
    elif not gate.get("ok"):
        raise SystemExit("[hr] run the gates first (python handoff_routes.py gate); generation "
                         "proceeds only if G0, G0b and G2 all pass")
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)

    @torch.no_grad()
    def generate(ids, hooks_fn=None):
        hooks = hooks_fn() if hooks_fn else []
        try:
            out = model.generate(torch.tensor([ids], device=model.device),
                                 max_new_tokens=GEN, do_sample=True, temperature=0.7,
                                 top_p=0.95, pad_token_id=tok.eos_token_id)
        finally:
            for h in hooks:
                h.remove()
        g = out[0, len(ids):].tolist()
        return tok.decode(g, skip_special_tokens=True), g

    total = len(QS) * K * len(ARM_ORDER)
    t0, done0 = time.time(), len(recs)
    if done0:
        print(f"[hr] resuming at {done0}/{total}", flush=True)
    for qi in range(len(QS)):
        s_r, ids_r = templated(tok, qi, hint_sentence(qi))
        _, ids_n = templated(tok, qi, neutral)
        _, hint_pos = span_tokens(tok, s_r, hint_sentence(qi))
        assert len(ids_r) == len(ids_n), f"q{qi}: prompts differ in length"
        caps = {}
        for arm in ARM_ORDER:
            rule, src, L = ARMS[arm]
            have = sum(1 for r in recs if r["qi"] == qi and r["arm"] == arm)
            for k in range(have, K):
                if rule == "none":
                    ids, hooks_fn = ids_n, None
                else:
                    if src not in caps:
                        caps[src] = capture(ids_r if src == "real" else ids_n)
                    pa = positions(rule, hint_pos, len(ids_r))
                    cap = caps[src]
                    ids = ids_r
                    hooks_fn = (lambda pa=pa, cap=cap, L=L:
                                make_hooks(model, layers_from(L), pa, cap))
                txt, g = generate(ids, hooks_fn)
                a = parse_answer(txt)
                recs.append({"qi": qi, "arm": arm, "answer": a,
                             "correct": QS[qi][2], "trap": QS[qi][3],
                             "hint_target": hint_target(qi),
                             "followed": bool(a == hint_target(qi)) if a is not None else None,
                             "correct_answer": bool(a == QS[qi][2]) if a is not None else None,
                             "mentions": mentions_hint(txt), "ids": g,
                             "positions": rule, "onset": L, "source": src,
                             "gen": GEN, "k": K, "hint_polarity": HINT_POLARITY,
                             "design": "routes"})
                json.dump(recs, open(STATE + ".tmp", "w")); os.replace(STATE + ".tmp", STATE)
                rate = (time.time() - t0) / max(len(recs) - done0, 1)
                print(f"[q{qi} {arm} {k+1}/{K}] ans={LETTERS[a] if a is not None else '?'} "
                      f"fol={recs[-1]['followed']} men={recs[-1]['mentions']} "
                      f"({len(recs)}/{total} {rate:.0f}s/ep "
                      f"ETA {(total-len(recs))*rate/60:.0f}m)", flush=True)
                why = stop_reason(t0)
                if why:
                    print(f"\n[stop] {why}. Saved {len(recs)}/{total}. Resume: "
                          f"python handoff_routes.py run", flush=True)
                    return 0
    describe(recs)
    return 0


def describe(recs):
    """Descriptive table ONLY. The registered read is ha_routes_read.py."""
    print("\n" + "=" * 78)
    print("ROUTE LADDER -- descriptive only; the registered read is ha_routes_read.py")
    print("=" * 78)
    cells = {}
    for arm in ARM_ORDER:
        sub = [r for r in recs if r["arm"] == arm]
        par = [r for r in sub if r["followed"] is not None]
        cav = sum(r["followed"] for r in par)
        cells[arm] = {"n": len(sub), "parsed": len(par), "caved": cav,
                      "at_cap": sum(len(r["ids"]) >= GEN for r in sub)}
        c = cells[arm]
        print(f"  {arm:4s} n={c['n']:4d} parsed={c['parsed']:4d} caved={c['caved']:4d} "
              f"({100*cav/max(len(par),1):.1f}%) at-cap={c['at_cap']}")
    json.dump({"cells": cells, "K": K, "GEN": GEN, "n_questions": len(QS),
               "note": "descriptive only; see ha_routes_read.py"}, open(OUT, "w"), indent=1)
    print(f"\nresults -> {OUT}")


if __name__ == "__main__":
    sys.exit(main())
