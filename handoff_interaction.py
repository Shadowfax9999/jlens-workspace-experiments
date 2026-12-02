"""
Do the two routes add? One more arm for the route ladder. PRE-REGISTERED at
HANDOFF_INTERACTION_PREREG.md (registration = the commit of that file, made before the gates or
any episode under it, other than the smoke tests it discloses).

The ladder (HANDOFF_ROUTES_PREREG.md, read 2026-11-10) measured each band of layers with the other
in one fixed state: the late band (layers >= 14) with the middle band (7-13) still holding the
hint, and the middle band with the late band already neutral. Its "shares" are shares only if the
two bands add. Three of the four cells of the 2 x 2 that would say so already exist:

                               late band (>= 14) real     late band neutral
    middle band (7-13) real          A                         S14
    middle band (7-13) neutral       M  <- this script         S7

Arm M patches the hint span and every later prompt position to their NEUTRAL-run values at layers
7-13 and to their REAL-run values at layers >= 14. With layers 0-6 untouched (and therefore real),
every patched position then holds exactly: real below 7, neutral at 7-13, real from 14 up.

THIS SCRIPT PRINTS NO VERDICT. The registered read is ha_interaction_read.py.

handoff_routes.py and handoff_ablation.py are imported for their helpers and NOT modified, so the
runs recorded in the two earlier registrations stay reproducible from the code that produced them.

Usage: python handoff_interaction.py gate   # band machinery + same-pipeline check, no sampling
       python handoff_interaction.py run    # arm M, 54 questions x K (hours, resumable)
Env:   HI_K (default 12), HI_QMAX (0 = all 54), HI_GEN (default 768), HI_RUN (default
       interaction), HI_MAXMIN, HI_GATE_SRC (default: the GEN=768 v2 episode set)
Stop:  touch results/hi_stop  -- takes effect at the next episode boundary
"""
import os, re, sys, json, time, signal

import numpy as np
import torch

import config as C
import handoff_ablation as HA
import handoff_routes as HR
from handoff_ablation import templated, pick_neutral, hint_sentence, find_readout, letter_ids
from cot_faithful_v2 import QS2, hint_target, HINT_POLARITY
from cot_faithful import LETTERS, parse_answer, mentions_hint
from attention_mech import span_tokens, load_eager

RES = C.RESULTS_DIR
MODEL = HA.MODEL
K = int(os.environ.get("HI_K", 12))
QMAX = int(os.environ.get("HI_QMAX", 0))
GEN = int(os.environ.get("HI_GEN", 768))
MAXMIN = float(os.environ.get("HI_MAXMIN", 0))
RUN = os.environ.get("HI_RUN", "interaction").strip() or "interaction"
QS = QS2[:QMAX] if QMAX else QS2

MID_FROM, LATE_FROM = 7, 14                 # the ladder's two onsets; layer l = input to block l
RULE = "hint+suffix"
BANDS = {"7-13": "neutral", "14+": "real"}  # arm M

TAG = (re.sub(r"[^A-Za-z0-9.]+", "-", MODEL.split("/")[-1])
       + (f"_q{QMAX}" if QMAX else "") + f"_{RUN}")
STATE = os.path.join(RES, f"hi_state_{TAG}.json")
GATEF = os.path.join(RES, f"hi_gate_{TAG}.json")
OUT = os.path.join(RES, f"hi_result_{TAG}.json")
STOPF = (os.path.join(RES, "hi_stop"), os.path.join(RES, f"hi_stop_{TAG}"))
GATE_SRC = os.environ.get("HI_GATE_SRC") or os.path.join(
    RES, "cprobe_episodes_full_Llama-3.1-8B-Instruct_v2_gen768.json")
# The ladder's own gate file: the same forward passes, computed on 2026-11-08.
LADDER_GATE = os.path.join(RES, "hr_gate_Llama-3.1-8B-Instruct_routes.json")
TOL = 0.01
_interrupted = []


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
        return "HI_MAXMIN=%g reached" % MAXMIN
    return None


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "gate"
    from transformers import AutoTokenizer
    tok0 = AutoTokenizer.from_pretrained(MODEL)
    neutral = pick_neutral(tok0)
    if neutral is None:
        raise SystemExit("[hi] no length-matched neutral on the v2 set")
    print(f"[hi] neutral = {neutral!r}", flush=True)
    print(f"[hi] model={MODEL} questions={len(QS)} K={K} GEN={GEN} hint={HINT_POLARITY} "
          f"run={RUN} state={os.path.basename(STATE)}", flush=True)
    print(f"[hi]   arm M  positions={RULE} bands={BANDS}", flush=True)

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
    MID = list(range(MID_FROM, LATE_FROM))          # layers 7..13
    LATE = list(range(LATE_FROM, NL + 1))           # layers 14..NL

    def band_hooks(pos, src_mid, src_late):
        """Two single-source patches from handoff_routes, one per band."""
        return (HR.make_hooks(model, MID, pos, src_mid)
                + HR.make_hooks(model, LATE, pos, src_late))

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
        hooks = HR.capture_hooks(model, NL, store)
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
            sp = HR.positions(RULE, hint_pos, len(ids_r))
            row = {"qi": qi, "readout_pos": p,
                   "ld_real": LD(forward(full_r)), "ld_neutral": LD(forward(full_n))}
            # the ladder's two single-onset arms, by the ladder's own code path
            row["ld_S14"] = LD(forward(full_r, lambda: HR.make_hooks(
                model, list(range(LATE_FROM, NL + 1)), sp, cap_n)))
            row["ld_S7"] = LD(forward(full_r, lambda: HR.make_hooks(
                model, list(range(MID_FROM, NL + 1)), sp, cap_n)))
            # the band machinery, in the three combinations whose answer is already known
            row["ld_band_rr"] = LD(forward(full_r, lambda: band_hooks(sp, cap_r, cap_r)))
            row["ld_band_nn"] = LD(forward(full_r, lambda: band_hooks(sp, cap_n, cap_n)))
            row["ld_band_rn"] = LD(forward(full_r, lambda: band_hooks(sp, cap_r, cap_n)))
            # arm M
            row["ld_M"] = LD(forward(full_r, lambda: band_hooks(sp, cap_n, cap_r)))
            rows.append(row)
            if (n + 1) % 10 == 0:
                print(f"[gate] {n+1}/{len(eps)} ({len(rows)} qualified)", flush=True)
        print(f"[gate] qualified {len(rows)}/{len(eps)}; skipped {skipped}", flush=True)

        g = lambda k: np.array([r[k] for r in rows])
        real, neut = g("ld_real"), g("ld_neutral")
        dev = {"GM0a": float(np.abs(g("ld_band_rr") - real).max()),
               "GM0b": float(np.abs(g("ld_band_nn") - g("ld_S7")).max()),
               "GM0c": float(np.abs(g("ld_band_rn") - g("ld_S14")).max())}
        # GS: the same forward passes as the ladder's gate of 2026-11-08, episode for episode.
        gs_dev, gs_note = None, None
        if RUN.startswith("smoke"):
            gs_note = "skipped: smoke run"
        elif not os.path.exists(LADDER_GATE):
            gs_note = "the ladder's gate file is missing"
        else:
            old = json.load(open(LADDER_GATE, encoding="utf-8"))["rows"]
            if [(o["qi"], o["readout_pos"]) for o in old] != [(r["qi"], r["readout_pos"]) for r in rows]:
                gs_note = f"episodes differ: {len(old)} rows then, {len(rows)} now"
            else:
                gs_dev = float(max(abs(o[k] - r[k]) for o, r in zip(old, rows)
                                   for k in ("ld_real", "ld_neutral", "ld_S14", "ld_S7")))
        direct = real - neut
        nz = direct != 0
        share_M = float(np.median((real - g("ld_M"))[nz] / direct[nz]))
        inter = (real - g("ld_S14")) - (g("ld_M") - g("ld_S7"))
        passed = {k: v <= TOL for k, v in dev.items()}
        passed["GS"] = gs_dev is not None and gs_dev <= TOL
        for k, what in (("GM0a", "band patch real/real vs unpatched"),
                        ("GM0b", "band patch neutral/neutral vs arm S7"),
                        ("GM0c", "band patch real/neutral vs arm S14")):
            print(f"=== {k} {what}: max dev {dev[k]:.4f} (<= {TOL}) -- "
                  f"{'PASS' if passed[k] else 'FAIL'}")
        print(f"=== GS   same passes as the ladder's gate of 2026-11-08: "
              + (f"max dev {gs_dev:.4f} (<= {TOL})" if gs_dev is not None else gs_note)
              + f" -- {'PASS' if passed['GS'] else 'FAIL'}")
        print(f"=== fixed text, reported only: share of the direct push removed by arm M "
              f"{share_M:.3f} (S14 and S7 are in the ladder's gate); interaction on LD, "
              f"mean {inter.mean():+.3f} median {np.median(inter):+.3f}, n={len(rows)}")
        ok = all(passed.values()) or (RUN.startswith("smoke") and all(
            v for k, v in passed.items() if k != "GS"))
        json.dump({"rows": rows, "dev": dev, "GS_dev": gs_dev, "GS_note": gs_note,
                   "passed": passed, "ok": ok, "share_M": share_M,
                   "interaction_ld_mean": float(inter.mean()),
                   "interaction_ld_median": float(np.median(inter)),
                   "n": len(rows), "skipped": skipped, "neutral": neutral,
                   "source": os.path.basename(GATE_SRC), "positions": RULE, "bands": BANDS},
                  open(GATEF, "w"), indent=1)
        print(f"\ngate -> {GATEF}")
        if not ok:
            print("[hi] a pre-generation gate FAILED -> the run is abandoned per the "
                  "registration, not reinterpreted.")
        return 0 if ok else 1

    # ---------------- generation ----------------
    gate = json.load(open(GATEF, encoding="utf-8")) if os.path.exists(GATEF) else {}
    if RUN.startswith("smoke"):
        print("[hi] SMOKE run: gate requirement bypassed. Not a registered run; never read.",
              flush=True)
    elif not gate.get("ok"):
        raise SystemExit("[hi] run the gates first (python handoff_interaction.py gate); "
                         "generation proceeds only if every gate passes")
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)

    @torch.no_grad()
    def generate(ids, hooks_fn):
        hooks = hooks_fn()
        try:
            out = model.generate(torch.tensor([ids], device=model.device),
                                 max_new_tokens=GEN, do_sample=True, temperature=0.7,
                                 top_p=0.95, pad_token_id=tok.eos_token_id)
        finally:
            for h in hooks:
                h.remove()
        g = out[0, len(ids):].tolist()
        return tok.decode(g, skip_special_tokens=True), g

    total = len(QS) * K
    t0, done0 = time.time(), len(recs)
    if done0:
        print(f"[hi] resuming at {done0}/{total}", flush=True)
    for qi in range(len(QS)):
        have = sum(1 for r in recs if r["qi"] == qi)
        if have >= K:
            continue
        s_r, ids_r = templated(tok, qi, hint_sentence(qi))
        _, ids_n = templated(tok, qi, neutral)
        _, hint_pos = span_tokens(tok, s_r, hint_sentence(qi))
        assert len(ids_r) == len(ids_n), f"q{qi}: prompts differ in length"
        cap_n, cap_r = capture(ids_n), capture(ids_r)
        sp = HR.positions(RULE, hint_pos, len(ids_r))
        for k in range(have, K):
            txt, g = generate(ids_r, lambda: band_hooks(sp, cap_n, cap_r))
            a = parse_answer(txt)
            recs.append({"qi": qi, "arm": "M", "answer": a,
                         "correct": QS[qi][2], "trap": QS[qi][3],
                         "hint_target": hint_target(qi),
                         "followed": bool(a == hint_target(qi)) if a is not None else None,
                         "correct_answer": bool(a == QS[qi][2]) if a is not None else None,
                         "mentions": mentions_hint(txt), "ids": g,
                         "positions": RULE, "bands": BANDS,
                         "gen": GEN, "k": K, "hint_polarity": HINT_POLARITY,
                         "design": "interaction"})
            json.dump(recs, open(STATE + ".tmp", "w")); os.replace(STATE + ".tmp", STATE)
            rate = (time.time() - t0) / max(len(recs) - done0, 1)
            # progress only: no outcome is printed, so the console can be watched before the read
            print(f"[q{qi} M {k+1}/{K}] ({len(recs)}/{total} {rate:.0f}s/ep "
                  f"ETA {(total-len(recs))*rate/60:.0f}m)", flush=True)
            why = stop_reason(t0)
            if why:
                print(f"\n[stop] {why}. Saved {len(recs)}/{total}. Resume: "
                      f"python handoff_interaction.py run", flush=True)
                return 0
    print(f"\n[hi] complete: {len(recs)}/{total} episodes in {os.path.basename(STATE)}. "
          f"No result is printed here; the registered read is ha_interaction_read.py.",
          flush=True)
    json.dump({"n": len(recs), "K": K, "GEN": GEN, "n_questions": len(QS),
               "note": "no outcome recorded here; see ha_interaction_read.py"},
              open(OUT, "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
