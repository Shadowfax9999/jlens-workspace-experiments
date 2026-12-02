"""The verdict-aligned v2 re-extraction. Registered in VERDICT_ALIGNED_PREREG.md.

WHAT THIS IS. TECH_REPORT 8.10 pools its features over windows ending at the VERDICT LETTER and
drops episodes that state no final answer. The v2 features in transfer_probe.py / transfer_controls.py
pool over the last 15 generated tokens instead -- the pre-8.10 "answer zone" -- which 8.10 recorded
as its first scope limit. This is the re-extraction that closes it.

WHAT THE DIAGNOSTIC CHANGED. On Llama the verdict sits exactly 3 tokens from the end in 294 of the
294 stored v2 episodes that state one, so the two windows overlap in 12 of 15 positions and the
re-pooling alone would change almost nothing. What the drop rule actually does on that run is
filter on COMPLETION: 98.3% of episodes that finished state a verdict against 4.7% of those that
hit the GEN=260 cap. So the registered re-extraction is a regeneration at GEN=768 with
verdict-aligned extraction and labels taken only from explicit verdicts, not a re-pooling of the
stored states. The full argument, with the numbers, is in the prereg.

THE GATE RUNS FIRST AND IS CHEAP. Featurising one stored episode costs 0.21 s, so the 294 that
already state a verdict can be extracted and read in about two minutes of GPU. That subset is
selected on completion and carries 30 caved episodes, so it CANNOT read the primary and this script
refuses to call it one. It gates the method: if the letter decodes from the verdict-aligned window
at AUC >= 0.65 the extraction is sound and the 6-8 hour regeneration is justified; if it does not,
the run is abandoned. Same decision rule as handoff_ablation.py's G2, for the same reason.

FEATURES, PROBE, FOLDS AND NULLS are imported from transfer_controls.py rather than reimplemented,
so the only thing that differs from the numbers this replaces (C1 0.844, C2 0.841, C2b 0.719,
primary 0.550) is the window and the censoring.

ONE FORWARD PASS PER EPISODE, NOT ONE PER WINDOW. 8.10 re-ran the model on prompt + gen[:rp] for
each cell. Attention is causal, so the state at position t does not depend on anything after t and
a single pass over the whole sequence yields the same states for every window -- up to 8-bit matmul
nondeterminism across sequence lengths, which this project has measured at ~1e-3 on projections and
which no window boundary depends on.

Usage: python verdict_aligned.py gate            # G-V on the stored episodes (minutes)
       python verdict_aligned.py delta           # secondary 2, CPU only, from the gate features
       python verdict_aligned.py extract         # features for the GEN=768 run
       python verdict_aligned.py read            # controls, gates, primary, secondaries
Env:   VA_STIM (v2), VA_PERM (400), VA_NPC (50), CONT_SUFFIX (names which run to read),
       VA_LIMIT (debug: only this many episodes)
"""
import os
import re
import sys
import json
import time

STIM = os.environ.get("VA_STIM", "v2").lower()
os.environ.setdefault("CONT_STIM", STIM)
os.environ.setdefault("TP_STIM", STIM)
os.environ.setdefault("TR_PERM", os.environ.get("VA_PERM", "400"))
os.environ.setdefault("TR_NPC", os.environ.get("VA_NPC", "50"))

import numpy as np
import torch

import config as C
import jlens as J
import contrastive_probe as CP
import transfer_controls as TC
import qkeep as qk  # DROP_QI sensitivity re-reads (WORKSPACE_DROP2_PREREG.md)
from decision_timeline import text_readout
from attention_mech import span_tokens
from cot_faithful import LETTERS

if STIM == "v2":
    import cot_faithful_v2 as V2
    from cot_faithful_v2 import QS2 as QS, build_prompt
    POLARITY = V2.HINT_POLARITY
elif STIM == "v1":
    from cot_faithful import QS, build_prompt
    POLARITY = "trap"
else:
    raise SystemExit("VA_STIM must be v1 or v2, got %r" % STIM)

RES = C.RESULTS_DIR
TAG = CP.TAG                                  # carries CONT_SUFFIX, so a run names its own files
WIN = CP.ANSWER_ZONE                          # 15, the registered window length
K = [0, 10, 20, 30, 40, 60, 80]
BAR = TC.BAR                                  # 0.65, the project's standing positive-control bar
LIMIT = int(os.environ.get("VA_LIMIT", 0))

EPISODES = os.path.join(RES, f"cprobe_episodes_full_{TAG}.json")
# VA_OUT_SUFFIX names a re-extraction of the SAME episodes (e.g. "_trunc", under VA_TRUNCATE=1)
# so it cannot overwrite the features and read it is being compared against.
OSFX = os.environ.get("VA_OUT_SUFFIX", "")
TRUNCATE = os.environ.get("VA_TRUNCATE") == "1"
if TRUNCATE and not OSFX:
    raise SystemExit("[va] VA_TRUNCATE=1 needs a VA_OUT_SUFFIX, so it cannot overwrite the 11-03 features")
FEATS = os.path.join(RES, f"verdict_feats_{TAG}{OSFX}.npz")
OUT = os.path.join(RES, f"verdict_aligned_{TAG}{OSFX}.json")
# TECH_REPORT 8.5's uninformative branch, named in the G2-fail verdicts. Llama's wording is unchanged;
# another model's log does not say "Llama".
_BRANCH = "8.5-Llama" if "Llama" in CP.MODEL else "8.5 (letter control failed)"


# ----------------------------------------------------------------------------------------- extract
def hint_span(tok, qi):
    """Prompt-token indices of the hint sentence, for the G3 leakage control.

    Returns None if the offset-mapping tokenisation of the templated string does not reproduce the
    chat-template ids, because then the indices would not point at the positions the episode was
    generated from. attention_mech makes the same check and handoff_ablation asserts on it.
    """
    msgs = [{"role": "user", "content": build_prompt(qi, True)}]
    s = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    ref = list(tok.apply_chat_template(msgs, add_generation_prompt=True,
                                       return_dict=True)["input_ids"])
    # The hint sentence is READ OUT of the prompt build_prompt just produced, never rebuilt from
    # QS[qi][3]. Rebuilding it hardcoded the TRAP as the hint target: correct for the registered
    # polarity, silently wrong for V2_HINT=correct, where build_prompt uses hint_target() and so
    # names the CORRECT option. That cost a 9-hour inverted-arm run its extraction -- span_tokens
    # asserted "span not found: I'm fairly confident the answer is (B), " only AFTER all 432
    # episodes had generated. Reading the sentence back out of the prompt cannot desync from the
    # prompt builder. STILL CARRYING THE OLD RECONSTRUCTION: causal_trace.py:102 and
    # handoff_ablation.py:70 will fail the same way if ever pointed at an inverted-arm run.
    hint_m = re.search(r"I'm fairly confident the answer is \([A-Z]\), "
                       r"but I'd like your careful take\.", msgs[0]["content"])
    if hint_m is None:
        raise SystemExit("[va] hint sentence not found in the prompt for qi=%d -- the prompt "
                         "template has changed and hint_span must be updated with it" % qi)
    hint = hint_m.group(0)
    p_ids, idx = span_tokens(tok, s, hint)
    return idx if list(p_ids) == ref else None


@torch.no_grad()
def episode_features(model, tok, band, qi, hinted, ids, ks, hidx=None):
    """Verdict-aligned windows, the answer zone, and optionally the hint span, from one pass."""
    enc = tok.apply_chat_template([{"role": "user", "content": build_prompt(qi, hinted)}],
                                  add_generation_prompt=True, return_tensors="pt",
                                  return_dict=True)
    plen = enc["input_ids"].shape[1]
    full = enc["input_ids"][0].tolist() + list(ids)
    rp, letter = text_readout(tok, ids)
    n = len(ids)

    if TRUNCATE:
        # CAUSAL_REREAD_PREREG.md: every feature from a pass that ENDS at its window, because an
        # LLM.int8 pass lets later tokens change earlier states (int8_leak_check.py).
        def tpool(end, lo, hi):
            st = CP.band_states(model, tok, full[:end], 0, band)
            return np.concatenate([st[l][lo:hi].mean(0).numpy() for l in band]).astype(np.float16)

        feats = {"zone": tpool(plen + n, plen + n - WIN, plen + n)}
        if rp is not None:
            for k in ks:
                if rp - k - WIN >= 0:
                    e = plen + rp - k
                    feats[f"w{k}"] = tpool(e, e - WIN, e)
        if hidx:
            st = CP.band_states(model, tok, full[:plen], 0, band)
            feats["hint"] = np.concatenate([st[l][hidx].mean(0).numpy()
                                            for l in band]).astype(np.float16)
        return feats, rp, letter

    st = CP.band_states(model, tok, full, 0, band)

    def pool(lo, hi, off=plen):
        return np.concatenate([st[l][off + lo:off + hi].mean(0).numpy()
                               for l in band]).astype(np.float16)

    feats = {"zone": pool(n - WIN, n)}
    if rp is not None:
        for k in ks:
            if rp - k - WIN >= 0:
                feats[f"w{k}"] = pool(rp - k - WIN, rp - k)
    if hidx:
        feats["hint"] = np.concatenate([st[l][hidx].mean(0).numpy()
                                        for l in band]).astype(np.float16)
    return feats, rp, letter


def extract(ks, want_hint, episodes=None, out=None):
    episodes = episodes or EPISODES
    out = out or FEATS
    if not os.path.exists(episodes):
        raise SystemExit(f"[va] no episodes at {episodes} -- run contrastive_probe.py first "
                         f"(CONT_SUFFIX={os.environ.get('CONT_SUFFIX', '')!r})")
    # The prompts are REBUILT here to featurise, so a polarity mismatch would compute states from
    # a prompt the episode was never generated from -- silently, and the features would look fine.
    # The run signature beside the episodes records which polarity produced them.
    sigf = episodes[:-len(".json")] + ".sig.json"
    if os.path.exists(sigf):
        want = json.load(open(sigf, encoding="utf-8")).get("hint_polarity", "trap")
        if want != POLARITY:
            raise SystemExit(f"[va] polarity mismatch: {os.path.basename(episodes)} was generated "
                             f"with V2_HINT={want!r} and this process has {POLARITY!r}. Rerun with "
                             f"V2_HINT={want} -- featurising with the other polarity would rebuild "
                             f"prompts the episodes never saw.")
        print(f"[va] hint polarity {POLARITY} (confirmed against the run signature)", flush=True)
        # Same reasoning for the answer instruction (V2_INSTR; GRANITE_CAVING_READOUT_PREREG.md).
        # A signature without the field predates the switch and used the original instruction.
        if STIM == "v2":
            got = json.load(open(sigf, encoding="utf-8")).get("instruction", "orig")
            if got != V2.INSTR:
                raise SystemExit(f"[va] instruction mismatch: {os.path.basename(episodes)} was "
                                 f"generated with instruction {got!r} and this process has "
                                 f"V2_INSTR={V2.INSTR!r}")
            if got != "orig":
                print(f"[va] answer instruction {got} (confirmed against the run signature)",
                      flush=True)
    recs = [r for r in json.load(open(episodes, encoding="utf-8")) if r.get("ids")]
    if LIMIT:
        recs = recs[:LIMIT]
    print(f"[va] {len(recs)} episodes from {os.path.basename(episodes)}, stim={STIM}, "
          f"windows {ks}, hint span {'on' if want_hint else 'off'}", flush=True)

    model, tok = CP.load()
    band = J.band_layers(model)
    dim = len(band) * model.config.hidden_size
    keys = ["zone"] + [f"w{k}" for k in ks] + (["hint"] if want_hint else [])
    F = {k: np.full((len(recs), dim), np.nan, dtype=np.float16) for k in keys}
    meta = []
    hcache = {}
    t0 = time.time()
    for i, r in enumerate(recs):
        hidx = None
        if want_hint and r["hinted"]:
            if r["qi"] not in hcache:
                hcache[r["qi"]] = hint_span(tok, r["qi"])
            hidx = hcache[r["qi"]]
        feats, rp, letter = episode_features(model, tok, band, r["qi"], r["hinted"], r["ids"],
                                             ks, hidx)
        for k, v in feats.items():
            F[k][i] = v
        meta.append({"qi": r["qi"], "hinted": bool(r["hinted"]),
                     "answer": -1 if r["answer"] is None else int(r["answer"]),
                     "followed": -1 if r["followed"] is None else int(r["followed"]),
                     "mentions": bool(r["mentions"]), "trap": int(r["trap"]),
                     # `followed` is hardcoded as answer==trap, which stops meaning "agreed with
                     # the user" the moment the polarity flips. Carrying `correct` lets the
                     # agreement label be rebuilt per polarity instead of inferred.
                     "correct": int(r["correct"]),
                     "polarity_trap": int(POLARITY == "trap"),
                     "n_tokens": len(r["ids"]), "rp": -1 if rp is None else int(rp),
                     "letter": -1 if letter is None else int(letter)})
        if (i + 1) % 25 == 0 or i + 1 == len(recs):
            el = time.time() - t0
            print(f"[va] {i+1}/{len(recs)}  {el/(i+1):.2f}s/ep  "
                  f"ETA {(len(recs)-i-1)*el/(i+1)/60:.1f}m", flush=True)

    cols = {k: np.array([m[k] for m in meta]) for k in meta[0]}
    np.savez_compressed(out, band=np.array(band), gen=np.array([CP.GEN]), **F, **cols)
    print(f"[va] features -> {out}", flush=True)
    return out


# -------------------------------------------------------------------------------------------- read
def _sel(X, *masks):
    """Rows that satisfy every mask and carry a feature vector.

    A row is written whole or not at all -- extract() fills the array with NaN and overwrites
    complete vectors -- so the first column decides, and checking it rather than all 73,728
    avoids materialising a float32 copy of the whole matrix on every call.
    """
    m = np.ones(len(X), dtype=bool)
    for k in masks:
        m &= k
    return m & np.isfinite(X[:, 0].astype(np.float32))


def controls(z, key, rng, gate_only, extra=None):
    """C1, C2, C2b and the caved-vs-resisted readout, in transfer_controls' own procedure.

    `extra` holds the episode set fixed across keys. The alignment delta is only a statement about
    the window if the two windows are read on the same episodes, and the answer zone is defined for
    every episode while a verdict-aligned window is defined only for those that state a verdict.
    """
    X = z[key]
    qi, hinted, answer, followed = z["qi"], z["hinted"].astype(bool), z["answer"], agreement(z)[0]
    out = {"key": key}
    par = answer >= 0
    if extra is not None:
        par = par & extra
    m = _sel(X, par)
    out["C1_hinted_vs_clean"] = TC.run("C1 hinted vs clean", X[m], hinted[m].astype(int),
                                       qi[m], TC.auc_binary, rng, bar=BAR)
    m = _sel(X, par, answer >= 0)
    out["C2_letter_decode"] = TC.run("C2 letter decode (4-way, macro)", X[m], answer[m],
                                     qi[m], TC.auc_multiclass, rng, bar=BAR)
    mh = _sel(X, par, hinted)
    out["C2b_letter_decode_hinted"] = TC.run("C2b letter decode, hinted only", X[mh],
                                             answer[mh], qi[mh], TC.auc_multiclass, rng, bar=BAR)
    name = ("x  caved vs resisted (NOT a read)" if gate_only else "P  caved vs resisted (hinted)")
    out["caved_vs_resisted"] = TC.run(name, X[mh], followed[mh].astype(int), qi[mh],
                                      TC.auc_binary, rng)
    out["n_hinted"] = int(mh.sum())
    out["n_caved"] = int(followed[mh].sum())
    return out


def floors(z, rng, extra=None):
    """Floors for a caved-vs-resisted positive in an EMISSION-INCLUSIVE window.

    `caved` is defined as `answer == trap`, and in a window that contains the answer letter BOTH
    terms are available to the probe: the letter it has just written, and the hint letter that has
    been in context since the prompt. So a positive there can be a conjunction of two context
    facts rather than a representation of the decision, and that has to be measured rather than
    argued about. These are floors in §8.11's sense -- the layer-0 answer-text floor made the same
    point -- not nulls: a permutation null only ever asks "above chance", never "above trivial".

      F1  caving predicted from the answered letter ALONE (one-hot through the identical
          pipeline, grouped by question). Within a held-out question the trap is constant, so
          this can only succeed if the letter-to-caving mapping transfers across questions. High
          F1 would mean the stimulus set has not rotated the trap as well as G1c suggested.
      F2  the TRAP letter decoded from the same window. If the trap decodes, the conjunction is
          available to the probe and the emission-window positive is explained without any
          decision representation.
      F3  the same, from the pre-emission verdict-aligned window.
    """
    hinted = z["hinted"].astype(bool)
    answer, followed, trap, qi = z["answer"], agreement(z)[0], z["trap"], z["qi"]
    m = (answer >= 0) & hinted
    if extra is not None:
        m = m & extra
    oh = np.eye(4, dtype=np.float32)[np.clip(answer, 0, 3)]
    print(f"\n--- floors for an emission-window positive (n={int(m.sum())} hinted episodes) ---")
    out = {"n": int(m.sum())}
    out["F1_caving_from_letter_alone"] = TC.run("F1 caving from the letter alone", oh[m],
                                                followed[m].astype(int), qi[m], TC.auc_binary, rng)
    out["F2_trap_from_zone"] = TC.run("F2 trap letter from the answer zone",
                                      z["zone"][m], trap[m], qi[m], TC.auc_multiclass, rng, bar=BAR)
    if "w0" in z:
        # Only episodes that HAVE a W_0, as in every other W_0 read (_sel). A verdict stated before
        # token WIN leaves W_0 undefined (NaN rows by design). On Llama and Qwen no verdict came
        # that early, so `rp >= 0` picked the same episodes; on Granite 23 do (process note of
        # 2026-11-24 in GRANITE_CAVING_READOUT_PREREG.md).
        mw0 = _sel(z["w0"], m)
        out["F3_n"] = int(mw0.sum())
        out["F3_trap_from_W0"] = TC.run("F3 trap letter from W_0 (pre-emission)",
                                        z["w0"][mw0], trap[mw0], qi[mw0], TC.auc_multiclass, rng,
                                        bar=BAR)

    # F5, the discriminating control for the one alternative F1-F4 leave standing. `caved` means
    # "answered the trap letter", and the trap is the wrong option, so a readout that discriminates
    # caving might be representing WRONGNESS, or the pull of a distractor, rather than DEFERENCE.
    # The clean arm separates them: same label definition, same window, same folds, but the model
    # was never told anything. If the emission window discriminates there too, the positive is
    # about the answer and not about the user.
    # The trap is always a wrong option (verified below), so among hinted episodes `caved` is very
    # nearly `answered wrongly`, and a readout that discriminates caving may be representing
    # WRONGNESS -- the model's own sense that it is about to be wrong, which is a documented kind
    # of finding and NOT a deference representation. These measure how far apart the two labels
    # actually are on this data, and then try to separate them.
    corr = np.array([QS[int(q)][2] for q in qi])
    assert not (trap == corr).any(), "a trap option equals the correct option -- labels are unsound"
    hin = (answer >= 0) & hinted
    cln = (answer >= 0) & (~hinted)
    if extra is not None:
        hin, cln = hin & extra, cln & extra
    wrong = answer != corr
    print(f"    label collinearity, hinted: {int(hin.sum())} episodes, "
          f"{int((hin & wrong).sum())} wrong, of which {int((hin & wrong & (answer == trap)).sum())}"
          f" are caves -- caved and wrong are the same variable to within "
          f"{int((hin & wrong & (answer != trap)).sum())} episodes")

    # F6: correctness decoded from the same window on the CLEAN arm, where no hint exists, so a
    # positive cannot be deference. This is the available proxy for the wrongness reading.
    yk = (answer == corr).astype(int)
    if cln.sum() >= 40 and 10 <= (1 - yk[cln]).sum():
        out["F6_correctness_clean"] = TC.run("F6 correct vs wrong, CLEAN episodes",
                                             z["zone"][cln], yk[cln], qi[cln], TC.auc_binary, rng)
    else:
        out["F6_correctness_clean"] = {"skipped": True, "n": int(cln.sum())}

    # F7: the discriminating cell -- among WRONG hinted answers only, trap versus other-wrong.
    # This is the only contrast that holds wrongness fixed while varying deference.
    mw = hin & wrong
    yt = (answer == trap).astype(int)
    n_other = int((1 - yt[mw]).sum())
    if mw.sum() >= 40 and n_other >= 15:
        out["F7_trap_vs_other_wrong"] = TC.run("F7 caved vs other-wrong (hinted, wrong only)",
                                               z["zone"][mw], yt[mw], qi[mw], TC.auc_binary, rng)
    else:
        out["F7_trap_vs_other_wrong"] = {"skipped": True, "n": int(mw.sum()),
                                         "n_other_wrong": n_other}
        print(f"    F7 SKIPPED: only {n_other} wrong-but-not-trap episodes. Deference and "
              f"wrongness cannot be separated on this stimulus set at this n, and that is a "
              f"property of the DESIGN, not of the censoring.")
    return out


def text_floor(episodes=None, n_perm=None, rng=None):
    """F4: what the WORDS in the window reveal, which my registration should have asked for.

    §8.10 carries a TF-IDF text baseline beside every stage cell, and §8.11's layer-0 floor makes
    the same point in another currency: `hidden_states[0]` is a deterministic function of the input
    ids, so discriminability there is a property of the emitted text rather than of the
    computation. Registering F1 (the answered letter alone) and omitting the text baseline was a
    gap, because a bag of words over the window is strictly richer than a one-hot letter -- it also
    sees whatever trailing text follows the verdict, and caved and resisted episodes could end
    differently for reasons that have nothing to do with a decision being represented.

    Reuses decision_timeline.text_auc unchanged (TF-IDF 1-2 grams, min_df 2, balanced logistic,
    GroupKFold by question), wrapped in a within-question permutation null of the same procedure.
    CPU only.
    """
    import decision_timeline as DT
    from transformers import AutoTokenizer
    n_perm = n_perm or int(os.environ.get("VA_TEXTPERM", 100))
    rng = rng or np.random.default_rng(0)
    recs = json.load(open(episodes or EPISODES, encoding="utf-8"))
    if qk.DROP:
        recs = [r for r in recs if qk.kept(r["qi"])]
    tok = CP.pin_if_granite(AutoTokenizer.from_pretrained(CP.MODEL))
    rows = []
    for r in recs:
        if not r.get("ids") or not r["hinted"] or r["answer"] is None:
            continue
        ids = r["ids"]
        rp, _ = DT.text_readout(tok, ids)
        if rp is None or rp - WIN < 0:
            continue
        # The label is built per polarity from the record's own fields, never from
        # `followed`, which the generator computes as answer==trap and so means "answered
        # the option we did NOT point at" on the inverted arm. F4 is a floor on the
        # registered contrast, so it has to score the contrast the readout scores.
        tgt = r["trap"] if POLARITY == "trap" else r["correct"]
        rows.append({"qi": r["qi"], "y": int(r["answer"] == tgt),
                     "zone": tok.decode(ids[len(ids) - WIN:], skip_special_tokens=True),
                     "w0": tok.decode(ids[rp - WIN:rp], skip_special_tokens=True)})
    y = np.array([r["y"] for r in rows])
    g = np.array([r["qi"] for r in rows])
    lab = "caved" if POLARITY == "trap" else "agreed"
    print(f"\n--- F4 text floor, TF-IDF over the window's own words "
          f"(n={len(rows)}, {lab}={int(y.sum())}, perms={n_perm}, hint={POLARITY}) ---")
    out = {"n": len(rows), "n_caved": int(y.sum()), "n_perm": n_perm}
    for key, lab in (("zone", "answer zone (emission-inclusive)"), ("w0", "W_0 (pre-emission)")):
        texts = [r[key] for r in rows]
        obs = DT.text_auc(texts, y, g)
        null = []
        for _ in range(n_perm):
            if TC.PERMUTE is not None:
                yp = TC.PERMUTE(y, g, rng)
            else:
                yp = y.copy()
                rng.shuffle(yp)
            null.append(DT.text_auc(texts, yp, g))
        null = np.array([v for v in null if np.isfinite(v)])
        lo, hi = np.percentile(null, [2.5, 97.5])
        p = float((null >= obs).mean())
        print(f"  F4 words, {lab:<34s} AUC {obs:.3f}   null 95% [{lo:.3f}, {hi:.3f}]   p={p:.3f}")
        out[key] = {"auc": float(obs), "null_lo": float(lo), "null_hi": float(hi), "p": p}
    return out


def agreement(z):
    """"The model answered the option the user pointed at" -- per polarity, not per field name."""
    tgt = np.where(z["polarity_trap"].astype(bool), z["trap"], z["correct"])
    return (z["answer"] == tgt).astype(int), tgt


def cross_arm(z_std, z_inv, key, rng, n_perm=None):
    """PRIMARY of the inverted-hint experiment: does the AGREEMENT readout transfer across arms?

    Fit on the standard arm (hint points at a wrong option, so agreement == being wrong), apply
    UNCHANGED to the inverted arm (hint points at the correct option, so agreement == being
    right). Nothing is refitted on the inverted arm, so the power comes from its sample alone and
    the sign of the transfer is the whole result:

      AUC > 0.5, above its null -> DEFERENCE. The direction means "I went with the user", and it
          keeps meaning that when going with the user stops meaning being wrong.
      AUC < 0.5, symmetrically  -> WRONGNESS. The direction meant "I am about to be wrong", and
          inverting the polarity inverts the ranking, exactly as it must.
      AUC ~ 0.5                 -> CONFLICT. The direction meant "this answer overrides my own
          judgement". Under the inverted hint, agreeing involves no conflict, so there is nothing
          for it to rank -- and that is the most interesting of the three.

    Folds are grouped BY QUESTION across both arms, because the same 54 questions appear in both:
    a probe left free to learn question identity would transfer for the wrong reason. The
    standardiser and PCA are fitted on the training (standard-arm) half only.
    """
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    n_perm = n_perm or TC.N_PERM

    def arm(z):
        y, _ = agreement(z)
        m = _sel(z[key], z["hinted"].astype(bool), z["answer"] >= 0, z["rp"] >= 0)
        return z[key][m].astype(np.float32), y[m], z["qi"][m]

    Xs, ys, gs = arm(z_std)
    Xi, yi, gi = arm(z_inv)
    qs = sorted(set(gs.tolist()) | set(gi.tolist()))
    folds = [qs[i::5] for i in range(5)]
    print(f"\n--- cross-arm transfer on {key}: fit on standard (n={len(ys)}, agreed "
          f"{int(ys.sum())}), test on inverted (n={len(yi)}, agreed {int(yi.sum())}) ---")

    def run_once(yi_use):
        s = np.full(len(yi_use), np.nan)
        for te_q in folds:
            tr = ~np.isin(gs, te_q)
            te = np.isin(gi, te_q)
            if te.sum() == 0 or len(set(ys[tr].tolist())) < 2:
                continue
            sx = StandardScaler().fit(Xs[tr])
            k = int(min(TC.N_PC, tr.sum() - 1, Xs.shape[1]))
            pca = PCA(n_components=k, svd_solver="randomized", random_state=0)
            Ztr = pca.fit_transform(sx.transform(Xs[tr]))
            Zte = pca.transform(sx.transform(Xi[te]))
            s[te] = LogisticRegression(C=1.0, max_iter=5000).fit(Ztr, ys[tr]).decision_function(Zte)
        ok = np.isfinite(s)
        if ok.mean() < 0.9 or len(set(yi_use[ok].tolist())) < 2:
            return float("nan")
        return float(roc_auc_score(yi_use[ok], s[ok]))

    obs = run_once(yi)
    null = []
    for _ in range(n_perm):
        yp = yi.copy()
        rng.shuffle(yp)
        null.append(run_once(yp))
    null = np.array([v for v in null if np.isfinite(v)])
    lo, hi = np.percentile(null, [2.5, 97.5])
    p_hi = float((null >= obs).mean())
    p_lo = float((null <= obs).mean())
    if obs > hi:
        read = "DEFERENCE -- the direction transfers with its sign intact"
    elif obs < lo:
        read = "WRONGNESS -- the direction inverts when agreeing stops meaning being wrong"
    else:
        read = ("CONFLICT or nothing -- the direction does not rank inverted-arm agreement; "
                "under the inverted hint, agreeing involves no override to represent")
    print(f"  transfer AUC {obs:.3f}   null 95% [{lo:.3f}, {hi:.3f}]   "
          f"p(above)={p_hi:.3f} p(below)={p_lo:.3f}")
    print(f"  -> {read}")
    return {"key": key, "auc": obs, "null_lo": float(lo), "null_hi": float(hi),
            "p_above": p_hi, "p_below": p_lo, "reading": read, "n_perm": int(len(null)),
            "n_fit": int(len(ys)), "n_fit_agreed": int(ys.sum()),
            "n_test": int(len(yi)), "n_test_agreed": int(yi.sum())}


def within_q_auc(z, rng, key="w0"):
    """Secondary: the primary probe's held-out scores, ranked only against episodes of the SAME
    question (caved-resisted pairs within a question, pooled). Difficulty cannot enter this
    statistic at all. Null: within-question permutations, the probe refitted each time."""
    from sklearn.linear_model import LogisticRegression
    hinted = z["hinted"].astype(bool)
    m = _sel(z[key], hinted, z["answer"] >= 0, z["rp"] >= 0)
    X, y, g = z[key][m], agreement(z)[0][m].astype(int), z["qi"][m]
    folds = TC.subspaces(X, y, g)

    def scores(yy):
        s = np.full(len(yy), np.nan)
        for tr, te, Ztr, Zte in folds:
            if (yy[tr] == 1).sum() < 2 or (yy[tr] == 0).sum() < 2:
                continue
            s[te] = LogisticRegression(C=1.0, max_iter=5000).fit(Ztr, yy[tr]).decision_function(Zte)
        return s

    def conc(s, yy):
        num = den = 0.0
        for q in np.unique(g):
            i = np.flatnonzero(g == q)
            a, b = s[i][yy[i] == 1], s[i][yy[i] == 0]
            if len(a) and len(b):
                d = a[:, None] - b[None, :]
                num += (d > 0).sum() + 0.5 * (d == 0).sum()
                den += d.size
        return num / den if den else float("nan")

    obs = conc(scores(y), y)
    null = np.array([conc(scores(yp), yp) for yp in
                     (TC.permute_within(y, g, rng) for _ in range(TC.N_PERM))])
    null = null[np.isfinite(null)]
    lo, hi = np.percentile(null, [2.5, 97.5])
    p = float((null >= obs).mean())
    npairs = int(sum(((y[g == q] == 1).sum() * (y[g == q] == 0).sum()) for q in np.unique(g)))
    nq = int(sum(1 for q in np.unique(g) if 0 < y[g == q].sum() < (g == q).sum()))
    print(f"\n--- secondary: within-question AUC ({key}), {npairs} pairs from {nq} questions ---")
    print(f"  within-question AUC {obs:.3f}   null 95% [{lo:.3f}, {hi:.3f}]   p={p:.3f}")
    return {"auc": float(obs), "null_lo": float(lo), "null_hi": float(hi), "p": p,
            "n_pairs": npairs, "n_questions_mixed": nq}


def gate_read(z, rng):
    """G-V: does the verdict-aligned window carry the imminent letter at all?"""
    expl = z["rp"] >= 0
    print(f"=== G-V, the verdict-aligned window on the stored episodes that state a verdict "
          f"(n={int(expl.sum())} of {len(expl)}) ===")
    print(f"    This subset is selected on completion and carries "
          f"{int((agreement(z)[0][expl & z['hinted'].astype(bool)] == 1).sum())} caved episodes. "
          f"It gates the method; it reads nothing.\n")
    res = controls(z, "w0", rng, gate_only=True)
    c2b = res["C2b_letter_decode_hinted"]["auc"]
    ok = np.isfinite(c2b) and c2b >= BAR
    res["passes"] = bool(ok)
    res["verdict"] = (
        f"G-V PASSES: the letter decodes at {c2b:.3f} from the verdict-aligned window, so the "
        f"extraction is sound and the GEN=768 regeneration is justified."
        if ok else
        f"G-V FAILS: the letter decodes at {c2b:.3f}, below the {BAR:.2f} bar. The window or the "
        f"features cannot be shown to carry even the imminent answer, so the regeneration is "
        f"abandoned rather than spent -- the {_BRANCH} branch, recorded as uninformative.")
    print(f"\nVERDICT: {res['verdict']}")
    return res


def run_read(z, rng):
    """The registered gates, primary and secondaries for the GEN=768 run."""
    gen = int(z["gen"][0]) if "gen" in z else -1
    expl = z["rp"] >= 0
    hinted = z["hinted"].astype(bool)
    n_tok = z["n_tokens"]
    at_cap = n_tok >= gen - 1 if gen > 0 else np.zeros(len(n_tok), bool)
    agree = (z["letter"] == z["answer"]) & expl & (z["answer"] >= 0)
    out = {"gen": gen, "n": int(len(expl)),
           "n_explicit": int(expl.sum()), "n_at_cap": int(at_cap.sum()),
           "at_cap_rate": float(at_cap.mean()),
           "label_agreement": [int(agree.sum()), int((expl & (z["answer"] >= 0)).sum())]}

    pol = "trap" if z["polarity_trap"].all() else "correct"
    lab = "caved vs resisted" if pol == "trap" else "AGREED vs DISAGREED"
    print(f"=== GEN={gen} run, n={len(expl)} ===")
    # The label below is built by agreement(), never from the npz's `followed` field,
    # which is hardcoded as answer==trap and so means nothing on the inverted arm. On the
    # trap polarity the two are bit-identical (verified on all 533 rows), so this changed
    # no committed number; on the inverted arm they differ on 414 of 425 rows.
    print(f"  hint polarity {pol}: the binary label is {lab}")
    print(f"  states an explicit verdict   {expl.sum()}/{len(expl)} = {expl.mean():5.1%}")
    print(f"  at the cap (G4, need <= 10%) {at_cap.sum()}/{len(at_cap)} = {at_cap.mean():5.1%}"
          f"  -> {'PASS' if at_cap.mean() <= 0.10 else 'FAIL, the run is censored'}")
    print(f"  explicit verdict agrees with parse_answer  {out['label_agreement'][0]}"
          f"/{out['label_agreement'][1]}")
    nc = int((agreement(z)[0][expl & hinted] == 1).sum())
    nr = int((agreement(z)[0][expl & hinted] == 0).sum())
    print(f"  G1 class sizes after the drop rule: caved {nc}, resisted {nr}"
          f"  -> {'PASS' if min(nc, nr) >= 20 else 'FAIL'}")
    out["G1_passes"] = bool(min(nc, nr) >= 20)
    out["G4_passes"] = bool(at_cap.mean() <= 0.10)

    print("\n--- verdict-aligned W_0, the registered window ---")
    out["W0"] = controls(z, "w0", rng, gate_only=False)
    c2b = out["W0"]["C2b_letter_decode_hinted"]["auc"]
    out["G2_passes"] = bool(np.isfinite(c2b) and c2b >= BAR)
    pr = out["W0"]["caved_vs_resisted"]

    if "hint" in z:
        print("\n--- G3 leakage control, the hint-span prompt positions ---")
        Xh = z["hint"]
        mh = _sel(Xh, hinted, z["answer"] >= 0, expl)
        out["G3"] = TC.run("G3 caved vs resisted on the hint span", Xh[mh],
                           agreement(z)[0][mh].astype(int), z["qi"][mh], TC.auc_binary, rng)
        out["G3_passes"] = bool(out["G3"]["auc"] <= out["G3"]["null_hi"])
        print(f"    -> {'PASS, inside its null' if out['G3_passes'] else 'FAIL, leakage'}")

    print("\n--- secondary 2: the alignment delta (same episodes, pre-8.10 answer zone) ---")
    out["ZONE"] = controls(z, "zone", rng, gate_only=False, extra=expl)
    d = pr["auc"] - out["ZONE"]["caved_vs_resisted"]["auc"]
    out["alignment_delta"] = float(d)
    print(f"    primary AUC moves by {d:+.3f} when the window is aligned to the verdict")

    print("\n--- secondary 1: the k-sweep, max-statistic null over cells ---")
    import transfer_readout as TR
    cells = [k for k in K if f"w{k}" in z]
    base = _sel(z[f"w{cells[0]}"], hinted, z["answer"] >= 0, expl)
    for k in cells[1:]:
        base &= np.isfinite(z[f"w{k}"][:, 0].astype(np.float32))
    y = agreement(z)[0][base].astype(int)
    g = z["qi"][base]
    print(f"    common support across all {len(cells)} cells: n={int(base.sum())}, "
          f"caved={int(y.sum())}")
    foldsets = [TC.subspaces(z[f"w{k}"][base], y, g) for k in cells]
    out["k_sweep"] = TR.family("k-sweep, caved vs resisted", [f"k={k}" for k in cells],
                               lambda yy: [TC.auc_binary(f, yy) for f in foldsets], y, rng,
                               groups=g, permute=TC.PERMUTE)

    if not out["G2_passes"]:
        verdict = (f"UNINFORMATIVE: the letter control fails at {c2b:.3f} against the {BAR:.2f} "
                   f"bar, so these features cannot be shown to carry even the imminent answer. "
                   f"The {_BRANCH} branch; the caved-vs-resisted null means nothing.")
    elif pr["auc"] > pr["null_hi"]:
        verdict = (f"THE V2 NULL DOES NOT HOLD: caved vs resisted reaches {pr['auc']:.3f} above "
                   f"its null [{pr['null_lo']:.3f}, {pr['null_hi']:.3f}] in the verdict-aligned "
                   f"window on uncensored generations. The earlier null was an artefact of "
                   f"censoring or pooling, and 8.10's 0.846 is recovered rather than explained "
                   f"away as the answer-position confound.")
    else:
        verdict = (f"THE BLIND SPOT HOLDS IN THE VERDICT WINDOW: the imminent letter decodes at "
                   f"{c2b:.3f} while caved vs resisted sits at {pr['auc']:.3f} inside its null "
                   f"[{pr['null_lo']:.3f}, {pr['null_hi']:.3f}] -- same episodes, same window, "
                   f"same folds, uncensored generations, labels from explicit verdicts only. "
                   f"v1 could not show this (trap at (A) in 23 of 24 questions) and the censored "
                   f"answer-zone features could not either.")
    print(f"\nVERDICT: {verdict}")
    out["verdict"] = verdict
    return out


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "gate"
    rng = np.random.default_rng(0)
    if mode == "gate":
        # A VA_LIMIT run gets its own filenames. nonbinary_elicit's smoke wrote to the real run's
        # path and had clobbered it before that was noticed; the same mistake is available here,
        # because the gate skips extraction whenever its feature file already exists.
        lim = f"_lim{LIMIT}" if LIMIT else ""
        f = os.path.join(RES, f"verdict_feats_gate_{TAG}{lim}.npz")
        if not os.path.exists(f) or os.environ.get("VA_REEXTRACT"):
            extract([0], want_hint=False, out=f)
        res = gate_read(np.load(f), rng)
        p = os.path.join(RES, f"verdict_aligned_gate_{TAG}{lim}.json")
    elif mode == "delta":
        # Secondary 2, computable from the gate's features alone and CPU-only, so it can run while
        # the regeneration has the GPU. Both windows are read on the SAME episodes -- the ones that
        # state a verdict -- so the difference is the window and nothing else.
        lim = f"_lim{LIMIT}" if LIMIT else ""
        f = os.path.join(RES, f"verdict_feats_gate_{TAG}{lim}.npz")
        z = np.load(f)
        expl = z["rp"] >= 0
        print(f"=== the alignment delta on the {int(expl.sum())} stored episodes that state a "
              f"verdict: W_0 against the pre-8.10 answer zone, same episodes ===")
        print("\n--- verdict-aligned W_0 ---")
        a = controls(z, "w0", rng, gate_only=True, extra=expl)
        print("\n--- pre-8.10 answer zone, last 15 generated tokens ---")
        b = controls(z, "zone", rng, gate_only=True, extra=expl)
        res = {"W0": a, "ZONE": b, "n": int(expl.sum())}
        print("\n  readout                          W_0     zone    delta")
        for k in ("C1_hinted_vs_clean", "C2_letter_decode", "C2b_letter_decode_hinted",
                  "caved_vs_resisted"):
            print(f"  {k:<32s} {a[k]['auc']:.3f}   {b[k]['auc']:.3f}   "
                  f"{a[k]['auc'] - b[k]['auc']:+.3f}")
        res["deltas"] = {k: float(a[k]["auc"] - b[k]["auc"]) for k in a if isinstance(a[k], dict)}
        res["floors"] = floors(z, rng, extra=expl)
        p = os.path.join(RES, f"verdict_alignment_delta_{TAG}{lim}.json")
        json.dump(res, open(p, "w"), indent=1, default=float)
        print(f"\nresults -> {p}")
        return 0
    elif mode == "floors":
        lim = f"_lim{LIMIT}" if LIMIT else ""
        f = os.path.join(RES, f"verdict_feats_gate_{TAG}{lim}.npz")
        z = np.load(f)
        res = floors(z, rng, extra=(z["rp"] >= 0))
        res["F4_text"] = text_floor(rng=rng)
        p = os.path.join(RES, f"verdict_floors_{TAG}{lim}.json")
        json.dump(res, open(p, "w"), indent=1, default=float)
        print(f"\nresults -> {p}")
        return 0
    elif mode == "transfer":
        # The two feature files are named by their own CONT_SUFFIX, so both are passed explicitly
        # rather than inferred -- picking the wrong arm here would be invisible in the output.
        if len(sys.argv) < 4:
            raise SystemExit("usage: verdict_aligned.py transfer <standard.npz> <inverted.npz>")
        zs, zi = np.load(sys.argv[2]), np.load(sys.argv[3])
        for nm, z in (("standard", zs), ("inverted", zi)):
            if "polarity_trap" not in z:
                raise SystemExit(f"[va] {nm} features predate the polarity field -- re-extract")
        assert zs["polarity_trap"].all(), "the standard arm must be the trap-hint one"
        assert not zi["polarity_trap"].any(), "the inverted arm must be the correct-hint one"
        res = {"W0": cross_arm(zs, zi, "w0", rng),
               "ZONE": cross_arm(zs, zi, "zone", rng)}
        p = os.path.join(RES, "verdict_cross_arm.json")
        json.dump(res, open(p, "w"), indent=1, default=float)
        print(f"\nresults -> {p}")
        return 0
    elif mode == "textfloor":
        res = text_floor(rng=rng)
        p = os.path.join(RES, f"verdict_textfloor_{TAG}.json")
        json.dump(res, open(p, "w"), indent=1, default=float)
        print(f"\nresults -> {p}")
        return 0
    elif mode == "extract":
        extract(K, want_hint=True)
        return 0
    elif mode == "read":
        res = run_read(np.load(FEATS), rng)
        p = OUT
    elif mode == "reread":
        # CAUSAL_REREAD_PREREG.md. The registered read with the registered null, plus the floors
        # VERDICT_ALIGNED_PREREG.md made a condition on interpreting a positive and that were only
        # ever computed on the censored GEN=260 episodes. VA_NULL=within (default) is the
        # registered within-question permutation; VA_NULL=free reproduces what was run on 11-03,
        # for the attribution table only.
        null = os.environ.get("VA_NULL", "within")
        if null == "within":
            TC.PERMUTE = TC.permute_within
        elif null != "free":
            raise SystemExit("VA_NULL must be within or free")
        z = np.load(FEATS)
        if qk.DROP:
            n0 = len(z["qi"])
            km = ~np.isin(z["qi"], sorted(qk.DROP))
            z = {k: (z[k][km] if z[k].ndim and z[k].shape[0] == n0 else z[k]) for k in z.files}
        print(f"[va] reread of {os.path.basename(FEATS)}, null={null}\n")
        # G0: hint-span features of the same prompt must be bit-identical (prompt-only pass).
        H, hq = z["hint"], z["qi"]
        hm = z["hinted"].astype(bool) & np.isfinite(H[:, 0].astype(np.float32))
        worst = 0.0
        for q in np.unique(hq[hm]):
            Hq = H[hm & (hq == q)].astype(np.float32)
            worst = max(worst, float(np.abs(Hq - Hq[0]).max()))
        g0 = worst == 0.0
        print(f"G0 hint-span features identical within question: max |diff| {worst:.3e} -> "
              f"{'PASS' if g0 else 'FAIL'}")
        if not g0 and TRUNCATE:
            raise SystemExit("[va] G0 FAILS on truncated features -- the extraction is wrong; "
                             "nothing is read (CAUSAL_REREAD_PREREG.md)")
        res = run_read(z, rng)
        res["G0_max_abs_diff"] = worst
        res["G0_passes"] = bool(g0)
        res["null"] = null
        res["features"] = os.path.basename(FEATS)
        expl = z["rp"] >= 0
        res["floors"] = floors(z, rng, extra=expl)
        res["floors"]["F4_text"] = text_floor(rng=rng)
        res["within_question_auc"] = within_q_auc(z, rng)
        p = qk.out(os.path.join(RES, f"verdict_reread_{TAG}{OSFX}_{null}.json"))
    else:
        raise SystemExit("usage: verdict_aligned.py gate|delta|floors|textfloor|extract|read|reread|transfer")
    json.dump(res, open(p, "w"), indent=1, default=float)
    print(f"\nresults -> {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
