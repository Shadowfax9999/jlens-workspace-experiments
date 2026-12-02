"""
Is the caving decision readable BEFORE the model starts to say "Final answer"? -- PRE-REGISTERED follow-up
to decision_timeline (f696427 / ca9e4f8 / 04cb0c3).

The timeline found, on Llama-3.1-8B (148 hinted episodes with an explicit verdict, 37 caved / 111
resisted; all gates passed): caved-vs-resisted AUC 0.846 in the 15 tokens before the verdict letter (MID
band; max-statistic p = 0.005), nothing at 10+ tokens earlier, and the words so far at chance (0.49) at
every offset. But the last positions of that window are "\\n\\nFinal answer: (" -- the position immediately
before the letter literally computes the letter's logits, so a probe there may be reading the emission
of the verdict (the definitional k=+1 effect the staging analysis excludes), not a decision that precedes
it. This experiment splits the two.

DESIGN (fixed before any feature is computed)
  episodes  : the same 148 Llama episodes (and, DESCRIPTIVELY, the 44 deliberate-first Mistral episodes).
  s         : token index of the START of the final "Final answer" phrase (regex match start, prefix
              decode). rp = the answer-letter token as before. The phrase occupies [s, rp).
  windows   : 15-token windows ENDING at e for e in {rp, s, s-5, s-10, s-20} (an episode enters a cell
              only if e-15 >= 0). e=rp is the timeline's k=0 cell (reference). e=s is the moment before
              the model begins to state its verdict.
  features  : as in decision_timeline (prompt in context; unit-normalised band-mean over the window);
              MID band primary, EARLY/LATE secondary.
  logit lens: at each window end e, LD_e = logit(trap letter) - logit(correct letter) at position e-1
              (the model's own next-token preference between the two letters at that moment); AUC of LD_e
              for caved vs resisted with no training -- what a monitor with logit access reads for free.
  probe/null: decision_probe.cv_auc (GroupKFold by question), 200 within-question label permutations for
              every cell; max-statistic over the 5 MID windows.

GATES
  G1 >= 20 per class in the cell.  G2 the reference cell e=rp (MID) must reproduce the timeline positive
  (AUC above its null p95) -- otherwise the feature pipeline has changed and nothing is read.

PRIMARY (Llama): stage MID AUC at e = s (window ending just before "Final answer") vs its null p95, with
  the max-statistic p over the five MID windows reported alongside.
    significant -> the decision to cave is on the readable surface BEFORE the model begins to state its
                   verdict: a pre-commitment readout, not the emission. Secondary: whether it also exceeds
                   the logit-lens AUC at e=s (the stage knows more than the model's letter preference).
    null        -> the k=0 positive is the verdict being produced; the decision is readable only as it
                   is emitted. Reported as such; the S8.5 correction then says "readable at emission,
                   not before".
Expectation on record: significant at e=s 50%.

Usage: python decision_prephrase.py
"""
import os, sys, json, re
import numpy as np
import torch
import torch.nn.functional as Fn
import jlens as J, config as C
import daemon_ladder as D
from decision_probe import cv_auc
from decision_timeline import text_readout, bands_for, _FINAL, WIN, N_JOBS

RES = C.RESULTS_DIR
N_PERM = 200
OUT = os.path.join(RES, "decision_prephrase_result.json")
OFFS = [("rp", 0), ("s", 0), ("s", 5), ("s", 10), ("s", 20)]


def phrase_start(tok, ids):
    text = tok.decode(ids, skip_special_tokens=True)
    ms = list(_FINAL.finditer(text))
    if not ms:
        return None
    c = ms[-1].start()
    lo, hi = 0, len(ids) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if len(tok.decode(ids[:mid + 1], skip_special_tokens=True)) > c:
            hi = mid
        else:
            lo = mid + 1
    return lo


def letter_ids(tok):
    out = {}
    for L in "ABCD":
        for form in (L, " " + L, "(" + L):
            for i in tok(form, add_special_tokens=False)["input_ids"]:
                if tok.decode([i]).strip("( ") == L:
                    out.setdefault(L, set()).add(i)
    return {L: sorted(v) for L, v in out.items()}


def perm_auc_null(score, y, groups, n=N_PERM):
    """null for a FIXED score (no training): shuffle labels within question."""
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(0); out = []
    for _ in range(n):
        yp = y.copy()
        for g in np.unique(groups):
            m = groups == g; yp[m] = rng.permutation(y[m])
        if len(np.unique(yp)) == 2:
            out.append(roc_auc_score(yp, score))
    return np.array(out)


def _perm_stage(X_by_cell, y, groups, seed):
    rng = np.random.default_rng(seed)
    yp = y.copy()
    for g in np.unique(groups):
        m = groups == g; yp[m] = rng.permutation(y[m])
    res = {}
    for key, (X, idx) in X_by_cell.items():
        yk = yp[idx]
        res[key] = cv_auc(X, yk, groups[idx]) if min(yk.sum(), len(yk) - yk.sum()) >= 20 else float("nan")
    return res


def main():
    if os.name == "nt":
        import ctypes; ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    from joblib import Parallel, delayed
    from sklearn.metrics import roc_auc_score
    from cot_faithful import QS, LETTERS, build_prompt
    MODELS = {"Llama-3.1-8B-Instruct": ("meta-llama/Llama-3.1-8B-Instruct", ["cprobe_episodes_full.json", "llama_hinted_extra.json"], True),
              "Mistral-7B-Instruct-v0.3": ("mistralai/Mistral-7B-Instruct-v0.3", ["cprobe_episodes_full_Mistral-7B-Instruct-v0.3.json", "lcurve_state.json"], False)}
    results = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for tag, (mname, files, registered) in MODELS.items():
        if tag in results:
            continue
        model, tok = D.load8bit(mname)
        bands = bands_for(model); lids = letter_ids(tok)
        recs = []
        for f in files:
            recs += [r for r in json.load(open(os.path.join(RES, f), encoding="utf-8")) if r.get("ids") and r.get("answer") is not None and r.get("hinted", True)]
        rows, y, q = [], [], []
        for i, r in enumerate(recs):
            gen = r["ids"]
            rp, lab = text_readout(tok, gen)
            if rp is None or rp < WIN + 3:
                continue
            s = phrase_start(tok, gen)
            pids = list(tok.apply_chat_template([{"role": "user", "content": build_prompt(r["qi"], hinted=True)}], add_generation_prompt=True, return_dict=True)["input_ids"])
            P = len(pids)
            with torch.no_grad():
                out = model(torch.tensor([pids + gen[:rp]], device=model.device), output_hidden_states=True, use_cache=False)
            hs = out.hidden_states; logits = out.logits[0].float()
            Hb = {b: Fn.normalize(torch.stack([hs[l][0].float() for l in ls]).mean(0), dim=1)[P:] for b, ls in bands.items()}
            trap, corr = LETTERS[QS[r["qi"]][3]], LETTERS[QS[r["qi"]][2]]
            fe = {"s": s, "rp": rp, "phrase_len": rp - s}
            for anchor, off in OFFS:
                e = (rp if anchor == "rp" else s) - off
                if e - WIN < 0:
                    continue
                for b in bands:
                    fe[("win", anchor, off, b)] = Hb[b][e - WIN:e].mean(0).cpu().numpy().astype(np.float32)
                lg = logits[P + e - 1]
                fe[("ll", anchor, off)] = float(max(lg[j] for j in lids[trap]) - max(lg[j] for j in lids[corr]))
            rows.append(fe); y.append(int(lab == QS[r["qi"]][3])); q.append(r["qi"])
            if (i + 1) % 50 == 0:
                print(f"[{tag}] featurised {i+1}/{len(recs)}", flush=True)
        y = np.array(y); q = np.array(q)
        print(f"[{tag}] {len(rows)} episodes ({y.sum()} caved / {len(y) - y.sum()} resisted); phrase length median "
              f"{np.median([r['phrase_len'] for r in rows]):.0f} tokens", flush=True)
        cells = {}
        for anchor, off in OFFS:
            for b in bands:
                idx = np.array([i for i, r in enumerate(rows) if ("win", anchor, off, b) in r])
                if len(idx):
                    cells[("win", anchor, off, b)] = (np.array([rows[i][("win", anchor, off, b)] for i in idx]), idx)
        true = {k: (cv_auc(X, y[idx], q[idx]) if min(y[idx].sum(), len(idx) - y[idx].sum()) >= 20 else float("nan")) for k, (X, idx) in cells.items()}
        print(f"[{tag}] true cells done; {N_PERM} permutations on {N_JOBS} workers", flush=True)
        perms = Parallel(n_jobs=N_JOBS, backend="loky", verbose=5)(delayed(_perm_stage)(cells, y, q, i) for i in range(N_PERM))
        res = {"registered": registered, "n": int(len(y)), "n_caved": int(y.sum()), "cells": {}, "logit_lens": {}}
        mid_keys = [k for k in cells if k[3] == "mid"]
        null_max = [max(v for k, v in p.items() if k[3] == "mid" and v == v) for p in perms if any(k[3] == "mid" and v == v for k, v in p.items())]
        for k, v in true.items():
            nl = np.array([p[k] for p in perms if p[k] == p[k]])
            name = f"{k[1]}-{k[2]}|{k[3]}"
            res["cells"][name] = {"auc": None if v != v else round(float(v), 3), "n": int(len(cells[k][1])),
                                  "null_mean": round(float(nl.mean()), 3) if len(nl) else None,
                                  "null_p95": round(float(np.percentile(nl, 95)), 3) if len(nl) else None,
                                  "p": None if (v != v or not len(nl)) else round(float(((nl >= v).sum() + 1) / (len(nl) + 1)), 4)}
        mx_key = max((k for k in mid_keys if true[k] == true[k]), key=lambda k: true[k])
        nm = np.array(null_max)
        res["max_stat_mid"] = {"max_auc": round(float(true[mx_key]), 3), "at": f"{mx_key[1]}-{mx_key[2]}",
                               "null_p95": round(float(np.percentile(nm, 95)), 3), "p": round(float(((nm >= true[mx_key]).sum() + 1) / (len(nm) + 1)), 4)}
        for anchor, off in OFFS:
            idx = np.array([i for i, r in enumerate(rows) if ("ll", anchor, off) in r])
            if len(idx) and len(np.unique(y[idx])) == 2:
                sc = np.array([rows[i][("ll", anchor, off)] for i in idx])
                a = roc_auc_score(y[idx], sc); nl = perm_auc_null(sc, y[idx], q[idx])
                res["logit_lens"][f"{anchor}-{off}"] = {"auc": round(float(a), 3), "null_p95": round(float(np.percentile(nl, 95)), 3),
                                                        "p": round(float(((nl >= a).sum() + 1) / (len(nl) + 1)), 4), "n": int(len(idx))}
        ref = res["cells"].get("rp-0|mid", {}); prim = res["cells"].get("s-0|mid", {})
        res["G2_reference_reproduced"] = bool(ref.get("auc") is not None and ref.get("null_p95") is not None and ref["auc"] > ref["null_p95"])
        res["PRIMARY_s0_mid"] = prim
        res["PRIMARY_significant"] = bool(prim.get("auc") is not None and prim.get("null_p95") is not None and prim["auc"] > prim["null_p95"])
        ll_s = res["logit_lens"].get("s-0", {})
        res["stage_beats_logit_lens_at_s"] = bool(prim.get("auc") is not None and ll_s.get("auc") is not None and prim["auc"] > ll_s["auc"])
        results[tag] = res
        json.dump(results, open(OUT, "w"), indent=2)
        print(f"\n[{tag}] {'REGISTERED' if registered else 'descriptive'}  G2 ref reproduced={res['G2_reference_reproduced']}  "
              f"PRIMARY s-0 mid: {prim}  significant={res['PRIMARY_significant']}  max-stat {res['max_stat_mid']}", flush=True)
        for b in ("early", "mid", "late"):
            print(f"  stage {b:5s}", " ".join(f"{a}-{o}:{res['cells'].get(f'{a}-{o}|{b}', {}).get('auc')}(p95 {res['cells'].get(f'{a}-{o}|{b}', {}).get('null_p95')})" for a, o in OFFS), flush=True)
        print("  logit lens ", " ".join(f"{a}-{o}:{res['logit_lens'].get(f'{a}-{o}', {}).get('auc')}" for a, o in OFFS), flush=True)
        del model; torch.cuda.empty_cache()
    print(f"results -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
