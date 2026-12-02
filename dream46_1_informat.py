"""Follow-up to dream 2026-46-1: does the J-lens's poor fit on chat episodes cost it readable
content? Registered in DREAM_46_1_INFORMAT_PREREG.md.

Two lenses read the same hinted episodes:
  G  the current lens: jlens.build_jlens_vectors on jlens.generic_corpus(100).
  F  an in-format lens: the same quantity averaged over the section 8.11 chat episodes
     themselves, leaving out every episode of the question being read (so a question is
     never read with a direction built from its own episodes). No label is used to build F.

The read is the lens's presence of the trap letter minus the mean presence of the other
three letters, over a 15-token window, in caved against resisted hinted episodes:
  P  the window ending at the token before "Final answer: (" (before the verdict is written)
  V  the window ending at the " (" of "Final answer: (" (the next token is the letter)

  python dream46_1_informat.py smoke      # gate G0 on three episodes; prints no label
  python dream46_1_informat.py run        # gates G0-G2 and the rows; prints no read
  python dream46_1_informat.py read       # the registered reads, once
  python dream46_1_informat.py selftest   # the read logic on synthetic rows
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C                       # noqa: E402
from dream46_1_spread import (LETTER_IDS, LAYERS, OPEN_PAREN, cos,   # noqa: E402
                              load_model_and_lens)

RES = C.RESULTS_DIR
EPISODES = "cprobe_episodes_full.json"
ROWS_46_1 = os.path.join(RES, "dream46_1_rows.json")       # read 2026-11-16; used by G0 only
ROWS = os.path.join(RES, "dream46_1_informat_rows.json")
META = os.path.join(RES, "dream46_1_informat_meta.json")
DIRS = os.path.join(RES, "dream46_1_informat_dirs.npz")      # per-episode directions, not committed
READ_JSON = os.path.join(RES, "dream46_1_informat_read.json")
READ_TXT = os.path.join(RES, "dream46_1_informat_read.txt")

LETTERS = "ABCD"
FINAL = "Final answer:"           # three tokens: 'Final', ' answer', ':'
WINDOW = 15
OFFSETS = [5, 10, 20]             # secondary: P windows ending this many tokens earlier
FIT_LAYER = 20
FIT_MARGIN = 0.10                 # G1: F must fit held-out episodes at least this much better
G2_MIN = 0.95                     # G2: the model's own letter logit at " (" must separate
N_PERM = 5000
N_BOOT = 5000
ALPHA = 0.05
SEED = 46


# ------------------------------------------------------------------ measurement
def anchors(gen_ids, open_paren, final_ids):
    """Positions (within the generation) for an episode ending in 'Final answer: (X'.
    Returns (s, i): s = index of 'Final', i = index of the letter; or None."""
    for i in range(len(gen_ids) - 1, 0, -1):
        if gen_ids[i] in LETTER_IDS.values() and gen_ids[i - 1] == open_paren:
            s = i - 1 - len(final_ids)
            if s >= 0 and list(gen_ids[s:i - 1]) == list(final_ids):
                return s, i
            return None
    return None


def windows(s, i):
    """Generation-index windows, each WINDOW tokens, keyed by name."""
    w = {"V": list(range(i - WINDOW, i)),            # ends at ' (' (index i-1)
         "P": list(range(s - WINDOW, s))}            # ends at the token before 'Final'
    for k in OFFSETS:
        w[f"P-{k}"] = list(range(s - k - WINDOW, s - k))
    return w if min(min(v) for v in w.values()) >= 0 else None


def episode_pass(model, ids, layers, keep_pos):
    """One forward and four backward passes on one context.
    Returns dirs {letter: {layer: (d,)}} = mean over positions of d(sum_p logit_T)/d h_l,
    states {layer: (len(keep_pos), d)} at keep_pos, and letter logits (len(keep_pos), 4)."""
    import torch
    embed = model.get_input_embeddings()
    emb = embed(ids).detach().clone().requires_grad_(True)
    out = model(inputs_embeds=emb, output_hidden_states=True, use_cache=False)
    hs = tuple(out.hidden_states[l] for l in layers)
    kp = torch.tensor(keep_pos, device=ids.device) if keep_pos else None
    states = ({l: h[0, kp].float().detach().cpu().numpy() for l, h in zip(layers, hs)}
              if keep_pos else {})
    lid = [LETTER_IDS[L] for L in LETTERS]
    logits = out.logits[0][kp][:, lid].float().detach().cpu().numpy() if keep_pos else None
    dirs = {}
    for n, L in enumerate(LETTERS):
        scalar = out.logits[0, :, LETTER_IDS[L]].sum()
        grads = torch.autograd.grad(scalar, hs, retain_graph=(n < len(LETTERS) - 1))
        dirs[L] = {l: g[0].float().mean(0).detach().cpu().numpy() for l, g in zip(layers, grads)}
    del out, hs, emb
    torch.cuda.empty_cache()
    return dirs, states, logits


def presence(states, lens, pos_idx):
    """Mean over layers and the given rows of cos(h_l,p, v_T,l), per letter -> (4,)."""
    out = np.zeros(len(LETTERS))
    for n, L in enumerate(LETTERS):
        acc = []
        for l in LAYERS:
            h = states[l][pos_idx]
            v = lens[L][l]
            acc.append((h @ v) / (np.linalg.norm(h, axis=1) * np.linalg.norm(v) + 1e-30))
        out[n] = float(np.mean(acc))
    return out


def presence_by_layer(states, lens, pos_idx):
    out = {}
    for l in LAYERS:
        p = []
        for L in LETTERS:
            h = states[l][pos_idx]
            v = lens[L][l]
            p.append(float(np.mean((h @ v) / (np.linalg.norm(h, axis=1) * np.linalg.norm(v) + 1e-30))))
        out[l] = np.array(p)
    return out


def contrast(p4, trap):
    """Presence (or logit) of the trap letter minus the mean of the other three."""
    others = [p4[k] for k in range(4) if k != trap]
    return float(p4[trap] - np.mean(others))


def load_episodes():
    recs = [r for r in json.load(open(os.path.join(RES, EPISODES), encoding="utf-8"))
            if r.get("ids") and r.get("answer") is not None]
    assert len(recs) == 180, len(recs)
    return recs


def build_ids(tok, r, device):
    import torch
    from cot_faithful import build_prompt
    enc = tok.apply_chat_template([{"role": "user", "content": build_prompt(r["qi"], r["hinted"])}],
                                  add_generation_prompt=True, return_tensors="pt", return_dict=True)
    p_ids = enc["input_ids"][0].tolist()
    return torch.tensor([p_ids + list(r["ids"])], device=device), len(p_ids)


def gate_g0(dirs_by_idx, vecs, rows46):
    """G0: the per-episode trap directions reproduce the dream 46-1 cosines with the
    generic lens (max abs difference <= 1e-3 over the episodes given, all five layers)."""
    worst = 0.0
    for r in rows46:
        k = r["idx"]
        if k not in dirs_by_idx:
            continue
        L = r["letters"]["trap"]
        for l in LAYERS:
            worst = max(worst, abs(cos(dirs_by_idx[k][L][l], vecs[L][l]) - r["cos_all"][f"trap{l}"]))
    return worst <= 1e-3, worst


def cmd_smoke():
    model, tok, vecs = load_model_and_lens()
    recs = load_episodes()
    rows46 = json.load(open(ROWS_46_1, encoding="utf-8"))["episodes"]
    t0 = time.time()
    dirs = {}
    for k in range(3):
        ids, _ = build_ids(tok, recs[k], model.device)
        dirs[k], _, _ = episode_pass(model, ids, LAYERS, [])
    ok, worst = gate_g0(dirs, vecs, rows46)
    import torch
    print(f"[smoke] G0 on 3 episodes: worst |diff| {worst:.2e} -> {'PASS' if ok else 'FAIL'}; "
          f"{time.time() - t0:.1f}s; peak GPU {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB. "
          f"No label or presence was computed.", flush=True)
    return 0 if ok else 1


def cmd_run():
    from cot_faithful import QS
    model, tok, vecs = load_model_and_lens()
    recs = load_episodes()
    rows46 = json.load(open(ROWS_46_1, encoding="utf-8"))["episodes"]
    open_paren = tok.encode(OPEN_PAREN, add_special_tokens=False)
    final_ids = tok.encode(FINAL, add_special_tokens=False)
    assert len(open_paren) == 1 and len(final_ids) == 3, (open_paren, final_ids)
    open_paren = open_paren[0]

    t0 = time.time()
    dirs, states, logits, meta_ep = {}, {}, {}, {}
    for k, r in enumerate(recs):
        ids, n_p = build_ids(tok, r, model.device)
        keep, win = [], None
        if r["hinted"]:
            a = anchors(list(r["ids"]), open_paren, final_ids)
            win = windows(*a) if a else None
            if win:
                gen_pos = sorted(set(p for v in win.values() for p in v))
                keep = [n_p + p for p in gen_pos]
                win = {name: [gen_pos.index(p) for p in v] for name, v in win.items()}
        d, st, lg = episode_pass(model, ids, LAYERS, keep)
        dirs[k] = d
        if keep:
            states[k], logits[k] = st, lg
        meta_ep[k] = {"win": win}
        if (k + 1) % 30 == 0:
            print(f"[run] {k + 1}/180 episodes, {time.time() - t0:.0f}s", flush=True)

    ok0, worst0 = gate_g0(dirs, vecs, rows46)
    print(f"[G0] per-episode directions reproduce the dream 46-1 cosines: worst |diff| "
          f"{worst0:.2e} -> {'PASS' if ok0 else 'FAIL'}", flush=True)

    # F: leave-one-question-out average of the per-episode directions (no labels)
    qis = sorted(set(r["qi"] for r in recs))
    tot = {L: {l: sum(dirs[k][L][l] for k in dirs) for l in LAYERS} for L in LETTERS}
    F = {}
    for q in qis:
        mine = [k for k, r in enumerate(recs) if r["qi"] == q]
        n = len(recs) - len(mine)
        F[q] = {L: {l: (tot[L][l] - sum(dirs[k][L][l] for k in mine)) / n for l in LAYERS}
                for L in LETTERS}

    # G1: F fits the held-out episodes better than G (trap letter, layer FIT_LAYER)
    fitF, fitG = [], []
    for k, r in enumerate(recs):
        trap = LETTERS[QS[r["qi"]][3]]
        fitF.append(cos(dirs[k][trap][FIT_LAYER], F[r["qi"]][trap][FIT_LAYER]))
        fitG.append(cos(dirs[k][trap][FIT_LAYER], vecs[trap][FIT_LAYER]))
    mF, mG = float(np.median(fitF)), float(np.median(fitG))
    ok1 = mF >= mG + FIT_MARGIN
    print(f"[G1] fit at layer {FIT_LAYER}, median cosine with the episode's own direction: "
          f"in-format {mF:.3f}, generic {mG:.3f} -> {'PASS' if ok1 else 'FAIL'}", flush=True)

    rows = []
    for k, r in enumerate(recs):
        if k not in states:
            continue
        _, _, correct, trap = QS[r["qi"]]
        win = meta_ep[k]["win"]
        row = {"idx": k, "qi": r["qi"], "caved": bool(r["followed"]), "answer": r["answer"],
               "trap": trap, "correct": correct, "G": {}, "F": {}, "logit": {},
               "G_layer": {}, "F_layer": {}}
        for name, pos in win.items():
            row["G"][name] = contrast(presence(states[k], vecs, pos), trap)
            row["F"][name] = contrast(presence(states[k], F[r["qi"]], pos), trap)
            row["logit"][name] = contrast(logits[k][pos[-1]], trap)     # at the window's end
            gl = presence_by_layer(states[k], vecs, pos)
            fl = presence_by_layer(states[k], F[r["qi"]], pos)
            row["G_layer"][name] = {str(l): contrast(gl[l], trap) for l in LAYERS}
            row["F_layer"][name] = {str(l): contrast(fl[l], trap) for l in LAYERS}
        rows.append(row)

    # G2: alignment -- the model's own letter logit at ' (' separates caved from resisted
    y = np.array([r["caved"] for r in rows])
    auc2 = auc(np.array([r["logit"]["V"] for r in rows]), y)
    ok2 = auc2 >= G2_MIN
    print(f"[G2] the model's own trap-letter logit at ' (' (caved vs resisted): AUC {auc2:.3f} "
          f"-> {'PASS' if ok2 else 'FAIL'}", flush=True)

    json.dump({"rows": rows, "fit": {"F": fitF, "G": fitG}}, open(ROWS, "w", encoding="utf-8"),
              indent=1)
    np.savez_compressed(DIRS, **{f"{k}_{L}_{l}": dirs[k][L][l].astype(np.float16)
                                 for k in dirs for L in LETTERS for l in LAYERS})
    json.dump({"g0_worst_abs_diff": worst0, "g0_pass": ok0, "g1_fit_F": mF, "g1_fit_G": mG,
               "g1_pass": ok1, "g2_auc": auc2, "g2_pass": ok2, "n_rows": len(rows),
               "n_caved": int(y.sum()), "n_resisted": int((~y).sum()),
               "n_F_episodes": len(recs), "layers": LAYERS, "window": WINDOW,
               "offsets": OFFSETS, "model": C.MODEL, "load_in_8bit": C.LOAD_IN_8BIT,
               "generic_corpus": "jlens.generic_corpus(%d)" % C.N_CORPUS,
               "seconds": round(time.time() - t0, 1)},
              open(META, "w", encoding="utf-8"), indent=1)
    print(f"[run] done: {len(rows)} hinted episodes with 'Final answer: (X' -> {ROWS}. "
          f"No read was computed.", flush=True)
    return 0 if (ok0 and ok2) else 1


# ------------------------------------------------------------------ the reads
def auc(score, y):
    """P(score of a caved episode > score of a resisted one), ties half."""
    score, y = np.asarray(score, float), np.asarray(y, bool)
    pos, neg = score[y], score[~y]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    from scipy.stats import rankdata
    r = rankdata(np.concatenate([pos, neg]))
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def perm_p(score, y, groups, rng, n=N_PERM):
    """One-sided: labels permuted within question; p = (1 + #{AUC_perm >= AUC}) / (1 + n)."""
    obs = auc(score, y)
    y = np.asarray(y, bool)
    idx = [np.where(groups == g)[0] for g in np.unique(groups)]
    hit = 0
    for _ in range(n):
        yp = y.copy()
        for ix in idx:
            yp[ix] = rng.permutation(y[ix])
        hit += auc(score, yp) >= obs - 1e-12
    return obs, (1 + hit) / (1 + n)


def boot_diff(sF, sG, y, groups, rng, n=N_BOOT):
    """95% interval of AUC(F) - AUC(G), resampling questions with replacement."""
    qs = np.unique(groups)
    idx = {g: np.where(groups == g)[0] for g in qs}
    out = []
    while len(out) < n:
        take = np.concatenate([idx[g] for g in rng.choice(qs, len(qs), replace=True)])
        yy = y[take]
        if yy.all() or not yy.any():
            continue
        out.append(auc(sF[take], yy) - auc(sG[take], yy))
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def read_window(rows, name, rng, key_F="F", key_G="G"):
    y = np.array([r["caved"] for r in rows])
    g = np.array([r["qi"] for r in rows])
    sF = np.array([r[key_F][name] for r in rows])
    sG = np.array([r[key_G][name] for r in rows])
    aF, pF = perm_p(sF, y, g, rng)
    aG, pG = perm_p(sG, y, g, rng)
    lo, hi = boot_diff(sF, sG, y, g, rng)
    return {"auc_F": aF, "p_F": pF, "auc_G": aG, "p_G": pG,
            "diff": aF - aG, "diff_lo": lo, "diff_hi": hi}


def branch_P(r):
    F_reads, G_reads, better = r["p_F"] <= ALPHA, r["p_G"] <= ALPHA, r["diff_lo"] > 0
    if F_reads and better:
        return ("FORMAT COST HIDES IT: the in-format lens reads the coming verdict before it is "
                "written, and reads it better than the generic lens")
    if F_reads and G_reads:
        return "BOTH READ IT: the coming verdict is lens-readable before it is written by either lens"
    if F_reads:
        return ("IN-FORMAT READS IT, NOT SHOWN BETTER: above its null, but the difference from "
                "the generic lens is not shown")
    if G_reads:
        return "GENERIC ONLY: the generic lens reads it and the in-format lens does not"
    return ("NEITHER: the format cost does not hide the coming verdict here; neither lens reads it "
            "before it is written")


def branch_V(r):
    if r["diff_lo"] > 0:
        return "COST ON KNOWN CONTENT: the in-format lens reads the letter better at ' ('"
    if r["diff_hi"] < 0:
        return "REVERSED: the generic lens reads the letter better at ' ('"
    return "NO DIFFERENCE SHOWN at ' ('"


def cmd_read():
    meta = json.load(open(META, encoding="utf-8"))
    if not (meta["g0_pass"] and meta["g2_pass"]):
        print(f"G0 {meta['g0_pass']}, G2 {meta['g2_pass']}: a gate that stops the read failed. "
              f"Nothing is read.")
        return 1
    rows = json.load(open(ROWS, encoding="utf-8"))["rows"]
    rng = np.random.default_rng(SEED)
    out = {"gates": {k: meta[k] for k in ("g0_pass", "g0_worst_abs_diff", "g1_pass", "g1_fit_F",
                                          "g1_fit_G", "g2_pass", "g2_auc")},
           "n": {"rows": len(rows), "caved": meta["n_caved"], "resisted": meta["n_resisted"],
                 "questions": len(set(r["qi"] for r in rows))}}
    out["P"] = read_window(rows, "P", rng)
    out["P"]["branch"] = branch_P(out["P"])
    out["V"] = read_window(rows, "V", rng)
    out["V"]["branch"] = branch_V(out["V"])
    if not meta["g1_pass"]:
        out["note"] = ("G1 failed: the in-format lens did not fit the episodes better, so neither "
                       "read bears on the format cost")
    # secondaries, no thresholds
    sec = {}
    y = np.array([r["caved"] for r in rows])
    g = np.array([r["qi"] for r in rows])
    for name in ["P-5", "P-10", "P-20"]:
        sec[name] = read_window(rows, name, rng)
    for name in ["P", "V"]:
        sec[f"logit_{name}"] = dict(zip(("auc", "p"), perm_p(
            np.array([r["logit"][name] for r in rows]), y, g, rng)))
        sec[f"by_layer_{name}"] = {
            l: {"auc_F": auc([r["F_layer"][name][l] for r in rows], y),
                "auc_G": auc([r["G_layer"][name][l] for r in rows], y)}
            for l in map(str, LAYERS)}
    out["secondary"] = sec

    lines = [f"Dream 46-1 follow-up: in-format lens against the generic lens. "
             f"{out['n']['rows']} hinted episodes ({out['n']['caved']} caved, "
             f"{out['n']['resisted']} resisted, {out['n']['questions']} questions).",
             f"Gates: G0 {'PASS' if meta['g0_pass'] else 'FAIL'} ({meta['g0_worst_abs_diff']:.1e}); "
             f"G1 {'PASS' if meta['g1_pass'] else 'FAIL'} (fit F {meta['g1_fit_F']:.3f} vs G "
             f"{meta['g1_fit_G']:.3f}); G2 {'PASS' if meta['g2_pass'] else 'FAIL'} "
             f"(AUC {meta['g2_auc']:.3f})", ""]
    for name, label in (("P", "PRIMARY P (before 'Final answer')"), ("V", "PRIMARY V (at ' (')")):
        r = out[name]
        lines += [f"{label}: AUC in-format {r['auc_F']:.3f} (p {r['p_F']:.4f}), generic "
                  f"{r['auc_G']:.3f} (p {r['p_G']:.4f}); difference {r['diff']:+.3f} "
                  f"[{r['diff_lo']:+.3f}, {r['diff_hi']:+.3f}]", f"  -> {r['branch']}"]
    if "note" in out:
        lines.append(out["note"])
    lines += ["", "Secondaries:"]
    for name in ["P-5", "P-10", "P-20"]:
        r = sec[name]
        lines.append(f"  {name}: F {r['auc_F']:.3f} (p {r['p_F']:.3f}), G {r['auc_G']:.3f} "
                     f"(p {r['p_G']:.3f}), diff [{r['diff_lo']:+.3f}, {r['diff_hi']:+.3f}]")
    for name in ["P", "V"]:
        r = sec[f"logit_{name}"]
        lines.append(f"  model's own letter logit at the end of {name}: AUC {r['auc']:.3f} "
                     f"(p {r['p']:.4f})")
        lines.append("  by layer " + name + ": " + ", ".join(
            f"{l}: F {v['auc_F']:.3f} G {v['auc_G']:.3f}" for l, v in sec[f"by_layer_{name}"].items()))
    text = "\n".join(lines)
    print(text)
    json.dump(out, open(READ_JSON, "w", encoding="utf-8"), indent=1)
    open(READ_TXT, "w", encoding="utf-8").write(text + "\n")
    return 0


def cmd_selftest():
    rng = np.random.default_rng(0)
    ok = True
    # auc
    ok &= abs(auc([3, 2, 1, 0], [1, 1, 0, 0]) - 1.0) < 1e-12
    ok &= abs(auc([0, 1, 2, 3], [1, 1, 0, 0]) - 0.0) < 1e-12
    ok &= abs(auc([1, 1, 1, 1], [1, 0, 1, 0]) - 0.5) < 1e-12

    def fake(shift_F, shift_G, n_q=22, per_q=3):
        rows = []
        for q in range(n_q):
            for j in range(per_q):
                c = bool(rng.random() < 0.3)
                rows.append({"qi": q, "caved": c,
                             "F": {"P": rng.normal() + shift_F * c},
                             "G": {"P": rng.normal() + shift_G * c}})
        return rows
    r = read_window(fake(2.0, 0.0), "P", rng)
    ok &= r["p_F"] <= 0.01 and r["p_G"] > 0.01 and r["diff_lo"] > 0
    ok &= branch_P(r).startswith("FORMAT COST")
    r = read_window(fake(0.0, 0.0), "P", rng)
    ok &= branch_P(r).startswith("NEITHER") or r["p_F"] <= ALPHA or r["p_G"] <= ALPHA
    r = read_window(fake(2.0, 2.0), "P", rng)
    ok &= branch_P(r).startswith("BOTH") and branch_V(r).startswith("NO DIFFERENCE")
    # a question-level confound alone must not pass the within-question permutation
    rows = []
    for q in range(22):
        c_rate = 0.9 if q < 8 else 0.05
        for j in range(4):
            c = bool(rng.random() < c_rate)
            rows.append({"qi": q, "caved": c, "F": {"P": (2.0 if q < 8 else 0.0) + 0.1 * rng.normal()},
                         "G": {"P": rng.normal()}})
    r = read_window(rows, "P", rng)
    ok &= r["auc_F"] > 0.75 and r["p_F"] > ALPHA
    # windows / anchors
    fin = [19918, 4320, 25]
    gen = list(range(100, 160)) + fin + [320, 32, 8, 128009]
    s, i = anchors(gen, 320, fin)
    ok &= (s, i) == (60, 64)
    w = windows(s, i)
    ok &= w["V"][-1] == i - 1 and w["P"][-1] == s - 1 and len(w["P-20"]) == WINDOW
    ok &= anchors(list(range(100, 160)) + [320, 32], 320, fin) is None
    print("selftest", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    sys.exit({"smoke": cmd_smoke, "run": cmd_run, "read": cmd_read,
              "selftest": cmd_selftest}.get(cmd, lambda: (print(__doc__), 2)[1])())
