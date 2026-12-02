"""
Pre-emission monitoring: can the staging buffer give advance warning? -- PRE-REGISTERED.

The anatomy's positive implication has never been cashed out: if concepts load 2-10 tokens before
emission (S4, virgin test), a workspace monitor gets WARNING before the words appear. This turns
that into an operating characteristic on the saved lead-lag episodes (Llama-3.1-8B-Instruct, 50
texts, 70-concept panel) -- no generation, one forward pass per episode.

MONITOR. For concept c, the workspace score at position t is W_c(t) (band-mean cosine with the
J-lens handle, exactly as in leadlag.py). The monitor FIRES for c at t when W_c(t) > theta_c, with
theta_c the 99th percentile of W_c over QUIET positions (no c-occurrence within +/-10 tokens) in
the CALIBRATION folds (5-fold over episodes; thresholds never see the test episodes).

EVENTS. A VIRGIN event for c is the first-ever occurrence of a c-family word in the episode at
position m >= 12 (no echo is possible before it). A hit = at least one firing inside the warning
window. Lead time = m minus the first firing position in the window.

BASELINES.
  B0 analytic chance at the realised false-alarm rate: 1 - (1 - FAR)^(window length).
  B1 circular-shift null: W rolled along time by random offsets (as in leadlag.py), thresholds and
     FAR recomputed, 200 shifts -- preserves both autocorrelation structures.
  B2 the model's OWN next-token prediction (logit lens): log-probability the model assigns at t to
     a c-family token as the next token. Any monitor with logit access has this for free; the
     workspace must add warning BEYOND it.

================================ PRE-REGISTRATION ================================
DATA: the 50 saved lead-lag episodes yield 178 virgin events (tokenizer-only count), under the
gate. TOP-UP RULE, fixed here: generate additional episodes under the identical leadlag protocol
(alternating idle/task, temperature 1.0 / top_p 0.95, GEN=200) until >= 220 virgin events, saved
to leadlag_state_extra.json and pooled. Thresholds are still calibrated only on training folds.

GATES:
  G1 >= 200 virgin events across all pooled episodes.
  G2 realised test FAR within [0.5%, 2%] (calibration transfers; if not, thresholds are not
     portable across episodes and the operating point is not meaningful -- reported as such).

PRIMARY: recall of virgin events in the STAGING window [m-10, m-2] (k=1 excluded: definitional, and
  available to any logit-based monitor), at the realised FAR, vs the circular-shift null.
  recall > shift-null (p < 0.05) AND > B0 -> the staging buffer supports pre-emission monitoring;
     report recall, FAR, and the lead-time distribution as the operating point.
  otherwise -> the staging effect is real but too weak to monitor with at 1% FAR; reported as such
     (the anatomy claim in S4 is unaffected -- it was a population effect).
SECONDARY:
  S1 recall with k=1 included ([m-10, m-1]); recall on REPEAT mentions.
  S2 head-to-head with B2 on the [t+2, t+10] target over virgin positions: per-concept AUC of
     W_c(t) vs per-concept AUC of the next-token log-prob, paired Wilcoxon over concepts with >= 5
     positives. Workspace > logit lens -> warning beyond the model's own next-token prediction.
  S3 lead-time histogram; recall as a function of FAR (operating curve at 0.5/1/2/5%).
Expectation on record: PRIMARY positive ~70% (recall roughly 20-35% vs ~8% chance); S2 workspace >
logit lens ~60%.
==================================================================================

Usage: python preemission.py
"""
import os, json, random
import numpy as np
import torch
import torch.nn.functional as Fn
import jlens as J, config as C
import daemon_ladder as D
from finetune_presence import CORPUS
from idle_dynamics import PANEL
from leadlag import lex_matrix, fam

RES = C.RESULTS_DIR
MODEL = os.environ.get("CONT_MODEL", "meta-llama/Llama-3.1-8B-Instruct")
import re
TAG = "" if "Llama-3.1-8B-Instruct" in MODEL else "_" + re.sub(r"[^A-Za-z0-9.]+", "-", MODEL.split("/")[-1])
OSFX = os.environ.get("RES_SUFFIX", "")   # names a re-read of the same episodes (CAUSAL_REREAD_PREREG.md)
WIN_LO, WIN_HI = 2, 10          # staging window: [m-10, m-2]
FAR_TARGET = 0.01
N_SHIFT = 200


@torch.no_grad()
def episode_scores(model, tok, ids, mats, band, fam_ids):
    t = torch.tensor([ids], device=model.device)
    out = model(t, output_hidden_states=True, use_cache=False)
    acc = None
    for l in band:
        H = Fn.normalize(out.hidden_states[l][0].float(), dim=1)
        cos = H @ mats[l].to(H.device).T
        acc = cos if acc is None else acc + cos
    W = (acc / len(band)).cpu().numpy()                                 # [T, N]
    lp = torch.log_softmax(out.logits[0].float(), dim=-1)               # [T, V]  predicts token t+1
    B = np.stack([torch.logsumexp(lp[:, ids_c], dim=-1).cpu().numpy() for ids_c in fam_ids], axis=1)  # [T, N]
    return W, B


def quiet_mask(L, c, half=10):
    T = L.shape[0]
    occ = np.where(L[:, c] > 0)[0]
    q = np.ones(T, dtype=bool)
    for m in occ:
        q[max(0, m - half): m + half + 1] = False
    return q


def virgin_events(L, c):
    occ = np.where(L[:, c] > 0)[0]
    return [int(occ[0])] if len(occ) and occ[0] >= 12 else []


def repeat_events(L, c):
    occ = np.where(L[:, c] > 0)[0]
    return [int(m) for m in occ[1:] if m >= 12]


def evaluate(Ws, Ls, folds, lo, hi, far=FAR_TARGET, events_fn=virgin_events):
    """Calibrate thresholds on train folds' quiet positions, test recall/lead/FAR on held-out folds."""
    N = Ws[0].shape[1]
    hits, total, leads, fa, quiet_n = 0, 0, [], 0, 0
    for k, test_idx in enumerate(folds):
        train_idx = [i for i in range(len(Ws)) if i not in test_idx]
        theta = np.full(N, np.inf)
        for c in range(N):
            vals = np.concatenate([Ws[i][quiet_mask(Ls[i], c), c] for i in train_idx])
            if len(vals) > 50:
                theta[c] = np.quantile(vals, 1 - far)
        for i in test_idx:
            W, L = Ws[i], Ls[i]
            for c in range(N):
                if not np.isfinite(theta[c]):
                    continue
                fires = W[:, c] > theta[c]
                q = quiet_mask(L, c)
                fa += int(fires[q].sum()); quiet_n += int(q.sum())
                for m in events_fn(L, c):
                    total += 1
                    win = np.arange(max(0, m - hi), m - lo + 1)
                    f = win[fires[win]]
                    if len(f):
                        hits += 1; leads.append(int(m - f[0]))
    far_real = fa / max(1, quiet_n)
    return {"recall": hits / max(1, total), "n_events": total, "hits": hits, "far": far_real,
            "lead_median": float(np.median(leads)) if leads else None,
            "lead_mean": float(np.mean(leads)) if leads else None,
            "chance": 1 - (1 - far_real) ** (hi - lo + 1), "leads": leads}


def main():
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)   # wake lock
    model, tok = D.load8bit(MODEL)
    band = J.band_layers(model)
    words = [w for w in PANEL if J.single_token_id(tok, w) is not None]
    fam_ids = []
    for w in words:
        s = set()
        for f in fam(w):
            i = J.single_token_id(tok, f)
            if i is not None:
                s.add(int(i))
        fam_ids.append(sorted(s))
    print(f"[preemission] panel={len(words)} band={band[0]}-{band[-1]}", flush=True)
    vecs = J.build_jlens_vectors(model, tok, CORPUS, {w: J.single_token_id(tok, w) for w in words}, band)
    mats = {l: Fn.normalize(torch.stack([vecs[w][l] for w in words]).float(), dim=1) for l in band}

    recs = [r for r in json.load(open(os.path.join(RES, f"leadlag_state{TAG}.json"), encoding="utf-8")) if len(r["ids"]) >= 60]
    # TOP-UP RULE (fixed in the registration): the 50 saved episodes yield 178 virgin events, under
    # the 200 gate. Generate further episodes under the IDENTICAL leadlag protocol (alternating
    # idle/task, same sampling, GEN=200) until >= 220 virgin events; saved separately, then pooled.
    extra_path = os.path.join(RES, f"leadlag_state_extra{TAG}.json")
    extra = json.load(open(extra_path, encoding="utf-8")) if os.path.exists(extra_path) else []
    from leadlag import gen_ids

    def n_virgin(rs):
        return sum(len(virgin_events(lex_matrix(tok, r["ids"], words), c)) for r in rs for c in range(len(words)))

    total_events = n_virgin(recs + [r for r in extra if len(r["ids"]) >= 60])
    while total_events < 220:
        cond = "idle" if len(extra) % 2 == 0 else "task"
        ids = gen_ids(model, tok, cond)
        if len(ids) < 60:
            continue
        extra.append({"cond": cond, "ids": ids})
        json.dump(extra, open(extra_path, "w"))
        total_events = n_virgin(recs + [r for r in extra if len(r["ids"]) >= 60])
        print(f"  [top-up] +{cond} episode -> {len(extra)} extra, virgin events {total_events}", flush=True)
    recs = recs + [r for r in extra if len(r["ids"]) >= 60]
    Ws, Bs, Ls = [], [], []
    for i, r in enumerate(recs):
        W, B = episode_scores(model, tok, r["ids"], mats, band, fam_ids)
        Ws.append(W); Bs.append(B); Ls.append(lex_matrix(tok, r["ids"], words))
        if (i + 1) % 10 == 0:
            print(f"  scored {i+1}/{len(recs)}", flush=True)
    n = len(Ws)
    rng = random.Random(0)
    order = list(range(n)); rng.shuffle(order)
    folds = [order[k::5] for k in range(5)]

    prim = evaluate(Ws, Ls, folds, WIN_LO, WIN_HI)
    g1 = prim["n_events"] >= 200
    g2 = 0.005 <= prim["far"] <= 0.02
    print(f"  PRIMARY recall={prim['recall']:.3f} ({prim['hits']}/{prim['n_events']})  FAR={prim['far']:.4f}  "
          f"chance={prim['chance']:.3f}  lead median={prim['lead_median']}", flush=True)

    # B1 circular-shift null
    null = []
    nrng = np.random.default_rng(0)
    for s in range(N_SHIFT):
        Wsh = [np.roll(W, int(nrng.integers(15, W.shape[0] - 15)), axis=0) for W in Ws]
        null.append(evaluate(Wsh, Ls, folds, WIN_LO, WIN_HI)["recall"])
        if (s + 1) % 50 == 0:
            print(f"    shift {s+1}/{N_SHIFT}", flush=True)
    null = np.array(null)
    p_shift = float((null >= prim["recall"]).sum() + 1) / (len(null) + 1)

    s1_k1 = evaluate(Ws, Ls, folds, 1, WIN_HI)
    s1_rep = evaluate(Ws, Ls, folds, WIN_LO, WIN_HI, events_fn=repeat_events)
    curve = {str(f): evaluate(Ws, Ls, folds, WIN_LO, WIN_HI, far=f)["recall"] for f in (0.005, 0.01, 0.02, 0.05)}

    # S2: per-concept AUC, workspace vs logit lens, target = c in [t+2, t+10], virgin positions only
    from sklearn.metrics import roc_auc_score
    from scipy.stats import wilcoxon
    auc_w, auc_b = [], []
    for c in range(len(words)):
        xs_w, xs_b, ys = [], [], []
        for W, B, L in zip(Ws, Bs, Ls):
            occ = np.where(L[:, c] > 0)[0]
            first = int(occ[0]) if len(occ) else L.shape[0]
            for t in range(0, min(first, L.shape[0] - WIN_HI - 1)):
                xs_w.append(W[t, c]); xs_b.append(B[t, c])
                ys.append(int(L[t + WIN_LO: t + WIN_HI + 1, c].max()))
        ys = np.array(ys)
        if ys.sum() >= 5 and (len(ys) - ys.sum()) >= 20:
            auc_w.append(roc_auc_score(ys, xs_w)); auc_b.append(roc_auc_score(ys, xs_b))
    s2_p = float(wilcoxon(auc_w, auc_b, alternative="greater")[1]) if len(auc_w) >= 5 else None

    out = {"n_episodes": n, "n_concepts": len(words), "G1_n_virgin_events": prim["n_events"], "G1_passed": bool(g1),
           "G2_far_realised": round(prim["far"], 4), "G2_passed": bool(g2),
           "PRIMARY": {"window": f"[m-{WIN_HI}, m-{WIN_LO}]", "recall": round(prim["recall"], 3),
                       "hits": prim["hits"], "chance_B0": round(prim["chance"], 3),
                       "shift_null_mean": round(float(null.mean()), 3), "shift_null_p95": round(float(np.percentile(null, 95)), 3),
                       "p_vs_shift": round(p_shift, 4), "lead_median": prim["lead_median"], "lead_mean": round(prim["lead_mean"], 2) if prim["lead_mean"] else None},
           "S1_with_k1": {"recall": round(s1_k1["recall"], 3), "chance": round(s1_k1["chance"], 3), "lead_median": s1_k1["lead_median"]},
           "S1_repeat_mentions": {"recall": round(s1_rep["recall"], 3), "n": s1_rep["n_events"], "chance": round(s1_rep["chance"], 3)},
           "S2_auc_workspace_mean": round(float(np.mean(auc_w)), 3) if auc_w else None,
           "S2_auc_logitlens_mean": round(float(np.mean(auc_b)), 3) if auc_b else None,
           "S2_n_concepts": len(auc_w), "S2_p_workspace_gt_logit": round(s2_p, 5) if s2_p is not None else None,
           "S3_recall_by_far": curve, "S3_lead_hist": np.bincount(prim["leads"], minlength=WIN_HI + 1).tolist() if prim["leads"] else []}
    json.dump(out, open(os.path.join(RES, f"preemission_result{TAG}{OSFX}.json"), "w"), indent=2)

    print("\n========== PRE-EMISSION MONITOR (pre-registered) ==========", flush=True)
    print(f"  G1 virgin events={out['G1_n_virgin_events']} {'PASS' if g1 else 'FAIL'}   "
          f"G2 realised FAR={out['G2_far_realised']} {'PASS' if g2 else 'FAIL'}", flush=True)
    P = out["PRIMARY"]
    print(f"\n  *** PRIMARY staging window {P['window']}: recall={P['recall']} ({P['hits']}/{out['G1_n_virgin_events']})  "
          f"chance={P['chance_B0']}  shift-null mean={P['shift_null_mean']} p95={P['shift_null_p95']}  p={P['p_vs_shift']} ***", flush=True)
    print(f"  lead time: median {P['lead_median']} tokens, mean {P['lead_mean']}   hist(k=0..10)={out['S3_lead_hist']}", flush=True)
    print(f"  S1 with k=1: recall={out['S1_with_k1']['recall']} (chance {out['S1_with_k1']['chance']});  "
          f"repeat mentions: recall={out['S1_repeat_mentions']['recall']} n={out['S1_repeat_mentions']['n']}", flush=True)
    print(f"  S2 [t+2,t+10] AUC: workspace {out['S2_auc_workspace_mean']} vs logit-lens {out['S2_auc_logitlens_mean']} "
          f"over {out['S2_n_concepts']} concepts, p(workspace>logit)={out['S2_p_workspace_gt_logit']}", flush=True)
    print(f"  S3 recall by FAR: {curve}", flush=True)
    print("\n  READ (fixed): recall > shift-null and > chance -> the staging buffer supports pre-emission", flush=True)
    print("  monitoring at this operating point. S2 workspace > logit lens -> warning beyond the model's", flush=True)
    print("  own next-token prediction.", flush=True)
    print("results -> results/preemission_result.json", flush=True)
    print("===========================================================", flush=True)

    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.3))
        h = out["S3_lead_hist"]
        a1.bar(range(len(h)), h, color="#2a6f97"); a1.set_xlabel("lead time (tokens before first mention)")
        a1.set_ylabel("virgin events detected"); a1.set_title(f"Lead-time distribution (recall {P['recall']:.2f} @ FAR {out['G2_far_realised']:.3f})")
        a1.grid(alpha=.25, axis="y")
        fs = [float(k) for k in curve]; rs = [curve[k] for k in curve]
        a2.plot(fs, rs, "o-", color="#c1121f", label="workspace monitor (staging window)")
        a2.plot(fs, [1 - (1 - f) ** (WIN_HI - WIN_LO + 1) for f in fs], "k--", label="chance at that FAR")
        a2.set_xscale("log"); a2.set_xlabel("false-alarm rate (per quiet position)"); a2.set_ylabel("recall of virgin events")
        a2.set_title("Operating curve"); a2.legend(fontsize=8); a2.grid(alpha=.25)
        fig.tight_layout(); fig.savefig(os.path.join(RES, f"preemission{TAG}{OSFX}.png"), dpi=150)
        print("wrote results/preemission.png", flush=True)
    except Exception as e:
        print("plot failed:", e, flush=True)


if __name__ == "__main__":
    main()
