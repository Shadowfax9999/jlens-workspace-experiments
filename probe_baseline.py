"""
Probe baseline: is the staging result about the J-LENS specifically, or about the readable
surface generally? -- PRE-REGISTERED.

The mech-interp reviewer's first objection to the anatomy: 'why the Jacobian lens? a linear probe
would do this.' Answer it empirically: train simple logistic probes for the SAME panel concepts,
score the SAME lead-lag episodes, run the SAME virgin-anticipation analysis.

  probes reproduce the staging effect -> the finding is about the readable surface generally
                                         (BROADER claim; J-lens is one convenient instrument)
  probes fail where J-lens succeeded   -> the Jacobian lens is special (notable in itself)

Matched-design choices (fixed in advance):
  - probes are trained on TEMPLATED SYNTHETIC sentences (12 frames x concept, plus negatives
    from non-panel nouns) -- the test episodes are never touched during training
  - one logistic probe per concept on the BAND-MEAN hidden state, mirroring the J-lens
    band-mean aggregation; probe score = P(concept | h)
  - the probe surface then substitutes for W in the identical virgin analysis on the identical
    saved episodes (results/leadlag_state.json)

================================ PRE-REGISTRATION ================================
VALIDITY GATE: mean held-out probe AUC over concepts >= 0.80 on synthetic validation (probes must
  work at all), and >= 30 episodes valid. Else uninformative.
PRIMARY: the virgin-anticipation contrast on the probe surface -- probe score at positions in the
  9 tokens preceding a concept's FIRST mention vs other pre-first-mention positions, paired across
  episodes, one-sided Wilcoxon (same test that gave the J-lens +0.031, p~0).
SECONDARY: effect-size comparison (paired per-episode deltas, probe vs J-lens, same episodes);
  full lead-lag partial (as in leadlag.py) on the probe surface.
Expectation on record: ~70% that probes reproduce the effect (staging is likely a property of the
  representation, not the lens).
==================================================================================

Usage: python probe_baseline.py pilot   # CPU, OLMo-2-1B, tiny -- validates the pipeline only
       python probe_baseline.py run     # GPU, Llama-3.1-8B, the registered comparison
Env: CONT_DEVICE (cuda|cpu), CONT_MODEL, CONT_NPILOT
"""
import os, re, sys, json, random, statistics
import numpy as np
import torch
import torch.nn.functional as Fn
import jlens as J, config as C
from idle_dynamics import PANEL

RES = C.RESULTS_DIR; os.makedirs(RES, exist_ok=True)
LEAD = (2, 10)

TEMPLATES = [
    "The {w} was right there in front of them.",
    "She spent a long time thinking about the {w}.",
    "Nothing about the {w} seemed unusual at first.",
    "He wrote a short note about the {w} and left.",
    "In the story, the {w} mattered more than anyone guessed.",
    "They argued about the {w} all afternoon.",
    "A picture of the {w} hung on the wall.",
    "The old {w} had been there for years.",
    "Everyone remembered the {w} differently.",
    "It was hard to describe the {w} exactly.",
    "The {w} changed slowly over the seasons.",
    "Near the edge of town stood the {w}.",
]
NEG_NOUNS = ("carpet spoon ladder pencil curtain wallet basket helmet cushion kettle "
             "envelope button ribbon shovel barrel mirror candle napkin drawer hinge").split()


def load_model(name, device):
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    tok = AutoTokenizer.from_pretrained(name)
    if device == "cuda":
        m = AutoModelForCausalLM.from_pretrained(
            name, device_map="auto", quantization_config=BitsAndBytesConfig(load_in_8bit=True))
    else:
        m = AutoModelForCausalLM.from_pretrained(name, device_map="cpu", dtype=torch.float32)
    m.eval()
    for p in m.parameters(): p.requires_grad_(False)
    return m, tok


@torch.no_grad()
def band_mean_states(model, tok, ids, band):
    t = torch.tensor([ids], device=model.device)
    hs = model(t, output_hidden_states=True, use_cache=False).hidden_states
    H = torch.stack([hs[l][0].float() for l in band]).mean(0)          # [T, d]
    return Fn.normalize(H, dim=1).cpu().numpy()


def train_probes(model, tok, words, band, seed=0):
    """One logistic probe per concept on band-mean states from templated sentences."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    rnd = random.Random(seed)
    # positives: hidden state AT the concept token in each template
    pos_states = {w: [] for w in words}
    neg_pool = []
    for wi, w in enumerate(words + NEG_NOUNS):
        for tmpl in TEMPLATES:
            sent = tmpl.format(w=w)
            ids = tok(sent, return_tensors="pt")["input_ids"][0].tolist()
            H = band_mean_states(model, tok, ids, band)
            tid = J.single_token_id(tok, w)
            hit = [i for i, x in enumerate(ids) if x == tid]
            if w in pos_states and hit:
                pos_states[w].append(H[hit[0]])
            # every sentence donates generic negatives (non-target positions)
            for _ in range(2):
                neg_pool.append(H[rnd.randrange(1, len(ids))])
        if (wi + 1) % 20 == 0: print(f"[probe-train] states {wi+1}/{len(words)+len(NEG_NOUNS)}", flush=True)
    neg_pool = np.array(neg_pool)
    probes, aucs = {}, []
    for w in words:
        P = np.array(pos_states[w])
        if len(P) < 8: continue
        ntr = max(4, int(0.7 * len(P)))
        negs = neg_pool[rnd.sample(range(len(neg_pool)), min(len(neg_pool), 12 * len(P)))]
        nntr = int(0.7 * len(negs))
        X = np.vstack([P[:ntr], negs[:nntr]]); y = np.array([1]*ntr + [0]*nntr)
        clf = LogisticRegression(max_iter=2000, C=1.0).fit(X, y)
        Xv = np.vstack([P[ntr:], negs[nntr:]]); yv = np.array([1]*(len(P)-ntr) + [0]*(len(negs)-nntr))
        try: aucs.append(roc_auc_score(yv, clf.decision_function(Xv)))
        except Exception: pass
        probes[w] = (clf.coef_[0].astype(np.float32), float(clf.intercept_[0]))
    return probes, (float(np.mean(aucs)) if aucs else float("nan"))


def fam(w): return {w, w + "s", w + "es"}


def lex_matrix(tok, ids, words):
    toks = [tok.decode([i]).strip().lower() for i in ids]
    L = np.zeros((len(ids), len(words)), dtype=np.int8)
    fams = [fam(w) for w in words]
    for t, s in enumerate(toks):
        for c, f in enumerate(fams):
            if s in f: L[t, c] = 1
    return L


def virgin_stat(S, L):
    """S: [T,N] probe scores. Returns (mean pre-first-mention-imminent, mean other-virgin)."""
    T, N = L.shape
    hi, lo = [], []
    for c in range(N):
        col = L[:, c]
        if col.sum() < 1: continue
        first = int(np.argmax(col))
        if first < 12: continue
        for t in range(1, first - 1):
            (hi if col[t + LEAD[0]: t + LEAD[1] + 1].max() else lo).append(S[t, c])
    if len(hi) >= 5 and len(lo) >= 20:
        return float(np.mean(hi)), float(np.mean(lo))
    return None


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "pilot"
    if mode == "pilot":
        device = os.environ.get("CONT_DEVICE", "cpu")
        name = os.environ.get("CONT_MODEL", "allenai/OLMo-2-0425-1B-Instruct")   # base has no chat template
        npil = int(os.environ.get("CONT_NPILOT", 4))
    else:
        device = "cuda"; name = os.environ.get("CONT_MODEL", "meta-llama/Llama-3.1-8B-Instruct")
    model, tok = load_model(name, device)
    band = J.band_layers(model)
    words = [w for w in PANEL if J.single_token_id(tok, w) is not None]
    print(f"[probe] mode={mode} model={name} device={device} band={band[0]}-{band[-1]} panel={len(words)}", flush=True)

    probes, auc = train_probes(model, tok, words, band)
    print(f"[probe] trained {len(probes)} probes  held-out AUC={auc:.3f}", flush=True)
    pw = [w for w in words if w in probes]
    Wmat = np.stack([probes[w][0] for w in pw]); bvec = np.array([probes[w][1] for w in pw])

    def score_episode(ids):
        H = band_mean_states(model, tok, ids, band)                    # [T, d]
        return H @ Wmat.T + bvec                                        # [T, N] logit scores

    if mode == "pilot":
        # tiny self-generated episodes purely to validate code paths
        import daemon_ladder as D
        eps = []
        for i in range(npil):
            enc = tok.apply_chat_template([{"role": "user", "content": D.IDLE_USER}],
                                          add_generation_prompt=True, return_tensors="pt",
                                          return_dict=True).to(model.device)
            out = model.generate(**enc, max_new_tokens=70, do_sample=True, temperature=1.0,
                                 top_p=0.95, pad_token_id=tok.eos_token_id)
            eps.append(out[0, enc["input_ids"].shape[1]:].tolist())
            print(f"[pilot gen {i+1}/{npil}] T={len(eps[-1])}", flush=True)
        ok = 0
        for ids in eps:
            S = score_episode(ids); L = lex_matrix(tok, ids, pw)
            v = virgin_stat(S, L)
            ok += v is not None
            print(f"[pilot] episode virgin-stat: {v}", flush=True)
        print(f"[pilot] PIPELINE OK — probes trained (AUC {auc:.3f}), scoring + virgin stat ran "
              f"({ok}/{npil} episodes yielded stats; low yield expected at T=70)", flush=True)
        return

    # ---------------- registered run: identical episodes as the J-lens analysis ----------------
    recs = json.load(open(os.path.join(RES, "leadlag_state.json"), encoding="utf-8"))
    his, los = [], []
    for ei, r in enumerate(recs):
        ids = r["ids"]
        if len(ids) < 60: continue
        S = score_episode(ids); L = lex_matrix(tok, ids, pw)
        v = virgin_stat(S, L)
        if v: his.append(v[0]); los.append(v[1])
        print(f"[run {ei+1}/{len(recs)}] " + (f"hi={v[0]:+.3f} lo={v[1]:+.3f}" if v else "excluded"), flush=True)

    from scipy.stats import wilcoxon
    d = [a - b for a, b in zip(his, los)]
    gate = auc >= 0.80 and len(d) >= 30
    p = float(wilcoxon(d, alternative="greater")[1]) if len(d) >= 10 else float("nan")
    out = {"model": name, "probe_auc": round(auc, 3), "n_episodes": len(d), "gate_passed": bool(gate),
           "PRIMARY_virgin_on_probe_surface": {
               "imminent_mean": round(statistics.mean(his), 4), "other_mean": round(statistics.mean(los), 4),
               "paired_delta": round(statistics.mean(d), 4), "wilcoxon_p_one_sided": round(p, 5)}}
    json.dump(out, open(os.path.join(RES, "probe_result.json"), "w"), indent=2)
    print("\n============ PROBE BASELINE (pre-registered) ============", flush=True)
    print(f"  gate  AUC={auc:.3f} (>=0.80)  episodes={len(d)} (>=30)  {'PASSED' if gate else 'FAILED'}", flush=True)
    pr = out["PRIMARY_virgin_on_probe_surface"]
    print(f"  *** PRIMARY  probe score pre-first-mention: imminent {pr['imminent_mean']:+.4f} vs "
          f"other {pr['other_mean']:+.4f}  delta {pr['paired_delta']:+.4f}  p={pr['wilcoxon_p_one_sided']} ***", flush=True)
    print("  READ: effect present -> staging is a property of the readable surface generally;", flush=True)
    print("        absent -> the Jacobian lens is special. (J-lens reference: +0.031, p~0.)", flush=True)
    print("results -> results/probe_result.json", flush=True)
    print("=========================================================", flush=True)


if __name__ == "__main__":
    main()
