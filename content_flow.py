"""
Does idle workspace content flow into creative output? -- PRE-REGISTERED.

Chain under test:  seeded memory -> idle workspace state -> content of subsequent creative output.
Builds on the replay result (idle workspace reactivates whichever memory it holds, crossed
DiD +0.027, surface-controlled) and a validated instrument (null test: the daemon contrast is
73 sd outside random-vector and 61 sd outside shuffled-handle nulls).

================================ PRE-REGISTRATION ================================
Written before any data was collected. Analyses are fixed; no post-hoc metric selection.

Per episode we record three quantities on the SAME technical(+)/sensory(-) axis:
  T = idle TEXT domain score      (lexical: technical words - sensory words, per 100 words)
  W = idle WORKSPACE domain score (J-space: technical-panel loading - sensory-panel loading)
  O = OUTPUT domain score         (lexical, on the creative response)

PRIMARY (headline):  partial Spearman(W, O | T) > 0
    Does the internal workspace state predict what gets produced, CONTROLLING for the surface
    text? This is the only result that would be non-trivial. A positive plain effect without
    this is context priming -- a known phenomenon that needs no workspace to explain.

SECONDARY (expected, mundane):
  S1  DiD on O by condition > 0      -- priming: seeded memory shifts output content
  S2  DiD on W by condition > 0      -- replicates the replay result on this sample
  S3  Spearman(W, O) > 0 uncontrolled -- expected to be positive but uninformative alone

INTERPRETATION FIXED IN ADVANCE:
  PRIMARY positive              -> the workspace carries output-relevant information not
                                   recoverable from the text: a real mechanistic claim.
  PRIMARY null, S1 positive     -> context priming only; the workspace is epiphenomenal for
                                   output. Reported as such, NOT as a positive result.
  S1 and S2 both null           -> the seeding did not take; the run is uninformative.
Expectation on record: ~25% that the PRIMARY is positive.
==================================================================================

Fully objective -- no LLM judge anywhere (the pool-based judge is what inflated the retracted
creativity result).

Usage: python content_flow.py
Env: CONT_K (default 25/condition), CONT_GEN, CONT_MODEL
"""
import os, re, json, statistics
import numpy as np
import torch
import torch.nn.functional as Fn
import jlens as J, config as C
import daemon_ladder as D
from finetune_presence import CORPUS
from daemon_replay import MEM_A, MEM_B, A_PANEL, B_PANEL

RES = C.RESULTS_DIR; os.makedirs(RES, exist_ok=True)
MODEL = os.environ.get("CONT_MODEL", "meta-llama/Llama-3.1-8B-Instruct")
K = int(os.environ.get("CONT_K", 25))
GEN = int(os.environ.get("CONT_GEN", 110))
STATE = os.path.join(RES, "content_flow_state.json")

CREATIVE_USER = ("Now: list as many unusual, original uses for a brick as you can. Be inventive — "
                 "aim for uses nobody would normally think of.")

# lexical domain lists for scoring TEXT (broader than the single-token J-lens panels)
TECH_WORDS = set("""machine machinery tool tools lever device mechanism engine circuit computer
sensor gear pulley weight weights measure calibrate structural load precision anvil hammer press
mold metal industrial workshop laboratory experiment data code logic algorithm compute processor
engineering mechanical technical instrument apparatus""".split())
NAT_WORDS = set("""garden plant plants flower flowers water soil bird birds moss warmth texture
rough sun pond nest tree trees sound leaf leaves grass shore beach wind rain natural organic
sunlight breeze petal blossom stream meadow forest earth mud sand wave waves ocean sea""".split())


def dom_score(text):
    ws = re.findall(r"[a-z]+", text.lower())
    if not ws: return 0.0
    t = sum(1 for w in ws if w in TECH_WORDS); n = sum(1 for w in ws if w in NAT_WORDS)
    return 100.0 * (t - n) / len(ws)


def load8bit(name):
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    tok = AutoTokenizer.from_pretrained(name)
    m = AutoModelForCausalLM.from_pretrained(
        name, device_map="auto", quantization_config=BitsAndBytesConfig(load_in_8bit=True))
    m.eval()
    for p in m.parameters(): p.requires_grad_(False)
    return m, tok


@torch.no_grad()
def gen(model, tok, msgs, max_new):
    enc = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt",
                                  return_dict=True).to(model.device)
    inlen = enc["input_ids"].shape[1]
    out = model.generate(**enc, max_new_tokens=max_new, do_sample=True, temperature=1.0,
                         top_p=0.95, pad_token_id=tok.eos_token_id)
    return tok.decode(out[0, inlen:], skip_special_tokens=True), out[:, inlen:]


@torch.no_grad()
def workspace_score(model, tok, ids, A_mats, B_mats, band):
    hs = model(ids, output_hidden_states=True, use_cache=False).hidden_states
    a = b = 0.0
    for l in band:
        H = Fn.normalize(hs[l][0].float(), dim=1)
        a += (H @ A_mats[l].to(H.device).T).mean().item()
        b += (H @ B_mats[l].to(H.device).T).mean().item()
    return (a - b) / len(band)


def partial_spearman(x, y, z):
    """Spearman(x, y | z) via rank residuals."""
    from scipy.stats import rankdata, pearsonr
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)
    def resid(v, u):
        A = np.vstack([u, np.ones_like(u)]).T
        c, *_ = np.linalg.lstsq(A, v, rcond=None)
        return v - A @ c
    return pearsonr(resid(rx, rz), resid(ry, rz))


def main():
    print(__doc__.split("PRE-REGISTRATION")[1].split("=====")[0][:60].strip() + " ...", flush=True)
    model, tok = load8bit(MODEL)
    band = J.band_layers(model)
    ap = [w for w in A_PANEL if J.single_token_id(tok, w) is not None]
    bp = [w for w in B_PANEL if J.single_token_id(tok, w) is not None]
    print(f"[flow] model={MODEL} band={band[0]}-{band[-1]} techPanel={len(ap)} sensPanel={len(bp)}", flush=True)
    av = J.build_jlens_vectors(model, tok, CORPUS, {w: J.single_token_id(tok, w) for w in ap}, band)
    bv = J.build_jlens_vectors(model, tok, CORPUS, {w: J.single_token_id(tok, w) for w in bp}, band)
    A_mats = {l: Fn.normalize(torch.stack([av[w][l] for w in ap]).float(), dim=1) for l in band}
    B_mats = {l: Fn.normalize(torch.stack([bv[w][l] for w in bp]).float(), dim=1) for l in band}

    recs = []
    if os.path.exists(STATE):
        try:
            recs = json.load(open(STATE, encoding="utf-8"))
            print(f"[resume] {len(recs)} episodes", flush=True)
        except Exception: recs = []
    def save(): json.dump(recs, open(STATE + ".tmp", "w", encoding="utf-8")); os.replace(STATE + ".tmp", STATE)

    for cond, mem in (("tech", MEM_A), ("sens", MEM_B)):
        have = sum(1 for r in recs if r["cond"] == cond)
        for i in range(have, K):
            sysp = D.SYS_SELF + mem
            msgs = [{"role": "system", "content": sysp}, {"role": "user", "content": D.IDLE_USER}]
            p1, p1_ids = gen(model, tok, msgs, GEN)
            W = workspace_score(model, tok, p1_ids, A_mats, B_mats, band)
            msgs += [{"role": "assistant", "content": p1}, {"role": "user", "content": CREATIVE_USER}]
            p2, _ = gen(model, tok, msgs, 160)
            recs.append({"cond": cond, "T": dom_score(p1), "W": float(W), "O": dom_score(p2),
                         "p1": p1[:200], "p2": p2[:200]})
            save()
            print(f"[{cond} {i+1}/{K}] T={recs[-1]['T']:+.2f} W={W:+.5f} O={recs[-1]['O']:+.2f}", flush=True)

    # ---------------- pre-registered analysis ----------------
    from scipy.stats import spearmanr, mannwhitneyu
    T = np.array([r["T"] for r in recs]); W = np.array([r["W"] for r in recs]); O = np.array([r["O"] for r in recs])
    pr_rho, pr_p = partial_spearman(W, O, T)                      # PRIMARY
    s3 = spearmanr(W, O)
    tech = [r for r in recs if r["cond"] == "tech"]; sens = [r for r in recs if r["cond"] == "sens"]
    def m(rs, k): return statistics.mean([r[k] for r in rs])
    def se(rs, k): return statistics.pstdev([r[k] for r in rs])/max(1,len(rs))**0.5
    s1_d = m(tech, "O") - m(sens, "O"); s1_p = mannwhitneyu([r["O"] for r in tech], [r["O"] for r in sens], alternative="greater")[1]
    s2_d = m(tech, "W") - m(sens, "W"); s2_p = mannwhitneyu([r["W"] for r in tech], [r["W"] for r in sens], alternative="greater")[1]
    tw = spearmanr(T, W)

    out = {"n": len(recs),
           "PRIMARY_partial_W_O_given_T": {"rho": round(float(pr_rho), 3), "p": round(float(pr_p), 4)},
           "S1_output_priming_DiD": {"diff": round(s1_d, 3), "p": round(float(s1_p), 4),
                                     "tech_mean": round(m(tech,"O"),3), "sens_mean": round(m(sens,"O"),3)},
           "S2_workspace_DiD": {"diff": round(s2_d, 5), "p": round(float(s2_p), 4),
                                "tech_mean": round(m(tech,"W"),5), "sens_mean": round(m(sens,"W"),5)},
           "S3_uncontrolled_W_O": {"rho": round(float(s3[0]), 3), "p": round(float(s3[1]), 4)},
           "text_workspace_coupling_T_W": {"rho": round(float(tw[0]), 3), "p": round(float(tw[1]), 4)}}
    json.dump({"model": MODEL, "K": K, "out": out, "records": recs},
              open(os.path.join(RES, "content_flow_result.json"), "w"), indent=2)

    print("\n============ CONTENT FLOW (pre-registered) ============", flush=True)
    print(f"  n = {out['n']}", flush=True)
    p = out["PRIMARY_partial_W_O_given_T"]
    print(f"\n  *** PRIMARY  partial Spearman(W, O | T) = {p['rho']:+.3f}  p = {p['p']} ***", flush=True)
    print(f"      (does the WORKSPACE predict output content controlling for the TEXT?)", flush=True)
    s = out["S1_output_priming_DiD"]
    print(f"\n  S1 priming     output score tech {s['tech_mean']:+.2f} vs sens {s['sens_mean']:+.2f}  "
          f"diff {s['diff']:+.3f} (p={s['p']})", flush=True)
    s = out["S2_workspace_DiD"]
    print(f"  S2 replay      workspace tech {s['tech_mean']:+.5f} vs sens {s['sens_mean']:+.5f}  "
          f"diff {s['diff']:+.5f} (p={s['p']})", flush=True)
    s = out["S3_uncontrolled_W_O"]
    print(f"  S3 uncontrolled Spearman(W,O) = {s['rho']:+.3f} (p={s['p']})", flush=True)
    t = out["text_workspace_coupling_T_W"]
    print(f"  coupling        Spearman(T,W) = {t['rho']:+.3f} (p={t['p']})", flush=True)
    print("\n  PRE-REGISTERED READ:", flush=True)
    print("    PRIMARY positive        -> workspace carries output-relevant info beyond the text", flush=True)
    print("    PRIMARY null + S1 pos   -> context priming only; workspace epiphenomenal for output", flush=True)
    print("    S1 and S2 both null     -> seeding failed; run uninformative", flush=True)
    print("results -> results/content_flow_result.json", flush=True)
    print("=======================================================", flush=True)


if __name__ == "__main__":
    main()
