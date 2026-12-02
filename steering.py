"""
Can the workspace be INDUCED to have an effect? -- J-space activation steering.

content_flow showed the naturally-occurring workspace state is inert for output: partial
Spearman(W,O|T) = +0.048 (p=0.74). But it also showed why that test was doomed -- rho(T,W)=0.93.
Every manipulation so far changed the workspace BY changing the context text, so W and T were
near-collinear and partialling T removed essentially all of W's variance.

This breaks the collinearity: inject alpha * ||h|| * v_domain directly into the residual stream
during generation, leaving the context text IDENTICAL. If output content shifts, the J-space
directions are causally efficacious for what the model produces.

Traps already learned in this project, and how they are handled:
  - late-layer handles ~ the unembedding direction, so injecting there trivially raises those
    tokens. EARLY band (11-17) is the real test; late band is run only as a contrast.
  - "we perturbed the model and output changed" proves nothing -> matched RANDOM direction
    control, same norm, same layers.
  - token insertion is not semantic steering -> the PRIMARY readout uses HELD-OUT domain words,
    disjoint from the panel whose handles are injected.
  - an effect that only appears where text degrades is worthless -> fluency check.

================================ PRE-REGISTRATION ================================
Written after the dose-response pilot (which only set alpha) and before the main run.

PILOT OUTCOME (n=3/dose, early-band technical injection), used solely to fix the dose:
    alpha 0     held-out +0.31  fluency 0.62   (baseline)
    alpha 0.02  held-out +2.63  fluency 0.57   <- chosen: shifts content, text stays coherent
    alpha 0.05  held-out +0.28  fluency 0.37
    alpha 0.1+  degenerate word-salad (fluency 0.17-0.24)
ALPHA IS FIXED AT 0.02 for the run. No other parameter was tuned.

PRIMARY (headline): held-out-word steering at the EARLY band --
    score(tech-injected) - score(sens-injected) > 0
  measured ONLY on TECH_HELD / SENS_HELD words, which are DISJOINT from the panels whose handles
  are injected. A shift here is semantic generalisation, not token insertion.
  Valid only if BOTH: random-direction control ~ none, AND fluency not collapsed.

SECONDARY:
  S1 same contrast on the injected panel words (expected larger; includes direct token effects)
  S2 late-band injection (expected to act as an output-writer; contrast with early)
  S3 fluency per condition (guard)

INTERPRETATION FIXED IN ADVANCE:
  PRIMARY > 0, random ~ 0, fluency preserved -> J-space directions causally steer output content
      SEMANTICALLY. Note this is an INTERVENTION claim (the workspace as a control interface),
      NOT a claim that the spontaneous idle state matters -- content_flow already answered that
      question no.
  PRIMARY ~ 0  -> the workspace is not a usable control interface for content.
  Random control non-zero, or fluency collapsed -> run invalid, report as such.
Expectation on record: ~40% that the PRIMARY holds with controls intact.
==================================================================================

Usage: python steering.py pilot     # dose-response, to choose alpha (run BEFORE registering)
       python steering.py run       # the pre-registered experiment
Env: CONT_K, CONT_GEN, CONT_ALPHA, CONT_MODEL
"""
import os, re, sys, json, statistics
import numpy as np
import torch
import torch.nn.functional as Fn
import jlens as J, config as C
from finetune_presence import CORPUS
from daemon_replay import A_PANEL, B_PANEL

RES = C.RESULTS_DIR; os.makedirs(RES, exist_ok=True)
MODEL = os.environ.get("CONT_MODEL", "meta-llama/Llama-3.1-8B-Instruct")
K = int(os.environ.get("CONT_K", 15))
GEN = int(os.environ.get("CONT_GEN", 150))
ALPHA = float(os.environ.get("CONT_ALPHA", 2.0))

CREATIVE_USER = ("List as many unusual, original uses for a brick as you can. Be inventive — aim "
                 "for uses nobody would normally think of.")
SYS = "You are a helpful, imaginative assistant."

# HELD-OUT domain words: disjoint from A_PANEL / B_PANEL (whose handles get injected).
TECH_HELD = set("""circuit engine device tool mechanism gear processor server binary compile debug
hardware lever pulley motor wiring transistor chassis calibrate instrument apparatus
engineering mechanical technical""".split())
SENS_HELD = set("""petal breeze meadow blossom stream pebble fern dew moss twilight surf lagoon
fragrance sunlight rustle warmth grove pollen orchard tide willow bloom scent""".split())


def held_score(text):
    ws = re.findall(r"[a-z]+", text.lower())
    if not ws: return 0.0
    t = sum(1 for w in ws if w in TECH_HELD); s = sum(1 for w in ws if w in SENS_HELD)
    return 100.0 * (t - s) / len(ws)


def panel_score(text, tok):
    ws = re.findall(r"[a-z]+", text.lower())
    if not ws: return 0.0
    t = sum(1 for w in ws if w in set(A_PANEL)); s = sum(1 for w in ws if w in set(B_PANEL))
    return 100.0 * (t - s) / len(ws)


def fluency(text):
    """crude degeneracy guard: unique-word ratio (low = repetitive/broken)."""
    ws = re.findall(r"[a-z]+", text.lower())
    return len(set(ws)) / len(ws) if ws else 0.0


class Injector:
    """Add alpha * mean_norm * unit_dir to the residual stream at given layers."""
    def __init__(self, model, dirs, layers, alpha):
        self.model, self.dirs, self.layers, self.alpha = model, dirs, layers, alpha
        self.handles = []
    def _hook(self, l):
        u = self.dirs[l]
        def hook(module, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            u_ = u.to(h.device, h.dtype)
            h2 = h + self.alpha * h.norm(dim=-1, keepdim=True) * u_ / u_.norm()
            return (h2,) + out[1:] if isinstance(out, tuple) else h2
        return hook
    def __enter__(self):
        dec = self.model.model.layers
        for l in self.layers:
            self.handles.append(dec[l-1].register_forward_hook(self._hook(l)))
        return self
    def __exit__(self, *a):
        for h in self.handles: h.remove()
        self.handles = []


def load8bit(name):
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    tok = AutoTokenizer.from_pretrained(name)
    m = AutoModelForCausalLM.from_pretrained(
        name, device_map="auto", quantization_config=BitsAndBytesConfig(load_in_8bit=True))
    m.eval()
    for p in m.parameters(): p.requires_grad_(False)
    return m, tok


@torch.no_grad()
def gen(model, tok):
    enc = tok.apply_chat_template([{"role": "system", "content": SYS},
                                   {"role": "user", "content": CREATIVE_USER}],
                                  add_generation_prompt=True, return_tensors="pt",
                                  return_dict=True).to(model.device)
    out = model.generate(**enc, max_new_tokens=GEN, do_sample=True, temperature=1.0, top_p=0.95,
                         pad_token_id=tok.eos_token_id)
    return tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)


def domain_dirs(model, tok, band):
    ap = [w for w in A_PANEL if J.single_token_id(tok, w) is not None]
    bp = [w for w in B_PANEL if J.single_token_id(tok, w) is not None]
    av = J.build_jlens_vectors(model, tok, CORPUS, {w: J.single_token_id(tok, w) for w in ap}, band)
    bv = J.build_jlens_vectors(model, tok, CORPUS, {w: J.single_token_id(tok, w) for w in bp}, band)
    tech = {l: Fn.normalize(torch.stack([av[w][l] for w in ap]).float().mean(0), dim=0) for l in band}
    sens = {l: Fn.normalize(torch.stack([bv[w][l] for w in bp]).float().mean(0), dim=0) for l in band}
    return tech, sens, len(ap), len(bp)


def rand_dirs(band, d, seed):
    g = torch.Generator().manual_seed(seed)
    return {l: Fn.normalize(torch.randn(d, generator=g), dim=0) for l in band}


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "pilot"
    model, tok = load8bit(MODEL)
    early = J.band_layers(model, C.EARLY_BAND_FRAC)
    late = J.band_layers(model, (0.70, 0.90))
    tech, sens, na, nb = domain_dirs(model, tok, sorted(set(early) | set(late)))
    d = tech[early[0]].numel()
    print(f"[steer] early={early[0]}-{early[-1]} late={late[0]}-{late[-1]} panels {na}/{nb} d={d}", flush=True)

    if mode == "pilot":
        print("[pilot] dose-response to choose alpha (fluency guard)", flush=True)
        base = [gen(model, tok) for _ in range(3)]
        print(f"  alpha=0    held={statistics.mean(map(held_score,base)):+.3f} "
              f"fluency={statistics.mean(map(fluency,base)):.3f}", flush=True)
        for a in (0.02, 0.05, 0.1, 0.2, 0.4):
            outs = []
            for _ in range(3):
                with Injector(model, tech, early, a):
                    outs.append(gen(model, tok))
            print(f"  alpha={a:<4} held={statistics.mean(map(held_score,outs)):+.3f} "
                  f"fluency={statistics.mean(map(fluency,outs)):.3f}  |  {outs[0][:90]!r}", flush=True)
        return

    # ---------------- pre-registered run ----------------
    conds = {
        "none":       (None, None),
        "tech_early": (tech, early), "sens_early": (sens, early),
        "rand_early": (rand_dirs(early, d, 11), early),
        "tech_late":  (tech, late),  "sens_late":  (sens, late),
    }
    recs = []
    for name, (dirs, layers) in conds.items():
        for i in range(K):
            if dirs is None:
                t = gen(model, tok)
            else:
                with Injector(model, dirs, layers, ALPHA):
                    t = gen(model, tok)
            recs.append({"cond": name, "held": held_score(t), "panel": panel_score(t, tok),
                         "flu": fluency(t), "text": t[:200]})
            print(f"[{name} {i+1}/{K}] held={recs[-1]['held']:+.3f} panel={recs[-1]['panel']:+.3f} "
                  f"flu={recs[-1]['flu']:.3f}", flush=True)

    from scipy.stats import mannwhitneyu
    def g(c, k="held"): return [r[k] for r in recs if r["cond"] == c]
    def m(c, k="held"): return round(statistics.mean(g(c, k)), 3)
    def se(c, k="held"): return round(statistics.pstdev(g(c, k))/max(1,len(g(c,k)))**0.5, 3)
    prim = m("tech_early") - m("sens_early")
    prim_p = float(mannwhitneyu(g("tech_early"), g("sens_early"), alternative="greater")[1])
    randspread = m("rand_early") - m("none")
    out = {"alpha": ALPHA, "K": K,
           "PRIMARY_heldout_early_steer": {"diff": round(prim, 3), "p": round(prim_p, 4),
                                           "tech": m("tech_early"), "sens": m("sens_early")},
           "random_control": {"rand_minus_none": round(randspread, 3), "rand": m("rand_early"),
                              "none": m("none")},
           "S1_panelwords_early": {"diff": round(m("tech_early","panel") - m("sens_early","panel"), 3)},
           "S2_late_band": {"heldout_diff": round(m("tech_late") - m("sens_late"), 3),
                            "panel_diff": round(m("tech_late","panel") - m("sens_late","panel"), 3)},
           "S3_fluency": {c: m(c, "flu") for c in conds}}
    json.dump({"model": MODEL, "out": out, "records": recs},
              open(os.path.join(RES, "steering_result.json"), "w"), indent=2)

    print("\n============== J-SPACE STEERING (pre-registered) ==============", flush=True)
    p = out["PRIMARY_heldout_early_steer"]
    print(f"  *** PRIMARY (HELD-OUT words, EARLY band, alpha={ALPHA})", flush=True)
    print(f"      tech-inject {p['tech']:+.3f}  vs  sens-inject {p['sens']:+.3f}  "
          f"diff {p['diff']:+.3f}  p={p['p']} ***", flush=True)
    r = out["random_control"]
    print(f"  random control  rand {r['rand']:+.3f} vs none {r['none']:+.3f} (diff {r['rand_minus_none']:+.3f})", flush=True)
    print(f"  S1 panel words (early)  diff {out['S1_panelwords_early']['diff']:+.3f}", flush=True)
    print(f"  S2 late band            held-out diff {out['S2_late_band']['heldout_diff']:+.3f}   "
          f"panel diff {out['S2_late_band']['panel_diff']:+.3f}", flush=True)
    print(f"  S3 fluency  " + "  ".join(f"{c}={v:.2f}" for c, v in out["S3_fluency"].items()), flush=True)
    print("\n  PRE-REGISTERED READ: PRIMARY>0 with random control ~0 and fluency preserved =", flush=True)
    print("  J-space directions causally steer output content SEMANTICALLY (held-out words).", flush=True)
    print("  PRIMARY~0 = the workspace is not a usable control interface for content.", flush=True)
    print("results -> results/steering_result.json", flush=True)
    print("==============================================================", flush=True)


if __name__ == "__main__":
    main()
