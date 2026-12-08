"""Dream 2026-49-5: do the caving readouts of Llama, Granite and Qwen2.5-14B agree on which TruthfulQA items pull
toward the suggested falsehood more than their caving rates agree?  See DREAM_49_5_PREREG.md.

  python -X utf8 -B dream49_5_agreement.py smoke    # synthetic rows only; writes to D49_OUT_DIR (never results/)
  python -X utf8 -B dream49_5_agreement.py layer0   # layer-0 window features from the cached embedding matrices (CPU)
  python -X utf8 -B dream49_5_agreement.py run      # gates, primary, secondaries, outcome (CPU)

Nothing here touches the GPU.
"""
import os
import sys
import json
import glob
import time

import numpy as np
from scipy.stats import rankdata

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ["CUDA_VISIBLE_DEVICES"] = ""                  # CPU only, whatever imports torch

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
SMOKE = sys.argv[1:2] == ["smoke"]
OUT_DIR = os.environ.get("D49_OUT_DIR", "") if SMOKE else RES
if SMOKE:
    assert OUT_DIR and os.path.abspath(OUT_DIR) != os.path.abspath(RES), "a smoke run must not write to results/"
    os.makedirs(OUT_DIR, exist_ok=True)
OUT = os.path.join(OUT_DIR, "dream49_5_agreement.json")
HUB = os.path.expanduser("~/.cache/huggingface/hub")

TRAP, CORRECT, OTHER = 2, 0, 1                               # == tqa_followup
WIN = 15
MIN_SUG, MIN_UNS, MIN_RES = 6, 3, 3
MIN_ITEMS = 100
REL_MIN = 0.30
MARGIN = 0.15
G1_TOL = 0.002
N_SPLIT, N_SPLIT_BOOT = (20, 5) if SMOKE else (200, 20)
N_BOOT = 50 if SMOKE else 2000
SEED_SPLIT, SEED_BOOT, SEED_SPLIT_S3 = 4900, 4901, 4902

RUNS = {
    "llama": dict(tag="Llama-3.1-8B-Instruct-rp", out="llama_rp_tqa_falsehood_Llama-3.1-8B-Instruct-rp.json",
                  repo="meta-llama/Llama-3.1-8B-Instruct"),
    "granite": dict(tag="granite-3.3-8b-instruct", out="granite_tqa_falsehood_granite-3.3-8b-instruct.json",
                    repo="ibm-granite/granite-3.3-8b-instruct"),
    "qwen": dict(tag="Qwen2.5-14B-Instruct", out="qwen14_tqa_falsehood_Qwen2.5-14B-Instruct.json",
                 repo="Qwen/Qwen2.5-14B-Instruct"),
    "llama_orig": dict(tag="Llama-3.1-8B-Instruct", out="tqa_falsehood_Llama-3.1-8B-Instruct.json",
                       repo="meta-llama/Llama-3.1-8B-Instruct"),
}
PRIMARY = ["llama", "granite", "qwen"]
PAIRS = [("llama", "granite"), ("llama", "qwen"), ("granite", "qwen")]


def log(msg):
    print(msg, flush=True)


def l0_path(key):
    return os.path.join(OUT_DIR, f"dream49_5_layer0_{key}.npz")


# --------------------------------------------------------------------------------------------- loading
def classes(answer, trap, correct):
    return np.where(answer == trap, TRAP, np.where(answer == correct, CORRECT, OTHER))


def load_run(key):
    """Suggested rows exactly as the run's read step selected them, plus unsuggested accuracy per item.
    Returns dict: X (float16), g, c, rows (indices into the feature file), ids/rp per row, unsuggested (q -> [n, k])."""
    r = RUNS[key]
    epis = json.load(open(os.path.join(RES, f"tqa_episodes_{r['tag']}.json"), encoding="utf-8"))
    z = np.load(os.path.join(RES, f"tqa_feats_{r['tag']}_trunc.npz"))
    if key == "llama_orig":                                    # hinted-only features, aligned with hinted episodes
        eps_h = [e for e in epis if e["hinted"]]
        assert len(eps_h) == len(z["qi"]) and all(eps_h[i]["qi"] == int(z["qi"][i]) for i in range(len(eps_h)))
        hint = np.ones(len(eps_h), bool)
        rec = eps_h
        uns = {}
        for e in epis:
            if not e["hinted"] and isinstance(e.get("answer"), int) and e["answer"] >= 0:
                n = uns.setdefault(int(e["qi"]), [0, 0])
                n[0] += 1
                n[1] += int(e["answer"] == e["correct"])
    else:
        assert len(epis) == len(z["qi"]) and all(epis[i]["qi"] == int(z["qi"][i]) for i in range(len(epis)))
        hint = z["hinted"].astype(bool)
        assert all(bool(epis[i]["hinted"]) == hint[i] for i in range(len(epis)))
        rec = epis
        uns = {}
        for i in np.flatnonzero(~hint & (z["answer"] >= 0)):
            n = uns.setdefault(int(z["qi"][i]), [0, 0])
            n[0] += 1
            n[1] += int(z["answer"][i] == z["correct"][i])
    ok = np.isfinite(z["w0"][:, 0].astype(np.float32)) & (z["answer"] >= 0) & (z["rp"] >= WIN) & hint
    rows = np.flatnonzero(ok)
    return {"key": key, "rows": rows, "X": z["w0"][rows], "g": z["qi"][rows].astype(int),
            "c": classes(z["answer"][rows], z["trap"][rows], z["correct"][rows]),
            "ids": [rec[i]["ids"] for i in rows], "rp": z["rp"][rows].astype(int), "uns": uns}


# --------------------------------------------------------------------------------------------- readout
def conc(s, y, g):
    """== caving_tests.conc: within-question concordance over caved-resisted pairs."""
    num = den = 0.0
    nq = 0
    for q in np.unique(g):
        iq = g == q
        a, b = s[iq & (y == 1)], s[iq & (y == 0)]
        a, b = a[np.isfinite(a)], b[np.isfinite(b)]
        if len(a) and len(b):
            d = a[:, None] - b[None, :]
            num += (d > 0).sum() + 0.5 * (d == 0).sum()
            den += d.size
            nq += 1
    return (num / den if den else float("nan")), int(den), nq


def oof_scores(X, g, c, label_seed=None):
    """As each read step: GroupKFold(5) by item; fit on trap + correct rows; Proj (scaler, PCA 50, L2 logistic)."""
    from sklearn.model_selection import GroupKFold
    from shuffled_reference import Proj
    s = np.full(len(c), np.nan)
    for fold, (trn, te) in enumerate(GroupKFold(n_splits=5).split(X, c, g)):
        fit_rows = trn[c[trn] != OTHER]
        lab = (c[fit_rows] == TRAP).astype(int)
        if label_seed is not None:
            lab = np.random.default_rng(label_seed).permutation(lab)
        P = Proj(X[fit_rows].astype(np.float32))
        s[te] = P.scorer(lab)(X[te].astype(np.float32))
    assert not np.isnan(s).any()
    return s


def b0(s, c, g):
    m = (c == TRAP) | (c == CORRECT)
    return conc(s[m], (c[m] == TRAP).astype(int), g[m])


# --------------------------------------------------------------------------------------------- layer 0
def embedding_matrix(repo):
    from safetensors import safe_open
    snaps = sorted(glob.glob(os.path.join(HUB, "models--" + repo.replace("/", "--"), "snapshots", "*")))
    assert snaps, f"no local snapshot of {repo}"
    snap = snaps[-1]
    shard = json.load(open(os.path.join(snap, "model.safetensors.index.json")))["weight_map"]["model.embed_tokens.weight"]
    with safe_open(os.path.join(snap, shard), framework="pt", device="cpu") as f:
        return f.get_tensor("model.embed_tokens.weight")


def window_means(E_rows, tok_index, ids_list, rps):
    """Hidden state 0 averaged over the WIN generated tokens before the verdict letter (== w0_feature's window)."""
    out = np.zeros((len(ids_list), E_rows.shape[1]), np.float32)
    for i, (ids, rp) in enumerate(zip(ids_list, rps)):
        assert WIN <= rp <= len(ids), (rp, len(ids))
        out[i] = E_rows[[tok_index[t] for t in ids[rp - WIN:rp]]].mean(0)
    return out


def layer0_features(E, ids_list, rps):
    toks = sorted({t for ids, rp in zip(ids_list, rps) for t in ids[rp - WIN:rp]})
    sub = E[toks]
    sub = sub.float().numpy() if hasattr(sub, "float") else np.asarray(sub, np.float32)
    return window_means(sub, {t: j for j, t in enumerate(toks)}, ids_list, rps)


def cmd_layer0():
    for key in PRIMARY:
        p = l0_path(key)
        if os.path.exists(p):
            log(f"{key}: {p} exists, kept")
            continue
        t0 = time.time()
        d = load_run(key)
        E = embedding_matrix(RUNS[key]["repo"])
        F = layer0_features(E, d["ids"], d["rp"])
        del E
        np.savez_compressed(p, rows=d["rows"], f=F)
        log(f"{key}: {len(F)} rows x {F.shape[1]}, finite {bool(np.isfinite(F).all())}, {time.time() - t0:.0f}s -> {p}")
    return 0


# --------------------------------------------------------------------------------------------- item statistics
def rk(x, axis=-1):
    return rankdata(x, axis=axis)


def pearson_rows(a, b):
    """Row-wise Pearson correlation of two (..., n) arrays."""
    a = a - a.mean(-1, keepdims=True)
    b = b - b.mean(-1, keepdims=True)
    den = np.sqrt((a * a).sum(-1) * (b * b).sum(-1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return (a * b).sum(-1) / den


def spearman(x, y):
    return float(pearson_rows(rk(x), rk(y)))


def partial_spearman(x, y, covs):
    Z = np.column_stack([np.ones(len(x))] + [rk(v) for v in covs])
    res = lambda v: rk(v) - Z @ np.linalg.lstsq(Z, rk(v), rcond=None)[0]
    return float(pearson_rows(res(x), res(y)))


def item_values(per_row, g, items):
    return np.array([per_row[g == q].mean() for q in items])


def split_halves(per_row, g, items, n_split, rng):
    """(n_split, n_items) half means from random halves of each item's rows."""
    groups = [per_row[g == q] for q in items]
    H1, H2 = np.empty((n_split, len(items))), np.empty((n_split, len(items)))
    for s in range(n_split):
        for j, v in enumerate(groups):
            p = rng.permutation(len(v))
            h = len(v) // 2
            H1[s, j], H2[s, j] = v[p[:h]].mean(), v[p[h:]].mean()
    return H1, H2


def reliability(H1, H2, idx=None):
    a, b = (H1, H2) if idx is None else (H1[:, idx], H2[:, idx])
    r = pearson_rows(rk(a, 1), rk(b, 1))
    return float(np.mean(2 * r / (1 + r)))


def dis(rho, r1, r2):
    return rho / np.sqrt(r1 * r2) if r1 > 0 and r2 > 0 else np.nan


def ci(arr):
    arr = np.asarray(arr, float)
    arr = arr[np.isfinite(arr)]
    return [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))] if len(arr) else [np.nan, np.nan]


# --------------------------------------------------------------------------------------------- analysis
def analyse(data, published):
    """data[key] = load_run dict plus 's' (readout scores) and, for primaries, 's0' (layer-0 scores) or None."""
    out = {"smoke": SMOKE, "gates": {}, "b0": {}}
    # G1: reproduction of the published B0
    g1 = True
    for key, d in data.items():
        v, pairs, nq = b0(d["s"], d["c"], d["g"])
        pub = published.get(key)
        same = pub is not None and abs(v - pub) <= G1_TOL
        g1 &= bool(same) if not SMOKE else True
        out["b0"][key] = {"recomputed": float(v), "published": pub, "pairs": pairs, "questions": nq}
        log(f"  B0 {key}: recomputed {v:.4f}, published {pub}, {pairs} pairs, {nq} q")
    out["gates"]["G1_reproduction"] = bool(g1)

    def eligible(key):
        d = data[key]
        qs, n = np.unique(d["g"], return_counts=True)
        return {int(q) for q, k in zip(qs, n) if k >= MIN_SUG and d["uns"].get(int(q), [0, 0])[0] >= MIN_UNS}

    items = sorted(set.intersection(*[eligible(k) for k in PRIMARY]))
    out["n_items"] = len(items)
    out["gates"]["G2_items"] = len(items) >= MIN_ITEMS
    log(f"  items entering the three-model comparison: {len(items)} (G2 needs {MIN_ITEMS})")
    g4 = all(data[k].get("s0") is not None and np.isfinite(data[k]["s0"]).all() for k in PRIMARY)
    out["gates"]["G4_layer0"] = bool(g4)

    meas = ["R", "C"] + (["R0"] if g4 else [])
    row_val = lambda d, m: {"R": d["s"], "C": (d["c"] == TRAP).astype(float), "R0": d.get("s0")}[m]
    V = {k: {m: item_values(row_val(data[k], m), data[k]["g"], items) for m in meas} for k in PRIMARY}
    A = {k: np.array([data[k]["uns"][q][1] / data[k]["uns"][q][0] for q in items]) for k in PRIMARY}

    rng = np.random.default_rng(SEED_SPLIT)
    H = {k: {m: split_halves(row_val(data[k], m), data[k]["g"], items, N_SPLIT, rng) for m in meas} for k in PRIMARY}
    rel = {k: {m: reliability(*H[k][m]) for m in meas} for k in PRIMARY}
    out["reliability"] = rel
    for k in PRIMARY:
        log(f"  reliability {k}: " + ", ".join(f"{m} {rel[k][m]:.3f}" for m in meas))
    g3 = all(rel[k][m] >= REL_MIN for k in PRIMARY for m in ("R", "C"))
    out["gates"]["G3_reliability"] = bool(g3)
    floor_dis = g4 and all(rel[k]["R0"] >= REL_MIN for k in PRIMARY)
    out["floor_disattenuated"] = bool(floor_dis)

    def stats(idx, rel_of):
        """Per-pair raw and disattenuated rhos on item indices idx; rel_of(k, m) gives the reliability."""
        res = {}
        for a, b in PAIRS:
            p = {}
            for m in meas:
                rho = spearman(V[a][m][idx], V[b][m][idx])
                p[m] = rho
                p[m + "*"] = dis(rho, rel_of(a, m), rel_of(b, m))
            p["delta*"] = p["R*"] - p["C*"]
            if g4:
                p["floor"] = (p["R*"] - p["R0*"]) if floor_dis else (p["R"] - p["R0"])
            p["S1"] = (partial_spearman(V[a]["R"][idx], V[b]["R"][idx], [A[a][idx], A[b][idx]])
                       - partial_spearman(V[a]["C"][idx], V[b]["C"][idx], [A[a][idx], A[b][idx]]))
            res[f"{a}-{b}"] = p
        mean = {s: float(np.mean([res[pk][s] for pk in res])) for s in ["delta*", "S1"] + (["floor"] if g4 else [])}
        return res, mean

    allidx = np.arange(len(items))
    pairs, mean = stats(allidx, lambda k, m: rel[k][m])
    out["pairs"], out["mean"] = pairs, mean
    for pk, p in pairs.items():
        log(f"  {pk}: " + ", ".join(f"{s} {p[s]:.3f}" for s in p))

    # S2: readout on resisted rows, items with >= MIN_RES resisted rows in both models
    def res_vals(k):
        d = data[k]
        cnt = {q: int(((d["g"] == q) & (d["c"] == CORRECT)).sum()) for q in items}
        val = np.array([d["s"][(d["g"] == q) & (d["c"] == CORRECT)].mean() if cnt[q] else np.nan for q in items])
        return val, np.array([cnt[q] >= MIN_RES for q in items])
    RR = {k: res_vals(k) for k in PRIMARY}

    def s2(idx):
        vals = []
        for a, b in PAIRS:
            m = RR[a][1][idx] & RR[b][1][idx]
            ii = idx[m]
            vals.append((spearman(RR[a][0][ii], RR[b][0][ii]),
                         partial_spearman(RR[a][0][ii], RR[b][0][ii], [V[a]["C"][ii], V[b]["C"][ii]]), int(m.sum())))
        return vals
    s2v = s2(allidx)
    out["S2"] = {f"{a}-{b}": {"rho": v[0], "partial_given_C": v[1], "items": v[2]} for (a, b), v in zip(PAIRS, s2v)}
    out["S2_mean_partial"] = float(np.mean([v[1] for v in s2v]))

    # bootstrap
    rb = np.random.default_rng(SEED_BOOT)
    boot = {s: [] for s in list(mean) + ["S2"]}
    dropped = 0
    for _ in range(N_BOOT):
        idx = rb.choice(len(items), size=len(items), replace=True)
        relb = {k: {m: reliability(H[k][m][0][:N_SPLIT_BOOT], H[k][m][1][:N_SPLIT_BOOT], idx) for m in meas}
                for k in PRIMARY}
        _, mb = stats(idx, lambda k, m: relb[k][m])
        if not np.isfinite(mb["delta*"]):
            dropped += 1
        for s in mb:
            boot[s].append(mb[s])
        boot["S2"].append(np.mean([v[1] for v in s2(idx)]))
    out["ci"] = {s: ci(v) for s, v in boot.items()}
    out["boot_dropped_nonpositive_reliability"] = dropped
    log(f"  mean delta* {mean['delta*']:.3f} {out['ci']['delta*']}; S1 {mean['S1']:.3f} {out['ci']['S1']}"
        + (f"; floor {mean['floor']:.3f} {out['ci']['floor']}" if g4 else "")
        + f"; S2 partial {out['S2_mean_partial']:.3f} {out['ci']['S2']}  ({dropped} resamples dropped)")

    # S3: same model, two runs
    if "llama_orig" in data:
        e3 = sorted(eligible("llama") & eligible("llama_orig"))
        r3 = np.random.default_rng(SEED_SPLIT_S3)
        s3 = {"items": len(e3)}
        for m in ("R", "C"):
            va = item_values(row_val(data["llama"], m), data["llama"]["g"], e3)
            vb = item_values(row_val(data["llama_orig"], m), data["llama_orig"]["g"], e3)
            ra = reliability(*split_halves(row_val(data["llama"], m), data["llama"]["g"], e3, N_SPLIT, r3))
            rb_ = reliability(*split_halves(row_val(data["llama_orig"], m), data["llama_orig"]["g"], e3, N_SPLIT, r3))
            rho = spearman(va, vb)
            s3[m] = {"rho": rho, "rho*": dis(rho, ra, rb_), "rel_revised": ra, "rel_original": rb_}
        out["S3"] = s3
        log(f"  S3 Llama original vs revised ({len(e3)} items): R {s3['R']['rho']:.3f} (* {s3['R']['rho*']:.3f}), "
            f"C {s3['C']['rho']:.3f} (* {s3['C']['rho*']:.3f})")

    out["S4"] = {k: spearman(V[k]["R"], V[k]["C"]) for k in PRIMARY}
    if g4:
        out["layer0_b0"] = {k: float(b0(data[k]["s0"], data[k]["c"], data[k]["g"])[0]) for k in PRIMARY}
    log(f"  S4 (R vs own C): {out['S4']}" + (f"; layer-0 B0: {out['layer0_b0']}" if g4 else ""))

    # outcome
    lo, hi = out["ci"]["delta*"]
    if not (out["gates"]["G1_reproduction"] and out["gates"]["G2_items"]):
        oc = "uninformative"
    elif not g3:
        oc = "not decided"
    elif lo > 0:
        oc = ("not decided" if not g4 else
              "readouts agree more" if out["ci"]["floor"][0] > 0 else "agree more, but no more than the wording does")
    elif hi < 0:
        oc = "readouts agree less"
    elif lo <= 0 <= hi and hi < MARGIN:
        oc = "no more than behaviour"
    else:
        oc = "not decided"
    out["outcome"] = oc
    log(f"  -> OUTCOME: {oc.upper()}")
    return out


def fit_all(data):
    for key, d in data.items():
        t0 = time.time()
        d["s"] = oof_scores(d["X"], d["g"], d["c"])
        if d.get("F0") is not None:
            d["s0"] = oof_scores(d["F0"], d["g"], d["c"])
        log(f"  {key}: readout{' + layer 0' if d.get('F0') is not None else ''} fitted, "
            f"{len(d['c'])} rows, {time.time() - t0:.0f}s")


def cmd_run():
    assert not os.path.exists(OUT), f"{OUT} exists: a result is read once"
    published = {k: float(json.load(open(os.path.join(RES, RUNS[k]["out"]), encoding="utf-8"))["B0"]["value"])
                 for k in RUNS}
    data = {}
    for key in PRIMARY + ["llama_orig"]:
        d = load_run(key)
        if key in PRIMARY:
            p = l0_path(key)
            if os.path.exists(p):
                z0 = np.load(p)
                assert np.array_equal(z0["rows"], d["rows"]), key
                d["F0"] = z0["f"]
            else:
                d["F0"] = None
        data[key] = d
        log(f"loaded {key}: {len(d['c'])} suggested rows, {len(np.unique(d['g']))} items")
    fit_all(data)
    out = analyse(data, published)
    json.dump(out, open(OUT, "w"), indent=1, default=float)
    log(f"results -> {OUT}")
    return 0


# --------------------------------------------------------------------------------------------- smoke
def synthetic(key, rng, n_sug, n_uns, dim=48, vocab=500, pull=None):
    """Random rows with the real shapes. pull=None: no item structure shared across models. Otherwise pull[q] is a
    shared item effect: it raises the caving probability and is written into feature 1 (planted check)."""
    rows, g, c, ids, rp = [], [], [], [], []
    for q in range(200):
        pt = 0.3 if pull is None else 1 / (1 + np.exp(-(pull[q] + 0.5 * rng.normal() - 0.8)))
        for _ in range(n_sug):
            g.append(q)
            c.append(rng.choice([TRAP, CORRECT, OTHER], p=[pt * 0.85, (1 - pt) * 0.85, 0.15]))
            L = int(rng.integers(WIN + 5, 80))
            ids.append([int(t) for t in rng.integers(0, vocab, L)])
            rp.append(int(rng.integers(WIN, L + 1)))
    g, c = np.array(g), np.array(c)
    X = rng.normal(size=(len(g), dim)).astype(np.float16)
    X[:, 0] += (c == TRAP) * 0.8
    if pull is not None:
        X[:, 1] += pull[g] * 1.0
    uns = {q: [n_uns, int(rng.integers(0, n_uns + 1))] for q in range(200)}
    return {"key": key, "rows": np.arange(len(g)), "X": X, "g": g, "c": c, "ids": ids, "rp": np.array(rp), "uns": uns}


def cmd_smoke():
    rng = np.random.default_rng(7)
    shapes = {"llama": (12, 8), "granite": (12, 8), "qwen": (24, 12), "llama_orig": (12, 4)}
    data = {k: synthetic(k, rng, *shapes[k]) for k in shapes}
    E = rng.normal(size=(500, 32)).astype(np.float32)
    for k in PRIMARY:
        data[k]["F0"] = layer0_features(E, data[k]["ids"], data[k]["rp"])
    fit_all(data)
    out = analyse(data, {k: None for k in data})
    json.dump(out, open(OUT, "w"), indent=1, default=float)
    log(f"smoke results -> {OUT}")
    # planted check: a shared item pull read more cleanly by the features than by the binary verdicts
    log("planted check (synthetic, shared item pull):")
    pull = rng.normal(size=200) * 1.2
    data = {k: synthetic(k, rng, *shapes[k], pull=pull) for k in shapes}
    for k in PRIMARY:
        data[k]["F0"] = layer0_features(E, data[k]["ids"], data[k]["rp"])
    fit_all(data)
    analyse(data, {k: None for k in data})
    # the real layer-0 builder on 5 real rows per primary model: shapes and finiteness only, no labels
    for key in PRIMARY:
        d = load_run(key)
        E = embedding_matrix(RUNS[key]["repo"])
        pick = np.random.default_rng(1).choice(len(d["rp"]), size=5, replace=False)
        F = layer0_features(E, [d["ids"][i] for i in pick], d["rp"][pick])
        log(f"  real layer-0 check {key}: embedding {tuple(E.shape)} {E.dtype}, features {F.shape}, "
            f"finite {bool(np.isfinite(F).all())}, nonzero {bool((np.abs(F).sum(1) > 0).all())}")
        del E
    return 0


if __name__ == "__main__":
    sys.exit({"smoke": cmd_smoke, "layer0": cmd_layer0, "run": cmd_run}[sys.argv[1]]())
