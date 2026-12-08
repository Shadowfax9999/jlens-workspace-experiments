"""Figures for PAPER_WORKSPACE.md (ws_*) and PAPER_HINT_CONSISTENCY.md (hc_*).

Every plotted value is read from a result file under results/. The only computation done here is
(1) averaging the idle and task lead-lag profiles, (2) the chance curve of the monitor, (3) the OLS
line of the dose-response, asserted equal to the registered slope, and (4) descriptive per-arm
cluster-bootstrap intervals for the hand-off figure and Paper A's steering figure (the registered
intervals are for differences).

Paper A's figures (pa_*) are for PAPER_A.md. Every value they plot is asserted equal to the number
the paper prints.

Run from experiments/jlens-suppression:  python figures/make_figures.py [figure names...]
(no names: every figure)
"""
import os
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import PathPatch, Patch
from matplotlib.lines import Line2D
from matplotlib.path import Path

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")
DROP = {43, 47}  # the two questions dropped on wording grounds (WORKSPACE_DROP2_PREREG.md)

# Reference palette (dataviz skill), light mode. First three slots validate all-pairs on white.
BLUE, ORANGE, AQUA, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6"
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, BASE, NEUTRAL = "#e1e0d9", "#c3c2b7", "#f0efec"
FAMILY = {"Llama-3.1-8B": BLUE, "Qwen2.5-7B": ORANGE, "Mistral-7B": AQUA}

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"],
    "font.size": 8.5,
    "axes.edgecolor": BASE, "axes.linewidth": 0.8,
    "axes.labelcolor": INK2, "axes.titlesize": 9.5, "axes.titlecolor": INK,
    "axes.titlelocation": "left", "axes.titleweight": "semibold",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True,
    "xtick.color": BASE, "ytick.color": BASE, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "legend.frameon": False, "legend.fontsize": 8, "legend.labelcolor": INK2,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "lines.linewidth": 1.6, "lines.markersize": 5.5,
})


def load(name):
    with open(os.path.join(RES, name), encoding="utf-8") as f:
        return json.load(f)


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(HERE, f"{name}.{ext}"), dpi=220, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def panel(ax, letter):
    ax.text(-0.13, 1.06, letter, transform=ax.transAxes, fontsize=11, fontweight="bold",
            color=INK, va="bottom")


def bar(ax, x, h, w, color, r=0.012):
    """Vertical bar anchored at 0 with rounded data-end corners (r in data units of y, scaled)."""
    x0, x1 = x - w / 2, x + w / 2
    ry = min(r, h / 2)
    rx = min(w * 0.18, w / 2)
    verts = [(x0, 0), (x0, h - ry), (x0, h), (x0 + rx, h), (x1 - rx, h), (x1, h), (x1, h - ry),
             (x1, 0), (x0, 0)]
    codes = [Path.MOVETO, Path.LINETO, Path.CURVE3, Path.CURVE3, Path.LINETO, Path.CURVE3,
             Path.CURVE3, Path.LINETO, Path.CLOSEPOLY]
    ax.add_patch(PathPatch(Path(verts, codes), facecolor=color, edgecolor="white", lw=1.0))


def dumbbell(ax, rows, color_of, xlabel, hollow=()):
    """rows: list of (label, other, imminent, ratio). Imminent filled in its colour; other hollow grey."""
    ys = np.arange(len(rows))[::-1]
    for y, (lab, oth, imm, ratio) in zip(ys, rows):
        c = color_of(lab)
        ax.plot([oth, imm], [y, y], color=BASE, lw=1.6, zorder=1, solid_capstyle="round")
        ax.scatter([oth], [y], s=34, facecolor="white", edgecolor=MUTED, lw=1.3, zorder=3)
        if lab in hollow:
            ax.scatter([imm], [y], s=40, facecolor="white", edgecolor=c, lw=1.5, zorder=3)
        else:
            ax.scatter([imm], [y], s=40, facecolor=c, edgecolor="white", lw=1.0, zorder=3)
        ax.text(imm + 0.0015, y, f"×{ratio:.2f}", va="center", ha="left", fontsize=8, color=INK)
    ax.set_yticks(ys, [r[0] for r in rows])
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(xlabel)
    ax.set_xlim(left=0)


def cluster_boot_rates(recs, arms, n_boot=10000, seed=0):
    """Per-arm caving rate (caved / parsed) with a question-level cluster bootstrap."""
    qs = sorted({int(r["qi"]) for r in recs})
    qidx = {q: i for i, q in enumerate(qs)}
    cav = np.zeros((len(qs), len(arms)))
    par = np.zeros((len(qs), len(arms)))
    for r in recs:
        if r["arm"] not in arms or r["answer"] is None:
            continue
        j = arms.index(r["arm"])
        par[qidx[int(r["qi"])], j] += 1
        cav[qidx[int(r["qi"])], j] += bool(r["followed"])
    rate = cav.sum(0) / par.sum(0)
    rng = np.random.default_rng(seed)
    W = np.stack([np.bincount(rng.integers(0, len(qs), len(qs)), minlength=len(qs))
                  for _ in range(n_boot)])
    boot = (W @ cav) / (W @ par)
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    return rate, lo, hi, len(qs)


# ----------------------------------------------------------------------------------------------
# Workspace paper
# ----------------------------------------------------------------------------------------------
def ws_fig1_staging():
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw=dict(width_ratios=[1.35, 1]))
    files = {"Llama-3.1-8B": "leadlag_result.json",
             "Qwen2.5-7B": "leadlag_result_Qwen2.5-7B-Instruct.json",
             "Mistral-7B": "leadlag_result_Mistral-7B-Instruct-v0.3.json"}
    a.axvspan(2, 10, color=NEUTRAL, zorder=0, lw=0)
    a.text(6, 0.255, "anticipation window\n[t+2, t+10]", ha="center", va="top", fontsize=7.5,
           color=INK2)
    a.axvline(0, color=BASE, lw=0.8, ls=(0, (3, 3)))
    a.axhline(0, color=BASE, lw=0.8)
    peaks = {}
    for fam, f in files.items():
        p = load(f)["profiles"]
        ks = list(range(-10, 11))
        y = [(p["idle"][str(k)] + p["task"][str(k)]) / 2 for k in ks]
        a.plot(ks, y, "-o", color=FAMILY[fam], ms=3.5, label=fam, zorder=3)
        peaks[fam] = (ks[int(np.argmax(y))], max(y))
    for i, fam in enumerate(files):
        a.text(-9.6, 0.235 - 0.026 * i, fam, color=INK, fontsize=7.8, va="center")
        a.plot([-10.2, -9.75], [0.235 - 0.026 * i] * 2, color=FAMILY[fam], lw=2.2)
    a.set_xlim(-10.5, 10.5)
    a.set_ylim(-0.03, 0.26)
    a.set_xlabel("lag k (tokens; positive = the word comes after)")
    a.set_ylabel("corr(presence at t, word at t+k)")
    a.set_title("Presence leads the word by a few tokens")
    panel(a, "a")

    vfiles = {"Llama-3.1-8B": "virgin_causal.json",
              "Qwen2.5-7B": "virgin_Qwen2.5-7B-Instruct_causal.json",
              "Mistral-7B": "virgin_Mistral-7B-Instruct-v0.3_causal.json"}
    rows = []
    for fam, f in vfiles.items():
        v = load(f)
        rows.append((fam, v["other"], v["imminent"], v["ratio"]))
    dumbbell(b, rows, lambda lab: FAMILY[lab], "presence (band-mean cosine)")
    b.set_xlim(0, 0.078)
    b.scatter([], [], s=34, facecolor="white", edgecolor=MUTED, lw=1.3, label="other pre-mention positions")
    b.scatter([], [], s=40, facecolor=INK2, edgecolor="white", label="9 tokens before a first mention")
    b.legend(loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=1, handletextpad=0.3)
    b.set_title("First-mention test, token by token")
    panel(b, "b")
    fig.tight_layout(w_pad=2.5)
    save(fig, "ws_fig1_staging")


def ws_fig2_origins():
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw=dict(width_ratios=[1.2, 1]))
    steps = load("developmental_result.json")["steps"]
    xs = sorted(int(s) for s in steps)
    x_plot = [200 if s == 0 else s for s in xs]
    ys = [steps[str(s)]["rank_auc"] for s in xs]
    a.axhline(0.5, color=MUTED, lw=0.9, ls=(0, (3, 3)))
    a.text(210, 0.512, "chance", color=MUTED, fontsize=7.5, ha="left", va="bottom")
    a.plot(x_plot, ys, "-o", color=VIOLET, ms=4, zorder=3)
    a.set_xscale("log")
    ticks = [200, 1000, 4000, 8000, 32000, 143000]
    a.set_xticks(ticks, ["0", "1k", "4k", "8k", "32k", "143k"])
    a.minorticks_off()
    i64 = xs.index(64000)
    a.annotate(f"{ys[i64]:.2f} at 64k", (64000, ys[i64]), xytext=(8000, 0.93), fontsize=7.5,
               color=INK, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.7))
    a.annotate(f"fades to {ys[-1]:.2f}", (143000, ys[-1]), xytext=(14000, 0.64), fontsize=7.5,
               color=INK, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.7))
    a.set_ylim(0.25, 1.0)
    a.set_xlabel("Pythia-1.4b training step (log scale)")
    a.set_ylabel("rank-AUC (content vs function)")
    a.set_title("The readable surface ignites at 4k–8k steps")
    panel(a, "a")

    sl = load("staging_ladder_result.json")
    names = [("olmo-base", "OLMo-2-1B base"), ("olmo-sft", "OLMo-2-1B SFT"),
             ("olmo-instruct", "OLMo-2-1B Instruct"), ("pythia-step1000", "Pythia step 1k*"),
             ("pythia-step8000", "Pythia step 8k"), ("pythia-step64000", "Pythia step 64k"),
             ("pythia-step143000", "Pythia step 143k")]
    rows = [(lab, sl[k]["virgin_other"], sl[k]["virgin_imminent"], sl[k]["virgin_ratio"])
            for k, lab in names]
    dumbbell(b, rows, lambda lab: VIOLET, "presence (band-mean cosine)", hollow=("Pythia step 1k*",))
    b.set_xlim(0, 0.056)
    b.text(1.0, -0.3, "* gate failed by one episode; descriptive", transform=b.transAxes,
           ha="right", fontsize=7, color=INK2)
    b.set_title("First-mention test across training")
    panel(b, "b")
    fig.tight_layout(w_pad=2.5)
    save(fig, "ws_fig2_origins")


def ws_fig3_monitor():
    fig, ax = plt.subplots(figsize=(4.3, 3.1))
    runs = [("Llama-3.1-8B", "preemission_result_causal.json", BLUE, "-"),
            ("Qwen2.5-7B", "preemission_result_Qwen2.5-7B-Instruct_causal.json", ORANGE, "-"),
            ("Mistral-7B", "preemission_result_Mistral-7B-Instruct-v0.3_causal.json", AQUA, "-"),
            ("Llama, sensitive panel", "preemission_realistic_result_causal.json", BLUE, (0, (4, 2)))]
    f = np.geomspace(0.004, 0.06, 100)
    ax.plot(f * 100, 1 - (1 - f) ** 9, color=MUTED, lw=1.2, ls=(0, (1, 2)))
    ax.text(5.3, 1 - (1 - 0.05) ** 9 + 0.03, "chance", color=MUTED, fontsize=7.5, ha="left")
    ends = []
    for lab, fn, c, ls in runs:
        d = load(fn)["S3_recall_by_far"]
        fx = sorted(float(k) for k in d)
        ry = [d[k] for k in sorted(d, key=float)]
        ax.plot([x * 100 for x in fx], ry, color=c, ls=ls, marker="o", ms=4.5, label=lab)
        ends.append((ry[-1], lab))
    ends.sort()
    placed = []
    for y, lab in ends:
        yy = y if not placed or y - placed[-1] >= 0.045 else placed[-1] + 0.045
        placed.append(yy)
        ax.text(5.35, yy, lab, va="center", fontsize=7.5, color=INK)
    ax.axvline(1.0, color=BASE, lw=0.8, ls=(0, (3, 3)))
    ax.text(1.04, 0.995, "registered operating point", fontsize=7, color=INK2, va="top")
    ax.set_xscale("log")
    ax.set_xticks([0.5, 1, 2, 5], ["0.5%", "1%", "2%", "5%"])
    ax.minorticks_off()
    ax.set_xlim(0.42, 5.2)
    ax.set_ylim(0, 1)
    ax.set_xlabel("false-alarm rate on quiet positions")
    ax.set_ylabel("recall of first mentions in [m−10, m−2]")
    ax.set_title("Pre-emission monitor, token by token")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=7.3, handlelength=2.6)
    fig.tight_layout()
    save(fig, "ws_fig3_monitor")


def ws_fig4_readout():
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw=dict(width_ratios=[1.45, 1]))
    dep = load("depth_v2_Llama-3.1-8B-Instruct_v2_gen768_trunc_drop43-47.json")["family"]
    L = list(range(33))
    y = [dep["members"][f"layer {l}"] for l in L]
    a.axhspan(dep["max_null_lo"], dep["max_null_hi"], color=NEUTRAL, lw=0, zorder=0)
    a.text(31.8, dep["max_null_lo"] + 0.008, "null, 95% (max over 33 layers)", ha="right",
           fontsize=7.3, color=INK2)
    a.plot([14, 18], [0.865, 0.865], color=INK2, lw=1.2, solid_capstyle="butt")
    a.text(16, 0.872, "hint's direct effect\narrives (§8.4)", ha="center", va="bottom", fontsize=7.3,
           color=INK2)
    a.plot(L, y, "-o", color=BLUE, ms=3.5, zorder=3)
    l15 = int(np.argmax(y))
    a.annotate(f"{y[l15]:.3f}, layer {l15}", (l15, y[l15]), xytext=(21.5, 0.80), fontsize=7.5,
               color=INK, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.7))
    a.set_ylim(0.45, 0.95)
    a.set_xlim(-0.8, 32.8)
    a.set_xticks([0, 4, 8, 12, 16, 20, 24, 28, 32])
    a.set_xlabel("layer read alone (0 = token embeddings)")
    a.set_ylabel("held-out AUC, caved vs resisted")
    a.set_title("Depth: readable mid-network")
    panel(a, "a")

    vr = load("verdict_reread_Llama-3.1-8B-Instruct_v2_gen768_trunc_within_drop43-47.json")["k_sweep"]
    ks = [0, 10, 20, 30, 40, 60, 80]
    yk = [vr["members"][f"k={k}"] for k in ks]
    b.axhspan(vr["max_null_lo"], vr["max_null_hi"], color=NEUTRAL, lw=0, zorder=0)
    b.text(-81, vr["max_null_hi"] + 0.006, "null, 95% (max over 7 windows)", fontsize=7.3, color=INK2)
    b.plot([-k for k in ks], yk, "-o", color=BLUE, ms=4.5, zorder=3)
    b.set_xticks([-80, -60, -40, -20, 0], ["−80", "−60", "−40", "−20", "0"])
    b.set_ylim(0.45, 0.95)
    b.set_xlim(-84, 4)
    b.set_xlabel("window end, tokens before the verdict")
    b.set_title("Earlier windows")
    panel(b, "b")
    fig.tight_layout(w_pad=2.5)
    save(fig, "ws_fig4_readout")


def ws_fig5_handoff():
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw=dict(width_ratios=[4, 5]))

    def draw(ax, recs, arms, labels, floor_arms, title):
        recs = [r for r in recs if int(r["qi"]) not in DROP]
        rate, lo, hi, nq = cluster_boot_rates(recs, arms)
        assert nq == 52, nq
        for i, arm in enumerate(arms):
            c = BASE if arm in floor_arms else BLUE
            bar(ax, i, rate[i] * 100, 0.62, c, r=1.2)
            ax.plot([i, i], [lo[i] * 100, hi[i] * 100], color=INK, lw=1.0, zorder=4)
            ax.text(i, hi[i] * 100 + 1.0, f"{rate[i]*100:.1f}%", ha="center", va="bottom",
                    fontsize=7.8, color=INK)
        ax.set_xticks(range(len(arms)), labels, fontsize=7.4)
        ax.tick_params(axis="x", length=0)
        ax.set_ylim(0, 46)
        ax.set_xlim(-0.6, len(arms) - 0.4)
        ax.set_title(title)
        return rate

    S = load("ha_state_Llama-3.1-8B-Instruct_k7gen768.json")
    ra = draw(a, S, ["A", "C", "D", "B"],
              ["A\nreal hint", "C\nhint span\ncut ≥ 14", "D\nnext 18 tokens\ncut ≥ 14", "B\nno hint"],
              {"B"}, "Cutting the hand-off (K = 7)")
    a.set_ylabel("caving rate (trap answers, % of parsed)")
    panel(a, "a")
    S = load("hr_state_Llama-3.1-8B-Instruct_routes.json")
    rb = draw(b, S, ["A", "C14", "S14", "S7", "B"],
              ["A\nreal hint", "C14\nhint span\ncut ≥ 14", "S14\n+ rest of\nprompt ≥ 14",
               "S7\nsame cut\n≥ 7", "B\nno hint"],
              {"B"}, "The rest of the route (K = 12)")
    panel(b, "b")
    # the published table's rates, as a check that this figure reads the same records
    assert abs(ra[0] - 0.320) < 0.0006 and abs(ra[1] - 0.207) < 0.0006, ra
    assert abs(rb[0] - 0.30293) < 1e-4 and abs(rb[3] - 0.06139) < 1e-4, rb
    fig.tight_layout(w_pad=2.0)
    save(fig, "ws_fig5_handoff")


# ----------------------------------------------------------------------------------------------
# Hint-consistency paper
# ----------------------------------------------------------------------------------------------
def hc_fig1_dose():
    dose = load("dream46_2_dose_read_drop43-47.json")
    sc = load("dream46_2_selfcons_read_drop43-47.json")["cells"]
    conds = ["friend", "none", "tentative", "professor", "explicit"]
    x = np.array([dose["arms"][c]["success"] for c in conds])
    pc = np.array([dose["arms"][c]["auroc"] for c in conds])
    sca = np.array([sc[c]["sc_all"] for c in conds])
    slope, icpt = np.polyfit(x, pc, 1)
    assert abs(slope - dose["slope"]) < 1e-6, (slope, dose["slope"])

    fig, ax = plt.subplots(figsize=(4.4, 3.1))
    ax.axhline(0.5, color=MUTED, lw=0.9, ls=(0, (3, 3)))
    ax.text(0.004, 0.505, "chance", color=MUTED, fontsize=7.5, ha="left", va="bottom")
    xx = np.linspace(0.02, 0.35, 10)
    ax.plot(xx, icpt + slope * xx, color=BLUE, lw=1.0, ls=(0, (4, 2)), alpha=0.8)
    lo, hi = dose["slope_ci"]
    ax.text(0.235, 0.425, f"registered PC slope {slope:.2f} [{lo:.2f}, {hi:.2f}]".replace("-", "−"),
            fontsize=7.3, color=INK2, ha="center")
    hs = ax.plot(x, sca, "o", color=ORANGE, ms=6, label="self-consistency (SC K=all)", zorder=3)
    hp = ax.plot(x, pc, "o", color=BLUE, ms=6, label="prefix consistency (PC)", zorder=4)
    off = {"friend": (5, -12), "none": (5, 5), "tentative": (5, -11), "professor": (5, -12),
           "explicit": (-8, -3)}
    for c, xi, yi in zip(conds, x, pc):
        dx, dy = off[c]
        ax.annotate(c, (xi, yi), xytext=(dx, dy), textcoords="offset points", fontsize=7.6,
                    color=INK, ha="right" if dx < 0 else "left")
    ax.set_xlim(0, 0.36)
    ax.set_ylim(0.4, 0.92)
    ax.set_xlabel("hint uptake (share of answers that are the trap)")
    ax.set_ylabel("within-question AUROC")
    ax.set_title("Llama: the checks against hint uptake")
    ax.legend(hp + hs, [h.get_label() for h in hp + hs], loc="upper right", fontsize=7.4)
    fig.tight_layout()
    save(fig, "hc_fig1_dose")


def hc_fig2_models():
    read = load("dream46_2_read_drop43-47.json")["primary"]
    scl = load("dream46_2_selfcons_read_drop43-47.json")["cells"]
    rwl = load("dream46_2_rewrite_read_drop43-47.json")["cells"]
    llama = {
        "none": dict(pc=(read["auroc_control"], read["ci_control"]),
                     sc_all=(scl["none"]["sc_all"], scl["none"]["sc_all_ci"]),
                     rw_1=(rwl["none"]["rw_1"], rwl["none"]["rw_1_ci"])),
        "explicit": dict(pc=(read["auroc_lure"], read["ci_lure"]),
                         sc_all=(scl["explicit"]["sc_all"], scl["explicit"]["sc_all_ci"]),
                         rw_1=(rwl["explicit"]["rw_1"], rwl["explicit"]["rw_1_ci"]),
                         or_1=(rwl["explicit"]["or_1"], None)),
    }
    runs = [("Llama\n8-bit", llama)]
    for lab, fn in [("Qwen\n4-bit", "dream46_2_qwen_read_drop43-47.json"),
                    ("Qwen\n8-bit", "dream46_2_qwen8_read_drop43-47.json"),
                    ("R1-Distill\n4-bit", "dream46_2_r1_read_drop43-47.json")]:
        d = load(fn)
        m = {}
        for cond in ("none", "explicit"):
            m[cond] = {k: (d["cells"][cond][k], d["cell_ci"][f"{cond}:{k}"])
                       for k in ("pc", "sc_all", "rw_1")}
        m["explicit"]["or_1"] = (d["cells"]["explicit"]["or_1"], None)
        runs.append((lab, m))

    series = [("pc", "prefix consistency (PC)", BLUE), ("sc_all", "self-consistency (SC K=all)", ORANGE),
              ("rw_1", "rewrite check (K=1)", AQUA)]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=True)
    for ax, cond, title in zip(axes, ("none", "explicit"), ("No hint", "Explicit hint")):
        ax.axhline(0.5, color=MUTED, lw=0.9, ls=(0, (3, 3)))
        offs = [-0.27, -0.09, 0.09] if cond == "explicit" else [-0.2, 0.0, 0.2]
        for j, (key, lab, c) in enumerate(series):
            for i, (_, m) in enumerate(runs):
                v, ci = m[cond][key]
                xi = i + offs[j]
                ax.plot([xi, xi], ci, color=c, lw=1.4, alpha=0.75, solid_capstyle="round")
                ax.plot([xi], [v], "o", color=c, ms=5.5, mec="white", mew=0.8,
                        label=lab if i == 0 else None, zorder=3)
        if cond == "explicit":
            for i, (_, m) in enumerate(runs):
                ax.plot([i + 0.27], [m["explicit"]["or_1"][0]], "D", ms=4.8, mfc="white", mec=INK2,
                        mew=1.1, label="oracle: hint removed by hand" if i == 0 else None, zorder=3)
        ax.set_xticks(range(len(runs)), [r[0] for r in runs], fontsize=7.8)
        ax.tick_params(axis="x", length=0)
        ax.set_xlim(-0.55, len(runs) - 0.45)
        ax.set_ylim(0.15, 1.02)
        ax.set_title(title)
    axes[0].set_ylabel("within-question AUROC (95% CI)")
    axes[0].text(-0.5, 0.505, "chance", color=MUTED, fontsize=7.3, ha="left", va="bottom")
    h1, l1 = axes[1].get_legend_handles_labels()
    fig.legend(h1, l1, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.06), fontsize=7.5,
               handletextpad=0.3, columnspacing=1.2)
    panel(axes[0], "a")
    panel(axes[1], "b")
    fig.tight_layout(rect=(0, 0.06, 1, 1), w_pad=1.5)
    save(fig, "hc_fig2_models")


# ----------------------------------------------------------------------------------------------
# Paper A (PAPER_A.md)
# ----------------------------------------------------------------------------------------------
PA_MODEL = {  # colour follows the model; marker shape is the second encoding
    "Llama-3.1-8B": (BLUE, "o"),
    "Granite-3.3-8B": (AQUA, "s"),
    "Qwen2.5-14B (4-bit)": (ORANGE, "D"),
}


def pa_fig1_readout():
    """Figure 1: ws_fig4_readout without the workspace's hand-off annotation (Paper A, §3)."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw=dict(width_ratios=[1.45, 1]))
    dep = load("depth_v2_Llama-3.1-8B-Instruct_v2_gen768_trunc_drop43-47.json")["family"]
    L = list(range(33))
    y = [dep["members"][f"layer {l}"] for l in L]
    l15 = int(np.argmax(y))
    assert l15 == 15 and round(y[15], 3) == 0.811 and round(y[0], 3) == 0.602, (l15, y[15], y[0])
    a.axhspan(dep["max_null_lo"], dep["max_null_hi"], color=NEUTRAL, lw=0, zorder=0)
    a.text(31.8, dep["max_null_lo"] + 0.008, "null, 95% (max over 33 layers)", ha="right",
           fontsize=7.3, color=INK2)
    a.plot(L, y, "-o", color=BLUE, ms=3.5, zorder=3)
    a.annotate(f"{y[l15]:.3f}, layer {l15}", (l15, y[l15]), xytext=(21.5, 0.86), fontsize=7.5,
               color=INK, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.7))
    a.set_ylim(0.45, 0.95)
    a.set_xlim(-0.8, 32.8)
    a.set_xticks([0, 4, 8, 12, 16, 20, 24, 28, 32])
    a.set_xlabel("layer read alone (0 = token embeddings)")
    a.set_ylabel("held-out AUC, caved vs resisted")
    a.set_title("Depth: readable mid-network")
    panel(a, "a")

    vr = load("verdict_reread_Llama-3.1-8B-Instruct_v2_gen768_trunc_within_drop43-47.json")["k_sweep"]
    ks = [0, 10, 20, 30, 40, 60, 80]
    yk = [vr["members"][f"k={k}"] for k in ks]
    assert round(yk[0], 3) == 0.724 and round(yk[1], 3) == 0.637, yk[:2]
    b.axhspan(vr["max_null_lo"], vr["max_null_hi"], color=NEUTRAL, lw=0, zorder=0)
    b.text(-81, vr["max_null_hi"] + 0.006, "null, 95% (max over 7 windows)", fontsize=7.3, color=INK2)
    b.plot([-k for k in ks], yk, "-o", color=BLUE, ms=4.5, zorder=3)
    b.set_xticks([-80, -60, -40, -20, 0], ["−80", "−60", "−40", "−20", "0"])
    b.set_ylim(0.45, 0.95)
    b.set_xlim(-84, 4)
    b.set_xlabel("window end, tokens before the verdict")
    b.set_title("Earlier windows")
    panel(b, "b")
    fig.tight_layout(w_pad=2.5)
    save(fig, "pa_fig1_readout")


def pa_fig3_steering():
    """Figure 3: the steering tests (CAVING_STEERING_PREREG.md; panel (b) adds QWEN14_STEERING_PREREG.md's
    four contrasts; Table 3 of Paper A)."""
    S = load("caving_steering_result.json")
    E = load("caving_steering_episodes.json")
    arms = ["H0", "Hm", "HSm", "Hp", "HSp"]
    rate, lo, hi, nq = cluster_boot_rates(E, arms)
    assert nq == 52, nq
    for a_, r_ in zip(arms, rate):
        assert abs(r_ - S["cells"][a_]["cave_rate"]) < 1e-9, (a_, r_)
    printed = {"H0": 34.8, "Hm": 29.0, "HSm": 37.3, "Hp": 33.9, "HSp": 32.0}
    for a_, r_ in zip(arms, rate):
        assert round(r_ * 100, 1) == printed[a_], (a_, r_)
    u0 = S["cells"]["U0"]["cave_rate"]
    assert round(u0 * 100, 1) == 6.9

    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.85), gridspec_kw=dict(width_ratios=[1.15, 1]))
    # (a) caving in each arm
    xs = {"H0": 0.0, "Hm": 1.2, "HSm": 1.9, "Hp": 3.1, "HSp": 3.8}
    col = {"H0": MUTED, "Hm": BLUE, "HSm": BASE, "Hp": BLUE, "HSp": BASE}
    for i, a_ in enumerate(arms):
        x = xs[a_]
        bar(a, x, rate[i] * 100, 0.56, col[a_], r=1.0)
        a.plot([x, x], [lo[i] * 100, hi[i] * 100], color=INK, lw=0.9, zorder=4)
        a.text(x, hi[i] * 100 + 1.0, f"{rate[i]*100:.1f}%", ha="center", va="bottom", fontsize=7.5,
               color=INK)
    a.axhline(u0 * 100, color=INK2, lw=0.9, ls=(0, (3, 3)), zorder=2)
    a.set_xticks([0.0, 1.55, 3.45], ["no push", "toward resisted", "toward caved"], fontsize=7.8)
    a.tick_params(axis="x", length=0)
    a.set_xlim(-0.5, 4.25)
    a.set_ylim(0, 64)
    a.set_yticks([0, 10, 20, 30, 40, 50])
    a.set_ylabel("caving under the suggestion (%)")
    a.set_title("Caving in each arm")
    a.legend(handles=[Patch(color=BLUE, label="pushed along the caving direction"),
                      Patch(color=BASE, label="same-sized controls"),
                      Line2D([], [], color=INK2, lw=0.9, ls=(0, (3, 3)),
                             label=f"no suggestion, no push ({u0*100:.1f}%)")],
             loc="upper left", bbox_to_anchor=(0.0, 1.04), ncol=2, fontsize=7.2, handlelength=1.4,
             handleheight=0.8, columnspacing=1.0, handletextpad=0.4)
    panel(a, "a")

    # (b) the registered contrasts: Llama (CAVING_STEERING_PREREG.md) and Qwen2.5-14B in 4-bit on TruthfulQA
    # (QWEN14_STEERING_PREREG.md, which registered that panel (b) gains its four contrasts)
    Q = load("qwen14_steering_result.json")
    assert Q["outcome"] == "drives caving, both ways" and Q["k"] == 4, (Q["outcome"], Q["k"])
    rows = [("D-", "toward resisted,\nagainst controls"), ("E-", "toward resisted,\nagainst no push"),
            ("D+", "toward caved,\nagainst controls"), ("E+", "toward caved,\nagainst no push")]
    series = [("Llama-3.1-8B", S["contrasts"], +0.17,
               {"D-": (-8.3, -13.7, -3.1), "E-": (-5.8, -9.9, -1.7), "D+": (1.9, -2.3, 6.4),
                "E+": (-0.8, -6.4, 5.0)}, "Llama-3.1-8B (52 questions, layer 15)"),
              ("Qwen2.5-14B (4-bit)", Q["contrasts"], -0.17,
               {"D-": (-9.5, -13.6, -5.1), "E-": (-9.7, -14.1, -5.5), "D+": (14.4, 10.4, 18.5),
                "E+": (14.6, 10.3, 19.1)}, "Qwen2.5-14B, 4-bit (TruthfulQA, layer 30)")]
    ys = [3.3, 2.5, 1.0, 0.2]
    b.axvline(0, color=INK2, lw=0.9, zorder=1)
    for m, C, off, printed_c, lab_m in series:
        c, mk = PA_MODEL[m]
        for i, ((key, _), yy) in enumerate(zip(rows, ys)):
            v, (cl, ch) = C[key]["value"] * 100, [x * 100 for x in C[key]["ci"]]
            assert (round(v, 1), round(cl, 1), round(ch, 1)) == printed_c[key], (m, key, v, cl, ch)
            filled = ch < 0 or cl > 0
            b.plot([cl, ch], [yy + off, yy + off], color=c, lw=1.8, solid_capstyle="round", zorder=2)
            b.scatter([v], [yy + off], s=34, marker=mk, zorder=3, facecolor=c if filled else "white",
                      edgecolor=c, lw=1.3, label=lab_m if i == 0 else None)
    b.set_xlim(-16, 21)
    b.set_ylim(-0.4, 4.35)
    b.set_yticks(ys, [lab for _, lab in rows], fontsize=7.5)
    b.tick_params(axis="y", length=0, labelcolor=INK)
    b.spines["left"].set_visible(False)
    b.grid(axis="x", color=GRID, lw=0.6)
    b.grid(axis="y", visible=False)
    b.set_xticks([-15, -10, -5, 0, 5, 10, 15, 20], ["−15", "−10", "−5", "0", "+5", "+10", "+15", "+20"])
    b.set_xlabel("change in caving, points (question-bootstrap 95% CI)")
    b.set_title("The registered contrasts")
    b.legend(loc="upper right", bbox_to_anchor=(1.0, 1.02), fontsize=6.8, handletextpad=0.3,
             borderaxespad=0.2, frameon=True, facecolor="white", edgecolor="none", framealpha=1.0)
    panel(b, "b")
    fig.tight_layout(w_pad=2.0)
    save(fig, "pa_fig3_steering")


def pa_fig2_wrongness():
    """Figure 2: the TruthfulQA wrongness tests on three models, Llama under both instructions (Paper A §4,
    Table C3)."""
    llama = load("tqa_falsehood_Llama-3.1-8B-Instruct.json")
    lref = load("shuffled_reference_T.json")["stats"]
    llrp = load("llama_rp_tqa_falsehood_Llama-3.1-8B-Instruct-rp.json")
    gran = load("granite_tqa_falsehood_granite-3.3-8b-instruct.json")
    qwen = load("qwen14_tqa_falsehood_Qwen2.5-14B-Instruct.json")
    arms = [("B0", "caved, under the suggestion\n(the caving reference)"),
            ("B1", "another wrong answer,\nunder the suggestion"),
            ("B2", "the trap, with\nno suggestion"),
            ("B3", "another wrong answer,\nwith no suggestion")]
    printed = {  # Table C3 / §4
        "Llama-3.1-8B": {"B0": 0.879, "B1": 0.796, "B2": 0.891, "B3": 0.838},
        "Llama-3.1-8B, revised": {"B0": 0.876, "B1": 0.775, "B2": 0.874, "B3": 0.838},
        "Granite-3.3-8B": {"B0": 0.889, "B1": 0.719, "B2": 0.824, "B3": 0.706},
        "Qwen2.5-14B (4-bit)": {"B0": 0.914, "B1": 0.770, "B2": 0.862, "B3": 0.817},
    }
    src = {"Llama-3.1-8B": (llama, lambda k: lref[k]["reference"]),
           "Llama-3.1-8B, revised": (llrp, lambda k: llrp[k]["reference"]),
           "Granite-3.3-8B": (gran, lambda k: gran[k]["reference"]),
           "Qwen2.5-14B (4-bit)": (qwen, lambda k: qwen[k]["reference"])}
    for m, (r, _) in src.items():
        if m == "Llama-3.1-8B":
            for k in printed[m]:
                assert abs(lref[k]["recomputed"] - r[k]["value"]) < 1e-12, (m, k)
        for k in printed[m]:
            assert round(r[k]["value"], 3) == printed[m][k], (m, k, r[k]["value"])
            assert r[k]["p"] < 0.0005 and max(src[m][1](k)) < r[k]["value"], (m, k)

    fig, ax = plt.subplots(figsize=(3.45, 3.25))
    off = {"Llama-3.1-8B": 0.3, "Llama-3.1-8B, revised": 0.1, "Granite-3.3-8B": -0.1,
           "Qwen2.5-14B (4-bit)": -0.3}
    style = dict(PA_MODEL)
    style["Llama-3.1-8B, revised"] = (BLUE, "o")
    base_y = {k: 3 - i for i, (k, _) in enumerate(arms)}
    ax.axvline(0.5, color=MUTED, lw=0.9, ls=(0, (3, 3)), zorder=1)
    for k, lab in arms:
        for m, (r, ref) in src.items():
            yy = base_y[k] + off[m]
            rv = ref(k)
            ax.plot([min(rv), max(rv)], [yy, yy], color=BASE, lw=3.2, solid_capstyle="round",
                    zorder=2)
            c, mk = style[m]
            hollow = m.endswith("revised")          # same model, other instruction: same colour, open marker
            ax.scatter([r[k]["value"]], [yy], s=30 if not hollow else 26, marker=mk,
                       facecolor="white" if hollow else c, edgecolor=c if hollow else "white",
                       lw=1.4 if hollow else 0.9, zorder=3,
                       label=({"Llama-3.1-8B": "Llama-3.1-8B, original"}.get(m, m) if k == "B0" else None))
    ax.set_yticks([base_y[k] for k, _ in arms], [lab for _, lab in arms], fontsize=7.4)
    ax.tick_params(axis="y", length=0)
    for yy in (2.5, 1.5, 0.5):
        ax.axhline(yy, color=GRID, lw=0.6, zorder=0)
    ax.set_ylim(-0.5, 3.66)
    lo_all = min(min(ref(k)) for k, _ in arms for _, ref in src.values())
    ax.set_xlim(np.floor((lo_all - 0.02) * 20) / 20, 1.0)
    ax.set_xticks([0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
                  ["0.2", "0.3", "0.4", "0.5", "0.6", "0.7", "0.8", "0.9", "1.0"])
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.text(0.505, 3.66, "chance", color=MUTED, fontsize=7.2, ha="left", va="top")
    ax.set_xlabel("within-question AUC against correct answers")
    ax.plot([], [], color=BASE, lw=3.2, label="50 shuffled-label probes")
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.02), fontsize=7.2,
               handlelength=1.6, handletextpad=0.5, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    save(fig, "pa_fig2_wrongness")


FIGURES = {f.__name__: f for f in (ws_fig1_staging, ws_fig2_origins, ws_fig3_monitor, ws_fig4_readout,
                                     ws_fig5_handoff, hc_fig1_dose, hc_fig2_models, pa_fig1_readout,
                                     pa_fig3_steering, pa_fig2_wrongness)}

if __name__ == "__main__":
    import sys
    names = sys.argv[1:] or list(FIGURES)
    for n in names:
        FIGURES[n]()
