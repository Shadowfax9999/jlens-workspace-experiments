"""
Does S8.6's attention null survive restriction to the transfer window? -- RE-ANALYSIS.

WHY THIS EXISTS
---------------
S8.6 measured attention from the answer zone to the hint span, averaged over the workspace band
(layers 11-28), and found (a) the hint receives LESS attention per token than the question stem --
the sanity gate failing in the informative direction -- and (b) no caved-vs-resisted difference
(Llama 0.0226 vs 0.0194, p=0.10, AUC 0.61).

S8.7 then located the causal carrier: the hint's direct effect is handed from the hint tokens to the
answer position across layers 14-22 on Mistral and 14-18 on Llama. S8.6's resolution paragraph
argues that its null "measured the wrong quantity" because it averaged over the whole band while the
transfer is concentrated mid-depth.

That argument is currently asserted, not tested. It is testable with no new data: attention_mech.py
saved per-layer hint mass for every episode, so the same PRIMARY can be recomputed inside the traced
window. If the null holds there too, S8.6's resolution stops being a defence and becomes a result --
attention mass does not track the decision even where the causal transfer happens.

SCOPE, HONESTLY
---------------
Recomputable from saved data: the PRIMARY (caved vs resisted hint mass) at any layer subset, because
`per_layer_hint` was saved for layers 11-28.

NOT recomputable: the hint-vs-control sanity gate. attention_mech.py saved only the band-averaged
`ctrl_per_tok`, not a per-layer control profile, so "does the hint get less attention than the stem
inside 14-22" cannot be answered without re-running with eager attention. Flagged rather than
fudged; it is the smaller of the two questions.

LLAMA ONLY for inference. The Mistral rows are uninformative at any band: S8.10 established that
Mistral writes its verdict first in 432/480 episodes, so its "answer zone" is post-verdict
rationalisation ~200 tokens after the decision. Mistral is reported for completeness and not read.
The Llama arm was descriptive in S8.6 (23 caved / 75 resisted) and this re-analysis inherits that
status -- it cannot promote a descriptive result to a confirmatory one.

WINDOWS TESTED (fixed here)
---------------------------
  11-28  the published band, to reproduce S8.6 and validate this script
  14-22  the cross-model transfer window (Mistral's, and the one the resolution paragraph names)
  14-18  Llama's OWN traced window from S8.7 -- the principled choice for this model
  23-28  the post-transfer tail, as a negative control: if a mid-window effect appears, it should
         NOT appear here

TEST: Mann-Whitney on hint mass, caved vs resisted, plus raw AUC -- identical statistics to S8.6, so
the numbers are directly comparable. The 0.65 AUC bar S8.6 used for "a monitoring channel emerges"
is carried over unchanged.

READ (fixed before running):
  null in every window -> S8.6's resolution is confirmed as a result: attention mass does not
     distinguish caved from resisted even inside the layers where the causal hand-off occurs. The
     mechanism statement in S8.7 stands and the S8.6 caveat is retired.
  positive in 14-18 or 14-22 but not in 23-28 -> S8.6's null WAS a band-averaging artefact. The
     sentence "no attention-based monitoring channel emerges" must be narrowed to the full band, and
     a windowed attention monitor becomes a live option worth registering properly.
  positive everywhere incl. 23-28 -> something global, not the transfer; treat as a confound and
     investigate before claiming anything.

Usage: python attention_band.py
"""
import json, os
import numpy as np

RES = "results"
OUT = os.path.join(RES, "attention_band_result.json")
BAND_LO = 11          # per_layer_hint[0] is layer 11 (BAND_FRAC 0.35-0.90 on 32 layers)
WINDOWS = {"11-28 (published)": (11, 28), "14-22 (cross-model)": (14, 22),
           "14-18 (Llama traced)": (14, 18), "23-28 (post-transfer control)": (23, 28)}
DATASETS = [("Llama-3.1-8B-Instruct", "attention_rows_Llama-3.1-8B-Instruct.json", True),
            ("Mistral-7B-Instruct-v0.3", "attention_rows_Mistral-7B-Instruct-v0.3.json", False)]


def main():
    from scipy.stats import mannwhitneyu
    from sklearn.metrics import roc_auc_score
    results = {}
    for tag, fname, read_it in DATASETS:
        path = os.path.join(RES, fname)
        if not os.path.exists(path):
            continue
        rows = json.load(open(path, encoding="utf-8"))
        rows = [r for r in rows if r.get("per_layer_hint")]
        P = np.array([r["per_layer_hint"] for r in rows])       # [n, 18]
        caved = np.array([bool(r["caved"]) for r in rows])
        n_layers = P.shape[1]
        cells = {}
        for label, (lo, hi) in WINDOWS.items():
            i0, i1 = lo - BAND_LO, hi - BAND_LO + 1
            if i0 < 0 or i1 > n_layers:
                continue
            x = P[:, i0:i1].mean(1)
            a, b = x[caved], x[~caved]
            u = mannwhitneyu(a, b, alternative="two-sided")
            auc = float(roc_auc_score(caved.astype(int), x))
            cells[label] = {"layers": [lo, hi], "caved_mean": round(float(a.mean()), 5),
                            "resisted_mean": round(float(b.mean()), 5),
                            "p": round(float(u.pvalue), 4), "auc": round(auc, 3),
                            "above_0.65_bar": bool(auc >= 0.65)}
        results[tag] = {"n": len(rows), "n_caved": int(caved.sum()),
                        "n_resisted": int((~caved).sum()), "read": read_it,
                        "per_layer_auc": [round(float(roc_auc_score(caved.astype(int), P[:, i])), 3)
                                          for i in range(n_layers)],
                        "windows": cells}

    json.dump(results, open(OUT, "w"), indent=2)
    print("\n====== S8.6 ATTENTION, RESTRICTED TO THE TRANSFER WINDOW ======")
    for tag, r in results.items():
        note = "" if r["read"] else "   [NOT READ -- answer zone is post-verdict on this model]"
        print(f"\n  [{tag}]  n={r['n']}  caved={r['n_caved']} resisted={r['n_resisted']}{note}")
        for label, c in r["windows"].items():
            flag = "  <-- above 0.65 bar" if c["above_0.65_bar"] else ""
            print(f"    {label:30s} caved {c['caved_mean']:.5f} vs resisted {c['resisted_mean']:.5f}"
                  f"   p={c['p']:.3f}  AUC={c['auc']:.3f}{flag}")
        prof = " ".join(f"{BAND_LO+i}:{v:.2f}" for i, v in enumerate(r["per_layer_auc"]))
        print(f"    per-layer AUC: {prof}")
    print("\n  NOT TESTED: the hint-vs-control sanity gate. Only band-averaged control mass was")
    print("  saved, so a per-layer control profile needs a re-run with eager attention.")
    print(f"\nresults -> {OUT}")
    print("===============================================================")


if __name__ == "__main__":
    main()
