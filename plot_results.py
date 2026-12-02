"""Scatter of J-lens presence vs suppression for the continuous-axis run.
Reads results/cont_result.json, writes results/presence_vs_suppression.png.
Colour = closed-class (function) vs content; a few notable words annotated.
"""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import config as C

RES = C.RESULTS_DIR
blob = json.load(open(os.path.join(RES, "cont_result.json"), encoding="utf-8"))
rows, summ = blob["rows"], blob["summary"]

fc = [r for r in rows if r["closed_class"]]
ct = [r for r in rows if not r["closed_class"]]

fig, ax = plt.subplots(figsize=(8.5, 6))
ax.scatter([r["presence"] for r in ct], [r["suppression"] for r in ct],
           s=60, c="#2a6f97", alpha=0.85, edgecolor="white", linewidth=0.6,
           label=f"content / meaning words (n={len(ct)})")
ax.scatter([r["presence"] for r in fc], [r["suppression"] for r in fc],
           s=60, c="#c1121f", alpha=0.85, edgecolor="white", linewidth=0.6, marker="s",
           label=f"closed-class / function words (n={len(fc)})")

# annotate the informative extremes
notable = {"be", "to", "of", "on", "between", "and", "the", "however",
           "opportunities", "access", "amenities", "in", "lower"}
for r in rows:
    if r["word"] in notable:
        ax.annotate(r["word"], (r["presence"], r["suppression"]),
                    fontsize=8, xytext=(4, 3), textcoords="offset points",
                    color="#333333")

sp = summ["spearman_presence_suppression"]; pr = summ["partial_presence_suppression_given_zipf"]
ax.set_xlabel("J-lens presence  (workspace loading — 'wired to the mouth')")
ax.set_ylabel("suppression  (1 - freq_ban / freq_baseline)")
ax.set_title("Presence vs suppression — Llama-3.1-8B, 45 emitted words\n"
             f"Spearman rho = {sp['rho']:+.3f} (p={sp['p']})   |   "
             f"partial | frequency = {pr['rho']:+.3f} (p={pr['p']})",
             fontsize=10)
ax.grid(True, alpha=0.25)
ax.legend(loc="lower right", fontsize=9)
ax.margins(0.08)
fig.tight_layout()
out = os.path.join(RES, "presence_vs_suppression.png")
fig.savefig(out, dpi=150)
print("wrote", out)
