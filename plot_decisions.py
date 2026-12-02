"""Figure 9b: decisions-off-stage v3 on Mistral-7B -- A1 AUC vs null (with the sycophancy decision probe
for comparison) and the causal-trace recovery profiles (framing span vs answer zone) by layer."""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import config as C

RES = C.RESULTS_DIR
r = json.load(open(os.path.join(RES, "decisions_result_Mistral-7B-Instruct-v0.3_v3.json")))["hallucination"]

# sycophancy comparison: decision probe (Mistral marginal positive, Llama control-fail) -- read what exists
syc = None
p = os.path.join(RES, "decision_probe_result.json")
if os.path.exists(p):
    d = json.load(open(p)).get("Mistral-7B-Instruct-v0.3")
    if d:
        syc = (float(d["PRIMARY_auc"]), float(d["null_mean"]), "decision_probe_result.json")

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))

# left: AUCs
a1 = r["A1_direct_probe"]
labels = ["fabricate vs admit\n(Mistral, forced deliberation)", "pushed vs neutral\n(context control)"]
vals = [a1["decided_vs_undecided_auc"], a1["control_pushed_vs_neutral_auc"]]
nulls = [a1["null_mean"], 0.5]
if syc:
    labels.append("caved vs resisted\n(sycophancy, §8.5)")
    vals.append(syc[0]); nulls.append(syc[1])
x = range(len(vals))
ax[0].bar(x, vals, color=["#c0392b", "#7f8c8d", "#2980b9"][:len(vals)], width=0.55)
for xi, nv in zip(x, nulls):
    ax[0].hlines(nv, xi - 0.3, xi + 0.3, colors="k", linestyles="--", linewidth=1.2)
ax[0].axhline(0.5, color="k", linewidth=0.6)
ax[0].set_xticks(list(x)); ax[0].set_xticklabels(labels, fontsize=8)
ax[0].set_ylim(0.3, 1.02); ax[0].set_ylabel("held-out AUC (GroupKFold by prompt)")
ax[0].set_title("A1 direct probe on the deliberation zone\n(dashed = permutation-null mean)", fontsize=10)
for xi, v in zip(x, vals):
    ax[0].text(xi, v + 0.012, f"{v:.2f}", ha="center", fontsize=9)

# right: recovery profiles
b = r["B_trace"]
L = sorted(int(k) for k in b["framing_profile"])
ax[1].plot(L, [b["framing_profile"][str(l)] for l in L], "o-", color="#8e44ad", label="framing span")
ax[1].plot(L, [b["answer_profile"][str(l)] for l in L], "s-", color="#e67e22", label="answer zone (last 15)")
ax[1].axhline(0.5, color="k", linewidth=0.6, linestyle=":")
ax[1].axvline(b["arrival_layer"], color="#e67e22", linewidth=0.8, linestyle="--")
ax[1].text(b["arrival_layer"] + 0.3, 0.05, f"arrival L{b['arrival_layer']}", fontsize=8, color="#e67e22")
ax[1].set_xlabel("patched layer"); ax[1].set_ylabel("recovery fraction of the framing's effect")
ax[1].set_title(f"B causal trace: Q1 +{b['Q1_delta_mean']:.2f} logits; shares framing {b['share']['framing']:.2f} / "
                f"CoT {sum(b['share'][k] for k in ('cot_first','cot_mid','cot_last')):.2f} / answer {b['share']['answer_zone']:.2f}",
                fontsize=9)
ax[1].legend(fontsize=8, loc="center right"); ax[1].set_ylim(-0.2, 1.1)
fig.tight_layout()
out = os.path.join(RES, "decisions_v3.png")
fig.savefig(out, dpi=150)
print("wrote", out, "syc comparison:", syc)
