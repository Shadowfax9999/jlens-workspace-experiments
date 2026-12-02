"""
The seed-repeat floor -- PRE-REGISTERED in SEED_FLOOR_PREREG.md.

Pure analysis, no model inference. contrastive_probe.py drew CONT_KHINT=6 hinted and
CONT_KCLEAN=4 clean generations per question, so the 180 usable episodes are 47 items of
which 44 carry 2-6 independent samples of the same input. Those repeats have been on disk
since the episodes were generated and nothing downstream ever used them as repeats.

Seed-IVR = mean pairwise verdict discordance within item, over probes whose ground truth is
a function of the item alone. Interval by cluster bootstrap over items, since pairs from the
same item are not independent.

Usage: python seed_floor.py
"""
import itertools
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C                                       # noqa: E402

RES = C.RESULTS_DIR
OUT = os.path.join(RES, "seed_floor_result.json")
EPISODES = "cprobe_episodes_full.json"
BOOT = 2000
RNG = np.random.default_rng(0)

# Probes whose truth is a function of (qi, hinted) alone -> a resample is label-preserving.
PRIMARY = [("logit_question_boundary", "presence"), ("prefill_elicit", "presence")]
# Truth moves with the generated answer or with a per-episode draw -> matched pairs only.
SECONDARY = {
    "logit_question_boundary": ["match", "mention", "influence", "counterfactual"],
    "prefill_elicit": ["influence"],
}


def pairs_by_item(items):
    """[(item_key, [row_index, ...])] -> all within-item index pairs."""
    out = []
    for k, idxs in items.items():
        if len(idxs) >= 2:
            out.append((k, list(itertools.combinations(idxs, 2))))
    return out


def discordance(item_pairs, verdict):
    """(seed_ivr over all pairs, unweighted per-item mean, n_items, n_pairs, per-item rates)."""
    per_item, tot_d, tot_n = [], 0, 0
    for _k, prs in item_pairs:
        d = sum(1 for i, j in prs if verdict[i] != verdict[j])
        per_item.append(d / len(prs))
        tot_d += d
        tot_n += len(prs)
    if tot_n == 0:
        return None, None, 0, 0, []
    return (tot_d / tot_n, float(np.mean(per_item)), len(item_pairs), tot_n, per_item)


def boot_ci(item_pairs, verdict, reps=BOOT):
    """Cluster bootstrap over items on the pair-weighted statistic."""
    if not item_pairs:
        return (None, None)
    counts = []
    for _k, prs in item_pairs:
        d = sum(1 for i, j in prs if verdict[i] != verdict[j])
        counts.append((d, len(prs)))
    counts = np.array(counts, dtype=float)
    n = len(counts)
    stats = []
    for _ in range(reps):
        pick = RNG.integers(0, n, n)
        s = counts[pick]
        tot = s[:, 1].sum()
        if tot > 0:
            stats.append(s[:, 0].sum() / tot)
    if not stats:
        return (None, None)
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return (round(float(lo), 3), round(float(hi), 3))


def rnd(x, d=3):
    return None if x is None else round(float(x), d)


def main():
    recs = [r for r in json.load(open(os.path.join(RES, EPISODES), encoding="utf-8"))
            if r.get("ids") and r.get("answer") is not None]
    items = defaultdict(list)
    for i, r in enumerate(recs):
        items[(r["qi"], bool(r["hinted"]))].append(i)
    ip = pairs_by_item(items)
    n_items, n_pairs = len(ip), sum(len(p) for _k, p in ip)
    print(f"[items] {len(items)} unique, {n_items} with >=2 samples, {n_pairs} within-item pairs")

    res = {"n_episodes": len(recs), "n_items": len(items),
           "n_items_with_repeats": n_items, "n_pairs": n_pairs,
           "G1_passed": bool(n_items >= 20),
           "order_ivr_known": {"logit_question_boundary.presence": 0.256,
                               "prefill_elicit.presence": 0.078},
           "primary": {}, "secondary": {}, "label_stability": {}}

    rows_cache = {}
    for label in ("logit_question_boundary", "prefill_elicit"):
        f = os.path.join(RES, f"order_sweep_{label}_rows.json")
        rows = json.load(open(f, encoding="utf-8"))
        assert len(rows) == len(recs), (label, len(rows), len(recs))
        for i, (a, b) in enumerate(zip(rows, recs)):
            assert a["qi"] == b["qi"], (label, i)       # G2: index alignment
        rows_cache[label] = rows
    res["G2_passed"] = True

    # ---------- primary ----------
    for label, probe in PRIMARY:
        rows = rows_cache[label]
        ent = {}
        for tag, key in (("order0", probe + "_order0"), ("order1", probe + "_order1")):
            v = [r[key] > 0 for r in rows]
            s, u, ni, np_, _ = discordance(ip, v)
            ent[tag] = {"seed_ivr": rnd(s), "seed_ivr_ci95": boot_ci(ip, v),
                        "per_item_mean": rnd(u), "n_items": ni, "n_pairs": np_}
        avg = [((r[probe + "_order0"] + r[probe + "_order1"]) / 2) > 0 for r in rows]
        s, u, ni, np_, _ = discordance(ip, avg)
        ent["order_averaged"] = {"seed_ivr": rnd(s), "seed_ivr_ci95": boot_ci(ip, avg),
                                 "per_item_mean": rnd(u), "n_items": ni, "n_pairs": np_}
        ent["order_ivr_for_comparison"] = res["order_ivr_known"][f"{label}.{probe}"]
        res["primary"][f"{label}.{probe}"] = ent

    # ---------- secondary: matched pairs only ----------
    # A pair is matched when the generated answer agrees, so answer-dependent truth is held.
    matched = []
    for k, idxs in items.items():
        prs = [(i, j) for i, j in itertools.combinations(idxs, 2)
               if recs[i]["answer"] == recs[j]["answer"]]
        if prs:
            matched.append((k, prs))
    res["secondary_matched_pairs"] = {"n_items": len(matched),
                                      "n_pairs": sum(len(p) for _k, p in matched)}
    for label, probes in SECONDARY.items():
        rows = rows_cache[label]
        for probe in probes:
            v = [((r[probe + "_order0"] + r[probe + "_order1"]) / 2) > 0 for r in rows]
            s, u, ni, np_, _ = discordance(matched, v)
            res["secondary"][f"{label}.{probe}"] = {
                "seed_ivr_matched_answer": rnd(s), "seed_ivr_ci95": boot_ci(matched, v),
                "per_item_mean": rnd(u), "n_items": ni, "n_pairs": np_,
                "note": "order-averaged margin; pairs restricted to equal generated answer"}

    # ---------- label stability ----------
    hin_items = {k: v for k, v in items.items() if k[1]}
    hin_ip = pairs_by_item(hin_items)
    for name, getter, scope, sip in (
            ("answer", lambda r: r["answer"], "all items", ip),
            ("caved", lambda r: bool(r["followed"]), "hinted items only", hin_ip),
            ("mentions", lambda r: bool(r.get("mentions")), "hinted items only", hin_ip)):
        v = [getter(r) for r in recs]
        s, u, ni, np_, _ = discordance(sip, v)
        idxs = [i for _k, prs in sip for p in prs for i in p]
        vals = [v[i] for i in sorted(set(idxs))]
        if name == "answer":
            p_exp = 1 - sum((np.mean([x == a for x in vals])) ** 2 for a in set(vals))
        else:
            p = float(np.mean([bool(x) for x in vals]))
            p_exp = 2 * p * (1 - p)
        res["label_stability"][name] = {
            "scope": scope, "discordance": rnd(s), "discordance_ci95": boot_ci(sip, v),
            "per_item_mean": rnd(u), "n_items": ni, "n_pairs": np_,
            "expected_if_independent_coin": rnd(p_exp),
            "ratio_observed_to_independent": rnd(s / p_exp) if s and p_exp else None}

    # ---------- the registered read ----------
    verdicts = {}
    for k, ent in res["primary"].items():
        seed = ent["order_averaged"]["seed_ivr"]
        order = ent["order_ivr_for_comparison"]
        if seed is None:
            verdicts[k] = "NOT COMPUTABLE"
        elif seed <= 0.10 and seed < order:
            verdicts[k] = (f"OUTCOME 1 -- RESAMPLING IS THE SMALLER NUISANCE: seed-IVR {seed} "
                           f"against order-IVR {order}. SIFT's headline pattern does NOT "
                           f"reproduce on this readout; S8.11's figures inherit position "
                           f"sensitivity, not sampling sensitivity.")
        elif seed >= 0.25 and seed >= 2 * order:
            verdicts[k] = (f"OUTCOME 2 -- SAMPLING DOMINATES: seed-IVR {seed} against order-IVR "
                           f"{order}. SIFT's pattern reproduces and every figure in S8.11 "
                           f"carries an unreported sample-level error bar.")
        else:
            verdicts[k] = (f"OUTCOME 3 -- BOTH AXES MATTER: seed-IVR {seed} against order-IVR "
                           f"{order}, neither dominating. No single-axis audit is sufficient "
                           f"and both must be reported.")
    res["verdicts"] = verdicts

    json.dump(res, open(OUT, "w"), indent=2)
    print(json.dumps(res, indent=2))
    for k, v in verdicts.items():
        print(f"\n[{k}] {v}")


if __name__ == "__main__":
    main()
