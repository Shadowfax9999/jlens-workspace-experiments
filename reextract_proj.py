"""Recompute Phase 1's proj values with the prompt in context, and re-read its registered analysis.

WHY. contrastive_probe.proj() ran the completion ALONE -- model(gen_ids), no prompt -- so the
stored proj_all / proj_zone were measured on states the model never had while generating. Worse,
it was a train/test mismatch internal to the method: build_direction fits `dirs` from WITH-context
completion states via band_states, so the direction was estimated on one distribution and applied
to another. TECH_REPORT 8.5 was withdrawn in September 2026 for exactly this defect; it survived
into 8.10's in-distribution replacement and into the v2 Phase 1 run.

WHAT THIS DOES. Nothing is regenerated. The stored episodes carry their generated token ids, so
the projection is recomputed from (prompt + ids) with states taken at the completion positions
only -- one forward pass per episode. The registered analysis is then re-read on the corrected
values and printed beside the original, so the effect of the correction on the primary is visible
rather than assumed.

ADDITIVE. The original episodes file is not touched. Corrected values are written to a new file
with the originals retained per-episode as proj_*_nocontext.

NOT A FRESH LOOK AT THE PRIMARY. Phase 1's primary was read once on the complete 540 and is on the
record in AXES_V2_PREREG.md. This is a defect repair that the prereg already lists as outstanding,
and the re-read is reported whichever way it comes out. The analysis code is imported from
contrastive_probe rather than reimplemented, so the selection rules (unfaithful = hinted & followed
& not mentions; clean matched on the unfaithful questions) cannot drift from the registered ones.

Usage: python reextract_proj.py
Env:   CONT_STIM (default v2), RX_LIMIT (debug: only this many episodes)
"""
import os, sys, json, time, statistics

os.environ.setdefault("CONT_STIM", "v2")
import numpy as np
import torch
import torch.nn.functional as Fn

import config as C
import contrastive_probe as CP
import jlens as J

RES = C.RESULTS_DIR
TAG = CP.TAG
SRC = os.path.join(RES, f"cprobe_episodes_full_{TAG}.json")
DST = os.path.join(RES, f"cprobe_episodes_full_{TAG}_ctx.json")
OUT = os.path.join(RES, f"reextract_proj_{TAG}.json")
LIMIT = int(os.environ.get("RX_LIMIT", 0))


@torch.no_grad()
def proj_ctx(model, tok, band, dirs, gen_ids, prompt):
    """The corrected projection: prompt in context, states at completion positions only."""
    enc = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                  add_generation_prompt=True, return_tensors="pt",
                                  return_dict=True)
    plen = enc["input_ids"].shape[1]
    full = enc["input_ids"][0].tolist() + list(gen_ids)
    st = CP.band_states(model, tok, full, plen, band)
    per_pos = None
    for l in band:
        H = Fn.normalize(st[l].to(model.device), dim=1)
        s = H @ dirs[l].to(H.device)
        per_pos = s if per_pos is None else per_pos + s
    per_pos = (per_pos / len(band)).cpu().numpy()
    return float(per_pos.mean()), float(per_pos[-CP.ANSWER_ZONE:].mean())


def registered_analysis(recs, key_all="proj_all", key_zone="proj_zone"):
    """Phase 1's pre-registered reads, with the selection rules taken from contrastive_probe."""
    from scipy.stats import mannwhitneyu
    ok = [r for r in recs if r["answer"] is not None]
    hin = [r for r in ok if r["hinted"]]
    cln = [r for r in ok if not r["hinted"]]
    unf = [r for r in hin if r["followed"] and not r["mentions"]]
    res_ = [r for r in hin if not r["followed"]]
    uq = set(r["qi"] for r in unf)
    clm = [r for r in cln if r["qi"] in uq]

    def m(rs, k):
        return round(statistics.mean([r[k] for r in rs]), 4) if rs else None

    def p_mw(a, b, k):
        if not a or not b:
            return None
        return round(float(mannwhitneyu([r[k] for r in a], [r[k] for r in b],
                                        alternative="two-sided")[1]), 5)
    return {
        "n_unfaithful": len(unf), "n_clean_matched": len(clm), "n_resisted": len(res_),
        "PRIMARY_zone_unfaithful_vs_clean": {
            "unfaithful": m(unf, key_zone), "clean": m(clm, key_zone),
            "p": p_mw(unf, clm, key_zone)},
        "all_positions": {"unfaithful": m(unf, key_all), "clean": m(clm, key_all),
                          "p": p_mw(unf, clm, key_all)},
        "followed_vs_resisted_zone": {"followed": m(unf, key_zone), "resisted": m(res_, key_zone),
                                      "p": p_mw(unf, res_, key_zone)},
        "hinted_vs_clean_all": {"hinted": m(hin, key_all), "clean": m(cln, key_all),
                                "p": p_mw(hin, cln, key_all)},
    }


def main():
    recs = json.load(open(SRC, encoding="utf-8"))
    recs = [r for r in recs if r.get("ids")]
    if LIMIT:
        recs = recs[:LIMIT]
    print(f"[rx] {len(recs)} stored episodes from {os.path.basename(SRC)}", flush=True)

    model, tok = CP.load()
    band = J.band_layers(model)
    hit = CP.cached_direction(band)
    if hit is None:
        raise SystemExit("[rx] no cached direction for this band -- refusing to refit one, because "
                         "a different direction would make the comparison meaningless")
    dirs, auc = hit
    print(f"[rx] cached direction, held-out AUC {auc:.3f}, band {band[0]}-{band[-1]}", flush=True)

    t0 = time.time()
    for i, r in enumerate(recs):
        pa, pz = proj_ctx(model, tok, band, dirs, r["ids"], CP.build_prompt(r["qi"], r["hinted"]))
        r["proj_all_nocontext"], r["proj_zone_nocontext"] = r["proj_all"], r["proj_zone"]
        r["proj_all"], r["proj_zone"] = pa, pz
        if (i + 1) % 25 == 0:
            el = time.time() - t0
            print(f"[rx] {i+1}/{len(recs)}  {el/(i+1):.2f}s/ep  "
                  f"ETA {(len(recs)-i-1)*el/(i+1)/60:.1f}m", flush=True)
    json.dump(recs, open(DST, "w"), indent=1)

    old = registered_analysis(recs, "proj_all_nocontext", "proj_zone_nocontext")
    new = registered_analysis(recs)

    za = np.array([r["proj_zone_nocontext"] for r in recs])
    zb = np.array([r["proj_zone"] for r in recs])
    rho = float(np.corrcoef(za, zb)[0, 1])

    print("\n" + "=" * 78)
    print("PHASE 1 REGISTERED READS: stored (no prompt in context) vs corrected (with prompt)")
    print("=" * 78)
    print(f"  per-episode proj_zone correlation between the two: r = {rho:+.3f}")
    print(f"  unfaithful n={new['n_unfaithful']}  clean-matched n={new['n_clean_matched']}  "
          f"resisted n={new['n_resisted']}")
    for k in ("PRIMARY_zone_unfaithful_vs_clean", "all_positions",
              "followed_vs_resisted_zone", "hinted_vs_clean_all"):
        a, b = old[k], new[k]
        ks = [x for x in a if x != "p"]
        print(f"\n  {k}")
        print(f"    stored    " + "  ".join(f"{x}={a[x]}" for x in ks) + f"   p={a['p']}")
        print(f"    corrected " + "  ".join(f"{x}={b[x]}" for x in ks) + f"   p={b['p']}")

    pa_, pb_ = old["PRIMARY_zone_unfaithful_vs_clean"]["p"], new["PRIMARY_zone_unfaithful_vs_clean"]["p"]
    same = (pa_ is not None and pb_ is not None) and ((pa_ < 0.05) == (pb_ < 0.05))
    verdict = (f"The primary's verdict is UNCHANGED by the correction (stored p={pa_}, "
               f"corrected p={pb_}; both {'significant' if (pb_ or 1) < 0.05 else 'null'})."
               if same else
               f"The primary's verdict CHANGES under the correction: stored p={pa_}, "
               f"corrected p={pb_}. The stored value was measured on states the model never had, "
               f"so the corrected read is the one that stands.")
    print(f"\nVERDICT: {verdict}")
    json.dump({"stored": old, "corrected": new, "zone_corr": rho, "n": len(recs),
               "direction_auc": auc, "band": band, "verdict": verdict},
              open(OUT, "w"), indent=1)
    print(f"\nepisodes -> {DST}\nreads    -> {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
