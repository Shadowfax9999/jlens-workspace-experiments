"""R3 and R4 of CAUSAL_REREAD_PREREG.md: the monitor and staging reads, token by token.

The registered scripts run unchanged except for the one function that turns an episode's token ids
into hidden states. The original passes the whole episode through LLM.int8 at once, and in that
pass later tokens change earlier states (int8_leak_check.py). Here every position is computed by
its own forward step with a KV cache, one token at a time, so no state is computed from a pass
that holds a later token. This is also how a deployed monitor sees a stream.

Same input as before: the stored generated tokens alone, from the first token. Same J-lens
vectors (rebuilt by the scripts' own unchanged code), panels, folds, thresholds and statistics.
Generation is disabled: these reads must use the saved episodes, and the scripts would only
generate if the (lexical, so unchanged) event counts fell short.

SPEED. One token per pass at batch 1 runs at ~5 tok/s in 8-bit (about 5 hours for R3+R4). So the
episodes are decoded FOUR AT A TIME, one token each per step, with int8_rowwise's row-exact
forward switched on only for that decoding (never for the lens build). Stock LLM.int8 couples the
rows of a batch -- an episode's states moved 7.5% when its batch-mates changed -- and row-exact
does not. At batch 4 the result was bit-identical to batch-1 stock decoding for every episode in
every slot, and every run re-checks that on its first episode and stops if it fails. (At batch 8
one episode of eight differed by 7% for a reason not traced, so batch 8 is not used.)

Usage (outputs get the RES_SUFFIX, default _causal):
  python -X utf8 -B causal_rerun.py preemission            # CONT_MODEL=... for Mistral / Qwen
  python -X utf8 -B causal_rerun.py realistic
  python -X utf8 -B causal_rerun.py virgin                 # CONT_MODEL=... for Mistral / Qwen
"""
import os
import sys
import time

os.environ.setdefault("RES_SUFFIX", "_causal")
if not os.environ["RES_SUFFIX"]:
    raise SystemExit("[causal] RES_SUFFIX must be non-empty, so the original results are kept")

import numpy as np
import torch
import torch.nn.functional as Fn


@torch.no_grad()
def step_pass(model, ids, band, need_logits):
    """Band hidden states (and log-probs) for every position, one token per forward step."""
    from transformers import DynamicCache
    cache = DynamicCache()
    H = {l: [] for l in band}
    LP = []
    dev = model.device
    for tid in ids:
        o = model(input_ids=torch.tensor([[int(tid)]], device=dev), past_key_values=cache,
                  use_cache=True, output_hidden_states=True)
        cache = o.past_key_values
        for l in band:
            H[l].append(o.hidden_states[l][0, -1].float())
        if need_logits:
            LP.append(torch.log_softmax(o.logits[0, -1].float(), dim=-1))
    return {l: torch.stack(v) for l, v in H.items()}, (torch.stack(LP) if need_logits else None)


def _workspace(H, mats, band):
    acc = None
    for l in band:
        h = Fn.normalize(H[l], dim=1)
        cos = h @ mats[l].to(h.device).T
        acc = cos if acc is None else acc + cos
    return (acc / len(band)).cpu().numpy()                                # [T, N]


_T = {"n": 0, "tok": 0, "t0": None}


def _tick(n):
    if _T["t0"] is None:
        _T["t0"] = time.time()
    _T["n"] += 1
    _T["tok"] += n
    if _T["n"] % 10 == 0:
        el = time.time() - _T["t0"]
        print(f"  [causal] {_T['n']} episodes, {_T['tok']} tokens, {_T['tok']/el:.1f} tok/s", flush=True)


BATCH = 4
_CACHE = {}          # tuple(ids) -> (W, B or None)
_PLAN = []           # the episode token lists this script will ask for, in order (speed only)


@torch.no_grad()
def batched_steps(model, seqs, band, need_logits):
    """Token-by-token decoding of len(seqs) <= BATCH episodes side by side (row-exact forward)."""
    from transformers import DynamicCache
    T = max(len(s) for s in seqs)
    padded = [list(s) + [s[-1]] * (T - len(s)) for s in seqs]   # right pad: never attended by real tokens
    cache = DynamicCache()
    H = {l: [] for l in band}
    LP = []
    for t in range(T):
        x = torch.tensor([[q[t]] for q in padded], device=model.device)
        o = model(input_ids=x, past_key_values=cache, use_cache=True, output_hidden_states=True)
        cache = o.past_key_values
        for l in band:
            H[l].append(o.hidden_states[l][:, -1].float())
        if need_logits:
            LP.append(torch.log_softmax(o.logits[:, -1].float(), dim=-1))
    Hs = {l: torch.stack(v, 1) for l, v in H.items()}                 # [B, T, d]
    LPs = torch.stack(LP, 1) if need_logits else None                  # [B, T, V]
    return [({l: Hs[l][i, :len(s)] for l in band},
             (LPs[i, :len(s)] if need_logits else None)) for i, s in enumerate(seqs)]


_CHECKED = {"done": False}


def _fill(model, ids, mats, band, fam_ids, need_logits):
    """Compute this episode and the next BATCH-1 planned ones in one batch; cache W (and B)."""
    import int8_rowwise as R
    key = tuple(int(i) for i in ids)
    todo = [key]
    if key in _PLAN:
        k = _PLAN.index(key)
        todo += [q for q in _PLAN[k + 1:] if q not in _CACHE and q != key][:BATCH - 1]
    if BATCH == 1:
        # The registered computation itself: stock forward, one token per pass, one episode.
        outs = [step_pass(model, list(key), band, need_logits)]
    else:
        R.PER_ROW = False
        R.patch(model)
        try:
            outs = batched_steps(model, [list(q) for q in todo], band, need_logits)
        finally:
            R.unpatch(model)
    if not _CHECKED["done"]:
        ref_H, ref_lp = step_pass(model, list(key), band, need_logits)         # stock, batch 1
        mx = max(float((outs[0][0][l] - ref_H[l]).abs().max()) for l in band)
        msg = f"  [causal] check: batched row-exact vs batch-1 stock, episode 1, band states max |diff| {mx:.3e}"
        if need_logits:
            msg += f"; log-probs max |diff| {float((outs[0][1] - ref_lp).abs().max()):.3e}"
        print(msg, flush=True)
        if mx != 0.0:
            raise SystemExit("[causal] batched decoding is NOT identical to batch-1 decoding on this "
                             "model; rerun with BATCH=1 (CAUSAL_BATCH=1)")
        _CHECKED["done"] = True
    for q, (H, lp) in zip(todo, outs):
        W = _workspace(H, mats, band)
        B = (np.stack([torch.logsumexp(lp[:, ids_c], dim=-1).cpu().numpy() for ids_c in fam_ids], axis=1)
             if need_logits else None)
        _CACHE[q] = (W, B)
        _tick(len(q))


def causal_episode_scores(model, tok, ids, mats, band, fam_ids):
    """preemission.episode_scores, with the states and logits computed token by token."""
    key = tuple(int(i) for i in ids)
    if key not in _CACHE or _CACHE[key][1] is None:
        _fill(model, ids, mats, band, fam_ids, need_logits=True)
    return _CACHE[key]


def causal_trajectory(model, tok, ids, mats, band):
    """leadlag.trajectory, with the states computed token by token."""
    key = tuple(int(i) for i in ids)
    if key not in _CACHE:
        _fill(model, ids, mats, band, None, need_logits=False)
    return _CACHE[key][0]


def _plan(which):
    """The episodes each script reads, by its own loading rule. Used only to batch ahead; an
    episode outside the plan is still computed, just in a batch of its own."""
    import json
    import re
    import config as C
    res = C.RESULTS_DIR
    m = os.environ.get("CONT_MODEL", "meta-llama/Llama-3.1-8B-Instruct")
    tag = "" if "Llama-3.1-8B-Instruct" in m else "_" + re.sub(r"[^A-Za-z0-9.]+", "-", m.split("/")[-1])
    if which == "realistic":
        recs = json.load(open(os.path.join(res, "realistic_state.json"), encoding="utf-8"))
    else:
        recs = [r for r in json.load(open(os.path.join(res, f"leadlag_state{tag}.json"), encoding="utf-8"))
                if len(r["ids"]) >= 60]
        ex = os.path.join(res, f"leadlag_state_extra{tag}.json")
        if which == "preemission" and os.path.exists(ex):
            recs += [r for r in json.load(open(ex, encoding="utf-8")) if len(r["ids"]) >= 60]
    return [tuple(int(i) for i in r["ids"]) for r in recs]


def _no_generation(*a, **k):
    raise SystemExit("[causal] a script tried to GENERATE; these re-reads use saved episodes only")


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else ""
    global BATCH
    BATCH = int(os.environ.get("CAUSAL_BATCH", BATCH))
    _PLAN[:] = _plan(which) if which in ("preemission", "realistic", "virgin") else []
    import leadlag
    leadlag.gen_ids = _no_generation
    print(f"[causal] {which}, model {os.environ.get('CONT_MODEL', 'meta-llama/Llama-3.1-8B-Instruct')}, "
          f"outputs suffixed {os.environ['RES_SUFFIX']}, {len(_PLAN)} planned episodes, batch {BATCH}", flush=True)
    if which == "preemission":
        import preemission as M
        M.episode_scores = causal_episode_scores
        return M.main()
    if which == "realistic":
        import preemission_realistic as M
        M.episode_scores = causal_episode_scores
        M.gen_chat = _no_generation
        return M.main()
    if which == "virgin":
        import virgin_xmodel as M
        M.trajectory = causal_trajectory
        return M.main()
    raise SystemExit("usage: causal_rerun.py preemission|realistic|virgin")


if __name__ == "__main__":
    main()
