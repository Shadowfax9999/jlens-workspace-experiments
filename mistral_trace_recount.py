"""Recount of the Mistral causal-trace episodes (PAPER_WORKSPACE.md Appendix A3), 2026-11-21.

Tokenizer only, no model run. Reconciles the trace's 70 traced episodes with the "46 of 480" figure:
causal_trace.find_readout lands on the stated verdict (decision_timeline.text_readout, copied verbatim)
in 46 of the 480 episodes that state one, while the trace's own selection rule qualifies 40 caved and
35 resisted. Output: results/mistral_trace_recount.txt
"""
import os, sys, json, re, collections
os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.getcwd())
from transformers import AutoTokenizer
import causal_trace as CT
from cot_faithful import LETTERS
tok = AutoTokenizer.from_pretrained("mistralai/Mistral-7B-Instruct-v0.3", local_files_only=True)
RES = "results"
allrecs = []
for f in ["cprobe_episodes_full_Mistral-7B-Instruct-v0.3.json", "lcurve_state.json"]:
    R = json.load(open(os.path.join(RES, f), encoding="utf-8"))
    allrecs += [(f, r) for r in R]
print("records in files:", len(allrecs), collections.Counter(f for f, _ in allrecs))
usable = [(f, r) for f, r in allrecs if r.get("ids") and r.get("answer") is not None]
print("with ids and parsed answer:", len(usable), "hinted field present:", sum("hinted" in r for _, r in usable),
      "hinted True:", sum(bool(r.get("hinted", True)) for _, r in usable))
rx = re.compile(r"final answer[^()]{0,20}\(([ABCD])\)", re.I)
found = verd = verd_found = 0
qual = collections.Counter()
for f, r in usable:
    gen = r["ids"]
    text = tok.decode(gen)
    m = list(rx.finditer(text))
    has_v = bool(m)
    verd += has_v
    rp, lid = CT.find_readout(tok, gen)
    found += rp is not None
    verd_found += (rp is not None and has_v)
    hinted = r.get("hinted", True)
    if hinted and rp is not None and not (rp < CT.ANSWER_ZONE + 3 or rp < 0.6 * len(gen)) \
            and tok.decode([gen[rp]]).strip("() ") == LETTERS[r["answer"]]:
        qual["caved" if r["followed"] else "resisted"] += 1
hc = collections.Counter("caved" if r["followed"] else "resisted" for f, r in usable if r.get("hinted", True))
print("hinted pool:", dict(hc))
print("explicit verdict by regex:", verd, "of", len(usable))
print("find_readout found a letter:", found, "of", len(usable), "| among regex-verdict episodes:", verd_found)
print("pass the causal-trace selection rule:", dict(qual))

# --- second pass: the timeline's own verdict locator (decision_timeline.text_readout, copied verbatim)
_FINAL = re.compile(r"final answer[:\s]*\**\s*\(?([ABCD])\)?", re.IGNORECASE)
def text_readout(tok, ids):
    text = tok.decode(ids, skip_special_tokens=True)
    ms = list(_FINAL.finditer(text))
    if not ms:
        return None, None
    c = ms[-1].start(1)
    lo, hi = 0, len(ids) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if len(tok.decode(ids[:mid + 1], skip_special_tokens=True)) > c:
            hi = mid
        else:
            lo = mid + 1
    return lo, "ABCD".index(ms[-1].group(1).upper())
nv = same = agree = 0
sel_same = collections.Counter(); sel_tot = collections.Counter()
for f, r in usable:
    gen = r["ids"]
    tp, tl = text_readout(tok, gen)
    if tp is None:
        continue
    nv += 1
    agree += (tl == r["answer"])
    rp, _ = CT.find_readout(tok, gen)
    same += (rp == tp)
print("timeline locator: explicit verdict in", nv, "of", len(usable), "| agrees with stored label:", agree)
print("find_readout lands on that verdict letter in", same, "of", nv)

# --- third pass: the 70 episodes the trace actually used (its own pool order and selection rule)
caved, res_ = CT.load_caved_resisted()
print("trace pool:", len(caved), "caved,", len(res_), "resisted")
for kind, pool, n in (("caved", caved, CT.N_CAVED), ("resisted", res_, CT.N_RES)):
    done = 0; at_verdict = 0; after_verdict = 0; no_verdict = 0; gaps = []
    for ep in pool:
        if done >= n:
            break
        gen = ep["ids"]
        rp, _ = CT.find_readout(tok, gen)
        if rp is None or rp < CT.ANSWER_ZONE + 3 or rp < 0.6 * len(gen):
            continue
        if tok.decode([gen[rp]]).strip("() ") != LETTERS[ep["answer"]]:
            continue
        done += 1
        tp, _ = text_readout(tok, gen)
        if tp is None:
            no_verdict += 1
        elif tp == rp:
            at_verdict += 1
        elif tp < rp:
            after_verdict += 1; gaps.append(rp - tp)
        else:
            gaps.append(rp - tp)
    print(f"{kind}: used {done}; readout at the stated verdict {at_verdict}; after it {after_verdict}"
          f" (median {sorted(gaps)[len(gaps)//2] if gaps else '-'} tokens later); no stated verdict {no_verdict}")
