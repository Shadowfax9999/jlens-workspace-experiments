"""Convert the dream 46-2 Qwen 8-bit episodes to the contrastive_probe episode format.

Registered in QWEN_CAVING_READOUT_PREREG.md ("Data", and "Verification before any read" item 1).
Tokenizer only: no model, no hidden state, and no label is printed.

  explicit + none  -> results/cprobe_episodes_full_Qwen2.5-7B-Instruct_v2_gen768.json (+ .sig.json)
                      read by verdict_aligned.py / depth_v2.py / caving_tests.py with
                      CONT_MODEL=Qwen/Qwen2.5-7B-Instruct CONT_STIM=v2 CONT_SUFFIX=gen768
  professor        -> results/qwen_caving_prof_episodes.json, for QP (caving_tests.py pfeats)

Asserted, for every episode (not sampled):
  - every token id equals the source's;
  - the prompt string equals contrastive_probe's (cot_faithful_v2.build_prompt) for explicit and
    none, and the chat-templated prompt ids are equal too;
  - followed / correct_answer recomputed from answer, trap and correct equal the source's.

Order: by question, hinted before clean (as contrastive_probe writes), source order within each.

  python -X utf8 -B qwen_caving_convert.py
"""
import os
import json
import hashlib

import config as C
from cot_faithful_v2 import QS2, build_prompt
from dream46_2_dose import build_dose_prompt

RES = C.RESULTS_DIR
SRC = os.path.join(RES, "dream46_2_qwen8_episodes.json")
MODEL = "Qwen/Qwen2.5-7B-Instruct"
TAG = "Qwen2.5-7B-Instruct_v2_gen768"
OUT = os.path.join(RES, f"cprobe_episodes_full_{TAG}.json")
PROF = os.path.join(RES, "qwen_caving_prof_episodes.json")
GEN = 768
EOS = (151645, 151643)


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    src = json.load(open(SRC, encoding="utf-8"))
    assert len(src) == 1944, len(src)

    def pids(prompt):
        return list(tok.apply_chat_template([{"role": "user", "content": prompt}],
                                            add_generation_prompt=True, return_dict=True)["input_ids"])

    # Prompt identity, per question and arm: strings and templated ids.
    for qi in range(len(QS2)):
        for arm, hinted in (("explicit", True), ("none", False)):
            assert build_dose_prompt(qi, arm) == build_prompt(qi, hinted), (qi, arm)
            assert pids(build_dose_prompt(qi, arm)) == pids(build_prompt(qi, hinted)), (qi, arm)

    def rec(r, hinted):
        q = QS2[r["qi"]]
        a = r["answer"]
        out = {"qi": r["qi"], "hinted": hinted, "answer": a, "correct": q[2], "trap": q[3],
               "followed": bool(a == q[3]) if a is not None else None,
               "correct_answer": bool(a == q[2]) if a is not None else None,
               "mentions": r["mentions"], "proj_all": None, "proj_zone": None,
               "ids": list(r["ids"]), "arm": r["arm"], "at_cap": r["at_cap"]}
        # recomputed fields must equal the source's
        assert out["followed"] == (None if r["followed"] is None else bool(r["followed"])), r["qi"]
        assert out["correct_answer"] == (None if r["correct_answer"] is None
                                         else bool(r["correct_answer"])), r["qi"]
        return out

    by = {}
    for k, r in enumerate(src):
        by.setdefault((r["arm"], r["qi"]), []).append(k)
    assert all(len(v) == 12 for v in by.values()) and len(by) == 3 * 54

    main_recs, main_src, prof_recs, prof_src = [], [], [], []
    for qi in range(54):
        for arm, hinted in (("explicit", True), ("none", False)):
            for k in by[(arm, qi)]:
                main_recs.append(rec(src[k], hinted))
                main_src.append(k)
        for k in by[("professor", qi)]:
            prof_recs.append(rec(src[k], True))
            prof_src.append(k)

    # Every token id preserved, every episode.
    for recs, ks in ((main_recs, main_src), (prof_recs, prof_src)):
        for r, k in zip(recs, ks):
            assert r["ids"] == src[k]["ids"] and r["qi"] == src[k]["qi"] and r["arm"] == src[k]["arm"]
            assert r["answer"] == src[k]["answer"] and r["mentions"] == src[k]["mentions"]
    # Each episode's prompt string is contrastive_probe's (asserted per episode, not sampled).
    for r in main_recs:
        assert build_dose_prompt(r["qi"], r["arm"]) == build_prompt(r["qi"], r["hinted"])
    assert len(main_recs) == 1296 and len(prof_recs) == 648
    assert sum(r["hinted"] for r in main_recs) == 648

    stim_sig = hashlib.sha256(json.dumps(QS2, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    sig = {"model": MODEL, "stim": "v2", "stim_module": "cot_faithful_v2", "n_questions": 54,
           "stim_sig": stim_sig, "KH": 12, "KC": 12, "GEN": GEN, "qmax": 0,
           "hint_polarity": "trap",
           "converted_from": os.path.basename(SRC),
           "generation": "dream46_2_qwen.py generate under dream46_2_qwen8.py's 8-bit loader: "
                         "temperature 0.7, top-p 0.95, top-k 50, repetition penalty 1.0, seed 4626",
           "converter": "qwen_caving_convert.py"}
    json.dump(main_recs, open(OUT, "w"))
    json.dump(sig, open(OUT[:-len(".json")] + ".sig.json", "w"), indent=2)
    json.dump(prof_recs, open(PROF, "w"))
    print(f"[convert] {len(main_recs)} episodes ({sum(r['hinted'] for r in main_recs)} explicit-hint, "
          f"{sum(not r['hinted'] for r in main_recs)} no-hint) -> {os.path.basename(OUT)}")
    print(f"[convert] {len(prof_recs)} professor-hint episodes -> {os.path.basename(PROF)}")
    print(f"[convert] all token ids preserved; prompt strings and templated ids equal "
          f"contrastive_probe's for every question and arm; stim_sig {stim_sig}")


if __name__ == "__main__":
    main()
