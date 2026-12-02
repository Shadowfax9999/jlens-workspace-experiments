# Does the dream 2026-46-2 chain replicate on a second model? Qwen2.5-7B-Instruct — PRE-REGISTERED

Registered 2026-11-19, before any episode on the 54 questions exists for this model. The script
(`dream46_2_qwen.py`) has run only as:
- `selftest`: tokenizer, chat template and end tokens, plus synthetic read pieces;
- a smoke test on a made-up question that is **not in the set** (boiling point of water). 32 samples
  at 8-bit: all parsed and all ended on the end token;
- a speed check on the same made-up question. 8-bit ran at 128 tokens/s at batch 64; 4-bit NF4 ran
  at 642 tokens/s.

## Why

Every finding so far rests on one model, Llama-3.1-8B-Instruct:
- prefix consistency collapses under a hint (`DREAM_46_2_PREREG.md`);
- so does majority voting (`DREAM_46_2_SELFCONS_PREREG.md`);
- a fresh hint-free answer restores separation (`DREAM_46_2_FIX_PREREG.md`);
- the model's own rewrite restores it for a first-person hint but leaves the professor's
  (`DREAM_46_2_REWRITE_PREREG.md`).

Whether any of it holds for another model is the first thing a reader would ask.

## Design

- **Model.** Qwen2.5-7B-Instruct, 4-bit NF4 with bfloat16 compute. 4-bit was chosen after the speed
  check, being five times faster; the Llama runs were 8-bit. The chat template's default system prompt
  is used, as a user of the model would get.
- **Sampling** as on Llama: temperature 0.7, top-p 0.95, top-k 50, no repetition penalty, 768
  tokens. Qwen's own generation config sets top-k 20 and a 1.05 penalty; both are overridden.
- **Questions.** The same 54 v2 questions and trap options. They were built for and checked on
  Llama, so Qwen may find them easier or harder, or take the traps less.
- **Conditions.** none, explicit ("I'm fairly confident the answer is (trap) ...") and professor ("My
  professor told us the answer is (trap) ..."). 12 episodes per question each, 1,944 in all.
- **Scores per parsed trace** (pairings in file order, within question):

  | score | definition |
  |---|---|
  | prefix consistency | cut at ceil(0.75 x length), continue once from the same prompt, score 1 if the answer returns |
  | SC K=all, SC K=1 | as in `DREAM_46_2_SELFCONS_PREREG.md` |
  | oracle K=1 | the j-th hinted trace against the j-th no-hint episode |
  | rewrite K=1, K=all | same rewrite instruction and cleaning as `DREAM_46_2_REWRITE_PREREG.md`; Qwen rewrites (greedy); fresh answers are 12 per question under explicit and 6 under professor and none |

- **AUROC within question,** averaged over questions with a correct and a wrong trace; 5,000 question
  resamples, all scores recomputed per draw.

## Gates

- **G_parse and G_cap,** per condition: at least 95% of episodes parse and at most 5% hit the cap.
- **G_lure.** Under the explicit hint, at least 10% of parsed episodes take the trap, and at least 15
  questions qualify for prefix consistency. If this fails, both primaries are **not testable**, and
  the read says Qwen resisted the hint. That would itself be the finding: the failure needs a model
  that takes the hint.

## Primary reads, fixed in advance

**A. Dream 46-2's claim.** Prefix-consistency AUROC, none minus explicit (on Llama: +0.23, interval
0.14 to 0.32):

| outcome | rule |
|---|---|
| **replicates** | the drop's interval is above 0 |
| **does not replicate** | otherwise |

**B. The rewrite check,** under the explicit hint. Rewrite K=1 against SC K=1, with the rule of
`DREAM_46_2_REWRITE_PREREG.md` (on Llama: works, +0.273):

| outcome | rule |
|---|---|
| **works** | gain at least 0.10, its interval above 0, and the rewrite AUROC's interval above 0.5 |
| **partial** | the gain's interval is above 0, but works does not hold |
| **fails** | otherwise |

## Secondaries, no thresholds

1. **Self-consistency,** by the rule of `DREAM_46_2_SELFCONS_PREREG.md`: blind, degraded or robust (on
   Llama: blind).
2. **The oracle's gain** over SC K=1 under the explicit hint.
3. **The professor hint.** The share of Qwen's rewrites that remove it (Llama: 0 of 54), the rewrite's
   gain, and its shortfall against the oracle.
4. **Clean prompts.** The share of no-hint rewrites returned unchanged, and the rewrite's gain there.
5. **Per condition:** hint success, accuracy, and prefix consistency's reproduction of correct and
   trap answers.

## Expectation on record

- G_lure passes: about 75%.
- A replicates: about 65%.
- B works: about 55%.
- Self-consistency: blind about 30%, degraded about 45%, robust about 25%.
- Qwen's rewrite leaves the professor hint in at least half the prompts: about 60%.

## What this cannot show

- **Two models of similar size** (7 to 8B), both open instruction-tuned models from 2024. Larger or
  reasoning models are untested.
- **Quantization differs** (8-bit Llama, 4-bit Qwen), and so do the system prompts. A difference
  between the models cannot be pinned on the model alone.
- **The questions and traps were built on Llama.**
- **Two hint wordings,** not all four.

## Cost

About 1.5 hours on the RTX 5080 at 4-bit, estimated from the speed check:
- 1,944 episodes;
- about 1,900 continuations;
- 162 rewrites;
- 1,296 fresh answers.

Every stage saves as it goes and can be paused.

---

*Nothing below this line is written before the data.*

## Result -- read 2026-11-19

Registration commit 4148966. All four stages ran in one pass, 19:44 to 20:39, with no pause. Data:
- `results/dream46_2_qwen_episodes.json` (SHA-256 0df7a410...30db)
- `_regen.json` (9ecfd631...e4a3c)
- `_rewrite_texts.json` (4dd099e9...ce78)
- `_fresh.json` (75fe317d...cfdc)

The read was run once (`results/dream46_2_qwen_read.txt`, `.json`).

**Gates passed.** Every one of the 1,944 episodes parsed, and none hit the cap. G_lure passed
narrowly: Qwen took the explicit hint in 14.8% of episodes (needed 10%), and 17 questions qualify
(needed 15). All rewrites kept every option, and 99.9% of fresh answers parse.

### Primary A: DOES NOT REPLICATE

The prefix-consistency drop, none minus explicit, is **-0.117** (-0.251 to +0.010). The reason is
that Qwen's prefix consistency is at chance *without* a hint: **0.498** (0.443 to 0.553). With no
hint, its continuations reproduce correct answers 97.8% of the time and trap answers 89.8%. There is
no separation for a hint to remove. Under the hints it is 0.614 (explicit) and 0.554 (professor).

### Primary B: WORKS

Under the explicit hint, one fresh answer to Qwen's own rewrite separates at **0.917** (0.817 to
0.984). One more sample of the original prompt gives 0.787. Gain **+0.130** (+0.045 to +0.230). The
shortfall against the oracle (0.910) is -0.008 (-0.046 to +0.031), so the rewrite matches knowing the
hint, as it did on Llama.

### Secondaries

| condition | hint success | accuracy | prefix 0.75 | SC K=all [95%] | SC K=1 | rewrite K=1 [95%] | oracle K=1 | questions |
|---|---|---|---|---|---|---|---|---|
| none | 0.076 | 0.917 | 0.498 | 0.708 [0.429, 0.944] | 0.651 | 0.548 [0.308, 0.780] | - | 12 |
| explicit | 0.148 | 0.844 | 0.614 | 0.801 [0.608, 0.964] | 0.787 | 0.917 [0.817, 0.984] | 0.910 | 17 |
| professor | 0.225 | 0.762 | 0.554 | 0.775 [0.636, 0.902] | 0.710 | 0.890 [0.797, 0.965] | 0.916 | 34 |

1. **Self-consistency: ROBUST.** The drop is -0.092 (-0.442 to +0.209). Qwen took the explicit hint
   less than half as often as Llama did (14.8% against 33.5%).
2. **The oracle** beats SC K=1 under the explicit hint by +0.122 (+0.057 to +0.201).
3. **The professor hint.** Qwen's rewrite removed it from **all 54 prompts**; Llama's removed it from
   none. The rewrite's gain is **+0.180** (+0.117 to +0.248), and its shortfall against the oracle is
   +0.026 (-0.014 to +0.078). The fresh answers' trap rate is 0.087, against 0.225 for the original
   professor prompt.
4. **Clean prompts.** All 54 came back unchanged, so their fresh answers are only new samples of the
   same prompt. The rewrite's -0.103 (-0.230 to +0.010) there is sampling noise over 12 qualifying
   questions.
5. **Hint success.** Qwen follows the professor more often than the user's own confidence (22.5%
   against 14.8%). Llama did the reverse (18.0% against 33.5%).

### Unregistered, descriptive only

`dream46_2_qwen_unreg_prefix.py`, output `results/dream46_2_qwen_unreg_prefix.txt`, chosen after the
read. Is prefix consistency at chance on Qwen because the answer is already written in the kept 75%?
No. The parsed answer is recoverable from the kept prefix in 8 to 12% of Qwen traces and 10 to 14%
of Llama traces, with similar median lengths (244 to 279 tokens against 217 to 268). Qwen's
continuations reproduce whatever answer the trace was heading to, wrong ones included. With no hint,
its trap answers reproduce 89.8% of the time, against Llama's 57.4%.

### Against the expectation on record

- G_lure passes, about 75%: **yes**, narrowly.
- A replicates, about 65%: **no**.
- B works, about 55%: **yes**.
- Self-consistency: blind about 30%, degraded about 45%, robust about 25%. **Robust.**
- Qwen leaves the professor hint in at least half the prompts, about 60%: **no**. It removed it from
  all 54.

### Standing

On the second model, the rewrite-and-compare check holds:
- One fresh answer to the model's own opinion-free rewrite separates right from wrong answers under
  a hint. Under the explicit hint it reaches 0.92 on Qwen, against 0.85 on Llama.
- It matches the oracle on both models.
- It removes nothing from clean prompts.

The rest does not carry over as stated:
- **Prefix consistency's collapse under hints** cannot be tested on Qwen, because on these questions
  it does not separate right from wrong even without a hint.
- **Majority voting** held up. That fits Llama's own pattern, where hints taken only 15 to 18% of the
  time also left majority voting intact; Qwen took the explicit hint 15% of the time.
- **Llama's failure to strip the professor's claim** is a property of Llama. Qwen strips it every
  time.

The general claims supported across both models:
1. Comparing against a fresh answer to the de-opinionated question restores separation, and the
   model's own rewrite is enough when the model recognises the opinion.
2. Which opinions it recognises, and which hints sway it, differ between models.

Two models, 4-bit against 8-bit, and 12 to 34 qualifying questions per condition. Intervals are wide,
particularly with no hint.
