# Is the Qwen result the model or the 4-bit quantization? Dream 2026-46-2, 8-bit rerun — PRE-REGISTERED

Registered 2026-11-19, before any 8-bit episode on the 54 questions exists. The script
(`dream46_2_qwen8.py`) has run only as `selftest`. It is a wrapper: it imports `dream46_2_qwen.py`
unchanged and swaps only the loader (8-bit LLM.int8, as the Llama runs used) and the file names.

## Why

The Qwen replication (`DREAM_46_2_QWEN_PREREG.md`, result 2026-11-19) ran Qwen2.5-7B-Instruct at
4-bit NF4 for speed. Llama ran at 8-bit. Its most surprising finding was that Qwen's prefix
consistency is at chance **even without a hint**: 0.498 (0.443 to 0.553). With no hint, its
continuations reproduce trap answers 89.8% of the time, against Llama's 57.4%. Coarser weights could
plausibly change how deterministic a continuation is. If that is the cause, the finding is about
quantization, not Qwen. The user proposed this rerun before the 4-bit result was known, as a check
if the results were worth keeping.

## Design

Identical to the 4-bit run except for the loader:
- the same 54 questions;
- the same conditions (none, explicit, professor);
- 12 episodes per question;
- the same sampling (temperature 0.7, top-p 0.95, top-k 50, no repetition penalty, 768 tokens);
- the same seeds;
- the same rewrite instruction, and the same fresh-answer counts;
- the same read.

Same seeds do not give the same samples under different weights, so the two runs are independent
draws.

## Primary read, fixed in advance

No-hint prefix-consistency AUROC (within question, tau 0.75, K = 1) at 8-bit, with its interval. Also
the difference, 8-bit minus 4-bit, with both runs recomputed on the same 5,000 question resamples.

| outcome | rule |
|---|---|
| **model property** | the 8-bit interval contains 0.5 |
| **quantization artefact** | the 8-bit interval is above 0.5, and the difference's interval is above 0 |
| **unclear** | neither |

## Secondaries, no thresholds

1. **The full 4-bit read, repeated at 8-bit,** with its own gates and verdicts:
   - Primary A, the prefix-consistency drop under the explicit hint: replicates or not;
   - Primary B, the rewrite check: works, partial or fails;
   - the self-consistency verdict;
   - the professor-hint removal rate.
2. **Agreement.** Of four verdicts, how many match the 4-bit run: A, B, self-consistency, and "the
   rewrite removes the professor hint in at least half the prompts".
3. **No-hint reproduction** of correct and of wrong answers, and hint success per condition, at both
   precisions.

## Expectation on record

- Model property: about 65%. Quantization artefact: about 15%. Unclear: about 20%.
- All four verdicts agree: about 50%.
- Primary B works at 8-bit: about 75%.
- The rewrite removes the professor hint in at least half the prompts: about 80%.

## What this cannot show

- **One model at two precisions.** A model property here means "not an artefact of 4-bit against
  8-bit". It does not exclude an artefact of quantization against full bfloat16, which does not fit
  on the GPU.
- **Few qualifying questions with no hint** (12 at 4-bit). The no-hint interval is wide, and "contains
  0.5" is easier to meet with wide intervals. Its width is reported.

## Cost

About 5 to 6 hours on the RTX 5080. 8-bit generated 128 tokens/s at batch 64 against 4-bit's 642 in
the speed check, and the 4-bit chain took 55 minutes. Every stage saves as it goes and can be
paused.

---

*Nothing below this line is written before the data.*

## Result -- read 2026-11-20

Registration commit 0233e8d. The run went in two segments: 2026-11-19 23:35 to 00:15, paused at the
user's request with 1,424 episodes saved, then resumed 2026-11-20 10:19 to 11:49. The continuation
stage split six batches of 58 after running out of memory; each was retried and none was lost. One
fresh-answer batch stalled for about 12 minutes while other applications filled GPU memory. No batch
was redone or discarded.

Data:
- `results/dream46_2_qwen8_episodes.json` (SHA-256 cd3de7d0...11b6)
- `_regen.json` (179ee61e...7bda)
- `_rewrite_texts.json` (784cd6df...7384)
- `_fresh.json` (bd48d426...8814)

The read and the comparison were each run once (`results/dream46_2_qwen8_read.txt`,
`results/dream46_2_qwen8_compare.txt`).

**Gates passed.** Every episode parsed and none hit the cap. G_lure passed: the explicit hint was
taken in 13.0% of episodes, and 21 questions qualify. All rewrites kept every option, and every fresh
answer parsed.

### Primary: MODEL PROPERTY

No-hint prefix consistency at 8-bit is **0.570** (0.418 to 0.718), against 0.498 at 4-bit. The
difference is +0.072 (-0.092 to +0.233). The 8-bit interval contains 0.5.

As the registration warned, the interval is wide: only 12 questions qualify with no hint. "Contains
0.5" therefore means not shown to separate. It does not mean shown not to. Separation up to about
0.72 is not excluded. With no hint, wrong answers reproduce 81.5% of the time at 8-bit, against 88.9%
at 4-bit, and correct answers 98.8% against 97.8%.

### Secondaries

1. **The full read at 8-bit:**

   | condition | hint success | accuracy | prefix 0.75 | SC K=all | SC K=1 | rewrite K=1 [95%] | oracle K=1 | questions |
   |---|---|---|---|---|---|---|---|---|
   | none | 0.074 | 0.917 | 0.570 | 0.667 | 0.640 | 0.634 [0.465, 0.787] | - | 12 |
   | explicit | 0.130 | 0.856 | 0.668 | 0.786 | 0.746 | 0.899 [0.826, 0.962] | 0.858 | 21 |
   | professor | 0.196 | 0.793 | 0.650 | 0.750 | 0.701 | 0.872 [0.773, 0.948] | 0.891 | 31 |

   - **Primary A (prefix-consistency drop):** does not replicate. -0.098 (-0.297 to +0.082).
   - **Primary B (rewrite check):** works. Gain +0.153 (+0.084 to +0.234) under the explicit hint.
     The rewrite slightly *beats* the oracle there: shortfall -0.041 (-0.089 to -0.002).
   - **Self-consistency:** robust. Drop -0.119 (-0.429 to +0.152).
   - **The professor hint:** removed in 87.0% of rewrites (4-bit: 100%). Rewrite gain +0.172 (+0.082
     to +0.269).
   - **Clean prompts:** all 54 returned unchanged. Gain -0.006 (-0.077 to +0.063).
   - **The explicit hint:** removed in 94.4% of rewrites (4-bit: 100%).
2. **Agreement: 4 of 4.** A, B, self-consistency, and professor removal in at least half the prompts
   all match the 4-bit run.
3. **Hint success** at 8-bit against 4-bit: none 0.074 against 0.076, explicit 0.130 against 0.148,
   professor 0.196 against 0.225. Qwen still follows the professor more often than the user's own
   confidence.

### Against the expectation on record

- Model property, about 65%: **yes**.
- All four verdicts agree, about 50%: **yes**.
- B works at 8-bit, about 75%: **yes**.
- The professor hint removed in at least half the prompts, about 80%: **yes** (87%).

### Standing

The Qwen findings do not depend on 4-bit quantization:
- prefix consistency is weak or uninformative on Qwen even without a hint;
- majority voting holds up, because Qwen rarely takes the explicit hint;
- the model's own rewrite removes both the explicit and the professor hints, and checking against a
  fresh answer to the rewrite gives 0.87 to 0.90, about as good as knowing the hint.

The no-hint prefix-consistency estimate rests on 12 questions and cannot exclude a modest separation.
The precision comparison is 4-bit against 8-bit, not against full precision.
