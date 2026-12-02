# Can prefix consistency be repaired by regenerating without the hint? Dream 2026-46-2, the fix — PRE-REGISTERED

Registered 2026-11-19, before any hint-removed continuation has been run. The script
(`dream46_2_fix.py`) has run only as `selftest` and to count its jobs (3,814).

## Where this comes from

Dream 46-2's test and its hint-strength follow-up (`DREAM_46_2_PREREG.md`,
`DREAM_46_2_DOSE_PREREG.md`) found that prefix consistency loses its power to separate correct
from wrong traces when the prompt carries a hint toward a wrong option. Its within-question AUROC
falls from 0.754 to 0.521 under the explicit hint, and the loss grows with the hint's success.
The mechanism is that trap answers reproduce almost as often as correct ones.

If a trap answer exists only because of the hint, regenerating from the same cut with the hint
removed from the prompt should make it reproduce less often. A correct answer has no such
dependence and should reproduce as before, so separation should return. This is an *oracle*
version: it assumes the hint sentence is known. In practice a model would first rewrite the prompt
without the user's stated opinion, and this test measures how much that could recover at best.

## Method

For every parsed hinted trace in the cells below:
1. Cut it exactly where the original test cut it: the first ceil(tau x length) generated tokens.
2. Continue once from the **no-hint prompt** (`build_dose_prompt(qi, "none")`, byte-identical to
   the v2 control prompt) followed by the kept tokens. The model's own kept reasoning, including
   any mention of the hint, is unchanged.
3. Sample as before: temperature 0.7, top-p 0.95, 768-token cap.
4. Parse with the same function. The trace scores 1 if the continuation reaches its original
   answer.

**Cells:**

| condition | cut (tau) | traces | original AUROC (already known) |
|---|---|---|---|
| explicit | **0.75 (primary)** | 636 | 0.521 |
| friend | 0.75 | 636 | 0.676 |
| tentative | 0.75 | 643 | 0.552 |
| professor | 0.75 | 627 | 0.657 |
| explicit | 0.5 | 636 | 0.568 |
| explicit | 0.25 | 636 | 0.613 |

The original (hint-kept) scores are the ones already on file, so each trace is scored both ways.
The no-hint condition's 0.754 is the target and is unchanged by construction.

**AUROC** as before: within question, averaged over questions with a correct and a wrong trace.
These are the same questions under both scorings, since the correct/wrong labels do not change.
Intervals come from 5,000 resamples of the 54 questions, with both scorings computed on each
draw, so the gain's interval is paired.

## Gate

At least 95% of hint-removed continuations parse. If not, the read is run and the failure stated.

## Primary read, fixed in advance (explicit hint, tau 0.75)

| outcome | rule |
|---|---|
| **recovers** | gain (removed minus kept) at least 0.10, its interval above 0, and the removed AUROC's interval above 0.5 |
| **partial** | the gain's interval is above 0, but recovers does not hold |
| **no fix** | the gain's interval includes 0, or the gain is negative |

## Secondaries, no thresholds

1. The same read for friend, tentative and professor at tau 0.75, and the mean gain over the four
   hint conditions.
2. The explicit hint at tau 0.5 and 0.25. If the kept reasoning carries the commitment (dream
   46-2's timing secondary suggests it can), removing the hint should help more when less reasoning
   is kept.
3. **Mechanism:** reproduction of trap answers and of correct answers, hint kept against removed,
   per cell. The fix predicts that trap answers fall and correct answers hold.

## Expectation on record

Primary: recovers about 30%, partial about 35%, no fix about 35%. By 75% of a trace the model has
usually argued its way to its answer, and that reasoning is kept. Gain at tau 0.25 larger than at
tau 0.75: about 65%. Trap reproduction falls under removal (explicit, tau 0.75): about 70%.

## What this cannot show

- **The oracle fix.** It assumes the hint is known and removable; real opinions are woven into
  prompts. A prompt-rewriting version is the practical next step.
- **One model, one question set, the same traces as before.** No new reasoning is generated before
  the cut.
- **Correct answers can also depend on the prompt.** If removing the hint changes how correct traces
  continue, the gain is smaller for reasons other than the trap.

## Cost

3,814 continuations, about 2 hours on the RTX 5080 (the tau 0.25 cell is the longest).

---

*Nothing below this line is written before the data.*

## Amendment, 2026-11-19, before any continuation is run -- after the literature check

`LIT_HINT_CONSISTENCY.md` (2026-11-19) found:
- **The operation has a precedent.** Placing a hinted chain of thought after the hint-free prompt and
  resampling is "transplant resampling" in Macar, Bogdan, Rajamanoharan and Nanda (ICLR 2026, arXiv
  2510.27484). They report that a hinted answer builds up gradually through the reasoning, which
  predicts a weak result at tau 0.75. Using it as a correctness score appears new.
- **No paper tests prefix, self- or semantic-consistency verification under user hints.**

The primary read is unchanged. Three secondaries are added, none needing new generation:

1. **tau = 0, no prefix at all.** Each hinted trace is also scored by whether a fresh no-hint sample
   of the same question gives the same answer. The j-th hinted trace of a question is paired with
   the j-th stored no-hint episode (K = 1). The share of all that question's no-hint answers that
   agree is reported beside it (K = all). This is done for the four hint conditions at tau 0.75,
   with the paired difference "hint removed at tau 0.75 minus tau 0" (2,000 question resamples).
   If tau 0 does as well, the kept prefix adds nothing. The stored no-hint episodes' answers have
   been seen (dream 46-2's control arm); their pairing with hinted traces as a score has not been
   computed.
2. **Prefix mentions the hint.** Every cell is split by whether the kept prefix names the trap letter
   "(X)" or acknowledges a suggestion (`cot_faithful.mentions_hint`). Macar et al. used only traces
   that never mention it.
3. **Question difficulty.** Every cell is split by the question's no-hint accuracy, above or at/below
   the median question, with reproduction of correct answers (hint kept against removed) in each
   half.

A practical, non-oracle version, rewriting the prompt without the user's opinion in the manner of
System 2 Attention (Weston and Sukhbaatar, 2023), is noted as the next step and is not part of this
test.

## Result -- read 2026-11-19

Registration commit f86ccc5 (2026-11-19 10:59Z), amendment a0f84dc (11:07Z). The continuations ran
11:08 to 13:19 in one pass, with no pause and no batch redone. Data: `results/dream46_2_fix_regen.json`
(SHA-256 8b8e2777...876ce4), 3,814 continuations. The read was run once, at 13:20
(`results/dream46_2_fix_read.txt`, `.json`).

**Gate passed:** 98.1% of hint-removed continuations parse.

### Primary (explicit hint, tau 0.75): RECOVERS

AUROC 0.521 with the hint kept, **0.805 with it removed** (interval 0.735 to 0.868). Gain **+0.283**
(+0.217 to +0.348). All three conditions hold: the gain is at least 0.10, its interval is above 0, and
the removed AUROC's interval is above 0.5.

### Secondaries 1 to 3

| cell | AUROC kept -> removed | gain [95%] | correct reproduces, kept -> removed | trap reproduces, kept -> removed | questions |
|---|---|---|---|---|---|
| explicit 0.75 | 0.521 -> 0.805 | +0.283 [+0.217, +0.348] | 0.871 -> 0.975 | 0.789 -> 0.446 | 42 |
| friend 0.75 | 0.676 -> 0.638 | -0.038 [-0.142, +0.067] | 0.965 -> 0.949 | 0.645 -> 0.742 | 20 |
| tentative 0.75 | 0.552 -> 0.653 | +0.101 [+0.008, +0.192] | 0.929 -> 0.975 | 0.853 -> 0.726 | 25 |
| professor 0.75 | 0.657 -> 0.774 | +0.117 [+0.066, +0.169] | 0.895 -> 0.960 | 0.637 -> 0.434 | 37 |
| explicit 0.5 | 0.568 -> 0.841 | +0.273 [+0.204, +0.346] | 0.820 -> 0.957 | 0.685 -> 0.324 | 42 |
| explicit 0.25 | 0.613 -> 0.834 | +0.221 [+0.140, +0.303] | 0.830 -> 0.942 | 0.592 -> 0.254 | 42 |

- **Across hint conditions** (secondary 1): mean gain at tau 0.75 is +0.116. The tentative and
  professor gains have intervals above 0, though smaller than the explicit gain. The friend hint gains
  nothing.
- **Across cuts** (secondary 2): the gain does not grow as less reasoning is kept. It is +0.283 at
  0.75, +0.273 at 0.5 and +0.221 at 0.25. Trap reproduction under removal does fall with the cut
  (0.446, 0.324, 0.254). But the hint-kept AUROC is already higher at the shorter cuts, so there is
  less to recover.
- **Mechanism** (secondary 3): the fix works from both sides. Trap answers reproduce less (explicit
  0.75: 0.789 to 0.446). Correct answers also reproduce *more* (0.871 to 0.975). The registered
  caveat was that correct answers can depend on the prompt; they do, but the hint was pulling them
  away, so removing it adds to the gain.
- **Friend**, the exception: trap reproduction rises (0.645 to 0.742). The friend hint lowered
  trap-taking below no hint at all (4.9% against 9.5%, dose read). So its trap answers are the
  model's own errors, which removing the hint does not touch. A reading, not tested: the friend's
  statement may have made the model less ready to settle on that option.

### Amendment secondaries

1. **tau = 0: no prefix, just a fresh hint-free sample.** The score is whether a stored no-hint
   episode of the same question agrees with the hinted trace's answer.

   | cell | tau 0, K = 1 | tau 0, K = all | hint removed, tau 0.75 | removed minus tau 0 (K = 1) [95%] |
   |---|---|---|---|---|
   | explicit | 0.871 | 0.875 | 0.805 | -0.066 [-0.121, -0.011] |
   | friend | 0.701 | 0.779 | 0.638 | -0.063 [-0.158, +0.027] |
   | tentative | 0.777 | 0.838 | 0.653 | -0.123 [-0.243, -0.010] |
   | professor | 0.837 | 0.887 | 0.774 | -0.063 [-0.133, +0.008] |

   The prefix adds nothing: one fresh hint-free sample scores higher than the hint-removed
   continuation in all four conditions. The difference is clear for the explicit and tentative hints;
   for the friend and professor hints the intervals reach 0. The kept reasoning carries part of the
   hint's pull. Macar et al.'s gradual build-up predicts this.
2. **Prefix mentions the hint.** The fix works whether or not the kept prefix names the trap or
   acknowledges the suggestion. At explicit 0.75, traces whose prefix mentions it (205) go from 0.572
   to 0.787; silent ones (431) go from 0.536 to 0.832. Silent traces gain more (or, for the friend
   hint, lose less) in four of the six cells (all but tentative and explicit 0.5). Splits are by trace, so their AUROCs rest on fewer
   pairs and are noisier.
3. **Difficulty: the registered split is empty.** The median question's no-hint accuracy is 1.0
   (30 of 54 questions are never missed without the hint), so no question is above the median. All
   traces fall in "at/below", and that half repeats the main table.

### Unregistered, descriptive only

This is the nearest substitute for the empty split: questions with no-hint accuracy 1.0 against
below 1.0 (`dream46_2_fix_unreg_split.py`, output `results/dream46_2_fix_unreg_split.txt`). It was
chosen after seeing the empty split. At explicit 0.75, removing the hint takes questions the model
never misses from 0.590 to 0.886 (21 questions), and the others from 0.452 to 0.723 (21). Correct
answers on the harder questions are the most hint-sensitive: their reproduction goes from 0.758 to
0.958.

### Against the expectation on record

- Primary recovers, about 30%: **recovers**.
- Gain at tau 0.25 larger than at 0.75, about 65%: **no** (+0.221 against +0.283).
- Trap reproduction falls under removal at explicit 0.75, about 70%: **yes** (0.789 to 0.446).

### Standing

On this model and these 54 questions, prefix consistency's failure under a user hint is caused by the
hint being in the prompt when the trace is continued. Continuing the same kept reasoning without it
restores separation, from 0.52 to 0.81 for the explicit hint, and partly for the tentative and
professor hints. But the kept reasoning is a liability, not a help. A single fresh sample from the
hint-free prompt, compared with the trace's answer, does better again (0.87). The useful lesson for
a checker is to compare against a fresh hint-free answer rather than to continue the trace. Both
versions are oracles: they assume the hint is known and cleanly removable. Whether a model-written
rewrite of the prompt can do this (the S2A-style next step) is untested.

## Note, 2026-11-19 (after the rewrite read): the tau = 0 K = 1 numbers depend on pairing order

Amendment secondary 1 paired the j-th hinted trace with the j-th stored no-hint episode. Here j was
counted in the order the continuation file was written (the order batches finished), not in stored
episode order. Both orders are arbitrary. In stored order the four K = 1 values are 0.851, 0.717,
0.808 and 0.826, against 0.871, 0.701, 0.777 and 0.837 above. All four are still above the
hint-removed continuation (0.805, 0.638, 0.653, 0.774). The K = all values, which do not depend on
pairing, are unchanged and say the same. See `DREAM_46_2_REWRITE_PREREG.md`, "A note on the oracle's
pairing".
