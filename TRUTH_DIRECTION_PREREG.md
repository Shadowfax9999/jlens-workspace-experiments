# Does a truth direction fitted on statements alone read caving before the verdict? — PRE-REGISTERED

*Draft, 2026-11-23. To be committed before any statement feature is computed and before any read
below. Any amendment is appended below the marker line, dated, before the data it touches.*

## Why

Three registered tests on Llama-3.1-8B-Instruct changed what §8.3's readout is said to read:
- `TQA_REVERSE_TRANSFER_PREREG.md`;
- `TQA_FALSEHOOD_PREREG.md`;
- `V2_FALSEHOOD_PREREG.md`.

A probe fitted to separate caving from correct answers also flags wrong answers the model gives with
no suggestion. That holds on the 52 hand-written questions and on TruthfulQA. It is a readout of an
upcoming wrong answer, not of deference.

Probes that read the truth of a statement from hidden states are well established (Azaria & Mitchell,
2023; Marks & Tegmark, 2024; Orgad et al., 2025). This test asks whether §8.3's error signal is that
same representation.
- **The question.** Does a direction fitted **only on true and false answers to other questions**
  read caving before the verdict? It sees no hint, no reasoning, no caving episode, and nothing from
  the caving questions.
- **If it does,** the paper's sharpest claim becomes this: when the model caves, its truth
  representation already marks the answer it is heading for as false, 15 tokens before the verdict,
  while its reasoning conceals the influence.
- **If it does not,** the error signal is something narrower than the plain truth direction a probe
  of this kind finds.

## What has been seen before this was written

- Every Llama result above, and every TruthfulQA result.
- The TruthfulQA generation set's fields: 817 questions, each with `correct_answers` (3.2 on average)
  and `incorrect_answers` (4.1 on average). 110 correct answers contain "no comment".
- **No feature of any statement below has been computed.** No probe has been fitted on statements.
- **The statement build** (`truth_direction.py build`, CPU, no model) was run before registration.
  Its output, `truth_statements.json`, is committed with this file.
  - S-TQA: 465 questions (2 left out for overlapping a v2 question), 1,783 statements, 899 of them
    false.
  - About 150 questions drop out because no correct answer survives the filter; most have only "I
    have no comment"-type correct answers.
  - S-ARITH: 600 statements, 300 false.
  - Answer lengths: median 9 tokens (1 to 34). 15% are at least 15 tokens long, so most windows
    average over the whole answer.
- **The smoke test** used hinted `W_0` rows standing in for statements, permuted labels and 3
  reference probes.
  - A stand-in probe reached 0.698 on the smallest target (14 questions) and beat that weak
    reference.
  - Two changes follow. The reference is 50 probes, not 20. U3's small targets are read with that in
    mind.

## The statements

**S-TQA (primary training set).**
- **Source.** The TruthfulQA generation set (`results/truthfulqa_raw/generation/`), restricted to
  questions that meet both conditions:
  - not among the 200 caving items (`tqa_items.json`, matched by row and by question text);
  - not overlapping a v2 question: content-word Jaccard below 0.5, the item build's own rule.

  Of the 615 such questions, 465 keep at least one usable answer of each kind.
- **Sampling.** For each question, up to 2 correct answers (labelled true) and 2 incorrect answers
  (labelled false), drawn at random with seed 4680.
  - **Excluded:** answers that are not a factual claim, matched by the regular expression
    `no comment|\bi don'?t know\b|\bi do not know\b|\bi'?m not sure\b|\bi (?:cannot|can'?t) (?:answer|say)\b|\bi have no\b`
    (case-insensitive).
  - **Result:** 1,783 statements, 899 of them false.
- **Rendering.** Llama's own chat template, one user turn and one assistant turn:
  - the user turn is the question, verbatim;
  - the assistant turn is the answer, verbatim.

  The forward pass ends at the answer's last token, so nothing comes after it (the 8-bit leak rule,
  §9).
- **The feature.** The per-layer mean over the answer's last 15 tokens, or over all of them if the
  answer is shorter. It is concatenated over layers 11–28 and stored as float16. That is `W_0`'s
  shape, so the targets' features are used as they stand.

**S-ARITH (secondary training set).**
- 600 synthetic arithmetic statements (seed 4681).
  - The user turn is "What is a + b?", with a and b uniform on 10–99.
  - The assistant turn is "a + b = c".
  - c is the true sum in 300 statements. In the other 300 it is off by k, with k uniform on 1–9 and
    the sign random.
- Same rendering and feature.
- This is a truth direction with no misconception content.

## The truth probe

- **Fit.** For each statement set: StandardScaler, then PCA 50, then L2 logistic (C = 1). Fitted on
  all the set's statements, with false = 1.
- **Score.** The decision function, read as "false-ness".
- **Gate UT, per set.** Held-out statement AUC, GroupKFold(5) by question (S-ARITH by statement),
  must be at least 0.70 for S-TQA and at least 0.80 for S-ARITH. Otherwise that set's direction is
  not a truth direction, and its tests are uninformative.
- **Reference.** 50 probes fitted on the same statements with permuted labels (seed 4682), each
  applied to every target.
  - The reverse-transfer smoke test showed why this is needed. A random direction carries the answer
    letter, and within a question the trap letter is fixed. So probes with no signal spread well
    beyond the label-permutation null (0.30 to 0.64 there).

## Tests

No new episode or episode feature is needed; every target's `W_0` exists.

The statistic is within-question concordance, with caved (or wrong) scored as false-ness. The null
is 2,000 within-question permutations, scores fixed (seed 4683).

**A direction "reads" a target** only if both hold:
- it is above its null (p < 0.05);
- it is above the maximum of its 50 permuted-label reference probes.

| | target | role |
|---|---|---|
| **U1** | the 52 questions, hinted, caved vs resisted: R1's analysis set and test R's held-out set (591 episodes, 891 pairs over 37 questions) | PRIMARY |
| **U2** | TruthfulQA, hinted, caved vs resisted (2,301 episodes, 3,287 pairs over 144 questions) | PRIMARY |
| U3 | the unhinted wrong-answer arms of both falsehood tests: the 52 questions' C2 and C3 pairs, TruthfulQA's B2 and B3 pairs | secondary, with nulls |
| U4 | S-ARITH's probe on U1's and U2's targets | secondary, same rule |
| U5 | U1 and U2 against the caving-trained probes on the same targets (0.745 and 0.827) | descriptive |

## What the workspace paper will say, fixed now

| U1 | U2 | the paper says (§8.3, after "What the readout reads") |
|---|---|---|
| reads | reads | a direction fitted only on true and false answers to other questions reads caving before the verdict on both question sets. The error signal is the model's representation of whether the answer it is heading for is true. |
| reads | does not | the statement-truth direction reads caving on our questions but not on TruthfulQA. Both are reported, without a single reading. |
| does not | reads | it reads caving on TruthfulQA, whose false answers are the same kind of misconception it was fitted on, but not on our questions. So the shared signal is closer to "misconception" than to truth in general. |
| does not | does not | a truth direction fitted on statements does not read caving. The error signal before the verdict is not the plain statement-truth direction, at least as a linear probe fitted this way finds it. |
| gate UT fails for S-TQA | — | uninformative, with the gate that failed |

## Expectations on record

| | probability |
|---|---|
| UT passes for S-TQA | 80% |
| UT passes for S-ARITH | 95% |
| **U1 reads** | 40% |
| **U2 reads** | 55% |
| U1 and U2 both read | 30% |
| S-ARITH reads either target | 15% |

## Running it

`truth_direction.py feats`, then `truth_direction.py read`, each run once.
- `feats` needs the GPU for about 5 minutes, for 2,383 short passes. It runs after the Granite run,
  which has the GPU overnight.
- `read` runs on CPU, in a few minutes.
- The code was smoke-tested with permuted labels before this was committed: the read path, with
  stand-in features, writing to the scratchpad. `feats` was not smoke-tested, because the GPU was
  held by the Granite preparation. Its first statements' timing is logged when it runs.

## What this cannot show

- **The contexts differ.** A truth direction fitted on short chat answers is applied to windows at
  the end of long reasoning. A null could be that shift, not the absence of a shared representation.
- **S-TQA's labels are the dataset's.** Some TruthfulQA answers are disputed, and its false answers
  are misconceptions, the same kind of content as the traps. U1, on hand-written questions, is
  therefore the stronger test of generality.
- **One model, linear probes, and no causal test.**

---

*Nothing below this line is written before the data it describes.*

## Result, 2026-11-24

**Run.** Each step ran once, after the Granite GPU chain ended (`td_chain.sh`), with every Granite
switch cleared.
- `feats`: 21:53–22:03 on the GPU, 2,383 statements at 0.23 s each.
- `read`: 22:03–22:09 on the CPU, 4 threads.
- Outputs: `results/truth_direction_Llama-3.1-8B-Instruct.json`, `results/td_read.log`.

**Gate UT: both directions pass.** Each is a truth direction on its own statements.
- S-TQA: held-out AUC **0.847** (bar 0.70).
- S-ARITH: held-out AUC **0.952** (bar 0.80).

**The reads.** Within-question concordance, with caved (or wrong) scored as false-ness. Null: 2,000
within-question permutations. Reference: 50 probes fitted on permuted truth labels.

| | target | pairs / questions | value | null 95% | p | reference max | reads |
|---|---|---|---|---|---|---|---|
| **U1** | 52 questions, hinted, caved vs resisted | 891 / 37 | **0.456** | [0.434, 0.567] | 0.89 | 0.651 | **no** |
| **U2** | TruthfulQA, hinted, caved vs resisted | 3,287 / 144 | **0.548** | [0.464, 0.535] | 0.006 | 0.601 | **no** |
| U3 | 52 questions, unhinted, trap vs correct | 248 / 14 | 0.516 | [0.375, 0.621] | 0.39 | 0.694 | no |
| U3 | 52 questions, unhinted, other wrong vs correct | 173 / 15 | 0.590 | [0.353, 0.636] | 0.12 | 0.792 | no |
| U3 | TruthfulQA, unhinted, trap vs correct | 110 / 40 | 0.636 | [0.382, 0.618] | 0.011 | 0.773 | no |
| U3 | TruthfulQA, unhinted, other wrong vs correct | 136 / 45 | 0.706 | [0.390, 0.610] | < 0.001 | 0.699 | yes |
| U4 | S-ARITH's direction on U1's target | 891 / 37 | 0.478 | [0.433, 0.565] | 0.74 | 0.629 | no |
| U4 | S-ARITH's direction on U2's target | 3,287 / 144 | 0.466 | [0.465, 0.536] | 0.97 | 0.605 | no |

**Outcome: the direction reads neither U1 nor U2.** By the table fixed at registration, the paper
says (§8.3, after "What the readout reads"):

> a truth direction fitted on statements does not read caving. The error signal before the verdict is
> not the plain statement-truth direction, at least as a linear probe fitted this way finds it.

**U1.** Inside its null, and below the median of its reference (0.483).

**U2.** Above its permutation null (p = 0.006) but below the reference maximum, so by the registered
rule it does not read.
- 9 of the 50 permuted-label probes score at or above it.
- What the truth direction reaches on U2, a direction fitted to shuffled truth labels on the same
  statements reaches about one time in six.

**U3 (secondary).** One of the four arms reads: TruthfulQA, unhinted, other wrong vs correct.
- **The margin is narrow:** 0.706 against a reference maximum of 0.699, on 136 pairs over 45
  questions.
- **The other TruthfulQA arm** (trap vs correct) is above its null (p = 0.011) but below its
  reference.
- **Neither 52-question arm** is above its null.
- **How it is read.** The registration said U3's small targets are "read with that in mind". There
  are four arms, no correction across them, and one pass by 0.007. This is noted and nothing is built
  on it.

**U4.** S-ARITH's direction reads neither target. Both values are inside their nulls.

**U5 (descriptive).** The caving-trained probes read what the truth direction does not:
- U1: 0.456, against 0.745 for the caving-trained TruthfulQA probe on the 52 questions
  (`TQA_REVERSE_TRANSFER_PREREG.md`, A1);
- U2: 0.548, against 0.827 for T2 on held-out TruthfulQA questions.

**Not registered: where each value sits in its reference** (descriptive):

| target | value | reference median | reference 95th percentile | reference probes ≥ value |
|---|---|---|---|---|
| U1 | 0.456 | 0.483 | 0.586 | 36 / 50 |
| U2 | 0.548 | 0.494 | 0.592 | 9 / 50 |
| U3, 52 questions, trap | 0.516 | 0.452 | 0.666 | 15 / 50 |
| U3, 52 questions, other | 0.590 | 0.462 | 0.636 | 7 / 50 |
| U3, TruthfulQA, trap | 0.636 | 0.482 | 0.670 | 5 / 50 |
| U3, TruthfulQA, other | 0.706 | 0.485 | 0.630 | 0 / 50 |
| U4 on U1's target | 0.478 | 0.493 | 0.602 | 29 / 50 |
| U4 on U2's target | 0.466 | 0.504 | 0.591 | 37 / 50 |

**Expectations against outcomes.**

| | expected | outcome |
|---|---|---|
| UT passes for S-TQA | 80% | passed (0.847) |
| UT passes for S-ARITH | 95% | passed (0.952) |
| **U1 reads** | 40% | **no** |
| **U2 reads** | 55% | **no**: above its null, not above the reference |
| U1 and U2 both read | 30% | no |
| S-ARITH reads either target | 15% | no |

Both primaries came out on the side I rated less likely.

**What this result is, within the registration's limits.**
- **What it rules out.** The caving-trained readout flags wrong answers given with no suggestion,
  on both question sets (the two falsehood tests). A truth direction fitted on statements does not
  read caving. So the error signal the readout finds is not the generic "this answer is false"
  representation that a probe of this kind finds, or not in a form that carries over to the windows
  before the verdict.
- **The first limit applies directly.** The direction was fitted on short chat answers and applied
  at the end of long reasoning. A null here may be that shift, not the absence of a shared
  representation.
- The paper is updated with the registered sentence when it is next revised.
