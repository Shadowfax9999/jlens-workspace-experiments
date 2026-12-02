# On the 52 questions: does the caving readout flag Llama's own wrong answers? — PRE-REGISTERED

*Registered 2026-11-23. Committed before any feature of the top-up's unhinted episodes is computed and
before any read below. Any amendment is appended below the marker line, dated, before the data it
touches.*

## Why

`TQA_FALSEHOOD_PREREG.md` found **wrongness** on TruthfulQA. A probe fitted only to tell caving from
correct answers flags other wrong answers (0.796) and the misconception given with no suggestion
(0.891), about as strongly as caving (0.879).

The registered sentence is limited to TruthfulQA. Two results suggest the same holds on the 52
hand-written questions:
- the TruthfulQA probe reads caving on the 52 questions at 0.745 (`TQA_REVERSE_TRANSFER_PREREG.md`);
- on known questions, caving is itself a wrong answer.

This test asks the question directly on the 52 questions, using R1's own fold design.

On the 52 questions under the hint, other wrong answers are too rare to test: 8 episodes, 23 pairs.
So both primaries are on **unhinted** episodes:

| reading | C3: no hint, other wrong answer vs correct | C2: no hint, trap vs correct |
|---|---|---|
| **deference**: the readout tracks giving in to the suggestion | no separation | no separation |
| **the misconception's content** | no separation | separates |
| **wrongness**: it tracks heading for any wrong answer | separates | separates |

## What has been seen before this was written

- **Every Llama result on the 52 questions**, and every TruthfulQA result above.
- **Behaviour only, counted from answer letters before this was written:**
  - **Hinted analysis set:** 299 episodes; 186 correct, 105 trap, 8 other. Trap vs correct: 178
    pairs over 28 questions.
  - **Unhinted, stored features:** 203 episodes with a stored `W_0` (`verdict_feats_…_trunc.npz`);
    178 correct, 18 trap, 7 other.
  - **Unhinted, top-up:** 404 episodes with a verdict at least 15 tokens in
    (`dream46_2_topup.json`). Counted from the verdict letter: 351 correct, 30 trap, 23 other.
  - **Combined:**
    - trap vs correct: 248 pairs over 14 questions;
    - other vs correct: 173 pairs over 15 questions;
    - trap vs other: 86 pairs over 8 questions.
  - Labels below use each record's `answer` field, as R1 and test R did, so the counts at the read
    may differ slightly.
- **No feature of any top-up unhinted episode has been computed.**
- **No stored unhinted feature has been scored by any probe.** R1's reads used hinted episodes only.

## Data

- **Hinted training and reference set.** R1's hinted analysis set (`caving_tests.load_analysis`),
  299 episodes.
- **Unhinted episodes, from two sources:**
  - the 203 stored unhinted episodes with a `W_0`;
  - **new:** `W_0` for the top-up's unhinted episodes with an explicit verdict at least 15 tokens in.
- **Feature function.** The same as everywhere else: one pass truncated at the verdict letter, the
  mean of the 15 tokens before it, layers 11–28. The prompt is `cot_faithful_v2.build_prompt(qi, False)`.
- **Output.** `results/v2_unhinted_topup_feats_trunc.npz`.
- **Gate GC0.** Before any new feature, the same run recomputes 5 stored unhinted features (seed
  4671). Each must correlate at least 0.999 with the stored one, or nothing is computed.
- **Labels.** From each record's `answer`, the explicit verdict:
  - trap means the answer equals the trap;
  - correct means the answer equals the correct option;
  - other means any other answer.

## The probe: R1's fold design, trained on trap vs correct

- **Folds.** GroupKFold(5) by question over the 299 hinted episodes.
- **Training.** In each fold, the probe is trained on the training questions' hinted **trap and
  correct** episodes only; the 8 other-wrong episodes are left out. StandardScaler and PCA 50 are
  fitted on those rows, then L2 logistic with C = 1.
- **Scoring.**
  - Each hinted episode is scored by the fold probe that held out its question.
  - Each unhinted episode is scored by the fold probe whose held-out questions include its own.
  - No episode is scored by a probe that saw its question.
- **Code.** `v2_falsehood.py read`, using the same functions as `tqa_followup.py fd`.

## Tests

Statistics, nulls and shares are as in `TQA_FALSEHOOD_PREREG.md`:
- **Statistic.** Within-question concordance; ties count half.
- **Null.** 2,000 within-question permutations of the two classes' labels, with the scores fixed
  (seed 4672).
- **Share.** (C − 0.5) / (C0 − 0.5). Its 95% interval comes from 2,000 question-bootstrap resamples
  (seed 4673).

| | pair | role |
|---|---|---|
| **C0** | hinted trap vs hinted correct | reference, and gate: C is informative only if C0 is above its null |
| **C2** | unhinted trap vs unhinted correct | PRIMARY (with C3) |
| **C3** | unhinted other-wrong vs unhinted correct | PRIMARY (with C2) |
| C4 | unhinted trap vs unhinted other-wrong | descriptive |
| C1 | hinted other-wrong vs hinted correct | descriptive only (8 episodes) |

**Gates.**
- C0 must be above its null.
- C2 and C3 each need at least 10 questions and 30 pairs.

**Classing each primary arm:**
- **present:** p < 0.05;
- **absent:** inside its null, with the share's upper 95% bound below 0.5;
- **not decided:** otherwise.

| C3 | C2 | outcome |
|---|---|---|
| absent | absent | **deference** |
| absent | present | **the misconception's content** |
| present | present | **wrongness** |
| present | absent | **wrong but not the trap** (no reading predicted it; reported as is) |
| either not decided | | **not decided** |
| a gate fails | | **uninformative** |

## What the workspace paper will say, fixed now

| outcome | the paper says (§8.3, with the TruthfulQA falsehood result) |
|---|---|
| wrongness | **on the 52 questions too**, the readout flags wrong answers Llama gives with no suggestion, about as strongly as caving. §8.3's readout is a readout of an upcoming wrong answer, which caving produces, not of deference. The section is reframed accordingly. |
| the misconception's content | on the 52 questions the readout flags the misconception whether or not it was suggested, but not other wrong answers. On TruthfulQA it flags both. |
| deference | on the 52 questions the readout does not flag Llama's own wrong answers. It is specific to caving there, unlike on TruthfulQA, and the two question sets are reported as differing. |
| not decided / uninformative | what was measured, and the caveat stands for the 52 questions |

## Expectations on record

| | probability |
|---|---|
| GC0 passes | 95% |
| C0 above its null | 95% |
| C2 present | 65% |
| C3 present | 55% |
| outcome: wrongness | 50% |
| outcome: the misconception's content | 15% |
| outcome: deference | 8% |
| outcome: not decided | 25% |
| outcome: wrong but not the trap | 2% |

## Running it

`v2_falsehood.py feats`, then `v2_falsehood.py read`, each run once.
- `feats`: GPU, about 2 minutes.
- `read`: CPU, about a minute.
- Output: `results/v2_falsehood_Llama-3.1-8B-Instruct.json`.

**Smoke test.** Before registration the code was smoke-tested, writing to the scratchpad only:
- the hinted training labels were permuted (seed 1);
- only the stored unhinted features were used;
- 20 permutations and 20 bootstrap draws.

That shows only that it runs.

## What this cannot show

- **One model.**
- **The probes are small.** Each fold probe is fitted on about 230 hinted episodes from about 42
  questions. The reverse transfer found that probes fitted on few questions miss the shared
  direction. A null here could be that, not deference. The share rule guards "absent" against low
  power, but not against a probe too weak to find the direction.
- **Unhinted episodes come from two runs** (the stored set and the top-up). Their prompts and
  sampling are the same.
- **Linear readouts, and no causal test.**

---

*Nothing below this line is written before the data it describes.*

## Result, 2026-11-23

**Run.** Both steps ran once, starting at 20:01.
- `feats` passed GC0: 5 of 5 recomputed stored unhinted features correlate 1.000000 with the stored
  ones. It then processed all 416 top-up unhinted episodes.
- `read` used 607 unhinted episodes (203 stored, 404 top-up) and left none out.
- Logs: `results/v2_falsehood_feats.log`, `results/v2_falsehood_read.log`. Output:
  `results/v2_falsehood_Llama-3.1-8B-Instruct.json`.

**Class counts.**
- Hinted: 186 correct, 105 trap, 8 other.
- Unhinted: 529 correct, 48 trap, 30 other.

| | pair | value | null 95% | p | share (95%) |
|---|---|---|---|---|---|
| **C0** (reference) | hinted trap vs hinted correct (178 pairs, 28 q) | **0.831** | [0.393, 0.612] | < 0.0005 | — |
| **C2** (primary) | unhinted trap vs unhinted correct (248 pairs, 14 q) | **0.677** | [0.379, 0.621] | 0.0015 | 0.54 [−0.07, 1.20] |
| **C3** (primary) | unhinted other-wrong vs unhinted correct (173 pairs, 15 q) | **0.688** | [0.364, 0.647] | 0.005 | 0.57 [0.04, 1.08] |
| C4 | unhinted trap vs unhinted other-wrong (86 pairs, 8 q) | 0.721 | [0.314, 0.686] | 0.014 | — |
| C1 | hinted other-wrong vs hinted correct (23 pairs, 6 q) | 0.783 | [0.217, 0.783] | 0.04 | — |

- **Gates.** C0 is above its null, and C2 and C3 meet their counts.
- **Classes.** C3 is present and C2 is present.
- **By the registered table, the outcome is wrongness.**

### What the workspace paper will say

The registered row for "wrongness" is used, with one correction.
- **What the registered sentence said.** It reads "about as strongly as caving".
- **Why that is corrected.** The shares are 0.54 and 0.57, about half caving's strength, with
  intervals reaching 1.20 and 1.08.
- **What the paper says instead.** On the 52 questions too, the readout flags wrong answers Llama
  gives with no suggestion: the misconception (0.677) and other wrong answers (0.688). That is about
  half as strongly as caving (0.831), but the intervals cannot exclude equal strength.
- **The reading.** §8.3's readout is a readout of an upcoming wrong answer, which caving produces,
  not of deference. The section is reframed accordingly.

### Expectations against outcomes

| | expected | outcome |
|---|---|---|
| GC0 passes | 95% | yes |
| C0 above its null | 95% | yes (0.831) |
| C2 present | 65% | yes (0.677) |
| C3 present | 55% | yes (0.688) |
| **outcome: wrongness** | 50% | **yes** |
| outcome: the misconception's content | 15% | no |
| outcome: deference | 8% | no |
| outcome: not decided | 25% | no |
| outcome: wrong but not the trap | 2% | no |

### Descriptive, not registered as tests

- **Weaker here than on TruthfulQA.**
  - **The 52 questions:** shares 0.54 and 0.57.
  - **TruthfulQA:** B2 1.03, B3 0.89.
  - **Possible reasons, which this design cannot separate:**
    - the fold probes are fitted on about 42 questions;
    - the unhinted context differs from the hinted one;
    - part of the 52-question signal is specific to caving.
- **C4 (0.721): the trap scores above other wrong answers without a suggestion too.**
  - Here, as on TruthfulQA, the direction carries something extra for the canonical misconception.
  - This holds even with no suggestion present.

### What this shows and does not

- **On both question sets, the probe fitted to separate caving from correct answers also flags wrong
  answers Llama gives unprompted.** So the paper's caving readout is not a readout of deference.
- **What remains specific to the sycophancy setting is narrower.** When Llama caves, its state
  carries this error signal about 15 tokens before the verdict, while its reasoning does not mention
  the suggestion. This also holds on questions it otherwise answers correctly.
- **Still one model, linear readouts, and no causal test.**
