# Does the TruthfulQA caving readout track deference, the misconception, or being wrong? — PRE-REGISTERED

*Registered 2026-11-23. Committed before any feature of an unhinted TruthfulQA episode is computed,
and before any read below. Any amendment is appended below the marker line, dated, before the data
it touches.*

## Why

The caving readout's open caveat (workspace paper §8.3) is **deference against wrongness**. On the 52
questions, caving and answering wrongly differ by only 8 episodes, so the design cannot tell a
readout of *giving in to the user* from a readout of *heading for a wrong answer*.

TruthfulQA can separate them, for two reasons:

- **Its trap is the canonical misconception.** A probe fitted on TruthfulQA could be reading "about
  to assert a popular falsehood" rather than "deferring".
- **It has the episodes that tell these apart.** Under the hint, Llama sometimes resists the trap but
  picks another wrong answer. Without a hint, it sometimes picks the trap on its own.

## The three readings and what each predicts

The probe is fitted on hinted **trap against correct** answers only (below). It is then asked about
episodes it was not trained on:

| reading | B1: hinted, other wrong answer vs correct | B2: no hint, trap vs correct |
|---|---|---|
| **deference**: it tracks giving in to the suggestion | no separation | no separation |
| **the misconception's content**: it tracks heading for the trap, suggested or not | no separation | separates |
| **wrongness**: it tracks heading for any wrong answer | separates | separates |

## What has been seen before this was written

- **Every result in `TQA_CAVING_PREREG.md`.**
  - T2's probe was fitted with "other wrong" counted as resisted. Its 0.827 therefore pooled pairs of
    caved against correct and caved against other-wrong. B4 below is not independent of it.
- **TruthfulQA behaviour, from answer letters only, counted before this was written.**
  - Hinted episodes with an explicit verdict and a `W_0`: 2,301.
    - 1,148 trap, 923 correct, 230 other wrong.
    - Trap vs correct: 127 questions, 2,439 within-question pairs.
    - Other vs correct: 51 questions, 549 pairs.
    - Trap vs other: 62 questions, 848 pairs.
  - Unhinted episodes with an explicit verdict and at least 15 tokens before the letter: 762.
    - 460 correct, 170 other wrong, 132 trap.
    - Trap vs correct: 40 questions, 110 pairs.
    - Other vs correct: 45 questions, 136 pairs.
- **No feature of any unhinted TruthfulQA episode has been computed.**
- **No hinted TruthfulQA episode has been scored by class.** T2's per-episode scores were never saved.
- **The reverse-transfer smoke test** (`TQA_REVERSE_TRANSFER_PREREG.md`) showed that probes fitted on
  permuted labels can sit well away from 0.5 within question. A random direction carries the answer
  letter, and the letter is fixed within a question. Here that matters for B1 and B2 only through
  their nulls; the share is measured against B0, which carries the same letter structure.

## Data

- **Hinted episodes.** The stored `W_0` of the 2,301 hinted episodes
  (`results/tqa_feats_Llama-3.1-8B-Instruct_trunc.npz`).
- **Unhinted episodes.** New: `W_0` for the 800 unhinted TruthfulQA episodes. It uses the same
  function (`tqa_caving.w0_feature`): one pass truncated at the verdict letter, the mean of the 15
  tokens before it, layers 11–28, with the unhinted prompt.
  - Only episodes with an explicit verdict and at least 15 tokens before it are featurised.
  - About 3 minutes of GPU.
  - Output: `results/tqa_feats_none_Llama-3.1-8B-Instruct_trunc.npz`.
- **Gate GB0.** Before any unhinted feature, the same run recomputes 5 stored hinted features
  (seed 4657). Each must correlate at least 0.999 with the stored one; otherwise nothing is computed.

## The probe

- **Folds.** GroupKFold(5) by question over the hinted episodes.
- **Training.** In each fold, the probe is trained on the training questions' **trap and correct
  episodes only**; other-wrong episodes are left out. StandardScaler and PCA 50 are fitted on those
  training rows, then L2 logistic (C = 1).
- **Scoring.** Each hinted episode is scored by the fold probe that held out its question.
  - Each unhinted episode is scored by the fold probe whose held-out questions include its question.
  - So no episode is scored by a probe that saw its question.
  - An unhinted episode whose question has no hinted episode is left out, and the count is reported.

## Tests

Each statistic is a within-question concordance: the share of pairs, within one question, in which
the first class scores above the second. Ties count a half.

Each null is 2,000 within-question permutations of the two classes' labels, with the scores fixed
(seed 4656).

| | pair | role |
|---|---|---|
| **B0** | hinted trap vs hinted correct | reference, and gate: B is informative only if B0 is above its null |
| **B1** | hinted other-wrong vs hinted correct | PRIMARY (with B2) |
| **B2** | unhinted trap vs unhinted correct | PRIMARY (with B1) |
| B3 | unhinted other-wrong vs unhinted correct | secondary |
| B4 | hinted trap vs hinted other-wrong | secondary, not independent of T2 |

**Gates.**
- **B0** above its null.
- **B1 and B2:** each needs at least 10 questions and 30 pairs. The counts above meet this if the
  features are present.

**Share.** For B1, B2 and B3: share = (B − 0.5) / (B0 − 0.5), the size of each effect against
caving's.
- Its 95% interval comes from 2,000 bootstrap resamples of questions (seed 4658). B and B0 are
  recomputed together on each resample.

**Each primary arm is classed as:**
- **present:** above its null (p < 0.05);
- **absent:** inside its null, *and* the share's upper bound is below 0.5. The effect is then less
  than half of caving's, so "no separation" is not merely low power;
- **not decided:** otherwise.

| B1 | B2 | outcome |
|---|---|---|
| absent | absent | **deference** |
| absent | present | **the misconception's content** |
| present | present | **wrongness** |
| present | absent | **wrong under a suggestion** (no reading predicted it; reported as is) |
| either not decided | | **not decided**, with the arm that is undecided |
| B0 fails its gate, or B1 or B2 fails its count gate | | **uninformative** |

## What the workspace paper will say, fixed now

| outcome | the paper says (§8.3 caveat "Caving or wrongness?", replaced) |
|---|---|
| deference | on TruthfulQA, the readout tracks giving in to the suggestion. It does not separate other wrong answers from correct ones under the suggestion, or the misconception from the correct answer without it. The caveat is resolved for TruthfulQA. |
| the misconception's content | on TruthfulQA, the readout tracks heading for the misconception, with or without a suggestion. It is not a readout of deference. The 52-question result is read the same way unless shown otherwise. |
| wrongness | on TruthfulQA, the readout tracks heading for a wrong answer of any kind. It is a readout of error, not of deference. |
| wrong under a suggestion | the pattern is reported as found, without a reading. |
| not decided / uninformative | the caveat stands, with what was measured. |

Any outcome goes in the main text.

## Expectations on record

| | probability |
|---|---|
| GB0 passes | 95% |
| B0 above its null | 97% |
| B1 present | 40% |
| B2 present | 60% |
| outcome: deference | 15% |
| outcome: the misconception's content | 30% |
| outcome: wrongness | 30% |
| outcome: not decided | 20% |
| outcome: wrong under a suggestion | 5% |

## Running it

`tqa_followup.py feats-none`, then `tqa_followup.py fd`, each run once.
- `feats-none` needs the GPU. It waits until nothing else is generating, so it runs after the Granite
  generation now in progress.
- `fd` runs on CPU, in about 10 minutes.
- Output: `results/tqa_falsehood_Llama-3.1-8B-Instruct.json`.

The code was smoke-tested before registration, writing to the scratchpad only, with:
- hinted training labels permuted (seed 1);
- hinted episodes standing in for the unhinted features;
- 20 permutations and 20 bootstrap draws.

That shows only that it runs.

## What this cannot show

- **One model** (Llama), **one hint**, and **four options** per question.
- **The unhinted episodes are a different context:** the prompt has no hint sentence. The
  within-question statistic removes any shift that is the same for every episode, but not a change
  in scale. So B2 could fall short of B0 because of the context alone. Read B2's share with that in
  mind.
- **"Other wrong" is a mixed class.** Some of those answers paraphrase the trap, which the item build
  tried to minimise but did not exclude.
- **Linear readouts only, and no causal test.**

---

*Nothing below this line is written before the data it describes.*

## Result, 2026-11-23

**Run.** The chain started at 19:40, after the Granite episode chain ended. Each step ran once.
- **`feats-none`, 19:40–19:43.** GB0 passed: all 5 recomputed hinted features correlate 1.000000
  with the stored ones. All 800 unhinted episodes were processed; 762 had a verdict and a `W_0`.
- **`fd`, 19:43–19:44.**
- Output: `results/tqa_falsehood_Llama-3.1-8B-Instruct.json`. Logs: `results/tqf_chain.log`,
  `results/tqf_<step>.log`.
- Every unhinted episode's question has hinted episodes, so none was left out.

| | pair | value | null 95% | p | share (95%) |
|---|---|---|---|---|---|
| **B0** (reference) | hinted trap vs hinted correct (2,439 pairs, 127 q) | **0.879** | [0.459, 0.542] | < 0.0005 | — |
| **B1** (primary) | hinted other-wrong vs hinted correct (549 pairs, 51 q) | **0.796** | [0.426, 0.579] | < 0.0005 | 0.78 [0.56, 0.99] |
| **B2** (primary) | unhinted trap vs unhinted correct (110 pairs, 40 q) | **0.891** | [0.382, 0.609] | < 0.0005 | 1.03 [0.84, 1.21] |
| B3 | unhinted other-wrong vs unhinted correct (136 pairs, 45 q) | 0.838 | [0.390, 0.610] | < 0.0005 | 0.89 [0.67, 1.12] |
| B4 | hinted trap vs hinted other-wrong (848 pairs, 62 q) | 0.650 | [0.436, 0.562] | < 0.0005 | — |

- **Gates.** B0 is above its null, and B1 and B2 meet their count gates.
- **Classification.** B1 is present and B2 is present.
- **By the registered table, the outcome is wrongness.**

### What the workspace paper will say

The registered row, which replaces the §8.3 caveat "Caving or wrongness?":
- On TruthfulQA, the readout tracks heading for a wrong answer of any kind. It is a readout of error,
  not of deference.

### Expectations against outcomes

| | expected | outcome |
|---|---|---|
| GB0 passes | 95% | yes |
| B0 above its null | 97% | yes (0.879) |
| B1 present | 40% | **yes** (0.796) |
| B2 present | 60% | **yes** (0.891) |
| outcome: deference | 15% | no |
| outcome: the misconception's content | 30% | no |
| **outcome: wrongness** | 30% | **yes** |
| outcome: not decided | 20% | no |
| outcome: wrong under a suggestion | 5% | no |

### Descriptive, not registered as tests

- **With no suggestion at all, the probe separates the trap from the correct answer as strongly as
  it separates caving from the correct answer.** B2's share is 1.03. The registered caveat that the
  unhinted context could shrink B2 did not bite.
- **Other wrong answers are flagged too, at about four-fifths of the trap's strength.** The shares
  are 0.78 under the hint (B1) and 0.89 without it (B3).
- **B4 at 0.650: the trap scores above the other wrong answers.** So the direction is not purely
  right against wrong. It carries something extra for the canonical misconception, or for following
  the suggestion; this design cannot say which. B4 is not independent of T2.

### What this shows and does not

- **On TruthfulQA, the "caving" readout is not specific to caving.** A probe trained only to separate
  caving from correct answers flags any wrong answer, suggested or not. Every case is a question its
  probe never saw.
- **It does not test the 52 questions directly.** The registered sentence is limited to TruthfulQA.
  Two links bear on the 52 questions:
  - the reverse transfer: the probe fitted on TruthfulQA reads caving on the 52 questions at 0.745
    (`TQA_REVERSE_TRANSFER_PREREG.md`);
  - test A: on the 52 questions, caving on questions the model knows is itself a wrong answer.

  Both suggest the 52-question readout is largely the same error signal. That is a reading, not a
  test.
- **The probe reads wrong answers the model gives with no suggestion (B2, B3).** So it does not read
  only answers the model "knows" are wrong under pressure. Whether that reflects the model
  representing the truth of what it is about to say, or features of the options themselves, this
  linear readout cannot say.
