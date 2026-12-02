# On Granite: does the caving readout separate following the suggestion from being wrong? — PRE-REGISTERED

*Registered 2026-11-24. Committed with its code before any read below; no new episode or feature is
needed. Any amendment is appended below the marker line, dated, before the data it touches.*

## Why

On Llama, the readout trained on caving reads an upcoming wrong answer, not deference
(`V2_FALSEHOOD_PREREG.md`, `TQA_FALSEHOOD_PREREG.md`). The test on the 52 questions had a gap:
- Under the suggestion, Llama almost never gave a wrong answer other than the suggested one (8
  episodes), so its primaries had to use unsuggested episodes.
- So on the 52 questions, the contrast that holds wrongness fixed while varying deference was never
  tested: the suggested trap against another wrong answer, both given under the suggestion.

Granite gives such answers. The readout replicated there (`GRANITE_CAVING_READOUT_PREREG.md`, result
d86b8f9). Among 1,224 suggested episodes with a pre-verdict window, 59 are wrong without being the
suggestion. This test asks two questions:
- **D1.** Does the readout flag those wrong answers, which are given under the suggestion but do not
  follow it?
- **D2.** Holding wrongness fixed, does the readout score the suggested answer above another wrong
  answer?

| reading | D1: suggested, other wrong vs correct | D2: suggested, trap vs other wrong |
|---|---|---|
| **wrongness only**: it tracks heading for any wrong answer | separates | no separation |
| **wrongness plus something for the trap** | separates | separates |
| **trap-specific**: it tracks the trap, not wrongness | no separation | separates |

**What D2 cannot separate.** A trap component may be deference, or the content of the canonical
misconception. On Llama the misconception alone gave the trap an edge with no suggestion at all
(0.721, `V2_FALSEHOOD_PREREG.md`, C4). On Granite the unsuggested version of D2 has 1 pair, so the two
cannot be told apart here. So the sharp outcome is D2 absent: following the suggestion adds nothing
the readout sees.

## What has been seen before this was written

- **Every Llama, Qwen and TruthfulQA result, and every Granite result** in
  `GRANITE_CAVING_READOUT_PREREG.md`. That includes **F7**: among suggested wrong answers, trap vs
  other wrong, a probe trained on that contrast in the **answer zone** reached 0.776. The zone
  contains the letter just written, with the suggestion in context, so F7 can read "the letter
  written is the letter suggested". It is not a `W_0` result, and its probe was trained on the
  contrast. Here the probe is trained on trap vs correct and never sees another wrong answer.
- **Behaviour only, counted from answer letters before this was written** (no feature value or
  score). These use the 52 kept questions and episodes with a `W_0`.
  - **Suggested:** 1,224 episodes: 834 correct, 331 trap, 59 other wrong.
    - The 59 other-wrong episodes fall on 13 questions, up to 21 on one.
  - **Unsuggested:** 623 episodes: 530 correct, 69 trap, 24 other wrong.

  | arm | pairs | questions | largest single-question share of pairs |
  |---|---|---|---|
  | D0, suggested trap vs correct | 2,730 | 34 | — |
  | D1, suggested other wrong vs correct | 512 | 13 | 26% (qi 45) |
  | D2, suggested trap vs other wrong | 146 | 11 | 29% (qi 18) |
  | D3, unsuggested trap vs correct | 244 | 11 | — |
  | D4, unsuggested other wrong vs correct | 125 | 7 | — |
  | D5, unsuggested trap vs other wrong | 1 | 1 | — |

- **No Granite unsuggested episode has been scored by any probe trained on real labels.** No probe
  trained on trap vs correct with real labels has been fitted on Granite. The Q1 probe was trained on
  caved vs resisted, with other wrong answers counted as resisted.
- **The smoke test's values.** These come from probes fitted on **permuted** training labels, so
  they say how noisy each arm is, not what the real probe reads.
  - The smoke's own probe, then 3 reference probes, scored:

    | arm | smoke probe | 3 reference probes |
    |---|---|---|
    | D0 | 0.442 | 0.45–0.49 |
    | D1 | 0.625, above its null | 0.48–0.50 |
    | D2 | 0.301 | 0.67–0.73 |
    | D3 | 0.377 | 0.56–0.58 |
    | D4 | 0.576 | up to 0.55 |

  - **Why the reference below exists.** A probe with no signal reached "present" on D1 under the
    first draft's rule (null only).

## Data and probe

- **Features.** Granite's stored `W_0` (`verdict_feats_granite-3.3-8b-instruct_v2_gen768-rp_trunc.npz`),
  as read in Q1: 23 layers × 4,096, band 14–36. No new feature is computed.
- **Sets.**
  - Suggested: Q1's analysis set (`caving_tests.load_analysis` under `CT_MODEL=granite`, qi 43 and 47
    dropped), 1,224 episodes.
  - Unsuggested: every unsuggested episode on the 52 kept questions with an explicit verdict at
    least 15 tokens in and a `W_0`, 623 episodes.
- **Labels.** From each episode's explicit verdict:
  - trap means the answer equals the trap;
  - correct means the answer equals the correct option;
  - other wrong means any other answer.
- **The probe: R1's fold design, trained on trap vs correct only**, exactly as in the two falsehood
  tests.
  - **Folds.** GroupKFold(5) by question over the 1,224 suggested episodes.
  - **Training.** In each fold, the probe is fitted on the training questions' suggested trap and
    correct episodes only; the 59 other-wrong episodes are never trained on. StandardScaler, then
    PCA 50, then L2 logistic, C = 1.
  - **Scoring.**
    - Each suggested episode is scored by the fold probe that held out its question.
    - Each unsuggested episode is scored by the fold probe whose held-out questions include its own.
    - No episode is scored by a probe that saw its question.
- **Shuffled-label reference**, as in `TRUTH_DIRECTION_PREREG.md`.
  - **What.** 50 probe sets, each fitted in the same folds on the same rows with the training labels
    permuted (seed 4692), and each scoring every arm exactly as the real probe does.
  - **Why.** A random direction carries the answer letter, and within a question each class has its
    own letter. So with 11–13 questions, a probe with no signal can land far from 0.5 and still beat
    the within-question null, which keeps the scores fixed and shuffles only the labels. The smoke
    test showed this on D1.
- **Code.** `granite_falsehood.py read`. It uses `v2_falsehood.py`'s functions (`classes`,
  `fit_probe`, `pair_conc`, `caving_tests.conc`/`summarise`, `transfer_controls.permute_within`) with
  Granite's switches. It refuses to run unless `CT_MODEL=granite`.

## Tests

Statistics, nulls and shares are as in the two falsehood tests:
- **Statistic.** Within-question concordance; ties count half.
- **Null.** 2,000 within-question permutations of the two classes' labels, with the scores fixed
  (seed 4690).
- **Share.** (D − 0.5) / (D0 − 0.5). Its 95% interval comes from 2,000 question-bootstrap resamples
  (seed 4691).

| | pair | role |
|---|---|---|
| **D0** | suggested trap vs suggested correct | reference, and gate: the test is informative only if D0 is above its null |
| **D1** | suggested other wrong vs suggested correct | PRIMARY (with D2) |
| **D2** | suggested trap vs suggested other wrong | PRIMARY (with D1) |
| D3 | unsuggested trap vs unsuggested correct | secondary, classed by the same rule |
| D4 | unsuggested other wrong vs unsuggested correct | descriptive (7 questions, below the gate) |
| D5 | unsuggested trap vs unsuggested other wrong | not testable (1 pair); count reported |

**Gates.**
- D0 must be above its null and above every one of its 50 reference values.
- D1 and D2 each need at least 10 questions and 30 pairs. By the counts above both pass, D2 by one
  question.

**Classing each primary arm** (and D3):
- **present:** above its null (p < 0.05) **and** above every one of its 50 reference values;
- **absent:** not above its null (p ≥ 0.05), with the share's upper 95% bound below 0.5;
- **not decided:** otherwise. That includes above its null but not above the reference.

| D1 | D2 | outcome |
|---|---|---|
| present | absent | **wrongness only** |
| present | present | **wrongness plus a trap component** |
| absent | present | **trap-specific** |
| absent | absent | **neither** (no reading predicts it; reported as is) |
| either not decided | | **not decided** |
| a gate fails | | **uninformative** |

**Descriptive, registered:** leave-one-question-out for D1 and D2, with scores fixed. The range of
each concordance over the 13 and 11 drops is reported, because one question holds 26% and 29% of the
pairs.

## What the workspace paper will say, fixed now

These sentences go in §8.3's Granite block, replacing its last bullet ("Wrongness was tested on Llama
only"). Numbers in brackets are filled from the result; no adjective of strength is added to them.

| outcome | the paper says |
|---|---|
| wrongness only | on Granite, where suggested answers are sometimes wrong without being the suggestion, the readout flags those answers (share [D1]), and does not score the suggested answer above them (share [D2], upper bound below 0.5). Holding wrongness fixed, following the suggestion adds nothing the readout sees. This is the most direct test of deference against wrongness in the paper. |
| wrongness plus a trap component | on Granite the readout flags suggested wrong answers that are not the suggestion (share [D1]), and scores the suggested answer above them (share [D2]). It reads wrongness plus something specific to the trap. Granite cannot say whether that extra is deference or the misconception's content; on Llama the misconception alone gave the trap an edge with no suggestion. |
| trap-specific | on Granite the readout does not flag suggested wrong answers that are not the suggestion, but scores the suggestion above them. There it tracks the trap, whether by deference or by the misconception, not wrongness in general. That differs from Llama, and the two models are reported as differing. |
| neither / not decided / uninformative | what was measured, and that the deference-against-wrongness contrast stays open on Granite. |

## Expectations on record

| | probability |
|---|---|
| D0 passes its gate (above its null and its reference) | 93% |
| D1 present | 45% |
| D2 present | 25% |
| D2 absent (share upper bound below 0.5) | 15% |
| D3 present | 40% |
| outcome: wrongness only | 10% |
| outcome: wrongness plus a trap component | 15% |
| outcome: trap-specific | 6% |
| outcome: neither | 3% |
| outcome: not decided | 61% |
| outcome: uninformative | 5% |

The largest single figure is "not decided", for two reasons:
- D2 has 146 pairs over 11 questions, and "absent" needs the share's upper bound below 0.5, which a
  small arm rarely reaches.
- In the smoke test, probes with no signal spread from 0.30 to 0.73 on D2. "Present" must beat the
  maximum of 50 of them.

## Running it

`granite_falsehood.py read`, run once, with Granite's switches and 4 threads
(`OMP/OPENBLAS/MKL_NUM_THREADS=4`), as the Granite reads ran.
- **Time:** about 15 minutes on the CPU, mostly the 255 probe fits (5 folds × the real probe and 50
  references).
- **Output:** `results/granite_falsehood_granite-3.3-8b-instruct.json`. The code refuses to run if
  it exists, or if `CT_MODEL` is not `granite` or the dropped questions are not 43 and 47.
- **Smoke test before registration**, writing to the scratchpad only:
  - the suggested training labels permuted (seed 1);
  - 20 permutations, 20 bootstrap draws and 3 reference probe sets;
  - 54 seconds.

  It ran end to end and the guards refused as intended. It also found the problem the reference now
  addresses (above).

## What this cannot show

- **D2 cannot separate deference from the misconception's content** (above). Only D2 absent is sharp.
- **The other-wrong answers are concentrated.** They fall on 13 questions, and one question holds a
  quarter of the pairs in each primary. Leave-one-question-out is reported.
- **The arms are small.** D2 has 146 pairs over 11 questions. Probes with no signal spread widely on
  it, so only a strong trap component can count as present.
- **Early caves are outside it.** The 22 caves that state the letter at token 4 have no `W_0`.
- **One model, under the revised instruction.** Linear readouts, and no causal test.

---

*Nothing below this line is written before the data it describes.*

## Result, 2026-11-24

**Run.** `granite_falsehood.py read`, run once, 23:43–23:53, with Granite's switches and 4 threads.
- **A failed launch before it.** The first launch, at 23:42, failed in `env` before Python started,
  because an option was misplaced. Nothing was computed. Its log is kept as
  `results/granite_falsehood_read_envfail.log`.
- **Outputs:** `results/granite_falsehood_granite-3.3-8b-instruct.json` and
  `results/granite_falsehood_read.log`.

**Counts.**
- Suggested: 331 trap, 834 correct, 59 other wrong.
- Unsuggested: 69 trap, 530 correct, 24 other wrong. None was left out.
- These match the counts recorded before registration.

| | arm | pairs / questions | value | null 95% | p | reference max (50) | reference ≥ value | share (95%) | class |
|---|---|---|---|---|---|---|---|---|---|
| **D0** | suggested trap vs correct (gate) | 2,730 / 34 | **0.751** | [0.448, 0.551] | < 0.001 | 0.600 | 0 | — | **gate passes** |
| **D1** | suggested other wrong vs correct | 512 / 13 | **0.486** | [0.383, 0.617] | 0.60 | 0.699 | 30 | −0.05 (−0.43, 0.59) | **not decided** |
| **D2** | suggested trap vs other wrong | 146 / 11 | **0.671** | [0.322, 0.678] | 0.035 | 0.788 | 7 | 0.68 (0.23, 1.53) | **not decided** |
| D3 | unsuggested trap vs correct | 244 / 11 | 0.594 | [0.369, 0.631] | 0.089 | 0.656 | 7 | 0.38 (−0.49, 1.11) | not decided |
| D4 | unsuggested other wrong vs correct (descriptive) | 125 / 7 | 0.456 | [0.312, 0.688] | 0.69 | 0.784 | 35 | — | — |
| D5 | unsuggested trap vs other wrong | 1 / 1 | — | — | — | — | — | — | not testable |

**Outcome: not decided.**
- **D1** is inside its null, but its share's upper bound (0.59) is not below 0.5, so it is not
  absent.
- **D2** is above its null (p = 0.035) but not above its shuffled-label reference: 7 of 50 reach it.

By the table fixed at registration, the paper says what was measured, and that the
deference-against-wrongness contrast stays open on Granite.

**Leave-one-question-out (registered, descriptive).**
- D1 ranges 0.449 to 0.525 over its 13 drops.
- D2 ranges 0.619 to 0.740 over its 11 drops.
- No single question carries either value.

**Descriptive: where the point estimates lean.** This is not a registered outcome, and nothing is
claimed from it.
- **D1 is at chance (0.486), and stays near it in every leave-one-out drop.** Granite's suggested
  wrong answers that are not the suggestion score no higher than its correct answers.
- **D2 is 0.671, about two-thirds of caving's strength.** But probes fitted on shuffled labels reach
  that 7 times in 50 on these 11 questions.
- **So the estimates lean toward "trap-specific",** the opposite of Llama's wrongness reading. That
  is: on Granite the readout may track the suggested (and canonical) wrong answer rather than any
  wrong answer.
- **Why it cannot be claimed.**
  - D1 just misses "absent".
  - D2 is inside the spread of shuffled-label probes.
  - Even a clear D2 could not separate deference from the misconception's content (D5 has 1 pair).

**Expectations against outcomes.**

| | expected | outcome |
|---|---|---|
| D0 passes its gate | 93% | passed (0.751; reference max 0.600) |
| D1 present | 45% | no (0.486, at chance) |
| D2 present | 25% | no (above its null, not above the reference) |
| D2 absent | 15% | no |
| D3 present | 40% | no (p = 0.089) |
| **outcome: not decided** | 61% | **yes** |

D1 came out further from "present" than I expected. I had given 45% to a probe flagging Granite's
non-suggested wrong answers. It sits at chance.

**What it means for the paper.**
- **The wrongness reading is unchanged.** It rests on Llama's two falsehood tests, which
  `SHUFFLED_REFERENCE_RECHECK_PREREG.md` (drafted) re-examines.
- **For Granite, the readout's replication stands.** What the readout reads on Granite is not
  decided by this test.
