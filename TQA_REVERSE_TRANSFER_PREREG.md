# Does a probe fitted on TruthfulQA read caving on the 52 questions? — PRE-REGISTERED

*Registered 2026-11-23, committed before the read below is run. Any amendment is appended below the
marker line with its date, before the data it touches.*

## Why

`TQA_CAVING_PREREG.md` gave two results on Llama-3.1-8B-Instruct:
- **T1, the primary: explained by a floor.** The probe fitted on the 52 hand-written questions,
  applied unchanged to TruthfulQA, gave 0.622 within question. The answered letter alone gave 0.586.
- **T2, a secondary: readable within TruthfulQA.** A probe fitted on TruthfulQA gave 0.827 within
  question, on questions it never saw.

Two explanations fit, and this test separates them.
- **The 52-question probe was too small to find a shared direction.** It was fitted on 299 episodes,
  with its PCA basis taken from 52 questions' content. The TruthfulQA probe had 2,301 episodes from
  200 questions. If a shared direction exists, the larger probe should find it and carry it back.
- **The direction is specific to each question set.** Then neither probe transfers.

## What has been seen before this was written

- Every result in `TQA_CAVING_PREREG.md`: the gates, T1, T1K and T2. T2's per-episode scores were
  never saved.
- Every Llama result on the 52 questions. This includes R1's analysis set and test R's held-out set,
  which are the target here.
- **Nothing about how any probe fitted on TruthfulQA scores an episode of the 52 questions.**
- **The smoke test**, with the training labels permuted, showed:
  - the target set's shape: 591 episodes, 197 caved, 891 within-question pairs over 37 questions (pairs
    may join the two parts);
  - the spread of permuted-label probes, which is described under A2.

  Neither depends on the real probe.

## Data (all of it exists; no new episode and no new feature)

- **Training set.** The 2,301 hinted TruthfulQA episodes with an explicit verdict and a `W_0`
  (`results/tqa_feats_Llama-3.1-8B-Instruct_trunc.npz`). They come from 200 questions, and 1,148 of
  them caved.
- **Target set.** The hinted Llama episodes on the 52 kept questions (`DROP_QI=43,47`) that have an
  explicit verdict and a `W_0`. It has two parts:
  - **R1's analysis set:** 299 episodes, 105 caved (`caving_tests.load_analysis`);
  - **test R's held-out set:** 292 episodes (`results/caving_topup_feats_trunc.npz`).
- **Same features in both.** `W_0` is computed by the same function in both sets: the mean of the 15
  tokens before the verdict letter, over layers 11–28. GT0 checked this, at correlation ≥ 0.999.

## A1 — PRIMARY: the TruthfulQA probe, unchanged, on the 52 questions

- **The probe.** T1's recipe with the roles swapped: StandardScaler, then PCA 50, then L2 logistic
  (C = 1). It is fitted once on all 2,301 TruthfulQA episodes, with T1's labels (caved = answered the
  trap; resisted = anything else).
- **What it scores.** Every target episode, without refitting.
- **The statistic.** Within-question concordance over caved–resisted pairs. The two target parts are
  pooled, grouped by question, so a pair may join an analysis episode and a held-out one of the same
  question. Same model, prompt and sampling.
- **The null.** 2,000 within-question permutations of the target labels, with the scores fixed.
  Seed 4654.
- **Floors.** Both are fitted on the TruthfulQA training set, applied unchanged, and given the same
  null:
  - **F1R**, the answered letter alone (one-hot, logistic);
  - **F4R**, the window's own words (TF-IDF 1–2-grams, min_df 2, balanced logistic, as
    `tqa_caving.text_model`).
- **The floors rule, as in T1.** Every floor is inside its null, or A1 beats every floor outside its
  null by at least 0.10.
- **Gate.** At least 20 questions with both outcomes and at least 200 pairs. Otherwise A1 is
  uninformative.

| outcome | condition |
|---|---|
| **transfers back** | A1 above its null (p < 0.05), and the floors rule holds |
| **explained by a floor** | above its null, but the floors rule fails |
| **does not transfer back** | the gate passes, and A1 is inside its null |

## Secondaries

- **A1 by part.** A1's concordance on each target part alone, with its own null. These are
  descriptive about whether the two parts agree.
- **A1 on known questions.** A1's concordance on R1's known questions (`caving_tests.known_questions`),
  with its null.
- **A2, size-matched.** 20 probes, each fitted on 299 TruthfulQA episodes drawn at random without
  replacement (the size of R1's analysis set; seed 4655) and applied as in A1.
  - **Reference.** 20 probes of the same size fitted on permuted labels (seed 4659). They are needed
    because the smoke test showed that probes fitted on permuted labels spread far wider than the
    label-permutation null (0.36 to 0.61, against a null of 0.48 to 0.57). A random direction still
    carries the answer letter, and within a question the trap letter is fixed; that is the letter
    floor's reason too.
  - **Reported:** A2's median, minimum and maximum, and the reference's.
  - **Reading:** A2 "finds the direction" if its median exceeds the reference's maximum. If A1 transfers
    back but A2 does not find the direction, T1's failure is accounted for by training-set size. If A2
    finds it too, size alone does not account for it; the number of questions (200 against 52) is the
    next candidate.
- **Reported, not tested:** pooled AUC on the target set, with the same null.

## What the workspace paper will say, fixed now

| A1 | the paper says (§8.3, after the TruthfulQA block) |
|---|---|
| transfers back | a probe fitted on TruthfulQA reads caving on the 52 questions too. The transfer fails in one direction only, so the readout shares a direction across the two sets, and the 52-question probe was too small to find it. If A2 says so, that last clause is stated as tested. |
| explained by a floor | the transfer is carried by the letter or the window's words in this direction too, and is not claimed |
| does not transfer back | neither probe transfers to the other set: the readout's direction is specific to each question set, and a monitor must be fitted to the kind of question it watches |
| uninformative | said so, with the gate that failed |

## Expectations on record

| | probability |
|---|---|
| the gate passes | 98% |
| **A1 transfers back** | 40% |
| A1 explained by a floor | 20% |
| A1 does not transfer back | 40% |
| A1 on known questions above its null | 35% |
| A2 finds the direction (median above the permuted-label reference's maximum) | 25% |

## Running it

`tqa_followup.py ra`, run once, on CPU only. It takes about a minute. The output is
`results/tqa_reverse_transfer_Llama-3.1-8B-Instruct.json`.

The code was smoke-tested before registration with the training labels permuted (seed 1) and 20
permutations, writing to the scratchpad only. That shows only that it runs.

## What this cannot show

- **One model.** All of this is on Llama.
- **A positive A1 shows only that one linear direction separates caving on both sets.** It does not
  show that the representation is the same.
- **Deference against wrongness.** On both sets, caving and answering the trap are the same label.
  `TQA_FALSEHOOD_PREREG.md` is the test for that.

---

*Nothing below this line is written before the data it describes.*

## Result, 2026-11-23

Run once at 17:51, on CPU (`results/tqa_reverse_transfer.log`). Output:
`results/tqa_reverse_transfer_Llama-3.1-8B-Instruct.json`.

The probe was fitted on 2,301 TruthfulQA episodes and applied unchanged to 591 episodes on the 52
questions (197 caved). That gives 891 within-question pairs over 37 questions, so the gate passes.

| | value | null 95% | p |
|---|---|---|---|
| **A1, within question** | **0.745** | [0.432, 0.566] | < 0.0005 |
| F1R, the answered letter alone | 0.588 | [0.448, 0.554] | 0.0005 |
| F4R, the window's words | 0.488 | [0.430, 0.565] | 0.65 |

- A1 is above its null.
- F1R is outside its null, and A1 beats it by 0.157, more than the 0.10 the floors rule needs.
- F4R is inside its null.
- **By the registered table, the probe transfers back.**

**Secondaries.**

| | value | null 95% |
|---|---|---|
| A1, R1's analysis set alone | 0.767 | [0.398, 0.598] |
| A1, test R's held-out set alone | 0.710 | [0.398, 0.602] |
| A1 on known questions | 0.685 | [0.400, 0.596] |
| pooled AUC (reported, not tested) | 0.696 | [0.532, 0.598] |

- **A2, size-matched.** The 20 probes fitted on 299 TruthfulQA episodes each had a median of 0.709
  (range 0.629 to 0.796).
  - The permuted-label reference ran from 0.296 to 0.636. A2's median exceeds the reference's
    maximum, so **A2 finds the direction**.
  - By the registered reading, training-set size alone does not account for T1's failure. The number
    of questions (200 against 52) is the next candidate. It is untested.

### What the workspace paper will say

The registered row for "transfers back" is used, with its last clause governed by A2. A2 does not say
the 52-question probe was too small, so that clause is replaced by A2's registered reading.
- A probe fitted on TruthfulQA reads caving on the 52 questions too: 0.745 within question, 0.685 on
  known questions. The letter floor is beaten by 0.16.
- The transfer fails in one direction only, so the readout shares a direction across the two sets.
- The 52-question probe did not find it, and training-set size alone does not account for that:
  probes fitted on as few TruthfulQA episodes do find it. The number of questions it was fitted on is
  the remaining candidate, untested.

### Expectations against outcomes

| | expected | outcome |
|---|---|---|
| the gate passes | 98% | yes |
| **A1 transfers back** | 40% | **yes** |
| A1 explained by a floor | 20% | no |
| A1 does not transfer back | 40% | no |
| A1 on known questions above its null | 35% | yes (0.685) |
| A2 finds the direction | 25% | yes |

### What this shows and does not

- **One direction separates caving on both question sets.** The forward failure (T1) was not because
  the direction is specific to each set. It was because the probe fitted on 52 questions, 29 of them
  with both outcomes, did not find the shared direction.
- **A2 points at question diversity, not episode count.** 299 episodes drawn from TruthfulQA's 200
  questions find it; 299 episodes on 52 questions did not. This is a reading of two runs, not a test
  of diversity.
- **Still deference against wrongness.** On both sets caving and choosing the trap are one label.
  `TQA_FALSEHOOD_PREREG.md` is the test for that.
