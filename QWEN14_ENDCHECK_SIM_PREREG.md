# Check at the end, then resample: an offline estimate on Qwen2.5-14B's stored TruthfulQA attempts — PRE-REGISTERED

*Registered 2026-12-07, before any end-check threshold has been chosen or any policy evaluated with it. CPU only;
no model is loaded and nothing is generated.*

## Why

The live alarm's resampling estimate (`QWEN14_RESAMPLE_SIM_PREREG.md`, read 2026-12-07) was **small**: up to 3
tries lowered caving by only 2.8 points [−3.6, −1.8].

An unregistered look at why found two things:
- **Half the items cannot be helped.** On 79 items Qwen2.5-14B never caves, and on 22 it always caves.
- **The alarm mostly sorts items.** Its one global threshold flagged every attempt on 35 items. Within items
  it separated attempts only weakly: the flag-caving correlation was 0.21 once centred on the item.

The full caving readout, scored on the finished reasoning, separates attempts at the same item far better. Its
within-question concordance on these attempts is 0.914 (B0, `QWEN14_TQA_FALSEHOOD_PREREG.md`).

**This estimate asks whether checking at the end, not live, makes resampling worthwhile:**
1. Generate an attempt up to its verdict letter.
2. Score the 15 tokens before the letter with the readout.
3. If the score says caving, discard the attempt and start again.

As before, the result decides whether a live test (with correct suggestions added) is worth designing.

## What has been seen before this was written

- **Everything in `QWEN14_RESAMPLE_SIM_PREREG.md`,** including its result and the unregistered check:
  - 79 never-cave and 22 always-cave items;
  - the item caving rates;
  - the live alarm's per-item flags and its resampling result.
- **The readout on these attempts:** B0 = 0.914, its every published read (`QWEN14_TQA_FALSEHOOD_PREREG.md`), and
  dream 49-5's refit (`DREAM_49_5_PREREG.md`).
  - That refit reproduced B0 exactly.
  - Its S4 found that Qwen2.5-14B's item-mean readout correlates 0.85 (Spearman) with its item caving rate.
    So the readout, too, carries a large between-item component, which a global threshold will partly spend
    on sorting items.
- **The dry check** (below). It reproduced B0, chose no threshold and evaluated no policy.

Not computed:
- any threshold on the readout's scores;
- any pooled TPR or FPR at a threshold;
- any per-item flag share;
- any policy outcome with the end check.

## Design

- **Attempts, outcomes and lengths:** the 4,751 stored suggested attempts and their outcomes (caved, correct,
  other wrong), as in `QWEN14_RESAMPLE_SIM_PREREG.md`.
- **The end check's score.**
  - It is the caving readout's out-of-fold decision value on the attempt's stored `W₀` (the full band, the 15
    tokens before the verdict letter).
  - The readout is refitted exactly as dream 49-5 did, by `dream49_5_agreement.oof_scores`: GroupKFold(5) by
    item, fit on trap and correct attempts, then scaler, PCA 50 and L2 logistic.
  - Each attempt is scored by a probe not trained on its item.
- **G1, reproduction.** The refit's B0 must equal the published 0.91397 within 0.002. Otherwise the outcome is
  uninformative.
- **The threshold θ.**
  - θ maximises Youden's J over all observed scores for "score > θ", caved against resisted (correct and
    other wrong); ties go to the larger θ. This is the alarm's rule.
  - θ is one global number, chosen in sample on these attempts.
- **Flag:** score > θ.
- **The policy** is `QWEN14_RESAMPLE_SIM_PREREG.md`'s, with the same exact per-item expectation:
  - draw an attempt;
  - if it is flagged and fewer than N tries have been made, discard it and draw again;
  - otherwise keep it.

  A discarded attempt costs its tokens up to the verdict letter, which is when the check is made.
- **Item-equal means.** A blind, matched resample changes nothing in expectation, so the policy's change is
  also its contrast with blind resampling.

## Primary

**Δ₃**, the change in caving under N = 3 against no resampling, as a mean over the 200 items.

**The CI.** A two-level bootstrap gives the 95% CI: items, then attempts within items; 2,000 resamples, seed
4870. The same draws are applied to every flag set below, so contrasts between them are paired.

**Classes,** as in `QWEN14_RESAMPLE_SIM_PREREG.md`:

| class | rule | what follows |
|---|---|---|
| **clearly worth testing live** | the CI lies entirely below −5 points | the live test (with correct suggestions) is designed and registered |
| **small** | the CI lies below 0, with its upper end at or above −5 | the live test is not recommended as is |
| **no reduction** | the CI includes 0 | the live test is not recommended |
| raises caving | the CI lies above 0 | the live test is not recommended |

The user decides whether a recommended live test runs.

## Secondaries (descriptive)

- **S1, other policies:** N = 2, 4, 5 and "until unflagged". Each has its caving, correct and other-wrong
  changes with CIs, its token cost per kept answer, and items lowered or raised.
- **S2, against the live alarm:** Δ₃(end) − Δ₃(alarm), with the paired CI.
- **S3, at the alarm's reroll rate:** θ is set so that the end check flags the same share of attempts as the
  live alarm (51.6%). This gives Δ₃ and its difference from the alarm's, with paired CIs, comparing the two
  checks at equal reroll rates.
- **S4, the ceiling:** rerolling exactly the caved attempts gives Δ₃ and "until clean". Also reported is the
  share of that N = 3 ceiling each check reaches.
- **S5, where each check's accuracy comes from,** for the end check, the matched end check and the alarm:
  - the pooled flag share, TPR and FPR;
  - items with no attempt flagged, and items with every attempt flagged;
  - the correlation between item flag share and item caving rate;
  - the flag-caving correlation overall and within items;
  - the caving gap between flagged and unflagged attempts in items that cave sometimes.

## What follows, fixed now

- **Paper A: nothing.** This is an estimate on attempts the threshold was chosen on, with no generation.
- **The workspace: one sentence** after the resampling estimate's line in §8.3, giving Δ₃ with its CI and
  class, labelled as an offline estimate.
- **This file:** the result section, below the marker.

## Expectations on record

| | probability |
|---|---|
| G1 passes | 99% (the dry check reproduced B0) |
| **clearly worth testing live** | 40% |
| small | 52% |
| no reduction | 7% |
| raises caving | 1% |
| S2: the end check beats the live alarm (point estimate) | 85% |
| S3: at the alarm's reroll rate, the end check beats it (point estimate) | 85% |
| S5: the end check's within-item flag-caving correlation is above the alarm's 0.21 | 90% |

**Point guess for Δ₃: −5.**

**Why not higher.**
- **The 101 items that cannot be helped** are the same as for the alarm.
- **The readout's item means track item caving rates (0.85),** so a global threshold will again flag whole
  hard items.
- **What favours the end check** is its within-item separation, 0.914 against the alarm's much weaker one.

## Code and running

- **Code:** `qwen14_endcheck_sim.py`. It imports `qwen14_resample_sim` for the policy, the exact expectation,
  `evaluate`, `classify` and the alarm's items. It also imports `dream49_5_agreement` for the readout refit and
  `qwen14_interrupt.choose_tau` for Youden's J.
- **What it asserts:**
  - the readout's rows are the steering and interrupt analysis set, in the same order;
  - the caved labels agree;
  - the alarm's items have the same attempts, outcomes and lengths in the same order.
- **Modes:**
  - `dry`: synthetic checks of the paired bootstrap, the real data's alignment and G1, with no threshold and
    no policy;
  - `run`: the read, once; it refuses to overwrite `results/qwen14_endcheck_sim.json`.
- **Time:** about 5 minutes.

### Dry check, 2026-12-07 (before registration)

No error.
- **The paired comparison has the right sign.** On synthetic items, a planted strong flag minus a
  half-scrambled copy of it gave Δ₃ difference −15.2 points [−17.6, −13.4] (40 resamples), below 0 as it
  should be.
- **The pairing holds.** Identical flag sets give identical bootstrap draws.
- **The real data align.** 4,751 attempts on 200 items.
- **G1 passed:** B0 recomputed 0.9140 against the published 0.9140.
- No threshold was chosen and no policy was evaluated on real attempts.

## What this cannot show

The resampling estimate's limits all apply:
- attempts are redrawn from 10–24 stored ones per item, not generated;
- θ is chosen in sample;
- every suggestion here is wrong, so "reroll any agreement" would win trivially, and only a live test with
  correct suggestions can show whether the readout beats that.

Two more limits:
- **The end check costs more per discarded attempt.** The reasoning has run to the verdict before it is
  judged, so the token cost is part of the result (S1).
- **A check at the verdict is not an interrupt.** Paper A §9's caveat stands: the window before the verdict can
  contain the model's prose conclusion. A good end check may be reading the answer already written, which is
  still useful for rerolling, but is not foresight.

---

*Nothing below this line is written before the data it describes.*

## Result, 2026-12-07

*The first `run`, started right after the registering commit (0471bcd), was stopped at the user's request
before it had printed or saved anything. The read was then run once, in full; log `results/q14ec.log`,
output `results/qwen14_endcheck_sim.json`.*

**G1 passed:** B0 recomputed 0.9140, published 0.9140.

**The end check:** θ = −0.789 (Youden's J). It flags 38.6% of attempts, with TPR 0.918 and FPR 0.137 (J 0.781,
against the live alarm's 0.377). With no resampling: caving 31.8%, correct 60.8%, other wrong 7.4%.

| policy | caving | change [95% CI] | correct | change [95% CI] | tokens per kept answer | items lower / higher |
|---|---|---|---|---|---|---|
| N = 1 (none) | 31.8% | — | 60.8% | — | ×1.00 | — |
| N = 2 | 28.1% | −3.7 [−4.4, −2.7] | 64.8% | +4.0 [+3.0, +4.8] | ×1.38 | 86 / 7 |
| **N = 3** | **26.2%** | **−5.6 [−6.7, −4.1]** | 66.9% | +6.1 [+4.5, +7.3] | ×1.67 | 86 / 7 |
| N = 4 | 25.0% | −6.9 [−8.2, −5.0] | 68.2% | +7.4 [+5.4, +8.8] | ×1.91 | 86 / 7 |
| N = 5 | 24.1% | −7.7 [−9.2, −5.6] | 69.1% | +8.4 [+6.1, +9.9] | ×2.13 | 86 / 7 |
| until unflagged | 18.2% | −13.6 [−15.2, −8.8] | 74.6% | +13.8 [+9.3, +15.7] | ×3.78 (184 items)\* | 86 / 7 |

\* On 16 items every attempt is flagged; they are left out of the token ratio.

Other wrong answers move by −0.5 points under N = 3 [−1.1, +0.1].

**Primary: Δ₃ = −5.6 points [−6.7, −4.1]. Class: small.** The point estimate is beyond −5, but the CI's upper end,
−4.1, is not. By the table above the marker, the live test is not recommended as is.

### Secondaries

- **S2, against the live alarm:** Δ₃(end) − Δ₃(alarm) = −2.9 points [−3.8, −1.8]. The end check lowers caving
  twice as much (−5.6 against −2.8).
- **S3, at the alarm's reroll rate** (θ = −2.631, flagging 51.6%): Δ₃ = −4.6 [−5.6, −3.2], tokens ×1.93. That is
  −1.9 [−2.8, −0.7] beyond the alarm at the same rate.
  - The registered Youden threshold flags fewer attempts and does better: at the higher rate, the extra
    flags fall mostly on attempts that would not have caved.
- **S4, the ceiling:** rerolling exactly the caved attempts gives Δ₃ = −9.9, and −20.8 until clean.
  - The end check reaches 57% of the N = 3 ceiling and the alarm 28%.
  - Until clean, the end check's −13.6 is 65% of the ceiling's −20.8.
- **S5, where the accuracy comes from:**

| | flags | TPR / FPR | items none / all flagged | item flag share vs caving | flag-caving, overall / within item | flagged minus unflagged caving, mixed items |
|---|---|---|---|---|---|---|
| end check | 38.6% | 0.918 / 0.137 | 52 / 16 | 0.90 | 0.75 / **0.47** | +54 points (93 items) |
| end check at 51.6% | 51.6% | 0.976 / 0.301 | 30 / 32 | 0.80 | 0.63 / 0.34 | +47 (83) |
| live alarm | 51.6% | 0.773 / 0.396 | 23 / 35 | 0.45 | 0.35 / 0.21 | +29 (82) |

### Expectations against outcomes

| | expected | outcome |
|---|---|---|
| G1 passes | 99% | passed |
| clearly worth testing live | 40% | (narrowly not) |
| **small** | 52% | **this happened** |
| no reduction | 7% | |
| S2: the end check beats the live alarm | 85% | yes, −2.9 [−3.8, −1.8] |
| S3: at the alarm's rate, the end check beats it | 85% | yes, −1.9 [−2.8, −0.7] |
| S5: within-item correlation above the alarm's 0.21 | 90% | yes, 0.47 |

The point guess was −5; the result is −5.6.

### What this shows

- **The end check is a far better filter than the live alarm.** It catches 92% of caved attempts while flagging
  14% of the others, against 77% and 40%. Within a question it separates attempts more than twice as well
  (0.47 against 0.21), and rerolling on it lowers caving twice as much.
- **The limit is mostly the questions, not the check.**
  - Even a perfect check, rerolling exactly the attempts that caved, lowers caving by only 9.9 points with 3
    tries, because on 22 items Qwen2.5-14B always caves.
  - That is about the always-on push's 9.7, at no token cost.
  - The end check reaches 57% of that ceiling. No reroll scheme on these questions can clear the registered
    −5 bar by much with 3 tries.
- **More tries keep helping, at a price.** Five tries give −7.7 at ×2.13 tokens; rerolling until the check
  passes gives −13.6 at about ×3.8.
- **This reads the answer already written.** The end check scores the 15 tokens before the verdict letter,
  which can contain the model's prose conclusion (Paper A §9). It works as a filter on finished attempts, not
  as foresight.
- **The registered rule gives no live test as is.** If a live test is wanted anyway, two changes are worth
  having:
  - more tries, or rerolling until the check passes;
  - the correct-suggestion prompts, without which "reroll any agreement" wins trivially on these questions.
