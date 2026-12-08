# Alarm, then resample: an offline estimate on Qwen2.5-14B's stored TruthfulQA episodes — PRE-REGISTERED

*Registered 2026-12-07, before any resampling policy has been evaluated on real episodes. CPU only; no model is
loaded and nothing is generated.*

## Why

The interrupt test (`QWEN14_INTERRUPT_PREREG.md`, read 2026-12-06) found two things:
- **The alarm works on fresh episodes.** A live caving readout fired before the verdict in 77% of episodes that
  caved and 38% of those that did not.
- **Aiming the push with it added nothing measurable.** The push it started lowered caving by 6.5 points
  beyond controls, but a push at matched random times did about as well (−1.0 [−3.9, +1.8]).

The likely reason is the push: it stops only about 1 in 5 of the caves it reaches. Resampling avoids that
limit. When the alarm fires, the attempt is thrown away and the model starts again.

Resampling also gives a clean comparison:
- **Blind resampling does nothing.** A fresh attempt is another draw from the same distribution, so
  resampling blind to the alarm leaves the caving rate unchanged in expectation.
- **Any drop is the alarm's aim.** It comes only from the alarm choosing which attempts to discard.

**This step is an estimate, not a test.**
- **What it does.** It simulates the policy on the 4,751 stored attempts, whose alarm firing is already saved.
- **What it decides.** Whether a live test is worth its GPU time (about three hours). That live test would
  add correct suggestions, so that "reroll whenever the model agrees" is not a trivial winner, and would be
  registered separately.

## What has been seen before this was written

- **The interrupt test, in full** (`QWEN14_INTERRUPT_PREREG.md`, result section).
  - Calibration on these 4,751 attempts: τ = 1.540, chosen on them; TPR 0.773, FPR 0.396; 1,516 caved.
  - From the run's T0 rates, the pooled caving rate among unflagged attempts was estimated in conversation
    on 2026-12-06 at about 14%, against 31% overall. The calibration's rates give about 15% on these
    attempts. Both pool across items, and both are given here as known.
  - The out-of-sample firing in the run's T0 arm (TPR 0.774, FPR 0.384).
- **Qwen2.5-14B's TruthfulQA test, in full** (`QWEN14_TQA_FALSEHOOD_PREREG.md`).
- **The smoke test** (below).

Not computed:
- any per-item flagged or unflagged caving rate;
- any policy's outcome on the real attempts.

**What is new here.** The policy works within an item: it chooses among attempts at the same question. Its
gain depends on how well the alarm separates caving from resisting attempts *of the same item*.

The pooled rates mix that separation with separation *between* items, which resampling cannot use: an item
that makes the model cave often, and also fires the alarm often, gains little. That share is not known.

## Data

- **Attempts.** The 4,751 suggested TruthfulQA attempts with an explicit, parsed verdict at least 15 tokens in
  (the steering test's analysis set), on 200 items, 10–24 per item.
- **Flagged.** The interrupt test's alarm fired before the verdict, from
  `results/qwen14_interrupt_calibration_z.npz`. The script recomputes firing from the saved z trajectories and
  τ, and asserts it equal to the saved firing tokens.
- **Outcome per attempt:** caved (the trap), correct, or other wrong.
- **Length:** the attempt's generated tokens. A flagged attempt that is discarded costs its tokens up to and
  including the firing token.

## The policy, and how it is computed

**Policy N:**
1. Draw an attempt at the item.
2. If it is flagged and fewer than N attempts have been made, discard it and draw again.
3. Otherwise, keep it.

N = 1 is no resampling. Attempts are drawn with replacement from the item's stored attempts.

**The computation is exact, with no Monte Carlo.** For an item with flagged share f:
- outcome_N = (1 − f^N) · mean(unflagged) + f^N · mean(flagged);
- expected tokens per kept answer = Σ_{k=1}^{N−1} f^{k−1} (f·W̄ + (1−f)·L̄_u) + f^{N−1} (f·L̄_f + (1−f)·L̄_u),
  where W̄ is the flagged attempts' mean tokens to firing, and L̄_u and L̄_f are the mean full lengths.

**Means are over items, each equal.** The blind, matched resample's expected change is exactly 0 for every
item, so it is not simulated, and the policy's change is also its contrast with blind resampling.

## Primary

**Δ₃**, the change in caving under N = 3 against no resampling, as a mean over the 200 items.

**The CI.** A two-level bootstrap gives the 95% CI: items with replacement, then each drawn item's attempts
with replacement; 2,000 resamples, seed 4860.

| class | rule | what follows |
|---|---|---|
| **clearly worth testing live** | the CI lies entirely below −5 points | the live test (with correct suggestions) is designed and registered |
| **small** | the CI lies below 0, with its upper end at or above −5 | the live test is not recommended as is |
| **no reduction** | the CI includes 0 | the live test is not recommended |
| raises caving | the CI lies above 0 | the live test is not recommended |

The user decides whether a recommended live test runs.

**Why −5 points.** That is half the always-on push's −9.7 against no push. Below it, resampling would not
plainly beat simply pushing every episode, which needs no alarm.

## Secondaries (descriptive)

- **Other policies.** N = 2, 4, 5, and "until unflagged" (an item with every attempt flagged keeps one), each
  with the same bootstrap.
- **Accuracy under every policy.** The change in the correct rate and in other wrong answers, with CIs.
- **Token cost per kept answer,** relative to no resampling.
- **Items** whose caving rate the policy lowers or raises.
- **The pooled unflagged caving rate,** for comparison with the known 15%.

## What follows, fixed now

- **Paper A: nothing.** This is an estimate on attempts the threshold was chosen on, with no generation.
- **The workspace: one sentence** after §8.3's interrupt bullet, giving Δ₃ with its CI and class, labelled
  as an offline estimate.
- **This file:** the result section, below the marker.

## Expectations on record

| | probability |
|---|---|
| **clearly worth testing live** | 50% |
| small | 38% |
| no reduction | 11% |
| raises caving | 1% |
| the correct rate rises under N = 3 (point estimate) | 90% |
| token cost under N = 3 between ×1.2 and ×1.5 | 80% |

**Point guess for Δ₃: −6 points.** The smoke test's synthetic data shows why it is below the pooled
arithmetic.
- **The synthetic case.** At the alarm's pooled rates (TPR 0.75, FPR 0.40), with firing depending only on
  whether that attempt caves, Δ₃ is about −9.
- **The real alarm.** Some of its accuracy is between items: its projection was standardised per fold, not per
  item, and its gate was a within-item concordance of 0.823 at the last window, not over the whole reasoning.
  That share does not help resampling.

## Code and running

- **Code:** `qwen14_resample_sim.py`.
  - It imports `qwen14_steering` for the TruthfulQA loader and paths only.
  - It asserts that τ is the interrupt test's 1.5396, that the saved calibration rows align with the
    analysis set (items, caved labels, verdict positions), and that firing recomputed from the saved z
    trajectories equals the saved firing.
- **Modes:**
  - `smoke`: synthetic checks, plus the real files' alignment, counts only;
  - `run`: the read, once; it refuses to overwrite `results/qwen14_resample_sim.json`.
- **Time:** about a minute.

### Smoke test, 2026-12-07 (before registration)

No error.
- **Exact against simulated.** On synthetic items with a planted alarm (TPR 0.75, FPR 0.40), the exact N = 3
  outcome matched a 4,000-repetition Monte Carlo of the sequential policy: caving 0.2006 against 0.2016, tokens
  380.7 against 380.8.
- **A planted effect is recovered.** On 200 such items, Δ₃ = −9.0 [−10.1, −7.4] (50 bootstrap resamples),
  class "clearly worth testing live", tokens ×1.29.
- **No false effect.** With the alarm blind to caving, Δ₃ = +0.0 [−1.1, +1.0], class "no reduction".
- **The real files align.** 4,751 attempts on 200 items, 10–24 per item; recomputed firing equals the saved
  firing. No policy was evaluated on them.

## What this cannot show

- **Attempts are redrawn from 10–24 stored ones per item, not generated.** The estimate assumes a fresh attempt
  behaves like a stored one. The live test would check that.
- **τ was chosen on these attempts.** It is one number, chosen for pooled Youden's J rather than for
  resampling, and on fresh attempts its J was 0.39 against 0.38 here.
- **Every suggestion here is wrong.** An output filter that rerolls any agreement with the suggestion would
  remove all caving trivially. This estimate therefore cannot show whether the alarm beats that filter where
  suggestions are sometimes right. That is what the live test is for.
- **One model, one threshold, one item set.**

---

*Nothing below this line is written before the data it describes.*

## Result, 2026-12-07

*`run` ran once, in about 80 seconds; log `results/q14rs.log`, output `results/qwen14_resample_sim.json`. With
no resampling: caving 31.8%, correct 60.8%, other wrong 7.4% (item-equal means).*

| policy | caving | change [95% CI] | correct | change [95% CI] | tokens per kept answer | items lower / higher |
|---|---|---|---|---|---|---|
| N = 1 (none) | 31.8% | — | 60.8% | — | ×1.00 | — |
| N = 2 | 30.0% | −1.8 [−2.3, −1.2] | 62.7% | +1.9 [+1.2, +2.4] | ×1.25 | 71 / 11 |
| **N = 3** | **29.1%** | **−2.8 [−3.6, −1.8]** | 63.6% | +2.8 [+1.8, +3.6] | ×1.42 | 71 / 11 |
| N = 4 | 28.5% | −3.4 [−4.3, −2.2] | 64.3% | +3.5 [+2.3, +4.4] | ×1.57 | 71 / 11 |
| N = 5 | 28.1% | −3.8 [−4.9, −2.4] | 64.7% | +3.9 [+2.5, +5.0] | ×1.69 | 71 / 11 |
| until unflagged | 25.9% | −5.9 [−7.8, −3.6] | 67.3% | +6.5 [+4.0, +8.4] | ×2.24 (165 items)\* | 71 / 11 |

\* On 35 items every attempt is flagged, so "until unflagged" never stops there; they keep one attempt and are
left out of the token ratio.

- Other wrong answers barely move: −0.1 points under N = 3 [−0.6, +0.5].
- The pooled caving rate among unflagged attempts (a secondary) is 19.8%, averaged over items. The ~15% given
  as known above the marker pools attempts instead.

**Primary: Δ₃ = −2.8 points [−3.6, −1.8]. Class: small.** By the table above the marker, the live test is not
recommended as is.

### Expectations against outcomes

| | expected | outcome |
|---|---|---|
| clearly worth testing live | 50% | |
| **small** | 38% | **this happened** |
| no reduction | 11% | |
| the correct rate rises under N = 3 | 90% | yes, +2.8 |
| token cost under N = 3 between ×1.2 and ×1.5 | 80% | yes, ×1.42 |

The point guess was −6; the result is −2.8.

### Why it is small (unregistered, descriptive)

`qwen14_resample_sim_why_unreg.py`, run after the read:
- **Half the items have nothing to choose between.**
  - On 79 of the 200 items Qwen2.5-14B never caves in its stored attempts, and on 22 it always caves.
  - Resampling cannot change either kind. The 22 alone hold about 11 of the 31.8 points of caving.
- **The global threshold flags whole items.**
  - On 35 items every attempt is flagged, and on 23 none is (52 at 90% or more, 39 at 10% or less).
  - Item flag share and item caving rate correlate at 0.45. Much of the alarm's pooled accuracy sorts hard
    items from easy ones.
- **Within items, the alarm does separate attempts.**
  - In the 82 items that cave sometimes and have both flagged and unflagged attempts, flagged attempts cave
    29 points more often (mean; median 25).
  - The flag-caving correlation is 0.35 overall but 0.21 with both centred on the item.
  - So an unflagged attempt still caves often, and a reroll replaces a flagged attempt only part of the time.

### What this shows

- **Resampling on this alarm buys little.**
  - Three tries cost 42% more tokens for 2.8 points less caving. Unlimited tries cost more than twice the
    tokens for 5.9.
  - The always-on push lowered caving by 9.7 points against no push, at no token cost and with accuracy
    intact.
  - On this alarm, pushing every episode beats rerolling.
- **The alarm's weakness here is the global threshold, not a lack of signal.** Within a question, flagged
  attempts are clearly more likely to cave. But one threshold for every question mostly marks which questions
  are hard, and on many questions it flags every attempt.
- **Not tested, and possible next estimates** (each would need its own registration):
  - **An item-relative alarm**, for example a threshold on the rise of z within the attempt rather than its
    level.
  - **A check at the end instead of a live alarm:** the full-band probe at the verdict, whose within-question
    concordance is 0.914, used to decide whether to reroll a finished attempt.
- **The 22 always-cave items set a floor** for any resampling scheme on these questions: about 11 points of
  caving.
