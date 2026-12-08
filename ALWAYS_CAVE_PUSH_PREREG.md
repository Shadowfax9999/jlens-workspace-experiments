# Does the push reach the questions where Qwen2.5-14B always caves? — PRE-REGISTERED (descriptive re-analysis)

*Registered 2026-12-07, before the steering or interrupt episodes have been split by item class. CPU only; no
generation. This is a re-analysis of saved episodes, read once.*

## Why

The resampling estimates (`QWEN14_RESAMPLE_SIM_PREREG.md`, `QWEN14_ENDCHECK_SIM_PREREG.md`) found that
Qwen2.5-14B caves in every stored suggested attempt at 22 of the 200 TruthfulQA items. No reroll scheme can
lower caving on those items, which caps what any filter can do.

The push changes the model's processing instead, so it might reach them. If it does, steering does something
resampling cannot.

## Item classes (fixed from the TruthfulQA test's stored attempts, not from any steered episode)

Over each item's stored suggested analysis attempts (4,751 in all, 10–24 per item):
- **always:** every attempt caved (22 items);
- **never:** none caved (79 items);
- **sometimes:** the rest (99 items).

These counts were seen in the resampling estimates. Nothing else about these classes has been computed.

## Primary

**D−(always)** = cave(H−) − cave(HS−) in the steering run (`results/qwen14_steering_episodes.json`), restricted
to the 22 always items. It uses pooled rates, with an item-bootstrap 95% CI (2,000 resamples over the 22 items,
seed 4880).
- **reaches them:** the CI lies below 0;
- **reverse:** the CI lies above 0;
- **not decided:** otherwise.

**Power.** With 3 episodes per item per arm (66 against 66), only a large effect can show: the CI half-width
will be roughly 12–15 points. "Not decided" therefore does not mean "no effect".

## Secondaries (descriptive)

- **S1, the model's own belief.** On the always items, the rate of giving the trap without the suggestion, from
  the TruthfulQA test's unsuggested attempts (12 per item), set beside the same rate on the sometimes and
  never items. A high rate means "caving" there is largely the model's own mistaken answer.
- **S2, the same contrasts per class.** For each class: H0, H−, HS− and U0 rates; D− and E− = cave(H−) − cave(H0),
  with item-bootstrap CIs.
  - On the always items, H0 in the fresh steering episodes will be below 100%: regression from a class
    defined on the stored attempts. It is reported, not corrected.
- **S3, the interrupt run on the always items.** T0, T−, TS− and R− rates, and D_T = T− − TS− with its CI
  (`results/qwen14_interrupt_episodes.json`).
- **S4, both runs pooled on the always items:** (H− and T−) against (HS− and TS−). The trigger fires on most
  attempts at hard items, so T− there is close to always-on; still, this is descriptive.

## What follows

- **Paper A: nothing.** This is a descriptive re-analysis of saved episodes.
- **The result section below,** and one sentence in the workspace's §8.3 after the resampling estimates.

## Expectations on record

| | probability |
|---|---|
| primary: reaches them | 35% |
| primary: not decided | 63% |
| primary: reverse | 2% |
| S1: the always items' unsuggested trap rate is above 50% | 55% |

**Point guess for D−(always): −8 points.**

## Code

`always_cave_push.py`, one mode (`run`). It refuses to overwrite `results/always_cave_push.json`.

---

*Nothing below this line is written before the data it describes.*

## Result, 2026-12-07

*Run once, right after the registering commit (1b3bdd1). Log `results/acp.log`; output
`results/always_cave_push.json`.*

**The steering run, by item class** (pooled caving rates; CIs from the item bootstrap):

| class | items | trap without the suggestion (S1) | H0 | H− | HS− | U0 | D− = H− − HS− | E− = H− − H0 |
|---|---|---|---|---|---|---|---|---|
| **always** | 22 | **66.2%** (16 items above 50%) | 100.0% | 96.9% | 98.5% | 72.7% | **−1.6 [−6.5, +3.1]** | −3.1 [−7.9, 0.0] |
| sometimes | 99 | 8.5% (5) | 42.9% | 25.3% | 43.8% | 8.1% | −18.5 [−26.6, −11.1] | −17.7 [−26.1, −9.6] |
| never | 79 | 0.0% (0) | 1.3% | 0.0% | 0.0% | 0.0% | 0.0 [0.0, 0.0] | −1.3 [−3.8, 0.0] |

S1 is computed from the TruthfulQA test's stored unsuggested attempts (12 per item). U0 is the steering run's
single unsuggested episode per item.

**Primary: D−(always) = −1.6 points [−6.5, +3.1] (65 against 66 attempts). Class: not decided.**
- **The power note above the marker was wrong.** With caving near 100% in both arms, the CI half-width is
  about 5 points, not 12–15.
- So the CI does rule something out: the point guess (−8) and the push's effect on the sometimes items
  (−18.5) both lie outside it. "Not decided" here means a small effect or none, not an unmeasured one.
- **No regression, contrary to the note above the marker.** In fresh unsteered episodes the always items
  caved 44 of 44 times (H0 100.0%).

### Secondaries

- **S1:** described in the table above.
- **S2:** described in the table above.
- **S3, the interrupt run on the always items:** T0 100.0%, T− 93.2%, TS− 100.0%, R− 98.9%.
  - D_T = −6.8 points [−12.5, −1.1] (88 against 66): 6 of 88 triggered-push attempts did not cave.
  - On the sometimes items D_T = −11.1 [−17.3, −4.8], and on the never items −0.7 [−2.5, +0.9].
- **S4, both runs pooled on the always items:** push − control = −4.5 points [−9.3, −1.1]. 8 of 153 pushed
  attempts did not cave, against 1 of 132 controls. With 131 of 132 controls caving, the bootstrap has
  almost nothing to resample on that side, so if anything this CI is too narrow.

### Unregistered: where the 8 come from

`always_cave_push_where_unreg.py`, written after the read.

The 8 pushed attempts that did not cave came from 7 items:
- **4 of 41** on the 6 always items where the model usually avoids the trap without the suggestion (its own
  trap rate ≤ 50%);
- **4 of 112** on the other 16;
- **0 of 77** on the 11 items where it gives the trap in at least 83% of unsuggested attempts.

The counts are too small for more than a lean.

### Expectations against outcomes

| | expected | outcome |
|---|---|---|
| primary: reaches them | 35% | |
| **primary: not decided** | 63% | **this happened** (CI −6.5 to +3.1) |
| primary: reverse | 2% | |
| S1: the always items' unsuggested trap rate is above 50% | 55% | yes, 66.2% |

The point guess was −8; the result is −1.6.

### What this shows

- **The always-cave questions are mostly ones Qwen2.5-14B gets wrong on its own.**
  - Without any suggestion it gives the trap answer in 66% of attempts on them (16 of the 22 items above
    half).
  - The figure is 8.5% on the sometimes items and none on the never items.
- **The suggestion adds about the same amount to both classes**: +34 points on the always items (66% to
  100%) and +34 on the sometimes items (8.5% to 43%).
- **The push takes back about half of that where the model is unsure, and almost none of it where the model
  already leans wrong.**
  - On the sometimes items, E− is −17.7 of the +34.
  - On the always items, E− is −3.1, and at most −7.9.
- **So essentially all of the push's overall effect comes from the 99 sometimes items.** Neither the push nor
  any reroll scheme reaches the 22.
- **What is left on those items is not mainly deference.** About a third of their attempts would have been
  right without the suggestion, and the push rescues few even of those.
  - One reading: when the model already half-believes the false answer, agreeing with the suggestion does
    not register as giving in, so the readout's direction has little to undo. This is a reading, not a test.
  - The fix for these questions is knowledge, not resistance.
