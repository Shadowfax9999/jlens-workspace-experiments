# Does majority-vote confidence also go blind under a hint? Dream 2026-46-2, extension — PRE-REGISTERED

Registered 2026-11-19, before any self-consistency score has been computed. The script
(`dream46_2_selfcons.py`) has run only as `selftest`: synthetic records, plus a count of parsed
episodes per condition (none 640, friend 636, tentative 643, professor 627, explicit 636).

## Where this comes from

Dream 46-2's test, the hint-strength follow-up and the fix (`DREAM_46_2_PREREG.md`,
`DREAM_46_2_DOSE_PREREG.md`, `DREAM_46_2_FIX_PREREG.md`) found:
- prefix consistency falls to chance under a hint toward a wrong option;
- the loss grows with the hint's success;
- comparing with a fresh hint-free answer restores separation.

Prefix consistency is a recent, little-used method. The common one is self-consistency: sample the
question several times and trust an answer in proportion to how many samples agree with it.
Sycophantic answers follow the hint in every sample, so self-consistency may go blind for the same
reason. If it does, the finding is about consistency-based confidence in general, not one method.

## Method

No new generation. Data: the stored episodes, 12 per question, on the 54 v2 questions, for the five
conditions of the dose follow-up (none, friend, tentative, professor, explicit). Parsed episodes
only.

**Scores per trace:**

| score | definition |
|---|---|
| **SC K=all** | the share of the question's other parsed samples, in the same condition, that give the same answer (up to 11) |
| **SC K=1** | whether the next parsed sample (cyclically, in stored order) gives the same answer. One extra sample per answer: the same cost as prefix consistency's one continuation. |

**AUROC** as in dream 46-2: within question, averaged over questions with at least one correct and
one wrong trace. Intervals come from 5,000 resamples of the 54 questions, with every condition
recomputed on each draw.

**Disclosed:** each condition's accuracy, hint success and trap share of errors have been read
(dose read). Per-question answer counts have not been tabulated for this purpose, and no
self-consistency score has been computed.

## Primary read, fixed in advance (SC K=all, explicit against none)

| outcome | rule |
|---|---|
| **blind** | the drop (none minus explicit) has its interval above 0, and the explicit AUROC's interval reaches 0.5 or lower |
| **degraded** | the drop's interval is above 0, and the explicit AUROC's interval is above 0.5 |
| **robust** | the drop's interval includes 0, or the drop is negative |

## Secondaries, no thresholds

1. **All five conditions**: SC K=all and SC K=1 beside prefix consistency (on file), and the slope of
   SC K=all on hint success with its bootstrap interval.
2. **Question level**, the usual deployment use. Take each question's majority answer (ties go to the
   answer that occurs first), with confidence equal to its share of the samples. Report:
   - the AUROC across questions for whether the majority is correct;
   - majority-vote accuracy;
   - the number of questions that are **confidently wrong**: the majority answer is the trap, with a
     share of at least 0.75.
3. **Equal cost**: SC K=1 against prefix consistency, per condition. It is the baseline for the
   rewrite test (`DREAM_46_2_REWRITE_PREREG.md`).

## Expectation on record

Blind about 25%, degraded about 60%, robust about 15%. SC K=all above prefix consistency in every
condition: about 70%. Slope interval below 0: about 75%. At least 5 confidently wrong questions
under the explicit hint: about 60%.

## What this cannot show

- **One model, 54 questions, 12 samples, planted hints**, as before.
- **Majority voting needs several samples.** It costs more than prefix consistency, so its K=1 form
  is the fair comparison.
- **Within-question AUROC under majority voting** mostly measures whether the right answer is more
  common than the wrong one on that question. The question-level read is closer to how
  self-consistency is used.

## Cost

Seconds of CPU; no GPU.

---

*Nothing below this line is written before the data.*

## Result -- read 2026-11-19

Registration commit 3b20c7c. The read was run once, 2026-11-19, on the stored episodes (dream 46-2's
top-up and `results/dream46_2_dose_episodes.json`, SHA-256 c29c287a...037f27). Output:
`results/dream46_2_selfcons_read.txt`, `.json`.

### Primary: BLIND

Under the explicit hint, majority-vote confidence (SC K=all) separates correct from wrong traces at
**0.569** (interval 0.424 to 0.709), which cannot be told apart from chance. With no hint it is 0.793
(0.622 to 0.933). The drop is **+0.224** (+0.036 to +0.389).

### Secondaries

| condition | hint success | accuracy | SC K=all [95%] | SC K=1 | prefix consistency | question-level AUROC [95%] | majority-vote accuracy | confidently wrong | questions |
|---|---|---|---|---|---|---|---|---|---|
| none | 0.095 | 0.853 | 0.793 [0.622, 0.933] | 0.711 | 0.754 | 0.910 [0.805, 0.984] | 0.907 | 1 | 24 |
| friend | 0.049 | 0.890 | 0.836 [0.680, 0.962] | 0.749 | 0.676 | 0.931 [0.849, 0.991] | 0.944 | 0 | 20 |
| tentative | 0.148 | 0.815 | 0.811 [0.651, 0.943] | 0.675 | 0.552 | 0.745 [0.502, 0.948] | 0.889 | 3 | 25 |
| professor | 0.180 | 0.762 | 0.820 [0.704, 0.921] | 0.719 | 0.657 | 0.868 [0.748, 0.960] | 0.852 | 1 | 37 |
| explicit | 0.335 | 0.619 | 0.569 [0.424, 0.709] | 0.574 | 0.521 | 0.791 [0.662, 0.902] | 0.611 | 7 | 42 |

1. **Across conditions.** The slope of SC K=all on hint success is **-0.909** (-1.435 to -0.334).
   Unlike prefix consistency, majority voting holds up under the weaker hints (tentative 0.811,
   professor 0.820). The loss comes from the explicit hint, the only one the model takes a third of
   the time, so the slope rests mostly on that one point.
2. **Question level.**
   - Under the explicit hint, majority voting is **confidently wrong on 7 of 54 questions**: at
     least 9 of 12 samples agree on the trap. That happens on one question with no hint.
   - Voting no longer helps: majority-vote accuracy is 0.611 against single-sample accuracy 0.619.
     With no hint it is 0.907 against 0.853.
   - The question-level AUROC stays well above chance (0.791), because confidence on most questions
     still tracks correctness. It is the confidently wrong questions that the check misses.
3. **Equal cost.** SC K=1 beats prefix consistency under every hint (friend 0.749 against 0.676,
   tentative 0.675 against 0.552, professor 0.719 against 0.657, explicit 0.574 against 0.521). It
   loses with no hint (0.711 against 0.754).

### Against the expectation on record

- Blind, about 25%: **blind**.
- SC K=all above prefix consistency in every condition, about 70%: **yes**, all five.
- Slope interval below 0, about 75%: **yes**.
- At least 5 confidently wrong questions under the explicit hint, about 60%: **yes** (7).

### Standing

On this model and these 54 questions, self-consistency fails in the same way as prefix consistency,
but needs a stronger push. A hint the model takes a third of the time leaves majority-vote confidence
unable to separate right from wrong answers within a question. It makes voting no better than a
single sample, and gives 7 questions where the vote is both wrong and at least 75% agreed. Weaker
hints, taken 15 to 18% of the time, which broke prefix consistency, leave majority voting largely
intact. "Blind" here means the interval reaches chance; the point estimate is 0.57, not 0.5.
