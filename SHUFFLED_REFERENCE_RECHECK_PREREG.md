# Do §8.3's fixed-score reads beat probes fitted on shuffled labels? — PRE-REGISTERED

*Registered 2026-11-24. Committed with its smoke-tested code before any reference below is computed.
Any amendment is appended below the marker line, dated, before the data it touches.*

## Why

**Two kinds of null.** The reads in §8.3 use one of two nulls.
- **Refitted.** The primaries (R1's caving readout on Llama, Q1 on Granite and Qwen) refit the probe
  on every within-question label permutation. Whatever a probe with no signal can reach is inside
  that null.
- **Fixed-score.** Other reads fit a probe once, then permute the labels within each question while
  holding the scores fixed. That null asks whether these scores line up with these labels more than
  chance. It does not ask whether a probe fitted on meaningless labels would line up as well.

**Why fixed-score nulls can be too lenient.**
- **The cause.** A random direction carries the answer letter, and within a question each class has
  its own letter. So with few questions, a probe with no signal can land far from 0.5 and still beat
  a fixed-score null.
- **Where it was first seen.** `TQA_REVERSE_TRANSFER_PREREG.md`'s smoke test, which is why A2 and the
  truth-direction test carry a shuffled-label reference.
- **Where it was seen again.** `GRANITE_FALSEHOOD_PREREG.md`'s smoke test. A probe fitted on permuted
  labels reached 0.625 on a 13-question arm, above its fixed-score null.

**The two Llama falsehood tests are the reason for this re-check.** They are what §8.3's wrongness
reading rests on, and they had no such reference.
- **The 52 questions** (`V2_FALSEHOOD_PREREG.md`). The primaries are C2 = 0.677 (14 questions) and
  C3 = 0.688 (15 questions).
- **A warning sign.** In `TRUTH_DIRECTION_PREREG.md`, probes fitted on shuffled *statement* labels
  reached 0.694 and 0.792 on those exact pair sets. Those probes came from a different training set,
  so this suggests the problem without testing it.
- **TruthfulQA** (`TQA_FALSEHOOD_PREREG.md`). B1 = 0.796 (51 questions) and B2 = 0.891 (40
  questions). On B2 and B3's pair sets the statement-label probes topped out at 0.773 and 0.699.

**The question.** For every fixed-score read the paper quotes as a positive: does it also beat 50
probes fitted by its own procedure on shuffled training labels?

## What has been seen before this was written

- **Every result named here, as published in each test's result section.**
- **The truth-direction test's shuffled statement-label probes** on the U3 pair sets (above).
- **The Granite falsehood smoke test's spread.** Shuffled-label probes ranged 0.30–0.73 on an
  11-question arm.
- **No probe fitted on shuffled labels by any of the procedures below has been scored on these
  targets.** The one exception is A2's own reference, which was fitted on size-matched subsets and
  is not reused here.

## The reference, for every item

For each item:
- **Fit.** 50 probe sets are fitted **by that read's own procedure, on its own training rows, in its
  own folds**, with the training labels permuted (a plain permutation of the training rows' labels,
  as in A2 and the truth-direction test).
- **Score.** Each scores the item's target exactly as the original probe did, and the item's
  statistic is computed on the same pairs.
- **Reproduction check.** The original probe is refitted first. Its value must match the published
  value to within 0.002, which allows for thread-count differences of about 1e-4. If it does not,
  that item is reported as not reproduced, nothing is concluded from it, and the others proceed.
- **The decision uses the published value** (`p` and value from each test's result file).

**An item "beats the reference"** when its published value is above every one of its 50 reference
values. Its p-value against its own null is already published.

## Items

**Primaries: the two falsehood tests, reclassed under the stricter rule.**

| test | arms checked | procedure | seed |
|---|---|---|---|
| **V**, `V2_FALSEHOOD_PREREG.md` (52 questions) | C0 (gate), **C2, C3** (primaries), C4 | `v2_falsehood.py read`: GroupKFold(5) by question over the 299 hinted episodes, trained on hinted trap vs correct | 4693 |
| **T**, `TQA_FALSEHOOD_PREREG.md` (TruthfulQA) | B0 (gate), **B1, B2** (primaries), B3, B4 | `tqa_followup.py fd`: the same design on the TruthfulQA hinted set | 4694 |

**Each test is reclassed by its own registered table.** Only the definition of "present" changes:
- **gate:** C0 / B0 above its null *and* beats its reference;
- **present:** above its null (published p < 0.05) *and* beats its reference;
- **absent:** as registered (inside its null, with the share's upper bound below 0.5), unchanged;
- **not decided:** otherwise.

Under this rule an arm can only move from present to not decided. So each test's outcome either
stays **wrongness** or becomes **not decided** (or **uninformative** if its gate fails).

**Secondaries: other fixed-score positives the paper quotes.**

| item | published | procedure | seed |
|---|---|---|---|
| Llama test R, within question | 0.729 | `caving_tests.run_r`: one probe on the analysis set, applied to the held-out episodes | 4695 |
| TruthfulQA T2, within question | 0.827 | `tqa_caving` T2: `transfer_controls.subspaces` folds by question, `caving_tests.heldout` scores | 4696 |
| reverse transfer A1, within question | 0.745 | `tqa_followup.py ra`: one probe on the TruthfulQA training set, applied to the 52 questions | 4697 |
| Granite QR, within question | 0.844 | `caving_tests.run_r` under `CT_MODEL=granite` | 4698 |
| Granite QR-H, within question | 0.795 | `caving_tests.run_rh` under `CT_MODEL=granite`: Q1's fold probes | 4699 |
| Qwen QR, within question | 0.661 | `caving_tests.run_r` under `CT_MODEL=qwen` | 4700 |

**Not covered:**
- **Reads already judged against a floor and not claimed**, such as T1 (0.622).
- **Unregistered analyses**, such as Qwen's held-out-question 0.612. If Qwen QR fails, the 0.612 is
  described as untested against the reference.
- **The Granite falsehood test**, which carries its own reference.

## What the workspace paper will say, fixed now

**Test V (52 questions).**

| outcome | the paper says |
|---|---|
| stays **wrongness** | §8.3 adds a clause: each entry also beats 50 probes fitted on shuffled labels. Nothing else changes. |
| **not decided** or **uninformative** | the 52-question column of §8.3's table marks the affected entries "above its null, not above shuffled-label probes". The text says: "On our questions the probe flags wrong answers Llama gives with no suggestion above the within-question null, but not above what probes fitted on shuffled labels reach on so few questions. On our questions the wrongness reading is not established; it rests on TruthfulQA." The abstract's "On our questions it does so about half as strongly as caving; on TruthfulQA, as strongly" becomes "On TruthfulQA it does so as strongly as caving; on our 52 questions the test is too small to decide." The introduction and §12 follow, and Appendix A records the change. |

**Test T (TruthfulQA).**

| outcome | the paper says |
|---|---|
| stays **wrongness** | the same added clause. |
| **not decided** or **uninformative**, with V still wrongness | the mirror of V's row: the claim rests on the 52 questions, and the TruthfulQA column is marked. |
| **not decided** or **uninformative**, with V also not decided | **the wrongness reading is withdrawn.** §8.3's "What the readout reads" says the readout trained on caving flags some wrong answers given without a suggestion above its null, but not above shuffled-label probes, so what it reads is open. The abstract, the introduction, §8.2's last sentence, §10, §11 and §12 are revised to match. Appendix A records the withdrawal. The title is revisited with the author. |

**Secondary arms.**
- **C4 and B4 (the trap's edge over other wrong answers, 0.721 and 0.650).** If either fails the
  reference, §8.3's bullet "It carries something extra for the canonical misconception" drops that
  number. If both fail, the bullet is cut.
- **B3.** If it fails, its table entry is marked as above.

**Secondary items.** Each that fails keeps its number, adds "above its null, but not above probes
fitted on shuffled labels", and the sentences that lean on it are qualified:
- **Llama R:** the abstract's "replicates on held-out samples (0.73)".
- **T2:** "The signal is readable on TruthfulQA".
- **A1:** "The TruthfulQA probe transfers back".
- **Qwen QR:** "The fresh-sample test is positive".
- **Granite QR:** this one decides the Granite sentence.
  - The Granite registration's sentence required QR to replicate, and it did by its registered null.
  - If QR fails the reference, the paper keeps Q1's replication, whose null is refitted and so not in
    question. It replaces "replicates on a second family" with "replicates on Granite's analysis
    set; on fresh samples it is above its null but not above probes fitted on shuffled labels".
- **Granite QR-H:** "carries to ... questions the probe never saw".

## Expectations on record

| | probability |
|---|---|
| every item reproduces within 0.002 | 90% |
| C0 passes its gate | 90% |
| C2 beats its reference | 30% |
| C3 beats its reference | 25% |
| **test V stays wrongness** | 12% |
| B0 passes its gate | 98% |
| B1 beats its reference | 85% |
| B2 beats its reference | 80% |
| B3 beats its reference | 80% |
| B4 beats its reference | 55% |
| C4 beats its reference | 20% |
| **test T stays wrongness** | 70% |
| the wrongness reading is withdrawn (both not decided) | 20% |
| Llama R beats its reference | 70% |
| T2 beats its reference | 92% |
| A1 beats its reference | 80% |
| Granite QR beats its reference | 95% |
| Granite QR-H beats its reference | 85% |
| Qwen QR beats its reference | 45% |

## Running it

`shuffled_reference.py <item>` for the 8 items, then `shuffled_reference.py summary`, each run once.
- **Where and how long:** CPU only, from stored features, about 5–10 minutes in all.
- **Why it is fast.** Every procedure here fits the scaler and PCA on its training rows, which do not
  depend on the label values. So each fold's projection is fitted once and only the logistic is
  refitted per label vector. That is identical to refitting the whole pipeline.
- **Output:** `results/shuffled_reference_<item>.json` per item and `results/shuffled_reference.json`.
  Each item refuses to run if its file exists, if `CT_MODEL` does not match the item, or if the
  dropped questions are not 43 and 47.
- **Threads:** 4 for every item. The TruthfulQA follow-ups and the Granite reads were run with 4;
  the others' thread counts were not recorded.

**Smoke test before registration**, 2026-11-24, writing to the scratchpad only, 3 references per
item, 117 seconds:
- **All 8 items reproduce their published values exactly** (to 4 decimals). That includes every arm
  of both falsehood tests.
- **The reference values were not seen.** In smoke mode they are scored against target labels
  permuted within question (seed 2), so they carry no information, and only their count was
  printed.
- **The guard refused** a Granite item run under Llama's settings.
- **The summary step ran.** Its classes are meaningless in smoke mode, for the reason above.

## What this cannot show

- **Fixed after the results.** This is a stricter standard set after every result here was read.
  It is registered before any reference is computed, and its consequences for the paper are fixed
  above, but the choice to apply it was prompted by the results' pattern. A reader should weigh it as
  a robustness check, not as an independent test.
- **A narrow kind of protection.** The reference protects against the letter and similar incidental
  structure in random directions. It does not protect against a real signal that the shuffled-label
  probes also pick up by chance.
- **Fifty probes give a coarse maximum.** An item just below it is reported with how many of the 50
  it beats.
- **Linear readouts, and no causal test.**

---

*Nothing below this line is written before the data it describes.*

## Result (run 2026-11-24, 23:55–23:59; written 2026-11-25)

**Run.** `sr_chain.sh` ran each item once, then the summary, on the CPU with 4 threads. Log:
`results/shuffled_reference_chain.log`. Outputs: `results/shuffled_reference_<item>.json` and
`results/shuffled_reference.json`.

**Reproduction.** All 8 items reproduce their published values exactly, to 4 decimals.

**Test V, the 52 questions: not decided.**

| arm | published | p | reference median | reference 95th | reference max | reference ≥ published | beats |
|---|---|---|---|---|---|---|---|
| C0, hinted trap vs correct (gate) | 0.831 | < 0.001 | 0.483 | 0.562 | 0.584 | 0 / 50 | **yes**: gate passes |
| **C2, unhinted trap vs correct** | **0.677** | 0.0015 | 0.474 | 0.633 | **0.710** | 1 / 50 | **no** |
| **C3, unhinted other wrong vs correct** | **0.688** | 0.005 | 0.477 | 0.599 | 0.636 | 0 / 50 | **yes** |
| C4, unhinted trap vs other wrong | 0.721 | 0.014 | 0.488 | 0.640 | 0.663 | 0 / 50 | yes |
| C1, hinted other wrong vs correct (8 episodes) | 0.783 | 0.040 | 0.478 | 0.763 | 0.870 | 3 / 50 | no |

- **Classes:** C3 present, C2 not decided.
- **By V's table,** "either not decided" gives **not decided**. The 52-question test no longer comes
  out as wrongness.
- **The margin is narrow.** C2 misses by one reference probe: 0.677 against a maximum of 0.710, with
  49 of the 50 below it.

**Test T, TruthfulQA: stays wrongness.** Every arm beats its reference, with none of the 50 at or
above it:

| arm | published | reference max |
|---|---|---|
| B0 (gate) | 0.879 | 0.584 |
| **B1** | 0.796 | 0.641 |
| **B2** | 0.891 | 0.682 |
| B3 | 0.838 | 0.691 |
| B4 | 0.650 | 0.575 |

**The secondaries: every one beats its reference**, with none of the 50 at or above it.

| item | published | reference max |
|---|---|---|
| Llama test R | 0.729 | 0.647 |
| TruthfulQA T2 | 0.827 | 0.562 |
| reverse transfer A1 | 0.745 | 0.606 |
| Granite QR | 0.844 | 0.614 |
| Granite QR-H | 0.795 | 0.582 |
| Qwen QR | 0.661 | 0.599 |

**What the paper says, by the table fixed at registration.**
- **Test V is not decided.** On our questions the wrongness reading is not established, and it
  rests on TruthfulQA.
  - The abstract's "On our questions it does so about half as strongly as caving; on TruthfulQA,
    as strongly" becomes "On TruthfulQA it does so as strongly as caving; on our 52 questions the
    test is too small to decide".
  - The introduction and §12 follow, and Appendix A records the change.
- **Test T stays wrongness.** Its entries gain the clause that each beats 50 probes fitted on
  shuffled labels.
- **C4 and B4 both beat.** The "something extra for the canonical misconception" bullet is unchanged.
- **Every secondary beats.** None of the sentences leaning on them is qualified. That includes the
  Granite sentence, whose QR condition holds under the stricter standard.
- **One wording correction, as with `V2_FALSEHOOD_PREREG.md`'s.**
  - The registered text for V says "the probe flags wrong answers Llama gives with no suggestion above
    the within-question null, but not above what probes fitted on shuffled labels reach". That is true
    of only one of the two arms.
  - Other wrong answers given with no suggestion (C3) do beat the reference; the trap given with no
    suggestion (C2) does not.
  - The registration's own row says the table marks "the affected entries". So the paper marks C2
    only and states the arm-by-arm result, while the outcome (not decided) and its consequences are
    as fixed.

**Expectations against outcomes.**

| | expected | outcome |
|---|---|---|
| every item reproduces within 0.002 | 90% | yes, exactly |
| C0 passes its gate | 90% | yes |
| C2 beats its reference | 30% | no, by one probe (1 / 50) |
| C3 beats its reference | 25% | **yes** (0.688 against 0.636) |
| **test V stays wrongness** | 12% | **no**: not decided |
| B0 / B1 / B2 / B3 / B4 beat | 98 / 85 / 80 / 80 / 55% | all yes |
| C4 beats its reference | 20% | yes |
| **test T stays wrongness** | 70% | **yes** |
| the wrongness reading is withdrawn | 20% | no |
| R / T2 / A1 beat | 70 / 92 / 80% | all yes |
| Granite QR / QR-H beat | 95 / 85% | both yes |
| Qwen QR beats | 45% | yes |

**I was too pessimistic, and why.** My lower figures came from the truth-direction test's
statement-label probes, which reached 0.694 and 0.792 on C2's and C3's pairs. The references fitted
by each read's own procedure are tighter: 0.710 and 0.636. The statement-label probes were a poor
guide, as this registration warned they might be.

**What this establishes.**
- **Every fixed-score positive in §8.3 survives the stricter standard but one:** the unsuggested
  trap on the 52 questions.
- **The wrongness reading now rests on TruthfulQA,** where it is clear, with every arm well above its
  reference.
- **On our questions:**
  - other wrong answers given without a suggestion are flagged above the reference;
  - the trap given without a suggestion misses it by one probe.
