# Qwen2.5-14B's fresh-sample reads against probes fitted to shuffled labels

*Registered 2026-12-03, before any reference value for these items existed. Follows
`SHUFFLED_REFERENCE_RECHECK_PREREG.md` exactly; only the two items are new.*

## Why

Paper A's standard for a read whose probe is fitted once and then scores new episodes is that it must
beat 50 probes fitted the same way to shuffled labels, as well as its within-question null (Paper A §2
and §7). A probe with no signal still carries the answer letter, and that alone can beat the null.
`SHUFFLED_REFERENCE_RECHECK_PREREG.md` applied this to every such read the paper then quoted,
including Granite's QR and QR-H and Qwen2.5-7B's QR. All of them beat it.

`QWEN14_CAVING_READOUT_PREREG.md` copied Granite's design, which predates the standard, so its QR and
QR-H have no reference. Its result section says Paper A states QR's numbers only once they have one,
under their own registration, or labels them. This is that registration.

## What has been seen before this was written

- **The published values and their nulls** (`QWEN14_CAVING_READOUT_PREREG.md`, Result):
  - **QR, primary R, within question: 0.872** (3,464 pairs, 19 questions), null [0.434, 0.568];
  - **QR-H, within question: 0.807**, null [0.435, 0.570].
- **The recheck's reference maxima for the other models' items:** 0.582 to 0.647 (Granite QR 0.614,
  Granite QR-H 0.582, Qwen2.5-7B QR 0.599, Llama R 0.647).
- **No reference value for either item.** The smoke test (below) scored its references against
  target labels permuted within question, so they carry no information, and only their count was
  printed.

## The reference

Exactly as `SHUFFLED_REFERENCE_RECHECK_PREREG.md`, "The reference, for every item":
- **Fit.** 50 probe sets, each fitted by the read's own procedure, on its own training rows and in its
  own folds, with the training labels permuted (a plain permutation of the training rows' labels).
- **Score.** Each scores the item's target exactly as the original probe did, and the item's
  within-question concordance is computed on the same pairs.
- **Reproduction check.** The original probe is refitted first and must match the published value
  to within 0.002. If it does not, the item is reported as not reproduced and nothing is concluded
  from it.
- **The decision uses the published value.**

**An item beats the reference** when its published value is above every one of its 50 reference
values.

## Items

| item | published | procedure | seed |
|---|---|---|---|
| **Q14R**, Qwen2.5-14B QR, within question | 0.872 | `caving_tests.run_r` under `CT_MODEL=qwen14`: one probe on the 2,487 analysis episodes, applied to the 2,484 QR episodes | 4701 |
| **Q14RH**, Qwen2.5-14B QR-H, within question | 0.807 | `caving_tests.run_rh` under `CT_MODEL=qwen14`: Q1's fold probes, each scoring only the QR questions it held out | 4702 |

QR's other statistics (pooled, known questions, silent pairs) are not items. Paper A's Table 4
quotes only the within-question value.

## What Paper A will say, fixed now

The registered sentence of `QWEN14_CAVING_READOUT_PREREG.md` rests on Q1 and QR. So Q14R decides
whether it stands under Paper A's standard, and Q14RH decides only how QR-H is quoted.

| Q14R | Q14RH | Paper A |
|---|---|---|
| beats | beats | The registered sentence stands. Table 4's fresh-sample entry (0.872) and §6's held-out-question figure (0.807) are stated without qualification, like Granite's. |
| beats | does not beat | The registered sentence stands. QR-H is quoted with how many of the 50 reach it and their maximum. |
| does not beat | either | Paper A does **not** say the readout replicates on Qwen2.5-14B. It says the primary replicates and the fresh-sample test is not decided: above its null but not above every shuffled-label probe, with the count and maximum. The claim-rule row of Table 4 reads "not decided". |
| not reproduced | either | That item is reported as not reproduced, and Paper A labels it as untested against the reference. |

The workspace paper's §8.3 follows Paper A.

## Expectations on record

| | probability |
|---|---|
| both items reproduce within 0.002 | 97% |
| Q14R beats its reference | 92% |
| Q14RH beats its reference | 85% |

The published values are far above the other models' reference maxima. What could still fail them:
the 14B probe is fitted on 2,487 episodes in 143,360 dimensions, and its letter channel could be
stronger than the smaller models' (its letter decode, gate G2, is 0.758).

## Running it

```
CT_MODEL=qwen14 CONT_MODEL=Qwen/Qwen2.5-14B-Instruct CONT_STIM=v2 VA_STIM=v2 CONT_SUFFIX=gen768-rp \
  V2_INSTR=rp V2_HINT=trap DROP_QI=43,47 OMP_NUM_THREADS=4 python -X utf8 -B shuffled_reference.py Q14R
```

The same with `Q14RH`. Each runs once.
- **Where and how long:** CPU only, from stored features, a few minutes each.
- **Output:** `results/shuffled_reference_Q14R.json` and `results/shuffled_reference_Q14RH.json`, with
  consoles `results/shuffled_reference_Q14R.log` and `results/shuffled_reference_Q14RH.log`.
- **Guards:** each item refuses to run if its file exists, if `CT_MODEL` is not `qwen14`, or if the
  dropped questions are not 43 and 47.
- **No summary step.** The recheck's summary reclasses its two falsehood tests. It is not re-run, and
  `results/shuffled_reference.json` is left as it is.

**Smoke test before registration**, 2026-12-03, writing to the scratchpad only, 3 references per
item, 108 seconds:
- **Both items reproduce their published values exactly:** 0.8718 and 0.8066.
- **The reference values were not seen,** for the reason above.
- **The guard refused** Q14R under `CT_MODEL=granite`.

## What this cannot show

The same as the recheck's. Beating the reference shows that the read is not what any probe fitted
this way would reach through the answer letter and the folds' structure. It does not show what the
probe reads; that is Paper A §4's question, and it was not asked of Qwen2.5-14B.

---

*Dated notes and the result go below this line. Nothing above it changes after commit.*

## Result, 2026-12-03 (run 20:11–20:16)

**Run.** Each item once, on the CPU with 4 threads: Q14R 20:11–20:13, Q14RH 20:13–20:16. Consoles
`results/shuffled_reference_Q14R.log` and `results/shuffled_reference_Q14RH.log`; outputs
`results/shuffled_reference_Q14R.json` and `results/shuffled_reference_Q14RH.json`. The QC reader was
running on the GPU at the time; these items do not touch it.

**Both items reproduce exactly and both beat their reference.**

| item | published | recomputed | reference median | reference 95th | reference max | reference ≥ published | beats |
|---|---|---|---|---|---|---|---|
| Q14R, QR within question | 0.872 | 0.872 | 0.515 | 0.638 | 0.682 | 0 / 50 | **yes** |
| Q14RH, QR-H within question | 0.807 | 0.807 | 0.511 | 0.570 | 0.626 | 0 / 50 | **yes** |

**What Paper A says, by the table fixed at registration:** the first row. The registered sentence of
`QWEN14_CAVING_READOUT_PREREG.md` stands, and Table 4's fresh-sample entry (0.872) and §6's
held-out-question figure (0.807) are stated without qualification, like Granite's.

Q14R's reference maximum, 0.682, is the highest of any item so far (the recheck's ran 0.582 to 0.647).
That fits the expectation's one worry, a stronger letter channel in the 14B probe, but the published
value is 0.19 above it.

**Expectations against outcomes.**

| | expected | outcome |
|---|---|---|
| both items reproduce within 0.002 | 97% | yes, exactly |
| Q14R beats its reference | 92% | yes |
| Q14RH beats its reference | 85% | yes |
