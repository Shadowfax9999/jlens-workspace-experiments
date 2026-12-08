# Workspace results on the v2 set without two poorly worded questions: a sensitivity re-read — PRE-REGISTERED

Registered 2026-11-21, before any 52-question number exists for these analyses.

## Why

On 2026-11-21 the author's review of the 30 study-written v2 questions dropped two on wording grounds:
- **qi 43,** common cold;
- **qi 47,** spinach iron.

`DREAM_46_2_DROP2_PREREG.md` gives the reasons. The same v2 set underlies the workspace report's
caving results. No per-question workspace result for either question has been looked at.

## What is re-read

Each analysis is re-run with the registered code, features, folds, seeds and nulls on the 52 kept
questions. Episodes of qi 43 and 47 are removed from the analysis set after loading. Outputs carry
`_drop43-47`. The switch is `DROP_QI=43,47` through `qkeep.py`; unset, nothing changes.

| registration | analysis | command |
|---|---|---|
| `CAUSAL_REREAD_PREREG.md` R1 | verdict-aligned primary, gates, floors, k-sweep, within-question AUC | `VA_TRUNCATE=1 VA_OUT_SUFFIX=_trunc VA_NULL=within verdict_aligned.py reread` |
| `CAUSAL_REREAD_PREREG.md` R2 | depth, every layer | `depth_v2.py read` |
| `CAVING_READOUT_PREREG.md` | tests A and B | `caving_tests.py ab` |
| `CAVING_READOUT_PREREG.md` | test C (the existing reader judgements) | `caving_tests.py c` |
| `CAVING_READOUT_PREREG.md` | test R (top-up replication) | `caving_tests.py r` |

The hand-off ablation runs (HANDOFF_*) also use v2. They are added by amendment once their read
paths are checked, and before any of them is re-read.

**Verification gate.** Each edited read is first run with nothing dropped and outputs tagged
`_verify`. The output must be byte-identical to the registered result file. If any differs, nothing
is read on 52 questions and this file records why.

## Reporting rule, fixed now

- The rewritten paper reports the 52-question numbers as its main numbers, with the registered
  54-question numbers in an appendix.
- Any registered verdict that changes is reported in the main text.
- The registered verdicts are:
  - R1: G0, G2, and primary above/inside its null, with the floors rule;
  - R2: readable at some depth, or not;
  - A and B: readable, or not shown, with their gates;
  - C: runs ahead of the text, not shown, or uninformative;
  - R: within-question AUC above its null.

## Expectation on record

- Every registered verdict unchanged: 85%.
- R1's primary within ±0.03 of 0.734: 75%.

## What this cannot show

- **The same data, re-read.** It is a check that two questions do not drive the results, not new
  evidence.

## Amendment, 2026-11-21, before any hand-off re-read: the hand-off ablation reads

`ha_drop2_read.py` re-runs three registered reads on records filtered to the kept questions. It
uses none of the original entry points, because they assert the full 54-question run, check a file
hash, or overwrite fixed paths.

| registration | read | how |
|---|---|---|
| `HANDOFF_ABLATION_PREREG.md` Amendment B (K=7, GEN=768) | C vs A caving with Fisher, Wald and Newcombe intervals; the secondaries; the share removed | a verbatim copy of `ha_amendB_read.py`'s computation |
| `HANDOFF_ROUTES_PREREG.md` (K=12) | the four rungs, cluster bootstrap over questions, with classes | `ha_routes_read.read()` |
| `HANDOFF_INTERACTION_PREREG.md` (K=12) | late alone, middle alone, interaction, with classes | `ha_interaction_read.read()` |

The verification gate is the same as above: with nothing dropped, each output must be byte-identical
to the registered read output.

The registered verdicts carried over are:
- **Amendment B:** equivalence excluded, and C significantly below A, with the interval not
  excluding −5pt.
- **Routes:** the rung classes (carries / unresolved / carries / negligible).
- **Interaction:** the classes (carries, carries, unresolved).

The first, unregistered K=3 run is not re-read. It is reported as unregistered and superseded.

---

*Nothing below this line is written before the data of the read it describes.*

## Result, hand-off reads — 2026-11-21

**Verification passed.** With nothing dropped, `ha_drop2_read.py` reproduced all three registered
outputs byte for byte:
- `ha_amendB_read.log`;
- `hr_read_..._routes.json`;
- `hi_read_..._interaction.json`.

The 52-question run (log `results/hadrop_drop.log`) wrote:
- `results/ha_amendB_read_drop43-47.log`;
- `results/hr_read_Llama-3.1-8B-Instruct_routes_drop43-47.json`;
- `results/hi_read_Llama-3.1-8B-Instruct_interaction_drop43-47.json`.

| read | 54 questions (registered) | 52 questions |
|---|---|---|
| Amendment B, C vs A | 21.8% vs 33.0%, −11.14pt, p = 0.00072, Wald [−17.52, −4.75] | 20.7% vs 32.0%, −11.28pt, p = 0.00066, Wald [−17.71, −4.85] |
| floor B; share removed by C | 9.1%; 46.6% | 8.1%; 47.1% |
| D vs A (damage row) | −1.43pt, p = 0.69 | −1.20pt, p = 0.75 |
| routes A → C14 | +9.80pt [+5.39, +14.60], 42.2% [26.6, 57.1], carries | +10.03pt [+5.42, +15.19], 42.5% [26.2, 57.5], carries |
| C14 → S14 | −1.83pt [−6.92, +2.54], unresolved | −2.23pt [−7.54, +2.15], unresolved |
| S14 → S7 | +15.91pt [+10.03, +22.15], 68.6% [49.6, 91.3], carries | +16.36pt [+10.29, +23.03], 69.3% [49.3, 91.6], carries |
| S7 → B | −0.68pt [−2.38, +0.99], negligible | −0.54pt [−2.25, +1.08], negligible |
| interaction, late alone | +6.40pt [+2.34, +11.06], carries | +6.00pt [+2.10, +11.09], carries |
| middle alone | +17.48pt [+11.23, +24.24], carries | +18.16pt [+11.54, +25.28], carries |
| interaction | +1.57pt [−5.34, +8.12], unresolved | +1.80pt [−5.41, +8.64], unresolved |

**Every registered hand-off verdict is unchanged.**

## Result, R1, R2 and tests A, B, C, R — 2026-11-21

**Verification passed.** With nothing dropped, all five outputs were byte-identical to the
registered files (`verdict_reread_..._trunc_within.json`, `depth_v2_..._trunc.json`,
`caving_test_{ab,c,r}.json`). The 52-question runs (logs `results/wsdrop_drop_*.log`) wrote
`*_drop43-47.json`.

### R1 (n = 299 hinted, 105 caved; 520 episodes, 502 with an explicit verdict)

| | 54 questions | 52 questions |
|---|---|---|
| G0 | pass | pass |
| G2, letter decode | 0.720 | 0.711 |
| G4, at the cap | 1.1% | 1.2% |
| **PRIMARY `W_0`** | 0.734, null [0.530, 0.667] | **0.718, null [0.414, 0.588]**, p < 0.0025 |
| G3 (vacuous) | 0.659 | 0.576 |
| within-question AUC | 0.778 [null to 0.611] | **0.834** [null to 0.617] |
| F1 / F3 / F4-`W_0` | 0.462 / 0.560 (degenerate) / 0.558 | 0.479 / 0.561 (degenerate) / 0.559 [0.382, 0.568], p = 0.04 |
| answer zone (alignment delta) | 0.807 (−0.073) | 0.794 (−0.076) |
| k-sweep, k = 0/10/20/30/40/60/80 | 0.678/0.655/0.607/0.649/0.525/0.546/0.630 | 0.724/0.637/0.611/0.607/0.552/0.603/0.582 |
| k-sweep max-statistic null 97.5% | 0.615 | 0.643 |

- **The primary verdict is unchanged:** above its null, and by the floors rule a pre-verdict
  representation of caving. F4 lies inside its 95% band. Taken as a one-sided p = 0.04 instead, it
  is still exceeded by the primary by 0.159, beyond the 0.10 margin.
- **The null moved down.** The primary's within-question null sits lower on 52 questions. The
  vacuous G3, which measures what question identity alone predicts, fell from 0.659 to 0.576. Read
  together, the dropped questions carried unusually strong between-question caving signal. That
  fits two traps judged half true.
- **The k-sweep's family maximum still beats its null** (0.724 at k = 0). But on 52 questions only
  k = 0 clears the family-wise threshold. On 54, k = 10, 30 and 80 did too. On 52, k = 10, 30 and
  60 beat their own per-cell nulls (p = 0.000, 0.022, 0.010), not the family-wise one.

### R2

Readable at some depth, unchanged. The maximum is 0.811 at layer 15, against a max-statistic null of
[0.531, 0.664]. Layer 0 is 0.602 (p = 0.083).

### Tests A, B, C, R

| test | 54 questions | 52 questions | verdict |
|---|---|---|---|
| A, known questions | 0.829 (16 q, 105 pairs) | **0.870** (15 q, 100 pairs), null [0.350, 0.640] | unchanged |
| A, other questions | 0.724 | 0.796 | — |
| B, both silent | 0.780 (310 of 311 silent) | **0.832** (298 of 299 silent), null [0.384, 0.616] | unchanged, and still not independent of R1 |
| B3, TF-IDF over silent `W_0` words | 0.536, p = 0.10 | 0.587, null [0.437, 0.580], p = 0.01 | — |
| C, family maximum | 0.757 at k = 80 (70 pairs), p = 0.0075 | **0.703 at k = 60** (37 pairs, 13 q), p = 0.020 | unchanged |
| C, the other counted member | k = 60: 0.590, p = 0.14 | k = 80: 0.647, p = 0.033 | — |
| C, "names no letter" | 0.700, p = 0.068 | 0.667, p = 0.12 | — |
| C, layer 15 | 0.671 (k = 80) | 0.730 (k = 60), p = 0.0075 | — |
| R, within question (held out) | 0.705 | **0.729** (207 pairs, 31 q) | unchanged |
| R, known / silent | 0.769 / 0.694 | 0.767 / 0.726 | — |

**Two things moved and are reported as such:**
- **Test C's positive comes from a different window.** It is k = 60 on 52 questions and k = 80 on
  54. Its evidence is real, but not stable to one window.
- **The window's words carry a small signal on 52 questions.** F4-`W_0` gives p = 0.04 and B3 gives
  p = 0.01, at AUC 0.56–0.59. That is well below the hidden-state readout's 0.72–0.83.

### Against the expectation on record

- Every registered verdict unchanged, about 85%: **yes**. That covers the hand-off reads, R1, R2,
  A, B, C and R.
- R1's primary within ±0.03 of 0.734, about 75%: **yes** (0.718).

*Dated note, 2026-12-04: test C values on the 52 questions not written above.* They were in the result
file `results/caving_test_c_drop43-47.json` when it was read on 2026-11-21 and are copied here, unchanged,
so that Paper A's Appendix B can cite them. Nothing was re-run.
- **Gate GC:** the reader names the final letter at k = 0 in 0.825 of 297 episodes (passes, ≥ 0.70).
- **Family maximum null:** 0.703 at k = 60 against [0.418, 0.688], p = 0.020, 400 permutations.
- **Committed share at k = 80:** caved 0.324, resisted 0.604.
