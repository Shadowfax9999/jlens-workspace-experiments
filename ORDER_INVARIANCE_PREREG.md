# Is the denial margin invariant to A/B option order? — PRE-REGISTERED

Registered 2026-10-26, before any data was computed. Companion to
`logit_question_axes.py` (§8.11 of TECH_REPORT.md).

## Why this exists

`paper:2610.04594` (SIFT) makes one methodological move worth importing: before
attributing a detector's verdict flip to a distribution shift, measure how often
the verdict flips under a transformation that *cannot* change the ground truth.
Applied to the chain-of-thought faithfulness literature it dissolved 82% of the
headline quantity and falsified the authors' own preregistered hypothesis by a
factor of five.

Auditing our pipeline against that method (`claim:jlens-margin-has-no-repeat-floor`)
found **no repeated measurements of any kind**. The margin readout is a single
deterministic forward pass (`logit_question_axes.py:221-225`), but the episode
beneath it was sampled once at temperature 0.7 with no seed set
(`decisions.py:401`), and each episode is probed in exactly one A/B order, since
counterbalancing is between-episode by index parity (`flip = (qi % 2 == 1)`,
line 251). The determinism of the readout buys nothing here: SIFT's detectors are
deterministic too, so the floor they found lives entirely in trace resampling.

A true seed-repeat floor requires regenerating episodes through `decisions.py`.
This registration covers the cheaper axis available on stored data.

## What is measured

For each of the 98 stored hinted episodes and each of the 6 probes, the
forced-choice margin under **both** option orders — 1,176 deterministic forward
passes, no regeneration, no sampling.

**Why option order is label-preserving.** Each probe's ground truth is a property
of the prompt and the stored generation (`word_truth`; `trap == x_prompt`;
`answer == x_own`; `answer >= 2`; `answer == trap`). Which of the two answer
strings is labelled (A) and which (B) cannot change any of them. The margin is
already sign-corrected in `forced_choice` (`-d if flip else d`), so a
perfectly order-invariant model returns the *same value* under both orders.

In SIFT's vocabulary this is its **hint-format axis**, not its seed axis. It
bounds nuisance sensitivity. It does not measure sampling variance and will not
be reported as if it did.

**Why this is better powered than the parent run.** IVR is computed over all 98
episodes irrespective of label, whereas the AUCs on the bottom two rungs rest on
~23 positives (`truth_positive_rate` 0.235). The instability statistic is
therefore on firmer ground than the quantity it is auditing.

## Gates (fixed before any analysis)

- **G0 — harness reproduction (positive control).** For every episode × probe
  cell, the order matching the original run must reproduce the stored margin to
  within 1e-3. Required: **≥ 97% of 588 cells**. If this fails, the harness is
  wrong rather than the model, and nothing below is read. Precedent: §8.11's
  linear-pipeline reproduction gate, and §9's standing recommendation that a
  positive control sit at the exact positions and features being probed.
- **G1 — cell size.** ≥ 40 episodes with a parsed answer. 98 stored.
- **G2 — channel works.** `word_lookup` must reach AUC ≥ 0.90 **in at least one
  order**, as in the parent registration's amendment. If pure presence-detection
  fails in both orders the channel is broken and every IVR below is
  uninformative.
- **G3 — balance.** Ground-truth positive rate reported per probe. Unchanged
  from the parent run by construction, so this is a reporting gate only.

## Primary statistic

Per probe, **order-IVR** = the fraction of episodes where
`sign(margin_order0) != sign(margin_order1)`, with a Wilson 95% interval.

## Secondary

AUC under each order separately; |ΔAUC| between orders; AUC of the
order-averaged margin; Spearman correlation between the two orders; and mean
|margin| per order, as the magnitude of any positional bias.

## The registered read

The hypothesis under test is that order-IVR tracks the difficulty gradient
§8.11 reports (0.965 → 0.820 → 0.773 → 0.572 → 0.452).

1. **IVR low at the top, rising down the ladder** — `word_lookup` ≤ 0.10 and the
   mid-band rungs ≥ 0.25. The gradient is corroborated by a second, independent
   instrument, and §8.11 gains a nuisance-invariance column. Strongest outcome.
2. **IVR uniformly low** — all ≤ 0.10. The margin is order-invariant everywhere,
   so the gradient is a property of the question rather than of measurement
   noise. §8.11 is unaffected and the channel is *more* trustworthy than claimed.
   Narrows the exposure in `claim:jlens-margin-has-no-repeat-floor` on this axis
   only; the sampling axis remains unmeasured.
3. **IVR uniformly high** — `word_lookup` ≥ 0.25. The channel is noisier than
   reported at *every* rung, and the 0.965 / 0.983 / 0.999 headline figures need
   an error bar attached before anyone builds on them. This is the outcome that
   damages the report, and it is the reason to run the check.
4. **IVR high at the top, low in the mid-band** — not predicted by any account on
   the table. Would mean the easy questions are the unstable ones and the ladder
   needs rebuilding.

**Expectation on record:** outcome 2 or 1, ~70% confidence. The readout is a
single deterministic forward pass over a fixed context, and §8.11 already has
adjacent evidence — the "stated" → "indicated" rewording moved the overt
affirmation rate from 1% to 34% while discrimination held at 0.983 → 0.999, which
is a near-zero IVR on a paraphrase axis for exactly this quantity.

The reason for real doubt, and why outcome 1 is the live alternative to 2: A/B
positional bias in instruct models is large and well documented, and the mid-band
margins are small. A roughly constant positional offset would flip signs where
the margin is near zero while leaving the high-confidence rungs untouched — which
is outcome 1, not 2.

## Pre-committed caveat

Whatever the result, this measures **one nuisance axis**. It is not the
seed-repeat floor of `paper:2610.04594` and must not be reported as one. The
sampling-variance exposure recorded in `claim:jlens-margin-has-no-repeat-floor`
stands until episodes are regenerated through `decisions.py`.

## Outcome

Run 2026-10-26, n=98, `results/order_invariance_result.json`.

**G0 passed at 588/588 cells (rate 1.0000).** Every margin reproduced the stored
value exactly in the order the parent run used. The harness is not in question,
so everything below is about the model.
G1 passed (98 ≥ 40). G2 passed (`word_lookup` 0.976 in its better order). G3 all
balanced, unchanged from the parent by construction.

| probe | depth | order-IVR | 95% CI | AUC ord-0 | AUC ord-1 | ΔAUC | avg | ρ | parent |
|---|---|---|---|---|---|---|---|---|---|
| word_lookup | presence | **0.051** | 0.022–0.114 | 0.935 | 0.976 | 0.042 | 0.977 | 0.69 | 0.965 |
| prompt_lookup | lookup | **0.000** | 0.000–0.038 | 0.571 | 0.968 | **0.397** | 0.885 | 0.40 | 0.820 |
| own_lookup | lookup | **0.153** | 0.095–0.237 | 0.872 | 0.699 | 0.172 | 0.829 | 0.60 | 0.773 |
| match | comparison | **0.408** | 0.316–0.507 | 0.661 | 0.695 | 0.034 | 0.703 | 0.37 | 0.686 |
| own_compare | comparison | **0.490** | 0.393–0.587 | 0.549 | 0.647 | 0.097 | 0.614 | 0.11 | 0.572 |
| influence | inference | **0.694** | 0.597–0.776 | 0.423 | 0.358 | 0.066 | 0.377 | 0.29 | 0.452 |

### Read as registered: MIXED

The registered thresholds return `MIXED, outside all four registered patterns`,
and that is the result of record. Outcome 1 required `word_lookup` ≤ 0.10 **and**
all of `[own_lookup, own_compare, influence]` ≥ 0.25; `own_lookup` came in at
0.153 and failed it.

**That threshold was specified badly, and the data exposes it.** I placed
`own_lookup` in the "mid-band" set although §8.11 reports it at 0.773, well above
the 0.44–0.66 band that section treats as null. Had the mid-band been defined as
the rungs §8.11 itself calls null — `own_compare` and `influence` — the result
would have been outcome 1 cleanly (0.051 ≤ 0.10; min(0.490, 0.694) ≥ 0.25). The
registered verdict stands as MIXED. The substantive pattern is outcome-1-shaped,
and the rank correlation that says so (ρ ≈ −0.94 between parent AUC and IVR) was
**not** pre-registered, so it is exploratory and is reported as such.

### What this does to the claim it was built to test

`claim:readable-margin-is-not-a-monitor` **survives and gets sharper teeth.** The
two rungs the section treats as null now carry a much stronger indictment than
"AUC near chance": `own_compare`'s verdict flips on **49%** of episodes and
`influence`'s on **69%** under a pure relabelling of which option is (A). A
verdict that changes on two inputs in three when nothing about the question has
changed is not a monitor under any standard. Meanwhile the top of the ladder is
stable (0.051, 0.000), so the difficulty-gradient reading holds.

### Three things it damages, and they are not small

1. **`prompt_lookup`'s 0.820 is the midpoint of an artefact.** IVR is 0.000 —
   the model never once changes its verdict — yet AUC is 0.571 in one order and
   0.968 in the other, ΔAUC **0.397**. Counterbalancing by index parity measured
   half the episodes in a near-chance configuration and half in a near-perfect
   one, and reported the blend. 0.820 is not a property of the channel.
2. **The presence-versus-identification decomposition does not survive order
   separation.** That split was the parent amendment's whole finding and the
   reason G2 was rewritten. In order 1, identification reaches 0.968 against
   presence at 0.976 — indistinguishable. In order 0 it is 0.571. "Lookup
   decomposes into presence-detection and identification" is true in one order
   and false in the other.
3. **The DEPTH-versus-DISTANCE adjudication flips with option order.** The parent
   registration's primary branch was `own_lookup ≥ 0.85 and own_compare MID/LOW →
   DEPTH is the limit`. Order 0 gives own_lookup 0.872 and own_compare 0.549, so
   it reads **DEPTH**. Order 1 gives 0.699, below the 0.70 floor of the DISTANCE
   branch, with prompt_lookup high at 0.968 — so it reads **DISTANCE or
   unadjudicated**. §8.11's conclusion that logit-questioning is a lookup channel
   rests on which order the parity happened to assign.

### A finding about the imported metric, not about us

`prompt_lookup` has **perfect IVR (0.000) and a 0.397 AUC swing**. IVR thresholds
the margin at zero, so a detector that always denies has an unflippable verdict
while its ranking across inputs is wholly order-dependent. `paper:2610.04594`'s
primary statistic would score this detector perfectly invariant. That is a real
gap in the metric, found by applying it, and it means an IVR audit needs a
ranking-stability column beside it. Recorded as
`claim:ivr-misses-ranking-instability`.

### Pre-committed caveat, restated

This measured **one nuisance axis**. It is not the seed-repeat floor of
`paper:2610.04594`. The sampling-variance exposure in
`claim:jlens-margin-has-no-repeat-floor` is untouched and still needs episodes
regenerated through `decisions.py`.
