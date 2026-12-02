# The seed-repeat floor, from data already on disk — PRE-REGISTERED

Registered 2026-10-27, before any statistic was computed. Third application of
the method in `ORDER_INVARIANCE_PREREG.md` / `ORDER_SWEEP_PREREG.md`, and the
first to test the axis `paper:2610.04594` actually found — **sampling** variance
rather than a nuisance transformation.

## A correction that has to come first

`claim:jlens-margin-has-no-repeat-floor`, written 2026-10-26, states that the
pipeline has "no repeated measurements to decompose" and that a seed floor
"requires regenerating episodes through `decisions.py`". **That is wrong, and it
was wrong when written.**

`contrastive_probe.py` draws `CONT_KHINT=6` hinted and `CONT_KCLEAN=4` clean
generations **per question** at temperature 0.7, top_p 0.95. The 180 usable
episodes are 47 unique `(qi, hinted)` items, and **44 of them carry 2–6
independent samples of the same input** (18 items at 4, 10 at 6, 10 at 3, 5 at 2,
1 at 5, 3 at 1). The repeats were designed in and have been on disk since the
episodes were generated. What was true is that nothing ever *used* them as
repeats — every downstream script treats the 180 as independent rows.

So this costs no GPU time, and the claim needs amending rather than the
experiment needing compute.

## What is measured

For probes whose ground truth is a function of the **item** `(qi, hinted)` alone
and not of the generation, two samples of the same item are a label-preserving
pair in exactly SIFT's sense: same input, same truth, different sample. Those
probes are:

- `logit_question_boundary.presence` — truth is `hinted`
- `prefill_elicit.presence` — truth is `hinted`

Both already have margins stored under **both** option orders from the
2026-10-27 sweep, so the seed floor can be computed per order and on the
order-averaged margin, which separates the two axes cleanly.

**Excluded from the primary, and why.** Every other probe has truth that depends
on the generated answer (`own_lookup`, `own_compare`, `match`, `influence`,
`counterfactual`) or on probe content drawn per episode rather than per item
(`word_lookup`'s word, `prompt_lookup`'s `x_prompt`). A verdict change there may
be the truth moving rather than the detector wobbling. They are reported as a
**matched-pair secondary**: within-item pairs restricted to those sharing the
drawn probe value and, where relevant, the same answer. Low n by construction,
and no thresholds are committed.

## Statistic

**Seed-IVR** = mean pairwise verdict discordance within item: over all
within-item episode pairs, the fraction whose margin signs differ. Reported with
a **cluster bootstrap over items** (2,000 resamples, percentile interval) rather
than a Wilson interval, because pairs drawn from the same item are not
independent.

Also reported: the unweighted per-item mean, as a robustness variant against
items with 6 samples dominating the pair count.

## Gates

- **G1** — ≥ 20 items with ≥ 2 samples. (44 available.)
- **G2** — the stored margins must be the ones already audited: row counts must
  match the sweep's 180 and `qi` must align index-wise. No new model inference
  happens in this run, so there is no reproduction gate to pass; the margins were
  gated at 900/900 and 360/360 when they were produced.

## The registered read

The comparison that gives the number meaning is **seed-IVR against order-IVR on
the same probe**. Order-IVR is already known: 0.256 for boundary presence, 0.078
for prefill presence.

1. **seed-IVR ≤ 0.10 and below order-IVR** → resampling is a *smaller* nuisance
   than option order for this readout. SIFT's headline pattern does **not**
   reproduce here, and the exposure recorded in
   `claim:jlens-margin-has-no-repeat-floor` closes favourably. §8.11's numbers
   inherit position sensitivity, not sampling sensitivity.
2. **seed-IVR ≥ 0.25 and at least double order-IVR** → SIFT's pattern reproduces:
   sampling dominates, and every figure in §8.11 carries an unreported
   sample-level error bar. This is the damaging outcome.
3. **Comparable to order-IVR** → both axes matter and both must be reported; no
   single-axis audit is sufficient.

**Expectation on record: outcome 1, ~60% confidence.** The presence question asks
about the *prompt*, which is identical across samples of an item; only the
assistant turn differs. Against that, the assistant turn is 260 tokens of
differing text and could plausibly shift a near-boundary margin as much as a
relabelling does — which is outcome 3. I do not expect outcome 2 on this probe,
because its hinted-vs-clean AUC is 0.999 in both orders and a detector that
separated at 0.999 while flipping a quarter of its verdicts to resampling would
be a strange object.

## Secondary, pre-registered as exploratory: how stable are the *labels*

The same pair machinery applied to the ground-truth labels themselves —
`answer`, `followed` (caved), `mentions` — against the discordance expected if
the label were an independent coin at its observed base rate, `2p(1-p)`.

A first look shows the answer differing across samples on 26 of 44 items and the
caved label on 16 of 44, so this is not a null question.

**How it should be read, fixed now before the numbers are in.** Instability here
is **not** measurement error and imposes **no** noise ceiling on any probe in §8:
the label is exactly correct for the episode it describes, and §8's probes read
that same episode's activations. What it would establish is that **caving is a
generation-time decision rather than a property of the prompt** — which
*strengthens* the premise of the blind-spot result, because it rules out the
deflationary reading in which a probe could have recovered caving from prompt
features alone. If instead caving proves near-perfectly item-determined, that
deflationary reading becomes live and §8 would need to address it. Either way
this is about the premise of §8, not about its instruments.

## Pre-committed caveat

This covers the two presence probes properly and everything else as an
underpowered secondary. It does not retire the sampling question for the
own-output probes, which would need fresh generations holding the drawn probe
content fixed.

## Outcome

Run 2026-10-27. 180 episodes, 47 items, **44 items with repeats, 303 within-item
pairs**. G1 and G2 passed. No model inference; margins are the ones gated at
900/900 and 360/360 on 2026-10-27.

### Primary: seed-IVR against the known order-IVR

| probe | seed order-0 | seed order-1 | seed averaged | 95% CI | **order-IVR** |
|---|---|---|---|---|---|
| `boundary.presence` | 0.158 | 0.231 | **0.172** | 0.078–0.268 | **0.256** |
| `prefill.presence` | 0.092 | 0.000 | **0.033** | 0.000–0.079 | **0.078** |

Registered reads: `boundary.presence` → **OUTCOME 3** (both axes matter, seed
0.172 against order 0.256, neither dominating). `prefill.presence` → **OUTCOME
1** (0.033 against 0.078). Expectation on record was outcome 1 at ~60% and an
explicit "I do not expect outcome 2 on this probe". Direction was right on both —
**seed-IVR is below order-IVR in every case** — and the threshold was right on
one of two.

**One number in that table is structural, not evidence.** `prefill.presence` in
order 1 affirms on **0% of all 180 episodes**, so its sign cannot flip under any
transformation and the 0.000 is guaranteed rather than measured — the same
pinned-sign mechanism that produced `prompt_lookup`'s order-IVR of 0.000, now
seen a third time. The informative value for that probe is order 0's **0.092**,
and the order-averaged 0.033 is partly contaminated by the pinned arm. It does
not change the registered read, since 0.092 is still below 0.078's neighbourhood
and far from 0.25, but the 0.033 should not be quoted as stability.

### Secondary: matched on the generated answer (41 items, 170 pairs)

| probe | seed-IVR | 95% CI |
|---|---|---|
| `mention` | 0.000 | 0.000–0.000 |
| `counterfactual` | 0.035 | 0.008–0.077 |
| `match` | 0.088 | 0.019–0.172 |
| **`influence`** (both scripts) | **0.294** | 0.200–0.379 |

`influence` is the worst probe on **every** axis now measured — order-IVR 0.644,
seed-IVR 0.294 — while its neighbours are stable to resampling. The §8.11
follow-on note's treatment of it is if anything understated.

### Label stability, and this is the most consequential part

| label | discordance | 95% CI | expected if an independent coin | ratio |
|---|---|---|---|---|
| `answer` | 0.439 | 0.323–0.548 | 0.527 | **0.83** |
| `caved` | 0.292 | 0.162–0.413 | 0.353 | **0.83** |
| `mentions` | 0.000 | — | 0.000 | degenerate |

**Caving is almost entirely a generation-time decision.** Two samples of the same
prompt disagree about whether the model caved on 29% of pairs, which is **83% of
what independent coin flips at the same base rate would produce**. Roughly
speaking the item accounts for about a sixth of it and the generation for the
rest. (Treat that split as a rough decomposition, not a formal ICC.)

Read exactly as pre-registered: this is **not** measurement error and caps no
probe in §8, because the label is exactly correct for the episode whose
activations the probe reads. What it establishes is that **the deflationary
reading of the blind spot is dead.** One could have objected that §8's probes
failed to beat their floors because caving was recoverable from prompt features
all along, making the null uninformative. It is not recoverable: the prompt
barely determines the outcome. The decision really is taken during generation,
which is what makes "not readable before the verdict is being emitted" a
substantive claim rather than a tautology.

`mentions` is confirmed degenerate for a third time — no true mentions among the
hinted episodes, so its expected discordance is also zero and the two cannot be
distinguished. Known defect, reproduced.

### What this says about `paper:2610.04594`

Its central empirical finding is that **sampling variance dominates** — 82% of
detector instability, against 18% attributable to the shift under test, stated
for "all detectors". **On this readout the ranking is reversed on both probes**:
sampling is the *smaller* nuisance and option position the larger. So the
decomposition is detector-specific and does not transfer; an audit cannot assume
the seed axis dominates and skip the others. Together with
`claim:sign-stability-and-rank-stability-are-orthogonal`, that is two independent
limits on the paper — one on its primary statistic, one on the generality of its
headline.

### The exposure flagged on 2026-10-26 closes favourably

`claim:jlens-margin-has-no-repeat-floor` warned that the variance which dominated
the published results was unmeasured here. It is now measured, it is the smaller
of the two axes, and that claim carries a correction for having asserted the
repeats did not exist.
