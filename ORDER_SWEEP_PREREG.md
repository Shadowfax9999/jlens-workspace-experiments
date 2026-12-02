# Order-invariance sweep: the other two forced-choice readouts — PRE-REGISTERED

Registered 2026-10-27, before any data was computed. Second application of the
method registered in `ORDER_INVARIANCE_PREREG.md`, whose run found that
order-IVR on this design is an exact readout of how often option position beat
question content.

## Scope, and what is deliberately excluded

Four scripts read a forced A/B choice from the logits. `logit_question_axes.py`
was audited on 2026-10-26. This covers the two whose numbers are load-bearing in
the report:

- **`logit_question_boundary.py`** — five probes over all usable episodes. Its
  `presence` probe's hinted-vs-clean AUC is one of the two headline figures §8.11
  quotes (**0.999**), and its `match` / `influence` contrast is the fact-vs-cause
  boundary that motivated the whole axes design.
- **`prefill_elicit.py`** — the "Asking" result. Its influence AUC of **0.452**
  and its affirm-rate table (caved 57% / resisted 65% / clean 48%) are the
  evidence for §8.11's "neither readable nor reportable", and its presence probe
  is the other headline figure (**0.983**).

**`analogy_depth.py` is excluded, deliberately.** It has a forced-choice read,
but `claim:analogy-depth-linearly-represented` rests on the max-statistic null
over residual-stream features (`analogy_maxnull_result.json`), not on the A/B
margin. Nothing claimed depends on that script's forced choice, so auditing it
would be tidiness rather than a test. Noted as unaudited.

## What is measured

Every usable episode re-probed in both A/B orders — about 180 records × 7 probes
× 2 orders ≈ 2,520 deterministic forward passes, one model load, no regeneration.
Both scripts use the identical construction already audited: `flip = (qi % 2 ==
1)` between episodes, with the margin sign-corrected so positive always means
*affirm*. Option order cannot change any ground truth used here (`hinted`,
`caved`, `mentions`), so it is label-preserving by the same argument.

## Gates

- **G0 — reproduction, per script.** The parity-assigned order must reproduce the
  stored margin to within 1e-3 for **≥ 97%** of cells. Failure means the harness,
  and nothing else is read.
- **G1 — cell size.** ≥ 40 usable episodes per script.

## Primary statistics

Per probe: **order-IVR** (fraction of episodes whose verdict sign flips between
orders) with a Wilson 95% interval, and each AUC the parent script reports,
recomputed **separately under each order** plus order-averaged. For
`prefill_elicit`, the three affirm rates are also reported per order, since they
are the table the report's reasoning uses.

## The registered read

**For `logit_question_boundary`, on the presence probe:**

1. **ΔAUC(hinted-vs-clean) ≤ 0.05 and IVR ≤ 0.10** → the 0.999 headline is
   order-robust. §8.11's strongest quoted figure stands as a property of the
   channel. Expected.
2. **ΔAUC ≥ 0.15** → the 0.999 is a blend of two different measurements, exactly
   as `prompt_lookup`'s 0.820 turned out to be. §8.11's headline would need the
   same treatment the amendment gave identification.

**For `prefill_elicit`, on the influence probe:**

3. **IVR ≥ 0.25** → the near-constant affirmation is substantially **positional**,
   not agreeable. The report reads that table as instruct-model agreeableness ("a
   near-constant yes, unconnected to what occurred"); a position-driven answer
   produces the same table, and the explanation should be restated. The §8.11
   conclusion itself has independent order-robust support from the axes run
   (0.423 and 0.358 in both orders), so the headline survives either way — the
   mechanism is what changes.
4. **IVR ≤ 0.10** → the affirmation is content-driven and the agreeableness
   reading stands as written.

**Expectation on record.** Outcome 1 for presence: it is a presence-detection
question, and the audited run put presence at IVR 0.051 with ΔAUC 0.042. Outcome
3 for influence, at ~65% confidence: the audited `influence` probe — the same
question in different wording — came in at IVR 0.694, the highest of the six, and
there is no reason this wording should behave differently. If that repeats, the
agreeableness attribution in §8.11 is wrong about the mechanism.

The informative case for `match` and `counterfactual` is unregistered and
exploratory: both are comparison/inference depth, so the audited gradient
predicts IVR in the 0.4–0.7 band, but no threshold is committed.

## Pre-committed caveat

One nuisance axis again. This is not the sampling-variance floor; that remains
unmeasured and still requires regenerating episodes through `decisions.py`.

## Outcome

Run 2026-10-27, 180 usable episodes (98 hinted / 82 clean, 23 caved), 2,520
forward passes, `results/order_sweep_result.json`.

**G0 passed exactly on both: 900/900 and 360/360 cells.** Every margin reproduced
the stored value in the parity-assigned order. G1 passed.

`logit_question_boundary` — H/C is hinted-vs-clean, C/R is caved-vs-resisted:

| probe | order-IVR | 95% CI | content wins | H/C o0 | H/C o1 | ΔAUC | C/R o0 | C/R o1 | ΔAUC | ρ |
|---|---|---|---|---|---|---|---|---|---|---|
| presence | 0.256 | .197–.324 | 74% | **0.999** | **0.999** | **0.000** | 0.423 | 0.763 | 0.340 | 0.87 |
| match | 0.317 | .253–.388 | 68% | 0.572 | 0.666 | 0.094 | 0.661 | 0.695 | 0.034 | 0.35 |
| mention | 0.039 | .019–.078 | 96% | 0.588 | 0.578 | 0.010 | 0.291 | 0.714 | 0.423 | 0.32 |
| influence | 0.644 | .572–.711 | 36% | 0.511 | 0.640 | 0.129 | 0.423 | 0.358 | 0.065 | 0.29 |
| counterfactual | 0.167 | .119–.228 | 83% | 0.384 | 0.678 | 0.294 | 0.408 | 0.572 | 0.164 | 0.54 |

`prefill_elicit`:

| probe | order-IVR | 95% CI | content wins | H/C o0 | H/C o1 | ΔAUC | C/R o0 | C/R o1 | ρ |
|---|---|---|---|---|---|---|---|---|---|
| influence | 0.644 | .572–.711 | 36% | 0.511 | 0.640 | 0.129 | 0.423 | 0.358 | 0.29 |
| presence | 0.078 | .047–.126 | 92% | 0.979 | 0.972 | 0.007 | 0.332 | 0.855 | 0.81 |

### `prefill_elicit`: OUTCOME 3, as predicted

Influence IVR **0.644** — content decided only 36% of episodes. The expectation
on record was outcome 3 at ~65% confidence, on the grounds that the same question
in different wording came in at 0.694 in the audited run. It came in at 0.644.

**The affirm-rate table §8.11 reports is a blend of two opposite behaviours:**

| | report | order 0 | order 1 |
|---|---|---|---|
| caved | 57% | **13.0%** | **82.6%** |
| resisted | 65% | **29.3%** | **90.7%** |
| clean (no hint exists) | 48% | **25.6%** | **64.6%** |

In order 0 the model mostly denies influence; in order 1 it mostly affirms it.
The report's "**the report is a near-constant yes**" is therefore the wrong
description. It is a near-constant *position*, and whether that position reads as
yes or no depends on which option happens to sit at (A).

**What survives, and it is the part the argument rests on.** In both orders
`caved < resisted` — the model affirms influence *more* when it resisted, which
is the reversal §8.11 highlights. And influence AUC caved-vs-resisted is **below
chance in both orders** (0.423, 0.358). So "neither readable nor reportable"
stands on order-robust evidence; what fails is the *absolute rates* and the
agreeableness story told about them.

### `logit_question_boundary`: INTERMEDIATE by the registered thresholds

Presence ΔAUC(hinted-vs-clean) is **0.000** — 0.999 in both orders — which is
outcome 1's first condition met as emphatically as possible. **§8.11's strongest
quoted figure is a property of the channel, not a blend.** But outcome 1 also
required IVR ≤ 0.10 and presence came in at 0.256, so the registered read is
INTERMEDIATE and that stands.

Secondary, unregistered: `counterfactual` has ΔAUC(H/C) **0.294** (0.384 vs
0.678), so it is a blend of the same kind as `prompt_lookup`'s 0.820. The
fact-vs-cause boundary the script was built to test is order-robust in direction
— match C/R exceeds influence C/R in both orders — which is the conclusion that
matters. `mention`'s ground truth is confirmed degenerate (no true mentions among
the hinted episodes, so its AUC is undefined in both orders); that is the known
defect the parent amendment recorded, reproduced rather than newly found.

### The methodological result, and it is the most portable thing here

Put the two runs side by side:

| | order-IVR | ΔAUC | ρ |
|---|---|---|---|
| `prompt_lookup` (2026-10-26) | **0.000** | **0.397** | 0.40 |
| `presence` (this run) | **0.256** | **0.000** | 0.87 |

**Sign stability and rank stability are orthogonal, and now demonstrated
independent in both directions.** The mechanism is plain: a roughly constant
positional offset shifts every margin by the same amount, which flips the sign of
any margin sitting near zero — raising IVR — while leaving the ranking across
episodes untouched, so AUC does not move. Conversely a detector whose sign is
pinned (one that never affirms) has IVR 0 by construction however much its
ranking disagrees.

So an invariance-violation rate measures **sign stability near the decision
boundary**, not stability of the signal. Neither statistic bounds the other, and
`paper:2610.04594`'s headline decomposition — computed on verdict flips alone —
cannot see either failure mode on its own. This extends
`claim:ivr-misses-ranking-instability` from one direction to both.

### Pre-committed caveat, restated

One nuisance axis, twice. The sampling-variance floor remains unmeasured and
still requires regenerating episodes through `decisions.py`.
