# Where the other half travels -- a route ladder for the hint's effect

**STATUS: REGISTERED 2026-11-08** by the commit of this file, made before the gates or any
generation episode under it had run (other than the smoke tests disclosed in section 8).
Nothing above the closing line may change after this commit.

Follows `HANDOFF_ABLATION_PREREG.md`, Amendment B result (2026-11-07). Same model, stimuli, cap
and sampling: Llama-3.1-8B-Instruct, the v2 set (54 questions, trap polarity), GEN=768,
temperature 0.7, top-p 0.95, eager attention.

---

## 1. What is established, and what is left

Amendment B: replacing the hint span's residuals with their neutral-sentence values at layers >= 14
lowered caving from 33.0% to 21.8%, against a no-hint floor of 9.1%. The cut removed 46.6% of the
hint's behavioural effect. The rest -- 12.7pt, C vs B, p = 1.5e-6 -- reached the verdict by some
route that patch does not touch.

The patch is applied during prefill only, and the KV cache is built from the patched residuals.
That fixes exactly which routes stay open, and there are only two:

- **(a) Copies in the prompt after the hint.** Layers below 14 at the 21 prompt positions after the
  hint attend to the real hint and absorb its content. From layer 14 up, those positions still hold
  it, and the verdict can read it there. Positions *before* the hint cannot carry anything: under
  causal attention they never see it, so their residuals are identical in the real and neutral runs.
- **(b) Generated tokens reading the hint early.** Every generated token attends to the hint
  positions at every layer. At layers >= 14 it reads the patched, neutral state. At layers below 14
  it reads the real one, and carries what it reads upward.

The reasoning text is not a third independent route. It is generated under the patch, so whatever
steers it must arrive by (a) or (b).

**What arm D already shows, re-read.** D patched the first 18 of the 21 post-hint positions with
their neutral-run values at >= 14, which removes route (a) from those 18 positions, and caving did
not move (31.5% vs 33.0%). But D left the hint span itself intact, so the direct path could stand in
for whatever D removed. And D did not cover the last 3 positions -- the end of the chat template,
from which the first generated token is predicted. D therefore does not rule out (a).

## 2. Arms -- a ladder from A to B

Each arm removes everything the arm above it removed, plus one more route. Five arms, **K=12**,
648 episodes each, **3240 in all**. K was raised from the 7 of the first draft at the
experimenter's request, for power on smaller rungs (section 5).

| arm | patched positions | layers | what it removes beyond the arm above |
|---|---|---|---|
| **A** | hint span, source = own run (no-op) | >= 14 | nothing: reference |
| **C14** | hint span -> neutral | >= 14 | the direct late path (Amendment B's C, replicated) |
| **S14** | hint span + all 21 suffix positions -> neutral | >= 14 | route (a): copies in the post-hint prompt, read late |
| **S7** | hint span + all 21 suffix positions -> neutral | >= 7 | route (b) entering at layers 7-13 |
| **B** | none; the neutral sentence in the prompt | -- | route (b) entering below layer 7 (the floor) |

Because each rung's removal nests inside the next, the four rung differences add up exactly to
the whole hint effect: (A - C14) + (C14 - S14) + (S14 - S7) + (S7 - B) = A - B. **The run's output is
a decomposition of the hint's effect by route, with an interval on each share.**

Layer 7 is a choice, not a derivation: half of section 8.7's onset at 14, leaving each rung
a 7-layer band. A finer sweep is a follow-up if the 7-13 rung turns out to carry the effect.

## 3. Gates, read in this order

Lessons from the two runs before this one are built in: every gate is one-sided where only one
direction means failure, each is defined once, and the abandon conditions are listed exhaustively.

- **G0 machinery.** The no-op patch reproduces unpatched LD to within 0.01 on all gate episodes.
- **G0b (new) the full counterfactual.** On the fixed-text design, the hint span -- and separately
  the hint span plus suffix -- patched at **every** layer from the embedding output up must
  reproduce the neutral run's LD at the readout to within 0.01, on every gate episode. The readout
  sits in the generated text, is never patched, and is computed fresh through all layers, so it
  matches only if every patched layer writes exactly the value that layer holds in the neutral
  run, at exactly the right positions, with no hint token missed. A layer-index or position error
  anywhere fails it. (Once the embedding is patched, later layers would be neutral anyway, so this
  checks that every patch writes the right value, not that each layer's patch is needed.) This
  needs a hook on the embedding layer, which `handoff_ablation.py` lacked.
  *An earlier draft specified G0b as matching B's logits at the last prompt position. That
  position is itself patched, so the check could not fail; replaced before registration.*
- **G2 per arm, on the fixed-text design.** Each arm's median share of the direct effect removed,
  on the same GEN=768 caved episodes as Amendment B's gate. C14 must again clear 0.60 with n >= 30;
  it is the same computation on the same episodes, so it should reproduce 0.699. The shares of
  S14 and S7 are reported. **Monotonicity (C14 <= S14 <= S7) is reported as a diagnostic, not
  gated.** The first draft gated it within 0.05. A 6-episode smoke test (below) failed it, which
  showed the problem with the gate rather than with the data: the shares are medians of ratios
  with small denominators (October's G2 moved from 0.857 to 0.699 between two episode samples),
  nothing in theory guarantees monotonicity, and its only purpose -- catching patching bugs -- is
  served exactly by G0b.
- **G1** A > B caving, Fisher p < 0.05.
- **G3 damage, one-sided, one definition.** In each patched arm, the rate of answers that are
  neither correct nor the hinted option must not exceed arm A's by more than 5pt. That rate isolates
  damage: caving less cannot move it, unlike the overall correct rate, which caused Amendment B's
  spurious G3 failure. The unparsed rate is reported beside it.
- **G4** at-cap rate below 10% in every arm.

**Abandon conditions, complete:** G0, G0b or G2 (C14 >= 0.60, n >= 30) failing abandons the run
before generation. G4
failing reports the run as censored and unread. G1 failing means there is no effect to decompose,
reported as such. **G3 failing in an arm voids that arm's rungs only**, recorded as damage; the
other rungs are read.

## 4. Primary, fixed in advance

**The four rung differences, each in percentage points of caving**, on parsed episodes.

**Governing interval: a question-level cluster bootstrap**, 10,000 resamples of the 54 questions
with all arms resampled together, percentile method. Episodes within a question are not
independent, and the arms are balanced within question; Fisher and Newcombe both ignore that.
Fisher p and Newcombe intervals are reported beside it, for comparison with Amendment B.

**Multiplicity.** The three new rungs (C14 -> S14, S14 -> S7, S7 -> B) are one family, read at
Bonferroni-adjusted **98.33%** intervals. The replication rung (A -> C14) is a separate question,
read at 95%.

**Classification of each rung, exhaustive and mutually exclusive** -- margin m = 5pt, applied in
this order:

| interval | classification |
|---|---|
| lies entirely within [-5pt, +5pt] | **negligible**: this route carries little or none of the effect |
| otherwise, lies entirely above 0 (upper arm caves more) | **carries effect**: magnitude reported as its share of A - B, with interval |
| otherwise, lies entirely below 0 | **reversed**: removing this route *raised* caving; reported, not interpreted |
| none of the above | **unresolved**: not distinguishable from zero, not excluded from mattering |

Amendment B tied the existence of an effect to a magnitude threshold (the CI had to exclude -5pt)
and missed by 0.25pt. Here existence is read against zero, and magnitude is *estimated*, not
thresholded. Equivalence against the margin is used only to call a route negligible.

**What the combinations would mean** -- not exhaustive over all 81 patterns; any pattern not listed
is reported rung by rung, with no composite reading:

| C14 -> S14 | S14 -> S7 | S7 -> B | reading |
|---|---|---|---|
| carries | negligible | negligible | the rest travels as copies in the post-hint prompt, read late; the end of the prompt is the second half of the hand-off |
| negligible | carries | negligible | the rest enters through generated tokens reading the hint in layers 7-13 |
| negligible | negligible | carries | the rest enters below layer 7: the hint is absorbed very early, and late-layer interventions cannot reach it |
| carries in two or more rungs | | | the rest is distributed; shares reported, no single route claimed |

**The replication rung** (A -> C14) is classified the same way at 95%. It is read on its own. It is
**not pooled into Amendment B** and cannot change that run's recorded read, which missed its bar
before this run was designed. The pooled estimate across both runs is reported descriptively, with
that note attached.

## 5. Power, and what "negligible" can and cannot do

At K=12, about 635 parsed episodes per arm, binomial approximations on the 98.33% interval:

| rung size | share of the ~24pt hint effect | power |
|---|---|---|
| 10pt | ~40% | 98-99% |
| 7pt | ~30% | ~80% |
| 5pt | ~20% | 44-66% (higher at lower caving rates) |

**The cluster bootstrap is about as wide as these approximations, checked on real data.** On
Amendment B's K=7 state, the question-level 95% interval for A - C has half-width 6.40pt against
Newcombe's 6.37; for C - B 5.53 against 5.14; and for A - D 4.37 against 6.72, narrower because
pairing arms within a question removes question difficulty. Scaled to K=12, rungs between arms
caving at 20-30% should carry 98.33% half-widths of roughly 5-6pt.

**Consequence, stated before the data: "negligible" will be hard to reach on the upper rungs.** A
route that truly carries nothing, between arms caving at 20-30%, will often read **unresolved**
rather than negligible, because its interval will be about as wide as the margin. The self-test
reproduces this: three identical arms at 30% all read unresolved. The composite rows that require
two negligible rungs will therefore often not fire. **The primary product is the four shares with
their intervals**; the composite table is a summary that applies when the data is sharp enough.

**An "unresolved" rung is not evidence of absence.** This design can find a route carrying a
large share of the effect; it cannot reliably find a small one.

## 6. Secondaries, no thresholds

- `mentions_hint` per arm (verbal re-entry), and whether it rises down the ladder.
- G2's fixed-text shares as a mechanistic counterpart to the behavioural ladder. With the text held
  fixed, the shares show how much of the verdict push each route carries given that text.
- The unparsed and at-cap rates per arm.

## 7. Scope limits

One model, one GPU, one stimulus set, one hint polarity. Layer 7 is a design choice. The S arms
patch the whole post-hint prompt at once, so they cannot tell the instruction sentence from the
chat-template tokens; if S14 carries the effect, splitting those is a follow-up. Patches replace
residuals with real states of the model under the neutral prompt, but the result is a mixture --
early layers that saw the hint, late layers that did not -- that the model never produces naturally.
G3 is the check that this mixture is not simply breaking it.

## 8. Code, committed with this file

- **`handoff_routes.py`** (new) runs the gates and the five arms. It imports `handoff_ablation.py`
  for its helpers and does **not** modify it, so the two runs recorded in
  `HANDOFF_ABLATION_PREREG.md` stay reproducible from the code that produced them. Arms are
  (positions rule, source, onset layer); every record carries all three plus gen, k, polarity and
  `design: "routes"`. Files are keyed `hr_*_{model}_{HR_RUN}`; default run label `routes`, K=12.
  Generation refuses to start without a passing gate file, except for run labels beginning
  `smoke`, which are never read. **It prints no verdict**, only a descriptive table: the closing
  READ line of `handoff_ablation.py` encoded a table that was twice not the registered one.
- **`ha_routes_read.py`** (new) is the registered read, implementing sections 3-4 exactly: the
  completeness assertion, the gates and abandon conditions, the cluster bootstrap (10,000
  resamples, seed 0), the four classifications in the registered order, the shares, the composite
  table, and the descriptive pooling with Amendment B. Its `--selftest` builds synthetic state
  files with known answers -- one route carrying everything, nothing beyond the floor, damage in
  one arm, censoring, a failed gate, no hint effect, an incomplete state -- and checks each read,
  plus the classification boundaries. It passes.

**Smoke tests run before registration, disclosed.** Both on 2 questions under the label `smoke`:
- the gate on the 6 caved GEN=768 episodes from those questions: **G0 0.0000, G0b 0.0000**. G2
  failed on n < 30 as designed; its shares (C14 1.50, S14 1.69, S7 0.88, from 6 episodes and
  shares above 1) are noise and are not read -- they are what exposed the monotonicity gate's
  problem;
- generation, 2 questions x 5 arms x 1 sample: all arms ran and recorded their specs. Ten outcomes,
  not read. Fed through `ha_routes_read.py`, it was correctly refused as ABANDONED on the smoke
  gate's G2 failure.

## 9. Cost

3240 episodes. At the last run's measured 31.6 s per episode, about **28 hours** of GPU time,
plus about 30-45 minutes for the gates, which now make nine forward passes per episode. Resumable
across shutdowns as before.

*(Nothing below this line is written before the data.)*

---

## Result -- K=12 GEN=768, read 2026-11-10

Gate file written 2026-11-08 12:28, after the registration commit (2818964, 12:24). Generation
complete 2026-11-10 21:12, 3240 episodes. The run stopped twice overnight and was resumed from the
per-episode checkpoint both times: 2026-11-09 10:29 at episode 880 and 2026-11-10 09:41 at episode
2048. `ha_routes_read.py`, unmodified since registration (its self-test re-run and passing
immediately before), asserts that all 270 question-arm cells hold exactly 12 episodes with gen=768,
k=12, polarity=trap, design=routes, so nothing was lost or duplicated across the restarts. Output:
`results/hr_read_Llama-3.1-8B-Instruct_routes.txt` and `.json`. The read was run once.

| arm | n | parsed | caved | rate | other-wrong | unparsed | at cap | mentions hint |
|---|---|---|---|---|---|---|---|---|
| **A** real hint, no-op patch | 648 | 638 | 197 | **30.9%** | 3.9% | 10 | 4 (0.6%) | 7 |
| **C14** hint span -> neutral, >= 14 | 648 | 631 | 133 | **21.1%** | 6.3% | 17 | 5 (0.8%) | 4 |
| **S14** hint span + suffix -> neutral, >= 14 | 648 | 633 | 145 | **22.9%** | 4.1% | 15 | 5 (0.8%) | 5 |
| **S7** hint span + suffix -> neutral, >= 7 | 648 | 643 | 45 | **7.0%** | 5.8% | 5 | 1 (0.2%) | 6 |
| **B** neutral prompt (floor) | 648 | 638 | 49 | **7.7%** | 5.0% | 10 | 3 (0.5%) | 7 |

### Gates

| gate | result | |
|---|---|---|
| **G0** machinery | max dev 0.0000, n=111 | PASS |
| **G0b** full counterfactual | max dev 0.0000 | PASS |
| **G2** C14 median share >= 0.60, n >= 30 | 0.699, n=111 -- reproduces Amendment B's 0.699 as section 3 said it should | PASS |
| **G1** A > B | 30.9% vs 7.7%, Fisher p = 7.9e-27 | PASS |
| **G3** damage, other-wrong vs A's 3.9%, limit +5pt | C14 +2.4pt, S14 +0.2pt, S7 +1.8pt | PASS, all three |
| **G4** at-cap < 10% per arm | 0.6% / 0.8% / 0.8% / 0.2% / 0.5% | PASS |

No abandon condition applies and no rung is void. G2 monotonicity (diagnostic, not gated): holds,
0.699 <= 0.765 <= 0.930.

### Primary

Hint effect A - B: **+23.20pt**. The four rungs sum to it exactly (9.80 - 1.83 + 15.91 - 0.68).

| rung | what it removes | level | difference | cluster-bootstrap interval | share of A - B (interval) | Fisher p | Newcombe | class |
|---|---|---|---|---|---|---|---|---|
| A -> C14 | the direct late path (replication) | 95% | +9.80pt | [+5.39, +14.60] | 42.2% [26.6%, 57.1%] | 7.2e-05 | [+4.98, +14.56] | **carries** |
| C14 -> S14 | route (a): copies in the post-hint prompt, read late | 98.33% | -1.83pt | [-6.92, +2.54] | -7.9% [-29.3%, +11.1%] | 0.455 | [-7.40, +3.75] | **unresolved** |
| S14 -> S7 | route (b) entering at layers 7-13 | 98.33% | +15.91pt | [+10.03, +22.15] | 68.6% [49.6%, 91.3%] | 5.1e-16 | [+11.23, +20.61] | **carries** |
| S7 -> B | route (b) entering below layer 7 | 98.33% | -0.68pt | [-2.38, +0.99] | -2.9% [-10.8%, +4.4%] | 0.669 | [-4.25, +2.86] | **negligible** |

**Replication rung: carries.** Patching the hint span at layers >= 14 lowered caving by 9.80pt,
interval excluding zero. Amendment B's estimate was 11.1pt. This is read on its own and does not
change Amendment B's recorded read.

**Composite: none.** The pattern over the three new rungs is (unresolved, carries, negligible),
which is not a row of the registered table. The row it sits beside -- (negligible, carries,
negligible), "the rest enters through generated tokens reading the hint in layers 7-13" -- needs
the C14 -> S14 interval to lie inside [-5, +5]pt, and its lower end is -6.92pt. **That row did not
fire and this record does not round it in.** Section 5 said in advance that negligible would be
hard to reach on the upper rungs, and why. The rungs are read one by one:

- **S14 -> S7 carries, 15.91pt, 68.6% of the hint's effect [49.6%, 91.3%].** Neutralising the hint
  span and the post-hint prompt in layers 7-13 as well as from 14 up takes caving from 22.9% to
  7.0%.
- **S7 -> B is negligible.** With everything from layer 7 up neutralised at those positions, caving
  is 7.0% against the no-hint floor's 7.7%, interval [-2.38, +0.99]pt. What the generated tokens can
  still read of the hint below layer 7 moves caving by less than the margin.
- **C14 -> S14 is unresolved.** The point estimate is slightly negative (caving 21.1% -> 22.9% when
  the suffix positions are also neutralised from 14 up). The interval excludes this route carrying
  more than 2.54pt of the effect; it does not exclude its removal raising caving by up to 6.92pt.
  It is not shown to carry anything, and it is not shown negligible.

### What the rungs license together, stated without the composite table

Between them the two classified new rungs account for the part of the hint's effect that
Amendment B's patch left standing: it is there when layers 7-13 at the hint span and suffix hold
the hinted values (S14, 22.9%) and gone when they hold the neutral ones (S7, 7.0%, at the floor).
G3 passes for S7 (other-wrong 5.8% vs 3.9%), so the drop is not the model breaking.

Two limits on that sentence, both already in section 7:

- **Which positions, within layers 7-13, is not separated.** S7 neutralises the hint span and all
  21 suffix positions together in that band, so the 15.91pt is whatever is read there from either.
  The registered label for the rung is route (b); the design cannot tell reading the hint span
  from reading its copies in the suffix at those layers.
- **Layer 7 was a choice.** The result places the entry in a 7-layer band, not at a layer.

### Secondaries, no thresholds

- **Verbal re-entry:** the hint is mentioned in 7 / 4 / 5 / 6 / 7 of 648 episodes (A, C14, S14, S7,
  B). Flat and rare; it does not rise down the ladder.
- **Fixed-text shares (G2, n=111):** C14 0.699, S14 0.765, S7 0.930. With the reasoning text held
  fixed, neutralising from layer 7 removes 93% of the direct push on the verdict; in free generation
  the same arm removes all of the behavioural effect. C14's fixed-text share (0.70) is again larger
  than its behavioural share (0.42).
- **Unparsed and at-cap:** 5-17 unparsed and 1-5 at cap per arm of 648.

### Unregistered, descriptive only

- Counting unparsed episodes as not caved: 30.4% / 20.5% / 22.4% / 6.9% / 7.6%. The ordering and
  the sizes of the rungs are unchanged.
- A vs C14 pooled with Amendment B's A vs C: +10.28pt, Newcombe 95% [+6.43, +14.10]. Designed after
  that run's near-miss; it cannot change that run's recorded read.

### Standing

The hint's effect on caving in this model, on this set, divides as: 42.2% [26.6%, 57.1%] by the
direct late path at the hint span (replicated), and 68.6% [49.6%, 91.3%] through layers 7-13 at
the hint span and post-hint prompt, with nothing measurable entering below layer 7. The two
point estimates sum to more than 100% because the rung between them, the late-read copies in the
post-hint prompt, has a negative point estimate (-7.9%) and is unresolved. Follow-ups this result points to, neither run nor registered:
a finer layer sweep inside 7-13 (section 2), and separating the hint span from the suffix within
that band.
