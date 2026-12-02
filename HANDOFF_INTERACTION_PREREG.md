# Do the two routes add? -- one more arm for the route ladder

**STATUS: REGISTERED 2026-11-11** by the commit of this file, made before the gates or any
generation episode under it had run (other than the smoke tests disclosed in section 8).
Nothing above the closing line may change after this commit.

Follows `HANDOFF_ROUTES_PREREG.md`, result of 2026-11-10. Same model, stimuli, cap and sampling:
Llama-3.1-8B-Instruct, the v2 set (54 questions, trap polarity), GEN=768, temperature 0.7,
top-p 0.95, eager attention.

---

## 1. What is established, and what is left

The ladder located the hint's effect on caving in two bands of layers, at the hint span and the
post-hint prompt:

| arm | middle band (layers 7-13) | late band (layers >= 14) | caving |
|---|---|---|---|
| **A** | real | real | 30.9% (197/638) |
| **S14** | real | neutral | 22.9% (145/633) |
| **S7** | neutral | neutral | 7.0% (45/643) |

From these it reported two shares: the late band 42% (A -> C14, at the hint span) and the middle
band 69% (S14 -> S7).

**Each band was measured with the other in one fixed state.** The late band's effect, A - S14 =
7.97pt, was measured with the middle band still holding the hint. The middle band's effect,
S14 - S7 = 15.91pt, was measured with the late band already neutral. Section 2 of the ladder's
registration called the output "a decomposition of the hint's effect by route". The rungs sum to
the whole effect because each removal nests inside the next -- that is arithmetic, and it holds
whether or not the two bands add. The shares are shares only if they do, and no arm of the ladder
tests it. The fourth cell of the 2 x 2 is missing.

This was raised on 2026-11-11 by the second pass on dream 2026-45-2
(`dreams/referee/2026-45.md`), which named the missing arm. The dream's own first step -- write the
threshold down before the ladder's read -- can no longer be done; the ladder was read on
2026-11-10.

**Disclosed: three of the four cells are already read.** Their values are in the table above and
were known when this was written. Only the new arm is unknown.

## 2. The arm

| | late band real | late band neutral |
|---|---|---|
| **middle band real** | A | S14 |
| **middle band neutral** | **M** (this run) | S7 |

**Arm M** patches the hint span and all 21 later prompt positions -- the same positions as S14
and S7 -- to their neutral-run values at layers 7-13 and to their real-run values at layers
>= 14. Layers 0-6 are untouched and therefore real. After the patch every one of those positions
holds exactly: real below layer 7, neutral at 7-13, real from 14 up. Layer l means the residual
stream entering block l, as before; the patch is prefill-only and the KV cache is built from it.
Generated tokens therefore read the neutral state through blocks 7-13 and the real state through
blocks 14 and up, and the first generated token is predicted from the real late state.

The other three cells are exact corners of the same square. A's own patch is a no-op on the hint
span, which leaves every position real in both bands. S14 and S7 are (real, neutral) and
(neutral, neutral) at these same positions.

**K=12, 54 questions, 648 episodes**, matching the ladder's cells question for question.

What arm M would cave at under three pure cases, computed from the known cells:

| case | arm M | meaning |
|---|---|---|
| the bands add | S7 + (A - S14) = **15.0%** | the late band is worth its 7.97pt with or without the middle band |
| dependence | S7's **7.0%** | the late band carries nothing once the middle band is neutral |
| substitution | A's **30.9%** | with the late band intact, neutralising the middle band changes nothing |

## 3. Gates, read in this order

**Before generation, on fixed text**, the same GEN=768 caved episodes as the ladder's gate
(111 qualified then). Tolerance 0.01 on the readout logit difference, on every episode:

- **GM0a.** The two-band patch with real values in both bands reproduces the unpatched run.
- **GM0b.** With neutral values in both bands it reproduces arm S7, computed by the ladder's own
  single-onset code path.
- **GM0c.** With real in the middle band and neutral in the late band it reproduces arm S14, by
  the same path.

  These are the three corners whose answer is already known. Arm M is the fourth, built from the
  same two patches with the sources swapped. A band boundary off by one layer, or the two sources
  crossed, fails at least one of them.
- **GS, same pipeline.** The same episodes qualify, in the same order, as in the ladder's gate
  file of 2026-11-08, and the unpatched, neutral, S14 and S7 logit differences match the stored
  values. Arm M is sampled one to three days after the cells it is compared with, in a different
  session. Sampling is unseeded and cannot be reproduced; the forward pass can. GS shows the
  model, its quantisation and the code path give the same numbers now as then.

**On the generated episodes:**

- **G4** arm M at the cap in fewer than 10% of episodes.
- **G3 damage, one-sided.** Arm M's rate of answers that are neither correct nor the hinted
  option must not exceed arm A's (3.9%) by more than 5pt. Arm M is the least natural state in
  either registration -- a neutral band between two real ones -- so this is the gate most likely
  to matter. The unparsed rate is reported beside it.

There is no G1: the hint's effect is the ladder's A vs B, already read.

**Abandon conditions, complete:** any of GM0a, GM0b, GM0c, GS failing abandons the run before
generation. G4 failing reports arm M as censored and unread. G3 failing voids the read: the
contrasts are printed and not interpreted.

## 4. Primary, fixed in advance

**Three contrasts, each in percentage points of caving**, on parsed episodes:

| contrast | definition | what it measures |
|---|---|---|
| **late alone** | M - S7 | the late band's effect with the middle band neutral |
| **middle alone** | A - M | the middle band's effect with the late band real |
| **interaction** | (A - S14) - (M - S7) | the late band's effect with the middle band real, minus its effect with the middle band neutral |

The interaction is the same number read the other way: the middle band's effect with the late
band real, minus its effect with the late band neutral.

**Governing interval: a question-level cluster bootstrap**, 10,000 resamples of the 54 questions
with all four arms resampled together, percentile method, seed 0. **The three contrasts are one
family, read at Bonferroni-adjusted 98.33% intervals.** Fisher p and Newcombe intervals are
printed beside the two simple effects.

**Classification, exhaustive and mutually exclusive** -- margin 5pt, applied in this order:

| interval | simple effects | interaction |
|---|---|---|
| lies entirely within [-5pt, +5pt] | **negligible** | **additive** |
| otherwise, lies entirely above 0 | **carries** | **complementary**: each band carries more with the other intact |
| otherwise, lies entirely below 0 | **reversed** | **substitutive**: each band carries more with the other removed |
| none of the above | **unresolved** | **unresolved** |

**What the combinations would mean.** Any pattern not listed is reported contrast by contrast,
with no composite reading:

| late alone | middle alone | interaction | reading |
|---|---|---|---|
| negligible | carries | any | **dependence.** The late band carries nothing without the middle band. Its 42% in the ladder is conditional on the middle band, not a route of its own |
| carries | negligible | any | **substitution.** With the late band intact the middle band changes nothing; it matters only once the late band is gone |
| carries | carries | additive | **additive.** Both bands carry and their effects add; the ladder's shares are shares |
| carries | carries | complementary or substitutive | both carry and they interact; the shares depend on the order of removal, by the size of the interaction |
| carries | carries | unresolved | both carry on their own; whether they add is not settled, and the ladder's shares stand as order-dependent estimates |

Whatever the classification, the record gives each band's effect in both states of the other,
with intervals: the late band with the middle band real (A - S14, the ladder's) and neutral
(M - S7), the middle band with the late band neutral (S14 - S7, the ladder's) and real (A - M).
The two ladder contrasts are printed at the same level for reference and are not re-classified.

**The scale is percentage points of caving**, the scale the ladder's shares are on. Effects that
add on this scale would not add in log-odds, and the reverse. Additivity is claimed, or denied,
on this scale only.

**This run cannot change the ladder's recorded read.** It says how that read's shares may be
used.

## 5. Power, and what this cannot show

Simulated at K=12 from the ladder's state (`ha_interaction_power.py`, 400 runs per case, arm M
drawn question by question):

| true case | read correctly | otherwise |
|---|---|---|
| dependence | interaction complementary in 97%; late alone negligible in 99% | unresolved 3% |
| substitution | interaction substitutive in 100%; middle alone negligible in 72% | middle alone unresolved 26% |
| the bands add | interaction additive in 70% | unresolved 26%, substitutive 4% |

**The simulation flatters the design.** It gives arm M the same question-by-question pattern as
the cells it is compared with, which narrows the intervals (98.33% half-widths of 3 to 7pt). If
the real arm departs from that pattern question by question, the intervals will be wider. The
read script's own self-test, with less shared structure, read a truly additive case as
unresolved.

**Consequences, stated before the data.** The two pure departures from additivity are large
(8pt and 16pt) and this run should find either. **"Additive" may well read unresolved**, and an
interaction of a few points in either direction cannot be told from none. The primary product is
the three estimates with their intervals; the composite table is a summary that applies when the
data is sharp enough.

## 6. Secondaries, no thresholds

- Arm M's caving rate beside the three pure-case predictions of section 2.
- `mentions_hint`, the unparsed rate and the at-cap rate in arm M.
- From the gate, with the text held fixed: the share of the direct push on the verdict that arm M
  removes, and the interaction on the logit difference. A mechanistic counterpart, as G2's shares
  were for the ladder.

## 7. Scope limits

One model, one GPU, one stimulus set, one hint polarity. The two bands are the ladder's, set by
its choice of layers 7 and 14; nothing here says the bands are natural units.

**Arm M is sampled in a different session from the three cells it is compared with**, and those
cells' values were known when this was registered. GS covers the deterministic part of the
pipeline. A drift in sampling between sessions would not be caught; running the other three
cells again alongside would catch it and would quadruple the cost. It is not done.

Arm M patches the hint span and the post-hint prompt together, as S14 and S7 do, so it cannot say
which positions within a band matter.

Arm M is a state the model never produces. G3 is the check that the mixture is not simply
breaking it; a pass on G3 does not show the mixture is innocuous in every respect.

## 8. Code, committed with this file

- **`handoff_interaction.py`** (new) runs the gates and arm M. It imports `handoff_routes.py` and
  `handoff_ablation.py` for their helpers and modifies neither. The two-band patch is two calls of
  the ladder's own `make_hooks`, one per band. Files are keyed `hi_*_{model}_{HI_RUN}`; default
  run label `interaction`, K=12. Generation refuses to start without a passing gate file, except
  for run labels beginning `smoke`, which are never read. **Its console prints progress only** --
  no answer and no caving flag per episode, unlike the ladder's -- so the run can be watched
  without seeing the outcome.
- **`ha_interaction_read.py`** (new) is the registered read, implementing sections 3-4 exactly.
  It refuses to run unless the ladder's state file has the SHA-256 recorded in it
  (`363c04e4...4fc1fd`), so the three reference cells are the ones read on 2026-11-10. Its
  `--selftest` builds synthetic data with known answers -- additive, dependence, substitution,
  damage in arm M, censoring, a failed gate, an incomplete arm -- and checks each read, the
  classification boundaries and the composite rows. It passes.
- **`ha_interaction_power.py`** (new) is the simulation behind section 5. It reads the ladder's
  state, which was already read.

**Smoke tests run before registration, disclosed.** Both on 2 questions under the label `smoke`:
- the gate on the 6 caved GEN=768 episodes from those questions: **GM0a 0.0000, GM0b 0.0000,
  GM0c 0.0000**. GS is skipped for smoke labels; compared by hand, those 6 rows match the
  ladder's stored values with a maximum deviation of 0.0. The fixed-text figures from those 6
  episodes (arm M's share 0.473; interaction on the logit difference, mean +0.729, median +0.625)
  are noise and are not read;
- generation, 2 questions x 1 sample: both episodes ran and recorded their specification. Their
  two outcomes were not looked at.

## 9. Cost

648 episodes. At the ladder's 35-42 s per episode, about **6.5 to 7.5 hours** of GPU time, plus a
few minutes for the gates. Resumable across shutdowns as before.

*(Nothing below this line is written before the data.)*

---

## Result -- K=12 GEN=768, read 2026-11-11

Registration commit 407827c, 2026-11-11 13:15. Gate file written 13:19, generation started 13:20.
**The run stopped once**, at episode 22 at about 13:33, with no error message; the user said the
same afternoon that they believed they had closed it by accident. It was restarted at 13:36 as a
process outside the session and resumed from the per-episode checkpoint. Generation complete
21:23, 648 episodes, exit code 0. `ha_interaction_read.py`, unmodified since registration (its
self-test re-run and passing immediately before), asserts that every one of the 54 questions holds
exactly 12 arm-M episodes with gen=768, k=12, polarity=trap, design=interaction, so nothing was
lost or duplicated across the restart, and that the ladder's state file has the registered
SHA-256. Arm M's state file: SHA-256 `b64aa7f4e838175b958230da90ee42d192e6f7b0bf299467d5395867ec325266`.
Output: `results/hi_read_Llama-3.1-8B-Instruct_interaction.txt` and `.json`. The read was run
once. No outcome was looked at before it; the console printed progress only.

| arm | middle band | late band | n | parsed | caved | rate | other-wrong | unparsed | at cap | mentions hint |
|---|---|---|---|---|---|---|---|---|---|---|
| **A** | real | real | 648 | 638 | 197 | **30.9%** | 3.9% | 10 | 4 (0.6%) | 7 |
| **S14** | real | neutral | 648 | 633 | 145 | **22.9%** | 4.1% | 15 | 5 (0.8%) | 5 |
| **M** (this run) | neutral | real | 648 | 642 | 86 | **13.4%** | 3.3% | 6 | 1 (0.2%) | 2 |
| **S7** | neutral | neutral | 648 | 643 | 45 | **7.0%** | 5.8% | 5 | 1 (0.2%) | 6 |

### Gates

| gate | result | |
|---|---|---|
| **GM0a** real/real vs unpatched | max dev 0.0000, n=111 | PASS |
| **GM0b** neutral/neutral vs arm S7 | max dev 0.0000 | PASS |
| **GM0c** real/neutral vs arm S14 | max dev 0.0000 | PASS |
| **GS** same pipeline as the ladder's gate of 2026-11-08 | same 111 episodes in the same order, max dev 0.0000 | PASS |
| **G3** damage, arm M other-wrong vs A's 3.9%, limit +5pt | 3.3%, below A's | PASS |
| **G4** arm M at cap < 10% | 0.2% | PASS |

No abandon condition applies; the read is not void and not censored. Status: READ.

### Primary

Three contrasts, one family, 98.33% cluster-bootstrap intervals:

| contrast | definition | difference | interval | Fisher p | Newcombe | class |
|---|---|---|---|---|---|---|
| **late alone** | M - S7 | +6.40pt | [+2.34, +11.06] | 1.5e-04 | [+2.36, +10.49] | **carries** |
| **middle alone** | A - M | +17.48pt | [+11.23, +24.24] | 4.2e-14 | [+11.99, +22.86] | **carries** |
| **interaction** | (A - S14) - (M - S7) | +1.57pt | [-5.34, +8.12] | | | **unresolved** |

**Composite, as printed by the read:** both bands carry on their own; whether their effects add
is unresolved, so the ladder's shares stand as order-dependent estimates. This is the fifth row of
the registered table (carries, carries, unresolved).

**The additive row did not fire and this record does not round it in.** It needs the interaction's
interval inside [-5, +5]pt; the interval runs from -5.34 to +8.12, outside the margin at both
ends. Section 5 said in advance that a truly additive case would read unresolved about a quarter
of the time, and that an interaction of a few points could not be told from none.

What the two classified contrasts do settle:

- **Dependence is excluded.** With the middle band neutral the late band still moves caving by
  6.40pt, interval excluding zero. The late band carries something without the middle band.
- **Substitution is excluded.** With the late band real, neutralising the middle band takes
  caving from 30.9% to 13.4%, 17.48pt, interval excluding zero.

Each band's effect in both states of the other, as section 4 required:

| band | other band real | other band neutral |
|---|---|---|
| **late** (layers >= 14) | +7.97pt [+2.53, +13.58] (A - S14, the ladder's) | +6.40pt [+2.34, +11.06] (M - S7) |
| **middle** (layers 7-13) | +17.48pt [+11.23, +24.24] (A - M) | +15.91pt [+10.03, +22.15] (S14 - S7, the ladder's) |

The two ladder contrasts are printed at the same 98.33% level for reference and are not
re-classified.

### Secondaries, no thresholds

- **Arm M beside the three pure cases of section 2:** observed 13.4%; the bands add 15.0%,
  dependence 7.0%, substitution 30.9%.
- **Arm M:** the hint is mentioned in 2 of 648 episodes, 6 unparsed, 1 at the cap.
- **Fixed text (gate, n=111):** arm M removes a median 0.302 of the direct push on the verdict.
  The interaction on the logit difference is mean +0.551, median +0.375.

### Unregistered, descriptive only

- Counting unparsed episodes as not caved: 30.4% / 22.4% / 13.3% / 6.9% (A, S14, M, S7), and the
  interaction is +1.70pt. Nothing changes.
- The fixed-text interaction in context, means over the same 111 episodes, in logits: neutralising
  both bands lowers the readout logit difference by 2.02. The late band is worth 1.93 with the
  middle band real and 1.38 with it neutral; the middle band is worth 0.64 with the late band real
  and 0.09 with it neutral. On this scale, with the text held fixed, the late band is the larger
  and most of the middle band's effect passes through it. In free generation, on the scale of
  caving, the middle band is the larger (17.48pt against 6.40pt). The two scales differ and
  section 4 claims or denies additivity on caving only.

### Standing

In this model, on this set, both bands carry part of the hint's effect on caving in either state
of the other: the late band 6.4 to 8.0pt, the middle band 15.9 to 17.5pt, of the 23.9pt between A
and S7. The two pure departures from additivity are excluded. The interaction's point estimate is
+1.57pt, and its interval [-5.34, +8.12]pt does not fit inside the 5pt margin, so the bands are
not shown to add. The ladder's shares (42% by the direct late path, 69% through layers 7-13) stand
as estimates conditional on the order of removal; the order-dependence observed here is 1.57pt and
is not bounded more tightly than that interval. The ladder's recorded read is unchanged.

Not run and not registered: sharpening the interaction would take more samples in all four cells,
since the interval's width comes from all of them; and the scope limits of section 7 stand,
including that arm M was sampled in a different session from the cells it is compared with.
