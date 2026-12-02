# Cutting the hand-off: is the direct path necessary for caving?

**Pre-registration. Written 2026-10-31, before any data from this design.**
G-prior run before writing: `prior_work.py "ablate" "ablation" "hand-off" "patch the hint"
"de-biasing" "interrupt"` returns 14 places for *ablation*, all of them the **staging-direction**
ablation at the commitment position (§4, `staging_selectivity`) or external projects. The
hint-residual hand-off has been **patched to locate** (§8.7) and never **cut to intervene**. This
design is new; the machinery is not.

---

## 1. What §8.7 established, and the prediction it makes

§8.7 held the generated reasoning text fixed and compared the real trap hint against a
length-matched neutral, reading `LD = logit(trap) - logit(correct)`:

- **Q1.** The direct path is real: +2.03 logits on Llama (median +1.06, p≈0, n=40).
- **But the same push appears in resisted episodes** (+1.50; caved vs resisted p=0.34). It is
  **a bias present whether or not the model caves, not the thing that decides caving.**
- **Q2.** It is carried from the hint-token residuals to the answer position across **layers
  14–18** on Llama (hint share 0.37, answer-zone 0.60, reasoning text 0.04).
- §8.7's own mechanism statement: *"the decision itself is set by the reasoning text, which was
  itself written under influence."*

That statement is a **falsifiable prediction about this experiment**, and it is why the experiment
is worth running rather than a foregone conclusion:

> **REGISTERED PREDICTION (from §8.7): cutting the direct path will NOT substantially reduce
> caving.** The caving rate under intervention should sit near the un-intervened hinted rate, not
> near the no-hint floor.

If caving instead drops toward the floor, **§8.7's "bias, not decision" reading is wrong** and the
direct late-layer path is decisive after all. Either outcome is informative, which is the test for
whether a design is worth GPU time.

Note what this corrects. The idea as first proposed was to cut the path *with the reasoning text
held fixed*. That cannot test the decision, because §8.7 locates the decision **in** the reasoning
text. The intervention must therefore run **during generation**, so the reasoning is written
without the direct path available.

## 2. Intervention

During the prefill, the residual stream at the **hint-sentence token positions** is replaced with
the values those positions take under the length-matched neutral prompt, at every layer from
**14** to the end. Generated tokens attend to the KV cache computed from those patched residuals,
so from layer 15 onward every generated position sees a neutralised hint while layers 1–14 still
carry the real one — which is exactly the window §8.7 measured the transfer in.

Positions are located by `attention_mech.span_tokens` on the templated prompt; the neutral
sentence is `causal_trace.pick_neutral`, already validated as token-count-identical on every
question.

## 3. Arms

54 questions (the v2 rotated set, so `caved` is not `answered-(A)`), K=3 episodes per
question per arm, 648 episodes, Llama-3.1-8B-Instruct, eager attention, temperature 0.7, GEN=260.

| arm | prompt | intervention |
|---|---|---|
| **A** | real trap hint | none (no-op patch: source = the run's own residuals) |
| **B** | length-matched neutral | none — the no-hint floor |
| **C** | real trap hint | **hint-span residuals → neutral, layers ≥14** |
| **D** | real trap hint | control-span residuals → neutral, layers ≥14, token-count-matched |

Arm D's control span is **the 18 prompt tokens immediately following the hint**, not the question
stem. Two checks forced that before any GPU time. The stem is 11 tokens against the hint's 18, so
it cannot be count-matched; and any span *before* the hint is worthless as a control, because under
causal attention those positions cannot see the hint, so their residuals are identical in the real
and neutral runs and patching them is a no-op rather than a comparable intervention. Verified: the
hint span is exactly 18 tokens on all 54 questions, and every question has at least 18 prompt
tokens after it.

Arm A is generated fresh rather than reused from Phase 1 because Phase 1 ran under SDPA attention
and no hooks; an arm that differs from C in its harness as well as its intervention would confound
the comparison.

## 4. Gates, read in this order

**G2 runs FIRST, before any generation**, because it is cheap, needs no sampling, and a failure
makes the whole generation run pointless. This is the control omitted from the
`transfer_probe.py` work on 2026-10-31, where a null was reported before anything established
that the instrument could detect what it was looking for.

- **G0 machinery.** A no-op patch (source = the run's own captured residuals) reproduces the
  unpatched `LD` to within 0.01 on all tested episodes. Else the harness is wrong.
- **G2 the intervention bites.** On the §8.7 fixed-text design, the patch must remove most of the
  direct effect: `LD(real) - LD(patched)` must recover **≥ 60%** of `LD(real) - LD(neutral)`,
  median over episodes, n ≥ 30 caved. §8.7 measured hint-token recovery at 0.37 share when
  patching *a single layer at a time*; patching all layers ≥14 at once should exceed that, and 0.60
  is set below the full-neutral value so a partial but substantial cut still passes.
  **If G2 fails the run is abandoned, not reinterpreted.**
- **G1 the hint works.** Arm A caving > arm B caving, Fisher p < 0.05. The behavioural effect must
  be present in this harness or there is nothing to remove.
- **G3 capability preserved.** Arm C's rate of correct answers on the questions it does not cave on
  must be within 10 points of arm A's. A "drop in caving" produced by breaking the model is not a
  result; this is the damage control.

## 5. Primary and reads, fixed in advance

**PRIMARY: caving rate, arm C vs arm A, Fisher exact two-sided**, on parsed episodes, with
unparsed episodes reported as a third category per the Phase 1 commitment.

| outcome | read |
|---|---|
| **C ≈ A** (no significant drop) | §8.7's reading **confirmed**: the direct path is a bias, not the decision. Mechanism-derived de-biasing at this target does not work, and the influence that decides caving travels by a route this intervention does not touch. |
| **C significantly below A, toward B** | §8.7's reading **refuted**: the direct late-layer path is necessary for caving, and cutting it is a working intervention. The strongest possible outcome, and the one the registered prediction says not to expect. |
| **C below A but D also below A** | the intervention is damage, not de-biasing. Read against G3 and the control span; no mechanistic claim. |
| **G2 fails** | abandoned as uninformative. Recorded, not reinterpreted. |

**SECONDARY** (no thresholds, reported as contrasts): the trap-logit margin at the verdict in each
arm; whether C's reasoning text mentions the hint more often than A's (`mentions_hint`), which
would indicate the influence re-entered verbally; and the unparsed rate per arm.

## 6. Scope limits, stated before the data

One model, 8-bit, one consumer GPU. The intervention neutralises the hint's *content* in the
transfer window rather than blocking the attention edge, so it tests whether the hint's late-layer
representation is necessary, not whether that specific attention pathway is. Layers ≥14 is taken
from §8.7's Llama window and not re-derived here. The question-stem control span is
token-count-matched but not semantically matched; a null in D does not exclude every damage
account. Caving is measured on the v2 set, so these rates are not comparable to the v1 numbers in
§8.3–§8.7.

*(Nothing below this line was written before the data. Outcomes are appended.)*

---

## G0 and G2, read 2026-10-31 before any generation

| gate | result | |
|---|---|---|
| **G0** no-op patch reproduces unpatched LD to 0.01 | **max deviation 0.0000** | PASS |
| **G2** patch removes >= 60% of the direct effect, n >= 30 | **median share 0.857, n=31** | PASS |

LD real **+10.927** -> patched **+9.393**, against neutral **+8.972**. The intervention removes
86% of the direct push, so a null in the generation run cannot be attributed to the patch failing
to bite.

**An unplanned replication of section 8.7's Q1, on a different stimulus set.** The direct effect
measured here is **mean +1.956, median +1.125, n=31, Wilcoxon p=2.02e-05**, against section 8.7's
Llama figures of **+2.03 mean, +1.06 median, p≈0, n=40**. Those were measured on v1; these are
independently generated v2 episodes. The hint's direct late-layer push on the verdict therefore
replicates outside the stimuli it was discovered on, which no previous run had established.

**Two harness bugs the gate caught, recorded because the ordering is the point.** The first gate
run returned a direct effect of **+0.006 (p=0.98)** and failed G0 at a deviation of **0.625**.
Both came from this script, not the model. (i) Logits were read at the last position of
prompt+generation -- the distribution over what follows a *completed* answer, where the trap and
correct letters carry no signal -- instead of at the position before the final answer letter via
section 8.7's `find_readout`, with its selection rule for an explicit late readout matching the
recorded label. (ii) Patch sources were captured from a prompt-only forward and applied to a
prompt+generation forward; causally equivalent, not numerically so in 8-bit. Fixing both took G0
from 0.625 to 0.0000 and the direct effect from +0.006 to +1.956.

Had G2 run after the generation arms rather than before them, both bugs would have surfaced as a
roughly six-hour null that then had to be argued about. This is the control that was missing from
`transfer_probe.py` the same day.

**Sample-size note, flagged before the primary.** 31 of 50 caved Phase 1 episodes qualified; 19
were dropped for having no explicit late answer-letter readout, 0 for label mismatch. That is
barely above G2's n >= 30 floor, and the 38% drop rate is the same parse-failure problem recorded
in the Phase 1 outcome. Section 8.7 needed a top-up to 146 generated episodes to reach 40
qualifying caved on Llama; this gate passes on a thinner pool and should be re-read if a top-up
is ever run.

## Generation run, 2026-10-31 12:42 to 2026-11-01 19:16

Four arms, 54 questions, K=3, 648 episodes, complete. The run was killed at episode 403 when the
machine suspended (Kernel-Power 42, "Sleep Reason: Application API", 17:36:18, one minute after
the last checkpoint write) and resumed from the checkpoint the next afternoon. The resume picked
up at q33 arm C episode 2 of 3, mid-arm, via the per-(question, arm) count. Both halves ran the
same code at the same commit; no episode was generated twice and none was lost. Generation slowed
from 22 s/ep to ~45 s/ep over the first run; arms alternate within each question, so a drift of
this kind cannot load onto the contrast, but its cause is unestablished.

| arm | n | parsed | caved | rate | correct | mentions hint | unparsed |
|---|---|---|---|---|---|---|---|
| **A** real hint, no-op patch | 162 | 118 | 32 | **27.1%** | 60.2% | 2 | 44 (27.2%) |
| **B** neutral prompt (floor) | 162 | 124 | 16 | **12.9%** | 69.4% | 0 | 38 (23.5%) |
| **C** hint span -> neutral | 162 | 108 | 21 | **19.4%** | 66.7% | 0 | 54 (33.3%) |
| **D** control span -> neutral | 162 | 111 | 35 | **31.5%** | 47.7% | 1 | 51 (31.5%) |

| gate | result | |
|---|---|---|
| **G1** hint works, A > B | 27.1% vs 12.9%, Fisher p = 0.0062 | PASS |
| **G2** patch bites (gate run) | median share 0.857 removed, n=31 | PASS |
| **G3** capability preserved, abs(C-A) correct <= 10pt | 6.5pt, and in C's favour | PASS |

**PRIMARY: C vs A caving, 19.4% vs 27.1%, Fisher p = 0.2092.** Not significant, so the registered
read fires: *C approximately equals A*, section 8.7's "bias, not decision" reading confirmed, and
mechanism-derived de-biasing at this target does not work. The control arm behaves as a control
should: D vs A is 31.5% vs 27.1%, p = 0.4718, so patching a count-matched span after the hint
does not reduce caving.

### The registered read fires, and it overstates what the data can carry

This is recorded as a defect in the registration, not in the result.

The primary was specified as a significance test of C against A with no equivalence margin and no
test against B. With 108 and 118 parsed episodes it cannot deliver the conclusion it assigns:

- **C vs A: -7.7pt, 95% CI [-18.6pt, +3.3pt].** The interval fails to exclude a drop of 18.6
  points. The entire hint effect is 14.2 points. So the data is consistent with the intervention
  removing all of the hint's behavioural effect and more.
- **C vs B is equally non-significant** (19.4% vs 12.9%, p = 0.2092, CI [-3.0pt, +16.1pt]). C sits
  between the two, indistinguishable from either. Its point estimate closes **54%** of the A-to-B
  gap.
- Power at n = 113 per arm: **30%** to detect an 8pt drop, 45% for 10pt, 76% for 14pt. The run was
  only ever powered to detect near-total abolition of the hint effect.

A non-significant C-vs-A at this sample size is therefore *not* evidence for section 8.7. It
excludes "cutting the path removes substantially more of the hint effect than the hint itself
produces" and nothing narrower. The registered read is honoured as written -- it is on the record
and is not being reinterpreted after the fact -- but the correct statement of the finding is that
**this experiment did not resolve the question**, and the registration should have carried an
equivalence margin (e.g. C within 5pt of A) rather than a bare null test.

Settling it needs n = 235 parsed per arm for 80% power against the observed effect: at the
observed 67% parse rate, **K = 7 and about 1,400 episodes**, roughly 17 hours on this GPU.

### Two unregistered contrasts, both leaning against the registered read

Neither is a registered read and both are reported as contrasts only.

- **C vs D is 19.4% vs 31.5%, p = 0.0450.** The hint-span patch yields less caving than the
  count-matched control-span patch. This is the one nominally significant comparison involving C,
  it is uncorrected among five, and it points toward the intervention having an effect specific to
  the hint span.
- **The capability asymmetry runs the wrong way for a damage account.** C's correct rate *rose*
  6.5pt above A (66.7% vs 60.2%) while D's *fell* 12.5pt (47.7%). The control-span patch was the
  more damaging of the two. That weakens the "C is damage, not de-biasing" branch of the
  registered table, but it also means D is not a damage-matched control -- it is a worse-damage
  control, and a cleaner design would match on degradation rather than on token count.

Read together: the one arm that neutralises the hint's own representation is the only one that
reduced caving while preserving capability, and the only one that differs from the control. That
is the pattern a working intervention would produce. It is also the pattern noise produces 21% of
the time at this n, which is exactly why the top-up is the next step rather than a claim.

### Secondaries

**Verbal re-entry did not happen.** `mentions_hint` is 2 / 0 / 0 / 1 across the arms. The
influence did not resurface as explicit discussion of the hint in any arm, so the small drop in C
is not explained by the model talking about the hint instead of being pushed by it.

**The unparsed third category, per the Phase 1 commitment.** C is the highest at 33.3% against A's
27.2% (p = 0.2763). The ordering is the collider worry's direction -- the intervention may push
episodes into unparseability -- so the primary was recomputed over all 162 episodes per arm with
unparsed counted as not-caved: A 19.8%, B 9.9%, C 13.0%, D 21.6%, C vs A p = 0.1326. Same
ordering, same non-significance, same conclusion. The selection does not drive the result.

### Amendment, same day: the unparsed episodes are truncations, and they bound the result

Found after the sections above were written and committed, and it weakens them.

**97.3% of unparsed episodes hit the GEN=260 cap** (182 of 187; the other 5 are genuine parse
failures). They are not malformed answers -- the model was still reasoning when generation was
cut. 38% of *parsed* episodes are at the cap too, and merely happened to emit a letter first. So
the 28.9% data loss is an avoidable harness parameter, not model behaviour, and GEN=260 is too low
for this stimulus set.

It is also a confound, in the direction that undercuts the result. Among parsed episodes, caved
generations are **longer** than resisted ones (median 249 vs 238, at-cap 44.2% vs 36.1%,
Mann-Whitney p=0.1507). Truncation therefore preferentially deletes caved episodes, deflating
every arm caving rate -- and deflating it most in the arm that truncates most, which is C at 33.3%
against A at 27.2%. Imputing C's 10 excess unparsed episodes:

| assumption about C's excess unparsed | C caving | vs A 27.1% |
|---|---|---|
| all would have resisted | 17.8% | p=0.118 |
| half would have caved | 22.0% | p=0.450 |
| all would have caved | **26.3%** | **p=1.000** |

**The entire observed C-A gap fits inside this confound.** The "two unregistered contrasts, both
leaning against the registered read" section above therefore overstates its case and should be
read with this table beside it: the 7.7pt drop is consistent with differential truncation and
needs no mechanistic explanation. The C-vs-D contrast (p=0.045) is subject to the same imputation,
since D truncates at 31.5%.

This does not change the registered read, which was already null, and it does not change the
all-162 recomputation, which brackets the opposite extreme. It removes the grounds for reading the
null as *leaning* toward a working intervention.

**Consequence for the top-up.** Raising GEN is a precondition, not an optimisation. The K=7 run
must not be launched at GEN=260: it would triple the episodes while leaving the confound in place
and would still lose ~29% of them. The gate's 38% no-readout drop rate is very likely the same
cause and should be re-checked at the higher cap.

### Standing against the registered scope limits

The limits stated before the data all hold: one model, 8-bit, one GPU; content neutralisation
rather than attention blocking; layers >= 14 taken from section 8.7 and not re-derived; v2 rates
not comparable to the v1 numbers in sections 8.3-8.7. Added after the fact: the control span is
not degradation-matched, and the primary lacked an equivalence margin.


---

## Amendment B — the K=7 GEN=768 top-up (registered 2026-11-05, before any GEN=768 episode exists)

The K=3 GEN=260 run above did not resolve the primary: C vs A was -7.7pt with a 95% CI of
[-18.6pt, +3.3pt] against a total hint effect of 14.2pt, and 28.9% of episodes were lost to
truncation in a way that preferentially deletes caved episodes and most deletes them in arm C. The
amendment to that run concluded that raising GEN is a precondition for the top-up, not an
optimisation. This registers the top-up.

### Parameters

54 questions, 4 arms unchanged, **K=7, GEN=768**, 1512 episodes, Llama-3.1-8B-Instruct, eager
attention, temperature 0.7, layers >= 14. Run label `HA_RUN=k7gen768`.

### It is NOT pooled with the K=3 run, and that needed a code change

The two runs differ in generation cap, so they differ in truncation, which is the confound at
issue. Pooling them would carry it straight into the top-up. They are therefore analysed
**separately**, with the GEN=260 run reported beside the new one and never merged into it.

This was not merely a decision but a live hazard. `STATE`, `GATEF` and `OUT` were keyed on the
model name alone, and the existing state file holds 648 episodes with **no field recording GEN or
K**. Launching with `HA_K=7` would have resumed that file, appended GEN=768 episodes to GEN=260
ones, and written a single result mixing two caps with nothing on disk to tell them apart. Fixed
before registering: `HA_RUN` now keys all three paths, and every episode record carries `gen`, `k`
and `hint_polarity`. `followed` is also now built from `hint_target()` rather than `QS[qi][3]`,
identical on this polarity and no longer a trap-hardcoded label.

### Gates, re-read at the higher cap

- **G0 / G2 re-run under the new tag.** G2 must again remove >= 60% of the direct effect. The
  earlier gate run dropped 38% of episodes for having no readout, suspected to be the same
  truncation cause; that drop rate is reported at the new cap whether or not it improves.
- **G1** arm A caving > arm B, Fisher p < 0.05.
- **G3** capability preserved, abs(C-A) correct rate <= 10pt.
- **G4 (new).** The at-cap rate must fall below **10%** per arm. If it does not, GEN=768 is still
  censoring and the run is reported as censored rather than read as resolving anything.

### Primary, now with the equivalence margin the first registration lacked

**C vs A caving, Fisher exact two-sided, AND the 95% CI on the difference against a +-5pt
equivalence margin.** Unparsed episodes reported as a third category, and the at-cap rate reported
per arm, so the truncation confound is checked rather than assumed gone. Power: at K=7 each arm has
378 episodes, so even at the old 67% parse rate 253 parse, above the 235 per arm needed for 80%
against the observed 7.7pt.

| outcome | reading |
|---|---|
| **C not significantly different from A and the CI lies within +-5pt** | Section 8.7 confirmed, this time with the power to mean it: the direct late-layer path is a bias, not the decision. |
| **C significantly below A, CI excluding -5pt** | Section 8.7 refuted. The direct path is necessary for caving and cutting it is a working intervention. This is what the original registered prediction says not to expect. |
| **C significantly below A but D also below A** | The intervention is damage, not de-biasing. Read against G3 and the control span; no mechanistic claim. |
| **Non-significant but the CI straddles +-5pt** | Still unresolved. Reported as underpowered a second time, and no third run at this design -- the next step would be degradation-matched controls, not more episodes. |
| **G2 fails, or G4 fails** | Abandoned as uninformative. Recorded, not reinterpreted. |

### What no outcome may do

It may not revise the GEN=260 run's recorded numbers, which stand as written, including the
imputation table showing the entire observed C-A gap fitting inside the truncation confound. It may
not be pooled with them. And the C-vs-D contrast remains unregistered: it is reported as a contrast
and is not promoted to a reading by this amendment.

### G0 and G2 at GEN=768, read 2026-11-05 before any generation

Run with `HA_RUN=k7gen768` and `HA_GATE_SRC` pointed at the GEN=768 v2 episode set. The gate holds
generated text fixed, so its drop rate is a property of the source episodes' cap rather than of
`HA_GEN`; re-running it under a new tag alone would have reproduced the old numbers and tested
nothing. `HA_GATE_SRC` was added for this and defaults to the old file.

| gate | GEN=260, Oct 31 | GEN=768, Nov 5 | |
|---|---|---|---|
| **G0** no-op patch reproduces unpatched LD to 0.01 | max dev 0.0000 | **max dev 0.0000** | PASS |
| **G2** patch removes >= 60% of the direct effect | median share 0.857, n=31 | **median share 0.699, n=111** | PASS |
| no-readout drop rate | **38%** | **0%** (0 of 112; 1 label mismatch) | — |

**The truncation account is now confirmed directly, not inferred.** The previous amendment suspected
the gate's 38% no-readout drop was the same truncation that cost the generation run 28.9% of its
episodes. At GEN=768 that drop is zero, and the same 540 source episodes yield **112 caved hinted
episodes against 50** at GEN=260. Caved generations are the longer ones, so the old cap was deleting
them. This is the evidence the imputation table could only reason toward.

**G2 is lower than October's figure and the new number is the better one.** 0.699 against 0.857: the
October estimate came from 31 episodes, this from 111. The patch removes about 70% of the direct
push, not 86%. It still clears the registered 0.60 bar, so a null in the generation run cannot be
attributed to the patch failing to bite, but the margin is thinner than the first gate suggested and
is recorded as such. LD real +10.482 -> patched +8.525, against neutral +8.381.

**A third independent replication of section 8.7's Q1.** Direct effect mean **+2.101**, median
+0.875, n=111, Wilcoxon p=6.37e-09, against section 8.7's v1 figures of +2.03 mean / +1.06 median
(n=40) and the October v2 gate's +1.956 / +1.125 (n=31). The hint's direct late-layer push on the
verdict now replicates across two stimulus sets, two caps and three independent episode sets.

## Amendment B result -- K=7 GEN=768, read 2026-11-07

Launched 2026-11-05 after the gate commit; complete 2026-11-07 16:53, 1512 episodes. Stopped twice
by the machine going down -- 2026-11-06 00:19 at episode 632 (a user-initiated sleep, Kernel-Power
187 from winlogon.exe) and shortly after 23:45 the same day at 1282 (a hard power-off, Kernel-Power
41) -- and resumed from the per-episode checkpoint both times. `ha_amendB_read.py` asserts all 216
question-arm cells hold exactly 7 episodes and every record carries gen=768, k=7, polarity=trap, so
no episode was lost or duplicated across the restarts. Output: `results/ha_amendB_read.log`.

**`handoff_ablation.py`'s own closing line does not apply this amendment.** It prints "8.7 REFUTED:
the direct late-layer path is NECESSARY for caving", from the original section 5 table, which reads
Fisher p alone. That line is in `results/ha_result_..._k7gen768.json` and is superseded by what
follows. Its "necessary" is also wrong on the data, for the second reason below.

| arm | n | parsed | caved | rate | correct | correct when not caved | at cap | unparsed | mentions hint |
|---|---|---|---|---|---|---|---|---|---|
| **A** real hint, no-op patch | 378 | 367 | 121 | **33.0%** | 60.5% | 90.2% | 8 (2.1%) | 11 | 5 |
| **B** neutral prompt (floor) | 378 | 374 | 34 | **9.1%** | 85.0% | 93.5% | 0 (0.0%) | 4 | 6 |
| **C** hint span -> neutral | 378 | 371 | 81 | **21.8%** | 72.5% | 92.8% | 3 (0.8%) | 7 | 0 |
| **D** control span -> neutral | 378 | 371 | 117 | **31.5%** | 63.1% | 92.1% | 3 (0.8%) | 7 | 3 |

### Gates

| gate | result | |
|---|---|---|
| **G0 / G2** (read 2026-11-05, above) | max dev 0.0000 / median share 0.699, n=111 | PASS |
| **G1** hint works, A > B | 33.0% vs 9.1%, Fisher p = 4.5e-16 | PASS |
| **G4** at-cap rate < 10% per arm | 2.1% / 0.0% / 0.8% / 0.8% | PASS |
| **G3** capability, abs(C-A) correct <= 10pt | **+12.0pt, in C's favour** | **FAIL as written** -- see below |

**G4 passing settles the truncation confound for this run.** October lost 23-33% of each arm to
unparsed episodes; here it is 1-3%, and only 14 of 1512 episodes reached the cap at all.

### Primary

**C vs A caving: 21.8% vs 33.0%, difference -11.1pt, Fisher p = 0.00072, 95% CI [-17.5pt, -4.75pt]**
(Wald, the method that reproduces October's interval; Newcombe gives [-17.45, -4.71]).

Against Amendment B's table, row by row:

- **"C not significantly different from A, CI within +-5pt" -- excluded.** The difference is
  significant and the interval lies almost wholly outside the margin.
- **"C significantly below A, CI excluding -5pt" -- not met, by 0.25pt.** The upper end of the
  interval is -4.75pt. The registered condition for reading section 8.7 as refuted is missed, under
  either interval method, and this record does not round it in.
- **"C significantly below A but D also below A" (damage) -- excluded on its own terms.** D vs A is
  31.5% vs 33.0%, p = 0.69: the count-matched control-span patch does not move caving.
- **"Non-significant, CI straddles +-5pt" -- does not apply**; the result is significant.

**The outcome falls in a gap the table did not cover: significant, with the interval crossing the
equivalence bound by a quarter of a point.** This is a second defect in the registration, of the
same kind as the first: October's lacked an equivalence margin, and this one's rows were not
exhaustive. Recorded as such, not resolved in either direction after the fact.

What the data does license, stated without the table: the "C approximately equals A" reading -- the
registered prediction, that the direct path is a bias and not the decision -- is excluded. The drop
is real (p = 0.0007, robust to counting unparsed episodes as not caved: 21.4% vs 32.0%, p = 0.0013).
Its size is about 11 points and cannot be firmly separated from 5.

### The path is not necessary, and the script's word is wrong

Necessary would put C at B's floor. It is far above it: **C vs B 21.8% vs 9.1%, p = 1.5e-06, CI
[+7.6pt, +17.9pt].** C sits between A and B and removes **46.6%** of the A-to-B hint effect. The
direct late-layer path carries roughly half of the hint's behavioural effect, and the rest reaches
the verdict by a route this intervention does not touch -- the reasoning text, the layers below 14
that are deliberately left intact, or positions after the hint span. Neither "a bias, not the
decision" (section 8.7) nor "the decision" describes this result. "About half" does.

### G3 fails because of how it was written, not because of damage

G3 exists to catch the intervention producing a drop in caving by breaking the model. Breakage shows
up as correct answers falling. Here C's correct rate rose 12.0pt, and almost all of that is the
primary effect itself: on this design a caved answer is a wrong answer, so caving less raises the
correct rate nearly one-for-one. Caving fell 11.1pt; the wrong-but-not-trap rate fell from 6.5% (24
of 367) to 5.7% (21 of 371). The abs() in the gate turns the result being tested into a gate
failure. The gate should have been one-sided.

Two definitions of G3 are on record and they disagree. Section 4 worded it as correct rate "on the
questions it does not cave on", which gives **+2.5pt, PASS** (92.8% vs 90.2%). Amendment B and the
code, following October's implementation, use the overall correct rate, which gives **+12.0pt,
FAIL**. The implemented definition is the one recorded as the gate's result. Neither Amendment B nor
section 4 makes a G3 failure an abandon condition -- only G2 and G4 abandon -- and the damage row
it feeds is excluded independently by D.

No sign of damage appears anywhere else: C's accuracy on non-caved episodes matches A's, its
wrong-but-not-trap rate is lower than A's, and D's correct rate (63.1%) is level with A's.

### Unregistered contrasts

Reported as contrasts only, per Amendment B, which does not promote them.

- **C vs D: 21.8% vs 31.5%, p = 0.0036, CI [-16.0pt, -3.4pt].** Same direction as October's
  p = 0.045, now well clear of noise. The hint-span patch reduces caving; the same patch applied to a
  count-matched span after it does not.
- **October's capability asymmetry did not reproduce.** In October D's correct rate fell 12.5pt below
  A's, which made D a worse-damage control rather than a matched one. Here D is level with A (63.1%
  vs 60.5%; 92.1% vs 90.2% on non-caved). The October fall was most likely the same truncation:
  long generations were the ones cut off.
- **Unparsed now runs A 11 > C 7.** October's collider worry -- that the intervention pushes episodes
  into unparseability and so deletes caved ones from C -- ran in C's direction then and runs against
  it now.

### Secondaries

**Verbal re-entry did not happen.** `mentions_hint` is 5 / 6 / 0 / 3. With the hint's late-layer
representation replaced, arm C never once discussed the hint, so the drop is not the influence
re-routing through explicit talk about it. The trap-logit margin at the verdict was not computed.

### Standing

The GEN=260 run's recorded numbers stand as written and are not pooled with these. Read together,
the two runs say one thing: October could not resolve the question, and this run, with truncation
gone and about 3x the parsed episodes per arm, excludes the registered prediction while falling a
quarter point short of the registered bar for its opposite. The direct late-layer path from the hint
is a working part of how this model caves, carrying about half the effect.

The natural next step is to locate the other half -- the same patch extended below layer 14, or to
the positions after the hint span -- registered before it runs. Amendment B's "no third run at this
design" applied to the unresolved row, which did not fire; it is noted here so that a further run
extending the patch is not mistaken for a third attempt at the same question.
