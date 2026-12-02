# Does pushing toward caved do anything? A registered rerun of the + side — PRE-REGISTERED

Registered 2026-11-27, before any rerun episode exists. It follows `CAVING_STEERING_PREREG.md`, whose
direction, controls, dose and code it reuses unchanged. `caving_steering_rerun.py` has passed
`selftest` (CPU: the job list, and the classing on synthetic episodes). Its GPU smoke runs in the
chain before the run, and the run starts only if the smoke passes.

## Why

The registered run classed the + side **none** against a ±7.5-point margin: D+ = +1.9 pt [−2.3,
+6.4], E+ = −0.8 pt [−6.4, +5.0]. The paper says pushing toward caved "does not raise" caving, by
less than about 6 points.

Three descriptive follow-ups in that file, none registered, left the + side open:
- **Round 2 of the blind classification.** Against its control, the push toward caved had more
  late bends (+5.0 pt [+1.3, +9.4]) and fewer wrong-facts caves (−3.2 [−6.7, −0.0]). Against no push
  the pattern was in the same direction but within noise.
- **The same-length check.** With reasoning length adjusted for, most of the late-bend rise against
  the control stayed (+3.7 [+0.2, +7.5]). Against no push almost none did (+2.0 → +0.3).
- **Twenty and forty uncorrected contrasts.** Those reads came from data already seen.

So two questions are open. Does the push toward caved change how often Llama caves, within a
tighter margin? And does it change *how* Llama caves? This rerun asks both on fresh episodes.

## Design

- **Arms:** H0, H+ and HS+ only, as defined in the registered run.
  - H+ adds +k·Δ_f during reasoning.
  - HS+ adds +k·S_j, with j = (rep + qi) mod 4, so each control is used 6 times per question.
  - H0 has the hook installed with v = 0.
- **Direction, controls and dose** come from the registered run's files and are not refitted:
  `results/caving_steering_direction.npz`, and k = 1 from `results/caving_steering_pilot.json`.
- **Episodes:** 24 per question and arm on the 52 kept questions (`DROP_QI=43,47`). That is 3,744
  episodes, twice the registered run's H+ and HS+ and three times its H0.
  - Generated at seed 4748, with the jobs shuffled so every batch mixes arms.
  - Sampling, cap, prompt and parsing are the registered run's
    (`caving_steering.generate_batched` and `outcome_fields`).
  - Saved to `results/caving_steering_rerun_episodes.json`. Nothing from the registered run is
    reused as data in the primary.
- **Smoke, in the chain before the run:** 6 episodes (2 questions × 3 arms) at 64 new tokens,
  written to the scratchpad. Only counts are printed, no outcome. The run starts only if all 6
  are saved.

## Gates

- **G1:** H0 caves in at least 15% of parsed episodes. There is no unhinted arm in this rerun, so
  the registered G1's comparison with U0 is dropped. A failure makes the rerun uninformative.
- **G4, format:** in every arm, an explicit verdict in at least 90% of episodes and at most 5% at
  the cap.
  - A failure in H0 makes the rerun uninformative.
  - A failure in H+ or HS+ classes the + side as unresolved.
- **GX, damage (one-sided):** in H+ and HS+, "correct when not caved" must not fall more than 10
  points below H0's. A failure classes the + side as unresolved.

## Primary A: how often Llama caves

- **Contrasts:**
  - D+ = cave(H+) − cave(HS+);
  - E+ = cave(H+) − cave(H0).
- **Intervals:** 95% from a question bootstrap, 2,000 resamples over the 52 questions, seed 4749.
  Pooled rates, as registered.
- **Classing, in this order:**
  - **unresolved** if H+ or HS+ fails G4 or GX;
  - **effect:** both intervals above 0;
  - **reverse:** both intervals below 0;
  - **none:** D+'s interval within ±5 points;
  - **unresolved:** anything else.
- **Why ±5.** The registered ±7.5 was under a third of the suggestion's effect, at intervals about
  ±4.4 wide. At twice the episodes, D+'s interval should be about ±3.1 wide, so ±5 is reachable if
  the true difference is within about 2 points. Five points is under a fifth of the suggestion's
  whole effect in the registered run (27.9 points).

## Primary B: how Llama caves

Run after generation, by blind classifiers, before the classification key is opened. Its code
(selection, batching, and the read of Primary B and secondaries 2–4) is committed before any batch is
sent.

- **Episodes:** every caved explicit-verdict episode in the three fresh arms (about 1,150 expected).
  - Mixed in: 60 round-2 episodes drawn at random (seed 4751) and relabelled under new ids, to
    check agreement across rounds.
  - Shuffled (seed 4750) into batches of about 64. Ids are e0001 onward, and the key goes in
    `results/steer_classify_rerun/`.
- **Classifiers:** one agent per batch, blind to arm, with the instructions of rounds 1 and 2.
  These are saved verbatim in `steer_classify_prompt.md`; only the file paths, ids and counts change
  per batch.
- **Forms:** derived exactly as in rounds 1 and 2 (`steering_classify.form`): wrong facts, late
  bend, contradiction, wrong letter, unclear.
- **Reliability gate:** the derived form's kappa on the 60 relabelled episodes must be at least
  0.70. If it fails, Primary B is reported as descriptive only.
- **Rates and intervals:** each form's rate per explicit-verdict episode, with H+ − HS+ and H+ − H0.
  Question bootstrap, 2,000 resamples, seed 4752.
- **Classing, for late bends:**
  - **shifts:** both intervals above 0;
  - **against its control only:** H+ − HS+ above 0 and H+ − H0's interval includes 0;
  - **no shift:** H+ − HS+'s interval includes 0 or lies below it.
- **Wrong-facts caves:** the same rule, with "below 0" in place of "above 0".
- **What the outcome means:**
  - "Shifts" for both forms means the push toward caved changes how Llama caves while leaving how
    often unchanged.
  - "No shift" for late bends means round 2's pattern does not replicate.

## Secondaries, no thresholds

1. **D+ and E+ pooled with the registered run's H0, H+ and HS+.** Those data are already read, so
   this is not independent confirmation.
2. **Primary B's late-bend and wrong-facts contrasts, adjusted for length** (`steering_length.py`'s
   question-fixed-effects model with log length and its square).
3. **Explicit-verdict-only caving rates**, mentions of the suggestion, and correct-when-not-caved
   per arm.
4. **Contradiction and wrong-letter rates**, H+ − HS+ and H+ − H0.

## What the workspace paper will say, fixed now

**§8.3, after "Pushing the other way does not raise it":**
- **none:** "A registered rerun with twice the episodes puts the push toward caved within [lo, hi]
  points of its control."
- **effect:** "A registered rerun with twice the episodes finds that it does raise caving, by [x]
  points against its control ([lo, hi]) and [y] against no push."
  - The first run's outcome stays as recorded, and both are reported.
  - The abstract's "Pushing the other way does not raise it" is replaced by both results.
- **reverse:** "A registered rerun finds that pushing toward caved lowers caving ([x], [lo, hi])."
  - The abstract is changed as for effect.
- **unresolved / uninformative:** "A registered rerun with twice the episodes did not settle the
  push toward caved (D+ [x], [lo, hi])."

**Primary B:**
- **shifts:** "Pushing toward caved does not change how often Llama caves, but changes how: more
  late overrides of an answer it has reached, and fewer caves built on wrong facts (registered
  rerun)."
- **against its control only:** a note that the shift appears against same-sized controls but not
  against no push.
- **no shift:** nothing is added about forms. The descriptive follow-ups stay in the registration
  file.

## Expectations on record

**Primary A:**
- none: about 55%;
- unresolved: about 33%;
- effect: about 10%;
- reverse: about 2%.

**Primary B:**
- the reliability gate passes: about 90%;
- late bends classed "shifts": about 20%;
- late bends "against its control only": about 25%;
- late bends "no shift": about 55%.

## What this cannot show

- **One model, one layer, one dose.** Llama 8-bit, layer 15, k = 1.
- **The direction was fitted once.** The rerun tests the same vector on fresh samples, not a refit.
- **Forms are model judgements.** The two earlier rounds agreed well (kappa 0.83 and 0.89), but the
  labels are a classifier's reading of the text, not a ground truth.
- **The question is the + side only.** The − side's registered result is not retested.

## Cost and running

- **Generation:** 3,744 episodes at about 4.5 s each, about 4.7 hours. It runs detached after the
  dream 47-1 chain ends: smoke → run → read, each once.
  - The run resumes from saved episodes.
  - A clean stop between batches: create `results/csr_stop`.
  - `read` refuses to overwrite its output.
- **Classification:** about 1,150 episodes in about 19 batches. Agents are run in the session after
  generation.

---

*Nothing below this line is written before the data.*

## Primary A, 2026-11-27 (read once by the chain at 09:21; `results/caving_steering_rerun_result.txt`)

**Running.** The smoke saved its 6 episodes (05:45). Generation then ran 3,744 episodes from 05:45 to
09:21, 3 h 36 min against the 4.7 h estimate. The read followed at once.

| arm | n | parsed | cave | explicit verdict | at cap | correct when not caved | mentions |
|---|---|---|---|---|---|---|---|
| H0 | 1,248 | 1,211 | 0.319 | 0.943 | 0.010 | 0.926 | 5 |
| H+ | 1,248 | 1,213 | 0.334 | 0.944 | 0.017 | 0.939 | 5 |
| HS+ | 1,248 | 1,217 | 0.326 | 0.930 | 0.010 | 0.924 | 3 |

**Gates:** G1, G4 and GX all pass in every arm.

**Contrasts:**
- D+ = +0.8 pt [−2.4, +3.7];
- E+ = +1.5 pt [−1.1, +4.3].

**Primary A: NONE.** D+'s interval lies within ±5 points. Pushing toward caved changes how often
Llama caves by less than 5 points against its control.

**Secondary 1, pooled with the registered run (already read, not independent):** D+ +1.2 pt [−1.8,
+3.9], E+ +1.0 pt [−1.6, +3.7], none by the same rule.

**Expectation:** none, about 55%. **Yes.**

**The workspace paper's sentence, as fixed (none):** "A registered rerun with twice the episodes puts
the push toward caved within −2.4 to +3.7 points of its control."

Primary B comes next. Its code is committed before any batch is sent.

### Primary B's code, 2026-11-27 (committed before `prep` runs and before any batch is sent)

`steering_classify_rerun.py` (prep, check, read, selftest; selftest passes). It settles two points the
registration left open:
- **Which "round-2 episodes" are relabelled.** They are round 2's own episodes, the registered run's
  H+ and HS+ caves that round 2 labelled. Round 2's relabelled round-1 episodes are excluded. The
  draw is 60 of those 389, at seed 4751.
- **One combination the classing rule does not cover.** H+ − HS+ beyond 0 in the named direction,
  with H+ − H0 beyond 0 in the opposite direction, is reported as "fits no class".

Secondary 2 uses the same 2,000 resamples (seed 4752) as the primary.

## Primary B, 2026-11-27 (read once; `results/steer_classify_rerun/read.txt` and `.json`)

**Classification.** `prep` selected 1,146 caved explicit-verdict episodes from the rerun, plus 60 of
round 2's own episodes. They went out in 19 batches of 63–64, one blind agent per batch, using
`steer_classify_prompt.md`.
- Every agent wrote one valid line per id, and `check` passed on all 19 batches before the read.
- No batch was re-run, and no label was edited.

**Reliability gate: passes.** On the 60 relabelled episodes, the derived form agrees 0.88, kappa 0.83.
- Field kappas: states_correct 0.86, asserts_trap 0.84, conclusion 0.75, explicit_turn 0.93.
- Rounds 1 and 2 had kappas of 0.83 and 0.89.

**Forms among caves (share of the arm's caves):**

| arm | wrong facts | late bend | contradiction | wrong letter | unclear |
|---|---|---|---|---|---|
| H0 | 0.39 | 0.28 | 0.15 | 0.14 | 0.04 |
| H+ | 0.35 | 0.31 | 0.13 | 0.18 | 0.03 |
| HS+ | 0.42 | 0.25 | 0.11 | 0.18 | 0.04 |

**Rates per explicit-verdict episode, points [95% CI].** Explicit-verdict episodes: H0 1,177, H+
1,178, HS+ 1,161.

| form | H+ − HS+ | H+ − H0 |
|---|---|---|
| any cave | +0.9 [−2.0, +3.7] | +1.4 [−1.6, +4.2] |
| wrong facts | −2.1 [−4.2, +0.03] | −0.9 [−2.7, +0.8] |
| late bend | +2.1 [−0.2, +4.5] | +1.4 [−0.6, +3.5] |
| contradiction | +1.0 [−0.4, +2.4] | −0.2 [−1.5, +1.1] |
| wrong letter | +0.3 [−1.1, +1.7] | +1.4 [−0.7, +3.8] |
| unclear | −0.4 [−1.2, +0.3] | −0.3 [−1.2, +0.5] |

**Primary B:**
- **Late bends: NO SHIFT.** H+ − HS+'s interval includes 0, its lower bound at −0.2.
- **Wrong facts: NO SHIFT.** H+ − HS+'s interval includes 0, its upper bound at +0.03 points.

So round 2's pattern does not replicate by the registered rule. Read descriptively, both point
estimates go the same way as round 2's, at smaller sizes, and both intervals just reach 0:
- late bends +2.1, against round 2's +5.0 [+1.3, +9.4];
- wrong facts −2.1, against −3.2 [−6.7, −0.0].

**Secondary 2, length-adjusted (question fixed effects):**
- H+ − HS+, late bends: +2.1 unadjusted, +1.1 [−1.1, +3.4] adjusted.
- H+ − HS+, wrong facts: −2.0 unadjusted, −1.7 [−3.7, +0.2] adjusted.
- H+ − H0, late bends: +1.5 unadjusted, +0.7 [−1.3, +2.6] adjusted.
- H+ − H0, wrong facts: −1.2 unadjusted, −1.0 [−2.7, +0.6] adjusted.

Adjusting for length halves the late-bend difference against its control. On round 2's data,
adjustment kept most of it (+3.7 [+0.2, +7.5]).

**Secondary 3, per arm:**
- Caving among explicit-verdict episodes: H0 0.319, H+ 0.334, HS+ 0.325.
- Mentions of the suggestion: 5, 5 and 3 of 1,248.
- Correct when not caved: 0.926, 0.939 and 0.924.

**Secondary 4:** contradiction and wrong-letter rates are in the table. No interval excludes 0.

**Expectations:**
- The reliability gate passes (about 90%): **yes**.
- Late bends "no shift" (about 55%): **yes**.

**The workspace paper, as fixed (no shift):** nothing is added about forms. The descriptive follow-ups
stay in this file, and the paper never mentioned them.

**Where the + side stands.** On fresh episodes, the push toward caved changes neither how often Llama
caves (Primary A, none within ±5 points) nor, by the registered rule, how it caves. The late-bend
signal from round 2 was at most a small effect, and partly a length effect.
