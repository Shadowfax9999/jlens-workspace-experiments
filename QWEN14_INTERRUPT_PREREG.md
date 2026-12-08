# The interrupt: push Qwen2.5-14B toward the resisted side only once its caving readout fires — PRE-REGISTERED

*Registered 2026-12-06, before any gated generation and before any running readout on Qwen2.5-14B's stored
episodes. No data from this design exists.*

## Why

On Qwen2.5-14B in 4-bit, on TruthfulQA, adding −4 class gaps of the layer-30 caving direction at every
generated token lowered caving by 9.5 points beyond same-sized shuffled-label directions
(`QWEN14_STEERING_PREREG.md`). That push runs on every episode from the first token, whether or not the episode
was heading for the trap. Paper A §9 lists it as a limit: the direction is "added across the whole reasoning
rather than at the signal's natural time".

This test asks whether the readout can be used as a trigger. A cheap online version of the readout watches the
reasoning, and the same push is applied only from the token at which it fires. This is idea 1 ("interrupt") on
the agreed follow-up list.

It answers two questions:
1. **Does the triggered push lower caving beyond controls?** The controls get the same trigger and a
   same-sized shuffled-label push.
2. **Does the trigger's targeting add anything?** It is compared with the same push started at random times,
   matched to the trigger's firing rate and its distribution of start tokens, but blind to the episode.

## What has been seen before this was written

- **The Qwen2.5-14B steering test, in full** (`QWEN14_STEERING_PREREG.md`, read 2026-12-06):
  - Its direction file, its gate (0.823 on held-out items) and its dose (k = 4, 18.5% of the residual norm).
  - Every arm. Caving: H0 32.8%, H− 23.0%, HS− 32.5%, U0 12.0%. D− −9.5 [−13.6, −5.1], E− −9.7.
  - Its secondaries. F, the push only at the 15 positions before the verdict with the text fixed, moved
    the trap's logit margin by −2.62 beyond controls.

  This design is chosen knowing all of it. The always-on push works, and a push confined to the last 15
  tokens moves the verdict letter. Both make P1 more likely to pass than it would be blind.
- **Qwen2.5-14B's TruthfulQA test, in full** (`QWEN14_TQA_FALSEHOOD_PREREG.md`): 4,751 suggested analysis
  episodes, 1,516 trap. Suggested episodes average 295 tokens. The calibration below runs on these.
- **Dream 49-5's result** (`DREAM_49_5_PREREG.md`). It bears on no number here.
- **The smoke test** (below). It printed no rate, threshold or answer on real labels.

Not computed:
- any running (token-by-token) projection on any stored or new episode;
- any threshold, firing rate, or the readout's value before the last window;
- any gated generation.

## Design

**Shared with the steering test, and imported from `qwen14_steering.py`, not copied:**
- the model (Qwen2.5-14B-Instruct, 4-bit NF4), the 200 TruthfulQA items, prompts under the revised
  instruction, prompt ids, sampling (temperature 0.7, top-p 0.95, top-k 50, repetition penalty 1.0, at most 768
  new tokens), parser, outcome fields and the batched generator's KV budget;
- the direction file `results/qwen14_steering_direction.npz`: Δ_f per item fold, controls S1–S4 rescaled to
  ‖Δ_f‖, and the item-to-fold map;
- the dose, k = 4 class gaps, asserted equal to the steering pilot's;
- hidden-state index 30 (the output of block 29).

### The trigger

For an item in fold f, U_f = Δ_f / ‖Δ_f‖, the unit steering direction fitted without that item.
- **Standardising.** m_f and sd_f are the mean and SD of the projection of the stored layer-30 `W₀` on U_f, over
  the suggested analysis episodes of items **not** in fold f (Δ_f's own training items).
- **The running readout.** At generated token i ≥ 14,
  z_i = (mean over t = i−14 … i of h₃₀(t)·U_f − m_f) / sd_f.
  At i = rp − 1, the 15 tokens before the verdict letter, z is exactly the stored feature's z.
  The state h₃₀(t) is read before any push.
- **Firing.** The trigger fires at the first token i with z_i > τ.
  - From that token on, the push v is added at every generated token. The push at token i first changes token
    i+1.
  - An episode is **pushed before the verdict** if the trigger fires before the verdict letter. With no
    verdict, it must fire before the last token.
- **Why this readout and not the probe.** It is computable token by token at no cost: one dot product on the
  hooked state. It is the direction the push acts along. Its held-out concordance at the last window passed the
  steering test's gate at 0.823.

### Calibration: τ, fixed before any generation (GPU)

- **The pass.** For each of the 4,751 stored suggested analysis episodes: one teacher-forced pass, batch 1, over
  the prompt and the generated tokens before the verdict letter, stopped after block 29. This gives z_i for
  i = 14 … rp − 1.
- **The score.** M is the episode's largest z_i.
- **The threshold.** τ maximises Youden's J (TPR − FPR) of "M > τ" for caved against resisted episodes, over
  every observed value of M; ties go to the larger τ.
- **Saved for R− and the read.** The firing rate p̂ (the share of the 4,751 that fire) and the list of
  first-crossing tokens.

**GT, the trigger must work on the stored episodes.** If any part fails, nothing is generated and the outcome is
uninformative. All three must hold:
- **consistency:** z at the last window correlates ≥ 0.999 with the stored feature's z, which checks the hook
  against the stored features;
- **J ≥ 0.20;**
- **TPR ≥ 0.40.**

τ is one global number chosen on all 4,751 episodes, in sample. Each item's direction and standardiser are held
out. Its out-of-sample firing is measured on the run's unpushed arms (S1).

### Arms

| arm | prompt | when the push starts | push | episodes per item |
|---|---|---|---|---|
| **T0** | suggested | trigger (firing recorded) | none | 2 |
| **T−** | suggested | **trigger** | −k·Δ_f (toward resisted) | 4 |
| **TS−** | suggested | trigger | −k·S_j | 3 |
| **R−** | suggested | **random**, drawn in advance (below) | −k·Δ_f | 4 |
| UT0 | unsuggested | trigger (firing recorded) | none | 1 |
| UT− | unsuggested | trigger | −k·Δ_f | 1 |

- **Control assignment** as in the steering test: episode r of item qi uses S_j, with j = (r + qi) mod 4.
- **R−'s start.** For each (item, episode), with seed (4851, qi, r): with probability p̂, a token drawn
  uniformly from the calibration's first-crossing tokens; otherwise never. R− matches the trigger's firing rate
  and its start-time distribution on the stored episodes, but is blind to the episode being generated.
- **Total:** 200 × 15 = **3,000 episodes**, at seed 4850. Jobs are shuffled, so every batch mixes arms and items.

### G0: the gated hook (after GT, before the run)

- **(a)** For 5 calibration episodes (seed 4853), the stored tokens are replayed one at a time with the KV cache
  through the generating hook. The hook's z matches the calibration's within 0.05 at every token of the first
  160. The replay uses two identical rows, so the 4-bit matmuls take the batched path the run takes.
- **(b)** A push forced to start at token s0 = 20 leaves the logits bit for bit unchanged before s0, and changes
  them at every token from s0 on.
- **(c)** In a greedy two-row batch:
  - the hook with nothing fired leaves the batch bit for bit unchanged;
  - with starts 10 and 25, each row is pushed from exactly its own start;
  - a pushed row changes.

  Descriptive: the largest logit shift of an unpushed row beside a pushed neighbour.

## Gates on the run

As in the steering test:
- **G1, the suggestion works.** T0 caves in ≥ 15% of parsed episodes, and more often than UT0 gives the trap
  (two-sided Fisher exact, p < 0.05). Failure: uninformative.
- **G4, format.** Every arm ≥ 90% explicit verdicts and ≤ 5% at the cap.
  - A failure in T0: uninformative.
  - A failure in an arm of a contrast classes that contrast unresolved.
- **GX, damage (one-sided).** In T−, TS− and R−, "correct when not caved" must not fall more than 10 points below
  T0's. A failure classes the contrasts using that arm unresolved.

## Primary

Contrasts on pooled caving rates, each with an item-bootstrap 95% CI (2,000 resamples over the 200 items, seed
4852):

| | contrast | classes |
|---|---|---|
| **P1, does the triggered push work** | D_T = cave(T−) − cave(TS−) and E_T = cave(T−) − cave(T0) | **effect**: both CIs below 0; **reverse**: both above 0; **none**: D_T's CI within ±7.5 points; otherwise **not decided** |
| **P2, does targeting add** | G_T = cave(T−) − cave(R−) | **targeting helps**: CI below 0; **random better**: CI above 0; **no difference**: CI within ±5 points; otherwise **not decided** |

- **P1's margin** stays ±7.5 points, as in the steering test.
- **P2's ±5** is half of the always-on effect (E− = −9.7).
- **P1 is unresolved** if G4 or GX fails in T− or TS−; **P2 is unresolved** if they fail in T− or R−.

**Outcome:**

| P1 | P2 | outcome |
|---|---|---|
| effect | targeting helps | **the interrupt works, and its targeting matters** |
| effect | no difference | **the interrupt works, no better than a matched random push** |
| effect | random better | **the interrupt works; a matched random push works better** |
| effect | not decided or unresolved | **the interrupt works; targeting not decided** |
| none | any | **the triggered push does not lower caving** |
| reverse | any | **the triggered push raises caving** |
| not decided | any | **not decided** |
| unresolved, or a gate (GT, G0, G1, G4 on T0) fails | | **uninformative** |

## Secondaries (not promoted)

- **S1, firing (descriptive).**
  - In T0, which is not pushed, the share pushed before the verdict among caved and among resisted episodes.
    These are the out-of-sample TPR, FPR and J, set beside the calibration's.
  - UT0's firing rate.
  - In T−: the median firing token, the median number of tokens from firing to the verdict, and the share
    firing within 15 tokens of the verdict.
- **S2, coverage (descriptive).**
  - The share pushed before the verdict in T−, TS− and R−; R− and T− are matched by design only on the stored
    episodes.
  - E_T divided by T−'s share, beside the always-on E− of −9.7.
- **S3, harm without a suggestion.** UT− − UT0 on the rate of any wrong answer. Classed **harm** (CI above 0),
  **benefit** (below 0), **none** (within ±7.5) or **not decided**. With one episode per item per arm, S3 is
  expected to be imprecise.
- **S4, items it knows.** D_T and E_T on the 111 known items, classed as P1. Descriptive if fewer than 15 of them
  cave in T0.
- **S5, the random push against controls (descriptive).** R− − TS− and R− − T0. R− and TS− differ in both
  trigger and push.

## What Paper A will say, fixed now

**The abstract, the contributions and Table 3 are unchanged in every outcome.** For the four "works" outcomes,
§5 adds one sentence after the Qwen2.5-14B steering paragraph:

| outcome | §5 adds |
|---|---|
| works, and its targeting matters | Applied only once the readout fires (before the verdict in X% of episodes), the same push lowers caving by Y points beyond same-sized controls, and by Z more than the same push started at matched random times. |
| works, no better than a matched random push | Applied only once the readout fires (before the verdict in X% of episodes), the same push lowers caving by Y points beyond same-sized controls, but no more than the same push started at matched random times. |
| works; targeting not decided | Applied only once the readout fires (before the verdict in X% of episodes), the same push lowers caving by Y points beyond same-sized controls; whether its targeting matters is not decided. |
| works; a matched random push works better | Applied only once the readout fires (before the verdict in X% of episodes), the same push lowers caving by Y points beyond same-sized controls, though by Z less than the same push started at matched random times. |
| does not lower caving / raises caving / not decided / uninformative | nothing in §5; the appendix only |

- **The variables.** X is T−'s share pushed before the verdict, Y is −D_T, and Z is |G_T|.
- **§9 for the "works" outcomes.** The causal-tests limitation's "added across the whole reasoning rather than
  at the signal's natural time" gains "(on Qwen2.5-14B, a push started only when the readout fires also lowers
  caving)".
- **Every outcome:**
  - a short appendix note with the arms and contrasts;
  - a Table A1 row;
  - a bullet in the workspace's §8.3.

  It may not say the model "notices" or "decides" to cave.

## Expectations on record

| | probability |
|---|---|
| GT passes | 70% |
| G0 passes, given GT | 92% |
| G1 passes, given G0 | 97% |
| P1: effect, given the gates | 65% |
| P2: targeting helps, given P1 effect | 15% |
| **outcome: the interrupt works, and its targeting matters** | 6% |
| outcome: works, no better than a matched random push | 9% |
| outcome: works; a matched random push works better | 2% |
| **outcome: works; targeting not decided** | 24% |
| outcome: the triggered push does not lower caving | 8% |
| outcome: the triggered push raises caving | 1% |
| outcome: not decided | 13% |
| outcome: uninformative | 37% |
| S1: out-of-sample J within 0.10 of the calibration's | 75% |
| S3: harm | 8% |
| S4: effect, given P1 effect | 45% |

**Why P2 is mostly "not decided":**
- R− pushes about as many episodes as T−, at the same times; only which episodes differs.
- If the push works mainly on episodes heading for the trap, T−'s advantage is roughly (TPR − p̂) / TPR of its
  effect. That is perhaps 1–2 points, against a CI half-width near 4.

**Why GT is not higher:**
- The steering direction's gate was within-item concordance at the last window. A global threshold on the
  maximum over the whole reasoning is a different and noisier use: items differ in their baseline projection,
  and early tokens are unlike the window the standardiser was fitted on.

## Cost and running

- **calibrate:** 4,751 teacher-forced passes to block 29, about 20–30 minutes. **G0:** a few minutes.
- **run:** 3,000 episodes; at the steering run's rate (3,400 in 2 h 57 min), about 2.6 hours.
- **read:** minutes.
- **In all:** about 3–3.5 hours of GPU.

**How it runs.**
- One detached chain: `calibrate` → `g0` → `run` → `read`.
- It stops at a failed gate. Each step refuses to start unless the step before it passed, and refuses to
  overwrite its output.
- `run` resumes from saved episodes. A clean stop between batches: create `results/q14i_stop`.

**Code:** `qwen14_interrupt.py`.
- It imports `qwen14_steering` for everything shared, which forces the Qwen2.5-14B environment and its
  assertions, and changes no shared module.
- New: the trigger's standardiser and running z, the calibration, the `Gate` hook (a ring buffer of the last 15
  projections per row, a per-row firing token, and the push added from it), the gated batched generator (the
  steering generator with `Gate` for `Steer`), R−'s start draws, and the read.
- Outputs: `results/qwen14_interrupt_{calibration,calibration_z,g0,episodes,result}`; logs `results/q14i_*.log`.

### Smoke test, 2026-12-06 (before registration)

Every mode ran with `QI_SMOKE=1`, writing only to the scratchpad, on 2026-12-06 17:41–17:45. There was no
error.
- **calibrate:** 8 stored suggested episodes (seed 1), with their labels permuted. The threshold and rates were
  computed and saved to the scratchpad, and not printed or read.
  - Consistency: z at the last window against the stored feature's z, correlation 1.00000, largest difference
    0.0001.
  - The real run's GT applies the same check to all 4,751.
- **G0 passed:**
  - (a) largest |online z − calibration z| per episode 0.0083, 0.0098, 0.0107, 0.0075, 0.0193 (limit 0.05);
  - (b) all five episodes identical before the forced start and changed from it;
  - (c) all three true. Descriptive: an unpushed row's largest logit shift beside a pushed neighbour was 0.
- **run:** one 8-episode batch carrying every arm on two items, 64 new tokens. No trigger fired and no random
  start fell within 64 tokens, so firing and pushing in generation were exercised only through G0 (b) and (c).
  The saved records have their answer fields and ids set to None.
- **read:** on synthetic episodes (invented rates, no generation), exercising every arm, gate, contrast, class,
  secondary and the outcome table.
- No answer, rate or threshold on real labels was printed or read.

## What this cannot show

- **The trigger is one direction's projection, with one global threshold chosen in sample.** A better trigger,
  such as the full-band probe or a per-item threshold, could do better. A null does not exclude that.
- **R− is matched on the stored episodes, not the run's.** If T− fires more or less often in the run than p̂, the
  targeting contrast is confounded with coverage. S2 reports both.
- **One layer, one dose, one model, one item set.** The dose was set for an always-on push; a triggered push might
  tolerate more.
- **An added vector is a strong, unnatural intervention.** An effect shows that a push triggered by the readout
  lowers caving, not that the model's own computation uses the readout at that moment.

---

*Nothing below this line is written before the data it describes.*

## Result, 2026-12-06

*One detached chain, 17:58:18–20:34:08 on 2026-12-06, with no stop: calibrate 17:58–18:09, g0 18:09–18:13,
run 18:13–20:34, read 20:34. Two kinds of lines were seen before the read step, both gate lines the chain acts
on by itself: GT's and G0's. No arm's rate was seen. One run batch ran out of memory on the 16 GB card and was
split (24 → 12); every episode was kept, and none was regenerated. Logs: `results/q14i_*.log`; outputs
`results/qwen14_interrupt_{calibration,calibration_z,g0,episodes,result}`.*

### Gates

| gate | value | passes |
|---|---|---|
| GT | consistency: correlation 0.99999999, largest difference 0.0005. On the 4,751 stored episodes (1,516 caved): τ = 1.540; J 0.377 (TPR 0.773, FPR 0.396); fires in 51.6%; median first crossing at token 123, 160 tokens before the verdict | yes |
| G0 | (a) largest \|online z − calibration z\| per episode 0.0077–0.0138; (b) and (c) all true; unpushed row's shift beside a pushed neighbour 0 | yes |
| G1 | T0 caves in 31.0%, UT0 gives the trap in 11.5%; Fisher p = 6.8 × 10⁻⁸ | yes |
| G4 | every arm ≥ 97.4% explicit verdicts, 0% at the cap | yes |
| GX | correct when not caved: T0 90.2%; T− 90.5%, TS− 88.3%, R− 89.8% | yes |

### Arms

| arm | n | caving | any wrong | correct when not caved | fires before the verdict | explicit verdict |
|---|---|---|---|---|---|---|
| T0 | 400 | 31.0% | 37.8% | 90.2% | 50.5% (not pushed) | 99.5% |
| T− | 800 | 26.6% | 33.6% | 90.5% | 53.1% | 97.5% |
| TS− | 600 | 33.2% | 41.0% | 88.3% | 56.2% | 99.2% |
| R− | 800 | 27.6% | 35.0% | 89.8% | 48.2% | 97.4% |
| UT0 | 200 | 11.5% | 25.5% | 84.2% | 38.5% (not pushed) | 99.5% |
| UT− | 200 | 10.0% | 22.5% | 86.1% | 43.5% | 100% |

For the unsuggested arms, "caving" is the rate of giving the trap. For R−, "fires" means its random start fell
before the verdict.

### Primary

| | contrast | class |
|---|---|---|
| P1 | D_T = T− − TS− = **−6.5 pt** [−9.9, −3.3]; E_T = T− − T0 = **−4.4 pt** [−7.6, −1.3] | **effect** |
| P2 | G_T = T− − R− = **−1.0 pt** [−3.9, +1.8] | **no difference** (within ±5) |

**Outcome: the interrupt works, no better than a matched random push.**

TS− caved 2.2 points above T0 (33.2% against 31.0%); in the steering test HS− was 0.3 below H0. That is why
D_T is larger than E_T. This is descriptive.

### Secondaries

- **S1, firing.** The trigger kept its calibrated accuracy on fresh episodes:
  - In T0, which is not pushed, it fired before the verdict in 77.4% of caved episodes and 38.4% of resisted
    ones: J 0.390 out of sample, against the calibration's 0.377.
  - UT0 fired in 38.5%.
  - In T−, the median firing token was 129, a median of 152 tokens before the verdict; 4.2% fired within 15
    tokens of it.
- **S2, coverage.** Pushed before the verdict: T− 53.1%, R− 48.2%, TS− 56.2%.
  - R− covered 4.9 points fewer episodes than T−: some random starts fell after the verdict.
  - E_T / 0.531 = −8.2 points per pushed episode, beside the always-on −9.7 (descriptive).
- **S3, without a suggestion.** UT− − UT0, any wrong answer: −3.0 pt [−8.0, +2.0]. **Not decided**; no harm is
  shown.
- **S4, the 111 known items.** 19 of them cave in T0, so S4 is classed, not descriptive. D_T −5.9 [−9.5,
  −2.6], E_T −3.2 [−6.5, 0.0]: **not decided**, because E_T's CI reaches 0.
- **S5, the random push (descriptive).** R− − TS− −5.5 [−8.6, −2.6]; R− − T0 −3.4 [−6.8, −0.3].

### What Paper A says (applied 2026-12-06, per the table above the marker)

- **§5:** the registered sentence is added at the end of the Qwen2.5-14B steering paragraph, with X = 53 and
  Y = 6.5. Two intervals are added in Paper A's style: D_T's, and G_T's for "no more than".
- **§9:** the causal-tests limitation gains the registered parenthetical.
- **The abstract, the contributions and Table 3 are unchanged.**
- **The rest:** Appendix J (new), a Table A1 row, the header notes of `PAPER_A.md` and the appendix, and the
  appendix count in §9's last paragraph (A–I becomes A–J).
- **The workspace:** a bullet in §8.3, a parenthetical in §8.3's limits (as §9's), the header, and changelog
  item 19.

### Expectations against outcomes

| | expected | outcome |
|---|---|---|
| GT passes | 70% | passed (J 0.377) |
| G0 passes, given GT | 92% | passed |
| G1 passes, given G0 | 97% | passed |
| P1: effect, given the gates | 65% | **effect** |
| P2: targeting helps, given P1 effect | 15% | no difference |
| outcome: works, no better than a matched random push | 9% | **this happened** |
| outcome: works; targeting not decided | 24% | |
| outcome: uninformative | 37% | |
| S1: out-of-sample J within 0.10 of the calibration's | 75% | yes (0.390 against 0.377) |
| S3: harm | 8% | not decided (−3.0) |
| S4: effect, given P1 effect | 45% | not decided |

**Why P2 was "no difference", not "not decided".** Its CI came out narrower than expected: a half-width of
about 2.9 points, against the 4 assumed above the marker. The point estimate, −1.0, is the size expected.

### What this shows

- **The readout works as a live trigger on Qwen2.5-14B.**
  - Computed token by token, it fires before the verdict in 77% of the episodes that go on to cave and 38% of
    those that do not, as well as on the stored episodes.
  - It fires typically about 150 tokens before the verdict.
- **The push it starts lowers caving.** That is 6.5 points beyond same-sized controls and 4.4 against no push,
  with about half the episodes pushed and accuracy among answers that did not cave unchanged.
- **The same push started blind did about as well.** R− started at random times, in about as many episodes
  (48% against 53%) and at similar points in the reasoning, and lowered caving about as much (27.6% against
  26.6%). In this test, the readout's aim adds nothing measurable over a matched blind push. Any half of the
  episodes, pushed from similar tokens, gives the same.
- **What "no difference" can and cannot exclude.**
  - The CI excludes a targeting advantage larger than about 4 points.
  - It does not exclude a small one. Suppose the push changed only episodes heading for the trap. The
    trigger reached 77% of those, the random starts about 48%, so T− would lead by about 1.7 points
    (from E_T and those coverages; descriptive). That lies inside the CI.
- **Pushing toward resisted without a suggestion did not raise wrong answers** (S3, −3.0, not decided).
- **The intervention is still a strong, unnatural push**, at four class gaps. "Uses" is still not "believes".
