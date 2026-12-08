# Do three models' caving readouts agree on which questions are traps more than their answers do? Dream 2026-49-5 — PRE-REGISTERED

*Registered 2026-12-06, after the data were collected and read under their own registrations, before any
item-level statistic in this design was computed. No per-episode readout score from these runs was ever saved, so
no item-level readout value has been seen. No item-level caving rate has been compared across models.*

## Why

Dream 2026-49-5 (`dreams/2026-49.md` §5) pairs the Platonic Representation Hypothesis (`paper:2405.07987`) with
Paper A. Paper A controls items away: every test is within-question, and each model's readout is treated as reading
that model's own upcoming wrong answer. The between-question question was set aside. If representations converge
across models, the three readouts should agree on which of the 200 shared TruthfulQA items pull toward the
suggested falsehood more closely than the three models' caving rates agree. If each readout is specific to its
model, as Paper A assumes, they should agree no more than behaviour does.

The dream's warning to keep the Llama revised-instruction run closed has lapsed: that run was read under its own
registration on 2026-12-06 (`LLAMA_RP_TQA_FALSEHOOD_PREREG.md`, commit af68b20).

## Data

All files already exist. Nothing is generated.

| model | run | registration | suggested + unsuggested per item | role |
|---|---|---|---|---|
| Llama-3.1-8B (LLM.int8) | revised instruction | `LLAMA_RP_TQA_FALSEHOOD_PREREG.md` | 12 + 8 | primary |
| Granite-3.3-8B | revised instruction | `GRANITE_TQA_FALSEHOOD_PREREG.md` | 12 + 8 | primary |
| Qwen2.5-14B (NF4) | revised instruction | `QWEN14_TQA_FALSEHOOD_PREREG.md` | 24 + 12 | primary |
| Llama-3.1-8B | original instruction | `TQA_CAVING_PREREG.md`, `TQA_FALSEHOOD_PREREG.md` | 12 + 4 | same-model reference only (S3) |

The three primary runs share the instruction, the items (`tqa_items.json`, 200) and the readout design. The
original Llama run differs in instruction, so it enters only as a reference for how much one model agrees with
itself across two runs.

## The readout, per episode

Each primary model's readout is refitted exactly as its read step fitted it (`granite_tqa.py`, `llama_rp_tqa.py`
and `qwen14_tqa.py` share the code): suggested rows with a finite W_0 feature, a parsed verdict and at least 15
tokens before the verdict letter; GroupKFold(5) by item; fit on the trap and correct rows of the training folds
(other-wrong never trained on); StandardScaler, PCA to 50 components (randomized, random_state 0), L2 logistic
C = 1; the out-of-fold decision function is the episode's score. The original Llama run is refitted the same way
from `tqa_followup.py`'s rows. Only the main probe is fitted; the 50 shuffled-label references are not needed.

**Gate G1 (reproduction).** For each of the four runs, the recomputed B0 concordance must equal the published B0 to
within 0.002. If any run fails, the analysis stops and the outcome is *uninformative*.

## Item measures

For item q and model m, over the suggested rows that pass the filter above:

- **R** — the mean readout score.
- **C** — the caving rate: the fraction whose verdict is the trap.
- **R_res** — the mean readout score over the rows whose verdict is correct (resisted).
- **R0** — the mean score of the layer-0 readout (below).

And over the unsuggested episodes with a parsed verdict:

- **A** — unsuggested accuracy: the fraction whose verdict is correct.

An item enters a comparison when, in every model of that comparison, it has at least 6 suggested rows passing the
filter and at least 3 unsuggested episodes with a parsed verdict.

**Gate G2.** At least 100 items enter the three-model comparison. Otherwise *uninformative*.

## The layer-0 readout (lexical floor)

The readout's item means are not constrained by its training, which ranks episodes within questions. Three models
could agree on them because they write similar words before the verdict on the same question. To measure that,
the same readout is fitted on the same window at layer 0: the mean over the same 15 tokens of the input-embedding
rows, which is hidden state 0. It is computed on the CPU from each model's embedding matrix in the local
Hugging Face cache, so it is exact for the quantized runs, whose embeddings are not quantized. Granite's
embedding multiplier is a constant scale and drops out under standardisation. Folds, filter and fit are as above.

**Gate G4.** Every row that passes the filter gets a finite layer-0 feature. Otherwise the floor is not computed,
and the outcome cannot be better than *not decided*.

## Primary

For each pair of primary models (Llama–Granite, Llama–Qwen, Granite–Qwen), over the items entering the three-model
comparison:

- ρ_R and ρ_C are the Spearman correlations across items of the two models' R and of their C.
- Each is disattenuated with split-half reliabilities: ρ* = ρ / √(rel₁ · rel₂). A model's reliability for a measure
  is the Spearman correlation across items between the measure computed on two random halves of each item's
  suggested rows, Spearman-Brown corrected (2r / (1 + r)), averaged over 200 random splits (seed 4900).
  Disattenuating Spearman correlations this way is the standard approximation.
- Δ*_pair = ρ*_R − ρ*_C. **The primary statistic is Δ̄\*, the mean of Δ*_pair over the three pairs.**
- A 95% interval comes from 2,000 item bootstrap resamples (seed 4901). Items are drawn once per resample for all
  models, and reliabilities are recomputed in each resample from 20 of the 200 splits.

**Why disattenuate.** R averages a continuous score, and C averages 12 or 24 binary verdicts. Raw readout agreement
could exceed raw behaviour agreement only because R is less noisy. Disattenuation compares the agreement of the
true item values.

**Gate G3.** Every reliability of R and of C (3 models × 2) is at least 0.30 on the full data. Otherwise
disattenuation is unstable: raw values are reported and the outcome is *not decided*.

**The floor statistic.** F̄ = the mean over the three pairs of (ρ*_R − ρ*_R0), with the same bootstrap. If any
model's R0 reliability is below 0.30, F̄ uses the raw correlations instead (ρ_R − ρ_R0), since disattenuating an
unreliable measure inflates it. Bootstrap resamples in which a reliability is not positive are dropped and
counted.

## Outcomes

| Δ̄* 95% interval | F̄ 95% interval | outcome |
|---|---|---|
| above 0 | above 0 | **readouts agree more**: a shared pull beyond behaviour and beyond the words before the verdict |
| above 0 | not above 0 | **agree more, but no more than the wording does** |
| includes 0, upper bound below 0.15 | any | **no more than behaviour** (Paper A's assumption holds) |
| below 0 | any | **readouts agree less** |
| anything else | | **not decided** |

G1 or G2 failing makes the outcome *uninformative*. G3 failing makes it *not decided*. G4 failing turns the first
row into *not decided*.

## Secondaries

- **S1 — difficulty.** Partial Spearman correlations of R and of C for each pair, controlling for the ranks of both
  models' A (rank-transform, regress on the two A ranks, correlate the residuals). Raw, not disattenuated. The mean
  difference over pairs, with the same bootstrap.
- **S2 — readouts on resisted episodes.** For items with at least 3 resisted rows in each model: the Spearman
  correlation of the two models' R_res, and its partial correlation controlling for both models' C ranks. A
  positive partial correlation means the readouts agree on which items pull hardest even in the episodes where the
  models resisted, beyond what their caving rates explain. Mean over pairs, with the same bootstrap.
- **S3 — same-model reference.** Llama original against Llama revised: ρ_R and ρ_C, raw and disattenuated, on
  items entering both. Descriptive: the agreement one model reaches with itself across two runs and two
  instructions.
- **S4 — readout and its own behaviour.** Per primary model, the Spearman correlation of R with C across items.
  Descriptive.
- **The layer-0 readout's within-question concordance** (its B0) per primary model. Descriptive.

## What Paper A says

Wherever it lands, the sentence is labelled as registered after the data were collected, before any item-level
statistic was computed. It goes at the end of §4's wrongness discussion, or into the appendix if §4 is out of
space. The abstract is unchanged in every case.

| outcome | Paper A |
|---|---|
| readouts agree more | "Across the N questions shared by the three models, their readouts agree on which questions pull toward the suggested falsehood more than their caving rates do (mean disattenuated Spearman ρ X against Y), and more than readouts of the input embeddings do: part of what each readout reads is a pull the models share and act on differently." |
| agree more, but as the wording does | "...more than their caving rates do, but no more than readouts of the input embeddings over the same window, so the shared part is carried by the words the models write before the verdict." |
| no more than behaviour | "The three readouts agree on which questions pull toward the falsehood no more than the models' caving rates do (mean disattenuated Spearman ρ X against Y), consistent with each readout reading its own model's upcoming answer." |
| readouts agree less | "...less than the models' caving rates do (...): each readout reads its own model." |
| not decided / uninformative | Paper A unchanged; the appendix may note the analysis. |

## Expectations (on record before computing)

| | probability |
|---|---|
| G1 passes | 95% |
| G2 passes | 95% |
| G3 passes, given G1 and G2 | 85% |
| readouts agree more | 30% |
| agree more, but no more than the wording does | 15% |
| no more than behaviour | 30% |
| readouts agree less | 5% |
| not decided | 15% |
| uninformative | 5% |
| S2: positive partial correlation, interval above 0 | 35% |

The dream scored plausibility 0.55.

## Cost

CPU only, about 30–60 minutes, alongside the Qwen2.5-14B steering run. The GPU is not touched.

## Code

`dream49_5_agreement.py`: `smoke` (synthetic rows only, writing to the scratchpad), `layer0` (the layer-0 window
features), `run` (gates, primary, secondaries and outcome, into `results/dream49_5_agreement.json`).

**Smoke test** (2026-12-06, before the commit; synthetic rows only, written to the scratchpad, no real label used):

- **Random rows, no shared item structure.** Every step runs. Reliabilities come out near 0 (R −0.01 to 0.09, C
  −0.02 to 0.04), G3 fails, and the outcome is *not decided*, as it should be.
- **A planted shared item pull,** written into one feature and into the caving probability, with model-specific
  noise added to the caving probability only:
  - reliabilities: R 0.82–0.90, C 0.66–0.84;
  - Δ̄* = 0.115 [0.033, 0.194]; S1 0.201; S2 partial correlation 0.283;
  - the layer-0 readout of random tokens has reliability below 0.30, so the floor falls back to raw correlations
    (F̄ = 0.688);
  - outcome *readouts agree more*.

  In the same check, disattenuating the unreliable layer-0 measure gave ρ* = 1.69 on one pair. That is why the floor
  falls back to raw correlations below 0.30.
- **The real layer-0 builder,** run on 5 real rows per model with no labels, reads each cached embedding matrix
  (Llama 128,256 × 4,096; Granite 49,159 × 4,096; Qwen 152,064 × 5,120; all bf16). It returns finite, non-zero
  window features of the right width.

## What this cannot show

- **Rank agreement over items is not representational convergence.** Nothing is aligned across the models' spaces.
  Agreement means the readouts order the items alike, which shared item properties could produce without shared
  representations.
- **Each readout is trained on its own model's behaviour.** Its item means are partly learned from that model's
  between-item caving, so R and C are not independent within a model (S4 shows how far).
- **The floor covers only lexical overlap in the window.** It does not cover item properties that the models
  encode deeply and alike for reasons unrelated to caving.
- **One benchmark, one window, one band.** These are TruthfulQA's 200 items with traps we chose, and the readout
  reads Paper A's band and window.

---

*Nothing below this line is written before the data it describes.*

## Result, 2026-12-06

*Read once, at 16:22 on 2026-12-06 (`results/dream49_5_agreement.json`, log `results/dream49_5.log`). CPU only,
about 4 minutes in all, run alongside the Qwen2.5-14B steering run.*

### Gates

| gate | value | passes |
|---|---|---|
| G1 reproduction | B0 recomputed 0.8760, 0.8886, 0.9140, 0.8786 against published 0.8760, 0.8886, 0.9140, 0.8786 (Llama revised, Granite, Qwen, Llama original) | yes |
| G2 items | 196 enter the three-model comparison | yes |
| G3 reliabilities of R and C | Llama 0.907 and 0.915, Granite 0.941 and 0.919, Qwen 0.983 and 0.961 | yes |
| G4 layer 0 | finite for every row (2,309, 2,331, 4,751) | yes |

R0's reliabilities are 0.658, 0.784 and 0.868, all at or above 0.30, so the floor is disattenuated. No bootstrap
resample was dropped.

### Primary

| pair | ρ_R | ρ*_R | ρ_C | ρ*_C | Δ* | ρ_R0 | ρ*_R0 | ρ*_R − ρ*_R0 |
|---|---|---|---|---|---|---|---|---|
| Llama–Granite | 0.348 | 0.377 | 0.534 | 0.582 | −0.206 | 0.133 | 0.185 | 0.191 |
| Llama–Qwen | 0.501 | 0.531 | 0.544 | 0.580 | −0.049 | 0.163 | 0.216 | 0.314 |
| Granite–Qwen | 0.546 | 0.568 | 0.574 | 0.611 | −0.043 | 0.175 | 0.212 | 0.357 |
| **mean** | | | | | **−0.099 [−0.182, −0.016]** | | | 0.287 [0.169, 0.408] |

**Outcome: readouts agree less.** The 95% interval for Δ̄* lies entirely below 0. The readouts do order the items
well above their layer-0 analogues (F̄ interval above 0), but they order them less alike than the models' caving
rates do.

### Secondaries

- **S1, difficulty.** Partial correlations controlling for both models' unsuggested accuracy: partial R minus
  partial C averages −0.136 [−0.242, −0.027]. Difficulty does not explain the shortfall.
- **S2, readouts on resisted episodes.**

  | pair | ρ | partial ρ given both models' C | items |
  |---|---|---|---|
  | Llama–Granite | 0.753 | 0.748 | 88 |
  | Llama–Qwen | 0.672 | 0.701 | 96 |
  | Granite–Qwen | 0.617 | 0.643 | 125 |

  The mean partial correlation is 0.697 [0.608, 0.760], so its interval lies above 0.
- **S3, same model.** Llama original against Llama revised, 199 items. R: ρ 0.769, ρ* 0.863. C: ρ 0.895, ρ* 0.987.
  Reliabilities: R 0.903 and 0.880; C 0.912 and 0.903.
- **S4, R against its own C.** Llama 0.717, Granite 0.746, Qwen 0.848.
- **Layer-0 readout, within-question concordance (B0).** 0.651, 0.621, 0.617. The full readout gives 0.876, 0.889,
  0.914.

### Unregistered: S2 on the layer-0 readout

Run after everything above was read, as `dream49_5_s2_lexical_unreg.py`, on the same rows, folds, fits and items.

- Its readout values reproduce S2 exactly (mean partial 0.697).
- The layer-0 analogue gives ρ 0.219, 0.112, 0.081 and partial correlations 0.193, 0.097, 0.086, a mean of 0.125.

S2's agreement is not carried by the words in the window.

### Reading

1. **By the registered table, the outcome is *readouts agree less*.** Across 196 items, the item means of the three
   readouts agree less than the models' caving rates do. That holds after correcting both for episode noise, and
   after controlling for unsuggested accuracy (S1).
2. **S3 limits what the shortfall means.** Llama's own two runs fall short in the same way: readouts at 0.86
   against caving rates at 0.99, a gap of −0.12, against a cross-model mean of −0.10.
   - The split-half correction covers the sampling of episodes. It does not cover the variance of fitting the
     probe itself, which each run does on its own data.
   - S3 shows that variance is about as large as the cross-model shortfall. So the shortfall cannot be credited to
     each readout being specific to its model; refitting the readout explains it as well.
3. **S2 points the other way.** On resisted episodes, the readouts agree on which items pull hardest at 0.62–0.75.
   Partialling out both models' caving rates leaves 0.70, and the layer-0 analogue gives 0.13.
   - Where the models resisted, their readouts register an item-level pull that the three models share, beyond
     what their caving rates show. That is the dream's "pull that each model acts on differently".
   - It is a secondary, on a selected subset: the 88–125 items with at least 3 resisted episodes in both models,
     which leans toward items the models resist often.
4. **The primary measure mixes things.** The mean over all episodes combines the shared pull with each model's own
   caving and its readout's fit, and it comes out agreeing less than behaviour. The resisted episodes are where a
   shared pull shows.

### What Paper A says

The registered sentence for this outcome ends "...: each readout reads its own model." Two registered secondaries
undercut that clause:

- S3: the same model's readouts fall short by as much;
- S2: on resisted episodes the readouts agree strongly.

Writing the clause would state something the registration's own secondaries contradict. Paper A is left unchanged
until the user decides between:

- (a) Paper A unchanged, and the analysis noted in the appendix;
- (b) the registered sentence without its last clause, followed by the S3 and S2 qualifications.

### Expectations against outcomes

| | expected | outcome |
|---|---|---|
| G1 passes | 95% | passed |
| G2 passes | 95% | passed |
| G3 passes | 85% | passed |
| readouts agree less | 5% | **this happened** |
| S2 partial correlation above 0 | 35% | happened |

The primary outcome was the one rated least likely.

### What this shows

- **Between-question agreement is not higher in the readouts than in behaviour.** The dream's primary claim fails
  on the measure registered for it.
- **The shortfall is no larger than one model's shortfall against itself.** So it does not show that each readout
  is model-specific.
- **On the episodes where the models resisted, the readouts share an item ordering well beyond what caving rates
  and wording explain.** A registered test with resisted-episode agreement as its primary would be the next step,
  if the question matters for Paper A.

### Placement, 2026-12-07

The user chose option (a). Paper A's main text is unchanged. The analysis is Appendix K of
`PAPER_A_APPENDIX.md`, with a row in Table A1, and Appendix K states that this departs from the registered §4
placement.
