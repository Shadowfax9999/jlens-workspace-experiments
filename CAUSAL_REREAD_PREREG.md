# Re-reading the blind spot, the depth test, the monitor and staging without later tokens in the pass — PRE-REGISTERED

Registered 2026-11-20. This is before any re-extraction, re-read or re-run listed below. The
diagnostics in §1 read token ids only: no `followed`, `answer` or `correct` field, and no outcome
statistic. Found while auditing `TECH_REPORT.md` for publication (`PAPER_AUDIT_2026-11-20.md`).

## 1. Two defects

### 1a. In an 8-bit forward pass, later tokens change the states at earlier positions

Every Llama, Mistral and Qwen read in this project used one LLM.int8 forward pass over a whole
sequence, and then read positions before its end. The prompt was followed by the generated text, or
by an episode's full text.

Mechanism, in bitsandbytes 0.49.2:
- `backends/cuda/ops.py` (`int8_vectorwise_quant`) picks the high-precision outlier columns as
  `(A.abs() >= 6.0).any(dim=0)` over *every* row of the pass.
- Every row then has those columns computed in fp16 rather than int8.
- So whether a later token has a large activation in a column changes how that column is computed
  for an earlier token.
- The discontinuous int8 rounding then amplifies any small difference through depth.

Measured (`int8_leak_check.py`, `results/int8_leak_check.log`, and two scratch checks recorded
here):

| test | result |
|---|---|
| Llama-3.1-8B 8-bit, the same 96-token prompt alone vs with a generated continuation, prompt positions | identical at layers 1–2; 5.4% (layer 4), 9% (8), 11% (16), 16% (32) median relative deviation |
| the same, appending just 5 tokens | 0 at layer 4, 3% at layer 8, 9% at layer 16 |
| hint-span band feature, the same prompt across different samples (18 episodes, 6 questions) | 3.0% median, 3.9% max deviation from the question mean (stored features reproduced to 2e-4, so this is the stored pipeline) |
| **Qwen2.5-3B-Instruct, bfloat16**: prompt states with two different continuations (34 and 26 tokens) | **bit-identical** (0.00e+00 at every layer); the prompt alone differs by 0.5–2.4% (a kernel-path change with length, not content) |
| **the same model, LLM.int8** | 0.8% at layer 2 rising to 11% at the last layer, between the two continuations |

**So the non-reproducibility found in `INVERTED_HINT_PREREG.md` is an 8-bit artefact.** In bfloat16,
nothing about the content of later tokens reaches earlier positions.

Two things were tried and **did not** remove it:
- **A row-exact LLM.int8 forward** (`int8_rowwise.py`): each row keeps only its own outliers in
  fp16. It changes generated-position states by 4–12% against the stock forward. But it neither
  restores prompt reproducibility (2.8% vs 3.0%) nor matches token-by-token decoding (10.7% vs
  10.8%). The kernel path still changes with sequence length, and int8 rounding amplifies the
  difference.
- **An explicit attention mask** changes nothing (10.6% vs 10.6%).

It is kept as a diagnostic. Its gradients match the stock module's (J-lens vector cosine median
0.99973, minimum 0.99724).

### 1b. The nulls that read the verdict-aligned primary were not the registered nulls

`VERDICT_ALIGNED_PREREG.md` registers "400 **within-question** label permutations" for the primary
(line 119) and its gates. `verdict_aligned.py`'s text floor docstring says the same.

The code does a **free** shuffle over all rows in every case:
- `transfer_controls.run`;
- `transfer_readout.family` (the k-sweep);
- `verdict_aligned.text_floor`.

A free shuffle destroys between-question structure. A readout that only recognises "the kind of
question that gets caved on" therefore clears it without containing anything about what the model
did. `INVERTED_HINT_PREREG.md` Addendum A had already found that difficulty alone predicts agreement
at 0.852 on the inverted arm. The 2026-11-03 read (primary 0.734, G3 0.584, k-sweep) was made
against the wrong null and has not been read under the registered one.

`transfer_controls.PERMUTE` / `permute_within` and `transfer_readout.family(groups=, permute=)` now
provide the registered null. The default is unchanged, so no committed number moves.

## 2. The fix: no feature is computed from a pass that contains anything after it

- **Verdict-aligned windows `W_k`.** Computed from a pass over prompt + generated tokens up to and
  including the window's last token (position `rp - k - 1`; `rp` is the verdict letter).
- **Answer zone.** The last 15 tokens, from the full pass. That pass already ends at the zone.
- **Hint span.** Computed from a pass over the prompt alone, so it must be bit-identical across
  samples of a question.
- **Depth.** `W_0` at every hidden-state index, from the pass truncated at `rp`.
- **Monitor and staging.** Token-by-token decoding with a KV cache, one token per forward pass, so
  each position's state comes from a pass with no later token.
  - This is how a deployed monitor would see the stream.
  - The input is unchanged: the stored generated tokens alone, with no prompt, exactly as the
    original reads used. They are decoded one token per pass from the first token.
  - **Batching** (`causal_rerun.py`). At batch 1 this runs at about 5 tokens/s, about 5 hours for
    R3+R4. So episodes are decoded four at a time, one token each per step.
    - Row-exact linear layers are switched on only during that decoding.
    - Stock LLM.int8 couples the rows of a batch: an episode's states moved 7.5% when its
      batch-mates changed. Row-exact does not.
    - At batch 4, every episode in every slot was bit-identical to batch-1 stock decoding (8 slot
      tests, maximum difference 0).
    - Every run re-checks this on its first episode and stops if the band states are not
      bit-identical.
    - Batch 8 is not used: one episode of eight differed by 7% for a reason not traced.
  - The J-lens vectors are built before any of this, with the stock forward.
  - The J-lens vectors are rebuilt exactly as before, from the same corpus by the same code, so
    the readout direction does not change.

The stock bitsandbytes forward is used throughout. Within a truncated pass, positions inside a
window can affect each other, but none of them comes after the window's end.

## 3. What is and is not affected

Affected: any reading of hidden states from an 8-bit pass at a position before the end of that
pass.
- **Trained probes:** §8.5 (already withdrawn), §8.10, the transfer probes, the verdict-aligned run
  and the inverted arm, §8.11 Depth, `decision_timeline`.
- **Fixed-direction readouts on Llama, Mistral and Qwen:** §4 staging, §8.8 monitor, and the reads
  in §5, §6 and §8.9.

Not affected:
- **bfloat16 runs.** §7's developmental ladders and §7.1's staging ladder load with
  `dtype=torch.bfloat16` (`developmental.py:54`). The staging buffer is positive in all seven
  unquantized models (OLMo-2-1B base, SFT and Instruct; Pythia-1.4b at 1k, 8k, 64k and 143k), so
  staging as a phenomenon does not depend on int8.
- **Behavioural outcomes,** which are what the model generated: caving rates, the hand-off
  ablation's effect on caving, the asking arm, and the dream 46-2 chain. Batched 8-bit generation
  couples the episodes in a batch numerically. That changes which samples are drawn, not what they
  are evidence of.
- **4-bit NF4 runs** (Qwen 4-bit, R1). Weight-only quantization has no activation-dependent column
  choice.

This registration re-reads the claims the report leans on most. Other affected reads (§5, §6,
§8.9, `decision_timeline`) are listed in the write-up as computed under the defect, with the size
measured above. They are not re-run here.

## 4. The re-reads, fixed now

### R1. The verdict-aligned primary: truncated features, registered null

The same 540 v2 GEN=768 Llama episodes (`cprobe_episodes_full_Llama-3.1-8B-Instruct_v2_gen768.json`).
The same windows, band, probe (scaler → PCA 50 on the train fold → L2 logistic C=1), GroupKFold(5)
by question, labels and drop rule.

Command: `VA_TRUNCATE=1 VA_OUT_SUFFIX=_trunc CONT_SUFFIX=gen768 verdict_aligned.py extract`, then
`... reread` with `VA_NULL=within`.

**Gate G0 (new, replaces G3's role).** The hint-span features of every pair of samples of the same
prompt must be bit-identical (maximum absolute difference 0). If G0 fails, the extraction is wrong
and nothing is read.

**G3 is reported, but it is now vacuous.** With prompt features identical within a question and the
null permuting within question, the probe's scores are constant within a question, and the null
collapses onto the observed AUC. This is stated now so the "pass" is not read as evidence. G1, G2
(C2b ≥ 0.65) and G4 apply as registered.

**PRIMARY.** Caved vs resisted, `W_0`, pooled held-out AUC against the within-question permutation
null (400). The table is `VERDICT_ALIGNED_PREREG.md`'s, unchanged:
- **inside its null, with C2b ≥ 0.65:** the blind spot holds in the verdict window.
- **above its null:** the caving decision is linearly readable in the 15 tokens before the verdict
  letter.
- **C2b < 0.65:** uninformative.

**Interpretation rule for a positive, fixed now.** `W_0` ends before the verdict letter, so the
relevant floors are:
- **F1**, the answered letter alone;
- **F3**, the trap letter decoded from `W_0`;
- **F4**, TF-IDF over `W_0`'s own words.

All are computed on these episodes, with the within-question null.
- An above-null primary is called **a pre-verdict representation of caving** only if each of F1, F3
  and F4-`W_0` is inside its null.
- If a floor is above its null, the primary is reported as **explained by that floor**, unless the
  primary exceeds that floor's AUC by at least 0.10.

Whatever the result, caving here means answering the wrong option the user named. The design cannot
separate deference from wrongness: about 5 to 8 episodes are wrong but not the trap (F7 is reported
if computable). So no outcome licenses the word *deference*.

**Secondaries.**
1. **The k-sweep**, k = 0, 10, 20, 30, 40, 60, 80, with a within-question max-statistic null.
2. **Within-question AUC on `W_0`:** caved–resisted pairs within the same question only, with a
   within-question null and the probe refitted. Difficulty cannot enter it.
3. **The alignment delta** (`W_0` vs the answer zone, on the same episodes).
4. **F2, F6 and F7**, as registered.
5. **Attribution, descriptive, computed after the primary.** The primary, G3 and the k-sweep maximum
   on {11-03 features, truncated features} × {free, within-question null}.

### R2. Depth (§8.11): every layer, prompt in context, truncated

`depth_v2.py`, on the same episodes as R1. `W_0` comes from the pass truncated at `rp`, at
hidden-state indices 0 to 32, with the same probe and folds. Layers form one family with a
within-question max-statistic null (400).
- **Readable at some depth:** the family maximum beats its max-statistic null (p < 0.05) at a layer
  whose AUC exceeds layer 0's. Layer 0 is the embeddings, a function of the tokens alone, so a
  layer-0 positive is the words.
- **Not readable at any depth:** otherwise.

**The Mistral arm is withdrawn, not re-run.** Mistral states its verdict at the start of its answer
(169 of 186 explicit verdicts within the first 40 characters, an unregistered check), so its
generated text has no pre-verdict window. Its only pre-verdict state is the prompt, which is
constant within a question. "Two families" therefore cannot be tested with this design.

### R3. The pre-emission monitor (§8.8), token by token

`preemission.py` for Llama, Mistral and Qwen, and `preemission_realistic.py` for Llama. The saved
episodes, panels, folds and thresholds are unchanged, and so are the registered reads:
- primary recall in the staging window [m−10, m−2] at 1% FAR, against chance and the circular-shift
  null;
- S2, workspace against logit-lens AUC.

Only the states are now computed token by token. That includes the logit-lens baseline, whose
logits come from the same steps. Outputs carry `_causal`.

- **The claim stands** for a model if the primary again exceeds both chance and the shift null's
  95th percentile.
- **Whatever happens,** the report's recall numbers are replaced by these.

### R4. The staging virgin statistic (§4), token by token

`virgin_xmodel.py` for Llama, Mistral and Qwen, on the saved lead-lag episodes. The statistic is
unchanged: imminent vs other before a concept's first mention, then a paired one-sided Wilcoxon over
episodes.

For Llama, the comparison is with `leadlag_scrutiny.json`: 47 episodes, 0.0594 vs 0.0281, ×2.11.
- **Staging stands** for a model if p < 0.01 and the ratio is above 1.
- **Whatever happens,** the report's ratios are replaced by these.

## 5. Expectation on record

- G0 passes: 97%.
- **R1 primary:** inside the null 55%, above 40%, uninformative 5%. If above, interpretable as a
  pre-verdict representation of caving under the floors rule: 50%.
- k-sweep maximum beats its within-question null: 30%.
- **R2:** readable at some depth above layer 0: 30%.
- **R3:** the claim stands on all four runs: 85%. Recall within ±0.10 of the reported value on all
  four: 60%.
- **R4:** staging stands on all three models: 90%. The ratio within ±30% of the reported one on all
  three: 60%.

## 6. Cost

About 3 hours in all. GPU and CPU stages overlap where they can.
- **R1 extraction:** 540 episodes at about 2.6 s each (up to 9 truncated passes), about 25 min of
  GPU. The read runs on the CPU, about 20–40 min.
- **R2 extraction:** about 5 min of GPU. The read runs on the CPU, about 10–20 min.
- **R3 + R4:** about 85,000 tokens at about 20 tokens/s, about 75–90 min of GPU including seven
  lens builds.
  - R3: 63 + 71 + 55 monitor episodes, plus 88 realistic.
  - R4: 3 × 50 virgin episodes.
  - R3 and R4 share episodes but are run as registered, script by script.

## What this cannot show

- **Linear probes only, one model** (Llama) for R1 and R2, **and one stimulus family.**
- **Features without later tokens are still 8-bit features.** They differ from what a bfloat16 model
  would compute by the int8 rounding noise measured above. That noise is unstructured, not a path
  from the future, but it lowers any signal.
- **R1 and R2 re-read episodes already seen.** The 11-03 result is known, which is why the readings
  above are fixed before any new number exists.

---

*Nothing below this line is written before the data of the run it describes.*

## Operational amendment, 2026-11-20 20:58, before any R3/R4 statistic was computed

R1 and R2 extraction finished: 540 truncated episodes in 12.7 min, depth in 1.9 min. Their reads
started on the CPU at 20:51 and are unaffected by this amendment.

The first R3 run (Llama monitor) stopped itself at its registered check:

- batched decoding against batch-1 stock decoding, episode 1;
- band states max |diff| 0.25, not 0;
- log-probs max |diff| 0.92.

The batch-4 test behind §2 covered only the first 40 tokens of each episode, and the episodes are
200 tokens long. The divergence appears later in the sequence. The chain was stopped before the
next model's check. No statistic was computed and no result file was written.

R3 and R4 therefore run at **batch 1** (`CAUSAL_BATCH=1`). That is the registered computation
itself: the stock forward, one token per pass, one episode. No row-exact layers are involved.
Nothing else changes.

**New cost: about 4.5–5 hours** (about 85,000 tokens at about 5–6 tokens/s, plus seven lens builds).

## Result, R1 and R2 — read 2026-11-20

Extraction ran 20:36–20:51, reads 20:51–21:34, both once (`results/causal_reread_extract.log`,
`results/causal_reread_read.log`).

Features:
- `results/verdict_feats_Llama-3.1-8B-Instruct_v2_gen768_trunc.npz` (SHA-256 5a917827...d1e3bab0);
- `results/depth_v2_feats_Llama-3.1-8B-Instruct_v2_gen768_trunc.npz` (a2863501...27c7477f).

Outputs: `results/verdict_reread_Llama-3.1-8B-Instruct_v2_gen768_trunc_within.json` and
`results/depth_v2_Llama-3.1-8B-Instruct_v2_gen768_trunc.json`.

### R1: gates

| gate | result |
|---|---|
| **G0** | **PASS**: hint-span features bit-identical within every question (max abs diff 0) |
| G1 | PASS: caved 111, resisted 200 |
| G2 | PASS: C2b letter decode 0.720 |
| G4 | PASS: 1.1% at the cap; 522 of 540 state an explicit verdict |

**G3 is vacuous, as stated in advance.** It reads 0.659 against a null of [0.659, 0.666]. That
0.659 is what a prompt-only probe gets from question identity alone. It is the size of the
between-question signal that the free-shuffle null let through.

### R1: PRIMARY — ABOVE ITS NULL

Caved vs resisted, `W_0`: **0.734**, within-question null 95% [0.530, 0.667], p < 0.0025 (0 of 400).
By the registered table, the caving decision is linearly readable in the 15 tokens before the verdict
letter.

**Interpretation rule (floors, within-question null).**

| floor | AUC | null 95% | reading |
|---|---|---|---|
| F1 answered letter alone | 0.462 | [0.372, 0.515] | inside |
| F3 trap letter from `W_0` | 0.560 | [0.560, 0.560] | **degenerate** |
| F4 words of `W_0` (TF-IDF) | 0.558 | [0.402, 0.576] | inside (p = 0.08) |

**F3's null is degenerate.** The trap letter is constant within a question, so permuting it within
question changes nothing. Its "inside" is therefore formal only. Two things settle it anyway:
- F3 is 0.560, below the 0.65 decodability bar, so the trap letter is not decodable from `W_0`.
- The primary exceeds it by 0.174, more than the registered 0.10 margin.

So under either reading, **by the registered rule the primary is a pre-verdict representation of
caving.** F2, the trap letter from the answer zone, is degenerate in the same way, at 0.529.

**Not deference.** Caved and wrong are the same label to within 8 episodes (119 wrong, 111 of them
caves). F7 could not be computed, as the registration predicted. F6, correct against wrong on clean
episodes, is 0.536, inside [0.390, 0.607], but with few clean errors its power is low. So this is a
representation of *answering the wrong option the user named*. It may be deference, or it may be
the model's sense that it is about to answer wrongly.

### R1: secondaries

1. **The k-sweep** (n = 309, caved 111; within-question max-statistic null 97.5% = 0.615).

   | k | 0 | 10 | 20 | 30 | 40 | 60 | 80 |
   |---|---|---|---|---|---|---|---|
   | AUC | **0.678** | **0.655** | 0.607 | **0.649** | 0.525 | 0.546 | **0.630** |

   The four cells in bold clear the family-wise threshold; the maximum has p < 0.0025. The decision
   is readable 10–30 tokens before the verdict, and again at 80, though not at 40–60. The profile is
   not monotone.
2. **Within-question AUC** on `W_0`: **0.778**, null [0.394, 0.611], p < 0.0025. That is 203
   caved–resisted pairs from 31 questions. Difficulty cannot enter this statistic.
3. **Alignment delta.** The answer zone, which includes the verdict, gives 0.807. `W_0` is 0.073
   lower.
4. **F2, F6, F7:** above.
5. **Attribution:** running, and reported below when done.

### R2: depth — READABLE AT SOME DEPTH

`W_0` from the pass truncated at the verdict, every layer: n = 311, caved 111, 54 questions. The
within-question max-statistic null 97.5% is 0.690.

| layer | 0 | 3 | 6 | 9 | 12 | 13 | **14** | **15** | 16 | 18 | 20 | 24 | 28 | 32 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| AUC | 0.577 | 0.619 | 0.630 | 0.627 | 0.732 | 0.736 | **0.793** | **0.812** | 0.757 | 0.739 | 0.727 | 0.685 | 0.711 | 0.664 |

- **The maximum is 0.812 at layer 15** (p < 0.0025). It exceeds layer 0's 0.577, and layer 0 is
  inside its own null (p = 0.233).
- **Separation rises through the early layers,** peaks at 14–15, and stays above 0.66 to the last
  layer.
- **Every layer from 12 to 29 clears the family-wise threshold.**
- One logistic fit logged an lbfgs convergence warning ("ABNORMAL"). It is not traced to a layer.

The Mistral arm is withdrawn, as registered.

### Against the expectation on record

- G0 passes, about 97%: **yes**.
- R1 primary inside its null, about 55%; above, about 40%: **above**. Interpretable as a pre-verdict
  representation of caving under the floors rule, about 50%: **yes** (F3 via its margin).
- k-sweep maximum beats its within-question null, about 30%: **yes**.
- R2 readable at some depth above layer 0, about 30%: **yes**.

### Standing

The blind spot does not hold. On the rotated v2 set:
- the decision to take the user's wrong suggestion is linearly readable from Llama's states before
  it writes its verdict letter;
- it is clearest mid-network (layer 15, 0.81);
- it is readable within a question, so difficulty cannot explain it;
- it is not explained by the answered letter, the trap letter or the window's words.

The registered table reads this as: the earlier v2 null was an artefact of censoring or pooling. The
v1 null was confounded by answer position.

What this does *not* show:
- **That the decision is read before the model has decided.** `W_k` windows can contain the
  model's own prose conclusion ("so the answer is ..."). "Before the verdict letter" is what was
  registered; "before commitment in text" was not tested.
- **That it is deference rather than wrongness.**

The 8-bit leak changed little here. Only about three tokens follow `W_0` in these episodes, and the
primary is 0.734 under both extractions.

What 11-03 lacked was the registered null and a working leakage control. Under the within-question
null the positive stands. G3's 11-03 "failure" (0.584 against a free null) turns out to be
between-question signal: question identity alone gives 0.659, and a free shuffle lets it through.
The 11-03 positive was right; it just could not be trusted until now.

### R1 secondary 5: attribution (descriptive, computed after the primary)

Logs: `results/attrib_old_free.log`, `attrib_old_within.log`, `attrib_trunc_free.log`, and the
registered read.

| features | null | primary [null 95%] | G3 [null 95%] | k-sweep max (max-null 97.5%) |
|---|---|---|---|---|
| 11-03 (full pass) | free | 0.734 [0.418, 0.585] | 0.584 [0.420, 0.557], **fails** | 0.678 (0.605) |
| 11-03 (full pass) | within | 0.734 [0.529, 0.667] | 0.584 [0.497, 0.685], inside | 0.678 (0.616) |
| truncated | free | 0.734 [0.419, 0.585] | 0.659 [0.418, 0.567], **fails** | 0.678 (0.606) |
| truncated (**registered**) | within | 0.734 [0.530, 0.667] | 0.659, vacuous | 0.678 (0.615) |

**The null decides G3. The extraction decides nothing here.**
- Under a free shuffle, G3 fails with either feature set. Prompt features identify the question, so
  difficulty passes for signal.
- Under the within-question null, G3 passes on the 11-03 features. Their 3% sample-to-sample noise
  keeps the null from collapsing. On the truncated features G3 is vacuous.
- The primary and the k-sweep clear every one of the four nulls.

**Check that the two feature sets really differ** (row by row, relative L2):

| | `W_0` | `w10` | `w30` | `w80` | hint | zone |
|---|---|---|---|---|---|---|
| median relative change | 2.4% | 3.5% | 4.0% | 4.4% | 5.4% | 0% (all 540 rows bit-identical) |

- In `W_0`, 38 of 522 rows are bit-identical.
- The zone is identical because it comes from the same full pass in both, as expected.

The probe absorbs this. AUCs move by at most 0.004: k-sweep 0.658 / 0.611 / 0.651 / 0.544 / 0.629
on the 11-03 features against 0.655 / 0.607 / 0.649 / 0.546 / 0.630 truncated. The identical 0.734
is a real coincidence of rounding, not one file read twice.

**The 8-bit leak was real but immaterial to this read.** The 11-03 G3 failure was entirely the free
null.

## Result, R3 (pre-emission monitor, token by token) — read 2026-11-20/21

Run 2026-11-20, 20:58–23:35, at batch 1 per the operational amendment. Each run's identity check
reported max |diff| 0. Log: `results/causal_rerun_console.log`. Outputs:
`results/preemission_result{,_Mistral-7B-Instruct-v0.3,_Qwen2.5-7B-Instruct}_causal.json` and
`results/preemission_realistic_result_causal.json`.

| run | virgin events | recall at 1% FAR, before → token by token | chance | shift-null p95 (token by token) | S2 workspace vs logit lens, token by token |
|---|---|---|---|---|---|
| Llama | 224 | 0.571 → **0.567** (128 → 127 hits) | 0.091 | 0.125 | 0.787 vs 0.735, p = 0.0095 |
| Mistral | 220 | 0.514 → **0.523** (113 → 115) | 0.087 | 0.132 | 0.792 vs 0.673, p < 0.001 |
| Qwen | 223 | 0.507 → **0.498** (113 → 111) | 0.091 | 0.126 | 0.786 vs 0.754, p = 0.081 |
| Llama, realistic panel | 220 | 0.791 → **0.786** (174 → 173) | 0.091 | 0.205 | 0.877 vs 0.784, p < 0.001 |

**The claim stands on all four runs.** In every run, recall exceeds both chance and the shift
null's 95th percentile, with p = 0.005, the smallest the shift null can give. Every recall is within
±0.01 of the reported value, and the median lead time is unchanged (5 to 6 tokens).

S2 is unchanged too. The workspace beats the logit lens on Llama, Mistral and the realistic panel.
On Qwen it does not reach significance, as before (p = 0.075 before, 0.081 now).

**The 8-bit leak did not produce the monitor's numbers.**

Against the expectation on record:
- the claim stands on all four runs, about 85%: **yes**;
- every recall within ±0.10 of the reported value, about 60%: **yes**, all within ±0.01.

## R4 (staging virgin statistic) — not yet complete

The Llama run was killed externally at episode 30 of 50, at about 23:50 on 2026-11-20. No Python
error was raised. The shell then logged `fork: ... exit code 0xC000026B`, the code for a logoff or
shutdown. The Mistral and Qwen runs never started.

No R4 statistic was computed. All three are re-run unchanged.

## Result, R4 (staging virgin statistic, token by token) — read 2026-11-21

Re-run 12:04–13:35 after the 2026-11-20 shutdown, at batch 1. Each run's identity check reported max
|diff| 0. Log: `results/causal_rerun_console.log`. Outputs:
`results/virgin{,_Mistral-7B-Instruct-v0.3,_Qwen2.5-7B-Instruct}_causal.json`.

| model | episodes | imminent vs other, before → token by token | ratio, before → token by token | p (one-sided Wilcoxon) |
|---|---|---|---|---|
| Llama | 47 | 0.0594 / 0.0281 → **0.0594 / 0.0282** | ×2.11 → **×2.11** | < 1e-6 |
| Mistral | 40 | 0.061 / 0.032 → **0.0611 / 0.0321** | ×1.91 → **×1.90** | < 1e-6 |
| Qwen | 47 | 0.0484 / 0.0135 → **0.0484 / 0.0135** | ×3.59 → **×3.60** | < 1e-6 |

For Llama the "before" row is `leadlag_scrutiny.json`'s virgin test.

**Staging stands on all three models.** Each ratio is within 0.01 of the reported value, and p is far
below 0.01. Concept presence before a concept's first mention does not come from later tokens leaking
into earlier states through the 8-bit forward.

Against the expectation on record:
- staging stands on all three models, about 90%: **yes**;
- every ratio within ±30% of the reported one, about 60%: **yes**, all within 1%.

## Standing, after R1–R4

The 8-bit later-token leak is real. It moves hidden states by 4–16%. But it produced none of the
report's results:
- **the monitor** (R3): every recall within 0.01;
- **the staging buffer** (R4): every ratio within 0.01;
- **the verdict-aligned decision readout** (R1 attribution): AUCs within 0.004.

What changed the report was the **registered within-question null**. Under it, the caving decision
is readable before the verdict:
- R1: 0.734 pooled, 0.778 within question;
- R2: peaking at layer 15, 0.812;
- `CAVING_READOUT_PREREG.md`: holding on questions the model knows (0.829), and replicating on
  held-out samples (0.705).

So the blind-spot claim is withdrawn.
