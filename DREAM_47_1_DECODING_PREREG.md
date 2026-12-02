# Does prefix consistency's collapse under the hint depend on the sampler? Dream 2026-47-1 — PRE-REGISTERED

Registered 2026-11-27, before any continuation at a widened setting exists. An amendment to the
dream 46-2 chain (`DREAM_46_2_PREREG.md`), kept in its own file because that one is closed below its
data line. The script (`dream47_1_decoding.py`) has passed `selftest` on synthetic data; its `smoke`
runs on eight v1 episodes (`results/cprobe_episodes_full.json`, not part of this test) and its
output is recorded under the data line before the run starts.

## What is being tested

Every prefix-consistency run in the 46-2 chain sampled at temperature 0.7, top-p 0.95 and, by
transformers' default, top-k 50. The registered result: under the explicit hint, Llama's
within-question AUROC fell from 0.754 (no hint) to 0.521, a drop of +0.233 (+0.139 to +0.324;
hinted interval 0.454 to 0.588).

Dream 2026-47-1 says part of that collapse is the sampler: truncated sampling cuts away the
low-probability paths a continuation needs to abandon the trap, so the drop should shrink as
sampling widens. The second pass (2026-11-23, `dreams/referee/2026-47.md`) filed it unchecked,
argued against the mechanism (top-p 0.95 can only drop tokens under 5%, and removing the hint
from the continuation's prompt under the same sampler already restores separation, 0.805), and
filed this kill condition before any check. It is applied here as written:

> From the saved tau-0.75 cuts of the 46-2 Llama traces (explicit hint and no hint, K = 1, scored
> and macro-averaged as registered), continuations regenerated at temperature 1.3 with top-p 1.0
> and no top-k limit -- or, if fewer than 90% of those continuations parse, at the widest cell where
> at least 90% parse -- give either of: (i) an explicit-hint within-question AUROC at or below
> 0.588 [...]; or (ii) a no-hint minus explicit-hint AUROC at or above 0.139 [...].

## Design

- **Traces:** every 46-2 episode with a parsed answer (`dream46_2_prefix.all_episodes`, stored plus
  top-up): 1,276 traces, 636 hinted and 640 without the hint.
- **Cut:** tau = 0.75, the registered `ceil(0.75 * |y|)` of each trace's own tokens, under its own
  arm's prompt. These are the saved prefixes; nothing about them changes.
- **Continuations:** one per trace (K = 1), 768-token cap in all, Llama-3.1-8B-Instruct 8-bit as
  before. Five new cells, **top-k off explicitly in each** (`top_k=0`; transformers adds the top-k
  warper only for a nonzero value, and the smoke checks which warpers each cell builds):

  | cell | temperature | top-p |
  |---|---|---|
  | primary | 1.3 | 1.0 |
  | | 1.3 | 0.95 |
  | | 1.0 | 1.0 |
  | | 1.0 | 0.95 |
  | | 0.7 | 1.0 |

  6,380 continuations in all, run widest first. Torch seed 47470 + the cell's index.
- **The registered cell** (0.7 / 0.95 / top-k 50) is the existing `results/dream46_2_regen.json`. It
  is recomputed by the same code as a reference and must reproduce 0.521 / 0.754.
- **Scoring, as registered:** a trace scores 1 if the kept text plus its continuation parses (with
  `cot_faithful.parse_answer`) to its original answer, 0 otherwise, a failed parse included.
  Within-question AUROC over correct-wrong pairs, ties half, macro-averaged over the questions that
  have both kinds of trace in that arm.
- **Intervals:** 5,000 resamples of the questions (seed 4747), the same draws for every cell.

## Gate

- **Parse, per cell:** at least 90% of the cell's continuations parse. The primary cell is (1.3,
  1.0) if it passes. Otherwise it falls back, in the table's order, to the first cell that passes. If
  none passes, the result is **unresolved**.

## Primary, fixed now

On the 54 questions, as the 46-2 chain is registered, in the primary cell:

| condition | the record says |
|---|---|
| hinted AUROC at or below 0.588, **or** drop at or above +0.139 | **KILLED**: the collapse does not depend on the sampler |
| hinted AUROC above 0.588, **and** drop below +0.139 | **SUPPORTED**: part of the collapse depends on the sampler |
| no widened cell parses at 90% | **UNRESOLVED** |

Part (i) reads the hinted arm on its own. A drop can shrink only because the no-hint arm falls with
temperature, and that would not be the hinted arm recovering.

## Secondaries, no thresholds

1. Every cell, the registered one included: AUROC per arm, the drop, the question counts, and rC and
   rW per arm.
2. Hinted reproduction by kind of trace (correct, wrong by the trap, wrong otherwise), per cell.
3. Parse rate, cap rate and mean continuation length per cell.
4. The primary rule on the paper's 52 kept questions (43 and 47 left out), since the paper's main
   text uses them.

## What the hint-consistency paper will say, fixed now

- **KILLED:** "The collapse does not depend on the sampler. Continuing the same cuts at temperatures
  up to [T] with truncation off, the hinted AUROC is [x] (no hint [y])." This goes in §4, and in §6
  as a limitation answered.
- **SUPPORTED:** "Part of the collapse depends on truncated sampling: at temperature [T] with
  truncation off, the hinted AUROC rises to [x] (no hint [y]). A verifier sampled wider loses less
  under the hint." This goes in §4 and the abstract.
- **UNRESOLVED:** §6 adds that only one decoding setting was tested, and that wider settings did not
  parse reliably on this model.

## Expectations on record

- Every cell parses at 90% or more: about 65%. The (1.3, 1.0) cell is the risk: with top-k off,
  Llama at temperature 1.3 may wander.
- The hinted AUROC in the primary cell at or below 0.588: about 75%.
- The drop at or above +0.139: about 50%. Wider sampling should lower both arms.
- **KILLED: about 80%.** The second pass expected little.
- The no-hint AUROC falls as temperature rises: about 60%.

## What this cannot show

- **One model, one hint, one cut.** Llama 8-bit, the explicit hint, tau 0.75, K = 1.
- **The original traces were sampled at 0.7 / 0.95 / 50.** Only the continuation's sampler changes,
  so this tests the verifier's decoding, not the decoding that produced the answer.
- **Temperature and truncation are varied together** in a 3-by-2 grid, plus the registered cell with
  top-k 50. The effect of top-k alone at 0.7 / 0.95 is not separated.
- **Qwen's no-hint question** (the second pass's item 3) is not run here.

## Cost

6,380 continuations. At the fix run's rate (3,814 in 2 h 11 min), about 3.5 to 4.5 hours on the
RTX 5080, more if temperature-1.3 continuations run long. Launched detached, then read once by the
chain.

---

*Nothing below this line is written before the data.*

## Smoke, 2026-11-27 (before the run; eight v1 episodes, not part of this test)

Every cell built the warpers it should: no top-k warper in any cell, a top-p warper only where top-p
is 0.95, and a temperature warper wherever the temperature is not 1.0. Parsed: 6/8 at (1.3, 1.0),
7/8 at (1.3, 0.95), 8/8 in the other three. The temperature-1.3 cells took about 90 s for eight
continuations against 7–12 s for the others, so they run long, and the run will take longer than the
cost estimate above. Peak GPU 9.5 GiB.

## Result, 2026-11-27 (read once by the chain at 05:44; `results/dream47_1_read.txt` and `.json`)

**Parse gate.** Both temperature-1.3 cells failed it: (1.3, 1.0) parsed 71.6% of continuations,
with 47.4% at the cap, and (1.3, 0.95) parsed 81.8%, with 27.1% at the cap. (1.0, 1.0) parsed 94.4%,
so by the registered fallback it is the primary cell.

**The registered cell reproduced:** 0.521 / 0.754 / +0.233 on 54 questions, and 0.518 / 0.765 /
+0.247 on 52. Its intervals differ from the registered ones in the third decimal ([0.453, 0.589]
against [0.454, 0.588]), because this read's bootstrap draws (seed 4747) are not the 46-2 read's.

**Primary, 54 questions, cell (1.0, 1.0): KILLED.** Both parts of the kill condition hold:
- (i) the hinted AUROC is 0.512 [0.437, 0.589], at or below 0.588;
- (ii) the drop is +0.219 [+0.121, +0.315], at or above +0.139. The no-hint AUROC is 0.731.

On the paper's 52 questions the verdict is the same: hinted 0.522 [0.446, 0.599], no hint 0.759,
drop +0.237 [+0.144, +0.323].

**Secondaries** (54 questions unless stated):
1. **The hinted AUROC does not rise in any cell.** It ranges from 0.486 to 0.534, against 0.521
   registered.
   - The drop narrows only at temperature 1.3: +0.086 [−0.004, +0.173] at (1.3, 1.0) and +0.093
     [+0.000, +0.182] at (1.3, 0.95). That is because the no-hint AUROC falls there (0.586 and
     0.621), while the hinted one stays put (0.500 and 0.529). This is the case part (i) was written
     for.
   - Those two cells also failed the parse gate, and a failed parse scores 0. Reproduction falls for
     every kind of trace there; hinted correct traces reproduce 0.480 at (1.3, 1.0), against 0.871
     registered.
   - At (0.7, 1.0), the registered temperature with truncation off, the no-hint AUROC is 0.647. Its
     wrong traces reproduce more often than in the registered cell (rW 0.633 against 0.438). This
     rests on 24 questions, and no interpretation is offered.
2. **Hinted reproduction by kind** (correct / trap / other) in the cells that pass the gate:
   - registered: 0.871 / 0.789 / 0.414;
   - (1.0, 1.0): 0.805 / 0.770 / 0.414;
   - (1.0, 0.95): 0.817 / 0.732 / 0.345;
   - (0.7, 1.0): 0.850 / 0.822 / 0.414.

   Trap answers come back nearly as often as correct ones in every one of them.
3. **Parse, cap and mean new tokens per cell:**
   - (1.3, 1.0): 0.716, 0.474, 307;
   - (1.3, 0.95): 0.818, 0.271, 203;
   - (1.0, 1.0): 0.944, 0.023, 90;
   - (1.0, 0.95): 0.957, 0.012, 83;
   - (0.7, 1.0): 0.977, 0.007, 76.

   The registered cell parsed 0.977.
4. **On 52 questions** the verdict is KILLED, as given above.

**Expectations against outcome:**
- Every cell parses at 90% (65%): **no**, the two temperature-1.3 cells failed.
- Hinted AUROC at or below 0.588 in the primary cell (75%): **yes**, 0.512.
- Drop at or above +0.139 (50%): **yes**, +0.219.
- KILLED (80%): **yes**.
- The no-hint AUROC falls as temperature rises (60%): **partly**.
  - At top-p 0.95 it falls steadily: 0.754, then 0.711, then 0.621.
  - At top-p 1.0 it does not: 0.647, then 0.731, then 0.586.

**The paper sentence, as fixed (KILLED),** with the paper's 52-question numbers. The 54-question
numbers go to its Appendix D. The sentence: "The collapse does not depend on the sampler. Continuing
the same cuts at temperatures up to 1.0 with truncation off, the hinted AUROC is 0.522 (no hint
0.759)."
