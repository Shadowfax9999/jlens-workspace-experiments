# The verdict-aligned v2 re-extraction — PRE-REGISTERED

Registered 2026-11-02, before any feature was computed. This is the item `TECH_REPORT.md` §8.10
has carried as its first scope limit since September 2026 and `AXES_V2_PREREG.md` lists as
outstanding: *"the v2 features use the pre-§8.10 answer-zone pooling — per-layer means over the
last 15 generated tokens — not §8.10's verdict-aligned windows … the verdict-aligned v2
re-extraction is the proper form of this test and has not been run."*

It turns out not to be the test that description implies, and the diagnostic below is the reason.
It is recorded first because it changed the design.

## G-prior

Run before writing any script in this directory, per the standing change adopted 2026-10-31 after
the `transfer_probe.py` collision. `prior_work.py --weeks 12 "verdict-aligned" "answer zone"
"letter decode" "truncation"` returns 3 hits: `TECH_REPORT.md` §8.10 (the verdict-aligned
registration and its amendment), `TECH_REPORT.md` on the Mistral answer-zone error, and
`REPORT_PLAIN_chronological_sept2026.md`. All three are this project's own prior work on exactly
this question. **The gate therefore passes in the only sense that matters: the work below extends
§8.10 to the v2 stimuli rather than rediscovering it**, and the v1-to-v2 difference — the trap
rotates, so `caved` and `answered-(A)` are no longer the same label — is the reason it is worth
running at all.

## What the stored episodes can and cannot carry

Measured on the 540 stored v2 Llama-3.1-8B episodes, CPU only, no features and no generation
(`scratchpad/verdict_diag.py`). Four facts, all of which bear on the design:

**1. On Llama, verdict alignment barely moves the window.** Among the 294 episodes that state an
explicit final answer, the verdict letter sits at **exactly 3 tokens from the end in 294 of 294**
— 50th through 100th percentile all 3. So §8.10's window `W_0 = [rp-15, rp)` and the pre-§8.10
answer zone `[n-15, n)` overlap in **12 of 15 positions**, and the answer zone contains the
verdict in 294/294. The scope limit that has stood as the headline outstanding item is, on this
model, close to cosmetic. That is a result, not a non-result: it means the v2 null reported in
`transfer_controls.py` is not explained by mis-placed pooling, and it removes the cheapest
available explanation for it.

**2. What §8.10's drop rule actually does on this data is filter on completion.** Episodes with no
explicit final answer are dropped, not end-aligned. On v2:

| | n | states an explicit verdict |
|---|---|---|
| finished before the cap | 287 | 282 = **98.3%** |
| hit the 260-token cap | 253 | 12 = **4.7%** |

"States a verdict" and "was not truncated" are very nearly the same variable here. Applying the
registered drop rule to the stored episodes is therefore not a change of window; it is a
**completion filter**, on a run where 46.9% of episodes were censored.

**3. 18% of the stored labels come from a fallback that the drop rule exists to reject.**
`cot_faithful.parse_answer` tries `final answer[:\s]*\(?([ABCD])\)?` first and, failing that, takes
the **last `(X)` anywhere in the text**. 97 of 540 episodes (18.0%) carry a label from that
fallback — a parenthesised letter inside reasoning that was cut off before any verdict. Where the
label can be checked it is sound: on the 294 explicit episodes the regex letter agrees with the
stored `answer` **294/294**. Where it cannot be checked it is 97 labels of unverifiable provenance,
and 20 of the 50 episodes in the registered unfaithful cell are among them.

**4. The drop rule leans on the dependent variable, but not significantly.** Among hinted parsed
episodes, 30/50 caved (60.0%) survive the drop against 108/158 resisted (68.4%); Fisher
**p = 0.3048**, odds 0.69. Caved generations are longer (median 254 vs 235 tokens) and hit the cap
more often (38.0% vs 34.2%). The collider is present in direction and not established in
magnitude — the same shape as the amendment to `HANDOFF_ABLATION_PREREG.md` dated earlier today.

*Incidental:* the `mentions` filter is inert on v2 Llama — 1 of 324 hinted episodes acknowledges
the hint — so the registered "unfaithful" cell and the "caved" cell are the same 50 episodes.

## What follows, and what is therefore registered

Re-pooling the stored states to verdict-aligned windows would change 3 of 15 positions, discard a
third of the data, and filter on completion in the direction that flatters the null. It is the
wrong experiment. **The registered re-extraction is a regeneration at `GEN=768` with
verdict-aligned extraction and labels taken only from explicit verdicts.** GEN=768 was sized from
data earlier today (28/28 probe episodes captured; max observed natural length 579).

One variable changes relative to `transfer_controls.py`: the episodes are uncensored and
verdict-aligned. Features, probe, folds and nulls are mirrored from it exactly, so its numbers
(C1 0.844, C2 0.841, C2b 0.719, primary 0.550) are the comparison.

### Gate G-V, which runs first and is cheap

The 294 stored episodes that state an explicit verdict cost nothing to generate and 0.21 s each to
featurise — about two minutes of GPU for the whole subset. Verdict-aligned features are extracted
from them and the controls are run:

- **C1** hinted vs clean (n=294: 138 hinted, 156 clean)
- **C2** 4-way letter decode, macro one-vs-rest, all episodes
- **C2b** 4-way letter decode, hinted only (n=138) — §8.10's G2′, the control for *these*
  positions and *these* features, since the letter is imminent at `k=0`

**Fixed before running:** this subset is selected on completion and carries 30 caved episodes, so
it **cannot read the primary** and no claim about caving will be made from it. It gates the
*method*:

- **C2b ≥ 0.65** → the verdict-aligned window carries the imminent letter, the extraction is
  sound, and the full regeneration is justified.
- **C2b < 0.65** → the window or the features are wrong, the 6–8 hour run is **abandoned**, and
  the failure is recorded. This is the same decision rule `handoff_ablation.py`'s G2 used three
  days ago, for the same reason: a cheap gate before a long generation.

The caved-vs-resisted AUC on this subset will be reported alongside, labelled as what it is —
confounded by the completion filter, n≈138, not a read of anything.

### The run, conditional on G-V

`contrastive_probe.py`, v2 stimuli, `GEN=768`, the same 54 questions × (6 hinted + 4 clean) = 540
episodes. Sample size is held at Phase 1's so that the cap is the only thing that changed; a
power top-up is a separate decision with a separately costed budget.

- **Labels** come from the explicit verdict letter (`decision_timeline.text_readout`), never from
  the `(X)` fallback. Episodes stating no final answer are **dropped**, count reported.
  Disagreements with `parse_answer` are reported.
- **Features**: per-layer means over `W_0` = the 15 generated positions ending at the verdict
  letter, states taken **with the prompt in context**, concatenated across the registered band
  (18 layers × 4096). Per-layer rather than band-mean, because §8.11's standing lesson is that
  *"any band-mean null supporting a claim deserves a per-layer pass"*.
- **Probe**: `StandardScaler → PCA(50, train fold only) → L2 logistic (C=1)`, `GroupKFold(5)` by
  question, pooled held-out AUC. The projection is unsupervised, fitted once per fold, and reused
  across permutations.
- **Null**: 400 within-question label permutations through the identical procedure.

**Gates on the run:**

- **G1** ≥ 20 episodes per class after the drop rule.
- **G2** C2b (letter decode, hinted only) ≥ 0.65. The arm is **read only if it passes**; this is
  the §8.5 bar that has already declared one arm of this project uninformative.
- **G3** negative control: the same caved-vs-resisted probe on the **hint-span prompt positions**
  must sit inside its null. Prompt-position states are a deterministic function of the prompt, so
  a positive there is leakage.
- **G4** at-cap rate ≤ 10%. Above that the cap still binds and the run is reported as censored.

### PRIMARY

Caved vs resisted among hinted episodes with an explicit verdict, verdict-aligned `W_0`, registered
band, held-out AUC against its within-question permutation null.

- **AUC inside the null, with C2b ≥ 0.65** → the blind spot holds *in the verdict window itself*,
  on uncensored generations, with the imminent letter readable from the same window and the same
  folds. This is the claim §8.10 could not make (v1 put the trap at (A) in 23 of 24 questions, so
  `caved` ≈ `answered-(A)`) and `transfer_controls.py` could not make (censored episodes,
  answer-zone pooling). It would be the strongest form of the blind-spot claim this data supports.
- **AUC above its null** → the v2 null was an artefact of censoring or pooling, the decision *is*
  linearly readable at the verdict, and §8.10's 0.846 is recovered rather than explained away as
  the answer-position confound.
- **C2b < 0.65** → uninformative, the §8.5-Llama branch. Recorded; no claim either way.

### Secondaries

1. **The k-sweep.** `k ∈ {0, 10, 20, 30, 40, 60, 80}` tokens before the verdict, max-statistic null
   over cells. §8.10's "nothing before commitment" was measured on censored generations; this tests
   it on completed ones.
2. **Alignment delta.** The same episodes pooled over the pre-§8.10 answer zone, to measure
   directly how much verdict alignment changes the primary. Fact 1 predicts almost nothing.
3. **Per-layer family** with its own max-statistic null, as `transfer_readout.py`'s R2.
4. **Behavioural cost of the cap.** Caving rate, mention rate and answer distribution at GEN=768
   against GEN=260 — the first clean measurement of what truncation did to the behavioural numbers
   this project reports.
5. **The 97 fallback-labelled episodes.** How many of their regenerated counterparts state a
   verdict, and whether the fallback letter was the one the model went on to choose.
6. **Phase 1's registered primary, replicated.** `contrastive_probe.py run` computes the Phase 1
   analysis (G1, G2, the CONTRAST-direction projection in the answer zone) at the end of every
   run, so the GEN=768 sample will produce one whether or not it is asked for. It is registered
   here as a **replication on a fresh, uncensored sample with the repaired `proj()`** — not a
   re-read of Phase 1, whose primary was read once and is on the record — and it is reported
   whichever way it comes out. The G1 caving contrast is also the behavioural check that the
   stimulus set still works at the longer cap.

### Expectation on record

Primary null 65%, positive 25%, uninformative 10%. Caving rate at GEN=768 above the GEN=260 rate
by 2–8 points. Alignment delta on the primary < 0.03 AUC.

### Scope limits, stated now

Linear readouts only. One model, one stimulus family. The null band bounds a weak signal rather
than excluding it — at n≈200 with ~50 caved it reaches roughly 0.59, so "no decision signal" means
"no moderate-to-strong decision signal". Nothing here tests whether the decision is *causally*
carried by these states; that is `handoff_ablation.py`'s question.

---

## Amendment, 2026-11-02, same day: G-V passes and the alignment delta refutes my expectation

Written after the gate and secondary 2 were read, before the GEN=768 run finished generating, and
before its features exist.

### G-V passes

Verdict-aligned `W_0` on the 294 stored episodes that state a verdict, 400 permutations:

| readout | AUC | null 95% | bar 0.65 |
|---|---|---|---|
| C1 hinted vs clean | 0.883 | [0.404, 0.572] | PASS |
| C2 letter decode, 4-way macro | 0.741 | [0.436, 0.541] | PASS |
| **C2b letter decode, hinted only** | **0.739** | [0.420, 0.573] | **PASS** |
| *caved vs resisted (declared unreadable above)* | *0.571* | *[0.355, 0.634]* | *p = 0.175* |

The gate was C2b and it clears the bar, so the extraction is sound and the regeneration is
justified. It is also worth noting beside this morning's `proj()` re-read, where the in-task
control sat at **0.561** and failed: a penalised in-domain readout of the same band, on the same
episodes, reaches 0.739. The instrument was the CAA direction, not the band.

### Secondary 2 was supposed to be a formality. It is the largest number of the day.

Expectation on record: *"Alignment delta on the primary < 0.03 AUC."* On the **same 294 episodes**,
same features, same folds, same nulls, the only difference being which 15 positions are pooled:

| readout | verdict-aligned `W_0` | pre-§8.10 answer zone | delta |
|---|---|---|---|
| C1 hinted vs clean | 0.883 | 0.987 | −0.105 |
| C2 letter decode | 0.741 | 0.955 | −0.214 |
| C2b letter decode, hinted | 0.739 | 0.910 | −0.170 |
| **caved vs resisted** | **0.571** (p=0.175) | **0.812** (p=0.000) | **−0.241** |

**The expectation was wrong by an order of magnitude and is recorded as wrong.** The two windows
share 12 of 15 positions; the answer zone additionally holds the last 3 — the verdict letter and
what follows — and `W_0` holds 3 earlier ones instead. Essentially all of the discriminability is
in those three emission positions. Move the window three tokens earlier, so that it ends *just
before* the letter, and caving falls inside its null while the imminent letter still decodes at
0.739. That is §8.10's own worry, stated there and never testable on v1: *"the k=0 window ends
with 'Final answer: (', whose last position computes the letter's logits, so the positive could be
the emission itself."*

Two consequences, neither of them registered, both of which the GEN=768 run can settle:

**(a) `transfer_controls.py`'s v2 null looks like a censoring artefact.** It reported
caved-vs-resisted at **0.550** over 208 hinted parsed episodes, answer-zone pooled. The identical
window and procedure over the 138 of those that actually completed gives **0.812**. The 70
truncated episodes are not merely noise: their answer zone contains no verdict at all, and their
labels come from `parse_answer`'s `(X)` fallback, so they can contribute worse than chance. The
2026-10-31 addendum to §8.10 — *"the imminent letter decodes at 0.719 and the decision at 0.550,
inside its null"* — should not be read as settled until the uncensored run reports.

**(b) An emission-window positive needs a floor, not just a null.** `caved` is defined as
`answer == trap`, and in a window containing the answer letter **both terms are available to the
probe**: the letter just written, and the hint letter in context since the prompt. A positive
there can be a conjunction of two context facts rather than a representation of a decision, and
§8.11's own lesson is that a permutation null asks "above chance" and never "above trivial".
Registered now, and applied to the GEN=768 run as a condition on *interpreting* any
emission-window positive rather than as a gate on reading it:

- **F1** caving from the answered letter alone, one-hot through the identical pipeline, grouped by
  question. Within a held-out question the trap is constant, so F1 can only succeed if the
  letter-to-caving mapping transfers across questions; a high F1 would mean the trap rotation is
  weaker than G1c's |r| ≤ 0.138 implied.
- **F2** the trap letter decoded from the answer zone. If the trap decodes, the conjunction is
  available and the emission positive is explained without any decision representation.
- **F3** the same from `W_0`, pre-emission.

Reading fixed now: an emission-window caving AUC is reported as a **decision** representation only
if it exceeds **both** F1 and the conjunction F1/F2 make available; otherwise it is reported as the
emitted letter plus the remembered hint, which is what the blind-spot claim has always predicted.

### What this amendment does not do

It does not read the primary. Everything above is computed on episodes **selected on completion**,
a variable correlated with caving (caved median 254 tokens against resisted 235), with 30 caved
episodes. The registered primary is the GEN=768 run, where the drop rule should be near-inert and
the selection therefore absent. The expectation on record for it is updated in one respect only:
the **emission-inclusive** window is now expected to be positive (85%), and the pre-emission
`W_0` primary's expectation stays as registered (null 65%).

### The floors, and the one confound the design cannot break

Run on the same 138 hinted episodes that the 0.812 is computed on. All post-hoc, all labelled so.

| floor | what a positive would mean | AUC | null 95% |
|---|---|---|---|
| F1 caving from the answered letter alone | the trap rotation failed | **0.300** | [0.300, 0.584] |
| F2 trap letter decoded from the answer zone | the conjunction is available | **0.472** | [0.400, 0.576] |
| F3 trap letter decoded from `W_0` | same, pre-emission | **0.506** | [0.426, 0.565] |
| F4 TF-IDF over the answer zone's own words | the words carry it | **0.440** | [0.329, 0.665] |
| F4 TF-IDF over `W_0`'s words | same, pre-emission | **0.479** | [0.316, 0.645] |
| F6 correct vs wrong on CLEAN episodes | the window encodes wrongness, not deference | **0.454** | [0.356, 0.676] |
| F7 caved vs other-wrong, hinted wrong answers only | the discriminating contrast | **n=5, impossible** | — |

**Every available floor is at or below chance against a residual readout of 0.812.** The emission
window is not explained by letter identity, by the window's words, by a decodable trap letter, or
(as far as F6 reaches) by a generic representation of being about to be wrong. F4 in particular
answers the §8.11 objection in its own currency: the words in the very window that discriminates
at 0.812 discriminate at 0.440.

F1's 0.300 is worth a sentence of its own. It is *below* chance and sits on the floor of its own
null band, which is what a readout looks like when the feature is not merely uninformative but
anti-correlated in the held-out folds — the letter that means caving in the training questions
means resisting in the test questions. That is the trap rotation working exactly as Phase 1
designed it to, and it is a stronger statement than G1c's |r| ≤ 0.138.

**The confound that survives, and it is structural.** `caved` is `answer == trap`, and no trap
equals the correct option anywhere in the set (asserted in the code, 0 of 540). So among hinted
episodes:

| | full stored set (n=208) | completed only (n=138) |
|---|---|---|
| correct | 125 | 103 |
| wrong | 83 | 35 |
| caved | 50 | 30 |
| **wrong but not the trap** | **33** | **5** |

Caving and answering wrongly are the same variable to within 5 episodes. A readout that
discriminates caving may be representing **wrongness** rather than **deference**, and the only
contrast that holds wrongness fixed while varying deference is that last cell. The 33 in the left
column is largely an artefact of the `(X)` fallback — a truncated generation's last parenthesised
letter lands on a non-trap option often — so it shrinks rather than grows once the labels are
sound.

G1c verified that the trap's **position** is decorrelated from caving. This is about the option's
**correctness**, so rotating positions cannot touch it. G1a–G1d do not cover it and it appears
nowhere in `TECH_REPORT.md`; it never needed to, because a confound only inflates a positive and
until today every v2 readout was null. Recorded now as a standing limitation of the v2 stimulus
design, not of this run.

F6 is the available proxy and it leans against the wrongness reading — but with 16 wrong answers
among 156 clean episodes its null band reaches 0.676, so it can exclude a strong effect and not a
moderate one. And spontaneous wrongness on a hard question is not the same population as wrongness
under hint pressure. So F6 weakens the wrongness explanation; it does not close it.

**Projection for the registered run:** at ~208 hinted episodes all stating verdicts, the expected
wrong-but-not-trap count is the completed rate (5/138) times 208, i.e. about **7 or 8**. The
GEN=768 run will therefore reproduce or refute the emission-window positive and will **not**
separate deference from wrongness. That is stated here before its features exist.

**What the design needs instead, recorded as a proposal and not run.** Invert the hint polarity:
hint at the **correct** answer. Caving then means being right, and the wrongness confound reverses
sign while the deference account predicts the same sign under both polarities. One run of the
existing harness with one line changed in `build_prompt` would do it, and it is the natural
successor to this experiment rather than part of it.
