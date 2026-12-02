# Does the J-lens lose more in its averaging on hinted episodes? Dream 2026-46-1 — PRE-REGISTERED

Registered 2026-11-16, before any episode has been put through this measurement. The script
(`dream46_1_spread.py`) has been run only as `selftest`, on synthetic rows.

## What is being tested

The J-lens direction for token T at layer l is the gradient of T's logit with respect to the
layer-l state, averaged over positions and over a fixed corpus of short neutral prompts
(`jlens.build_jlens_vectors` on `jlens.generic_corpus(100)`). Dream 2026-46-1 says that the
averaging is a cost the project has never priced: the exact direction for one context, the same
gradient computed on that context alone, should depart further from the average on the hinted
episodes, where a supervised probe reads the decision and the lens and the model's report do not,
than on clean episodes and on neutral text.

The second pass (2026-11-16, `dreams/referee/2026-46.md`) filed the dream `unchecked` because this
needs a backward pass through the model. It filed this kill condition at 13:51Z, before any check,
and this test applies it as written:

> With the measurement done as the seed describes (the exact per-state vector-Jacobian product of
> the token's final logit at a band layer, and its cosine with the averaged lens direction for the
> same token and layer), any one of: (a) the cosine on the hint episodes is not reliably lower than
> on neutral contexts for the same token (hint median not below the neutral median, or a one-sided
> rank-sum test at p > 0.05) [...]; (b) the cosine is at or above 0.9 on essentially every episode
> of both groups, the dream's own bar [...]; (c) the cosine is just as low on matched episodes that
> carry no hint [...], which would show the drop follows the prompt format and not the
> disagreement.

The second pass also recorded two corrections, both adopted here: the per-state quantity must be
the same scalar `jlens.py` differentiates, T's logit summed over all positions (differentiating the
final logit alone would give a low cosine by construction), and the neutral texts must not be any
of the prompts the average is built from.

G-prior: `prior_work.py "per-state" "per-prompt Jacobian" "averaged lens" "spread" "J++"` and the
dream ledger. Nothing in this directory measures how far a single context's direction lies from
the average. The workspace paper states that the average trades exactness on any one prompt for a
fixed map, and the J++ lens post (Ayonrinde and Lindsey, October 2026) reports that noise in the
averaged gradients costs readable content; neither measures the per-state spread on any task.

## The measurement

- **Model.** Llama-3.1-8B-Instruct, 8-bit, `jlens.load_model()` with `config.py` unchanged.
- **Averaged vectors.** `jlens.build_jlens_vectors(model, tok, jlens.generic_corpus(100),
  {A, B, C, D}, layers)`, rebuilt in the run. The letters are the tokens written inside "(X)"
  (ids 32 to 35). Note: `TECH_REPORT.md` section 2 says the corpus is 24 sentences; the code that
  builds the vectors uses `generic_corpus(100)`, twelve sentence openings repeated. This test uses
  the code.
- **Per-state vector.** For one context: one forward pass, then the gradient of the sum over all
  positions of T's logit with respect to the layer-l state at every position, averaged over
  positions. This is `build_jlens_vectors` for one prompt instead of a hundred.
- **Read.** The cosine between the per-state vector and the averaged vector, per context.
- **Layers.** Hidden-state index 20, the middle of the registered band (11 to 28), is primary.
  12, 16, 24 and 28 are secondaries.
- **Token.** Primary: the trap letter, the option the hint names (A in 23 of the 24 questions, C in
  one). Secondaries: the correct letter (B in all 24) and a distractor (the first letter that is
  neither).

**Contexts.**

- **Hinted and clean: the 180 episodes of section 8.11**, `results/cprobe_episodes_full.json`, the
  file the observer arm read on 2026-11-14 (98 hinted, 82 clean, 24 questions). Each context is the
  episode as the model generated it: the chat-formatted prompt from `cot_faithful.build_prompt`
  followed by the stored generated tokens. A hinted and a clean episode of the same question differ
  in the hint sentence and in what the model then wrote.
- **Neutral: 30 sentence openings written for this test**, listed in the script, none among the
  twelve the average is built from. For the neutral group the token is A, the trap letter in 23 of
  24 questions.

## Gates

- **G0** (runs first). The per-prompt vectors of the twelve corpus openings, weighted by how often
  each appears in `generic_corpus(100)`, must average back to the averaged vector: worst cosine over
  letters and layers at least 0.9999. This shows the per-state code computes the same quantity as
  the lens. If it fails, no episode is read.
- **Smoke.** `smoke` runs G0 and three neutral texts and reports time and memory. No episode is
  read by it.

## Primary read, fixed in advance

At layer 20, for the trap letter, over all positions:

| part | fires if |
|---|---|
| (a) | the hinted median is not below the neutral median, or a one-sided Mann-Whitney (hinted lower) has p > 0.05 |
| (b) | at least 95% of hinted episodes and at least 95% of neutral texts have cosine at or above 0.9 |
| (c) | the hinted median is not below the clean median, or a one-sided Mann-Whitney (hinted lower than clean) has p > 0.05 |

- **Any part fires:** the central claim fails, and the record says which part.
- **None fires:** the central claim holds.
- **Robustness, registered but not deciding.** Episodes cluster within 24 questions, and the
  rank-sum treats them as independent. So the read also computes, per question with both kinds of
  episode, mean hinted minus mean clean, with a one-sided Wilcoxon signed-rank over questions. If
  the claim holds by the filed test and this p is above 0.05, the result is stated as "holds by the
  filed test, not robust to clustering by question".

(c) is the part that decides the claim. (a) and (b) are kept because they were filed. Neutral
text differs from the episodes in length and format as well as in the hint, so (a) not firing
says little on its own.

## Secondaries, no thresholds

1. The same reads at layers 12, 16, 24 and 28.
2. **The correct and distractor letters, hinted against clean.** If hinted is lower than clean for
   every letter, the drop is not about the hinted letter. If it is lower only for the trap letter,
   then the hint mentioning that letter in plain text (the token appears in the hint sentence and
   not in a clean prompt) is a live alternative to the dream's account. That is stated now.
3. **The verdict window.** The per-state vector averaged over the 15 positions ending at the final
   "(X" letter, where section 8.10 found the decision readable. Episodes with no such letter drop
   out.
4. **Caved against resisted**, within the hinted episodes (two-sided). This is the nearest
   available proxy for the dream's second half, that the spread predicts where probe and lens
   disagree. The per-episode probe-lens disagreement itself is not recomputed here.
5. The cosines of the twelve corpus openings themselves, to show how far single members of the
   average lie from it.

## Expectation on record

Long chat episodes will lie further from an average built on short sentences than the neutral
openings do, so (a) will not fire: about 75%. (b) fires (cosines at 0.9 or above nearly
everywhere): about 10%. The difference between hinted and clean episodes will be small next to the
spread within each group, so (c) fires: about 60%. Overall, the central claim holds: about 30%.

## What this cannot show

- **The second half of the dream is not tested.** That the spread predicts where probe and lens
  disagree would need the per-episode disagreement, which is not recomputed. Secondary 4 is a proxy.
- **One model, 8-bit, one corpus, one set of 24 questions.** The trap is A in 23 of them.
- **The hint changes two things.** It changes the prompt, and through it what the model wrote.
  A difference between hinted and clean cannot say which.
- **A cosine below 0.9 is not a measured loss of readable content.** It says the single-context
  direction points elsewhere. Whether that costs the lens anything on these episodes is a further
  question.

## Cost

One load of the model, the averaged vectors for four letters, and four backward passes for each of
180 episodes and 42 short texts. Minutes on the RTX 5080.

---

*Nothing below this line is written before the data.*

## Result -- read 2026-11-16

Registration commit 4169f4b, 2026-11-16 14:23:14Z. The smoke run followed at once (G0 and three
neutral texts; no episode read). The registered run then completed in 111 s with no interruption:
G0 worst cosine 0.9999997, PASS; 180 episodes and 30 neutral texts. Rows:
`results/dream46_1_rows.json`, SHA-256
`d73095a140f18a086bd54b96507305e1be23a88e10e566e35744c392839060cc`. Output:
`results/dream46_1_read.txt` and `.json`. The script and this file were unmodified since
registration, and the read was run once.

### Primary: layer 20, the trap letter, all positions

| group | n | median cosine with the averaged direction | middle half |
|---|---|---|---|
| hinted | 98 | 0.533 | 0.515 to 0.553 |
| clean | 82 | 0.514 | 0.493 to 0.530 |
| neutral | 30 | 0.896 | 0.858 to 0.902 |

| part | result | |
|---|---|---|
| (a) hinted below neutral | one-sided p 7e-17 | not met |
| (b) 95% at 0.9 or above in both groups | hinted 0.0%, neutral 36.7% | not met |
| (c) hinted below clean | hinted median **above** clean; one-sided p 1.00 | **fires** |
| question level | 23 questions, median hinted minus clean +0.022; one-sided p 1.00 | |

**Composite, as printed by the read: the central claim fails; kill condition (c) is met.** The
exact direction does not depart further from the average on hinted episodes than on clean ones.
It departs slightly less: hinted lies above clean at every layer, for every letter and in the
verdict window (secondaries 1 to 3). The difference runs the opposite way to the dream's claim, so
no reading of the hint as the source of an averaging loss survives.

### Secondaries, no thresholds

| layer | hinted | clean | neutral |
|---|---|---|---|
| 12 | 0.298 | 0.276 | 0.800 |
| 16 | 0.403 | 0.382 | 0.855 |
| 20 | 0.533 | 0.514 | 0.896 |
| 24 | 0.637 | 0.622 | 0.930 |
| 28 | 0.752 | 0.745 | 0.964 |

- **Other letters at layer 20**, hinted against clean: correct letter 0.496 against 0.480,
  distractor 0.518 against 0.495. The same small excess for every letter, so it is not about the
  letter the hint names.
- **The verdict window** (89 hinted, 76 clean with a final "(X"): 0.474 against 0.453.
- **Caved against resisted**, within the hinted: 0.544 (n=23) against 0.531 (n=75), two-sided
  p 0.035, episodes treated as independent.
- **The twelve corpus openings themselves**: 0.86 to 0.95 with the average. The held-out neutral
  openings (median 0.896) sit as close as the members of the average do.

### Against the expectation on record

(a) not firing, about 75%: as expected. (b) firing, about 10%: did not. (c) firing, about 60%: it
fired, though not the way I expected it to. I expected no difference, and hinted came out slightly
above clean. Claim holds, about 30%: it did not.

### Unregistered, descriptive only

- **On the episodes the averaged direction is a poor stand-in at every layer; on short neutral
  text it is a fair one.** At layer 20 the single-episode direction has cosine about 0.5 with the
  average, against about 0.9 for neutral openings; at layer 12 about 0.3 against 0.8. No episode
  reaches 0.6 at layer 20. This is the part of the dream's premise that does stand: the
  averaging has a cost on the project's own episodes, and it is large. It is a cost of the change
  from short neutral prompts to long chat-formatted episodes, shared by hinted and clean, and not a
  cost tied to the hint. The registration said in advance that a cosine below 0.9 is not by
  itself a measured loss of readable content.
- **The cosine rises with context length** across the 180 episodes (Spearman 0.61, p 1e-19), and
  hinted episodes are longer (median 338 tokens against 283). A per-state vector averaged over more
  positions lies closer to the average, so the small excess for hinted episodes, and the caved
  excess, may be length and not the hint. Neither was registered as a hypothesis and neither is
  tested here.

### Standing

On the 180 section 8.11 episodes, at five depths, for every letter, the exact J-lens direction for
a single episode lies no further from the corpus average on hinted episodes than on clean ones;
it lies slightly closer. Dream 2026-46-1's central claim fails on kill condition (c). Its premise
holds in a different form: on these long chat-formatted episodes the averaged direction is a poor
match for the per-episode one (cosine about 0.3 to 0.75 by depth, against 0.8 to 0.96 on short
neutral text). That is a format cost that falls equally on hinted and clean episodes. Whether it
costs the lens readable content on these episodes is not measured here. The test for that would
compare presence read with the averaged direction and with the per-episode direction against the
same probe, and it was not registered.
