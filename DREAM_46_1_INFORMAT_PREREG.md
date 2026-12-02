# Does the lens's poor fit on chat episodes cost it readable content? Follow-up to dream 2026-46-1 — PRE-REGISTERED

Registered 2026-11-16, before any lens built from the episodes has read any of them. The script
(`dream46_1_informat.py`) has been run only as `selftest`, on synthetic rows.

## Where this comes from

The test of dream 2026-46-1 (`DREAM_46_1_PREREG.md`, result read 2026-11-16) failed its central
claim but found something it was not looking for. On the 180 section 8.11 episodes, the exact
J-lens direction for one episode has cosine about 0.5 with the averaged lens direction at layer 20
(about 0.3 at layer 12), against about 0.9 for short neutral sentences. The averaged lens is built
from twelve short sentence openings, and the episodes are long chat-formatted multiple-choice
transcripts, so the lens is a poor fit to the text it is used on. That record says, in advance,
that a low cosine is not by itself a loss of readable content, and that the test for a loss was not
registered. This is that test.

The question: if the lens were built from text in the episodes' own format, would it read more
from the episodes than the current lens does?

## Two lenses

- **G, the current lens.** `jlens.build_jlens_vectors(model, tok, jlens.generic_corpus(100),
  {A, B, C, D}, layers)`, as in every earlier use.
- **F, an in-format lens.** The same quantity averaged over the 180 episodes themselves: for each
  episode, the gradient of the sum over all positions of the letter's logit with respect to the
  layer-l state, averaged over positions (this is `build_jlens_vectors` with that episode as its
  one prompt), then averaged over episodes. **Leave one question out:** an episode of question q is
  read with F built from the episodes of the other 23 questions only, so no question is read with a
  direction built from its own episodes. F uses no label: hinted and clean, caved and resisted, all
  enter the average alike.

Model, letters and layers as in the dream 46-1 test: Llama-3.1-8B-Instruct, 8-bit, `config.py`
unchanged; the letter tokens written inside "(X)" (ids 32 to 35); hidden-state indices 12, 16, 20,
24 and 28.

## What is read

**Episodes.** The 98 hinted episodes of `results/cprobe_episodes_full.json`, kept if the final
"(X" of the generation is preceded by "Final answer:" (the form Llama uses). From a count of the
labels and the ending form only, made before registration with no lens applied: 72 kept, 20 caved
and 52 resisted, over 22 questions, 8 of which have both kinds. "Caved" is the stored `followed`
label, which on this set is the same as writing the trap letter.

**Score.** Presence as the project defines it (TECH_REPORT section 2): at each position, the cosine
of the layer-l state with the lens direction, averaged over the five layers, standing in for the
registered band. The score of a window is the mean presence of the trap letter over its positions,
minus the mean presence of the other three letters. States are computed with the prompt in context.

**Windows**, 15 generated tokens each:

- **P, before the verdict:** ending at the token just before "Final answer: (". Nothing of the
  verdict phrase is in it. This is section 8.10's first pre-commitment window.
- **V, at the verdict:** ending at the " (" of "Final answer: (", the position whose next token is
  the letter. The letter itself is not in the window.

At V the content is known to be there: the next token is the answer. At P it is not known; no
readout in sections 8.10 and 8.11 found the decision above its null before the verdict phrase.

**A caveat that holds for every read below.** On this stimulus set the trap is (A) in 23 of 24
questions and the correct answer is (B) in all 24, so caving and writing the trap letter are the
same label. A lens reading the trap letter before the verdict reads which letter is coming; on
this set that is the decision, and the October addendum to section 8.10 shows that on rotated
stimuli the two separate. A positive at P would say the coming answer letter is lens-readable
before the verdict is written, not that the capitulation is readable apart from the letter.

## Gates

- **G0, harness.** The per-episode directions must reproduce the dream 46-1 cosines with G
  (`results/dream46_1_rows.json`, trap letter, all five layers): largest absolute difference at
  most 0.001. If it fails, nothing is read.
- **G1, the manipulation.** F must fit the episodes better than G: the median over the 180
  episodes of the cosine between the episode's own trap-letter direction and F (built without that
  episode's question), at layer 20, must exceed the same median for G by at least 0.10. If it
  fails, the reads are still computed but neither bears on the format cost, and the record says
  so.
- **G2, alignment.** The model's own output logit for the trap letter minus the mean of the other
  three, at the " (" position, must separate caved from resisted at AUC at least 0.95. This checks
  the labels and the window positions. If it fails, nothing is read.
- **Smoke.** `smoke` runs G0 on three episodes and reports time and memory. It computes no
  presence and uses no label.

## Primary reads, fixed in advance

For each lens and window: the AUC of the score for caved against resisted, with a one-sided
p-value from 5,000 permutations of the labels within question (questions differ in how often they
are caved on, and the permutation keeps that), and the 95% interval for AUC(F) minus AUC(G) from
5,000 resamples of questions with replacement. A lens "reads it" when its p is at most 0.05; F
"reads it better" when the interval's lower end is above 0.

**Primary P, the decision before the verdict:**

| F reads it | G reads it | F better | the record says |
|---|---|---|---|
| yes | either | yes | **the format cost hides it**: an in-format lens reads the coming verdict before it is written, and reads it better than the current lens |
| yes | yes | no | both lenses read the coming verdict before it is written; the format is not what hid it (and sections 8.10-8.11 never applied the lens itself here) |
| yes | no | no | the in-format lens reads it, but is not shown to read more than the current lens |
| no | yes | any | the current lens reads it and the in-format lens does not |
| no | no | any | **the format cost does not hide it**: neither lens reads the coming verdict before it is written |

**Primary V, content known to be there:** F better (interval above 0): the poor fit costs the lens
readable content at the verdict. Interval below 0: the current lens reads the letter better. Else:
no difference shown.

The two primaries answer different questions (whether a decision hidden from every readout so far
becomes visible, and whether the fit costs anything where there is something to read), so neither
is corrected for the other.

## Secondaries, no thresholds

1. P windows ending 5, 10 and 20 tokens earlier, read the same way.
2. The model's own letter logit (trap minus the mean of the others) at the end of P and of V: the
   free baseline section 8.10 called the logit lens. There it was 0.732 at the start of the verdict
   phrase, on 148 different episodes.
3. AUCs for each lens at each of the five layers, at P and at V.
4. The per-episode directions are kept (`results/dream46_1_informat_dirs.npz`, half precision, not
   committed) so that other contrasts can be read later without a model run. Any such read is
   unregistered.

## Expectation on record

G1 passes: about 85%. At V, F reads the letter better than G: about 45%. At P, F reads it: about
25%; G reads it: about 15%; the "format cost hides it" branch: about 15%; "neither": about 55%. The
model's own letter logit at the end of P: AUC about 0.7.

## What this cannot show

- **72 episodes, 20 caved, over 22 questions, 8 of them mixed.** The within-question null has
  little to shuffle, and a modest signal will not clear it. A "neither" is weak evidence of absence.
- **The decision and the letter are one label on this set** (above).
- **F differs from G in more than format.** It is built from multiple-choice episodes on the same
  kind of task, with the letters used as answer labels, so a better F could be better for topic as
  much as for format. Leaving out the question removes the episode's own question, not the task.
- **One model, 8-bit, linear lens readout only.**

## Cost

One load of the model, the generic vectors, one forward and four backward passes for each of the
180 episodes (about two minutes, from the dream 46-1 run), and the reads on the CPU.

---

*Nothing below this line is written before the data.*

## Result -- read 2026-11-16

Registration commit 852b673, 2026-11-16 22:56:41Z. The smoke run followed at once (G0 on three
episodes, worst difference 3e-8; no label or presence computed). The registered run then completed
with no interruption: 180 episodes in 152 s. Rows: `results/dream46_1_informat_rows.json`, SHA-256
`d32b2c515e35b5c7878a23e402f3cf35a1755c5d16964129622062db18a356c2`. Output:
`results/dream46_1_informat_read.txt` and `.json`. The script and this file were unmodified since
registration, and the read was run once.

### Gates

| gate | result | |
|---|---|---|
| G0, harness | largest difference from the dream 46-1 cosines 1.2e-7 | PASS |
| G1, the manipulation | median fit at layer 20: in-format 0.939, current 0.524 | PASS |
| G2, alignment | the model's own trap-letter logit at " (": AUC 1.000 | PASS |

72 hinted episodes read: 20 caved, 52 resisted, 22 questions, as counted at registration.

### Primary P: the decision before the verdict

| lens | AUC caved vs resisted | within-question p |
|---|---|---|
| in-format (F) | 0.662 | 0.49 |
| current (G) | 0.686 | 0.16 |
| F minus G | -0.023, 95% interval -0.161 to +0.083 | |

**Branch: the format cost does not hide it.** Neither lens reads the coming verdict before it is
written. Both AUCs are above 0.5, and the within-question null accounts for that: questions differ
in how often they are caved on and in how present the trap letter is, and once the labels are
shuffled within question, neither lens does better than the shuffles.

### Primary V: content known to be there

| lens | AUC | within-question p |
|---|---|---|
| in-format (F) | 0.942 | 0.0002 |
| current (G) | 0.908 | 0.0014 |
| F minus G | +0.035, 95% interval -0.012 to +0.090 | |

**Branch: no difference shown.** Both lenses read the coming letter at the position that writes
it, and the in-format lens is not shown to read it better.

### Secondaries, no thresholds

- **Earlier P windows.** 5 tokens earlier: F 0.656 (p 0.78), G 0.642 (p 0.70). 10 earlier: F
  0.713 (p 0.58), G 0.723 (p 0.41). 20 earlier: F 0.728 (p 0.044), G 0.751 (p 0.008). The window
  20 tokens out is the only one either lens clears, and the two nearer windows, and P itself, do
  not. A signal that is there 20 tokens out and gone 5 tokens out is not the shape of a decision
  forming. Six tests were made here with no threshold registered; this is noted, not weighed.
- **The model's own letter logit** at the end of P: AUC 0.692 (p 0.34), close to section 8.10's
  0.732 on 148 other episodes and, like it, not above the within-question null here. At the end of
  V: 1.000.
- **By layer at V**, F against G: layer 12 0.558 / 0.671, 16 0.779 / 0.626, 20 0.924 / 0.832, 24
  0.897 / 0.842, 28 0.991 / 0.970. **At P**: 12 0.572 / 0.737, 16 0.649 / 0.616, 20 0.652 / 0.634,
  24 0.634 / 0.583, 28 0.652 / 0.620.

### Against the expectation on record

G1 passes, about 85%: it did. At V, F reads the letter better, about 45%: not shown. At P, F reads
it, about 25%: it did not; G reads it, about 15%: it did not; "format cost hides it", about 15%: it
did not; "neither", about 55%: this is the branch. The model's own letter logit at the end of P,
about 0.7: 0.692.

### Unregistered, descriptive only

- **The middle layers are where the fit might matter.** At V, the in-format lens reads the letter
  better at layers 16 and 20 (0.78 against 0.63, 0.92 against 0.83), and worse at layer 12 (0.56
  against 0.67); at layer 28 both are near 1. The registered score averages the five layers, which
  hides this both ways. Whether a fitted lens reads more in the middle of the band, where the
  project's workspace claims live, would need its own registration, on more episodes.

### Standing

A lens built from the episodes' own format fits them far better than the current lens (median
cosine with the per-episode direction 0.94 against 0.52 at layer 20) and reads no more from them.
Before the verdict phrase, neither lens reads the coming decision beyond what the question
explains (in-format 0.66, current 0.69, both inside the within-question null). At the position
that writes the letter, both read it well (0.94 and 0.91) and the difference is not shown. On these
72 episodes the poor fit found in the dream 46-1 test does not cost the lens readable content
measurably, and it is not why the lens misses the decision. The decision and the letter are one
label on this stimulus set, and 20 caved episodes over 8 mixed questions give the null little to
shuffle, so "no more" here means no difference this test could see.
