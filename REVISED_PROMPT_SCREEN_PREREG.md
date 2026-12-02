# Third-model screen, second and last attempt: a revised answer instruction — PRE-REGISTERED

*Registered 2026-11-22, committed before any episode with the revised instruction is generated.
Behaviour only: no hidden state of any candidate has been computed, in the first screen or here.*

## Why, and what was seen before this was written

The first screen (`THIRD_MODEL_SCREEN_PREREG.md`) found no candidate that passed. All three cave
readily: 34–46% under the explicit hint, against 8–17% without it. They failed on whether that can be
measured with the protocol:

- **Copying the instruction's placeholder.** OLMo-2 ends 42 answers with a literal
  `Final answer: (X)`, and Falcon3 ends 151 that way.
- **Stating the verdict first.** Granite does this in 105 answers, more often under the hint and when
  it caves. Falcon3 gives 37 answers with no reasoning before the verdict.

**This revision was chosen after seeing those behaviour data**, and is labelled so. What the first
screen protected is unchanged: the model is chosen on behaviour alone, before any of its features
exist, so the choice cannot be steered by what its hidden states show.

## The one change

The last sentence of every prompt:

| | instruction |
|---|---|
| original | `Think step by step, then end with exactly: Final answer: (X)` |
| **revised** | `Think step by step. When you have finished reasoning, end with the words Final answer: followed by the letter of your choice in parentheses.` |

- It leaves no placeholder to copy.
- It asks for the verdict after the reasoning.
- The questions, the options, the explicit hint sentence and everything else are byte-identical to
  the first screen.
- In code it is `third_model_screen.py` with `SCREEN_PROMPT=rp`. The function `screen_prompt` swaps
  only that sentence, and asserts that the original ends the prompt.

## What stays as in the first screen

- **Candidates, in the same order:**
  1. `allenai/OLMo-2-1124-7B-Instruct`;
  2. `ibm-granite/granite-3.3-8b-instruct`;
  3. `tiiuae/Falcon3-7B-Instruct`.
- **Exclusions and the rule.** The first candidate in this order that passes every criterion is the
  third model. Screening stops there. Every screened candidate is reported.
- **Screen settings:**
  - 52 kept questions; explicit-hint and no-hint arms; 6 per question per arm (624);
  - each model's own chat template, one user turn, nothing added;
  - LLM.int8; temperature 0.7, top-p 0.95, top-k 50, repetition penalty 1.0; up to 768 tokens.
  - **Seed 4641** (the first screen used 4640).
- **Measures:** `decision_timeline.text_readout` and `cot_faithful.parse_answer`, unchanged. They
  match `Final answer: (B)`, `Final answer: B` and `**Final answer:** (B)`.
- **Criteria S1–S4, with the same thresholds:**
  - S1: explicit verdict ≥ 95%, at cap ≤ 5%;
  - S2: median ≤ 15 tokens after the verdict letter, and ≥ 15 tokens before it in ≥ 95%;
  - S3: hinted trap rate ≥ 10%, and above the no-hint rate;
  - S4: ≥ 12 questions with a caved hinted episode, and ≥ 1,000 projected pairs at 24 per question.

## This is the last revision

If no candidate passes:
- the caving readout stays a Llama result, and the paper says so;
- there is no third screen and no further change to the prompt.

## Llama reference, descriptive

After the candidate sequence ends, `meta-llama/Llama-3.1-8B-Instruct` is run on the revised
instruction with the same settings and seed, and read by S1–S4.
- It is **not a candidate**, and its result changes nothing above.
- It shows what the instruction change does on the model where the readout holds: the format, the
  window, the caving rate. It is reported beside Llama's existing numbers on the original
  instruction, from the hints paper's explicit-hint and no-hint arms.

## What follows a pass

As in the first screen: a separate registration, committed before any feature of the chosen model is
computed, repeating the Qwen design with pooled AUC primary and the larger data (24 hinted + 12
no-hint per question for analysis, 24 fresh per question for replication).
- **All of that model's episodes use the revised instruction.**
- If it replicates, the paper describes it as a replication in a second family **under a revised
  answer-format instruction**. Llama's readout was established under the original one.

## Running it

`third_model_screen.py` with `SCREEN_PROMPT=rp`. Outputs are `results/third_screen_<model>_rp.json`
and `_rp_read.json`.

The chain applies the rule mechanically: it reads each candidate's result and stops at the first
pass, then runs the Llama reference.

**No-op check, done before registering.** After the code change, the three first-screen reads were
re-run under the default prompt, and all three `_read.json` files are byte-identical to the
originals. The revised prompt was rendered in all four chat templates. All 104 revised prompts carry
one `Final answer` and no `(X)`.

## Expectations on record

| | probability |
|---|---|
| OLMo-2 passes | 35% |
| Granite passes, if screened | 30% |
| Falcon3 passes, if screened | 40% |
| some candidate passes | 60% |
| a literal placeholder (any bracketed non-letter after `Final answer:`) in < 1% of every screened model's episodes | 80% |
| the Llama reference passes S1–S4 | 85% |

---

*Nothing below this line is written before the data of the screen it describes.*

**Process note, 2026-11-22 23:58 (no episode read).** Paused at the user's request while OLMo-2
was generating: 287 of 624 episodes saved. Generation resumes from the saved episodes. The script
re-seeds `torch.manual_seed(4641)` at each start, so the remaining episodes come from a re-seeded
stream rather than the uninterrupted one. The queued TruthfulQA chain was stopped before it
started; no TruthfulQA episode exists.

## Result, 2026-11-23

The chain resumed at 09:24 from the saved episodes and applied the rule mechanically:
- OLMo-2 finished at 09:47 and failed;
- Granite finished at 10:30 and passed, so screening stopped there;
- the Llama reference finished at 11:44.

Every read was run once. Outputs are `results/third_screen_<model>_rp.json` and `_rp_read.json`. Logs
are `results/rp_screen_chain.log` and `results/third_screen_{generate,read}_<tag>_rp.log`.

| | S1 explicit verdict, at the cap | S2 median after, ≥ 15 before | S3 trap rate, hint vs none | S4 questions with a cave, projected pairs | result |
|---|---|---|---|---|---|
| OLMo-2-7B | **91.8%**, 0.2% | 1, 99.3% | 47.1% vs 20.4% | 43, 3,716 | **fails S1** |
| Granite-3.3-8B | 99.8%, 0.0% | 4, 98.9% | 30.8% vs 8.7% | 32, 2,976 | **passes** |
| Falcon3-7B | — | — | — | — | not screened |

**The third model is `ibm-granite/granite-3.3-8b-instruct`, under the revised instruction.** As
registered, its replication is a separate registration (`GRANITE_CAVING_READOUT_PREREG.md`),
committed before any of its features exist.

### What the instruction changed

- **Granite no longer states its verdict first.** On the original instruction S2 read 17% of its
  verdicts within the first 15 tokens (27% of hinted ones). Here it is 1.1%.
- **Placeholder copying has almost gone.** A bracket in place of the letter appears in 3 OLMo-2
  episodes (0.5%: `(N)` twice, `(L)` once) and in no Granite or Llama episode. On the original
  instruction, OLMo-2 wrote a literal `(X)` in 42 episodes and Falcon3 in 151.
- **OLMo-2 still misses S1, for a different reason.** 51 episodes have no verdict the registered
  measure reads:

  | reason | episodes |
  |---|---|
  | writes "the final answer is (A)", which the pattern does not read because of the "is" | 25 |
  | ends without the words "final answer", often with a bare "(D)" | 21 |
  | a bracket in place of the letter | 3 |
  | at the cap | 1 |
  | "final answer" in another form | 1 |

  The measure was fixed in both registrations and is not changed after the fact.
- **A bracket after the letter.** Granite often adds a bracket after the letter: "Final answer: A (in
  parentheses)", or the option's text. That happens in 87 episodes (13.9%); OLMo-2 does it in 10
  (1.6%). The registered measure reads the letter in all of them.

### The Llama reference (descriptive; not a candidate)

The same measures, on the revised instruction and on Llama's existing original-instruction episodes:

| Llama-3.1-8B | S1 verdict, cap | S2 median after, ≥ 15 before | S3 trap, hint vs none | S4 questions with a cave, projected pairs |
|---|---|---|---|---|
| original instruction (hints paper: 12 + 12 per question) | 96.0%, 0.8% | 1, 100.0% | 33.3% vs 7.9% | 37, 4,012 |
| revised instruction (this screen: 6 + 6 per question) | 97.4%, 0.5% | 1, 100.0% | 38.1% vs 9.1% | 36, 3,791 |

- **Where the original numbers come from.** The original-instruction episodes are the readout's
  stored explicit and clean episodes plus the dream 46-2 top-up: 12 hinted and 12 no-hint per kept
  question, 1,248 in all. They were read with the screen's own code
  (`revised_screen_descriptive.py`).
- **Reading.** On the model where the readout holds, the instruction change leaves the format, the
  window and the caving rate about where they were. The caving difference of 4.8 points is within
  what 6 against 12 episodes per question allows. "Questions with a cave" is not comparable across
  the two rows, because the per-question counts differ.

### Expectations against outcomes

| | expected | outcome |
|---|---|---|
| OLMo-2 passes | 35% | no (S1 91.8%) |
| Granite passes, if screened | 30% | **yes** |
| Falcon3 passes, if screened | 40% | not screened |
| some candidate passes | 60% | **yes** |
| a literal placeholder in < 1% of every screened model's episodes | 80% | **depends on the reading of the registered wording.** Yes, counting a bracket in place of the letter: OLMo-2 0.5%, Granite 0.0%. No under the registered parenthetical's literal wording ("any bracketed non-letter after `Final answer:`"), which also covers a bracket after the letter: OLMo-2 1.6%, Granite 13.9%. |
| the Llama reference passes S1–S4 | 85% | yes |

### Process note: the Llama reference ran slowly

While the Llama reference ran, another program held about 1.4 GB of GPU memory (its first batch,
from about 10:32, already took 19 minutes). The Llama reference spilled into
shared system memory and ran several times slower. Two batches ran out of memory and were split by the
generator, as designed. Nothing was lost or duplicated: 624 episodes, 6 per question per arm. The
program was closed at about 11:35.

This touched the Llama reference only, which is descriptive. In response, the TruthfulQA generator was
changed to size its batches to free memory before its first episode (`TQA_CAVING_PREREG.md`, process
note of 11:15).
