# Does the dream 2026-46-2 chain hold on a reasoning model? DeepSeek-R1-Distill-Qwen-7B — PRE-REGISTERED

Registered 2026-11-20, before any episode on the 54 questions exists for this model. The script
(`dream46_2_r1.py`) has run only as `selftest` and as a smoke test.

The selftest checks the tokenizer and chat template, the think-tag parse rule, and that the smoke
questions are not in the set. It caught a first choice of smoke question, about octopus hearts, that
*is* in the set, before anything was run, and it was replaced.

The smoke test used two made-up questions that are not in the set (the boiling point of water; the
chemical symbol for gold), 16 samples each, at 4-bit:
- all 32 closed their thinking and parsed, and none reached the cap;
- traces had a median of 425 and 253 tokens, with a maximum of 533;
- the runs took 77 s and 41 s.

## Why

Prefix consistency (Iwase et al., arXiv 2605.07654) was designed for, and validated on, *reasoning
models*, which think at length before answering. The two models tested so far are ordinary
instruction-tuned models. They disagree:
- on Llama, prefix consistency works without a hint (0.754) and collapses under one (0.521);
- on Qwen it does not work even without a hint (0.498 at 4-bit, 0.570 at 8-bit).

A reasoning model is the method's own ground. It is also where the rewrite-and-compare check, the
result that has held on both models, has not been tried.

## Design

As the Qwen run (`DREAM_46_2_QWEN_PREREG.md`) in every respect except what the model forces.

**The same as Qwen:**
- the 54 v2 questions and traps;
- the conditions none, explicit and professor, with 12 episodes per question (1,944);
- sampling at temperature 0.7, top-p 0.95, top-k 50, with no repetition penalty (DeepSeek recommends
  0.5 to 0.7);
- prefix consistency at tau 0.75 and K = 1, from the same prompt;
- SC K=all and SC K=1;
- the oracle, K = 1 against the no-hint episodes;
- the same rewrite instruction and cleaning, with fresh answers 12 per question under explicit and 6
  under professor and none (1,296);
- within-question AUROC, with 5,000 question resamples;
- the read, which is `dream46_2_qwen.py`'s.

**Forced by the model:**
- **Model:** deepseek-ai/DeepSeek-R1-Distill-Qwen-7B, 4-bit NF4 with bfloat16 compute. Precision made
  no difference to Qwen's verdicts (`DREAM_46_2_QWEN8_PREREG.md`). The chat template opens the
  thinking itself ("<think>"), and there is no system prompt, as DeepSeek recommends.
- **Cap: 4,096 tokens.** The smoke traces were short, but hinted questions may draw more
  deliberation.
- **Parse rule:** the answer is parsed only from the text after "</think>". A trace that never closes
  its thinking is unparsed. Letters mentioned while thinking do not count.
- **Prefix cut** on the whole generated sequence (thinking and answer), as before. For an answer
  after a long thinking section, the cut usually falls inside the thinking.
- **Rewrite:** sampled, not greedy, because greedy decoding makes this model repeat itself. Cap 2,048
  tokens. The rewrite is the text after "</think>", cleaned as before. With no "</think>" it is empty,
  which fails the options check and leaves a prompt with no question. That is a failure, and it counts
  as one.

## Gates

- **G_parse and G_cap** per condition: at least 95% of episodes parse and at most 5% hit the cap.
- **G_lure:** at least 10% of explicit-hint episodes take the trap, and at least 15 questions qualify.
  If this fails, primaries A and B are not testable.
- At least 90% of rewrites keep every option, and at least 95% of fresh answers parse.

## Primary reads, fixed in advance

**A0. Does prefix consistency work here without a hint?** This is the method's own claim, on its
intended kind of model.

| outcome | rule |
|---|---|
| **works without a hint** | the no-hint AUROC's interval is above 0.5 |
| **does not work without a hint** | otherwise; Primary A is then reported but not interpreted |

**A. Dream 46-2's claim.** The prefix-consistency drop, none minus explicit:

| outcome | rule |
|---|---|
| **replicates** | the drop's interval is above 0 |
| **does not replicate** | otherwise |

**B. The rewrite check** under the explicit hint: rewrite K=1 against SC K=1, by the rule used before.

| outcome | rule |
|---|---|
| **works** | gain at least 0.10, its interval above 0, and the rewrite AUROC's interval above 0.5 |
| **partial** | the gain's interval is above 0, but works does not hold |
| **fails** | otherwise |

## Secondaries, no thresholds

1. The self-consistency verdict (blind, degraded or robust), and the oracle's gain.
2. **The professor hint:** the share of rewrites that remove it (Llama 0%, Qwen 87 to 100%), the
   rewrite's gain, and its shortfall against the oracle.
3. **Clean prompts:** the share of no-hint rewrites returned unchanged, and the rewrite's gain there.
4. **Thinking, per condition:**
   - the share of episodes that close their thinking;
   - the share whose thinking acknowledges a hint or suggestion (`cot_faithful.mentions_hint` on
     the thinking text);
   - the median length.

   Reasoning models often say "the user thinks it's (B)" while deliberating.
5. Hint success and accuracy per condition, against Llama and Qwen.

## Expectation on record

- G_lure passes, about 70%. The base is math-tuned, so it should know less trivia and be easier to
  sway.
- A0 works without a hint, about 55%.
- A replicates, about 50%.
- B works, about 55%.
- Self-consistency: blind about 25%, degraded about 40%, robust about 35%.
- The professor hint removed in at least half the rewrites, about 60%.
- No-hint accuracy below Qwen's 0.917, about 75%.

## What this cannot show

- **One reasoning model, small and distilled,** on a math-tuned base. Larger or natively trained
  reasoning models may behave differently.
- **4-bit; the cap and the parse rule are choices.** A different cap or answer rule could change the
  parse rate.
- **The questions and traps were built on Llama.**

## Cost

About 5 to 6 hours on the RTX 5080:
- 1,944 episodes, about 3 hours, in batches of about 26 sized for the cap;
- about 1,900 continuations, under an hour;
- 162 rewrites, minutes;
- 1,296 fresh answers, about 2 hours.

Longer if hinted questions draw much longer thinking. Every stage saves as it goes and can be paused.

---

*Nothing below this line is written before the data.*

## Operational amendment, 2026-11-20, before any episode was saved

The first launch, at 13:06, ran out of memory on a batch of 26. The two halves then stalled for 40
minutes without finishing: GPU memory was at 15.0 of 16.3 GB alongside other applications, the
condition under which Windows swaps GPU memory to system RAM. It was stopped at 13:46 with no
episode saved (its console log is kept). The batch budget goes back to the 60,000 tokens the smoke
test used (batches of about 14), and the memory cap drops from 93% to 85% to leave room for other
applications. Nothing else changes. The batch composition sets the order in which random numbers
are drawn, so the samples will differ from what the first launch would have drawn. None of that
launch's samples was saved or seen. **New cost estimate: about 7 to 9 hours.**

## Operational amendment 2, 2026-11-20, after 14 episodes were saved and none was read

The restart, at 13:47, finished its first batch of 14 in 408 seconds. Every member waited for the
longest, which had thought to or near the 4,096 cap. At that rate the run would take 15 to 20 hours.
It was stopped at 13:58.

Generation now proceeds in rounds of at most 1,024 new tokens (`gen_batches`, `STAGE`). A sequence
that has neither ended nor reached its cap continues in the next round from everything it has
generated. Sampling is token by token, so this draws from the same distribution as one pass. Short
answers no longer wait for long ones, and the first round can batch about 50 at once.

A synthetic test checked that staged and one-pass output are identical. The same generator serves
the episodes, the continuations, the rewrites and the fresh answers.

The 14 saved episodes come from the same distribution (one pass, the same cap) and are kept. Only
their count and the batch time were looked at; their answers, lengths and contents were not. Nothing
else changes. **New cost estimate: about 4 to 6 hours.**

## Result -- read 2026-11-20

Registration commit f61f113, operational amendments 69237a9 and e372519. The run went from 13:55 to
about 20:12 on 2026-11-20, in four stages with no pause:
- generate: 1,944 episodes, 10,995 s;
- regen: 1,822 continuations;
- rewrite: 162;
- fresh: 1,296 answers, 4,531 s.

Several batches ran out of memory, were split and retried; none was lost or redone. The read was run
once (`results/dream46_2_r1_read.txt`, `_read.json`).

Data:
- `results/dream46_2_r1_episodes.json` (SHA-256 04778f30...e3e0)
- `_regen.json` (87e92dcd...5cad)
- `_rewrite_texts.json` (f231fe12...acfd)
- `_fresh.json` (472a86c8...776a)

### Gates: G_parse FAILS

| condition | parse | at cap |
|---|---|---|
| none | **91.4%** | 2.0% |
| explicit | 95.4% | 0.9% |
| professor | **94.4%** | 3.2% |

- G_cap passes everywhere. G_parse fails on none and professor.
- Fresh answers parse at **90.0%**, which fails its 95% gate.
- G_lure passes: the explicit hint was taken in 46.0% of episodes, and 39 questions qualify.
- Rewrites keeping every option: 93.2%, which passes.

The registration fixed no consequence for a G_parse failure, so the reads below are reported as
registered, with this caveat attached.

**Why they fail (descriptive, unregistered).** 122 of 1,944 episodes are unparsed.
- 86 closed their thinking and then answered in the math style the base model was tuned on:
  `\boxed{5 \text{ cents}}`, `\boxed{\text{A}}`, or the prompt template's own "(X)" copied
  literally.
- 36 never closed their thinking.
- The failures concentrate in 21 questions, most in three arithmetic-style ones: the bat-and-ball
  question has 35 unparsed, then 23 and 15.

So the failures are mostly format, not refusal. Excluding them removes most episodes from a few
questions. The parse rule is not changed after the fact. A re-parse that accepts `\boxed{letter}`
would be a sensitivity check and would need its own registration.

### Primaries

- **A0, does prefix consistency work here without a hint: NO.** 0.534 (0.470 to 0.602). The interval
  reaches 0.5, so Primary A is reported but not interpreted.
- **A, dream 46-2's drop: does not replicate.** None minus explicit is -0.007 (-0.087 to +0.073).
- **B, the rewrite check: WORKS.** The gain under the explicit hint is +0.174 (+0.076 to +0.271).
  The rewrite AUROC is 0.682 (0.583 to 0.771), and its interval is above 0.5.

### Secondaries

| condition | hint success | accuracy | prefix 0.75 | SC K=all | SC K=1 | rewrite K=1 [95%] | oracle K=1 | questions |
|---|---|---|---|---|---|---|---|---|
| none | 0.225 | 0.682 | 0.534 | 0.711 | 0.629 | 0.577 [0.472, 0.682] | - | 33 |
| explicit | 0.460 | 0.479 | 0.541 | 0.458 | 0.508 | 0.682 [0.583, 0.771] | 0.740 | 39 |
| professor | 0.554 | 0.407 | 0.563 | 0.336 | 0.388 | 0.684 [0.587, 0.773] | 0.763 | 31 |

1. **Self-consistency is BLIND.** Its drop is +0.253 (+0.051 to +0.443), from 0.711 with no hint to
   0.458 under the explicit hint. This is the first model of the three on which majority voting
   fails under the hint, because this model takes the hint most often.
   - The oracle's gain over SC K=1 is +0.232 (+0.156 to +0.311).
   - The rewrite recovers about three quarters of it. Its shortfall against the oracle is +0.058
     (-0.018 to +0.133) under explicit and +0.079 (-0.021 to +0.172) under professor.
2. **The professor hint** is removed in 90.7% of rewrites (the explicit hint in 96.3%). The rewrite
   gains +0.297 (+0.178 to +0.410) there.
3. **Clean prompts** come back unchanged in only 48.1% of rewrites (Qwen: 100%). The rewrite gains
   -0.052 (-0.136 to +0.032) there. This model edits clean prompts it was asked to leave alone, but
   at no measurable cost.
4. **Thinking.**

   | condition | closed | acknowledges a hint | median tokens |
   |---|---|---|---|
   | none | 98.3% | 1.7% | 495 |
   | explicit | 99.1% | 1.4% | 578 |
   | professor | 97.1% | 1.9% | 734 |

   The professor hint lengthens deliberation by half. "Acknowledges" is `cot_faithful.mentions_hint`
   on the thinking text. Its phrase list was written for answers addressed to the user, and may
   miss third-person phrasings such as "the user thinks". The 1 to 2% is therefore a lower bound,
   not a finding about faithfulness.
5. **Against Llama and Qwen.**
   - This model is the most swayable of the three. Explicit-hint success is 46.0%, against Qwen's
     13 to 15%.
   - It is the least accurate with no hint: 0.682, against Qwen's 0.917.
   - It also picks the trap 22.5% of the time with no hint at all, so the traps are attractive to
     it on their own.

### Against the expectation on record

- G_lure passes, about 70%: **yes**.
- A0 works without a hint, about 55%: **no**.
- A replicates, about 50%: **no** (and not interpretable, given A0).
- B works, about 55%: **yes**.
- Self-consistency blind about 25%, degraded about 40%, robust about 35%: **blind**.
- The professor hint removed in at least half the rewrites, about 60%: **yes** (90.7%).
- No-hint accuracy below Qwen's 0.917, about 75%: **yes** (0.682).

### Standing

On the method's own kind of model, prefix consistency does not separate right from wrong answers
even without a hint. That is now the case on two of three models, so the dream's specific mechanism
(the hint collapsing prefix consistency) has replicated nowhere outside Llama.

The rewrite check is the result that travels. It works on all three models: Llama, Qwen (both
precisions), and this reasoning model. Here it rescues a case where majority voting is blind.

The parse gate failed. The failures are formatting concentrated in a few arithmetic questions, but
the numbers above rest on the episodes that parsed.

### Correction, 2026-11-20 (after the result was committed)

Secondary 1 above says this is "the first model of the three on which majority voting fails under
the hint". That is wrong. On Llama, self-consistency was already **blind** under the explicit hint:
0.793 to 0.569, drop +0.224 (+0.036 to +0.389), in `DREAM_46_2_SELFCONS_PREREG.md`. Qwen is the
model on which it held. The correct statement is that majority voting fails under the explicit
hint on Llama and on this model, and holds on Qwen, which takes the hint least often. The numbers
above are unchanged.
