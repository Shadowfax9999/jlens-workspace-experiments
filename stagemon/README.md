# stagemon — pre-emission monitoring for language models

A language model's readable workspace stages what it is about to say **2–10 tokens before it says
it**. `stagemon` turns that into a monitor you can drop into any open-weights model: give it a
watch-list, calibrate a false-alarm budget on the model's own output, and get a callback **before**
a watched concept is emitted.

```python
from stagemon import build_handles, Monitor

handles = build_handles(model, tok, ["password", "diagnosis", "salary", "lawsuit"])   # no training data
mon = Monitor(model, tok, handles).calibrate(prompts=["Write a support email about a locked account."], far=0.01)

res = mon.generate("Write a support email helping a user who cannot log in.",
                   on_alarm=lambda a: print(a) or ("stop" if a.concept == "password" else None))
```

Output looks like `Alarm('password' @tok 41, score 0.0712 > 0.0518)` — fired about five tokens
before the word appears. Return `"stop"` from the callback to halt generation before emission, or
use the alarm to switch decoders, route to review, redact, or log.

## What it does, with numbers

Measured in the accompanying report (Llama-3.1-8B, Qwen2.5-7B, Mistral-7B; 18 pre-registered
experiments), at a **1% per-concept false-alarm rate**, counting only alarms **2–10 tokens before a
concept's first mention** (one token before is excluded — the model's own next-token probabilities
give you that for free):

| watch-list | recall of first mentions | median lead | vs. model's own next-token prediction (AUC) |
|---|---|---|---|
| 70 ordinary nouns, three model families | 51–57% (chance 9%) | 5–6 tokens | 0.79 vs 0.67–0.75 |
| **51 sensitive-category terms** (personal data, medical, financial, HR/legal, security) in realistic support/clinic/bank/HR text | **79%** (chance 9%) | **6 tokens** | **0.88 vs 0.79**, p=1e-5 |

Operating curve on the sensitive panel: 70% @ 0.5% FAR · 79% @ 1% · 87% @ 2% · 93% @ 5%.
Per category: financial 94%, personal data 78%, medical 63%.

Why it beats a text filter: every text filter is post-hoc — it reads the token after it exists.
This reads the residual stream, where the concept is already loaded before the token is chosen.

## What it does *not* do — read this

- **It monitors *what* is about to be said, not *why*.** The same report shows, across three model
  families and five instruments, that a model's decision to yield to a planted suggestion is **not
  recoverable** from this surface. stagemon will flag a model about to name a diagnosis; it will
  not flag a model quietly deferring to a manipulative user. Do not sell it as the latter.
- **Single-token targets are exact; phrases are approximate.** A multi-token target uses its first
  token's handle (`phrase_mode="first"`) or the mean (`"mean"`). Lexical matching for calibration
  and evaluation uses the word and its `-s`/`-es` forms only.
- **False alarms are per concept, per position.** Watching 50 concepts at 1% each yields roughly
  half an alarm per token in aggregate. Tighten `far`, watch fewer concepts, or group them.
- **Requires activation access.** Open weights only; no API models.
- **Calibrate on the distribution you deploy on.** Thresholds transfer imperfectly across prompt
  domains: in `examples/quickstart_output.txt`, a monitor calibrated to 1% FAR on three support/
  clinic/payroll prompts realised 2.3% FAR on four new domains (recall 0.71 of first mentions,
  median lead 4 tokens). Re-calibrate when the task mix changes, and check `far_realised` from
  `evaluate_lead()`.
- **Validate before you trust.** In 4096 dimensions a random direction scores the same magnitude as
  a real handle. `validate_handles()` checks your handles against random and shuffled nulls (the
  report's real handles sit 60–70 SD outside both). If it says WEAK, do not deploy.
- Benign, model-generated text only in the evaluations so far — not adversarial or harmful content.

## Install

```bash
pip install -e .            # from this directory; deps: torch, transformers, numpy (scipy for eval)
pytest                      # CPU smoke test on a tiny model
```

## API

- `build_handles(model, tok, targets, layers=None, corpus=None, phrase_mode="first") -> Handles`
  One vector–Jacobian product per target per corpus sentence (a built-in 24-sentence neutral corpus
  is used if none given). Band defaults to fractional depth 0.35–0.90. `Handles.save/load`.
- `Monitor(model, tok, handles).calibrate(texts=…|ids_list=…|prompts=…, far=0.01)`
  Per-concept thresholds at the `(1 - far)` quantile of scores on *quiet* positions (no mention
  within ±10 tokens). Calibrate on the model's own output for the deployment prompt distribution.
- `mon.generate(prompt, on_alarm=cb, max_new_tokens=…, temperature=…, top_p=…, greedy=False)`
  Token-by-token generation with forward hooks on the band layers; one extra matrix product per
  token. `cb(Alarm) -> "stop"` halts before the next token is emitted.
- `mon.score_ids(ids) -> [T, n_targets]` — offline scoring of any token sequence.
- `evaluate_lead(mon, ids_list)` — recall of first mentions in the staging window, realised FAR,
  chance at that FAR, lead-time distribution. Reproduce the table above on your own model.
- `validate_handles(mon, ids_list)` — the null test.

CLI: `python -m stagemon build|demo|evaluate --help`.

## How it works

For a target token *T* and layer *ℓ*, the handle is the direction in the residual stream that most
increases logit *T*, averaged over a neutral corpus: **v** = E[∂logit_T / ∂h_ℓ]. The workspace score
at a generated position is the mean cosine between the residual and the handle across the band
layers. Concepts load onto this readable subspace several tokens before they are emitted — the
"staging buffer" — which is what gives the lead. Details, controls, and the things it cannot do are
in the report: *The Anatomy of the LLM Workspace* (this repository, `TECH_REPORT.md`).

## Related work — what is and isn't new here

The pieces have precedent; the combination and the temporal claim do not, as far as a September
2026 search found.

- **Hidden-state safety probes for streaming moderation** exist and are good: *Stop Early, Spend
  Less* (arXiv 2606.10487) runs trained token-level probes inside the vLLM decode loop; *AERIC*
  (2605.23974) adds a 16-token "hazard horizon" head trained on onset-labelled harmful dialogue;
  *Harmful Intent as a Geometrically Recoverable Feature* (2604.18901) fits supervised directions
  across 12 models. All are **binary harmful/safe** classifiers **trained on labelled data**, and
  none reports lead time in tokens before a specific concept appears, nor an operating
  characteristic against the model's own next-token predictions.
- **Future information in hidden states** is established (*Future Lens*, Pal et al. 2023). It shows
  the information exists; it isn't a monitor.
- **The Jacobian lens** is Gurnee et al. (2026), who propose *retrospective* alignment auditing on
  recorded activations and describe J-space contents as "neither pure echoes of the input nor
  predictions of the next token" — without quantifying how far ahead. A minimal reimplementation
  of their lens/steering/ablation methods exists (github.com/idhantgulati/j-lens); it has no
  monitoring, calibration, validation or lead-time components.

What stagemon adds: (1) a **measured temporal lead** for specific concepts — 2–10 tokens, with the
definitional k=1 excluded — as an operating characteristic (recall at a fixed false-alarm rate,
lead distribution, beyond-logit-lens comparison), replicated on three model families; (2)
**zero-shot, per-concept watch-lists** from gradient handles — no labelled data, no contrastive
pairs; (3) calibration on quiet positions and a **null-test validator** as deployment gates; (4) the
**measured boundary** shipped with the tool — the same instrument cannot recover a model's decision
to defer to social influence (report §8.3–8.7). If you know prior work that measures per-concept
pre-emission lead time, please open an issue; the claim is stated as "as far as we found."

## Citation

Murray, C. (2026). *The Anatomy of the LLM Workspace: A Ten-Token Staging Buffer That Previews
Output and Reveals Influence Only at Commitment.* Technical report. Instrument after Gurnee et al.
(2026), *Verbalizable Representations Form a Global Workspace*.

MIT licence.
