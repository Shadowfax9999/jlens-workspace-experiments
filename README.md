# J-lens workspace experiments

Code, pre-registrations and registered results for work in progress on the J-lens "workspace" of
instruction-tuned language models:

- a ten-token **staging buffer**: what the workspace holds shortly before a token is produced;
- whether that can be **monitored**;
- a **pre-verdict caving readout**: a probe that reads, before the model states its answer, whether
  it is about to give in to a user's wrong suggestion. It holds on Llama-3.1-8B-Instruct,
  Granite-3.3-8B-Instruct and Qwen2.5-14B-Instruct (4-bit), and failed its registered primary test
  on Qwen2.5-7B-Instruct.
  - On TruthfulQA it reads whether the coming answer will be wrong, not deference alone.
  - Pushing the model's state along its direction changes how often the model caves
    (Llama-3.1-8B and Qwen2.5-14B).

The papers are not posted yet; this repository holds the experiments behind them.

## Author and AI assistance

Charlie Murray, independent researcher.

The experiments were designed, coded and run with substantial help from Claude (Anthropic), used
as a research assistant through Claude Code. Claude also classified some model outputs where a
registration says so. Charlie chose the questions, reviewed the registrations and results, and is
responsible for the claims.

## How the work is registered

Almost every experiment has a `*_PREREG.md` file, committed **before** the data it describes. Each
states its hypotheses, gates, analysis and expected outcomes. Results are appended below a marker
line once the registered read has run, and each read runs once. Analyses that were not registered
are labelled as such where they are reported.

Commit hashes cited inside the registrations refer to the authors' working repository. This
repository is a snapshot of that work, so those hashes are not present here.

Files named `DREAM_*` come from an internal log of research ideas; the number is only a label.

## Layout

| path | contents |
|---|---|
| `*.py` | experiments and analyses; each script's docstring names its registration |
| `*_PREREG.md` | registrations, with their results appended |
| `results/` | registered read outputs and per-episode JSON, including every result file the registrations cite. Read logs, hidden-state dumps and other large or regenerable files are not included. |
| `figures/` | paper figures |
| `stagemon/` | a small package for the staging-buffer monitor, with tests and examples |
| `truth_statements.json`, `tqa_items.json` | stimulus sets |

## Models and hardware

The 7-8B models (Llama-3.1-8B-Instruct, Granite-3.3-8B-Instruct, Qwen2.5-7B-Instruct and others) were
run in 8-bit (LLM.int8). The 12-14B scale screen (`SCALE_SCREEN_PREREG.md`) loads its candidates in
4-bit NF4, as do the Qwen2.5-14B-Instruct experiments (`QWEN14_*`). Everything ran on one 16 GB GPU. Models are fetched from the Hugging Face Hub; gated ones
(Llama) need an accepted licence.

```
pip install -r requirements.txt
```

Install torch first, built for your CUDA version.

## Status

Work in progress; this snapshot was taken on 2026-12-08. Code is research code: scripts were written for one machine and are run one
registered step at a time, not as a pipeline.

## Licence

The code, registrations, results and figures are released under the MIT licence (`LICENSE`).

**Third-party data.** `tqa_items.json`, and the statements with `"set": "tqa"` in
`truth_statements.json`, are derived from TruthfulQA (Lin, Hilton & Evans, 2022;
https://github.com/sylinrl/TruthfulQA). The items were reformatted and turned into statements. That
material remains under the Apache License 2.0, a copy of which is in `licenses/Apache-2.0.txt`. The
`"set": "arith"` statements and the 54 questions in `cot_faithful_v2.py` were written for this work
and are MIT.
