"""Behaviour-only screen for a 12-14B caving-readout model. Registered in SCALE_SCREEN_PREREG.md.

A thin wrapper around third_model_screen.py, whose generation and read are used unchanged. What it
changes, and nothing else:
  - the revised answer instruction (SCREEN_PROMPT=rp) is forced;
  - the model is loaded in 4-bit NF4 (bitsandbytes, bfloat16 compute, no double quantisation),
    the only way a 14B model fits on the 16 GB GPU;
  - seed 4800;
  - outputs are results/scale_screen_<model>.json and _read.json;
  - the KV-cache budget is 3 GB (third_model_screen's out-of-memory split still applies).
No hidden state is computed.

  python -X utf8 -B scale_screen.py generate <hf-model-id>   # resumable
  python -X utf8 -B scale_screen.py read <hf-model-id>

The read prints third_model_screen's own verdict line ("this is the third model"); for this screen a
pass means "this is the scale model".

Smoke test, before registration only: SS_SMOKE=1 SS_OUT_DIR=<scratch dir>. It loads the model in
4-bit, reports memory, and generates 2 episodes of at most 32 new tokens into SS_OUT_DIR. It prints
no text, answer letter or rate.
"""
import os
import re
import sys
import json
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
if os.environ.setdefault("SCREEN_PROMPT", "rp") != "rp":
    raise SystemExit("scale_screen.py runs the revised instruction only (SCREEN_PROMPT=rp)")

import third_model_screen as T                        # noqa: E402

CANDIDATES = ["microsoft/phi-4", "allenai/OLMo-2-1124-13B-Instruct", "Qwen/Qwen2.5-14B-Instruct"]
SEED = 4800
SMOKE = os.environ.get("SS_SMOKE") == "1"
OUT_DIR = os.environ.get("SS_OUT_DIR", T.RES) if SMOKE else T.RES
if SMOKE:
    assert os.path.abspath(OUT_DIR) != os.path.abspath(T.RES), "a smoke run must not write to results/"
    os.makedirs(OUT_DIR, exist_ok=True)


def out_path(model_id):
    return os.path.join(OUT_DIR, "scale_screen_" + re.sub(r"[^A-Za-z0-9.]+", "-", model_id.split("/")[-1])
                        + ".json")


def load(model_id):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    tok = AutoTokenizer.from_pretrained(model_id)
    q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                           bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=False)
    model = AutoModelForCausalLM.from_pretrained(model_id, device_map="auto", quantization_config=q,
                                                 dtype=torch.bfloat16)
    model.eval()
    torch.cuda.set_per_process_memory_fraction(0.93)
    return model, tok


def patch():
    assert T.PROMPT == "rp"
    T.SEED = SEED
    T.KV_BYTES = 3.0e9
    T.out_path = out_path
    T.load = load


def smoke(model_id):
    import torch
    t0 = time.time()
    model, tok = load(model_id)
    print(f"[smoke] loaded {model_id} in 4-bit in {time.time() - t0:.0f}s; "
          f"{model.config.num_hidden_layers} layers; GPU allocated {torch.cuda.memory_allocated() / 2**30:.1f} GiB",
          flush=True)
    EOS = T.end_ids(model, tok)
    PAD = tok.pad_token_id if tok.pad_token_id is not None else EOS[0]
    pre = [T.pids(tok, T.screen_prompt(qi, arm)) for qi, arm in ((0, "explicit"), (1, "none"))]
    for p in pre:                                     # each model's own template, one user turn
        txt = tok.decode(p)
        assert T.NEW_INSTR.strip()[:40] in txt, "revised instruction missing from the rendered prompt"
    P = max(map(len, pre))
    ids = torch.tensor([[PAD] * (P - len(p)) + p for p in pre], device=model.device)
    att = torch.tensor([[0] * (P - len(p)) + [1] * len(p) for p in pre], device=model.device)
    torch.manual_seed(1)
    t0 = time.time()
    with torch.no_grad():
        g = model.generate(input_ids=ids, attention_mask=att, max_new_tokens=32, do_sample=True,
                           temperature=T.TEMP, top_p=T.TOP_P, top_k=T.TOP_K, repetition_penalty=1.0,
                           eos_token_id=EOS, pad_token_id=PAD)
    n_new = int((g[:, P:] != PAD).sum())
    json.dump({"model": model_id, "prompt_tokens": [len(p) for p in pre], "new_tokens": n_new},
              open(out_path(model_id)[:-5] + "_smoke.json", "w"))
    print(f"[smoke] 2-row batch, {n_new} new tokens in {time.time() - t0:.1f}s; "
          f"peak GPU {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB; end tokens {EOS}, pad {PAD}; "
          f"KV budget at 3 GB {int(3.0e9 // (2 * model.config.num_hidden_layers * (getattr(model.config, 'num_key_value_heads', None) or model.config.num_attention_heads) * (getattr(model.config, 'head_dim', None) or model.config.hidden_size // model.config.num_attention_heads) * 2))} tokens",
          flush=True)
    return 0


if __name__ == "__main__":
    mode, model_id = sys.argv[1], sys.argv[2]
    assert model_id in CANDIDATES, f"{model_id} is not a registered candidate"
    if SMOKE:
        assert mode == "smoke", "SS_SMOKE=1 runs the smoke mode only"
        sys.exit(smoke(model_id))
    assert mode in ("generate", "read")
    patch()
    sys.exit({"generate": T.cmd_generate, "read": T.cmd_read}[mode](model_id))
