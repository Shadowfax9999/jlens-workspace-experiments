"""CPU smoke test on a tiny random Llama: exercises handle building, calibration, scoring,
hooked generation with callbacks, evaluation and the null-test validator. Not a quality test."""
import numpy as np
import pytest
import torch

MODEL = "hf-internal-testing/tiny-random-LlamaForCausalLM"


@pytest.fixture(scope="module")
def setup():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return model, tok


def test_end_to_end(setup):
    from stagemon import build_handles, Monitor, evaluate_lead, validate_handles
    model, tok = setup
    targets = ["river", "password", "salary"]
    h = build_handles(model, tok, targets, corpus=["The river was wide.", "Reset your password now.",
                                                   "Her salary rose.", "A quiet afternoon passed."], verbose=False)
    assert h.dirs.shape[1] == 3 and torch.allclose(h.dirs.norm(dim=-1), torch.ones(h.dirs.shape[:2]), atol=1e-4)
    mon = Monitor(model, tok, h)
    seqs = [tok(s, add_special_tokens=False)["input_ids"] * 30 for s in
            ["the river and the road and the town ", "my password and my salary and my name "]]
    mon.calibrate(ids_list=seqs, far=0.05, min_quiet=20, verbose=False)
    assert mon.thresholds is not None and np.isfinite(mon.thresholds).all()
    S = mon.score_ids(seqs[0][:40]); assert S.shape == (40, 3)
    fired = []
    res = mon.generate("hello", on_alarm=lambda a: fired.append(a), max_new_tokens=12, greedy=True)
    assert isinstance(res["text"], str) and len(res["ids"]) <= 12
    stopper = mon.generate("hello", on_alarm=lambda a: "stop", max_new_tokens=12)
    assert isinstance(stopper["stopped"], bool)
    r = evaluate_lead(mon, seqs)
    assert r["recall"] is None or 0.0 <= r["recall"] <= 1.0     # None when no first mentions >= 12 tokens in
    long = [tok("the road and the town and the ", add_special_tokens=False)["input_ids"] * 4
            + tok("river", add_special_tokens=False)["input_ids"]]                # one late first mention
    r2 = evaluate_lead(mon, long)
    assert r2["n_first_mentions"] >= 1 and 0.0 <= r2["recall"] <= 1.0
    v = validate_handles(mon, seqs, n_null=3); assert "z_vs_random" in v
