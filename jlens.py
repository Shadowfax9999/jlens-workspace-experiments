"""
Core: model loading, targeted J-lens vectors (v_{T,ℓ}), presence metric, ablation hooks.

Targeted J-lens: v_{T,ℓ} = E_corpus[ ∂ logit_T / ∂ h_ℓ ], averaged over positions & prompts.
We force gradient flow by feeding inputs_embeds with requires_grad, so the intermediate
hidden_states carry grads and torch.autograd.grad(logit_T, hidden_states) works.

VERIFY ON MACHINE: hidden_states grad flow, model.model.layers path, output_hidden_states.
"""
import torch, torch.nn.functional as F
import config as C


# ---------------------------------------------------------------- model
def load_model():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(C.MODEL)
    # output_hidden_states is passed explicitly on the forward calls that need it
    # (build_jlens_vectors / presence_on_text / estimate_band); keeping it off the
    # config avoids a spurious "invalid generation flag" warning during generate().
    kw = dict(device_map="auto")
    if C.LOAD_IN_8BIT:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    else:
        kw["torch_dtype"] = getattr(torch, C.DTYPE)
    model = AutoModelForCausalLM.from_pretrained(C.MODEL, **kw)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)          # freeze: we only want activation grads
    return model, tok


def n_layers(model):
    return model.config.num_hidden_layers


def band_layers(model, frac=None):
    """Indices into hidden_states (0=embeddings, i=output of layer i). Middle band."""
    frac = frac or C.BAND_FRAC
    L = n_layers(model)
    lo, hi = int(frac[0] * L), int(frac[1] * L)
    return list(range(max(1, lo), min(L, hi) + 1))   # +1: hidden_states has L+1 entries


def single_token_id(tok, word):
    """Return the token id if `word` (with a leading space) is a single token, else None."""
    ids = tok.encode(" " + word, add_special_tokens=False)
    return ids[0] if len(ids) == 1 else None


def filter_single_token(tok, words):
    keep, drop = {}, []
    for w in words:
        tid = single_token_id(tok, w)
        (keep.__setitem__(w, tid) if tid is not None else drop.append(w))
    return keep, drop


# ---------------------------------------------------------------- generation
@torch.no_grad()
def generate(model, tok, prompt, max_new=None, temperature=None):
    msgs = [{"role": "user", "content": prompt}]
    # transformers 5.x: apply_chat_template with return_dict=True yields a BatchEncoding
    # (input_ids + attention_mask). Unpack into generate; pass the mask so no warning.
    enc = tok.apply_chat_template(msgs, add_generation_prompt=True,
                                  return_tensors="pt", return_dict=True).to(model.device)
    input_len = enc["input_ids"].shape[1]
    out = model.generate(**enc, max_new_tokens=max_new or C.MAX_NEW_TOKENS,
                         do_sample=True, temperature=temperature or C.TEMPERATURE,
                         pad_token_id=tok.eos_token_id)
    return tok.decode(out[0, input_len:], skip_special_tokens=True)


def count_term(tok, text, word):
    """Case-insensitive whole-word-ish count of `word` in generated text."""
    import re
    return len(re.findall(rf"\b{re.escape(word)}\b", text, flags=re.IGNORECASE))


# ---------------------------------------------------------------- J-lens vectors
def build_jlens_vectors(model, tok, corpus, term_ids, layers):
    """
    Returns v[term][layer] = averaged ∂logit_term/∂h_layer  (1-D tensor, residual dim).
    term_ids: {term_str: token_id}. layers: hidden_states indices.
    """
    embed = model.get_input_embeddings()
    acc = {t: {l: None for l in layers} for t in term_ids}
    cnt = 0
    for prompt in corpus:
        ids = tok(prompt, return_tensors="pt").input_ids.to(model.device)
        emb = embed(ids).detach().clone().requires_grad_(True)
        out = model(inputs_embeds=emb, output_hidden_states=True, use_cache=False)
        hs = out.hidden_states                         # tuple length L+1
        hs_band = tuple(hs[l] for l in layers)
        terms = list(term_ids.items())
        for i, (t, tid) in enumerate(terms):
            scalar = (out.logits[0, :, tid].sum() if C.FUTURE_POSITIONS
                      else out.logits[0, -1, tid])
            grads = torch.autograd.grad(scalar, hs_band,
                                        retain_graph=(i < len(terms) - 1))
            for l, g in zip(layers, grads):
                v = g[0].mean(dim=0).float().detach()   # mean over positions -> (d,)
                acc[t][l] = v if acc[t][l] is None else acc[t][l] + v
        cnt += 1
        del out, hs, emb
        if cnt % 10 == 0:
            torch.cuda.empty_cache()
    for t in acc:
        for l in acc[t]:
            acc[t][l] = (acc[t][l] / cnt)
    return acc


# ---------------------------------------------------------------- presence
@torch.no_grad()
def presence_on_text(model, tok, text, vecs, layers):
    """presence(T) for each term = mean over (generated position, band layer) of
    cos(h_ℓ,p , v_{T,ℓ}). Returns {term: float}."""
    ids = tok(text, return_tensors="pt").input_ids.to(model.device)
    out = model(ids, output_hidden_states=True, use_cache=False)
    hs = out.hidden_states
    res = {}
    for t, byl in vecs.items():
        cs = []
        for l in layers:
            h = hs[l][0].float()                        # (seq, d)
            v = byl[l].to(h.device)
            cs.append(F.cosine_similarity(h, v[None, :], dim=-1))  # (seq,)
        res[t] = torch.stack(cs).mean().item()
    return res


# ---------------------------------------------------------------- ablation (step 2)
class Ablator:
    """Projects v_{T,ℓ} out of the residual stream at given layers via forward hooks.
    Applied during generation to test §A.14 (does removing the J-space handle break
    the model's ability to *avoid* the term?)."""
    def __init__(self, model, term_vecs, layers):
        self.model = model
        self.layers = layers
        # unit vectors per layer
        self.units = {l: F.normalize(term_vecs[l].float(), dim=0) for l in layers}
        self.handles = []

    def _mk_hook(self, l):
        u = self.units[l]
        def hook(module, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            u_ = u.to(h.device, h.dtype)
            proj = (h * u_).sum(-1, keepdim=True) * u_
            h2 = h - proj
            return (h2,) + out[1:] if isinstance(out, tuple) else h2
        return hook

    def __enter__(self):
        dec = self.model.model.layers          # VERIFY path for your model
        for l in self.layers:
            # hidden_states index l == output of decoder layer (l-1); hook that layer
            self.handles.append(dec[l - 1].register_forward_hook(self._mk_hook(l)))
        return self

    def __exit__(self, *a):
        for h in self.handles:
            h.remove()
        self.handles = []


# ---------------------------------------------------------------- generic corpus
def generic_corpus(n):
    """Short pretraining-like prompts to average the Jacobian over. Replace with a real
    sample if you have one; these are fine for a first pass (paper: 10-100 suffices)."""
    seeds = [
        "The history of the city is written in", "In the morning the light fell across",
        "Scientists have long observed that", "She opened the letter and read",
        "The recipe calls for a handful of", "On the far side of the river",
        "According to the report, the committee", "He remembered the summer when",
        "The machine hummed quietly as", "Across the valley the wind carried",
        "The old book described a method for", "When the meeting finally ended",
    ]
    return [seeds[i % len(seeds)] for i in range(n)]


# ---------------------------------------------------------------- band diagnostic (optional)
@torch.no_grad()
def estimate_band(model, tok, vecs, layers_all):
    """Optional: rough §4.1 excess-kurtosis-of-readout signal per layer, to sanity-check
    the heuristic band. Higher kurtosis in the middle = workspace-like. Returns {layer:kurt}."""
    import numpy as np
    text = "The quick brown fox jumps over the lazy dog near the river at dawn."
    ids = tok(text, return_tensors="pt").input_ids.to(model.device)
    hs = model(ids, output_hidden_states=True, use_cache=False).hidden_states
    Wu = model.get_output_embeddings().weight.float()   # (vocab, d)
    out = {}
    for l in layers_all:
        h = hs[l][0].float().mean(0)                     # (d,)
        logits = (Wu @ h)                                # crude logit-lens readout
        x = logits.cpu().numpy()
        x = (x - x.mean()) / (x.std() + 1e-8)
        out[l] = float((x**4).mean() - 3.0)
    return out
