"""
J-lens handle construction.

For a target token T and layer l, the handle is the direction in the residual stream that most
increases logit_T:  v_{T,l} = E_{corpus, positions}[ d logit_T / d h_{l,pos} ].  One vector-Jacobian
product per target per corpus sentence; no training data, no labels. Handles are normalised per
layer and stored as a [n_layers, n_targets, d] tensor.

Targets may be single words (recommended: they get exact-token handles and exact lexical matching)
or short phrases (handle = first token by default, or the mean of the phrase's token handles).
"""
from __future__ import annotations
from dataclasses import dataclass, field
import torch
import torch.nn.functional as F

DEFAULT_CORPUS = [
    "The committee reviewed the proposal and asked for a revised budget by Friday.",
    "She walked along the river until the path turned toward the old harbor.",
    "The engine had been repaired twice, but the noise returned on the third day.",
    "A short history of the town was printed in the local newspaper last spring.",
    "He wrote a careful letter explaining why the shipment would be late.",
    "The recipe calls for two eggs, a cup of flour, and a pinch of salt.",
    "Most of the students finished the exam early and left the hall quietly.",
    "The museum opened a new wing devoted to maps and navigation instruments.",
    "After the storm, the garden needed a week of work before it looked tidy again.",
    "The software update fixed the login problem but introduced a slower search.",
    "They discussed the contract over lunch and agreed to meet again on Monday.",
    "A small bird landed on the fence and watched the children play.",
    "The doctor explained the results and suggested a follow-up appointment.",
    "Interest rates rose slightly, which changed the terms of the loan.",
    "The train was delayed, so we bought coffee and waited on the platform.",
    "Her presentation covered the quarterly figures and the plan for next year.",
    "The old bridge was closed for repairs, and traffic moved to the new road.",
    "He forgot his password again and had to reset it through the help desk.",
    "The forest trail climbs steadily before opening onto a wide meadow.",
    "The invoice listed three items, one of which had already been refunded.",
    "A neighbour offered to water the plants while they were away.",
    "The lecture traced the idea from its origins to its modern applications.",
    "The bakery on the corner sells out of bread by ten most mornings.",
    "The report recommended stronger encryption for all customer records.",
]


def default_layers(model, lo: float = 0.35, hi: float = 0.90) -> list[int]:
    """Workspace band by fractional depth (the report's 0.35-0.90). Returns 1-indexed layer ids
    l such that hidden_states[l] is the output of block l-1."""
    n = model.config.num_hidden_layers
    return [l for l in range(1, n + 1) if lo * n <= l <= hi * n]


def _blocks(model):
    for attr in ("model.layers", "transformer.h", "gpt_neox.layers", "model.decoder.layers"):
        obj = model
        try:
            for part in attr.split("."):
                obj = getattr(obj, part)
            return obj
        except AttributeError:
            continue
    raise AttributeError("stagemon: could not locate the decoder block list on this model")


def target_token_ids(tok, target: str) -> list[int]:
    """Token ids for a target as it would appear mid-sentence (leading space), no specials."""
    ids = tok(" " + target, add_special_tokens=False)["input_ids"]
    if not ids:
        ids = tok(target, add_special_tokens=False)["input_ids"]
    return ids


@dataclass
class Handles:
    targets: list[str]
    layers: list[int]
    dirs: torch.Tensor                       # [n_layers, n_targets, d], unit-norm per row
    token_ids: list[list[int]]               # per target
    meta: dict = field(default_factory=dict)

    def save(self, path: str):
        torch.save({"targets": self.targets, "layers": self.layers, "dirs": self.dirs.cpu(),
                    "token_ids": self.token_ids, "meta": self.meta}, path)

    @classmethod
    def load(cls, path: str) -> "Handles":
        d = torch.load(path, map_location="cpu")
        return cls(d["targets"], d["layers"], d["dirs"], d["token_ids"], d.get("meta", {}))


def build_handles(model, tok, targets: list[str], layers: list[int] | None = None,
                  corpus: list[str] | None = None, phrase_mode: str = "first",
                  verbose: bool = True) -> Handles:
    """Compute J-lens handles for `targets` on `model`.

    phrase_mode: 'first' uses the first token of a multi-token target; 'mean' averages the handles
    of all its tokens. Single-token targets are unaffected.
    """
    layers = layers or default_layers(model)
    corpus = corpus or DEFAULT_CORPUS
    device = next(model.parameters()).device
    emb = model.get_input_embeddings()
    tids = [target_token_ids(tok, t) for t in targets]
    for t, ids in zip(targets, tids):
        if not ids:
            raise ValueError(f"stagemon: target {t!r} produced no tokens")
    tok_sets = [ids if phrase_mode == "mean" else ids[:1] for ids in tids]
    flat = sorted({i for s in tok_sets for i in s})
    d = model.config.hidden_size
    acc = {l: torch.zeros(len(flat), d, dtype=torch.float32) for l in layers}
    idx_of = {t: i for i, t in enumerate(flat)}

    was_training = model.training
    model.eval()
    for si, sent in enumerate(corpus):
        enc = tok(sent, return_tensors="pt").to(device)
        x = emb(enc["input_ids"]).detach().requires_grad_(True)
        out = model(inputs_embeds=x, attention_mask=enc.get("attention_mask"), output_hidden_states=True,
                    use_cache=False)
        hs = [out.hidden_states[l] for l in layers]
        for h in hs:
            h.retain_grad()
        logits = out.logits[0]                                           # [T, V]
        for j, t in enumerate(flat):
            grads = torch.autograd.grad(logits[:, t].sum(), hs, retain_graph=(j < len(flat) - 1))
            for l, g in zip(layers, grads):
                acc[l][idx_of[t]] += g[0].float().mean(0).cpu()          # mean over positions
        del out, hs, logits, x
        if verbose and (si + 1) % 8 == 0:
            print(f"[stagemon] handles: {si + 1}/{len(corpus)} sentences", flush=True)
    if was_training:
        model.train()

    dirs = torch.zeros(len(layers), len(targets), d, dtype=torch.float32)
    for li, l in enumerate(layers):
        per_tok = F.normalize(acc[l], dim=1)
        for n, s in enumerate(tok_sets):
            v = torch.stack([per_tok[idx_of[i]] for i in s]).mean(0)
            dirs[li, n] = F.normalize(v, dim=0)
    return Handles(list(targets), list(layers), dirs, tids,
                   meta={"model": getattr(model.config, "_name_or_path", "?"), "phrase_mode": phrase_mode,
                         "corpus_size": len(corpus)})
