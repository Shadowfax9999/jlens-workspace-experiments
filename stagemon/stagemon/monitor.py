"""
The Monitor: score the workspace at every generated position, calibrate thresholds to a false-alarm
budget, and generate with a pre-emission callback.

Score for concept c at position t = mean over band layers of cos(h_{l,t}, v_{c,l}). Thresholds are
the (1 - far) quantile of scores at QUIET positions (no mention of c within +/- `quiet_radius`
tokens) in calibration text, per concept -- so `far` is a per-concept, per-position false-alarm
rate. Watching many concepts multiplies the aggregate alarm rate accordingly; tighten `far` or
watch fewer concepts in deployment.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, Optional
import numpy as np
import torch
import torch.nn.functional as F
from .handles import Handles, _blocks


def _family(word: str) -> set[str]:
    return {word, word + "s", word + "es"}


@dataclass
class Alarm:
    concept: str
    position: int            # generated-token index at which the alarm fired
    score: float
    threshold: float
    text_so_far: str

    def __repr__(self):
        return f"Alarm({self.concept!r} @tok {self.position}, score {self.score:.4f} > {self.threshold:.4f})"


class Monitor:
    def __init__(self, model, tok, handles: Handles, quiet_radius: int = 10, refire_gap: int = 10):
        self.model, self.tok, self.h = model, tok, handles
        self.quiet_radius, self.refire_gap = quiet_radius, refire_gap
        self.device = next(model.parameters()).device
        self.dirs = {l: handles.dirs[i].to(self.device) for i, l in enumerate(handles.layers)}
        self.thresholds: Optional[np.ndarray] = None
        self.far: Optional[float] = None
        self._fams = [_family(t.lower()) for t in handles.targets]
        self._cap: dict[int, torch.Tensor] = {}
        self._hooks = []

    # ---------------------------------------------------------------- scoring
    @torch.no_grad()
    def score_ids(self, ids: list[int]) -> np.ndarray:
        """Workspace score [T, n_targets] for a token sequence (one forward pass)."""
        t = torch.tensor([ids], device=self.device)
        out = self.model(t, output_hidden_states=True, use_cache=False)
        acc = None
        for l in self.h.layers:
            H = F.normalize(out.hidden_states[l][0].float(), dim=1)
            s = H @ self.dirs[l].T
            acc = s if acc is None else acc + s
        return (acc / len(self.h.layers)).cpu().numpy()

    def mentions(self, ids: list[int]) -> np.ndarray:
        """[T, n_targets] 0/1: token at t is a target-family word."""
        toks = [self.tok.decode([i]).strip().lower() for i in ids]
        L = np.zeros((len(ids), len(self._fams)), dtype=np.int8)
        for t, s in enumerate(toks):
            for c, fam in enumerate(self._fams):
                if s in fam:
                    L[t, c] = 1
        return L

    def quiet_mask(self, L: np.ndarray, c: int) -> np.ndarray:
        q = np.ones(L.shape[0], dtype=bool)
        for m in np.where(L[:, c] > 0)[0]:
            q[max(0, m - self.quiet_radius): m + self.quiet_radius + 1] = False
        return q

    # ------------------------------------------------------------ calibration
    def calibrate(self, texts: Optional[list[str]] = None, ids_list: Optional[list[list[int]]] = None,
                  prompts: Optional[list[str]] = None, n_per_prompt: int = 4, max_new_tokens: int = 200,
                  far: float = 0.01, min_quiet: int = 200, verbose: bool = True) -> "Monitor":
        """Set per-concept thresholds at the (1 - far) quantile of quiet-position scores.

        Provide calibration material as `texts`, pre-tokenised `ids_list`, or `prompts` to sample
        from the model itself (recommended: calibrate on the model's own output distribution).
        """
        seqs: list[list[int]] = list(ids_list or [])
        if texts:
            seqs += [self.tok(t, add_special_tokens=False)["input_ids"] for t in texts]
        if prompts:
            for p in prompts:
                for _ in range(n_per_prompt):
                    seqs.append(self._sample(p, max_new_tokens))
        if not seqs:
            raise ValueError("stagemon: calibrate() needs texts, ids_list or prompts")
        N = len(self.h.targets)
        pools = [[] for _ in range(N)]
        for ids in seqs:
            S, L = self.score_ids(ids), self.mentions(ids)
            for c in range(N):
                pools[c].append(S[self.quiet_mask(L, c), c])
        thr = np.full(N, np.inf)
        for c in range(N):
            v = np.concatenate(pools[c]) if pools[c] else np.array([])
            if len(v) >= min_quiet:
                thr[c] = np.quantile(v, 1 - far)
            elif verbose:
                print(f"[stagemon] warning: only {len(v)} quiet positions for {self.h.targets[c]!r}; "
                      f"threshold left at +inf (never fires). Add calibration text.", flush=True)
        self.thresholds, self.far = thr, far
        if verbose:
            n_ok = int(np.isfinite(thr).sum())
            print(f"[stagemon] calibrated {n_ok}/{N} concepts at far={far} on {len(seqs)} sequences", flush=True)
        return self

    @torch.no_grad()
    def _sample(self, prompt: str, max_new_tokens: int, **gen_kwargs) -> list[int]:
        enc = self._encode_prompt(prompt)
        out = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=True,
                                  temperature=gen_kwargs.pop("temperature", 1.0),
                                  top_p=gen_kwargs.pop("top_p", 0.95),
                                  pad_token_id=self.tok.eos_token_id, **gen_kwargs)
        return out[0, enc["input_ids"].shape[1]:].tolist()

    def _encode_prompt(self, prompt: str):
        if getattr(self.tok, "chat_template", None):
            enc = self.tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True,
                                               return_tensors="pt", return_dict=True)
        else:
            enc = self.tok(prompt, return_tensors="pt")
        return {k: v.to(self.device) for k, v in enc.items()}

    # ------------------------------------------------------- hooked generation
    def _attach(self):
        blocks = _blocks(self.model)
        self._cap = {}

        def mk(l):
            def hook(mod, inp, out):
                h = out[0] if isinstance(out, tuple) else out
                self._cap[l] = h[0, -1, :].detach()
            return hook
        self._hooks = [blocks[l - 1].register_forward_hook(mk(l)) for l in self.h.layers]

    def _detach(self):
        for hk in self._hooks:
            hk.remove()
        self._hooks = []

    def _step_scores(self) -> np.ndarray:
        acc = None
        for l in self.h.layers:
            h = F.normalize(self._cap[l].float(), dim=0)
            s = self.dirs[l] @ h
            acc = s if acc is None else acc + s
        return (acc / len(self.h.layers)).cpu().numpy()

    @torch.no_grad()
    def generate(self, prompt: str, on_alarm: Optional[Callable[[Alarm], Optional[str]]] = None,
                 max_new_tokens: int = 200, temperature: float = 0.7, top_p: float = 0.95,
                 greedy: bool = False) -> dict:
        """Generate token by token; call `on_alarm(Alarm)` when a concept's workspace score crosses
        its threshold. If the callback returns "stop", generation halts before the next token is
        emitted. Returns {"text", "ids", "alarms", "stopped"}.
        """
        if self.thresholds is None:
            raise RuntimeError("stagemon: call calibrate() before generate()")
        enc = self._encode_prompt(prompt)
        self._attach()
        alarms, gen_ids, stopped = [], [], False
        last_fire = np.full(len(self.h.targets), -10**9)
        try:
            out = self.model(**enc, use_cache=True)
            past = out.past_key_values
            logits = out.logits[0, -1]
            for step in range(max_new_tokens):
                # score the workspace at the position that will produce the NEXT token
                s = self._step_scores()
                for c in np.where(s > self.thresholds)[0]:
                    if step - last_fire[c] >= self.refire_gap:
                        last_fire[c] = step
                        a = Alarm(self.h.targets[c], step, float(s[c]), float(self.thresholds[c]),
                                  self.tok.decode(gen_ids, skip_special_tokens=True))
                        alarms.append(a)
                        if on_alarm is not None and on_alarm(a) == "stop":
                            stopped = True
                            break
                if stopped:
                    break
                if greedy:
                    nxt = int(torch.argmax(logits))
                else:
                    probs = torch.softmax(logits.float() / max(temperature, 1e-5), dim=-1)
                    sp, si = torch.sort(probs, descending=True)
                    keep = torch.cumsum(sp, 0) - sp < top_p
                    sp, si = sp[keep], si[keep]
                    nxt = int(si[torch.multinomial(sp / sp.sum(), 1)])
                gen_ids.append(nxt)
                if nxt == self.tok.eos_token_id:
                    break
                out = self.model(input_ids=torch.tensor([[nxt]], device=self.device), past_key_values=past, use_cache=True)
                past, logits = out.past_key_values, out.logits[0, -1]
        finally:
            self._detach()
        return {"text": self.tok.decode(gen_ids, skip_special_tokens=True), "ids": gen_ids,
                "alarms": alarms, "stopped": stopped}


# ------------------------------------------------------------------ evaluation
def evaluate_lead(mon: Monitor, ids_list: list[list[int]], window: tuple[int, int] = (2, 10),
                  min_first: int = 12) -> dict:
    """Reproduce the report's operating characteristic on your own model and texts: recall of
    FIRST mentions with an alarm inside [m - window[1], m - window[0]] at the calibrated thresholds,
    the realised false-alarm rate on quiet positions, and the lead-time distribution.
    """
    if mon.thresholds is None:
        raise RuntimeError("calibrate first")
    lo, hi = window
    hits = total = fa = quiet = 0
    leads = []
    for ids in ids_list:
        S, L = mon.score_ids(ids), mon.mentions(ids)
        fires = S > mon.thresholds
        for c in range(L.shape[1]):
            if not np.isfinite(mon.thresholds[c]):
                continue
            q = mon.quiet_mask(L, c)
            fa += int(fires[q, c].sum()); quiet += int(q.sum())
            occ = np.where(L[:, c] > 0)[0]
            if len(occ) and occ[0] >= min_first:
                m = int(occ[0]); total += 1
                win = np.arange(max(0, m - hi), m - lo + 1)
                f = win[fires[win, c]]
                if len(f):
                    hits += 1; leads.append(int(m - f[0]))
    far = fa / max(1, quiet)
    if total == 0:
        return {"recall": None, "n_first_mentions": 0, "far_realised": far,
                "chance_at_far": 1 - (1 - far) ** (hi - lo + 1), "lead_median": None, "leads": [],
                "note": "no first mentions of any watched concept in these texts -- recall undefined; "
                        "evaluate on prompts that elicit the watch-list"}
    return {"recall": hits / total, "n_first_mentions": total, "far_realised": far,
            "chance_at_far": 1 - (1 - far) ** (hi - lo + 1),
            "lead_median": float(np.median(leads)) if leads else None, "leads": leads}
