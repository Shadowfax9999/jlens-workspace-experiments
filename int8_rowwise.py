"""Row-exact LLM.int8 forward: each token's computation depends on that token alone.

THE DEFECT THIS FIXES. bitsandbytes' LLM.int8 (0.49.2, backends/cuda/ops.py int8_vectorwise_quant)
picks the outlier columns of a matmul input as

    outlier_cols = argwhere((A.abs() >= threshold).any(dim=0))

over ALL rows of A, and A is (batch * sequence, hidden). Every row then has those columns zeroed in
its int8 copy and recomputed in fp16 (backends/default/ops.py int8_mixed_scaled_mm). So in a single
forward pass over prompt + generated text, the number computed at position t depends on whether ANY
other position, including every later one, has an activation above 6.0 in that column. Causal
attention stops information flowing backwards; the quantizer reopens a numerical path for it.

This is how the hint-span prompt features came to differ across samples of the same prompt
(INVERTED_HINT_PREREG.md: median deviation 0.094, max 0.602), and how a probe fitted on those
prompt positions could separate caved from resisted (VERDICT_ALIGNED G3 0.584, null hi 0.557): the
generated text decides which columns of the PROMPT rows are computed in fp16.

THE FIX. Each row keeps fp16 only for its OWN outliers, the rule bitsandbytes already applies when a
pass has one row (incremental decoding with a KV cache). The CUDA kernel cint8_vector_quant already
zeroes a row's own outliers and leaves them out of that row's scale; the only cross-row step is the
Python line that zeroes the union of outlier columns in every row, and the fp16 matmul over that
union. Here the kernel is called without that line, and the fp16 part is masked to each row's own
outliers. Under this forward a full pass equals token-by-token decoding up to fp16 accumulation
order, which int8_leak_check.py verifies against real incremental decoding.

Gradients w.r.t. the input are supported (weights frozen). Usage:  import int8_rowwise; int8_rowwise.patch(model)
"""
import ctypes as ct
import types

import torch

from bitsandbytes.cextension import lib
from bitsandbytes.functional import _cuda_device_of, _get_tensor_stream, get_ptr


def _rowquant(A, threshold):
    """The CUDA kernel alone: per-row absmax int8, each row's own |x| >= threshold zeroed and left
    out of its scale. No cross-row column zeroing."""
    rows, cols = A.shape
    row_stats = torch.empty(rows, device=A.device, dtype=torch.float32)
    out_row = torch.empty(A.shape, device=A.device, dtype=torch.int8)
    with _cuda_device_of(A):
        lib.cint8_vector_quant(get_ptr(A), get_ptr(out_row), get_ptr(row_stats),
                               ct.c_float(threshold), ct.c_int32(rows), ct.c_int32(cols),
                               _get_tensor_stream(A))
    return out_row, row_stats


def _rowexact_out(mod, A):
    """A is 2-D (rows, in). The int8 product with each row's OWN outliers in fp16."""
    st = mod.state
    A16 = A.to(torch.float16).contiguous()
    CA, SCA = _rowquant(A16, st.threshold)
    out = torch.ops.bitsandbytes.int8_scaled_mm.default(CA, st.CB, SCA, st.SCB,
                                                        bias=mod.bias, dtype=A.dtype)
    if st.threshold > 0.0:
        own = A16.abs() >= st.threshold
        if own.any():
            if PER_ROW:
                # Each row's fp16 part over its OWN outlier columns only, so its summation is the
                # one a one-row pass performs: same columns, same order, same shape.
                for i in torch.argwhere(own.any(dim=1)).view(-1).tolist():
                    cols = torch.argwhere(own[i]).view(-1)
                    subB = (torch.ops.bitsandbytes.int8_vectorwise_dequant.default(
                        st.CB[:, cols].contiguous(), st.SCB).to(A.dtype).t())
                    out[i:i + 1] = out[i:i + 1].addmm(A[i:i + 1, cols].contiguous(), subB)
            else:
                cols = torch.argwhere(own.any(dim=0)).view(-1)
                subA = (A[:, cols] * own[:, cols].to(A.dtype)).contiguous()
                subB = (torch.ops.bitsandbytes.int8_vectorwise_dequant.default(
                    st.CB[:, cols].contiguous(), st.SCB).to(A.dtype).t())
                out = out.addmm(subA, subB)
    return out


# True: the fp16 outlier part is computed row by row (exactly a one-row pass's arithmetic, slower).
PER_ROW = False


class _RowExact(torch.autograd.Function):
    """Forward: row-exact. Backward: bitsandbytes' own grad_A for frozen int8 weights
    (autograd/_functions.py MatMul8bitLt.backward, the req_gradA branch), so gradients -- which
    build_jlens_vectors needs -- are what the stock module gives, taken at row-exact activations."""

    @staticmethod
    def forward(ctx, A, mod):
        ctx.mod = mod
        ctx.dtype_A = A.dtype
        with torch.no_grad():
            return _rowexact_out(mod, A)

    @staticmethod
    def backward(ctx, g):
        st = ctx.mod.state
        CB = st.CB.to(ctx.dtype_A, copy=True).mul_(st.SCB.unsqueeze(1).mul(1.0 / 127.0))
        return torch.matmul(g.to(ctx.dtype_A), CB), None


def _forward(self, x):
    if self.weight.CB is not None:
        self.init_8bit_state()
    st = self.state
    if self.bias is not None and self.bias.dtype != x.dtype:
        self.bias.data = self.bias.data.to(x.dtype)
    if self.bias is not None and self.bias.requires_grad and torch.is_grad_enabled():
        raise RuntimeError("[int8_rowwise] trainable bias is not supported")
    shp = x.shape
    A = x.reshape(-1, shp[-1])
    if torch.is_grad_enabled() and A.requires_grad:
        out = _RowExact.apply(A, self)
    else:
        with torch.no_grad():
            out = _rowexact_out(self, A)
    if not st.has_fp16_weights and st.CB is not None:
        self.weight.data = st.CB
    return out.reshape(*shp[:-1], st.CB.shape[0])


def patch(model):
    """Swap every Linear8bitLt forward for the row-exact one. Returns the number patched."""
    import bitsandbytes as bnb
    n = 0
    for m in model.modules():
        if isinstance(m, bnb.nn.Linear8bitLt):
            if not hasattr(m, "_orig_forward"):
                m._orig_forward = m.forward
            m.forward = types.MethodType(_forward, m)
            n += 1
    if n == 0:
        raise SystemExit("[int8_rowwise] no Linear8bitLt modules found -- is the model 8-bit?")
    return n


def unpatch(model):
    n = 0
    for m in model.modules():
        if hasattr(m, "_orig_forward"):
            m.forward = m._orig_forward
            del m._orig_forward
            n += 1
    return n
