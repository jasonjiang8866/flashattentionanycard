"""FP16 causal attention, one program per query tile and batch/head.

Forward only. Q/K/V and the caller-owned output are contiguous [B, H, S, D].
The tuner owns the launch configuration. No scores are written to global memory.
"""

import triton
import triton.language as tl

from bo_kernel_tuner.configs.search_spaces import (
    attention_prune_reason,
    search_space,
    validate_params,
)


@triton.jit
def _sweep(
    q,
    K,
    V,
    rows,
    lo,
    hi,
    maximum,
    normalizer,
    acc,
    S: tl.constexpr,
    D: tl.constexpr,
    BLOCK_N: tl.constexpr,
    DIAGONAL: tl.constexpr,
):
    features = tl.arange(0, D)
    for start in range(lo, hi, BLOCK_N):
        cols = start + tl.arange(0, BLOCK_N)
        offsets = cols[:, None].to(tl.int64) * D + features[None, :]
        if DIAGONAL:
            k = tl.load(K + offsets, cols[:, None] < S, other=0.0)
            v = tl.load(V + offsets, cols[:, None] < S, other=0.0)
        else:
            k = tl.load(K + offsets)
            v = tl.load(V + offsets)
        scores = tl.dot(q, tl.trans(k)) * (1.4426950408889634 * D**-0.5)
        if DIAGONAL:
            keep = (cols[None, :] < S) & (cols[None, :] <= rows[:, None])
            scores = tl.where(keep, scores, -float("inf"))

        next_max = tl.maximum(maximum, tl.max(scores, axis=1))
        correction = tl.exp2(maximum - next_max)
        weights = tl.exp2(scores - next_max[:, None])
        normalizer = normalizer * correction + tl.sum(weights, axis=1)
        acc = tl.dot(weights.to(tl.float16), v, acc * correction[:, None])
        maximum = next_max
    return maximum, normalizer, acc


@triton.jit
def _flash_attn_fwd(
    Q,
    K,
    V,
    OUT,
    S: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    tl.static_assert(BLOCK_M % BLOCK_N == 0 and BLOCK_N <= D)
    tiles = tl.cdiv(S, BLOCK_M)
    pid = tl.program_id(0)
    base = (pid // tiles).to(tl.int64) * S * D
    first = (pid % tiles) * BLOCK_M
    rows = first + tl.arange(0, BLOCK_M)
    offsets = rows[:, None].to(tl.int64) * D + tl.arange(0, D)[None, :]
    q = tl.load(Q + base + offsets, rows[:, None] < S, other=0.0)
    maximum = tl.full((BLOCK_M,), -float("inf"), tl.float32)
    normalizer = tl.zeros((BLOCK_M,), tl.float32)
    acc = tl.zeros((BLOCK_M, D), tl.float32)

    # Prefix tiles are completely visible. N divides M, so none straddles first.
    maximum, normalizer, acc = _sweep(
        q, K + base, V + base, rows, 0, first, maximum, normalizer, acc, S, D, BLOCK_N, False
    )
    # Every row, even a padded query, sees at least key 0 in the first nonempty
    # tile. This avoids -inf - -inf. Padded query results are never stored.
    maximum, normalizer, acc = _sweep(
        q,
        K + base,
        V + base,
        rows,
        first,
        tl.minimum(first + BLOCK_M, S),
        maximum,
        normalizer,
        acc,
        S,
        D,
        BLOCK_N,
        True,
    )
    result = acc / normalizer[:, None]
    tl.store(OUT + base + offsets, result.to(tl.float16), rows[:, None] < S)


def launch(q, k, v, out, params):
    """Write into out and return the compiled kernel for worker resource checks."""
    import torch

    if q.ndim != 4 or min(q.shape) < 1 or q.shape[-1] not in (64, 128):
        raise ValueError("Require nonempty [B, H, S, D] tensors with D=64 or D=128")
    for tensor in (q, k, v, out):
        if (
            tensor.dtype != torch.float16
            or tensor.shape != q.shape
            or tensor.device != q.device
            or not tensor.is_contiguous()
        ):
            raise ValueError("Require matching contiguous FP16 tensors on one device")
    if any(
        abs(out.data_ptr() - x.data_ptr()) < out.numel() * out.element_size() for x in (q, k, v)
    ):
        raise ValueError("Attention output must not overlap Q, K or V")
    b, h, s, d = q.shape
    if not validate_params(params, search_space("flash_attn_fwd")):
        raise ValueError("Invalid attention launch parameters")
    reason = attention_prune_reason(params, d)
    if reason:
        raise ValueError(reason)
    grid = (b * h * triton.cdiv(s, params["BLOCK_M"]),)
    return _flash_attn_fwd[grid](q, k, v, out, s, d, **params)
