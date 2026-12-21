# SPDX-License-Identifier: Apache-2.0
"""Matvec for unquantized and int8-quantized linear layers on RDNA2 (gfx103x).

Why. In Qwen3.5-27B-AWQ `lm_head` is not quantized (it is in the checkpoint's
`ignore` list), that is, it is 248320x5120 in fp16 - 1.18 GiB per card with TP=2.
It is read in full on every decode step. On gfx1030 hipBLASLt picks for it a tile
designed for large M, and at M=1 spends 16.4 ms instead of the 3.0 ms that the
memory bandwidth gives. That came to about 22% of the whole decode step.

Where this kernel comes from. The stock vLLM skinny kernels (`wvSplitK`,
`LLMM1`) on gfx1030 at first gave a wrong result (error 0.46 and 0.62 on the
lm_head shape). The `wvSplitK` defect (launch with width 64 instead of a wave of
32) has been fixed since 19.08 in `csrc/rocm/skinny_gemms.cu`, and now at
n <= 5 it goes first in `layers/utils.py:rocm_unquantized_gemm_impl` (2.82 ms
versus 3.39 ms here). This kernel remains for what `wvSplitK` does not take
(skinny path disabled, n > 5 within MAX_ROWS), and its int8 variant is the
production path of lm_head. `LLMM1` is still disabled on gfx10: it has a separate
reduction defect.

Measured on RX 6800, shape 124160x5120, fp16:

    hipBLASLt    16.44 ms
    this kernel   3.38 ms   (4.9x; memory roof - 3.02 ms, i.e. 89% achieved)
    error against the reference 3.3e-04 (accumulation in fp32)

W8 path for lm_head (VLLM_ROCM_LMHEAD_INT8):
    int8 weights [M, K], float32 row scales [M], fp16 activations [N, K].
    Accumulation in tl.float32, multiplication by the scale at accumulator level,
    the output tensor is returned in torch.float32 (removes the FP16 grid step 2^-7).
"""

import torch

from vllm.triton_utils import tl, triton


@triton.jit
def _matvec_kernel(
    x_ptr,
    w_ptr,
    o_ptr,
    M,
    K,
    N,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    N_CTX: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < M
    acc = tl.zeros((N_CTX, BLOCK_M), dtype=tl.float32)
    for k0 in range(0, tl.cdiv(K, BLOCK_K)):
        offs_k = k0 * BLOCK_K + tl.arange(0, BLOCK_K)
        mask_k = offs_k < K
        # W has the [M, K] layout by rows, so reading along K is contiguous.
        w = tl.load(
            w_ptr + offs_m[:, None] * K + offs_k[None, :],
            mask=mask_m[:, None] & mask_k[None, :],
            other=0.0,
        ).to(tl.float32)
        for n in tl.static_range(N_CTX):
            # ⚠️ N_CTX is next_pow2(N), so at N = 3, 5, 6, 7 the loop passes more
            # rows than there are. Without `n < N` this is a read past the end of x
            # and (below) a write past the end of out: at M = 124160 in lm_head -
            # a quarter of a megabyte of foreign memory. The most likely source of
            # the periodic hipErrorIllegalAddress.
            xv = tl.load(
                x_ptr + n * K + offs_k, mask=mask_k & (n < N), other=0.0
            ).to(tl.float32)
            acc = tl.where(
                tl.arange(0, N_CTX)[:, None] == n,
                acc + tl.sum(w * xv[None, :], axis=1)[None, :],
                acc,
            )
    for n in tl.static_range(N_CTX):
        vals = tl.sum(tl.where(tl.arange(0, N_CTX)[:, None] == n, acc, 0.0), axis=0)
        tl.store(
            o_ptr + n * M + offs_m,
            vals.to(o_ptr.dtype.element_ty),
            mask=mask_m & (n < N),
        )


@triton.jit
def _matvec_int8_kernel(
    x_ptr,
    w_ptr,
    scale_ptr,
    o_ptr,
    M,
    K,
    N,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    N_CTX: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < M
    acc = tl.zeros((N_CTX, BLOCK_M), dtype=tl.float32)
    for k0 in range(0, tl.cdiv(K, BLOCK_K)):
        offs_k = k0 * BLOCK_K + tl.arange(0, BLOCK_K)
        mask_k = offs_k < K
        # W has the [M, K] layout by rows (int8), reading along K is contiguous.
        w = tl.load(
            w_ptr + offs_m[:, None] * K + offs_k[None, :],
            mask=mask_m[:, None] & mask_k[None, :],
            other=0,
        ).to(tl.float32)
        for n in tl.static_range(N_CTX):
            xv = tl.load(
                x_ptr + n * K + offs_k, mask=mask_k & (n < N), other=0.0
            ).to(tl.float32)
            acc = tl.where(
                tl.arange(0, N_CTX)[:, None] == n,
                acc + tl.sum(w * xv[None, :], axis=1)[None, :],
                acc,
            )
    # Row scale [M] in float32
    scale = tl.load(scale_ptr + offs_m, mask=mask_m, other=0.0).to(tl.float32)
    for n in tl.static_range(N_CTX):
        raw_val = tl.sum(
            tl.where(tl.arange(0, N_CTX)[:, None] == n, acc, 0.0), axis=0
        )
        # Multiplication by the row scale AT ACCUMULATOR LEVEL
        vals = raw_val * scale
        # ⚠️ Output in float32 without truncation to fp16
        tl.store(
            o_ptr + n * M + offs_m,
            vals.to(tl.float32),
            mask=mask_m & (n < N),
        )


# Above this number of rows the tiled GEMM already wins, so the kernel is not used.
MAX_ROWS = 8
# With VLLM_ROCM_SMALLN_FIX the kernels take up to 16 rows: the MTP verification
# step has streams × 3 rows, and at 9..12 the "wide case" cost 33 ms.
MAX_ROWS_SMALLN = 16


def max_rows() -> int:
    from vllm import envs

    return MAX_ROWS_SMALLN if envs.VLLM_ROCM_SMALLN_FIX > 0 else MAX_ROWS


def rdna2_matvec(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None
) -> torch.Tensor:
    """x [n, K] @ weight[M, K]^T -> [n, M]. Requires contiguous tensors."""
    n, k = x.shape
    m = weight.shape[0]
    out = torch.empty((n, m), dtype=x.dtype, device=x.device)
    grid = (triton.cdiv(m, 64),)
    # Above MAX_ROWS - chunks of 8 rows (only with VLLM_ROCM_SMALLN_FIX):
    # measured that two calls with N_CTX=8 are faster than one with N_CTX=16 (int8
    # lm_head 4.0 vs 5.2 ms at n=9..12). Chunks are contiguous, shapes static.
    for i in range(0, n, MAX_ROWS):
        nn = min(MAX_ROWS, n - i)
        _matvec_kernel[grid](
            x[i : i + nn],
            weight,
            out[i : i + nn],
            m,
            k,
            nn,
            BLOCK_M=64,
            BLOCK_K=128,
            N_CTX=triton.next_power_of_2(nn),
            num_warps=4,
        )
    if bias is not None:
        out += bias
    return out


def rdna2_matvec_int8(
    x: torch.Tensor,
    weight_int8: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """x [n, K] (fp16) @ (weight_int8[M, K] * scale[M])^T -> [n, M] in float32.

    Requires contiguous tensors:
      - x: [n, K], torch.float16
      - weight_int8: [M, K], torch.int8
      - weight_scale: [M], torch.float32
      - returns: [n, M], torch.float32
    """
    n, k = x.shape
    m = weight_int8.shape[0]
    out = torch.empty((n, m), dtype=torch.float32, device=x.device)
    grid = (triton.cdiv(m, 64),)
    for i in range(0, n, MAX_ROWS):  # chunks of 8: see rdna2_matvec
        nn = min(MAX_ROWS, n - i)
        _matvec_int8_kernel[grid](
            x[i : i + nn],
            weight_int8,
            weight_scale,
            out[i : i + nn],
            m,
            k,
            nn,
            BLOCK_M=64,
            BLOCK_K=128,
            N_CTX=triton.next_power_of_2(nn),
            num_warps=4,
        )
    if bias is not None:
        out += bias.to(torch.float32)
    return out


def should_use_rdna2_matvec(x: torch.Tensor, weight: torch.Tensor) -> bool:
    if x.dim() != 2:
        return False
    n, k = x.shape
    if n > max_rows() or n < 1:
        return False
    # fp16 only: RDNA2 has no `v_dot2_bf16_bf16`, so bf16 is unusable here
    # (the server runs with --dtype float16 anyway, but the gate must not be wider
    # than the platform - otherwise it would silently pass an unusable type).
    if x.dtype is not torch.float16:
        return False
    if not (x.is_contiguous() and weight.is_contiguous()):
        return False
    if weight.shape[1] != k:
        return False
    # The threshold is deliberately low: GDN layers have small unquantized
    # projections (about 1.4 MB of weights), and hipBLASLt spends 68 µs on them
    # where the roof is about 3 µs.
    return weight.shape[0] * k >= 64 * 1024


def should_use_rdna2_matvec_int8(
    x: torch.Tensor, weight_int8: torch.Tensor
) -> bool:
    if x.dim() != 2:
        return False
    n, k = x.shape
    if n > max_rows() or n < 1:
        return False
    if x.dtype is not torch.float16:
        return False
    if not (x.is_contiguous() and weight_int8.is_contiguous()):
        return False
    if weight_int8.shape[1] != k:
        return False
    if weight_int8.dtype is not torch.int8:
        return False
    return weight_int8.shape[0] * k >= 64 * 1024
