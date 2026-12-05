"""Decode attention over the int4 KV cache: HIP kernel against a float64 reference.

Keys and values are written through `reshape_and_cache_int4` (4 bits, one scale per
token and head), then one decode step runs through `unified_attention_int4`, the
entry point the attention backend calls. The step is done twice on the same cache:
with the HIP kernel (`VLLM_ROCM_INT4_DECODE_KERNEL=new`, the default) and with the
Triton kernel it replaced (`triton`).

The reference is plain float64 attention over the ORIGINAL keys and values, with
the causal bound and the sliding window written out. So the error measured here
contains the 4-bit rounding of the cache; the Triton kernel carries the same
rounding and serves as the yardstick for it.

A batch holds several sequences of different lengths, one query token each, and
the physical blocks of the sequences are interleaved, so a kernel that mixes up
sequences or pages fails.

Prints one JSON object. For every case: the relative L2 error of each kernel, the
largest error of a single sequence, and whether the HIP kernel really ran.
"""

import json
import math
import os
import sys

import torch

import vllm.v1.attention.ops.int4_decode_attn as decode_mod
from vllm.v1.attention.ops.int4_per_token_head import (
    reshape_and_cache_int4,
    unified_attention_int4,
)

DEVICE = "cuda"
SEGMENTS = 16

# name: (query heads, KV heads, head size, sliding window or 0, context lengths)
CASES = {
    # One TP=2 rank of Qwen3.8-27B: 12 query heads over 2 KV heads.
    "qwen27b_rank_g6_head256": (12, 2, 256, 0, [1, 17, 300, 4097]),
    # One TP=2 rank of Gemma 4: global layers and sliding-window layers.
    "gemma4_global_g8_head512": (8, 1, 512, 0, [5, 33, 1500]),
    "gemma4_sliding_g2_head256_w1024": (8, 4, 256, 1024, [9, 1024, 1025, 3000]),
    "long_context_g6_head256": (12, 2, 256, 0, [30000]),
}

launches = []
_real_launch = decode_mod.try_launch_int4_decode_attn


def _counting_launch(**kwargs):
    launched = _real_launch(**kwargs)
    launches.append(bool(launched))
    return launched


decode_mod.try_launch_int4_decode_attn = _counting_launch


def reference(q, k, v, softmax_scale, window):
    """q [heads_q, head] against k, v [length, heads_kv, head]: the last position
    attends to all `length` positions, or to the last `window` of them."""
    heads_q = q.shape[0]
    group = heads_q // k.shape[1]
    if window:
        k, v = k[-window:], v[-window:]
    kd = k.double().repeat_interleave(group, dim=1)       # [length, heads_q, head]
    vd = v.double().repeat_interleave(group, dim=1)
    scores = torch.einsum("hd,lhd->hl", q.double(), kd) * softmax_scale
    return torch.einsum("hl,lhd->hd", torch.softmax(scores, dim=-1), vd)


def run_kernel(kernel, q, cache, cu_seqlens_q, seqused_k, softmax_scale, window, block_table,
               heads_q, head):
    os.environ["VLLM_ROCM_INT4_DECODE_KERNEL"] = kernel
    k_cache, v_cache, k_scale, v_scale = cache
    padded = 1 << (head - 1).bit_length()
    rows = q.shape[0]
    out = torch.full_like(q, float("nan"))
    unified_attention_int4(
        q=q.clone(), k_cache=k_cache, v_cache=v_cache, out=out,
        cu_seqlens_q=cu_seqlens_q, max_seqlen_q=1, seqused_k=seqused_k,
        max_seqlen_k=int(seqused_k.max()), softmax_scale=softmax_scale,
        window_size=(window - 1, 0) if window else (-1, -1), block_table=block_table,
        softcap=0.0, sinks=None, alibi_slopes=None, use_alibi_sqrt=False, qq_bias=None,
        output_scale=None, mm_prefix_range=None, k_scale_cache=k_scale, v_scale_cache=v_scale,
        seq_threshold_3D=128 // k_cache.shape[2],
        num_par_softmax_segments=SEGMENTS,
        softmax_segm_output=torch.empty(rows, heads_q, SEGMENTS, padded, dtype=torch.float32,
                                        device=DEVICE),
        softmax_segm_max=torch.empty(rows, heads_q, SEGMENTS, dtype=torch.float32, device=DEVICE),
        softmax_segm_expsum=torch.empty(rows, heads_q, SEGMENTS, dtype=torch.float32, device=DEVICE),
    )
    torch.cuda.synchronize()
    return out


def rel(got, want):
    return (torch.linalg.norm(got.double() - want) / torch.linalg.norm(want)).item()


def case(name, seed, block_size):
    heads_q, heads_kv, head, window, lengths = CASES[name]
    generator = torch.Generator(device=DEVICE).manual_seed(seed)
    seqs = len(lengths)
    blocks_per_seq = [(length + block_size - 1) // block_size for length in lengths]
    width = max(blocks_per_seq)
    total_blocks = sum(blocks_per_seq) + 1                 # block 0 stays unused

    # Physical blocks are handed out round-robin, so the sequences interleave.
    block_table = torch.zeros(seqs, width, dtype=torch.int32, device=DEVICE)
    next_block = 1
    for column in range(width):
        for seq in range(seqs):
            if column < blocks_per_seq[seq]:
                block_table[seq, column] = next_block
                next_block += 1

    cache = (
        torch.zeros(total_blocks, block_size, heads_kv, head // 2, dtype=torch.uint8, device=DEVICE),
        torch.zeros(total_blocks, block_size, heads_kv, head // 2, dtype=torch.uint8, device=DEVICE),
        torch.zeros(total_blocks, block_size, heads_kv, dtype=torch.float32, device=DEVICE),
        torch.zeros(total_blocks, block_size, heads_kv, dtype=torch.float32, device=DEVICE),
    )
    keys, values = [], []
    for seq, length in enumerate(lengths):
        k = torch.randn(length, heads_kv, head, generator=generator, device=DEVICE).half()
        v = torch.randn(length, heads_kv, head, generator=generator, device=DEVICE).half()
        position = torch.arange(length, device=DEVICE)
        slots = (block_table[seq, position // block_size].long() * block_size
                 + position % block_size)
        reshape_and_cache_int4(k, v, cache[0], cache[1], slots,
                               k_scale_cache=cache[2], v_scale_cache=cache[3])
        keys.append(k)
        values.append(v)

    q = torch.randn(seqs, heads_q, head, generator=generator, device=DEVICE).half()
    softmax_scale = 1.0 / math.sqrt(head)
    cu_seqlens_q = torch.arange(seqs + 1, dtype=torch.int32, device=DEVICE)
    seqused_k = torch.tensor(lengths, dtype=torch.int32, device=DEVICE)
    want = torch.stack([reference(q[seq], keys[seq], values[seq], softmax_scale, window)
                        for seq in range(seqs)])

    launches.clear()
    hip = run_kernel("new", q, cache, cu_seqlens_q, seqused_k, softmax_scale, window, block_table,
                     heads_q, head)
    hip_launched = launches == [True]
    launches.clear()
    triton = run_kernel("triton", q, cache, cu_seqlens_q, seqused_k, softmax_scale, window,
                        block_table, heads_q, head)
    return {
        "name": f"{name}_block{block_size}",
        "seed": seed,
        "finite": bool(torch.isfinite(hip).all()),
        "hip_launched": hip_launched,
        "triton_did_not_use_hip": launches == [],
        "hip_rel": rel(hip, want),
        "triton_rel": rel(triton, want),
        "hip_rel_worst_sequence": max(rel(hip[seq], want[seq]) for seq in range(seqs)),
        "hip_vs_triton_rel": rel(hip, triton.double()),
    }


def main():
    seeds = [int(arg) for arg in sys.argv[1:]] or [1]
    cases = []
    for seed in seeds:
        for name in CASES:
            for block_size in (16, 32):
                cases.append(case(name, seed, block_size))
                torch.cuda.empty_cache()
    print(json.dumps({"device": torch.cuda.get_device_name(0), "cases": cases}))


if __name__ == "__main__":
    main()
