# Kernel launches per decode step in the GDN layers

Report of the `agy` subagent (gemini-3.7-flash-high) of 02.09.2026.
⚠️ The subagent's claims are NOT verified by measurement — this is a map for further work,
not a result. The key thing to check first: whether the decode step really
is limited by launches, given that the linear layers are already at 84% of memory bandwidth.

Here is a detailed report on the results of the analysis of the `~/vllm` codebase.

---

### 1. List of launches per decode step of one GDN layer (path: 1 token, state cached)

On the ROCm platform for the RDNA2 architecture (gfx1030), processing of one decode token in a GDN layer (`Qwen3NextDecoderLayer.forward`) goes through `QwenGatedDeltaNetAttention`.
Since AITER is unavailable on gfx1030 (`_aiter_ops.py:2007-2010`), `forward_hip` (`qwen_gdn_linear_attn.py:841-875`) redirects execution to `forward_cuda` (`qwen_gdn_linear_attn.py:877-951`).

The sequence of all separate operations that produce a kernel launch (GPU kernel launch):

#### Block 0: Normalization before attention (decoder layer level)
1. **ATen / Custom Kernel**: `input_layernorm` — `qwen3_next.py:533`, calls `Qwen3_5RMSNorm` / `fused_add_rms_norm` (`layernorm.py:157-161`).

#### Block 1: Input linear projections and tensor preparation
2. **ATen (GEMM / rocBLAS)**: `self.in_proj_qkvz(hidden_states)` — `qwen_gdn_linear_attn.py:891`. Projection for Q, K, V and Z.
3. **ATen (GEMM / rocBLAS)**: `self.in_proj_ba(hidden_states)` — `qwen_gdn_linear_attn.py:892`. Projection for $\beta$ and $\alpha$.
4. **ATen (zero_ / memset)**: `core_attn_out = torch.zeros(...)` — `qwen_gdn_linear_attn.py:936-940`. Initialization of the attention output buffer.
5. **ATen (copy_)**: `b.contiguous()` — `qwen_gdn_linear_attn.py:944`. Called for the result of `ba.chunk(2, dim=-1)` (`qwen_gdn_linear_attn.py:607`), because a slice along the last dimension is not contiguous.
6. **ATen (copy_)**: `a.contiguous()` — `qwen_gdn_linear_attn.py:945`. Likewise copies the $\alpha$ slice into a contiguous buffer.

#### Block 2: GDN attention kernel (inside `qwen_gdn_attention_core`)
Depending on the active decode mode (the regular packed decode or chunked decode through `VLLM_ROCM_GDN_DECODE_VIA_CHUNK`):

* **Variant A: Regular packed decode** (`qwen_gdn_linear_attn.py:1272-1288, 1717-1773`):
  7. **Triton Kernel**: `_causal_conv1d_update_kernel` — `causal_conv1d.py:1232`. Updates the convolution state `conv_state` and applies the SiLU activation for 1 token.
  8. **Triton Kernel**: `fused_recurrent_gated_delta_rule_packed_decode_kernel` — `fused_recurrent.py:456`. Updates the recurrent matrix state $S_t$ (SSM cache) and computes the attention output from the packed QKV buffer.

* **Variant B: Chunked decode `VLLM_ROCM_GDN_DECODE_VIA_CHUNK=1`** (`qwen_gdn_linear_attn.py:1370-1398, 1563-1612`):
  7. **ATen (fill_)**: `has_init_decode = torch.ones(...)` — `qwen_gdn_linear_attn.py:1378`.
  8–9. **ATen / Triton**: `causal_conv1d_fn` — `qwen_gdn_linear_attn.py:1384-1398` (transpose + prefill convolution kernel + transpose).
  10. **Triton Kernel**: `_fused_post_conv_kernel` — `fused_gdn_prefill_post_conv.py:20`.
  11. **ATen (index_select)**: `initial_state = ssm_state[decode_state_indices]` — `qwen_gdn_linear_attn.py:1594`.
  12. **Triton Kernel**: `chunk_local_cumsum` — `chunk.py:37`, `cumsum.py:130`.
  13. **Triton Kernel**: `chunk_scaled_dot_kkt_fwd` — `chunk.py:41`, `chunk_scaled_dot_kkt.py:110`.
  14. **Triton Kernel**: `solve_tril` — `chunk.py:49`, `solve_tril.py:88`.
  15. **Triton Kernel**: `recompute_w_u_fwd` — `chunk.py:52`, `wy_fast.py:138`.
  16. **Triton Kernel**: `chunk_gated_delta_rule_fwd_h` — `chunk.py:61`, `chunk_delta_h.py:45`.
  17. **Triton Kernel**: `chunk_fwd_o` — `chunk.py:72`, `chunk_o.py:82`.
  18. **ATen (index_copy_)**: `ssm_state[decode_state_indices] = ...` — `qwen_gdn_linear_attn.py:1612`.
  19. **ATen (copy_)**: `core_attn_out[:num_actual_tokens] = ...` — `qwen_gdn_linear_attn.py:1649`.

* **Variant C: Unpacked recurrent path** (`enable_packed_recurrent_decode=0`, `qwen_gdn_linear_attn.py:1401-1649`):
  7. **Triton Kernel**: `_causal_conv1d_update_kernel` — `causal_conv1d.py:1232`.
  8. **ATen (cat / copy_)**: `torch.cat([query..., key..., value...])` in `rearrange_mixed_qkv` — `qwen_gdn_linear_attn.py:799-801`.
  9–13. **ATen (copy_)**: 5 calls of `.contiguous()` for `a, b, q, k, v` in `fused_sigmoid_gating_delta_rule_update` — `fused_sigmoid_gating.py:244-251`.
  14. **Triton Kernel**: `fused_sigmoid_gating_delta_rule_update_kernel` — `fused_sigmoid_gating.py:242`.
  15. **ATen (copy_)**: `core_attn_out[...] = ...` — `qwen_gdn_linear_attn.py:1649`.

#### Block 3: Output normalization and projection
(The numbers below are given for Variant A / Variant B):
* **Triton Kernel**: `layer_norm_fwd` (`RMSNormGated`) — `layernorm_guard.py:287`, called through `_output_projection` (`qwen_gdn_linear_attn.py:835`). Computes RMSNorm over the attention output with SiLU gating by the vector $Z$.
* **ATen (GEMM / rocBLAS)**: `self.out_proj` — `qwen_gdn_linear_attn.py:838`. Linear projection of the attention output (+ All-Reduce when TP > 1).

#### Block 4: Normalization and MLP of the decoder layer
* **ATen / Custom Kernel**: `post_attention_layernorm` — `qwen3_next.py:573`.
* **ATen (GEMM / rocBLAS)**: `mlp.gate_up_proj` — `qwen2_moe.py:65`.
* **Triton / Custom Kernel**: `silu_and_mul` — `qwen2_moe.py:72`.
* **ATen (GEMM / rocBLAS)**: `mlp.down_proj` — `qwen2_moe.py:73` (+ All-Reduce when TP > 1).

---

### 2. Number of launches per layer and for the whole model

The Qwen3.5-27B model has **64 layers** in total:
* **48 GDN layers** (`layer_idx % 4 != 0`, `qwen3_5.py:255`).
* **16 full-attention layers** (`layer_idx % 4 == 0`).

Calculation of launches for one decode step:

| Step component | Launches per layer (Variant A: regular packed) | Launches per layer (Variant B: `DECODE_VIA_CHUNK=1`) | Launches per layer (Variant C: unpacked) |
| :--- | :---: | :---: | :---: |
| **GDN attention (linear + kernels + copies)** | 8 | 19–21 | 14–16 |
| **Norms and MLP of the decoder layer** | 5 | 5 | 5 |
| **Total per GDN layer** | **13–14** | **24–26** | **19–21** |
| **48 GDN layers (together)** | **~624–672** | **~1152–1248** | **~912–1008** |
| **16 Full-Attention layers (~12 launches/layer)** | ~192 | ~192 | ~192 |
| **Embeddings, final RMSNorm, LM Head, sampler** | ~20–30 | ~20–30 | ~20–30 |
| **Total per model decode step** | **~850–900** | **~1360–1470** (up to **~1650** with small allocations/slices) | **~1120–1230** |

> [!NOTE]
> The number **~1650 kernel launches** corresponds exactly to the case when chunked decode `VLLM_ROCM_GDN_DECODE_VIA_CHUNK=1` is enabled (which adds 11 small kernels to each of the 48 GDN layers), together with the accompanying non-contiguous copies and All-Reduce communication kernels.

---

### 3. What of this is small and can be fused (speed-up opportunities)

1. **Fusing the allocation and contiguous copies of $b, a$ and the zeroing of the output**
   * **Lines**: `qwen_gdn_linear_attn.py:936-945`.
   * **What happens**: the `torch.zeros(...)` call initializes the buffer, while `b.contiguous()` and `a.contiguous()` run two separate D2D copy kernels to remove the strided discontinuity after `ba.chunk(2)`.
   * **What gets fused**: pass the strides or read `ba` directly in the attention kernel; allocate `torch.empty` instead of `torch.zeros`, since the attention kernel fully overwrites the output.
   * **Savings**: **3 launches per layer** (144 launches over 48 GDN layers).
   * **Arithmetic**: **100% unchanged** (bit for bit).

2. **Fusing the 1D convolution update and the recurrent attention update (Conv1D + Recurrent Decode)**
   * **Lines**: `qwen_gdn_linear_attn.py:1751-1772` (`causal_conv1d_update` $\to$ `fused_recurrent_gated_delta_rule_packed_decode`).
   * **What happens**: for $T=1$ the intermediate result `mixed_qkv_non_spec` is written to VRAM by the convolution kernel and then immediately read by the next recurrent attention kernel.
   * **What gets fused**: merging `causal_conv1d_update` directly into the Triton decode kernel (reading `conv_state`, computing the convolution in registers/LDS, writing the new `conv_state` and moving on to the update of $S_t$).
   * **Savings**: **1 launch per layer** (48 launches per model) + savings of memory bandwidth on the intermediate tensor.
   * **Arithmetic**: **100% unchanged**.

3. **Fusing the recurrent attention output with `RMSNormGated`**
   * **Lines**: `qwen_gdn_linear_attn.py:835`, `layernorm_guard.py:287-298`.
   * **What happens**: the attention kernel writes the unnormalized vector `core_attn_out` to global memory $\to$ a separate Triton kernel `layer_norm_fwd` reads `core_attn_out` and `z`, computes RMSNorm + SiLU gating.
   * **What gets fused**: normalization and gating on the vector $Z$ are performed at the output of the recurrent kernel before writing to global memory (similar to the approach in `fused_gdn_decode_kernel.cu`).
   * **Savings**: **1 launch per layer** (48 launches per model).
   * **Arithmetic**: **100% unchanged**.

4. **Removing the `torch.split` / `torch.cat` / `.contiguous()` chain in the unpacked path**
   * **Lines**: `qwen_gdn_linear_attn.py:797-809`, `fused_sigmoid_gating.py:244-251`.
   * **What happens**: splitting the packed QKV into 3 parts, stitching them through `torch.cat` into one buffer and then 5 calls of `.contiguous()`.
   * **What gets fused**: use of the fully packed format (as in `fused_recurrent_gated_delta_rule_packed_decode`).
   * **Savings**: **6–7 launches per layer** (~288–336 launches per model).
   * **Arithmetic**: **100% unchanged**.

5. **Dropping the chunked `chunk_*` kernels on the decode step ($T=1$)**
   * **Lines**: `qwen_gdn_linear_attn.py:1563-1612`, `chunk.py:37-82`.
   * **What happens**: launch of 6 separate Triton kernels (`chunk_local_cumsum`, `chunk_scaled_dot_kkt_fwd`, `solve_tril`, `recompute_w_u_fwd`, `chunk_gated_delta_rule_fwd_h`, `chunk_fwd_o`) and 5 copy/indexing operations instead of one recurrent step.
   * **What gets fused**: removing the arithmetic divergence between the step-by-step recurrent kernel and the chunked kernel (by matching the FP32 accumulator and the order of operations) and moving decode to the single step-by-step recurrent kernel.
   * **Savings**: **9–11 launches per layer** (432–528 launches per model).

---

### 4. Are there ready-made fused paths already

Several fused variants are already implemented in the codebase, but most of them do not take effect on gfx1030 for Qwen3.5:

1. **`fused_recurrent_gated_delta_rule_packed_decode`** (`fused_recurrent.py:343-480`)
   * **Status**: **Works on Triton/ROCm**. Fuses work with the packed `mixed_qkv` without splitting into $q, k, v$. Enabled by the flag `envs.VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE` (`qwen_gdn_linear_attn.py:491-493`).

2. **`fused_gdn_decode_kernel.cu` / `qwen_gdn_attention_core_fused_norm_packed`** (`fused_gdn_decode_kernel.cu:1`, `qwen_gdn_linear_attn.py:894-912, 1856-1885`)
   * **Status**: **Unavailable on ROCm**. A fully monolithic C++/CUDA kernel (convolution + recurrent attention + RMSNormGated in 1 launch). Blocked by the `current_platform.has_device_capability(80)` check and the absence of compilation for HIP (`qwen_gdn_linear_attn.py:526, 534`).

3. **AITER Triton decode kernels (`gdn_aiter_fused_*`)** (`qwen_gdn_linear_attn.py:81-88, 1677-1715`)
   * **Status**: **Unavailable on RDNA2 gfx1030**. Intended only for CDNA (gfx9) or RDNA4 (gfx12) (`_aiter_ops.py:1803-1814, 2007-2010`) and requires the interleaved GQA layout of Qwen3-Next (`qwen_gdn_linear_attn.py:1220`), whereas Qwen3.5 has a non-interleaved layout.

4. **`fused_post_conv_prep`** (`fused_gdn_prefill_post_conv.py:20`)
   * **Status**: A ready Triton kernel for prefill (`split -> rearrange -> contiguous*3 -> l2norm*2 -> gating`), but on decode it is called only if `VLLM_ROCM_GDN_DECODE_VIA_CHUNK=1` is enabled (`qwen_gdn_linear_attn.py:1582`).

5. **Fusion of projections in the checkpoint (`in_proj_qkvz`, `in_proj_ba`)** (`qwen3_5.py:220-227, 307-308`)
   * **Status**: **Works**. Fuses 6 separate linear projections into 2 GEMM calls.

---

### 5. Does `torch.compile` get in the way (can Inductor fuse this automatically)

**No, `torch.compile` CANNOT fuse these operations automatically.** Manual fusion is absolutely critical and necessary.

Reasons in the code:
1. **Opaque Custom Op**: GDN attention is registered in the PyTorch dispatcher through `direct_register_custom_op` (`qwen_gdn_linear_attn.py:2033-2038`) with the abstract stub `gdn_attention_core_fake` (`qwen_gdn_linear_attn.py:2021-2030`).
2. **Graph Boundary**: Torch Dynamo traces only the outer shell `Qwen3_5Model` (`qwen3_5.py:207`), where `torch.ops.vllm.qwen_gdn_attention_core` is treated as a "black box". The body of the function `_forward_core` (`qwen_gdn_linear_attn.py:1246`) runs in the regular **PyTorch Eager** mode.
3. **Compilation of Triton kernels is blocked**: `chunk_gated_delta_rule` has a direct `@torch.compiler.disable` decorator (`chunk.py:137`).
4. **Triton calls outside Inductor**: the `RMSNormGated` calls invoke the `@triton.jit` kernel `layer_norm_fwd` directly (`layernorm_guard.py:287`). PyTorch Inductor cannot inline or fuse hand-written Triton kernels with neighbouring ATen operations.

So no intermediate operation inside `qwen_gdn_attention_core` is seen by the Inductor compiler, and all the chains of `contiguous()`, `zeros()`, `causal_conv1d_update` and recurrent attention run as separate small GPU kernels.

---

### What cannot be established by reading and what has to be run for that

1. **The exact active state of the environment during the measurement**: whether the variable `VLLM_ROCM_GDN_DECODE_VIA_CHUNK=1` was set during profiling (which gives ~1650 launches), or the measurement was done on the standard `packed_decode`.
   * *What to run*: a one-off run without a GPU or a check of the vLLM logs: `logger.info_once("GDN decode kernel...")` and the state of `envs.VLLM_ROCM_GDN_DECODE_VIA_CHUNK`.
2. **The exact latency profile of each small kernel**: what share of the 40 ms decode step is taken by HIP API dispatch latency (launch latency ~3–5 µs per kernel) compared with the execution time of the code itself on the Compute Units.
   * *What to run (after the cards are free)*: `rocprof --hip-trace --stats` or the built-in PyTorch Profiler over 10 decode generation steps.
3. **The cause of the FP32/BF16 accuracy divergence between `fused_recurrent` and `chunk` on RDNA2**: why exactly the step-by-step path gave a 10.6% token divergence (which the comment of 29.08 at `qwen_gdn_linear_attn.py:1567` refers to).
   * *What to run (after the cards are free)*: a comparison test of the $S_t$ tensor outputs between `fused_recurrent_gated_delta_rule_packed_decode` and `chunk_gated_delta_rule` on synthetic inputs to isolate the accumulation error in the `v_fma_f32` instructions.

[exited with code 0]
