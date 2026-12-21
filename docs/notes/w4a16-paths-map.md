# Map of W4A16 linear-layer multiplication paths

Report of the `agy` subagent (gemini-3.7-flash-high) of 02.09.2026 - reconnaissance before
integrating 8-bit activations.

Report with a map of the execution of linear-layer multiplication with 4-bit weights in the vLLM fork (commit `c296851`, architecture AMD RDNA2 / gfx1030).

---

### 1. Prefill path

* **What runs on large batches ($M \ge 256$):**
  The 4-bit weights are unpacked into a dense matrix in `[K, N]` format in a memory buffer by the Triton kernel `_w4a16_dequant_kernel`, after which the library GEMM `torch.mm(x_2d, w)` (hipBLASLt) is called.
* **Creation, type and size of the buffer:**
  * The buffer is created by the function `_dequant_buffer` and cached in the global dictionary `_DEQ_BUF` at device level (`dict[torch.device, torch.Tensor]`).
  * **Type:** matches the activation type `x_2d.dtype` (`rdna_hybrid_w4a16.py:506, 515`) - `torch.float16` or `torch.bfloat16`.
  * **Size:** allocated for the largest weight matrix of the model ($N \times K$ elements, for example for the largest layer `gate_up_proj` in Qwen 27B at TP=2 - $17408 \times 5120 \times 2$ bytes $\approx 178$ MiB per device, `rdna_hybrid_w4a16.py:458-461`).
  * The weight is written into the buffer already transposed `[K, N]` (`rdna_hybrid_w4a16.py:488-497`), which gives the optimal path in hipBLASLt without calling `.t()`.
* **Environment variable and default value:**
  * Variable `VLLM_ROCM_W4A16_DEQ_MIN`, registered in `envs.py:1617-1619`.
  * Default value: **`256`** (see also the explanations in the comments `rdna_hybrid_w4a16.py:448-456`).
* **Exact activation threshold:**
  Enabled at **$M \ge \text{deq\_min}$ (by default $M \ge 256$)** when the following conditions hold simultaneously: zero points are present (`w_zp is not None`) and no CUDA graph capture is taking place (`not torch.cuda.is_current_stream_capturing()`), as stated in `rdna_hybrid_w4a16.py:586-591`.

---

### 2. Decode path

* **What runs on a small number of tokens ($M \le 5$):**
  A specialized HIP "skinny" kernel runs, which loads the activations into local memory (LDS) and in parallel reads the packed 4-bit weights from global memory.
* **Kernel function and file:**
  * C++/HIP kernels: `wvSplitK_int4_hf_sml_` (for cases where the activation fits entirely into LDS) and `wvSplitK_int4_hf_` in the file `csrc/rocm/skinny_gemms_int4.cu`.
  * C++ PyTorch entry point: `wvSplitK_int4_g`.
  * Python operator call: `vllm._custom_ops.wvSplitK_int4_g` (`rdna_hybrid_w4a16.py:558-560, 574`).
* **Size limits:**
  * C++ dispatcher limit: $N_{in} \in [1, 5]$, that is, the maximum batch without splitting `MAX_SKINNY_BATCH_SIZE = 5` (`rdna_hybrid_w4a16.py:83`, `skinny_gemms_int4.cu:777-791`).
  * LDS limit: 64 KiB per RDNA2 workgroup = 32768 fp16 elements (`LDS_CAPACITY_ELEMENTS = 64 * 1024 // 2`, `rdna_hybrid_w4a16.py:86`).
  * A single launch of the skinny kernel requires: `M <= 5 and K * M <= 32768` (`rdna_hybrid_w4a16.py:565`).
* **Splitting by tokens (`VLLM_ROCM_W4A16_SPLIT_MAX`):**
  * Token chunk size: `chunk_m = min(5, 32768 // K)` (`rdna_hybrid_w4a16.py:546`).
  * Environment variable: `VLLM_ROCM_W4A16_SPLIT_MAX` (default `64`, `envs.py:1621-1623`, for reference `rdna_hybrid_w4a16.py:99`).
  * Condition: if `1 <= chunk_m < M <= split_max` (`rdna_hybrid_w4a16.py:548`), the activation matrix is sliced along dimension $M$ into parts of size `chunk_m`, each part is computed in `ops.wvSplitK_int4_g`, and the results are concatenated via `torch.cat(parts, dim=0)` (`rdna_hybrid_w4a16.py:557-563`). This prevents a performance drop of speculative decoding on wide layers (for example `down_proj`, where $K=8704$ and at $M=4$ the LDS limit $34816 > 32768$ would force a switch to the slow Triton, `rdna_hybrid_w4a16.py:88-98`).

---

### 3. Triton path

* **When it is used:**
  Used as the universal fallback path in `_rdna_hybrid_w4a16_apply_impl`:
  1. For intermediate batch sizes: when $M > \text{split\_max}$ (that is $M > 64$), but $M < \text{deq\_min}$ (that is $M < 256$).
  2. When $M \ge \text{deq\_min}$, but the unpacking path does not fit: quantization is symmetric (`w_zp is None`), or CUDA graph capture is active (`torch.cuda.is_current_stream_capturing()`).
  3. When $chunk\_m < 1$ (extremely large $K > 32768$, which do not fit into LDS even for 1 token).
* **What it does:**
  * Calls the function `triton_w4a16_skinny_fmt_gemm`, which launches the fused kernel `_triton_w4a16_skinny_fmt_kernel`.
  * Reads the weights directly in the skinny format `[N, K//8]` int32 (ExLlama shuffle) without duplicating weight memory.
  * In a loop over $K$-tiles the kernel unpacks 4-bit values on the fly in registers using `tl.interleave` and shifts `[0, 16, 4, 20, 8, 24, 12, 28]` (`rdna_hybrid_w4a16.py:151-177`), subtracts `zp_raw` or `ZP_BIAS`, multiplies by `scales` and performs a matrix product via `tl.dot(a, tl.trans(b_fp))`, writing the result in fp16/bf16 (`rdna_hybrid_w4a16.py:183-196`).
  * For gfx1030 the tile configuration `BLOCK_M=32, BLOCK_N=64/128, BLOCK_K=32, num_warps=4` is set (`rdna_hybrid_w4a16.py:344-350`), to avoid VGPR overflow on RDNA2.

---

### 4. Branching points

The `apply_weights` method is traced by `torch.compile`. All dynamic branching on batch size $M$ is moved **inside registered custom ops**, to avoid constants freezing during Dynamo graph compilation.

#### 4.1. Conditions in the `apply_weights` method (traced by Dynamo):
1. **Ablation test** (`"w4a16" in envs.VLLM_ROCM_ABLATE`, `rdna_hybrid_w4a16.py:1006`):
   * **Type:** **CONSTANT** (depends only on the environment variable). Returns zeros to profile the cost of quantized layers.
2. **Hadamard rotation** (`hasattr(layer, "w4a4_rot")`, `rdna_hybrid_w4a16.py:1022`):
   * **Type:** **CONSTANT** (a static layer attribute, set at loading). Performs $x \leftarrow x \cdot H$.
3. **Quantization simulation** (`envs.VLLM_ROCM_W4A4_SIM > 0`, `rdna_hybrid_w4a16.py:1037`):
   * **Type:** **CONSTANT** (environment variable + static presence `hasattr(layer, "input_is_parallel")`).
4. **W4A4 path** (`rdna_hybrid_w4a16.py:1053-1068`):
   * Conditions: `envs.VLLM_ROCM_W4A4 > 0 and w_zp is not None and hasattr(layer, "w4a4_e") and not (envs.VLLM_ROCM_W4A4_SKIP_ROW > 0 and hasattr(layer, "input_is_parallel")) and x_2d.dtype == torch.float16 and c.group_size == 128`.
   * **Type:** **CONSTANT** (all conditions are static environment variables and layer properties; the token threshold is checked inside the custom operator). Calls `torch.ops.vllm.w4a4_apply(...)`.
5. **Default path (W4A16)** (`rdna_hybrid_w4a16.py:1092-1100`):
   * **Type:** **CONSTANT**. Calls `torch.ops.vllm.rdna_hybrid_w4a16_apply(...)`.

#### 4.2. Conditions inside the custom operator `_w4a4_apply_impl` (dynamic runtime):
1. **W4A4 token threshold** (`x_2d.shape[0] < envs.VLLM_ROCM_W4A4`, `rdna_hybrid_w4a16.py:659`):
   * **Type:** **VARIABLE** (depends on batch size $M$). When $M < \text{threshold}$ it falls back to `_rdna_hybrid_w4a16_apply_impl`.
2. **Extension compilation check** (`ext is None`, `rdna_hybrid_w4a16.py:665`):
   * **Type:** **CONSTANT** during the process run.

#### 4.3. Conditions inside the custom operator `_rdna_hybrid_w4a16_apply_impl` (dynamic runtime):
1. **Token splitting of the skinny kernel** (`1 <= chunk_m < M <= split_max`, `rdna_hybrid_w4a16.py:548`):
   * **Type:** **VARIABLE** (depends on $M$, $K$ and the variable `VLLM_ROCM_W4A16_SPLIT_MAX`).
2. **Direct call of the skinny kernel** (`M <= MAX_SKINNY_BATCH_SIZE and K * M <= LDS_CAPACITY_ELEMENTS`, `rdna_hybrid_w4a16.py:565`):
   * **Type:** **VARIABLE** (depends on $M \le 5$ and $K \times M \le 32768$).
3. **Weight unpacking + `torch.mm`** (`deq_min > 0 and M >= deq_min and w_zp is not None and not torch.cuda.is_current_stream_capturing()`, `rdna_hybrid_w4a16.py:586-591`):
   * **Type:** **VARIABLE** (depends on $M \ge 256$, presence of zero points and CUDA graph capture status).
4. **Fallback to the fused Triton kernel** (`rdna_hybrid_w4a16.py:606`):
   * **Type:** All other cases ($65 \le M < 256$ or absence of $w\_zp$ / CUDA graph capture).

---

### 5. Weight format in memory

After passing through `process_weights_after_loading` the following tensors are stored in the `layer` structure:

1. **Quantized weights (`w_q`):**
   * **Lines of formation:** `rdna_hybrid_w4a16.py:903-914, 950-952, 995`.
   * **Type:** `torch.int8` (interpreted as `torch.int32` for Triton/unpacking, `rdna_hybrid_w4a16.py:518, 608`).
   * **Shape:** `[N, K // 2]` as `int8` (corresponds to `[N, K // 8]` as `int32`).
   * **Shuffling:** **YES, ExLlama shuffle packing** (function `pack_int4_exllama_shuffle`, each `int32` packs 8 nibbles along $K$ with bit interleaving `[0, 2, 4, 6, 1, 3, 5, 7]`).
2. **Scales (`w_s`):**
   * **Lines of formation:** `rdna_hybrid_w4a16.py:915-916, 947-949, 996`.
   * **Type:** `c.act_type` (`torch.float16` or `torch.bfloat16`).
   * **Shape:** `[N, K // group_size]` (where $G \in \{32, 64, 128\}$, for example for $G=128$ the shape is `[N, K // 128]`). Not transposed, unlike the ordinary `triton_w4a16.py`.
3. **Zero points (`w_zp`):**
   * **Lines of formation:** `rdna_hybrid_w4a16.py:918-927, 947-953`.
   * **Type:** `c.act_type` (`torch.float16` or `torch.bfloat16`) in unpacked form (*raw zero points*).
   * **Shape:** `[N, K // group_size]`.
4. **Additional correction buffer for 4-bit activations (`w4a4_e`):**
   * **Lines of formation:** `rdna_hybrid_w4a16.py:960-988`.
   * **Type:** `torch.int16`.
   * **Shape:** `[N, K // 128]` (stores the integer correction $E = 8 \cdot (G \cdot zp - Sq)$).

---

### 6. Where to insert 8-bit activations (W4A8)

For integrating 8-bit activations the map of extension points looks as follows:

1. **Configuration and environment variables:**
   * Add a new variable controlling the threshold/mode in `vllm/envs.py:165-175` and `envs.py:1615-1630` (for example, `VLLM_ROCM_W4A8: int = 0`).
2. **Advance preparation of weights (load-time):**
   * In the `process_weights_after_loading` method: if the chosen W4A8 kernel needs additional coefficients/offset buffers or checks of the multiplicity of $K$ and $G$, they must be registered via `layer.register_buffer(...)` (similar to the block `rdna_hybrid_w4a16.py:960-988`).
3. **Static entry point in `apply_weights` (under Dynamo/torch.compile):**
   * Add a new branch of static condition checks in `rdna_hybrid_w4a16.py:1053-1090` before the call of the standard `rdna_hybrid_w4a16_apply`.
   * ⚠️ **Critical:** the condition **must not** contain a check of batch size $M$ (`x_2d.shape[0]`), because that would fix the size in the `torch.compile` graph. It must check only static attributes (`envs.VLLM_ROCM_W4A8 > 0`, presence of the buffer, data type, etc.) and call the custom operator `torch.ops.vllm.w4a8_apply(...)`.
4. **Registration of the custom op and the dynamic dispatcher:**
   * In `rdna_hybrid_w4a16.py:640-696` define `_w4a8_apply_impl`, `_w4a8_apply_fake` and register them via `direct_register_custom_op(op_name="w4a8_apply", ...)`.
   * Inside `_w4a8_apply_impl` perform a dynamic check of batch size $M$ (`if x_2d.shape[0] < envs.VLLM_ROCM_W4A8: return _rdna_hybrid_w4a16_apply_impl(...)`) and a dynamic fallback.
5. **Quantization and GEMM kernel:**
   * Create an extension (for example, in the folder `w4a8/` or `csrc/rocm/`, structured similarly to `w4a4/` / `w4a4_ext.hip`), which will perform:
     * Quantization of activations into INT8/FP8 (with a group scale $G=128$ over K);
     * A vector GEMM using the instructions `v_dot4_i32_i8` or `v_dot2_f32_f16` on RDNA2 gfx1030.
6. **Which of the existing conditions will have to be changed:**
   * In `rdna_hybrid_w4a16.py:1053-1068`: set the selection priority between W4A4 and W4A8 when both are enabled at once.
   * In `rdna_hybrid_w4a16.py:586-591`: if W4A8 replaces prefill for large $M$, the threshold `deq_min = envs.VLLM_ROCM_W4A16_DEQ_MIN` or the fallback to Triton will no longer be used for these ranges of $M$.

---

### What could not be established by static reading (and what needs to be run for this)

1. **Actual performance (TFLOPS/ms) of W4A8 operations against `_w4a16_dequant_mm` on gfx1030:**
   * Reading the code cannot determine whether 8-bit integer multiplication (`v_dot4_i32_i8`) will exceed the performance of 16-bit hipBLASLt GEMM at large $M$ (because of the overhead of dynamic activation quantization).
   * *What needs to be run:* A benchmark on the GPU (an isolated script like `benchmark_rdna_hybrid_w4a16_gemm.py` with micro-timing of execution).
2. **Effect of the 8-bit activation quantization scheme on quality/perplexity:**
   * It cannot be established theoretically whether simple per-row (per-token) scaling suffices for 8-bit activations, or whether a group scale $G=128$ is mandatory (as in W4A4), and whether Hadamard rotation (`_rotate_and_requantize`) is needed.
   * *What needs to be run:* An evaluation of model perplexity (the `lm-eval` tests or `bench/w4m.py`) on the quantized weights of the Qwen3.5 model.
3. **Optimal block (tile) sizes and VGPR occupancy:**
   * The optimal tiling of the HIP/Triton W4A8 kernel for 60 CU RDNA2 cannot be determined without measuring register pressure (*register spilling*).
   * *What needs to be run:* Compilation of the kernel via `hipcc` with a register usage profiling flag (`--save-temps` / `rocprof`).

[exited with code 0]
