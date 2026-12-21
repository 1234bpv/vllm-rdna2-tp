# vLLM on 2× Navi21 (gfx1030) - test machine

Working log and configuration. Supplement to `server-config-test-machine.md`.

Goals: tensor parallelism on gfx1030, offloading the inactive KV cache to RAM,
low-bit KV quantization with acceptable speed, context 262 144.

---

## 1. Environment

| Component | Version |
|---|---|
| ROCm | 7.2.4 (`hipconfig` 7.2.53211) |
| PyTorch | 2.13.0+rocm7.2 |
| Triton | 3.7.1 |
| RCCL | 2.27.7 (from the torch wheel) |
| vLLM | main, `c296851a7` (18.08.2026) |
| venv | `~/vllm-env` |
| vLLM tree | `~/vllm` (editable install) |

gfx1030 is present in `torch.cuda.get_arch_list()` of the official rocm7.2 wheel -
so PyTorch did not need to be patched.

### Build

`~/build-vllm.sh`. Key points:

```bash
export PYTORCH_ROCM_ARCH=gfx1030
export VLLM_TARGET_DEVICE=rocm
export SETUPTOOLS_SCM_PRETEND_VERSION_FOR_VLLM=0.0.0   # clone made with --depth 1, no tags
pip install -e . --no-build-isolation --no-deps
```

**gfx1030 is in `HIP_SUPPORTED_ARCHS` in `CMakeLists.txt:52`** - all 51 targets
built on the first attempt, without source changes. Build time ~10 min on 48 threads.

Minor issues that had to be worked around:

* `amdsmi` does not install directly from `/opt/rocm/share/amd_smi` - the directory
  is read-only, and `setuptools` cannot update the timestamp of `amdsmi.egg-info`.
  Fix: copy it to a writable directory and install from there.
* `requirements/build/rocm.txt` lags behind `main`: it pins torch 2.11/ROCm 7.1,
  whereas `requirements/cuda.txt` is already at 2.13.0. We used 2.13.0+rocm7.2 -
  matching the installed ROCm 7.2.4.

---

## 2. Hardware limits of the platform

### Compute

| Test | Result |
|---|---|
| rocBLAS fp16 GEMM 4096³ | 23.22 TFLOPS |
| Triton `tl.dot` fp16 2048³ (untuned) | 11.53 TFLOPS |

RDNA2 has neither MFMA (CDNA) nor WMMA (RDNA3+) - there are no matrix units at all.
Triton remains functional: `tl.dot` compiles and gives a correct result
(max err 0.125 with fp16 accumulation), falling back to plain FMA/dot2.
**This removes the main risk** - all Triton backends of vLLM (TRITON_ATTN,
gated-delta-net, TurboQuant) are available in principle.

### Exchange between the cards

```
GPU0 (RX 6800)  ─ PCIe 16 GT/s x16 ─┐
                                     ├─ root complex (Haswell-EP) ─ 2 hops
GPU1 (RX 6800 XT) ─ PCIe 16 GT/s x16 ┘
```

**There is no P2P between the GPUs.** `torch.cuda.can_device_access_peer(0,1) == False`.
The cause is visible in the KFD topology:

```
node 2 (sienna_cichlid): p2p_links -> only node 1 (CPU)
node 3 (sienna_cichlid): p2p_links -> only node 1 (CPU)
```

The kernel does not declare a GPU↔GPU link, although Large BAR is enabled (BAR0 = 16 GB on both
cards - this is not the cause). The cards are attached to different root ports of Haswell-EP;
the driver does not bring up P2P through the root complex of Intel E5 v3.

Consequence for vLLM: `QUICK_REDUCE`, `CUSTOM`, `SYMM_MEM` are unavailable -
all of them require direct access to the neighbor's memory. Only `PYNCCL` remains,
which stages data through the host.

Measured all-reduce (fp16, RCCL, correctness verified):

| Size | Time | busbw |
|---|---|---|
| 1 MiB | 0.239 ms | 4.08 GiB/s |
| 4 MiB | 0.650 ms | 6.01 GiB/s |
| 16 MiB | 2.845 ms | 5.49 GiB/s |
| 64 MiB | 11.131 ms | 5.61 GiB/s |
| 256 MiB | 43.857 ms | 5.70 GiB/s |

The ceiling of ~5.7 GiB/s, against ~31.5 GB/s theoretical for PCIe x16 16 GT/s - the price
of the double copy through the host.

### RCCL warnings to take into account

Both concern system stability, not only speed:

1. `kernel.numa_balancing = 1` - RCCL explicitly names this as a source of variability.
   It can be disabled without a reboot: `sudo sysctl -w kernel.numa_balancing=0`.
2. `iommu=pt` is absent from the kernel command line - RCCL warns that this
   "can lead to system instability or hang". **Checked on 18.08: this is unrelated to our
   problems** (see §6.7); no reboot is needed.
   `~/enable-iommu-pt.sh` is kept in case it is needed.

---

## 3. Model

llama.cpp works with GGUF, vLLM does not (for this architecture). An
HF checkpoint is needed: 27B in fp16 is ~54 GB against 32 GiB of VRAM. The 4-bit one was taken:

**`philbert440/Qwen3.8-27B-W4A16-AWQ`** -> `~/models/Qwen3.8-27B-AWQ`

* format `compressed-tensors` / `pack-quantized`, W4A16, group 128, asymmetric
* 18.7 GB (4-bit linear layers + fp16 embed/lm_head with a vocabulary of 248 320 + ViT)
* `model-mtp.safetensors` - the MTP head is preserved
* the vision tower is kept in fp16 (in the `ignore` list)

### Architecture - important for all three goals

`Qwen3_5ForConditionalGeneration`, **hybrid**:

```
layer_types: 48 × linear_attention  +  16 × full_attention   (every 4th)
head_dim 256, 24 attention heads, 4 KV heads, vocab 248 320
max_position_embeddings 262 144
```

`linear_attention` is a gated delta net with a constant-size recurrent state (Mamba-like),
it has no KV cache at all. So only 16 layers pay for the KV cache:

```
16 layers × (256 + 256) × 4 KV heads × 2 bytes = 64 KiB per token in fp16
```

The same calculation as for llama.cpp. For 262 144 tokens:

| KV dtype | Total | Per card at TP=2 |
|---|---|---|
| fp16 | 16 GiB | 8 GiB |
| fp8 | 8 GiB | 4 GiB |
| 4-bit | 4 GiB | 2 GiB |

Weights at TP=2 take ~9.4 GB per card out of 16 GiB. So the full context
262 144 is out of reach in fp16, tight in fp8, and comfortable at 4 bits.

---

## 4. KV-cache quantization: what is available

`vllm/config/cache.py` lists, among others:

```
fp8_e4m3, fp8_e5m2,
turboquant_k8v4, turboquant_4bit_nc, turboquant_k3v4_nc, turboquant_3bit_nc,
int4_per_token_head, int8_per_token_head, nvfp4
```

**TurboQuant is implemented entirely in Triton** (`vllm/v1/attention/ops/turboquant_soa/`,
`triton_turboquant_decode.py`, `triton_turboquant_store.py`) - not a single line of
CUDA C++. This is critical: on gfx1030 it is workable in principle, unlike
paths that depend on CUTLASS or MFMA. `vllm/platforms/rocm.py` explicitly mentions
turboquant in the backend selection logic.

### What third-party studies say

A vLLM study (2 May 2026, H100) on quality:

| Preset | Compression | Accuracy recovery | Throughput |
|---|---|---|---|
| fp8 | 2.0× | >98% | = BF16 |
| turboquant_k8v4 | 2.4× | >98% | 75-80% |
| turboquant_4bit_nc | ~3.4× | ~96% | 73-75% |
| turboquant_k3v4_nc | ~3.7× | -20 pp on hard tasks | 66-73% |
| turboquant_3bit_nc | ~3.8× | -20 pp | 66-73% |

Their conclusion is: "fp8 as the typical choice, 4bit_nc only under memory shortage".

**But this conclusion does not carry over to gfx1030 directly.** It rests on the fact
that the H100 computes attention *directly* in fp8 on tensor cores, so fp8 KV
is free. RDNA2 has neither fp8 nor tensor cores: fp8 KV here must also be
unpacked in software before attention, which is exactly what
TurboQuant does. The overhead difference on which the vLLM recommendation is based
should shrink on this platform. This must be measured, not assumed.

According to external studies at 4 bits, the best quality comes from KIVI (KV4 keeps
accuracy) and KVQuant; TurboQuant 4bit-nc with normalization correction is the one among
them that has ready-made Triton kernels and integration in vLLM.

---

## 5. KV offloading to RAM

`OffloadingConnector` - **officially documented to support ROCm**
(`docs/features/kv_offloading_usage.md`).

```
--kv-transfer-config '{
  "kv_connector": "OffloadingConnector",
  "kv_role": "kv_both",
  "kv_connector_extra_config": {"block_size": 64, "cpu_bytes_to_use": 34359738368}
}'
```

Mechanics: completed KV blocks are copied into pinned host memory
asynchronously, in parallel with computation; on a hit they return to the GPU.
There is also a multi-tier mode `TieringOffloadingSpec`, with a tier on disk (NVMe).

A clarification of the formulation of the goal: this is an **extension of the prefix cache**, not
swapping of the active sequence. That is, it does not give a single sequence a context
larger than VRAM; it frees VRAM by keeping already computed blocks in RAM for
reuse. For an agentic loop with a long shared prefix, the effect is
the one that is desired, but the mechanism is different, and the context limit of a single
sequence is still set by VRAM.

---

## 6. Launch problems on gfx1030 and their causes

None of them is described in the vLLM documentation - all were found by measurement.

### 6.1 `LLVM ERROR: Cannot select: intrinsic %llvm.amdgcn.fdot2.bf16.bf16`

The model defaults to bfloat16 (as in the checkpoint). The Triton kernels
lower `tl.dot` over bf16 to the instruction `v_dot2_bf16_bf16`, **which RDNA2
does not have** - bf16 dot variants appeared only in gfx11. Compilation fails during
the profiling run, and the worker dies without an understandable message.

Fix: `--dtype float16`. RDNA2 has `v_dot2_f32_f16`, and the fp16 path
compiles. Losing the bf16->fp16 range is not critical for inference with this model,
but it is a trade-off, not an equivalent replacement.

### 6.2 The vision encoder requires 128 GiB

```
torch.OutOfMemoryError: Tried to allocate 128.00 GiB
  ... vllm/model_executor/layers/attention/mm_encoder_attention.py:550 _forward_sdpa
  ... vllm/v1/attention/ops/vit_attn_wrappers.py:246 apply_sdpa
```

ViT got the `TORCH_SDPA` backend, which on gfx1030 has neither a flash- nor a
memory-efficient kernel and falls back to the "mathematical" path - it materializes
the dense attention matrix in full.

The reason SDPA was chosen is **a gap in the architecture classification** in
`vllm/platforms/rocm.py`:

```python
_ON_GFX1X = any(arch in _GCN_ARCH for arch in ["gfx11", "gfx12"])
_ON_GFX9  = any(arch in _GCN_ARCH for arch in ["gfx90a", "gfx942", "gfx950"])
_ON_CDNA  = any(arch in _GCN_ARCH for arch in ["gfx9", "gfx1250"])
_ON_RDNA  = _ON_GFX1X and not _ON_CDNA
```

**gfx1030 falls into no category**: `on_gfx9()`, `on_cdna()`,
`on_rdna()`, `on_gfx1x()` all return False. In `get_vit_attn_backend`
each branch checks one of these flags, so RDNA2 falls through to the final
`return TORCH_SDPA`.

This also explains the unresolved upstream bug
[vllm#38107](https://github.com/vllm-project/vllm/issues/38107) -
"abnormally bad performance on gfx1030": the card takes the most generic path everywhere,
because the platform does not recognize it.

Workaround without changing the sources: `--mm-encoder-attn-backend TRITON_ATTN`.

### 6.3 `expandable_segments:True` breaks the allocator

An attempt to reduce fragmentation via `PYTORCH_HIP_ALLOC_CONF=expandable_segments:True`
fails where memory is deliberately ample:

```
File "vllm/distributed/device_communicators/pynccl.py", line 143
    data = torch.zeros(1, device=device)
torch.AcceleratorError: CUDA error: out of memory (hipErrorOutOfMemory)
```

A 4-byte allocation fails. On ROCm 7.2.4 + gfx1030 this allocator mode
does not work - do not enable it.

### 6.4 Multi-hour first launch: FLA autotuning

The most serious finding. After fixing 6.1-6.3 the server came up, but
hung during the profiling run: workers at 213% CPU, the GPU almost idle,
the Triton cache grows by **one kernel per ~7 min**.

What was being compiled was `chunk_gated_delta_rule_fwd_kernel_h_blockdim64` - the kernel of
gated delta net, that is, the path of the 48 linear layers. The cause is a combination of two things:

* Without matrix units, Triton unrolls `tl.dot` into long FMA chains;
  LLVM spends minutes instead of seconds on each configuration.
* The FLA kernels autotune over large grids:

| File | Configurations |
|---|---|
| `chunk_scaled_dot_kkt.py` | 3 BK × 3 warps × 3 stages = **27** |
| `solve_tril.py` | 4 warps × 4 stages = **16** ×3 sites |
| `chunk_o.py` | BK × BV × warps × 3 stages - **dozens** |
| `chunk_delta_h.py` | 2 × 2 × 2 = **8** |
| `l2norm.py`, `cumsum.py`, `kda.py`, `wy_fast.py` | 11 more sites |

In total, 17 autotuning sites. At minutes per configuration this means hours.

**Patch.** `vllm/third_party/flash_linear_attention/ops/utils.py` gained
`is_rdna2` and `narrow_autotune()`, and all 17 sites are wrapped with it.
Tile sizes (BK/BV/BS/BT) are kept, since they really affect speed;
only `num_warps` and `num_stages` were collapsed to a single combination (4 warps,
2 stages). For `chunk_delta_h` this is 8 -> 2 configurations.

The full search is restored by the variable `FLA_FULL_AUTOTUNE=1` - it will be needed
if one has to look for optimal parameters specifically for RDNA2.

This is most likely also the main component of
[vllm#38107](https://github.com/vllm-project/vllm/issues/38107): the user
could have measured speed while autotuning was running, or on configurations selected
for architectures with matrix units.

### 6.5 Garbage output from ROCM_ATTN

The first successful launch gave a functional server, but the answer was meaningless:
to a prompt about a Python function the model produced two tokens `车友` and stopped.
That is, a numerical error, not a crash.

By default the platform puts `ROCM_ATTN` first in the priority list
(`_get_backend_priorities`). This is the kernel from `csrc/rocm/attention.cu`, built
around MFMA:

```c
#if defined(__HIPCC__) && (defined(__gfx90a__) || defined(__gfx942__) || defined(__gfx950__))
  #define __HIP__MFMA__
```

On gfx1030 it compiles, but it takes the generic branch without these instructions.
Workaround: `--attention-backend TRITON_ATTN` (in the script this is `BACKEND`, the default
value is already TRITON_ATTN).

### 6.6 TRITON_ATTN does not fit into LDS at head_size=256

```
triton.runtime.errors.OutOfResources: out of resource: shared memory,
Required: 139264, Hardware limit: 65536
```

RDNA2 has **64 KiB of LDS per workgroup**; the architectures for which the typical tiles
were chosen have 160+ KiB. Each stage of the software pipeline keeps in LDS the
K and V tiles:

```
2 × TILE_SIZE × HEAD_SIZE × element_size   (per stage)  +  Q block
```

At `TILE_SIZE=32`, `HEAD_SIZE=256`, fp16 this is 32 KiB per stage - so two
stages no longer fit. And head_size 256 is exactly what this model has.

**Patch** in `vllm/v1/attention/ops/triton_unified_attention.py`: added
`_rdna2_lds_limit()` and parameter selection for the limit directly before the kernel
launch. The tile is reduced until it fits with two stages (16 instead of
32 -> 40 KiB); one stage remains the last resort, because without a pipeline there is nothing
to hide memory latency. `num_warps` is fixed at 4 - 128 threads at
256 VGPRs per SIMD.

### 6.7 ⚠️ KEY FINDING: RCCL collectives on this machine are unreliable

After fixing everything above, the server came up, but the answer was
meaningless. Bisection on a control model (Qwen3-0.6B, dense, without
quantization, without GDN, head_dim 128) separated the causes cleanly:

| Configuration | Response to "The capital of France is" |
|---|---|
| **TP=1** | ` Paris. The capital of Italy is Rome. The capital of Spain is Madrid…` ✅ |
| **TP=2** | ` dsp dsp dsp dsp dsp dsp dsp…` ❌ |

The same model, the same kernels. **The problem is not in the model, nor in the gfx1030 kernels -
it is in the tensor-parallel path.** The vLLM kernels (Triton attention, GEMM, fp16,
sampling) work correctly on gfx1030.

#### What exactly breaks

A direct test of collectives (`scratchpad/devmap.py`), 4 elements, rank r sends
the value r+1, with the buffer pre-filled with −1:

```
[rank0] cuda:0 -> AMD Radeon RX 6800     src=[1,1,1,1]  dst=[2,2,2,2, -1,-1,-1,-1]   ❌
[rank1] cuda:1 -> AMD Radeon RX 6800 XT  src=[2,2,2,2]  dst=[1,1,1,1,  2, 2, 2, 2]   ✅
```

rank0 writes **the other rank's** segment at offset 0, and **never writes its own**
(−1 remains there). rank1 is flawless in this respect. The mapping of ranks to
devices is correct (different PCI addresses, different UUIDs).

Summary by operation:

| Operation | Status |
|---|---|
| `all_reduce` | always correct |
| `broadcast` | correct |
| `reduce_scatter` | sometimes correct, sometimes not |
| `all_gather` (both APIs) | **broken in 9 of 10 runs** |

The failure is fixed at communicator creation and persists until the end of the
process. So an in-place check during operation will not help: one must either
fix the cause, or check at startup and restart.

Besides wrong data, something harsher also happens:
`all_reduce` followed immediately by `all_gather` sometimes gives
`hipErrorIllegalAddress`. The same illegal access killed the worker also when
bypassed via all_reduce, i.e. **the root cause lies deeper than all_gather**.

Did not help: `NCCL_P2P_DISABLE`, `NCCL_SHM_DISABLE`, `NCCL_ALGO=Ring`,
`NCCL_PROTO=Simple`/`LL`, `NCCL_MAX_NCHANNELS=1`, `NCCL_P2P_LEVEL=SYS`,
`NCCL_CUMEM_ENABLE=0`, the system RCCL from `/opt/rocm` instead of the one in the
torch wheel. That is, this is not a question of choosing the transport or the algorithm.
#### Cause: localized, the IOMMU hypothesis is refuted

⚠️ At first I suspected DMA translation via IOMMU - RCCL warns at every start
about a missing `iommu=pt`, and the kernel configuration confirmed this
(`CONFIG_INTEL_IOMMU_DEFAULT_ON=y`, `DMA_LAZY`, passthrough disabled).
**The check on 18.08 refuted this hypothesis - a reboot with `iommu=pt`
is not needed:**

* there are no DMAR errors in the log at all;
* both cards are under one `dmar1` block, each in its own group - no asymmetry
  at this level;
* a direct test (`scratchpad/hostmem.hip`) showed that the GPU kernel **on both
  cards** reads and writes pinned host memory flawlessly, and both `mapped`
  and `coherent` - that is, exactly the mechanism used by the RCCL transport -
  is sound at the hardware level.

Measurements over 20 iterations of each operation (18.08.2026, stock voltage):

| Operation | Result |
|---|---|
| `all_reduce` | **0 errors out of 20** ✅ |
| `broadcast` | **hangs indefinitely** ❌ |
| `reduce_scatter` | 20 of 20 wrong on one rank ❌ |
| `all_gather` | 20 of 20 wrong on one rank ❌ |

That is, only symmetric reduction works; everything that requires address-based delivery
of segments is broken.

The failure is tightly bound to **the physical RX 6800 card (04:00.0)**: when exchanging
`HIP_VISIBLE_DEVICES=1,0` it moves with it to the other rank. The same card
gives a page fault at zero address in `dmesg`
(`[gfxhub] page fault ... address 0x0000000000000000, client UTCL2 (TCP)`).

**None** of the following helped: `NCCL_P2P_DISABLE`, `NCCL_SHM_DISABLE`,
`NCCL_ALGO=Ring`, `NCCL_PROTO=Simple`/`LL`, `NCCL_MAX_NCHANNELS=1`,
`NCCL_P2P_LEVEL=SYS`, `NCCL_CUMEM_ENABLE=0`, `NCCL_DMABUF_ENABLE=0`,
`NCCL_NET_GDR_LEVEL=0`, `NCCL_NET=Socket`, the system RCCL from `/opt/rocm`
instead of the one in the torch wheel. The choice of transport and algorithm makes no difference.

The transport chosen by RCCL (with `NCCL_DEBUG=INFO`):

```
Check P2P Type isAllDirectP2p 0 directMode 0
Channel 00 : 0[4000] -> 1[7000] via SHM/direct/direct
Connected all rings, use ring PXN 0 GDR 1
```

Thus this is a fault in **the inter-process part of the RCCL SHM transport** on this pair
of cards, not in the hardware and not in the kernel. A counterexample that confirms this: llama.cpp
computed correctly on both cards all night long - it exchanges data through the ordinary
`hipMemcpy`, without direct access of the GPU kernel to foreign buffers.

#### Workaround in vLLM - works, tensor parallelism is brought up

Since `all_reduce` is reliable, the remaining operations are expressed through it:

| Operation | Emulation | Cost |
|---|---|---|
| `all_gather` | own chunk into a zeroed buffer at its own offset, then sum | ×2 exchange |
| `reduce_scatter` | `all_reduce` over the full buffer, then cut out one's own chunk | ×world exchange |
| `broadcast` | all except the source submit zeros, then sum | ×1 |

Implemented in `vllm/distributed/device_communicators/base_device_communicator.py`.
The flag is registered in `vllm/envs.py` as `VLLM_ROCM_COLLECTIVES_VIA_ALLREDUCE`
(default `1`, disabled with the value `0`). **Registration is mandatory:** vLLM passes to
workers only the `VLLM_*` variables known to it, so an unregistered variable
does not reach them and the workaround silently stays off.

The branch applies only on gfx103x - on other architectures the value is
ignored.

#### Result

| Model | TP | Output on "The capital of France is" |
|---|---|---|
| Qwen3-0.6B | 1 | ` Paris. The capital of Italy is Rome…` ✅ |
| Qwen3-0.6B | 2 (before workaround) | ` dsp dsp dsp dsp…` ❌ |
| Qwen3-0.6B | 2 (with workaround) | ` Paris. The capital of Italy is Rome…` ✅ |
| **Qwen3.8-27B W4A16** | **2 (with workaround)** | ` Paris.\nThe capital of Germany is Berlin.\nThe capital of Italy is Rome…` ✅ |

**Tensor parallelism on gfx1030 works.** The 27B model is split across two cards
(weights 8.91 GiB per card), the output is correct.

### 6.8 Periodic illegal memory access at startup

Even with the working workaround, the launch does not always succeed: in about half of
cases the worker dies during the profiling run with

```
test-machine:400001:400001 [0] [FATAL ERROR]: HIP failure:
    'an illegal memory access was encountered'
```

The prefix `host:pid:tid [0]` is the RCCL format, so it is this prefix that catches the error. In
`dmesg` this is the same page fault at address 0x0 on card 04:00.0.

One component was removed: my emulation was first calling
`torch.distributed.all_reduce`, whereas vLLM performs all_reduce through its own
communicator `pynccl`. Two different RCCL communicators on one device - and the
fatal error arrived right after the first activation of the workaround. After the
switch to `self.all_reduce` (that is, to the same pynccl), things became noticeably better,
but the failure remained periodic.

⚠️ For this reason, one should not draw conclusions from a single failed attempt: I twice
wrongly attributed this failure to my edits of the tile sizes, and only when the
restored working configuration failed did it become clear that the cause lay elsewhere.

Disabling the vision encoder (`--limit-mm-per-prompt`) does not help, although
the failure does occur exactly during the initialization of the encoder cache.

### 6.10 The root of the unreliability: there is no P2P between these cards (18.08)

The check that should have been done first:

```
torch.cuda.can_device_access_peer(0,1) = False
torch.cuda.can_device_access_peer(1,0) = False
```

Two consumer Navi21 cards on different PCIe ports without P2P support in amdgpu. The consequences
spread across everything that until now looked like separate problems:

* **RCCL transport is only `SHM`,** that is, through host memory with the participation
  of CPU proxy threads. Hence 490 µs per exchange of 10 KiB.
* **`NCCL_SHM_DISABLE=1` gives `illegal memory access`** - without SHM the library
  tries P2P, which does not exist. This is most likely the cause of §6.8.
* **vLLM's own all-reduce is impossible:** it relies on IPC handles of device
  memory. On ROCm, vLLM does not even check P2P (it assumes XGMI), so
  `--disable-custom-all-reduce` is mandatory here.

#### Collective failure - unstable, ~50/50

The most important clarification of §6.7. The corruption of `all_gather`/`reduce_scatter` **is not
deterministic**: it is decided during initialization of the communicator and then remains
stable for the whole lifetime of the process (90 checks out of 90 either fail, or do not).

| Run | Result |
|---|---|
| baseline, run 1 | 0 errors of 90 per operation |
| baseline, run 2 | `all_gather` 90/90 wrong on rank 0 |

For this reason **all single measurements of RCCL switches are noise.** I was already
caught by this: `NCCL_SHM_DISABLE`, `NCCL_SHM_LOCALITY`, `NCCL_PROTO=LL` in turn
seemed to be remedies, but were not confirmed on repetition. Any check
of the configuration here requires at least 6-8 runs.

The `NCCL_DEBUG=INFO` logs with subsystems `INIT,GRAPH,TUNING` for a good and a
bad run **match completely** - the same topology, the same 2 channels,
the same rings. That is, this is not a choice of configuration, but a race during the establishment of the
connection.

This same "coin toss" explains the periodicity of §6.8.

#### What works flawlessly: `send`/`recv`

| Operation | Result |
|---|---|
| `send`/`recv` | 3 runs × 100 checks, **0 errors** |
| `all_reduce` | correct always, but 490 µs |
| `all_gather`, `reduce_scatter` | ~50% of runs completely wrong |
| `broadcast` | hangs |

A point-to-point exchange does not touch the broken path. That is why pipeline parallelism
is the natural option for this machine, and that is exactly why it is worth bringing it to working order.

#### PP=2: not working yet

`--pipeline-parallel-size 2 --tensor-parallel-size 1` starts (KV cache 188 897
tokens at CTX=32768), but:

* the first request returns garbage (`,昭/;` for the prompt `Hello`);
* the next one hangs with `TimeoutError: RPC call to sample_tokens timed out`.

`py-spy` during the hang shows that **both workers are idle** in their
command-waiting loop, while `EngineCore` waits on the input queue. That is, the pass has already
completed, and it is the response itself that gets lost. The cause has not yet been found.

### 6.11 ⚠️ KEY FINDING: three "hangs" were overheating (18.08)

Three system stops in one day. The first two I explained incorrectly, and it is worth recording
how exactly this happened, so as not to repeat it.

| Time | What I decided at the time | In fact |
|---|---|---|
| 05:41 | `pkill -9` hung `kfd_process_wq_release` | plausible, but not verified |
| 16:12 | lack of VRAM on the card driving the display at `UTIL=0.92` | **not confirmed** |
| 17:23 | - | **over-temperature, emergency shutdown by the driver** |

At 17:23 the log stated the cause in plain text:

```
amdgpu 0000:04:00.0: ERROR: GPU over temperature range(SW CTF) detected!
amdgpu 0000:04:00.0: ERROR: System is going to shutdown due to GPU SW CTF!
```

Then the standard `systemd-shutdown` follows, with file system synchronization - that is,
it was not a freeze but a controlled emergency shutdown. I withdraw the VRAM hypothesis:
RAM and swap were free, and after lowering `UTIL` to 0.86 VRAM had
3 GiB of headroom - and the system shut down anyway.

#### Why the overheating started exactly now

This is a direct consequence of §7.3. Before graph capture, the cards spent most of their time
**idling** on collectives - decode at 5 tokens/s meant that the GPU was mostly waiting.
The graphs raised decode to 17.5 tokens/s precisely by removing the idle time, and the cards
for the first time went under a prolonged full load that the cooling did not withstand.

#### Measurements

Synthetic test (dense fp16 GEMM 4096³ in a loop, `vllm-bench/thermal.py`,
emergency abort at 95 °C):

| Card | Power | Junction | Time to 95 °C |
|---|---|---|---|
| 04:00.0 RX 6800 (limit 203 W) | 182 W | 95 °C and rising | 34 s |
| 07:00.0 RX 6800 XT (limit 289 W) | 228 W | 95 °C and rising | 38 s |

**Key observation:** at junction 95 °C the edge reading is only 76 °C - the gap
17-19 °C. The standard fan curve follows the edge sensor, for which 76 °C is entirely
normal, so the fan stayed at 40-45% and did not help. At **full** 3100
rpm the 04:00.0 card still reached 95 °C, only in 80 s instead of 34 -
that is, the fan on its own is not enough.

Lowering the power cap did not work: `power1_cap_min` = 186 W, while the card already
draws 182. A frequency limit works:

| SCLK limit | Power | Junction, steady state (200 s) |
|---|---|---|
| 1900 MHz (before) | 182 W | 95 °C and rising -> CTF |
| **1600 MHz** | 135 W | **85-86 °C stable** |
| 1350 MHz | 121 W | 79-80 °C stable |

#### Measures taken

* `gpu-thermal-guard.service` - a watchdog that controls the fans **by
  junction temperature**, not the edge (the standard curve does not do this), and
  emergency-resets SCLK to 1000 MHz at 93 °C. Under the same synthetic
  load that previously led to CTF: 5 min, stable 85-86 °C,
  2700 rpm, the emergency reset was not needed.
* `gpu-tune.sh`: `SCLK_MAX` 1900 -> **1600**.
* `gpu-hang-mitigations.sh` (from the post-mortem of 16:12, remains useful):
  `amdgpu.gpu_recovery=1`, `nmi_watchdog=1`, `kernel.hardlockup_panic=1`,
  `kernel.hung_task_panic=1`. Requires a reboot.
* Logs and benches were moved from `/tmp` (tmpfs) to `~/vllm-logs`, `~/vllm-bench`:
  because of this, the log of the 16:12 hang was lost irrecoverably.

#### Cost

| SCLK | Prefill throughput, tokens/s | Decode throughput, tokens/s | Junction under vLLM |
|---|---|---|---|
| 1900 | 321 | 15.5 | 74 °C, but 93 °C during prefill at 64k |
| 1800 | 307 | 14.9 | 72 °C |
| **1600** | **276** | **13.7** | 70 °C |

The loss of 22% speed is a deliberate price for the machine not to shut down. On a
long prefill (64k tokens), even 1900 MHz with the watchdog gave 93 °C, so
a margin is needed.

Separately, it is worth checking physically: the edge->junction gap of 17-19 °C on both
cards is large even for RDNA2, and 04:00.0 runs hotter than the XT at lower
power. This looks like dried-out thermal paste or a constricted airflow between
the two cards.

### 6.9 Minor items

* `pkill -f "vllm serve"` kills its own shell: the command line contains the sought
  pattern. Use `pkill -f "[v]llm serve"`.
* Killing the parent process is not enough: the workers remain and hold VRAM,
  after which the next launch fails with
  `Free memory on device cuda:0 (2.68/15.98 GiB) ... less than desired GPU
  memory utilization`. For this, there is `models/vllm-stop.sh`, which kills the remaining workers
  and waits for the memory to be actually released.

---

## Changes made to the sources

Everything is collected in `~/vllm-gfx1030.patch` (`git diff` in `~/vllm`).

| File | Change |
|---|---|
| `vllm/platforms/rocm.py` | `_ON_GFX10` / `on_gfx10()` - recognition of RDNA2, which was missing; ViT on gfx103x goes to TRITON_ATTN instead of TORCH_SDPA |
| `.../flash_linear_attention/ops/utils.py` | `is_rdna2`, `narrow_autotune()` |
| remaining 8 files in `ops/` | 17 sites `configs=[...]` wrapped in `narrow_autotune(...)` |

Deliberately **not** done: gfx10 was not added to `_ON_RDNA`. The branches that check
`on_rdna()` rely on matrix units (WMMA), which RDNA2 does not have -
such a generalization would open the way to kernels that will not work here.

---

## 7. Speed: why vLLM was several times slower than llama.cpp

The first working launch gave prefill throughput of ~70 tokens/s against 409 in llama.cpp.
This is the essence of the open [vllm#38107](https://github.com/vllm-project/vllm/issues/38107).

The base is healthy: rocBLAS fp16 GEMM 4096³ gives 22.8 TFLOPS. The problem lies in the choice of
tile sizes for the Triton W4A16 kernel, through which **every** linear
layer passes. In `triton_w4a16.py` the selection branch checks `on_gfx1x()`, which is false for gfx1030,
so RDNA2 received tuning **for MI300** (304 CU, 64-wide wavefronts).

Measurements on RX 6800 (K=5120, group=128):

| Tile (M×N×K) | M=2048, N=5120 | M=2048, N=17408 |
|---|---|---|
| 128×128×32 - MI300 branch, was active | 1.88 TFLOPS | 1.84 TFLOPS |
| 128×32×64 - RDNA 3.5 branch | 3.77 TFLOPS | 3.56 TFLOPS |
| **32×128×32 - selected** | **9.43 TFLOPS** | **9.53 TFLOPS** |

A 128×128 tile on RDNA2 does not fit into 256 VGPRs and spills to memory. A tile narrow
in M and wide in N gives five times more.

**Result:** prefill throughput 70 -> **267.8 tokens/s**, that is, at the level of llama.cpp
(270.8 with MTP). TTFT for 6000 tokens: 88.5 -> 22.5 s.

### 7.1 The real cause of slow decoding (18.08, profile)

For a long time I believed that decode was limited by the same W4A16 kernel. **This turned out to be false.**
Arithmetic from micro-measurements gave 102 ms of GEMM out of 198 ms per token, but it did not
describe the real model. The torch profile (20 decode steps, TP=2) put everything
in its place:

| Item | Share of GPU time | Calls | Per call |
|---|---|---|---|
| **`vllm::all_reduce`** | **53.7%** | 2580 | **490 µs** |
| `wvSplitK_int4_g` (new decode kernel) | 15.3% | 5120 | 70 µs |
| `aten::mm` (mostly prefill) | 14.6% | 980 | - |
| rest (element-wise GDN operations) | ~16% | tens of thousands | 2-6 µs |

129 collectives per token (2 per layer × 64) at 490 µs each - that is 63 ms of
exchange alone. Computation has nothing to do with it.

**The root cause is hardware: there is no direct P2P between these cards.**

```
torch.cuda.can_device_access_peer(0,1) = False
torch.cuda.can_device_access_peer(1,0) = False
```

Therefore every RCCL collective has to go through host memory (`SHM` transport), and
no RCCL version will change this. This also explains the `illegal memory access` with
`NCCL_SHM_DISABLE=1`: RCCL then tries P2P, which does not exist.

A separately measured latency of `all_reduce` in a synchronous loop - 123-172 µs for
10 KiB (although the PCIe ceiling here is ~5-10 µs). In the model this comes to 490 µs:
the difference is the divergence of ranks, because in the `--enforce-eager` mode every step is
thousands of separate kernel launches from Python.

### 7.2 Decode kernel: `wvSplitK_int4_g` enabled on gfx1030

The vLLM tree has `rdna_hybrid_w4a16.py` - a hybrid: HIP skinny GEMM for M≤5
(decode) and Triton for larger M (prefill). It was gated off by the check
`on_gfx1x()`, which is false for gfx1030, and in `csrc/rocm/skinny_gemms_int4.cu` the body of
the kernel sits under `#if defined(__GFX11__) || defined(__GFX12__)`.

A check showed that RDNA2 has everything needed: wave32, 64 KiB LDS,
`v_dot2_f32_f16` and DPP `row_shr`. Only the bf16 variant of dot is absent
(`dot12-insts`, gfx11+), so for bf16 a fallback path on fp32 FMA was added.

Micro-measurement after enabling (M=1, the same shapes):

| Layer | Triton W4A16 | `wvSplitK_int4_g` | Gain |
|---|---|---|---|
| gate_up (K=5120, N=17408) | 816 µs | 85 µs | 9.6× |
| down (K=8704, N=5120) | 494 µs | 49 µs | 10.1× |
| o_proj (K=5120, N=5120) | 284 µs | 32 µs | 8.9× |

Error against the reference dequantization - 3·10⁻⁴, that is, the kernel is correct.
⚠️ The absolute "591 GB/s" figure here is overstated: 50 MiB of weights fit into the Infinity Cache
(128 MiB) and are re-read from it. In the model, the ceiling is the real 419 GB/s
(measured by copying a 512 MiB buffer).

**A/B on a live model** (6794 prompt tokens, 64 generation tokens, 3 runs each):

| | Prefill throughput, tokens/s | Decode throughput, tokens/s |
|---|---|---|
| `TritonW4A16LinearKernel` (before) | 253.9 | 5.05 |
| **`RDNAHybridW4A16LinearKernel`** | **315.9** | **5.35** |

Prefill +24%, decode only +6% - exactly because decode is held back by collectives, not by
computation. A switch for comparisons: `VLLM_ROCM_DISABLE_HYBRID_W4A16=1`.

⚠️ Units. At first I concluded that prefill had dropped sixfold, because I measured "words/s" on
random words, which tokenize quite differently. I will measure only in real
tokens from `usage.prompt_tokens` (`scratchpad/bench2.py`).

### 7.3 Graphs instead of eager mode - the largest lever on decode

If 490 µs per collective is mostly waiting for the slower rank, then what cures it is
not the transport but the elimination of divergence. In the `--enforce-eager` mode each decode step
consists of thousands of separate kernel launches from Python, and the two ranks inevitably diverge.

Removing `--enforce-eager` was hindered by one requirement, which vLLM states directly:

```
ValueError: max_num_seqs (256) exceeds available Mamba cache blocks (164).
Each decode sequence requires one Mamba cache block.
```

Every sequence holds a GatedDeltaNet state block, and for graph capture
there must be enough of them for all slots in the batch. It is sufficient to set `--max-num-seqs`.

**Result - threefold:**

| Mode | Prefill throughput, tokens/s | Decode throughput, tokens/s |
|---|---|---|
| `--enforce-eager` | 316 | 5.35 |
| **graphs (`EAGER=0`)** | **354** | **17.57** |
| llama.cpp for comparison | 270.8 | 16.6-27.3 |

So the suspicion was confirmed: decode was held back neither by computation nor by the
exchange bandwidth, but by the divergence of ranks. This also explains why the kernel `wvSplitK_int4_g`
gave only +6% - it accelerated what was not the bottleneck.

**vLLM is now faster than llama.cpp in prefill, and in the lower part of the range in
decode.** Stability: 6 cycles of 300 tokens - 17.3-17.4 tokens/s without dips.

### 7.4 Decode: what actually held it back

Here I was wrong about the diagnosis twice, and both times an end-to-end measurement, not the
profile, rescued me.

**False trail 1: "collectives are half the time".** The profile showed
`ncclDevKernel` at 49.4% of GPU time (130 calls per token at 414 µs each), and this
seemed an obvious bottleneck. I wrote my own all-reduce through
pinned host memory (§7.5) - and got **only +8%**.

The decisive measurement: disable the exchange altogether (`VLLM_ROCM_SKIP_ALL_REDUCE=1`,
the model result is wrong in this case, but the timing is visible):

| | Decode throughput, tokens/s | Step |
|---|---|---|
| with exchange | 18.56 | 54.0 ms |
| **without exchange at all** | **20.16** | 49.7 ms |

So **all collectives together cost 4.3 ms per token - 8% of the step, not 50%.**
The profiler counts the time of the waiting kernel as "occupancy", although during this time
the neighboring card does useful work. The absolute numbers in the profile are inflated roughly fourfold
(the step there 199 ms against 54 ms in reality).

**False trail 2: "the W4A16 decode kernel".** This patch (§7.2) gave +6%, because
it sped up what was not the bottleneck.

**What actually worked:**

| Change | Decode throughput, tokens/s |
|---|---|
| start of the day | 5.06 |
| graph capture instead of `--enforce-eager` | 13.70 |
| all-reduce through host memory | 14.85 |
| own matrix-vector kernel for `lm_head` | 18.56 |
| the same matrix-vector kernel for small GDN projections | **18.93** |

Figures are for the safe 1600 MHz; at 1900 MHz (after replacing the thermal paste) it will be
approximately 21.5.

### 7.5 `lm_head` - the largest single gain

In this checkpoint `lm_head` is **not quantized** (it is in the `ignore` list):
248320×5120 in fp16, that is, 1.18 GiB per card at TP=2, and it is read in full on
each decode step. On gfx1030, hipBLASLt picks for it a tile meant for large M:

| | Time | Share of memory roofline (3.02 ms) |
|---|---|---|
| hipBLASLt | 16.44 ms | 18% |
| `wvSplitK` (stock vLLM kernel) | 2.75 ms | ⚠️ **error 0.62 - the result is wrong** |
| `LLMM1` (stock vLLM kernel) | 2.59 ms | ⚠️ **error 0.46 - the result is wrong** |
| **own kernel in Triton** | **3.38 ms** | **89%** ✅ error 3.3e-04 |

The stock skinny kernels on gfx1030 build and run fast, but compute
incorrectly. All DPP reductions with `ROW_BCAST` in `skinny_gemms.cu` are correctly
guarded under `__HIP__GFX9__`, so the cause lies elsewhere and remained
unexplained. Therefore `vllm/model_executor/layers/rdna2_matvec.py` contains a simple
own kernel, and `use_skinny` for gfx10 is deliberately **not** enabled.

### 7.6 All-reduce through host memory

It gave less than promised (+8%), but the mechanism itself works and remains useful.
`csrc/rocm/host_all_reduce.cu`: each rank writes its own vector into its own slot
of the shared host memory, announces its step number, waits for the neighbor, and adds.

| fp16 elements | This kernel | RCCL |
|---|---|---|
| 5 120 (decode size) | **10.3 µs** | ~150 µs |
| 10 240 | 11.7 µs | ~120 µs |
| 40 960 | 26.3 µs | ~133 µs |
| 262 144 | 141.9 µs | ~150 µs ← RCCL wins beyond this size |

Subtleties that may cause trouble:
* **The step number is kept in memory, not in a kernel argument.** Arguments
  are frozen during graph capture, so an external counter would stay constant
  at every replay.
* **Double buffering by step parity** - so that a rank that ran one step ahead
  does not overwrite what the neighbor has not yet read.
* **A magic word in the segment.** Without it, rank 1 may attach to a segment from
  a previous (crashed) run, or start work before
  rank 0 has zeroed the memory.
* The segment name is agreed through a CPU group (gloo), because the RCCL `broadcast`
  hangs here.

Disabled via `VLLM_ROCM_HOST_ALL_REDUCE=0`.

### 7.7 Where the rest goes - and what I still do not know

The decode step is 52.8 ms. What has been measured reliably (by end-to-end A/B, not by profile):

| Item | Cost | How it was measured |
|---|---|---|
| all collectives together | 4.3 ms (8%) | disabling the exchange entirely |
| CPU scheduling | ~0 | `--async-scheduling` changes nothing |
| reading of weights (roofline) | ~18 ms | 7.63 GB per card ÷ 419 GB/s |

**Key measurement - batch scaling:**

| Simultaneous requests | Step | Total, tokens/s |
|---|---|---|
| 1 | 54 ms | 18.5 |
| 2 | 87 ms | 22.9 |
| 4 | 185 ms | 21.6 |

Each additional sequence adds 33-40 ms. If the bottleneck were the reading of the
weights, they would be shared among requests almost for free. Hence **the main item is
work per token, not per step**: the GDN layers, element-wise operations, concatenations.
This also explains why MTP loses (below) and why batching almost does not help.

⚠️ **The profile cannot be trusted here.** Under the FULL graph it is undercounted: the sum of
kernel durations gives 33 ms per step, while the GPU is busy 99% of the time, and the step lasts
54 ms. The absolute numbers are inflated fourfold (the step in the profile is 199 ms), and the
waiting kernel (`ar_kernel` or `ncclDevKernel`) is shown as "occupancy", although in
this time the neighboring card does useful work. This is exactly why I twice made a wrong
diagnosis (§7.4).

What to do next: each step has about 1650 small kernels in the 48 GDN layers
(1094 element-wise + 512 concatenations), that is, ~34 operations per layer around
the recurrent kernel itself. Merging them into one is a separate task on the layer itself.

### 7.8 MTP: the drafts are excellent, but the result is worse

The MTP head in the checkpoint works and is **accepted at 91.1%** - this is very good.
But decode drops from 18.9 to **5.6 tokens/s**.

The cause is the same as in the table above: with `num_speculative_tokens=1` the main
model processes 2 tokens per sequence per step, and the GDN layers can no longer
take the fast recurrent path (`fused_recurrent_gated_delta_rule_packed_
decode_kernel` is designed for exactly 1 token), and they switch to the heavier
chunked path. Graphs are nevertheless captured normally (FULL), so the problem is not in them.

That is, MTP here will become useful only after the GDN path gets cheaper for several
tokens. For now it is disabled.

### 7.9 Full breakdown of the decode step - by disabling components, not by profile

The profile under the FULL graph turned out to be unusable (§7.7), so the step was broken down
by switching off parts in turn. Everywhere except the baseline, the model output is deliberately
incorrect - only the time is measured (`VLLM_ROCM_ABLATE`, `VLLM_ROCM_SKIP_ALL_REDUCE`).

Step 53.6 ms, prompt 6794 tokens:

| Item | Cost | Roofline | Efficiency |
|---|---|---|---|
| Quantized GEMM | 20.9 ms (39%) | 15.6 ms | 75% |
| **Full attention** | **20.4 ms (38%)** | **0.13 ms** | **0.6%** |
| `lm_head` | 6.3 ms (12%) | 3.0 ms | 48% |
| Exchange between cards | 3.2 ms (6%) | - | - |
| GatedDeltaNet kernels | 1.8 ms (3%) | - | - |

The sum is 52.6 against a step of 53.6 - the breakdown is complete. Checked for additivity: all
together give 199.89 tokens/s (5.0 ms).

**Two conclusions, both contrary to my expectations.**

⚠️ **GatedDeltaNet does not need a speed-up.** It is 3% of the step. The decode branch is already
economical - exactly two fused kernels per layer (`causal_conv1d_update` and
`fused_recurrent_gated_delta_rule_packed_decode`), and the preparation of the inputs is
wrapped in `@torch.compile(fullgraph=True)`. I had planned to rewrite exactly this part and
would have wasted days on it for nothing. My earlier count of "~1650 small kernels per
step" was a division error: at the aten level there are only 515 concatenations **for the whole
profile**, not per step.

⚠️ **The profile underestimated attention by a factor of 33** (0.62 ms against 20.4). This is already the fifth
case in which the profile points in the wrong direction.

### 7.10 Attention: the launch grid is almost empty

Attention works roughly 150 times worse than the memory limit. The cause is not in the
computations, but in the parallelism.

In decode the grid of the 3D kernel is `(query_blocks × KV-heads × segments)`. One
token gives 1 block; at TP=2, 2 KV heads remain per card, and the number of segments in vLLM
is hard-coded as `NUM_PAR_SOFTMAX_SEGMENTS = 16`. In total **32 workgroups on 60 CUs**,
that is, two wavefronts per compute unit. Saturating memory requires
eight to sixteen.

| Segments | Decode throughput, tokens/s | Step |
|---|---|---|
| 16 (default) | 18.89 | 52.9 ms |
| 32 | 20.80 | 48.1 ms |
| **64** | **21.49** | **46.5 ms** |
| 128 | 20.00 | 50.0 ms |
| 256 | 19.47 | 51.4 ms |

64 is the optimum; beyond it, the overhead of the reduction exceeds the gain.
Controlled by `VLLM_ROCM_SOFTMAX_SEGMENTS`.

Separately, the Infinity Cache should be taken into account: 128 MiB per card. KV for 6800 tokens
at int4 is only 3.5 MB, that is, it fits entirely, and the roofline for attention is set not by
the 419 GB/s of DRAM, but by the speed of the cache (about 1.9 TB/s). The margin there is even larger.

### 7.11 MTP: the cause of the failure is the same grid

The first MTP attempt gave a drop of 18.9 -> 5.6 tokens/s with an excellent acceptance rate of 91.1%.
My explanation at the time ("GDN drops from the recurrent path to the chunked one") was
**false**: the speculative branch uses a different fused kernel,
`fused_sigmoid_gating_delta_rule_update`.

The real cause is in the condition for choosing the attention kernel:

```python
use_3d = not (... or max_seqlen_q > 1 or ...)
```

With speculation, 2+ tokens fall on each sequence, so vLLM switches to the
2D path with the grid `(query_blocks × KV-heads)` - in our configuration this means
**2 workgroups on 60 CUs** versus 128 in 3D.

For comparison, [this project](https://huggingface.co/kingjones777/Qwen3.8-27B-ROCmFP4-STRIX-MTP-GGUF)
on llama.cpp/gfx1151 with MTP has **30.30 tokens/s against 13.46 without it** (2.25×) at an
acceptance rate of 0.926, and separately notes that too large a number of drafts is harmful:
the optimum is `n=4`, while the default `n=16` halves the speed.

Patch: allow the 3D path also for several query tokens
(`VLLM_ROCM_ATTN_3D_SPEC`). This required enlarging the intermediate softmax buffers -
they are indexed **by tokens**, but were allocated by the number of sequences.

### The int4-KV kernel costs 7.5 times more than int8

The breakdown of the decode step showed that full attention takes ~20 ms against the memory
ceiling of 0.13 ms - a gap of 150 times, the largest in the whole step. Measurements
inside the server are not suitable here: each point requires a restart, which takes
9 min. Therefore the kernel was moved to a separate bench (`bench/attnbench.py`), which
calls `unified_attention` directly on the decode shapes (12 Q heads, 2 KV heads,
head_size 256, one query token, seq 6000).

| KV format | ms/layer | GB/s | ×16 layers |
|---|---|---|---|
| `int4_per_token_head` | 1.815 | 1.7 | **29.0 ms** |
| `int8_per_token_head` | 0.241 | 25.5 | 3.85 ms |
| `auto` (fp16) | 0.246 | 49.9 | 3.94 ms |

The difference holds over the whole range of softmax splitting (16/32/64/128
segments), so it is a property of the kernel itself, not an unsuccessful choice of grid.

The cause is structural: the sub-byte mode has its own kernel
(`ops/int4_per_token_head.py`), which, through packing two values into one byte,
makes **two** `tl.dot` calls instead of one (split-dot over the halves of the head) plus
unpacking of nibbles and subtraction of the zero point for every element. On CDNA
the multiplication would land on matrix units and the unpacking would be lost in their shadow; on
RDNA2 there are no matrix units, `tl.dot` unrolls into ordinary FMA, and all
additional arithmetic falls onto the critical path without any cover.

In hindsight this also explains why raising the number of segments from 16 to 64
gave such a noticeable gain (18.89 -> 21.49 tokens/s): it was rescuing precisely this
kernel - at 16 segments the int4 kernel cost 5.46 ms per layer, that is, 87 ms per step.

End-to-end check (prefill 6794 tokens, decode 150, SCLK 1600 MHz):

| KV format | Prefill throughput, tokens/s | Decode throughput, tokens/s |
|---|---|---|
| `int4_per_token_head` | 279.7 | 22.10 |
| `int8_per_token_head` | 311.2 | **30.29** |
| `fp8` | 321.9 | 29.89 |
| `auto` (fp16) | **330.8** | 30.22 |

int4 loses on both measures. The default in `run-vllm-qwen.sh` became int8: its decode
is the best, and it takes half the memory of fp16, that is, it leaves a context twice
as long. fp16 is worth choosing when prefill decides the outcome and the context is short.

A caveat about the micro-bench itself: its absolute numbers are inflated. End-to-end
disabling attention on int4 gives a difference of 10.2 ms per step, while the micro-bench for the same
shapes shows 29 ms. It ranks the variants correctly (int4 versus int8,
and in both cases the difference is several-fold), but as a source of absolute values it is not
suitable - exactly the same trap as with the profile under the FULL graph. Any
number one relies on must come from an end-to-end A/B.

For completeness, the breakdown of the step on int4 (control 22.01 tokens/s = 45.4 ms):
attention 10.2 ms, `lm_head` 6.1 ms, collectives 2.4 ms, GDN 1.4 ms.

An attempt that did not work: to move the `tl.dot` operands in the int4 kernel from fp32 to
fp16 (the int8 path does exactly this). The measurements did not change at all - 1.836 against
1.828 ms per layer. It seems that Triton on AMD raises the operands to fp32 anyway
when there are no matrix units, so the difference is not in the type of the operands, but in the unpacking of
nibbles and the doubled number of multiplications. The patch was rolled back.

Practical conclusion: int4 as the default KV format was a mistake. int8 is both faster
and more accurate; it is worth making it the default, leaving int4 as the fallback option for
contexts where the volume of memory decides, not the speed.

Separately, this sets the limit of what can be achieved at all. Each decode step requires
reading all the weights: 9.5 GB per rank at the measured 419 GB/s gives **22.7 ms**,
that is, a ceiling of about 44 tokens/s. The KV cache at 6000 tokens is 49 MB, so it fits
entirely into the 128 MB Infinity Cache, and the attention time was never the bottleneck in
memory.

### Breakdown of the decode step on int8

Step 33.0 ms (30.29 tokens/s), by switching off in turn:

| Part | ms | Share |
|---|---|---|
| weight GEMM (rest) | 21.8 | 66% |
| `lm_head` | 5.75 | 17% |
| attention | 2.81 | 9% |
| GDN | 1.37 | 4% |
| collectives | 1.29 | 4% |

The "rest" of 21.8 ms almost coincides with the ceiling of weight reading (9.5 GB per rank at
419 GB/s = 22.7 ms). That is, the main multiplication now runs at the memory limit, and everything
else is an add-on on top. At the same time this means that the limit of about 44 tokens/s is
real, and it can be overcome only by speculative decoding, which amortizes the
reading of the weights over several tokens at once.

The largest add-on is `lm_head` (5.75 ms). The matrix is large here even after
splitting by ranks: 124160 × 5120 × 2 bytes = 1.27 GB, that is, its own ceiling of
3.03 ms. There is headroom, but it is of half the scale of what the KV format change gave.

### MTP: why 16 tokens/s at 91% acceptance

On int8 speculation stopped being a catastrophe (on int4 it was 5.27 tokens/s), but
it still loses to the baseline: 16.04 against 30.51 tokens/s at an acceptance rate of 90.9%. At
`n=1` and such an acceptance rate, 1.909 tokens fall per step, that is, the step itself
costs **119 ms** instead of 33.

Breakdown of the step inside MTP (switching off in turn; the acceptance percentage changes
in this case, so the count must be done in milliseconds per step, not in
tokens per second):

| point | tokens/s | acceptance | tokens/step | ms/step |
|---|---|---|---|---|
| MTP n=1 | 16.04 | 90.9% | 1.909 | 119.0 |
| without attention | 12.56 | 0% | 1.0 | 79.6 |
| without `lm_head` | 18.94 | 100% | 2.0 | 105.6 |
| without GDN | 15.60 | ~91% | 1.909 | 122.4 |

Hence attention in the MTP step is 39.4 ms against 2.81 ms in the regular one, `lm_head` -
13.4 ms against 5.75 (the draft has its own head over the same vocabulary of
248320), GDN - within the noise.

But the main anomaly is another one: **a step with attention completely disabled costs
79.6 ms**, whereas a regular step without attention takes 30 ms. That is, ~30 ms of excess
appears even before any attention, and it is exactly this that must be explained first.

Hypotheses that were checked and rejected (so as not to return to them):

1. *Loss of graph capture.* The log shows PIECEWISE=18 and FULL=10 -
   the graphs are captured.
2. *Attention drops to the 2D path.* `VLLM_ROCM_ATTN_3D_SPEC` is `True` by default, the condition
   `use_3d` is satisfied with two tokens, the grid comes out at 256 workgroups.
3. *The multi-request attention path is pathological in itself.* The micro-bench on the same
   shapes gives at `qlen=2` exactly twice as much as at `qlen=1`
   (0.456 against 0.249 ms per layer), and does not grow further up to `qlen=5`. In the server, however,
   the difference is fourteenfold - so the matter is not in the kernel itself.
4. *KV format.* The switch to int8 gave a fourfold easing, but the MTP/baseline proportion
   remained the same.

Separately: at `MAXSEQ=32` the draft layer leaves no memory for the KV cache, and
`n=2`/`n=4` simply do not start ("No available memory for the cache
blocks"). It is required to use `MAXSEQ=8` and `CTX=8192`.

### W4A16 tiles: the existing setting is already at the optimum

Prefill is limited not by memory but by computation, so the tiles were swept in a separate
bench (`bench/w4a16tile.py`) on the shapes of Qwen3.5-27B at TP=2, M=2048.
The tile is set via `VLLM_ROCM_W4A16_TILE` ("M,N,K,warps[,stages]").

| tile | TFLOPS |
|---|---|
| **32,128,32,4** (current) | **11.63** |
| 16,128,32,4 | 7.80 |
| 64,128,32,4 | 5.10 |
| 32,128,64,4 | 4.12 |
| 32,256,32,4 | 4.13 |
| 32,128,32,2 | 4.09 |
| 32,128,128,4 | 2.70 |
| 32,128,32,8 | 2.68 |

The optimum is sharp: any step to the side is two to four times worse. This is a sign of the
register pressure limit - at 32×128 the accumulator takes 32 VGPRs per lane out of the
available 256 per SIMD, and any doubling (BLOCK_M, BLOCK_N or BLOCK_K)
pushes the kernel into register spilling.

The gap with "22.8 TFLOPS of the card" is misleading, though: that figure is the ceiling
of `v_pk_fma_f16`, whereas here each multiplication also involves unpacking a nibble
and a multiplication by the scale. 11.63 with such an add-on is already decent, and further
what is needed is not another tile layout, but another arithmetic: int8 activations with
`v_dot4_i32_i8`, which on RDNA2 is twice as fast as fp16.

### int8 activations (W4A8): the prerequisite is confirmed, gain 1.43×

RDNA2 has `v_dot4_i32_i8` - four int8 multiplications with accumulation into int32 per
cycle, twice as many operations as `v_pk_fma_f16` gives. The question was whether
Triton actually emits this instruction or silently raises the operands, as happened
with the attempt to move the int4 attention kernel to fp16.

A check on a pure GEMM without unpacking of the weights (`bench/dot8.py`, M=2048,
N=K=5120):

| tile | fp16 | int8 |
|---|---|---|
| 32×128, K=32, 4 wavefronts | 14.17 | **25.49** |
| 64×128, K=32, 8 wavefronts | 14.62 | 24.73 |
| 128×128, K=32, 8 wavefronts | 13.82 | 22.17 |

The instruction is used: int8 is 1.8 times faster. At the same time, the cost of
unpacking the weights is visible - pure fp16 GEMM gives 14.17, and W4A16 with unpacking
gives 11.63, that is, dequantization costs ~18%.

The W4A8 prototype (`bench/w4a8.py`) unpacks the nibble straight into int8
(`nibble - 8` fits into the range), multiplies in int8, and applies the scales to the
int32 accumulator once per group - since group_size=128 and BLOCK_K=32,
the accumulator is reset every four iterations. The arithmetic was checked against the reference in
fp32: relative error 2.6e-04.

| kernel | TFLOPS |
|---|---|
| W4A16 (current) | 11.63 |
| **W4A8 (prototype)** | **16.61** |
| pure int8 without unpacking | 25.49 |

1.43× on the first attempt. By estimate, GEMMs take ~72% of the prefill time
(6794 tokens in 21.9 s - that is 8.4 TFLOPS per card at 11.63 in the kernels themselves), so
end-to-end this would give approximately 311 -> 400 tokens/s.

**What the prototype does not solve.** Still needed are an activation quantization kernel
per token, repacking of the weights from the existing ExLlama format, and - most importantly -
a check of the loss of accuracy. int8 activations are sensitive to outliers; for a 27B model
this is a real risk, not a formality. This is already a change in the quality of answers, not
only of speed, so the decision on integration remains with the owner.

### Freeze on 19.08 at 12:26: the culprit was not overheating but my method

The machine hung completely during the MTP sweep. The first assumption - again
temperature, as on 18.08 - was not confirmed: in the log of the previous
boot there was not a single `SW CTF`, and the watchdog was running. Instead, at 12:26:24 -
`page fault` **on both cards** at once, and at 12:43:20 -
`svm_range_deferred_list_work [amdgpu] hogged CPU for >10000us 1024 times`.
This is the same hang of the driver work queue as in the May case with
`kfd_process_wq_release`.

The chain is as follows, and it is closed by my own tool:

1. The vLLM start here fails in about half of the cases due to
   `hipErrorIllegalAddress` (§6.8).
2. The process then gets stuck in the driver and **does not react to SIGTERM**.
3. `vllm-stop.sh` honestly waits 40 seconds and applies SIGKILL - exactly what is
   forbidden by the rule "do not kill vLLM abruptly".
4. `vllm-start-retry.sh` does this up to five times for each point of the sweep,
   and the sweep has five points.

That is, the rule "no SIGKILL" was written down, but was circumvented by its own
retry script: it did not break it directly, but created the conditions under which
its violation was inevitable. One such event passes; a dozen bring the machine down.

Fixed: `models/gpu-health.sh` queries the kernel for signs of a hang
(`hogged CPU`, `kfd_process_wq_release`, `svm_range_deferred_list_work`,
`ring timeout`, `GPU reset`) and when they appear returns code 1;
`vllm-start-retry.sh` checks this between attempts, gives the driver 20 seconds for
cleanup, and in a bad state exits with code 2; `harness.sh`, on code 2,
aborts the whole sweep, rather than moving on to the next point.

The practical conclusion is broader than one script: **on this machine every restart
of the server is a risk, not a free unit of measurement.** Measurements which can be
taken on one running server should be taken exactly this way
(`bench/steps.py`), and sweeps with restarts should be kept short.

Incidentally: after the reboot the kernel changed from 6.8.0-137 to 6.8.0-138,
that is, the amdgpu driver is now different - the earlier observations about the frequency of
startup failures must be checked again.

### What one sweep point actually costs

Restarting the server is the most expensive and most risky part of the work, so it was worth
looking at what it consists of. The breakdown from the log:

| stage | cold cache | warm cache |
|---|---|---|
| `torch.compile` | 126.6 s | **1.10 s** |
| engine initialization in total | 237.1 s | **16.7 s** |
| graph capture | 14 s | 3 s |
| weight loading | 11 s | 6.8 s |

The difference is fourteenfold - and it lies entirely in my hands: the cache
`~/.cache/vllm/torch_compile_cache` is reset by **any edit of the sources of
vLLM**, and I was editing them between sweeps. The rule is simple: first all the edits,
then the sweep, and no editing in the middle of it. This is not only a saving of
time - it is four times fewer starts, that is, four times fewer chances to hit
`hipErrorIllegalAddress` and hang the driver.

The second part is the measurement itself. Calibrated on one running server
(`bench/calib.py`):

* **decode does not depend on the generation length**: 16 tokens give 32.20 tokens/s,
  300 tokens - 31.91. The spread is 0.9%, so 32 tokens are enough.
* **prefill depends on the prompt length** (attention is quadratic): 969 -> 378.4,
  1922 -> 374.1, 3827 -> 361.5, 5731 -> 348.8 tokens/s. Below ~900 tokens the number
  is distorted by overhead work (492 -> 277.4) and is unsuitable.

Hence the default setting 2000/32 instead of 6000/150. ⚠️ Figures for different lengths are
**not comparable** with each other: measurements before 19.08 were taken at 6000/150.

### Driver health watchdog: the log lies, the probe does not

The first version of `gpu-health.sh` counted alarming lines in the kernel log
(`hogged CPU` and similar) and proved too strict - it aborted a completely
working sweep. These messages also appear during normal cleanup after a
failed start, when the cards are alive. Now the main check is functional:
allocate memory and multiply a matrix on each card under `timeout`.
The log remains the second signal and decides only on hard signs
(`ring timeout`, `GPU reset`, repeated driver initialization).

### Code review: seven defects, two of which brought the machine down

Checking one's own code with separate reviewers gave more than any sweep in the same
time. The main findings:

**Out-of-bounds write in `rdna2_matvec`.** `should_use_rdna2_matvec`
accepts any `n` from 1 to 8, and the kernel loops up to `next_pow2(n)`.
At `n` = 3, 5, 6, 7 it wrote extra rows **beyond the output tensor**.
This was proved with a canary: the old version overwrote 8-24 KiB at M=4096, and on the
`lm_head` shape (M=124160 per rank) that is ~242 KiB of foreign memory. This is most likely the
explanation of the "periodic `hipErrorIllegalAddress`", which had been listed among the
open questions since the start of the project. Fixed with the mask `n < N`;
verified for all `n` from 1 to 8.

**Race condition in `host_all_reduce.cu`.** The kernel ran in 8 blocks, but `__syncthreads()`
and `__threadfence_system()` act within a single block. Block zero published the epoch,
having written only its eighth of the data - the neighbor read the rest from the
previous epoch (double buffering protects against the one before the last, not against the
current one). A mirror-image failure: a block that read the epoch after publication
took `my_epoch` one higher, chose another buffer and waited for an epoch
that would not come in this call - an eternal hang of the kernel, that is, exactly the state
from which there is no way out here without SIGKILL. Moved to a single block; added
an acquire barrier before reading the neighbor's data and a 20 s limit on waiting.

**The cause of the wrong results of `wvSplitK` was found.** In the log it was listed as
"cause unknown". The macro that selects the launch configuration checks
`on_gfx1x()`, which catches only gfx11/gfx12 - so gfx1030 fell into the wave64 branch and
launched with `blockDim.x = 64`, that is, two wavefronts of 32, whereas
the compiled reduction (`__shfl_xor(sum, 16)`) does not cross the wavefront. Lane 63
saw only the sum of lanes 32..63, while the contribution of lanes 0..31 silently vanished; since
the K loop steps by `THRDS * A_CHUNK`, so exactly half of K was lost - hence also the measured
error of 0.46. The neighboring int4 kernel works precisely because there
`THRDS = 32` is fixed in the code.

After fixing the launch width:

| kernel | `lm_head` (124160×5120) | error |
|---|---|---|
| hipBLASLt | 16.52 ms | reference |
| `rdna2_matvec` (Triton) | 3.39 ms | 3.4e-04 |
| **`wvSplitK`** | **2.82 ms** | **2.7e-04** |
| memory ceiling | 3.03 ms | |

`wvSplitK` is enabled. `LLMM1` remains disabled: it has a **separate** defect of the same
nature - the inter-wavefront reduction reads only 16 wavefronts
(`qthreadid = threadid % 16`), while at wave32 and K=5120 there are twenty of them; it
still gives 0.39-0.48.

**Other:** the decision to enable the custom all-reduce was taken by each rank
separately (if one enables it and the other goes to RCCL, both cards hang); `close()` was
never called, and each start left a segment in
`/dev/shm` (12 found); `reduce_segments` received not the same `TILE_SIZE`
as the main kernel - and this is exactly the path on which the attention tile sweeps ran;
during speculation two neighboring Q blocks wrote to one slot of `segm_max/expsum`
with different values, silently inflating the softmax denominator.

### The benches lied more than the hardware

**"50% failed starts" was my own recognizer.** Of 59 recorded failures,
only 23 were genuine; the other 36 were `W`-level warnings from
`triton_bundler` ("Cubin file … not found"), which torch itself handles by
recompiling, while my wait pattern caught them by the substring `Traceback`.
The server came up, the script killed it and started over - that is, the tool not only
distorted the report, but itself created the very instability it supposedly measured, and
that is precisely why the system went down twice. Now the sign of success is one
("Application startup complete"), and the sign of failure is the death of the process or
an exhausted time limit; the text of the log does not decide.

**Waiting for the VRAM release never worked.** `grep -c "VRAM%): [1-9]"`
with vLLM stopped returns 1, because the desktop on card 0 holds ~0.69 GiB,
that is, 3%. The loop each time ran through all 60 seconds and did not give
any guarantee. Now the bytes are counted against a threshold.

**Two instruments diverged because of warm-up.** `bench.py` had no warm-up, whereas
`steps.py` had one, so at each point the first measured the freshly started server, and the
second - the warm one. After the fix they agree: 29.7 against 30.12 tokens/s.

**The prompt determines draft acceptance more than the hardware.** At first it was
one sentence repeated hundreds of times - acceptance reached 100%. Then
a set of 20 sentences with repetition - the measurement showed 62.7% repeated
5-grams. Now the sentences are assembled combinatorially (a space of ~64 thousand), and
the repeatability fell to 38%. Any figure about MTP taken before this must be
regarded as inflated.

**The GPU health check checked nothing.** The condition `b != b` on the sum of `randn(1024,1024)`
in fp16 passes both for overflow to infinity and for
all-zero output - the classic sign of a damaged card. It was replaced with a
comparison against a reference computed on the CPU.

### The weight GEMMs at decode have no headroom (correction of my own conclusion)

I twice called the GEMMs of the model body the largest headroom of the step - first wrongly considering
them "already at the limit" (overestimating the ceiling twofold), then the other way round,
attributing to them 6.7 ms of headroom. Both times the error lay in the fact that I did not
measure exactly the kernel that runs at decode.

The dispatcher `RDNAHybridW4A16LinearKernel` at `M <= 5` takes the HIP kernel
`wvSplitK_int4_g`, while the Triton tile kernel is used only from six rows on. My bench
`w4a16tile.py` calls the tile kernel directly, so at `--m 1` it measured a path that does not
exist at decode (and showed a dreadful 3.7% of the ceiling).

A genuine measurement on the model's shapes, one line:

| shape | HIP int4 | matvector | ceiling | % of ceiling |
|---|---|---|---|---|
| q/k/v 6144×5120 | 0.041 ms | 0.067 | 0.039 | 95% |
| o 2560×5120 | 0.029 ms | 0.066 | 0.016 | 55% |
| gate/up 8704×5120 | 0.055 ms | 0.079 | 0.055 | 100% |
| down 5120×8704 | 0.056 ms | 0.090 | 0.055 | 99% |
| **total** | **0.181 ms** | 0.302 | 0.165 | **91%** |

91% of the memory ceiling - there is nothing to gain here, and the own matvector (the same
technique that won for `lm_head`) loses here by almost a factor of two.

Recalculated budget of the step (29.89 ms, context 2883):

| stage | ms | headroom |
|---|---|---|
| weight GEMMs | ~16.6 | exhausted (91%) |
| overhead and small operations | ~4.0 | ~640 kernel launches per step |
| collectives | 2.73 | ~1.4 (a real barrier between blocks) |
| `lm_head` | ~2.8 | exhausted |
| attention | 2.17 | ~1.7 |
| GDN | 1.60 | unknown |

Hence structurally about 3 ms out of 30 remain at decode. Beyond that, only
speculation.

⚠️ At the same time a defect of the measurement came to light: when `wvSplitK` was enabled on gfx10, it
began returning the result earlier than the hook `VLLM_ROCM_ABLATE=lmhead`, and the
point "without lm_head" silently stopped switching anything off - the breakdown showed
0.63 ms instead of ~2.8. The hook was moved in front of all fast paths.

### MTP works: 50.7 tokens/s at n=2

After fixing the benches, speculation was finally measured honestly. Context 2883,
a non-repeating prompt, `MAXSEQ=4`, `CTX=4096`:

| mode | ms/step | tokens/step | accepted | tokens/s |
|---|---|---|---|---|
| without MTP | 29.26 | 1.00 | - | 34.18 |
| **n=2** | **45.51** | **2.31** | 1.33 of 2 | **50.70** |
| n=3 | 134.49 | 2.61 | 1.65 of 3 | 19.40 |
| n=4 | 146.73 | 2.61 | 1.67 of 4 | 17.78 |

`n=2` gives **1.48×** and is reproducible to within 0.3% (50.67 / 50.66 / 50.51 in
three consecutive measurements). The output is coherent.

The reference project on gfx1151 calls `n=4` the optimum, whereas for us it is `n=2`. The difference is
logical: there the memory bandwidth is three times lower, so the step is more expensive, and
longer drafts have time to pay off.

But at `n≥3` here it is not a decline but a **cliff**: the step jumps from 45.5 to 134 ms
threefold, although the acceptance rate grows only slightly. And at `n=4` the output also
degrades (`' France!!!!!!!!!!!'`) - that is, this is a correctness defect, not simply an
unsuccessful mode. The analysis follows below.

### Remaining speed work

1. **Collectives are still 129 per token.** The graphs removed the divergence, but not the exchange itself.
   The next lever is the own all-reduce through pinned host memory instead of the RCCL
   proxy threads (`hostmem.hip` proved that the kernels of both cards write to
   host memory correctly).
2. **Pipeline parallelism** instead of tensor parallelism - 1 transfer per token instead of
   128. `send/recv` works flawlessly here (3 runs × 100 checks, 0 errors),
   unlike the collectives. But PP=2 in vLLM still gives garbage and hangs (§6.10).
3. MTP (`--speculative-config`) is not in use; the FLA kernels work on a narrowed
   set of configurations (§6.4).

---

## 8. Work status

### Done

- [x] PyTorch ROCm 7.2 with gfx1030 (official wheel, no patches)
- [x] Triton `tl.dot` works on gfx1030 - 11.5 TFLOPS vs 23.2 in rocBLAS
- [x] vLLM built with HIP for gfx1030 (51/51 targets)
- [x] Seven separate problems found and fixed (§6)
- [x] **Tensor parallelism works** - 27B on two cards, output correct
- [x] Context 262 144 is allocated (KV cache 397 444 tokens at `UTIL=0.86`,
      headroom 1.52×) **and really works**: the needle at the start of the prompt was found at
      12k, 25k and 50k tokens
- [x] **Prefill throughput 276 tokens/s, decode throughput 13.7 tokens/s** (llama.cpp: 270.8 and 16.6-27.3).
      Before: 70 and 5.06. The numbers are given for the safe 1600 MHz; at 1900 MHz -
      321 and 15.5, but this leads to overheating (§6.11)
- [x] **Decode kernel `wvSplitK_int4_g` enabled on gfx1030** (§7.2)
- [x] **Graph capture instead of `--enforce-eager`** - decode three times faster (§7.3)
- [x] Cause of the emergency shutdowns found: overheating, not a software fault (§6.11)

### Long context: works, but slowly

⚠️ Yesterday's conclusion "long context does not work" is **withdrawn**. The prompt of 252k
did not "hang" - it was being computed. Prefill throughput falls quadratically:

| Tokens in the prompt | Prefill throughput, tokens/s | Needle at the start |
|---|---|---|
| 12 486 | 225.5 | found |
| 24 918 | 159.7 | found |
| 49 824 | 99.3 | found |

On this curve, a full prompt of 252k would take about **two hours**. That is exactly
why 25 minutes of waiting looked like a freeze. `Running: 0 reqs` in the log
I interpreted as proof of a blocked collective - that was a wrong interpretation.

### Not done

- [ ] Periodic `hipErrorIllegalAddress` at startup (§6.8, §6.10) - starting
      has to be done on the second attempt; worked around with `vllm-start-retry.sh`
- [ ] KV cache offloading to RAM (`OffloadingConnector`) - not verified
- [ ] **Hypothesis (12.09.2026, not confirmed): TP crash via `host_all_reduce`
      could have caused `OffloadingConnector`.** At 13:27:19 both ranks went down -
      `RuntimeError: host_all_reduce: kernel gave up waiting for the neighbour (timeout
      20 s)`, `EngineDeadError`, systemd brought the service back up (`/metrics` counters
      were reset). In `dmesg`, at exactly this moment -
      `workqueue: svm_range_deferred_list_work [amdgpu] hogged CPU for
      >10000us 32 times` - the driver subsystem of shared memory (SVM/HMM),
      which `OffloadingConnector` uses to offload KV into 32 GiB
      of RAM. This is only a temporal coincidence, not an established cause: one rank could
      get stuck on an operation with offload memory for longer than the 20-second
      timeout, and the other one concluded that the "neighbour had died". the local client/context has nothing to do with it -
      `/context` showed 47% (122.2k/262.1k), the `anthropic_messages` fix
      worked correctly; the client simply got a dropped connection at the moment,
      when the backend was physically down. To check: whether the crash recurs under
      heavy offloading, or correlates with the size of `cpu_bytes_to_use`.
- [ ] Comparison of KV preset quality - the test machine is ready (`kvsweep.sh`,
      perplexity on the same text), the run is not finished
- [x] MTP via `--speculative-config` - works, but loses to the baseline (16.0 vs
      30.5 tokens/s at 91% acceptance). The extra ~85 ms per step is spent in host-side
      framework work between the draft and verification passes, not in the kernels.
      Fixing it means rewriting the speculative decoding scheduler in vLLM
- [ ] W4A8: a kernel prototype gives 1.43× on GEMM (16.61 vs 11.63 TFLOPS).
      Still missing: the activation quantization kernel, weight repacking and the check
      of accuracy loss - the last one decides whether this is acceptable at all
- [ ] PP=2 gives garbage output and hangs (§6.10) - and this is the most natural mode for
      a machine without P2P
- [ ] Return to 1900 MHz after replacing the thermal paste (+22% performance)

---

## 9. How to run

```bash
# 27B, TP=2, context 262144, 4-bit KV
CTX=262144 KV=int4_per_token_head bash ~/models/run-vllm-qwen.sh

# stop (must go through this script - SIGKILL hangs the driver)
bash ~/models/vllm-stop.sh
```

Variables: `CTX`, `KV`, `UTIL`, `BACKEND`, `DTYPE`, `MM` (1 - enable vision),
`OFFLOAD_GB`, `SPEC_N`, `EAGER`.


## 20.08 - LDS limit in the skinny kernel: why speculative decoding died at 4 tokens

Speculative decoding with two drafts gave 50.7 tokens/s, with three - 18.4, that is
**twice as slow as the baseline**. Guesses about the CUDA-graph mode, attention, lm_head, GDN and
building the metadata were not confirmed even once; I had to put in a per-phase
timing directly in `propose()` (`VLLM_ROCM_TIME_SPEC=N`, windowed report).

The breakdown of the step pointed to the culprit immediately:

| phase | n=2 | n=3 |
|---|---:|---:|
| target model pass | 34.5 ms | **122.3 ms** |
| draft: passes | 1.7 + 1.5 | 1.8 + 3.3 |
| draft: sampling (lm_head) | 3.2 + 3.1 | 3.2 + 3.0 |
| attention metadata construction | 0.04 | 0.08 |
| outside `propose` | 8.5 | 6.1 |
| **step** | **52.9** | **143.3** |

The draft loop behaved flawlessly - the whole difference sat in the target pass, ×3.5 for
one additional token.

**Cause.** `wvSplitK_int4_g` keeps the activation in LDS, so it requires
`K·M ≤ 32768` (64 KiB per workgroup, fp16). With TP=2 in `down_proj` K=8704 per
rank, and the condition breaks exactly between M=3 (26112) and M=4 (34816). The layer moved to Triton
and became more expensive, from 0.071 to 1.357 ms - multiplied by 64 layers. The microbenchmark setup
(`bench/w4m.py`) predicted 19.2 ms at M=3 and 103.7 at M=4; the server showed
21.0 and 104.2, that is, the diagnosis was not a guess.

**Fix.** The dispatcher splits the multiplication **by tokens** instead of handing it to Triton:
the activation rows are independent, so the weights are not copied. Splitting along K is also correct
(verified, 2.9e-04), but there the copies of weight slices eat most of the gain -
0.304 vs 0.132 ms. The splitting cap is 64 tokens
(`VLLM_ROCM_W4A16_SPLIT_MAX`): above it, Triton finally wins.

| M | before | after | |
|---|---:|---:|---|
| 4 | 103.7 ms | 25.4 ms | 4.1× |
| 6 | 323.7 ms | 44.3 ms | 7.3× |

End to end: n=3 from 18.4 to 46.5 tokens/s, n=4 from 17.8 to 37.7. But the best for
a single request remains **n=2 - 50.5 tokens/s**: the third draft gives only +0.30
tokens per step, and costs 10.3 ms.

**The main point is not MTP.** The same threshold was crossed in plain decoding with
four concurrent requests. Concurrent requests (`bench/conc.py`):
+47% with four, +91% with eight.

## 20.08 - attention pipeline at the prefill stage: one stage instead of two

My own heuristic shrank the attention tile until two pipeline stages would fit.
Measurements (`bench/attnbench.py --prefill`) say the opposite: on RDNA2 the software
pipeline has nothing to hide the latency with - there is no asynchronous copy here,
but doubled K and V tiles in LDS cut occupancy.

| qlen | 16/2 (before) | 16/1 | 32/1 (after) |
|---|---:|---:|---:|
| 512 | 1.64 ms | 1.07 | 1.27 |
| 2048 | 20.21 ms | 12.97 | **12.10** |

For decoding the old rule stays - there the second stage helps a little
(0.250 vs 0.265 ms at qlen=1, seq=8192).

End to end the gain is visible only on long prompts, because attention is quadratic:

| prompt | old | new | |
|---|---:|---:|---|
| 4.4 thousand tokens | 359.2 tokens/s | 364.8 | +1.6% (noise) |
| 22 thousand tokens | 252.1 tokens/s | **289.9** | **+15%** |

## 20.08 - garbage output at n=4: a CUDA-graph bug

With four drafts (5 tokens per step, padded to 8) the output is -
a meaningless set of characters. Under `EAGER=1` the same server responds
correctly, so the draft-rejection logic is sound; what breaks is exactly
the graph capture/replay. It matters little in practice (n=4 is slower than
n=2 anyway), but this is a real correctness bug.

## Measurement tool errors found this time

* **Module-level functions inserted before a class method break the class.**
  `ast.parse` lets this through - the server crashed with `AttributeError`. Now, after
  every edit to the vLLM sources, I check the set of class methods against `git HEAD`.
* **The cumulative average in the timing** included the first calls with compilation
  by `torch.compile` and gave 438 ms/step at a real step of 53 ms. The report
  was switched to a window.
* **`steps.py` without a prompt size** used the default 6000 words against `CTX=4096`,
  the server answered 400, and the script reported "done" with an empty result.
  Now the server's refusal text is printed.
* **`pgrep -f` matches its own command line.** Two watchdog processes
  waited for each other, and the measurement did not start for ~35 minutes. Waiting is done only by
  a marker file.

## 20.08 - softmax segments by context length

The number of softmax parallelization segments was constant (64 on gfx10). A constant
number is bad in both directions: a segment is a chunk of KV, so with a short context
extra segments only add work to the reduction, while with a long one there are too few of them to
load 60 CU.

Measurements (`bench/attnbench.py`, int8-KV, qlen=1, ms per layer):

| context | 64 | 128 | 256 | 512 |
|---|---:|---:|---:|---:|
| 4096 | 0.258 | 0.248 | 0.256 | - |
| 16384 | 0.459 | **0.407** | 0.421 | - |
| 32768 | 0.867 | 0.745 | **0.704** | - |
| 131072 | - | 2.961 | **2.596** | 3.054 |

The optimum holds near 128 tokens per segment; above 256 the reduction gets more expensive
faster than the parallelization gains. Rule: `clamp(max_model_len/128, 64, 256)`,
`VLLM_ROCM_SOFTMAX_SEGMENTS>0` overrides it.

End to end, at a context of 22 thousand: decode 26.8 -> **28.3 tokens/s** (+5.6%), prefill without
changes (291 tokens/s), the output matches verbatim.

**What remains open here.** Attention in decode takes 51.7 GB/s at a bandwidth
419 GB/s - 12% of the possible. The suspected cause is occupancy: with head_size=256
the 16×256 accumulator in fp32 takes 128 VGPRs out of 256 per thread, so a SIMD fits
only two wavefronts. This is the largest remaining headroom in decode.

## 20.08 - one pipeline stage everywhere (correction of my own conclusion)

At first I split the rule: one stage for prefill, two for decode. The basis
was ONE comparison at seq=8192, where 16/2 gave 0.250 ms versus 0.265 for 16/1.
A broader sweep showed that this was noise:

| context | 16/2 | 16/1 |
|---|---:|---:|
| 4096 | 0.246 | 0.247 |
| 8192 | 0.252 | 0.252 |
| 16384 | 0.405 | **0.317** |
| 32768 | 0.703 | **0.577** |
| 131072 | 2.587 | **2.100** |

One stage is better or equal everywhere. The rule is reduced to one case.

Together with the segment rule, attention in decode at 32 thousand fell from 0.867 to
0.577 ms per layer (1.50×), at 128 thousand - 2.100 instead of ~3.3.

End to end (context 32768, MAXSEQ=2, output matches verbatim):

| | prefill throughput | decode throughput |
|---|---:|---:|
| prompt 22 thousand, baseline | 290.9 tokens/s | 29.7 (before 26.8) |
| prompt 22 thousand, MTP n=2 | 279.9 | **43.2** |
| prompt 2.9 thousand, MTP n=2 | 377.9 | 54.1 |

**Why attention is still far from the ceiling.** 58 GB/s at a bandwidth of 419 looks like
a 7× headroom, but the roofline here is not memory: a segment of 128 tokens has
12 Q heads per K element, that is ~1.6 MFLOP per workgroup against 65 KiB of
reads. The kernel is limited by the ALU (0.70 TFLOPS against 25.5 peak), and without
matrix units on RDNA2 the gain here would come only from manual vectorization under
`v_dot2_f16`. My assumption about register pressure was wrong: the accumulator
16×256 in fp32 on 128 threads is 32 VGPRs per thread, not 128.

## 20.08 - int4-KV: the culprit was not unpacking but the Hadamard fallback path

The log above records that int4 is more expensive than int8 because of nibble unpacking
and a doubled split-dot. That explanation is wrong in its main point: it predicts growth
together with the context length, but the measurement showed a **constant** cost.

| context | 1024 | 2048 | 4096 | 8192 | 16384 |
|---|---:|---:|---:|---:|---:|
| int4, ms/layer | 1.821 | 1.794 | 1.742 | 1.779 | 1.778 |

The constant overhead is the Hadamard transform, which int4 needs for Gaussianization before
asymmetric quantization. The dispatcher has three levels: the hadacore kernel (CUDA only),
Triton kernel (**only d<=128**, because it keeps H in LDS: at d=256 that is 128 KiB against
64 KiB per workgroup on RDNA2) and the fallback "butterfly" on PyTorch. In Qwen3.5
head_size=256, so on ROCm it was exactly the "butterfly" that ran - a loop of 8 steps, each with
view/stack/reshape, that is ~24 kernel launches and full tensor copies ON EACH
attention call.

H is symmetric, so the unnormalized WHT is simply `x @ H`, in one kernel launch:
**0.039 ms against 0.629** (16×), discrepancy 6.6e-04 - fp16 rounding,
immaterial before quantization to int4.

Second: the int4 kernel did not set `num_stages`, so Triton took 3. An isolated
sweep (important: at first I compared points where the length and the number of
segments changed AT ONCE, and drew a wrong conclusion) showed a dependence on length alone:

| | 3 stages | 1 stage |
|---|---:|---:|
| seq=4096, 64 segm. | 0.609 | 0.623 |
| seq=4096, 256 segm. | 0.587 | 0.602 |
| seq=32768, 64 segm. | 1.977 | **1.433** |
| seq=32768, 256 segm. | 1.588 | **1.225** |

One stage costs ~2% at short context and gains 30-38% at long context.

Together: int4 attention from 1.742 to **0.596** ms per layer at 4096 (2.92×) and from 1.922 to
**1.233** at 32768 (1.56×). The model output with int4 matches int8 verbatim.

int8 is still faster where memory suffices, but for context 262144 int4
remains the only option - and now it is three times cheaper.

## 20.08 - int4 + speculative decoding: the 2D path made decode four times slower

The final check of the FULL matrix of modes (int8/int4 × baseline/MTP) showed
an anomaly that the three previous runs did not see, because they ran these axes one at a time:

| mode | decode 2.9 thousand | decode 22 thousand |
|---|---:|---:|
| int8 baseline | 32.9 | 29.1 |
| int8 + MTP | 50.2 | 41.1 |
| int4 baseline | 28.5 | 23.0 |
| int4 + MTP | 26.2 | **6.2** |

That is, speculative decoding made int4 four times SLOWER than it itself without speculation.

Cause: in `int4_per_token_head.py` the condition for choosing the 3D path contained
`max_seqlen_q > 1`, so any speculation dropped the kernel to 2D. With one
request the grid is (query blocks × KV heads) = 8 workgroups on 60 CU, and each
rereads the whole context. In the main attention kernel this condition had already been extended
(`VLLM_ROCM_ATTN_3D_SPEC`), but the separate int4 kernel kept the old one.

A/B on the microbenchmark setup (seq=32768, qlen=3): **2.175 ms against 28.869 per layer**, 13.3×.
End to end at context 22 thousand: **6.2 -> 34.3 tokens/s**, 5.5×.

Now int4 trails int8 by only 17% (34.3 against 41.1) with a twice longer
possible context.

**A lesson about method.** The axes must be checked in combination, not one by one. The error
sat exactly in the cell that none of the three previous runs touched.

## 20.08 - review cycle by subagents: what was found and what came of it

### A correctness error that I introduced myself

Having fixed the `query_mask_0` mask in `triton_unified_attention.py`, I did not carry
the fix into the COPY of the kernel - `int4_per_token_head.py`. In the same session I enabled for
int4 the 3D path under speculation, that is, exactly the condition under which the error surfaces:
with BLOCK_M=16 and 6 Q heads per KV the tail rows give the `query_pos` of the neighbouring
block, two blocks write into one slot `segm_max/expsum`, and the softmax denominator
is corrupted. The end-to-end test showed correct text - the collision is nondeterministic,
so the test proved nothing. Fixed; after that, three identical runs in a row.

### The largest omitted item: lm_head is not quantized

`lm_head` is listed in `quantization_config.ignore` of the AWQ recipe and stored in bf16 -
[248320, 5120], 2.37 GiB, together with `embed_tokens` that is 28% of the file. I measured it as
"2.82 ms, at the roofline" and stopped there: the roofline bound was computed correctly, but I did not ask
why the weights there are five times larger than in the other layers. With MTP the head runs THREE times per
step (the first draft pass, a loop iteration, `compute_logits` of the target).

Measured on REAL weights (`bench/lmq.py`, shape of one rank 124160×5120):

| | fp16 (fast vLLM path) | int4 RTN, group 128 |
|---|---:|---:|
| time | 2.512 ms | **0.815 ms** (3.08×) |
| weights per rank | 1212 MiB | 322 MiB |
| relative error | - | 10.4% |
| top-1 match | - | 100% |
| top-10 overlap | - | **70-80%** |

The gain of ~5.1 ms out of a step of 45.9 ms with MTP (+11%) plus 0.89 GiB VRAM per rank.
**Not enabled.** Naive RTN distorts the distribution: top-1 holds, while top-10
matches only in 70-80% - for greedy decoding almost unnoticeable, for
sampling with temperature, no. The head is not in `ignore` by accident; doing this
correctly means calibrating it (AWQ scales the important channels), that is, changing
the weights - a separate task and a separate decision.

### Constant cost of a kernel in the graph: ~3.2 µs

An empty Triton kernel in a CUDA graph costs 3.2 µs regardless of the grid and the number
of arguments; the same kernel from Python costs 62 µs. So in decode the NUMBER
of kernels matters, not their size: ~640 launches per step is at least 2 ms of pure
dispatch. This explains why tuning GDN is useless - there are exactly two kernels per layer,
both at 96% of the memory roofline (404 GB/s out of 419 available).

### Minor items I deliberately did NOT change

* `b.contiguous()`/`a.contiguous()` in the GDN wrapper - 0.32 ms per step at batch
  of 8 (less than 0.1%), but the same call also goes into the chunked prefill path, which
  I did not check. The risk exceeds the gain.
* `torch.zeros` per layer - 0.15 ms (0.5%), and the comment in the code explicitly warns
  against replacing it with `empty` (PR #28182).

## 20.08 - segment buffers: two errors in a row, both caught by the log

The `_segments_for` rule gave 256 segments, but the startup log showed that
in fact 64 were taken: the memory budget cut them, because the buffers were counted by
`seq_threshold_3D` (48-66 rows), and this is the grid-selection threshold, not the limit on the number
of sequences. The number of tokens cannot be more than
`min(threshold, max_num_seqs) × (1 + num_spec)` - at MAXSEQ=8 this is 24 rows, not 144.

I fixed the calculation - and the log showed a SECOND error: the budget was already counting by
the new `segm_rows`, but the `torch.empty` calls themselves kept the old expression. That is, the code
thought it took 75 MiB, but it took 435. At MAXSEQ=16 - 599 MiB.

| MAXSEQ | before | after |
|---|---:|---:|
| 8 | 435 MiB | **73 MiB** |
| 16 | 599 MiB | **145 MiB** |

⚠️ These buffers are allocated AFTER memory profiling, so they are not included in the calculation
of the available KV cache - the freed amount goes to the safety margin, not to the cache.
That is why their size is now printed at startup.

**Lesson.** Both errors were a divergence of the code from its own self-description, which
neither the syntax nor the end-to-end measurement sees. Only a log line
which prints the number next to the fact, showed them.

### An honest A/B of the rule at long context (MAXSEQ=8, MTP n=2, prompt 22 thousand)

| segments | ms/step | tokens/s |
|---|---:|---:|
| 256 (rule) | 58.33 / 58.41 | **41.15 / 41.09** |
| 64 (old) | 63.46 / 64.65 | 39.39 / 38.67 |

+5% end to end, reproduced with a precision of 0.2%.

### Another defect of the measurement tool

The first measurement with `steps.py` on each server gave a NEGATIVE step time
(-1361 ms): the warm-up of 4 tokens was too little, because the first real run on a long
context also compiles the kernels for the new length. The warm-up now runs both
output sizes, and a negative or zero step is an emergency exit, not a
printed junk.

### Practical MAXSEQ limit with speculation (CTX=32768)

`MAXSEQ=32` does not come up: there is not enough memory for the KV cache (the draft model
plus 3.60 GiB for the graphs). This is NOT a regression from the segment rule - with the old 64
the result is the same (-0.07 GiB). It works up to 24 inclusive; without speculation 32
comes up and gives 92 thousand KV tokens.

## 20.08 - prefill: unpack the weights and call hipBLASLt

The largest finding of the second review cycle. The fused W4A16 kernel keeps in one
loop over K both the nibble unpacking, and the scales, and `tl.dot`. RDNA2 has no
matrix units, so all of this lives in the same 256 VGPRs, and register pressure cuts
the multiplication itself: **11.55 TFLOPS against 23.2** in hipBLASLt on fp16. So fusion
here does not save, but costs twice as much.

It is cheaper to unpack the weight once into a buffer and call `torch.mm`. The arithmetic
of dequantization is the same, the model weights do not change, agreement with the fused kernel
**2.2e-05**.

The threshold depends on the layer shape (measured, the gain of unpacking against the fused one):

| M | 128 | 192 | 256 | 384 | 512 | 2048 |
|---|---:|---:|---:|---:|---:|---:|
| qkv | 1.05× | 1.02× | 1.29× | 1.32× | 1.37× | 1.46× |
| gate_up | **0.60×** | 0.85× | 1.10× | 1.00× | 1.32× | 1.47× |
| down | **0.64×** | 0.83× | 1.11× | 1.09× | 1.46× | 1.59× |

Below 256 the wide layers lose - the unpacking does not amortize. At 384
the result is unstable. A stable gain from 512; this is also the default value
(`VLLM_ROCM_W4A16_DEQ_MIN`, 0 disables it).

End to end (MAXSEQ=8, CTX=32768, MTP n=2, output verbatim identical):

| | fused | unpacking | |
|---|---:|---:|---|
| prefill throughput, 3 thousand | 378.1 tokens/s | **478.5** | +26.6% |
| prefill throughput, 22 thousand | 280.4 | **329.7** | +17.6% |
| decode throughput | 50.55 | 50.37 | unchanged |

The cost is a shared buffer for the largest weight (17408×5120 fp16 = 178 MiB per rank).
It is allocated at the first prefill, that is, already during memory profiling,
so it is included in the calculation of the available KV cache.

## 20.08 - the host-all-reduce timeout silently returned garbage

The review found a hole in the code that I wrote earlier in this series of work.
On a 20-second timeout of waiting for the neighbour, the kernel set the flag
`aborted` - and **nobody read it**. It then calmly summed
`peer->data[buf]`, that is, the neighbour's buffer from TWO epochs back (double
buffering repeats the buffer every other time), and returned a plausible but
wrong number. Worse: after that the epochs are out of sync forever, so
every next call would spin for a full 20 s and return garbage.

Fixed in two layers:
* the kernel, on giving up, no longer touches the neighbour's buffer - it writes only its own contribution;
* the host checks the flag at the start of EVERY call (the slot lies in memory
  shared by the host and the device, so the read is free) and fails with an explanation.

Since all-reduce occurs ~64 times per step, a corrupted result does not
have time to leave the server.

## From the second cycle

**Closed by numbers, it turned out to be a dead end:**
* logit processing and sampling at vocab 248320 - ~0.45 ms per MTP step of 45-53,
  that is 1%; penalties and top-p/top-k at `temperature=0` are not applied at all;
* GDN at prefill - 223 ms per portion against ~4.0 s in GEMM, that is 5%;
* the host loop - async scheduling is enabled AUTOMATICALLY (`qwen3_5_mtp` is in
  `MTPModelTypes`), there are no synchronizations in the hot loop;
* draft acceptance 1.33 of 2 - there is no lever: at `temperature=0` the draft
  is chosen by `argmax`, and neither a draft temperature nor `draft_sample_method`
  exists. This is the real accuracy of the MTP head.

**Deliberately did not introduce:** quantization of `lm_head` (measured 2.512 -> 0.815 ms, but
naive RTN gives a top-10 overlap of only 70-80% - calibration is needed, that is, a change of
weights); `.contiguous()` and `torch.zeros` in the GDN wrapper (0.32 and 0.15 ms, the risk
exceeds the gain).

**Fixed in smaller items:** the LDS check did not apply to all overrides
(`VLLM_ROCM_ATTN_STAGES=2` alone would crash prefill with `OutOfResources`);
`VLLM_ROCM_HOST_AR_THREADS` was not registered in `envs.py`; the dead
`rdna2_decode_attn.py` was moved to drafts; the gate `should_use_rdna2_matvec`
let through bf16, which does not exist on RDNA2.

## 20.08 - the last two measurements of the second cycle

**`use_local_argmax_reduction: true`** (in `--speculative-config`; switch
`SPEC_LOCAL_ARGMAX=0`). Instead of all-gather of the full logits ([1, 124160] fp16 =
248 KiB) for each draft the ranks exchange a pair (value, index).

| | disabled | enabled |
|---|---:|---:|
| decode throughput, 2.9 thousand | 50.49 tokens/s | **51.32** |
| decode throughput, 22 thousand | 37.3 | **39.3** |

**Collectives at prefill - the hypothesis was NOT confirmed.** It was assumed that they
eat ~23% of the unexplained prefill time (128 exchanges of 21 MiB per portion).
The measurement with `VLLM_ROCM_SKIP_ALL_REDUCE=1` (the output is wrong, but the time is honest):

| | prefill throughput, 22 thousand |
|---|---:|
| with collectives | 330.4 tokens/s |
| without collectives | 351.2 |

That is, **6%**, not 23%. Overlapping the exchange with computation for the sake of 6% (and even that not
fully) is not worth it; the direction is closed. The unexplained remainder of the prefill time lies
elsewhere.

## 20.08 - third cycle: the transposed unpacking buffer

`hipBLASLt` for the transposed second multiplier takes a slower algorithm.
The unpacking wrote the buffer as `[N, K]`, and then `torch.mm(x, w.t())` followed.
Writing `[K, N]` right away costs nothing - the writes stay fused, because the BN
adjacent elements along N go consecutively.

The gain of unpacking against the fused kernel, before and after transposition:

| M | 128 | 192 | 256 | 512 | 2048 |
|---|---:|---:|---:|---:|---:|
| qkv, before | 1.05× | 1.02× | 1.29× | 1.37× | 1.46× |
| qkv, after | 1.05× | 1.02× | **1.43×** | 1.44× | **1.72×** |
| gate_up, before | 0.60× | 0.85× | 1.10× | 1.32× | 1.47× |
| gate_up, after | 0.67× | **1.11×** | **1.46×** | 1.62× | **1.74×** |
| down, after | 0.67× | 0.87× | 1.16× | 1.50× | **1.66×** |

This made it possible to lower the threshold `VLLM_ROCM_W4A16_DEQ_MIN` from 512 to 256 - important
for concurrent requests: in the range 27…511 tokens the dispatcher behaved badly
(splitting by tokens rereads all the weights ⌈M/3⌉ times, above 64 everything fell to
the fused kernel).

End to end (MAXSEQ=8, CTX=32768, MTP n=2, output verbatim identical):

| | before unpacking | +unpacking | +transposition |
|---|---:|---:|---:|
| prefill throughput, 3 thousand | 378.1 tokens/s | 478.5 | **539.1** |
| prefill throughput, 22 thousand | 280.4 | 329.7 | **356.5** |
| decode throughput | 50.55 | 50.37 | 50.84 |
| 8 concurrent | 25.0 | - | **27.7** |

## 20.08 - all-reduce timeout: the check stood where it does not execute

The fix from the previous cycle (a host-side `TORCH_CHECK` on the flag
`aborted`) had a defect, which the next review found: **the host function does not
execute under CUDA-graph replay**, and decode goes precisely through the graph. That is, on
the working path the timeout would still silently give a wrong output, and in the queue
would remain dozens of kernels of 20 s each - that is, stopping the server would come down to
SIGKILL, that is, to the same forbidden condition that the timeout is meant to prevent.

A sticky check ON THE DEVICE was added, at the entry of the kernel: after an abort, all subsequent
exchanges complete instantly, without reading the neighbour's buffer.

## 20.08 - `narrow_autotune` silently chose the smallest num_warps

My own filter contained `getattr(c, "num_stages", 2)`, that is, a calculation on
the fallback value 2. But `triton.Config` **always** has this field, and by default it is
3. So in the lists that iterate only over warps, the filter `stages=(2,)` swept everything away,
and the fallback `configs[:1]` triggered - the smallest `num_warps`. Silently, in
the hot GDN kernels: `cumsum`, `kda`, `l2norm`.

Now, if nothing remained after the stages, it is narrowed only by warps.

At the same time, the license headers of `l2norm.py` and `wy_fast.py` were restored: my import
once stuck to the SPDX line and destroyed it.

## The largest deferred opportunity: a two-stage argmax for lm_head

The head is unquantized ([248320, 5120] fp16, 1.18 GiB per rank), and with MTP n=2
it is read THREE times per step - 3.81 GB out of ~11 GB of step traffic. The kernel is already at 89% of the roofline
memory, so it can be sped up only by reading fewer bytes.

The idea: keep an int8 copy IN ADDITION to fp16. The screening pass reads
0.59 GiB and gives an approximate logit with a provable bound `|Δ| ≤ ½·scale·‖x‖₁`;
candidates are the rows where `approximation+bound ≥ max(approximation−bound)`; they
are recomputed exactly in fp16. The weights do not change, top-1 is bitwise the same.

Measured on real weights: qlen=1 - 3.352 -> **1.448** ms (2.32×),
qlen=3 - 3.696 -> **2.435** ms (1.52×). Candidates 154-1539 out of 124160.
Estimate: the MTP step 45 -> 40 ms, that is **51.3 -> 57.7 tokens/s (+12.5%)**.

**Why it is not introduced.** The scheme gives an exact ARGMAX, but not an exact vector
of logits. With `temperature > 0` the sampler needs the full vector, so embedding
this is possible only at the sampler level and only for the greedy path - this is an invasive
change in a place sensitive to correctness, plus +0.59 GiB VRAM per rank at the expense of
the KV cache. This decision deserves separate consideration, not a silent introduction.

## 20.08 - final numbers of the session

Configuration `MAXSEQ=8 CTX=32768`, each mode run twice (the output verbatim
matches between runs):

| mode | KV cache | prefill throughput, 3 thousand | prefill throughput, 22 thousand | decode throughput, 3 thousand | decode throughput, 22 thousand |
|---|---:|---:|---:|---:|---:|
| baseline (int8-KV) | 126 thousand | **551.0** | **373.5** | 33.8 | 29.5 |
| MTP n=2 | 88 thousand | 543.2 | 356.2 | **50.9** | 37.4 |
| int4-KV + MTP | **60 thousand** | 466.3 | 212.0 | 47.1 | 36.6 |

Compared with the start of work on gfx1030: prefill throughput 311 -> 551 tokens/s (short) and
252 -> 373 (at 22 thousand), decode throughput 30.3 -> 33.8 without speculation and 50.9 with it.

⚠️ The output of int4-KV now does NOT match int8 verbatim: in this session int4
had three changes that affect the numbers (multiplication by the Hadamard matrix instead of
the "butterfly", discrepancy 6.7e-04; the fix of the `query_mask_0` mask; one stage
of the pipeline). int8 - the default format - is deterministic and matches between runs.

## Errors found by the reviewers IN the fixes themselves

The pattern is worth recording separately from the numbers. During the review session they found four
errors, and all four were in the FIXES of previous errors:

1. module-level functions inserted before a method broke the class - `ast.parse`
   lets this through, the server crashed with `AttributeError`;
2. the budget of the segment buffers was counted by the new expression, while the `torch.empty`
   calls themselves kept the old one - the code diverged from itself six-fold (435 MiB instead of
   75);
3. the check of the all-reduce abort flag stood on the host, that is, where under
   CUDA-graph replay it does not execute at all;
4. the shared variable `s_aborted`, reused for the timeout flag, without
   a barrier between the read by all threads and the write by thread 0 - a path to
   divergence at `__syncthreads()`, that is, to an endless hang of the kernel.

None of them is a logic error. All four are divergences between what the code does, and
what is said about it or silently assumed. Neither a syntax check nor an end-to-end measurement
catches them: the server comes up, the numbers are plausible,
the output is correct.

What works as an antidote:
* check the set of class methods against `git HEAD` after each edit of the sources;
* print the actual sizes and choices in the startup log (this is how No. 2 was caught);
* do not treat an end-to-end test as proof of correctness - it shows only that on
  this input nothing crashed (the int4 mask error gave correct text,
  because the collision is nondeterministic).

## int4-KV together with speculation: where the window limit is (20.08)

The question was simple: can the full model window be set on int4+MTP.
No. A sweep from the top down (`~/vllm-bench/int4mtp.sh`):

* **CTX=262144 - does not come up.** `_check_enough_kv_cache_memory`: needs
  2.5 GiB for KV, 2.23 GiB available. vLLM itself names the limit - **228512**
  tokens. The draft head is one more `full_attention` layer with its own
  cache, and it is exactly that which eats the difference: without speculation the same window fits
  with a margin (cache for 425 631 tokens).
* **CTX=196608 - works**, cache 219 890 tokens. This is the largest value checked by
  launch; the range 196608…228512 was not tried.

Speed at CTX=196608 (prompt 2.9 thousand): 52.70 ms/step, 2.22 tokens/step,
accepted 1.24 - **42.2 tokens/s** against 47.1 at CTX=32768. That is, exactly
the window extension costs ~10% in decode, even when the context is short:
the softmax segments scale by `max_model_len`, not by the actual
length, so on a short prompt there are deliberately too many of them.

There is still no number for prefill on 103 thousand tokens - `bench.py` was cut off by the
timeout for the second time. I made `BENCH_TIMEOUT` configurable precisely for this
case and **did not pass it to the test machine**. The same error as the previous
time, only one stage later: the tool was fixed, but not applied.

One more observation that I did not explain: two consecutive launches of the same
configuration gave different cache sizes - 219 890 and 318 194 tokens. The difference of
one and a half times is determined by how much memory remained free after
the previous process, that is, `gpu_memory_utilization` is counted from
the actually free amount, not from the full volume. The practical consequence: the limit
of the window here is not a fixed value, and a configuration that came up on a clean card
may not come up after a previous server.

Four of five attempts at 262144 failed not because of memory, but because of a timeout
`host_all_reduce` on `determine_available_memory` - the neighbouring rank was dying
first, from the same memory shortage. The watchdog worked correctly: it
did not let inconsistent data be returned. But the diagnostics are misleading -
the real cause is visible only in the first log.

*(Section removed: the author's local client setup, not related to the engine.)*

## 23.08 - re-quantization of the weights: why and at what cost

### The diagnosis with which it all started

In Ukrainian the model was breaking: 4 runs out of 12 gave word fragments ("MiMisto"),
in English - none. The engine was exonerated by four end-to-end A/B tests (KV quantization,
the W4A16 kernel itself, host all-reduce, CUDA graphs - all byte for byte), the `lm_head` kernels turned out as accurate as hipBLASLt (mean relative error
1.8·10⁻⁴ everywhere). On the same hardware, the same prompts and the same
sampling, GGUF UD-Q5_K_XL gave **0 of 12**. Hence, the weights themselves are to blame, not the engine.


This is not proven by direct substitution: vLLM does not load this GGUF (the loader
was moved to a separate plugin). Therefore a strong indirect proof remains, not a
final one.

### What was changed in the new quantization

| | Was | Now | Why |
|---|---|---|---|
| `group_size` | 128 | **64** | a twice finer scale grid, and it is the rarely used directions that suffer |
| `self_attn.o_proj` | 4 bits | **fp16** | in the measured composition of Unsloth UD-Q5_K_XL, which gives no artifacts, `attn_output` is kept at Q6_K |
| calibration | English-language | **45% Ukrainian / 30% English / 25% code** | the AWQ scales are computed exactly from the activations on the calibration text |

Unchanged, and why: `num_bits=4` - the gfx1030 kernels accept no other types (in
the dispatcher only `uint4b8`/`uint4`), so five or eight bits are impossible here;
`actorder=None` - the kernel explicitly refuses `g_idx`
(`rdna_hybrid_w4a16.py:680`, `triton_w4a16.py:333`).

### Four breakages, each one cost a run

**`accelerate` pulls in CUDA-torch.** In a fresh venv `pip install accelerate`
installed `torch 2.13.0+cu130` - 5.1 GiB wasted, and it does not
see a single card here. The right way: install everything EXCEPT torch, and attach the ROCm torch from
`~/vllm-env` via a `.pth` file. A separate venv is mandatory: llmcompressor 0.13.0
pins `compressed-tensors==0.18.0` and `transformers<=5.14.1`, while the production
venv has 0.17.0 and 5.15.0 - installing "in place" would break the server.

**Calibration in fp16 does not work.** The ordinary forward pass in fp16 is clean (without
NaN, `|max|`=33), but the AWQ grid search at layer 25 of 28 gives
`best_error=inf` at all 20 points: it multiplies the activations by trial scales,
and the product overflows past 65504. In bf16 everything passes. The calibration type does not affect
the output format.

**AWQ breaks on GatedDeltaNet - and this is not about memory.** The first OOM hid
another breakage: `Qwen3_5GatedDeltaNet.forward() missing 1 required positional
argument: hidden_states`. Mechanism: AWQ re-runs the parent module
of the balanced layers, substituting the SAVED NAMED arguments, and
`Qwen3_5DecoderLayer` calls `linear_attn` with `hidden_states` **positionally**.
Positional arguments are not saved - the call arrives empty.
`sequential_targets=["Qwen3_5DecoderLayer"]` does not save it.

It is fixed not by a workaround but in substance: **all** projections of `linear_attn` are already
in `ignore`, that is, they stay in fp16. Smoothing what is not quantized
is pointless. Exactly this pair was removed from the scheme; the rest repeats
`build_hybrid_attention_mappings` verbatim.

**Memory: 2×16 GiB here does NOT add up.** llmcompressor uses one
card. Measured: 16 samples × 512 tokens - peak 7.8 GiB; 128 × 2048 - 16 343
MiB of 16 368, that is, exactly at the ceiling. The working point - 128 × 512 (standard for
AWQ). It is better not to occupy the card with the monitor: `HIP_VISIBLE_DEVICES=1`.

⚠️ `PYTORCH_HIP_ALLOC_CONF=expandable_segments:True`, which the OOM message itself recommends,
is **forbidden** in this project - it breaks the allocator,
it crashes even `torch.zeros(1)`.

### Cost of smoothing

The AWQ grid search - 20 points × N samples × a forward pass of the layer. Measured:
~8 min per block at 128×1024, that is ~10 hours for 65 blocks. The cost
is proportional to the TOTAL number of calibration tokens, so 128×512 is twice
cheaper. Additionally expensive because of bf16: RDNA2 has no `v_dot2_bf16_bf16`.

### As a side effect: the weights must be checked after a file-system crash

The machine hung at 02:33, 8 minutes after loading 52 GiB of weights, and
`ntfsfix` found a discrepancy of `$MFT`/`$MFTMirr`. "100%" in the download log
and correct file sizes do not catch this. The check is `quant/verify_base.py`:
takes sha256 from the metadata of `huggingface_hub` (for LFS files the etag is the sha256).
All 18 shards are intact.

## 24.08 - re-quantization did NOT help: an honest negative result

### Main point: measurements of artifacts

Qwen3.8-27B at 4 bits occasionally spoils Ukrainian text: instead of a word there appears
a glued fragment ("dan"+"dan", "Mi"+"Misto"). In English this almost never happens.

An attempt to cure this with the new quantization (group_size=64, calibration with 45%
Ukrainian text, `o_proj` and `in_proj_a/b` in fp16) gave the same
result - 6 artifacts in 36 runs.

Measurements of the artifact detector (Ukrainian, runs per case - 36):

| Weights | Engine | Sampling | Ukr | Eng |
|---|---|---|---|---|
| AWQ g128 (production) | vLLM | default (t=1.0, k=20, p=0.95) | 6/36 | 0/36 |
| AWQ g64 (new) | vLLM | default (t=1.0, k=20, p=0.95) | 6/36 | 0/36 |
| RTN g128 (without AWQ) | vLLM | default (t=1.0, k=20, p=0.95) | 13/36 | - |
| RTN g32 symmetric | vLLM | default (t=1.0, k=20, p=0.95) | 8/36 | - |
| AWQ g128 | vLLM | t=1.0, k=20, p=0.95, min_p=0 | 9/36 | - |
| GGUF Q4_0 | llama.cpp | default (t=0.8, k=40, min_p=0.05) | 0/36 | 0/36 |
| GGUF Q4_0 | llama.cpp | as in vLLM (t=1.0, k=20, p=0.95) | 3/36 | - |
| UD-Q4_K_XL | llama.cpp | default (t=0.8, k=40, min_p=0.05) | 0/36 | 0/36 |
| UD-Q5_K_XL (reference) | llama.cpp | default (t=0.8, min_p=0.05) | 0/12 | 0/12 |

### The main trap of the measurement tool and the refutation of a previous conclusion

The default settings of the engines differ: vLLM takes them from the model's `generation_config`
(t=1.0, top_k=20, top_p=0.95), while llama.cpp has its own (t=0.80, top_k=40,
min_p=0.05). Both differences in llama.cpp suppress precisely the rare tokens -
that is, the word fragments we are measuring. The first comparison of engines (0/36 against 6/36)
measured the sampling settings, not the quality of the weights.

**Refuted own conclusions:**
* The previous conclusion of this log ("artifacts - the price of the four bits themselves")
  is **false**. llama.cpp at 4 bits gave 0/36 with its own sampling, and on
  identical sampling with vLLM it gives 3/36 against 6-10/36 in vLLM.
* The statement of 24.08 that "most of the difference came from the sampling",
  was refuted by the addition of 25.08: a sweep in vLLM showed that sampling does not explain
  the gap between the engines.
* The hypothesis "the AWQ transformation is to blame" is refuted: without AWQ (RTN g128) it became
  twice worse (13/36 against 6/36), and RTN g32 gives 8/36. AWQ smoothing
  in fact helps.
* The hypothesis "the unpacking kernel is to blame" is refuted by a direct measurement of `w4_paths.py`.

### ADDENDUM 25.08 - sampling sweep in vLLM (production AWQ g128 weights)

The hypothesis of 24.08 was that llama.cpp gives fewer artifacts because of the softer
defaults (t=0.80, top_k=40, min_p=0.05). I checked this by substituting
the same settings into vLLM, 36 runs per point, on the same tasks:

| tag | sampling | Ukr | Eng |
|---|---|---|---|
| production defaults | t=1.0 top_k=20 top_p=0.95 min_p=0 | 6/36 | - |
| soft-vllm | t=0.8 top_k=40 top_p=0.95 min_p=0.05 (exact llama.cpp defaults) | 10/36 | 0/36 |
| very-soft | t=0.7 top_k=20 top_p=0.8 min_p=0.05 | 6/36 | 0/36 |
| min_p only | t=1.0 top_k=20 top_p=0.95 min_p=0.05 | 5/36 | 0/36 |
| temperature only | t=0.8 top_k=20 top_p=0.95 min_p=0 | 6/36 | 1/36 |

**Conclusion:** sampling does NOT explain the difference between the engines. Within vLLM all five points
lie in 5-10/36, that is, within the noise (with 36 runs and a fraction of ~0.19
the standard deviation is ~2.3 runs). The softest settings gave the WORST
result (10/36) - that is, there is no direction at all.

Hence, the residual gap between the engines under IDENTICAL sampling is llama.cpp Q4_0
3/36 against vLLM AWQ 6-10/36, and it is LARGER than it appeared before, not smaller.
The previous wording "most of the difference came from sampling" is false and
relied on two points instead of five.

What does NOT follow from this: the difference 3/36 against 6/36 by itself is on the edge of the noise;
only the extreme points differ reliably (3/36 against 10/36). That is, the gap
between the engines exists, but its size is measured poorly, and a confident number requires
more runs, not new hypotheses.

### What was verified and justified

* **W4A16 kernel on gfx1030.** Both paths (decode M≤5 via HIP skinny, prefill
  M>5 via Triton) give the same mean error 1.8·10⁻⁴ (maximum ~1·10⁻²,
  no outlier above 1%). Measured on the real layer sizes of this model
  (K=5120 N=8704; K=8704 N=5120; 5120×5120) at M=1, 2, 5, 6, 8, 64. Test machine:
  `~/vllm-bench/w4_paths.py`.
* **Weights on disk.** The reference unpacking gives mean 0.00000, σ 0.01115,
  zero points around 7.50, in the extreme bins 1.5% each. Test machine:
  `~/vllm-bench/w4_reference.py`.
* **Own tests of the fork** `tests/kernels/quantization/test_rdna_hybrid_w4a16.py`
  pass on gfx1030 - all 83.

### Defects found

1. **The kernel tests did not run on this machine.** The guard
   `@pytest.mark.skipif(not on_gfx1x(),`
   `reason="Hybrid path is gfx11/gfx12 only")`
   lets through only gfx11/gfx12, although the kernel itself is extended to gfx10 (RDNA2) -
   in `rdna_hybrid_w4a16.py` there is `_on_gfx10()` with a comment about this. Consequence:
   `7 passed, 76 skipped`. If the guard is replaced with
   `not (on_gfx1x() or on_gfx10())`, all 83 run and all pass.
   That is, the production path had no test coverage on this hardware.
2. **`group_size=32` does not come up with CUDA-graph capture.** Three times
   in a row: during the warm-up in `profile_cudagraph_memory` rank TP0 hangs on
   `host_all_reduce` (timeout 20 s), because the neighbour does not keep up. With `EAGER=1`
   (without graphs) the same set of weights comes up on the first attempt. Logs:
   `~/vllm-logs/rtn32-serve.log`, `~/vllm-logs/rtn32-eager.log`.
3. **The Tetris game from the production weights has a bug in `doHold()`.** Two identical branches
   `if/else`, so the held piece is lost instead of being swapped. Both
   GGUF versions do it correctly. Details:
   `~/vllm-gfx1030/results/2026-08-24-quant/tetris/README.md`.

### Cost of quantization

Re-quantization of AWQ - 6 hours per run (two runs: the first one with a defect
in the `ignore` exception list). RTN without AWQ - 10 minutes.

### The price the new weights still take

| | old (g128) | new (g64) |
|---|---|---|
| window at int8 | 220 891 tokens | **136 833** (−38%) |
| prefill throughput (prompt ~100 thousand) | 137.2 tokens/s | **125.4** (−9%) |
| decode throughput | 31.4 tokens/s | **30.3** (−4%) |

The window narrowed because `o_proj` and `in_proj_a/b` in fp16 added ~1.5 GiB of weights, and
exactly that much room under KV was lost. Prefill dropped, because in the kernel
`rdna_hybrid_w4a16` the tuned parameters exist only for `group_size=128`, and
`BLOCK_K` is clamped to the group size.

**Recommendation: keep the old weights in production.** The new ones do not remove the artifacts,
but cost a third of the window.

### Maximum window by KV quantizations (new weights)

| KV | largest window | cache | prefill @22k | decode | verified in practice |
|---|---|---|---|---|---|
| `auto` (fp16) | 32 768 | 64 853 | 389.1 tokens/s | 31.0 | 30 992 / 171 s |
| `int8_per_token_head` | 131 072 | 136 833 | - | 30.3 | - |
| `int4_per_token_head` | 262 144 | 264 962 | 224.1 | 26.2 | 124 422 / 2186 s |

int4 is the only one that holds the full model window. The price - decode 14% slower than
int8, and prefill that drops on long prompts.

⚠️ **The full window is available, but not fit for work.** A request of 249 thousand
tokens did not fit into 90 minutes and was cut off by the client (124 thousand took
2186 s, that is 57 tokens/s; at 249 thousand the speed falls further, because the cache is filled
almost to the brim). Hence, 262144 is the number that vLLM shows at startup, not
a length with which one can work interactively. The practical limit on these cards
is closer to 130 thousand.

⚠️ The cut-off at the 90th minute did NOT hang the worker: after it the server responded and
generated correctly (checked by a request), `num_requests_running` dropped to 0,
the driver remained healthy, `dmesg` is clean. This differs from the case of 21.08,
where the worker hung forever - there MTP speculation was enabled, here `SPEC_N=0`.
That is, the dangerous path is indeed in MTP, as was suspected.

⚠️ `auto` (fp16-KV) **three times in a row** did not come up on windows of 65536 and more with
`host_all_reduce: timeout 20 s`, whereas int8 and int4 came up on the first
attempt. At 32768 it came up at once. This does not look like the known randomness
of collectives (there 50/50) - rather a shortage of memory during the initialization
of the communicator. Not investigated.

### The test machine lied more convincingly than the hardware - again

The artifact detector `~/vllm-bench/artifacts.py` tracks two things:
1. A glued repeat: the second token continues the same word (there is no leading
   space) and starts with the first ("Mi"+"Misto", "dan"+"dan").
2. Degeneration: an n-gram of 3 tokens in a row three times, if it contains letters.

The first version of `artifacts.py` counted as an artifact any pair in which the second
token starts with the first. On the reference GGUF, which by eye gives zero, it
counted **5 of 12** - because ` to`+` token` and `ing`+` in` look the same.
False triggers overshadowed the whole signal, and the first comparison
(old 7/12 against new 6/12) meant nothing.

What tells them apart is the SPACE: a real artifact is glued inside a word, so the second
token has no leading space. Normal tokenization does not do this, because BPE
takes the longest match - the word "pryvid" will not split into "pry"+"pryvid".

After the fix the reference gave exactly **0/12**, and the old weights - **4/12**, that is,
exactly the number that was counted by hand on 22.08. These are the figures on which
conclusions can be built.

The second false trigger of the same test machine: the Markdown table separator ` :--- |`
repeats exactly like degeneration. Now blocks without a single letter are not counted.

### Minor traps that cost restarts

**A "word" weighs ~6.5 tokens, not two.** `word123456` is tokenized into
several parts, so the prompt calculated by the number of words exceeded the window three times over
and returned HTTP 400. Both test machines (`longreq.py`, `prefill_once.py`)
now fit the length via `/tokenize`, and not by a coefficient.

**The window ceiling is named not where I was looking.** When the window does not fit into the cache,
vLLM does NOT yet print `GPU KV cache size` - it immediately says
`estimated maximum model length is N`. My selection read the first line and did not
find anything.

**A test machine that reads its own garbage lies most convincingly.** The window selection took
`tail -1` over the mask `*.fail*.log` and extracted the number from the PREVIOUS run:
ceiling 180032 instead of the real 138128, and the second start went deliberately
too large. Now the logs of failed attempts are removed before each start, and
of several named ceilings the smallest is taken.

**`vllm-start-retry.sh` exits AT ONCE after start-up**, leaving the server
running. The first version of the run kept it in the background and checked whether the
process was alive - that is, success would look like a failure.

## 25.08 - undervolt reverted: the culprit was C6, not the voltage offset

The experiment started on 21.08 (`VOLT_OFFSET=0` instead of `-30`) is closed. The hypothesis
"the undervolt fails at low DPM states, that is, exactly at idle" was
plausible - and false. The real cause of the instability - **the C6 state
of the processor**; the decision and the diagnosis are the user's.

Done:

* `/usr/local/sbin/gpu-tune.sh` - `VOLT_OFFSET=${VOLT_OFFSET:--30}`, both
  cards (the loop goes over all `/sys/class/drm/card*/device/pp_od_clk_voltage`,
  there are exactly two of them now). Backup - `gpu-tune.sh.bak-25.08`;
* `~/vllm-gfx1030/system/gpu-tune.sh` was synchronized with the live copy. It was
  **outdated**: it kept `-30`, but with the old offset check
  (`grep -q "^${VOLT_OFFSET}mV"`) instead of the current numeric one. That is,
  the published copy diverged from the working one, and it was exactly that one that was easy to take as
  the source of truth. The unit runs `/usr/local/sbin/gpu-tune.sh` - the fix must be made
  there, and the second copy updated after it;
* `systemctl restart gpu-tune` was NOT run deliberately: it is the same forbidden
  operation that brought the system down on 19.08 at 21:34. The cards still show `0mV`;
  `-30` will take effect at the next regular boot, and the same
  reboot verifies it.

A sign that the C6 hypothesis is false: if the hangs at idle return -
set `0` back and keep looking. In `/proc/cmdline` there are no C-state limits
at present (`processor.max_cstate` / `idle=` are not set).

## 25.08 - the fixed detector: the language control is finally real

The first measurement with the new detector (`baseline-fp16`, production sampling, 36 runs,
400 tokens):

| language | glued | junctions | per 10 thousand junctions | runs with artifacts |
|---|---|---|---|---|
| Ukrainian | 38 | 5565 | **68.3** | 15/36 |
| English | 0 | 8065 | **0.0** | 0/36 |

Two conclusions, both important.

**1. The language control is now real - and the difference between languages turned out to be absolute.**
Previously, "0/36 in English" meant nothing: the rule with a leading space
filtered out all English junctions, because BPE puts a space before almost every
English word. Now the denominator is visible: **8065 English junctions and not a single
trigger** against 38 in 5565 Ukrainian ones. A zero with such a denominator is no longer
noise - it is not "rarer in English", but "does not happen in English".

**2. The old detector underestimated Ukrainian by about 2.5 times.** On the same
sampling it gave 6/36, the new one - 15/36. Hence **all the numbers of the form
"6/36 against 0/36", which went into the log and the README of 24-25.08, are invalid** - and
they cannot be recalculated from the saved JSON, because there are no raw tokens there
(saved since 25.08 in the field `tokens`). The measurements will have to be taken anew.

**Check of the tool.** All 38 triggers were reviewed in context -
there are no false ones. Samples: "Bez bez keshu", "na kozhnomu kro kroci", "tablytsia vah
nei neironnoii", "Na druhomu druhomu druhomu", "4 raz raz razy",
"identyfikuiusia", "Mak Mak". The risk I feared: the rule "across a space"
could have caught the end of one word and the start of the next ("…kom kompaniia"),
but in the live data not a single such case occurred, because the rule requires
an EXACT equality, not an inclusion.

A side observation: in these runs the text breaks deeper than a simple
gluing - "modelu", "tablytstsia", "khochushushushukaty", "vper-zhovtomumu". That is,
the detector catches only the top, and the true share of distortions in Ukrainian is higher
than 68 per 10 thousand.

## 25.08, night - the siege of Ukrainian: what was killed and what remains

State as of 02:35. Working fact file for subagents -
`~/vllm-logs/facts-25-08.md`; it is self-contained.

### Two numbers that everything now rests on

With the repaired detector, production sampling, 36 runs of 400 tokens each:

| language | glitches | junctions | per 10k |
|---|---|---|---|
| Ukrainian | 38 | 5565 | 68.3 |
| English | 0 | 8065 | 0.0 |

**The language gap is not an artifact of the detector.** The suspicion was reasonable: for junctions
inside a word the rule is softer (substring match), for junctions across a space - stricter
(exact equality), while Ukrainian has a threefold larger share
of within-word junctions (31% vs 9%). But under the SAME strict rule
the gap remains: Ukrainian 26 of 3840, English **0 of 7371**,
whereas at equal frequencies about 50 would be expected.

### Two regularities found in the data itself

1. **The artifacts accumulate with the length of the generated text.** In the first
   eighth of generation there is not a single glitch: 0 in 3522 positions across two
   independent measurements. Beyond that the rate grows to 35-57 per 10k. Hence the cause
   depends on the amount of context already generated.
2. **The glitches are self-sustaining.** There are five runs of three identical tokens in a row,
   whereas independent events would give 0.26 of them.

### Refuted overnight

* **Sampling** - five settings with no consistent direction; the mildest one gave the worst.
* **Weight quality** - requantization with Ukrainian calibration does not cure it.
* **fp16 in the output head** - `head_dtype=float32` gives 15/36 against 15/36. ⚠️ But
  "refuted" is too strong a word here: the statistical power of the measurement on 36 runs is only
  ~21%, that is, this run would miss an effect of up to a quarter. Honestly: it does NOT CURE.
* **Different CU counts (60 and 72)** - with one token, `YTILE` is the constant 2,
  not `sYT`; both cards take the same kernel, and the result is bit-identical
  by construction. ⚠️ My test script `wvsplitk-test.py` did not prove this - it compared
  things that were identical anyway; its header contained a wrong reading of C++ and has been corrected.
* **Corruption of logits in gathering** - a run with the fp32 head bypasses
  `host_all_reduce` (which requires fp16) and gives the same 15/36.
* **GatedDeltaNet state** - in the model config `mamba_ssm_dtype: float32`, the state
  is already in fp32, as is the accumulation in the kernel; the error levels off at a plateau of 1.6e-4.
* **Prefix cache** - cold runs show more artifacts, not fewer.
* **Unmasked vocabulary padding rows** - they are zeroed, the logit is exactly 0,
  and they never make it into top_k=20.
* **Asynchronous scheduling** - already disabled.

### What is left on the table

1. **`host_all_reduce` on the EMBEDDINGS path.** At TP=2 the embedding of a token with
   ID >= 124160 physically resides on rank 1, rank 0 zeroes its own contribution, and
   the halves are summed by a homemade kernel through host memory registered
   with the plain `hipHostRegisterMapped`. The kernel's author left a comment that the lines
   of the cache from the epoch before last "remain usable". If the neighbour's contribution
   is sometimes lost, rank 0 gets a ZERO embedding of the token it has just emitted -
   the model does not see what it has written and writes the word again. For English text
   the rank 1 slot is always zero, so the stale read gives the same zeros and
   does no harm. This explains both the symptom and the language split.
   Experiment: `VLLM_ROCM_HOST_ALL_REDUCE=0`.
2. **Quantized KV** (`int8_per_token_head`) - the only thing that grows together with
   the context. Experiment: `KV=auto`.
3. **Graph capture** - on this machine graphs have already corrupted the output once.
   Experiment: `EAGER=1`.
4. **This may be a property of the model, not a defect of vLLM** - the honest
   comparison with llama.cpp using the repaired detector will settle it.

### Real defects of the fork found incidentally (they do not explain the symptom)

* `base_device_communicator.py:344,368` - in `reduce_scatter` twice
  `movedim(0, dim)` instead of `movedim(dim, 0)` on input. For 2D it coincides
  by chance; for 3D+ it breaks.
* `skinny_gemms.cu:639` - in `wvSplitK_hf_` there is no early-exit guard
  `if (threadIdx.y >= _WvPrGrp) return;`, which is present in both neighbouring kernels and in the
  int4 version. With `_WvPrGrp < 16` two blocks write the same column.
* `skinny_gemms.cu:1185` - `mindiv` always runs 13 iterations and, when
  `div2 <= 12`, it divides by zero. The int4 version has already fixed this; this one has not.

### Tooling

`artifacts.py` now has a BUILT-IN self-check: it compares the token concatenation with
the text the server returned and reports loudly if they diverge. This closes
the hypothesis "the artifact lives only in the token list via `_correct_decoded_token`,
while the text is clean" - permanently and in every measurement, not as a one-off manual check.
Checked on a mock server in both modes.
Parallel requests were also added (`PARALLEL`, default 1) - the order of results
remains deterministic by run number.

### 25.08, 02:35 - the decisive comparison of serving engines

The same detector, the same sampling, 36 runs, the same model:

| engine | Ukrainian, glitches | junctions | per 10k | English |
|---|---|---|---|---|
| vLLM (AWQ g128, TP=2) | 38 | 5565 | **68.3** | 0 of 8065 |
| llama.cpp (GGUF Q4_0) | 1 | 6548 | **1.5** | 0 of 7722 |

**The 45-fold difference** is a defect of vLLM, not a property of the model. And llama.cpp
runs here on a COARSER quantization, so quantization cannot be blamed.
Moreover, it splits the model across the GPUs layer by layer, not tensor-wise, so its vocabulary
is not split between the devices at all.

### 25.08, morning - the measure of "collapse" and a false cure

The glitch detector measured one facet of the breakdown. The new measure (`~/vllm-bench/collapse.py`)
looks at the share of single-letter Cyrillic tokens: when the model loses the thread,
it spits out tiny fragments. The medians of the engines are equal; the tail distinguishes them -
llama.cpp never exceeded 29% in 36 runs, while vLLM gives 40-75%.

| experiment | collapses out of usable |
|---|---|
| llama.cpp | **0 of 22** |
| baza-fp16 | 5 of 24 |
| repetition penalty | 4 of 20 |

**`repetition_penalty=1.05` does NOT cure it.** By the old measure it gave three times
fewer (18.8 against 68.3 per 10k) and looked like a fix; by the new one
it collapses just as often. It removes exact repetitions from degenerate text.
This is the sixth measurement trap this week, and the first one where a false conclusion would have been
published as a success.

### 25.08, 07:20 - the `pgrep -f` trap fired again, this time on me

The rule "`pgrep -f` matches its own command line" is recorded in this
log earlier, but I broke it twice in a row in MY OWN service commands:
`while pgrep -f "cherha-slovnyk"` in the queue chain and `until ! pgrep -f ...` in
waiting for the result. Both commands contain the searched string in their own
command line, so the first looped forever (the kernel queue did not start
at all), and the second would never have fired.

Worse: the check "is the queue running" with the same `pgrep -f` returned a FALSE "running" -
that is, the trap not only breaks the waiting but also masks the breakage, confirming
the wrong state. This became noticeable only when the kernel queue's log
turned out empty while the queue was supposedly running.

Correct: wait for a marker file (a result line appearing in
`cases.tsv`) and for the port state (`ss -ltn | grep :8100`), not for the process name.

### 25.08, 07:35 - vocabulary replication moves the damage from Ukrainian to English

`VLLM_ROCM_REPLICATE_VOCAB=1` (a switch added that day: the full vocabulary on
each rank instead of halves) with a paired control on the same parameters:

| | Ukrainian, per 10k | English, per 10k |
|---|---|---|
| vocabulary split (control) | ~68 | 0.0 |
| vocabulary not split | **11.5** | **35.2** |

English, flawless in all other configurations, started stuttering in exactly the same way
("the the", "it it"). The total damage persisted - it MOVED.
In Ukrainian the difference is visible to the eye: instead of "Pershi rozyi roz, koly lia zlam
kryodu… Pereproshuiu…" (a transliteration of garbled Ukrainian; "Pereproshuiu" means "I apologize"), the model writes "The city woke up not with the first dawn, but with
that instant of cracking, when the ice on the big water cracked for the first time that winter."

⚠️ One measurement. A repeat of both arms was set up as a pair. The two measures diverge:
by glitches, Ukrainian fell sixfold; by non-canonicity the improvement
is insignificant (z=+1.66), whereas the deterioration of English is significant (z=-4.89).

### 25.08, 09:34 - a verified fix: the issue is in sampling, not in the forward pass

| experiment | glitches | non-canonicity | above 5% |
|---|---|---|---|
| baseline (t=1.0 top_k=20 top_p=0.95) | 15/36 | 2.9 | 17% |
| **greedy (t=0)** | **0/16** | **0.0** | **0%** |
| llama.cpp | 1/36 | 0.0 | 0% |

Greedy vLLM gives the same numbers as llama.cpp. The forward pass is correct,
top-1 is correct; all the harm comes from the choice from the distribution, where fragments of the correct
word carry a mass of about 1% at every position.

⚠️ The model's `generation_config.json` sets exactly the destructive set
(t=1.0, top_k=20, top_p=0.95), and the production script does not override it - that is,
the server hands out corrupted Ukrainian to every client that does not set sampling itself.

## 25.08 - summary of the day: what was fixed, what was refuted, what is left

### Fixed and verified

**1. Temperature ceiling (`vllm/sampling_params.py` + `envs.py`).**
`generation_config.json` of the model sets t=1.0 top_k=20 top_p=0.95, and at these
values Ukrainian falls apart. Greedy, the same model on the same
server writes flawlessly - so the forward pass and top-1 are correct, and the harm comes from
the choice from the distribution.

| | what the client asked for | glitches | non-canonicity |
|---|---|---|---|
| baseline | t=1.0 | 15/36 | 2.9 |
| **with a ceiling of 0.3** | **t=1.0** | **2/16** | **0.6** |
| client itself asked for t=0.3 | t=0.3 | 2/16 | 0.6 |
| greedy | t=0 | 0/16 | 0.0 |
| llama.cpp | t=1.0 | 1/36 | 0.0 |

Overriding the defaults does not help: vLLM takes them only for fields that
the client did not set, and clients set the temperature themselves. Therefore the ceiling is built into
the fork. Enabled in `~/models/run-int4-mtp.sh`; disable with `MAXTEMP=0`.
⚠️ In `run-vllm-qwen.sh` it is DISABLED by default, on purpose: the test machines use it, and
the ceiling would quietly corrupt the measurements.

**2. Division by zero in `mindiv` (`csrc/rocm/skinny_gemms.cu`).** The loop was
hard-coded to 13 iterations, while the counter decreases each time and at iteration `i == div2`
becomes zero: integer division by zero - SIGFPE, an instant death of the process.
The int4 version had already fixed this; the fp16 one was forgotten. Equivalence was proven
by exhaustive check: for all existing calls (`div2 = 16`) the result does not change.
It requires a rebuild.

### Most probable cause (under test)

The GGUF header of the Q4_0 file, on which llama.cpp gives 1/36, was read and matched against
our AWQ for each type of layer. Everything matches except one: **`ssm_out`,
that is `linear_attn.out_proj`, is held at Q5_K, not at Q4_0.** These
layers, 48 of 64; this is the output of recurrent linear attention, and each one writes straight into
the residual stream - that is, the error carries over between steps, which matches
the growth of the damage with length.

Requantization was launched with an exception for this layer (the exception matched 48
layers - verified). Cost: +2.1 GiB to the model, because the gfx1030 kernels do not accept five-bit
weights, and the only way is to keep the layer in fp16.

⚠️ The measurement of quantization error did NOT confirm the hypothesis: `out_proj` has the smallest
relative error among the quantized layers (0.10 against 0.33-0.39). But this is a measure
of how easy the layer is to quantize, not of its sensitivity to quantization.

### Refuted by the day's measurements

The distribution is not inflated (vLLM has FEWER fragments than llama.cpp: 160.9 against
212.4 per 10k); the top_k/top_p selection is correct, including on the real vocabulary
248320 (all discrepancies are the cut-off boundary and equal logits in fp16); the random draw
is fair (chi-square 0.0 and 23.7/12); the masking of the embedding is correct; prefill and
decode agree (6 of 6); the W4A16 kernels have no effect (two kernels give distributions
that coincide to within 0.2%); the attention kernels are clean; the KV cache, CUDA graphs, collectives,
the GDN state, the GDN convolution, M-RoPE, the prefix cache, the chat template, asynchronous
scheduling, vocabulary padding - none of them has an effect; the weights of other recipes
(AWQ-g64, RTN-g128) do not cure it; the avalanche on corrupted context is the same in
both engines (245.7 against 218.7).

⚠️ The hypothesis about vocabulary splitting is WITHDRAWN: the series of experiments with replication measured
a defect of my own switch (replication removes `all_reduce`, and the ranks
diverge, because each one samples on its own, and the output comes from rank 0).

### Instruments built during the day

* `noncanonical.py` - divergence of the emitted token sequence from canonical BPE.
  No vocabulary, no GPU, works on saved measurements. llama.cpp 0.0 against
  vLLM 2.9 medians;
* `greedy.py` - greedy generation as PROOF: two equivalent configurations
  must match bit for bit. It also checks determinism;
* `draw.py` - whether the engine samples with the probabilities it reports;
* `prefill-decode.py` - whether the block and the step-by-step paths compute the same;
* `tail-stepwise.py` - the distribution on any engine, including on its own
  (corrupted) text;
* `sampling-sweep.py` - all sampling settings offline in seconds.

### 25.08, 19:40 - the mechanism found: the culprit is token rarity, not the language

Until now "Ukrainian breaks, English does not" looked like a property of the language.
It is not so. Having analysed the saved runs (`~/vllm-logs/artifacts-*.json`,
4 experiments, 51 660 tokens), I counted the glitch frequency **as a function of the ID
of the token**. IDs in BPE are ordered by frequency: the higher the ID, the rarer the token.

| quartile by ID (Ukrainian) | tokens | glitched | frequency |
|---|---|---|---|
| 0 - 21797 | 3555 | 1 | **0.03%** |
| 21797 - 148445 | 3553 | 32 | 0.90% |
| 148445 - 159051 | 3559 | 103 | **2.89%** |
| 159051 - 248320 | 3566 | 78 | 2.19% |

English for comparison: 2 glitches in 37 427 tokens (0.01%), and **its three
quartiles lie entirely below ID 8878** - that is, English is clean not
because it is English, but because it consists of frequent tokens.

The difference between the extreme quartiles of Ukrainian is **almost a hundredfold**, and it
is monotonic in ID. This is the mechanism: 4-bit quantization spoils the logits of precisely
the rare tail, and Ukrainian consists of rare subwords.

This explains everything known before and requires no new assumption:
greedy generation is clean (the tail is never chosen), the temperature ceiling
cures it (the tail is compressed), `min_p` helps (the tail
is cut off), English is clean (there is no tail), GGUF is clean (more bits -
less noise in the tail).

**The hypothesis about the TP shard boundary is KILLED by this.** At first a striking
number came out: glitched tokens sit 95% in the upper half of the vocabulary
(ID >= 124160, that is, the rank 1 shard), whereas Cyrillic overall sits at 53.7%.
But a breakdown into 16 bins showed that **right at the boundary 124160 there is no Cyrillic
at all** (two neighbouring bins, 108640-139680, are empty), and the enrichment
grows smoothly across the whole range without any step. So the 95% is
a consequence of rare Cyrillic living above 139680, not of its living
on rank 1. The instrument would have misled had I not checked the shape of the distribution.

⚠️ The first version of this same measurement misled even more crudely: the control was ALL
generated tokens, and the model "thinks" in English, so the control turned out
swamped by low IDs, and the enrichment came out fabricated (0.164 against 0.950).
The correct control is only the Cyrillic tokens of the same texts.

### 25.08, 19:15 - the GGUF reference was read incorrectly: it is not 4-bit

The earlier parse of the GGUF header mistakenly decoded the type codes and showed
`Q4_0` everywhere. The correct table (checked TWICE: by the GGML codes and by
the actual bytes per element, computed from the differences of tensor offsets):

| class | count | type |
|---|---|---|
| `ssm_out` (= our `linear_attn.out_proj`) | 48 | **Q6_K** |
| `ffn_down`, `attn_q`, `attn_k`, `attn_output`, `output` | 65/17/1 | **Q6_K** |
| `attn_v`, `nextn.eh_proj` | 17/1 | **Q8_0** |
| `ffn_gate`, `ffn_up`, `attn_qkv`, `attn_gate`, `token_embd`, `ssm_alpha` | | Q5_K |
| `ssm_beta` | 48 | Q4_K (the only 4-bit one, and a tiny one) |

Bytes per element matched exactly: Q5_K 0.6875, Q6_K 0.8203, Q8_0 1.0625 -
three independent confirmations of the decoding.

So **the reference that gives clean Ukrainian is a model at 5.5-6.5 bits**, not
at 4. The comparison "vLLM against llama.cpp" was all along a comparison of 4 bits
against 6, not engine against engine. A side effect: reproducing the reference with weights
on this machine is IMPOSSIBLE - 27B at 8 bits is 27 GB against 32 GB of total
VRAM, and nothing is left for the KV cache.

This also weakens the hypothesis "block 32 against our group of 128": the group
barely matters (`vahy-awq-g64` gave 6/16 against 15/36 for the baseline at group 128).

### 25.08, 19:30 - my own ceiling fixed: `top_p` was not always cut

A review found a real defect in the fix already applied. The code was:

```python
if _stelia > 0 and self.temperature > _stelia:
    self.temperature = _stelia
    if self.top_p > 0.9:
        self.top_p = 0.9
```

The `top_p` cut sat INSIDE the condition on temperature. A client that itself
asked for `temperature=0.3` together with `top_p=0.95` passed the ceiling entirely:
the temperature was already below the ceiling, the outer condition was false, and `top_p` stayed at 0.95.
But clean text was measured precisely in pair with 0.9 - the tail of rare fragments is cut
chiefly by `top_p`, and this is consistent with the harm sitting in rare
tokens. Now the `top_p` cut is a separate condition under `if _stelia > 0`.

Checked on four cases: t=1.0/0.95 -> 0.3/0.9; **t=0.3/0.95 ->
0.3/0.9** (previously 0.95 remained); t=0.2/0.8 unchanged; t=0 unchanged; t=5.0
still gives `VLLMValidationError`.

### 25.08, 19:30 - the next suspicion: asynchronous scheduling

With asynchronous scheduling the chosen token is NOT returned through
the scheduler, but stays on the GPU (`gpu_model_runner.py:3890`,
`prev_sampled_token_ids`) - that is, each rank feeds the next step with ITS OWN
token. In this version asynchronous scheduling is **enabled by default**
(`config/vllm.py:1168`), so all previous measurements went exactly by this path.
It is also the only known place where `t=0` and `t>0` take different paths:
at `t=0` sampling is deterministic and the RNG is not called at all.

Against this hypothesis there is already strong evidence from the existing data: **the damage
is transient and local**. A rank divergence is a one-way door: after it the text would not recover;
in fact after a glitch the text goes on coherently
(the garbled output, transliterated: "#### Bez bez keshu Pryob zheneruvaty novyi token ... obchyslyty uvahu
tsohou tsoho poperednikh tokeniv. Bez optym...") Besides, the ranks are seeded
identically (`set_random_seed(0)` on each, `model.py:178`).

The composition of the pairs also speaks against "an engine twin": exactly identical tokens only
78% of 109, the rest differ by a space or case (`' Bez'+' bez'`,
`' ele'+'ele'`). Engine-driven duplication would give 100% identical ones.

The measurement `synkhro-plan` (`--no-async-scheduling`, 36 runs) will decide it - it stands
first in the night queue `~/vllm-bench/queue-night.sh`.

### 26.08, 00:45 - a more precise lever than the ceiling: the `min_p` floor

The mechanism (the harm sits in the rare tail) directly says WHICH lever
is right. The temperature ceiling chokes the whole distribution; `min_p` cuts the tail
**relative to the peak**, that is, exactly the noisy zone. This is visible in the numbers already taken:

| setting | runs | Ukrainian |
|---|---|---|
| baseline: t=1.0, top_p=0.95, min_p=0 | 36 | 15/36 |
| **t=1.0, top_p=0.95, min_p=0.05** | **36** | **5/36** |
| t=0.8, top_k=40, top_p=0.95, min_p=0.05 | 36 | 10/36 |
| t=0.7, top_p=0.8, min_p=0.05 | 36 | 6/36 |
| ceiling t=0.3 | 16 | 2/16 |
| t=1.0, min_p=0.2 | 16 | 6/16 |

`min_p=0.05` at the FULL temperature 1.0 gives almost the same as the ceiling 0.3,
but does not flatten the model.

⚠️ **THIS CONCLUSION WAS WITHDRAWN on 26.08 at 01:50 - see the section below.** The whole
table above was taken ONLY with the glitch counter, and it proved unsuitable
for such conclusions.

⚠️ The curve has a BOTTOM, not a monotonic decline: `min_p=0.2` gave 6/16 (0.50 pairs per
run) against 0.28 at `min_p=0.05`. I had explained it by the hard cut
driving the model into repeating frequent words - **the measurement did not confirm this**:
the median ID of glitched tokens barely shifted (150347 against 153167 and 153202
in the baseline), that is, the harm remained in the same rare tail. Why 0.2
is worse than 0.05 is an open question. Therefore a sweep of
0.02 / 0.10 and the combination of 0.05 with `top_p=0.9` was queued, not "take 0.05 and
relax".

Implemented as `VLLM_ROCM_MIN_P_FLOOR` (`envs.py` + `sampling_params.py`,
AFTER `_verify_args()`, as a separate block from the ceiling). In `run-int4-mtp.sh`
the variable is there, but for now it is **disabled** (`MINPFLOOR`, default 0): enable it by
the result of the sweep, and at the same time loosen the ceiling - keeping both levers
at once means cutting diversity twice over.

Checked: a client with min_p=0 gets 0.05; a client that itself asked for 0.10
keeps 0.10; greedy sampling is not touched; t=5.0 still gives
`VLLMValidationError`.

### 26.08, 01:00 - anti-stuttering: a rule in the sampler instead of changing the weights

Since more bits do not fit on this machine, and the harm shows up in a very
specific move, let us try to forbid EXACTLY THIS MOVE. Rule: after token X
forbid token Y with the same normal form (without a leading space,
regardless of case). Implemented as a standard vLLM logits processor
(`vllm/v1/sample/logits_processor/anti_stutter.py`), that is, without edits to the hot
path - it is enabled by an argument:

```
--logits-processors vllm.v1.sample.logits_processor.anti_stutter:AntiStutter
```

**Only tokens WITH LETTERS.** A measurement on the clean reference text (GGUF) showed
that the rule would have fired 15 times in 14 362 positions, and 10 of them are
`'0'+'0'` in "1,000,000", `'5'+'5'` in "100+" and `'|'+' |'` in Markdown tables.
That is, without this restriction the tool would break numbers and markup. With the restriction
false firings remain at ~4 in 14 362 (0.03%).

Grouping: 189 412 groups, 242 156 tokens out of 248 320 (98%), the largest group
11 tokens (`uint` / ` uint` / `UINT` / `UInt`…). Building takes 1.9 s at startup.

⚠️ **Two of my own errors, found on the spot.**
1. At first I took `convert_ids_to_tokens` - but Qwen is a BYTE-LEVEL BPE, and that one
   returns `'ðºñģð¾'` instead of `' kro'`. On such a string `.lower()` does nothing, and
   the pair `' Bez'+' bez'` stopped matching - that is, the tool would not
   catch exactly what it was written for. Replaced with `batch_decode`.
2. The import path `vllm.transformers_utils.tokenizer` does not exist in this version;
   the correct one is `vllm.tokenizers.registry`.

⚠️ **And the main caveat, which must be kept in view.** The glitch counter
is worth nothing here: the rule cuts out exactly the pairs it counts,
so it will drop almost to zero EVEN IF the text has not improved. The model simply
takes the second most probable token, and that one may be just as corrupted - the
log has "Pryob" instead of "Pryklad: shchob" ("for example, so that"), and the rule does not touch that. This
trap I had already fallen into with the repetition penalty: the metric fell 3.6-fold, while
the share of collapses did not change at all. Evaluate ONLY with `noncanonical.py`.

### 26.08, 01:20 - the review found a mine in the `min_p` floor

The reviewer (`agy`, read-only) found in the just-written floor an error
of the kind "the server stops working", and a check in the code confirmed it.

**`_validate_spec_decode` rejects any request with `min_p > 0`**, when
speculation is enabled: "The min_p and logit_bias sampling parameters are not
yet supported with speculative decoding" (`sampling_params.py:996`). The floor
stood in `__post_init__`, that is, it raised `min_p` BEFORE this check - therefore
with MTP enabled the server would reject **all non-greedy requests**. Today
the mine would not have gone off (speculation in the unit has been disabled since 21.08), but it would have gone off
exactly on the day it is re-enabled.

Fixed by moving the floor from `__post_init__` into `verify()`, where
`speculative_config` is already known: with speculation the floor is simply not
applied. At the same time two more remarks of the same report were closed:

* the floor is capped above by one (`min(_pidloha, 1.0)`) - otherwise a typo
  `MINPFLOOR=5` would give a distribution made entirely of `-inf`;
* the temperature ceiling itself is bounded below by `_MAX_TEMP` (0.01). The guard against
  nan/inf (`0 < temperature < _MAX_TEMP`) stands at the start of `__post_init__`,
  that is, BEFORE the ceiling, and a ceiling of the order of 0.001 would push the temperature under it
  after the check. This also removes the other edge: a ceiling smaller than
  `_SAMPLING_EPS` would make the request greedy, and requests with `n>1` would fall into
  `_verify_greedy_sampling`.

Regression after three fixes (ceiling 0.3, floor 0.05):

| case | without speculation | with speculation |
|---|---|---|
| t=1.0 top_p=0.95 | t=0.3 top_p=0.9 min_p=0.05 | t=0.3 top_p=0.9 min_p=0 |
| t=0.3 top_p=0.95 | t=0.3 top_p=0.9 min_p=0.05 | t=0.3 top_p=0.9 min_p=0 |
| client itself asks for min_p=0.1 | t=0.2 top_p=0.8 min_p=0.1 | `VLLMValidationError` (standard, not our behaviour) |
| t=0 | unchanged | unchanged |
| t=5.0 / inf | `VLLMValidationError` | `VLLMValidationError` |

The set of class methods was checked against `git HEAD` - it matches (a rule about the fact that
`ast.parse` does not catch a truncated class).

**This is already the third case in a row where the error sat precisely in the FIX, and
not in the original code.** At first the ceiling stood before `_verify_args`, then it
cut `top_p` not always, now the floor would kill speculation.

### 26.08, 01:30 - how many bits group and NF4 actually buy

Three quick experiments on CPU (one tensor at a time - while they ran two quantizations
were working and 13 GB of RAM was free). The measure is the MSE of the reconstruction of the weights
`layers.10.linear_attn.out_proj` (5120×6144); our format is asymmetric INT4.

| bits | group | MSE | better than 4/128 |
|---|---|---|---|
| 4 | 128 (our production) | 2.61e-06 | 1.00× |
| 4 | 64 | 2.08e-06 | **1.25×** |
| 4 | 32 | 1.57e-06 | **1.67×** |
| 5 | 128 | 6.12e-07 | 4.27× |
| 6 | 128 (Q6_K in GGUF) | 1.48e-07 | **17.6×** |
| 6 | 32 | 8.90e-08 | 29.4× |
| 8 | 128 | 9.03e-09 | 289× |

**The branch "select a 4-bit recipe" is closed by this.** Reducing the group from 128 to
32 gives 1.67× where Q6_K needs 17.6× - that is, it covers about 18%
of the gap on a logarithmic scale. This prediction was made BEFORE `vahy-g32`
completes its measurement; if that run shows a noticeable improvement, it means
that this model is wrong, not the run.

**NF4 does not save it either.** Non-linear levels by the quantiles of a normal distribution
give only **1.11×** against our INT4 (checked on four tensors:
1.10-1.12×). The reason is simple: our format is ASYMMETRIC, with its own min/max per
group, so it already adapts to the distribution. A large gain of NF4 happens
against a SYMMETRIC int4, not against ours. The direction was rejected in two
minutes instead of hours of requantization.

⚠️ **The reconstruction MSE says what is ACHIEVABLE on each axis, not which layer is to blame.**
These are different questions, and confusing them has happened before: in the log above there is a measurement where
`out_proj` had the SMALLEST relative error among the quantized layers, and that did not refute
the hypothesis.

**What follows from this for the plan.** The fix of the cause must add bits,
but not everywhere - there is nowhere to put them for all the weights. The cost of selective lifting
to fp16 (from the inventory of the AWQ tensors):

| class | parameters | +VRAM total | what GGUF gave |
|---|---|---|---|
| `self_attn.v_proj` | 84 million | **+126 MB** | **Q8_0 - the most of all** |
| `self_attn.o_proj` | 503 million | +755 MB | Q6_K |
| `linear_attn.out_proj` | 1.51 billion | +2.3 GB | Q6_K |
| `mlp.down_proj` | 5.7 billion | +8.5 GB (does not fit) | Q6_K |

The cheapest and best-justified candidate is **`v_proj` in fp16 for 126 MB**:
it is precisely the one to which GGUF gave more bits than to anything else in the model.

### 26.08, 01:45 - anti-stuttering: checked without a GPU

Two errors of performance and correctness were found before launch. The CSR offsets and
the "token -> group" map were kept on the card, and they are indexed with a Python
integer (`vykhid[-1]`) - every generation step would cause an extra synchronization
GPU->CPU, and with the slice `chleny[zsuvy[h]:zsuvy[h+1]]` the bounds must in general be
plain numbers. Moved to the processor; only a flat list of members stayed on the card. At the same time
a check of the vocabulary bounds was added (a service or added token
no longer indexes the map).

Checked on a mock package, without vLLM and without a GPU:

| case | forbidden | expected |
|---|---|---|
| after `' kro'`, not greedy | `[0,1,2]` - the whole group | the whole group ✓ |
| after `'0'` (digit) | `[]` | nothing ✓ |
| after `' kro'`, GREEDY | `[]` | nothing ✓ |
| after `'khid'` (group of one) | `[5]` | the token itself ✓ |

The package bookkeeping was checked separately too: adding with a greedy flag,
removal, the `SWAP` exchange, one-way transfer - all four are correct. And the
main assumption of the interface is confirmed: the list of output tokens in
`added` is indeed a LIVE reference (42 were appended from outside - the processor sees it
without any state update).

The CLI flags of this build were also checked: `--no-async-scheduling` and
`--logits-processors` both exist, so the two key measurements of the night will
not fail at startup.

### 26.08, 01:50 - the glitch counter does not measure the damage. The ceiling remains

I checked whether the two measures overlap at all, and the answer turned out to be
destructive for half of the evening's conclusions.

On the base `baza-fp16` (23 usable runs):

| runs | non-canonicity, median | mean |
|---|---|---|
| **WITH** glitches (n=12) | 2.9 | 2.4 |
| **WITHOUT** glitches (n=11) | **3.5** | 3.9 |

The correlation "number of glitches ↔ non-canonicity" = **−0.31**. That is, runs with
glitches are damaged even slightly LESS. The two measures catch different damage, and
the glitch counter is not an indicator of text quality.

**What follows from this.**

1. **Anti-stuttering is almost certainly useless.** It targets exactly what
   the counter counts, while the counter with non-canonicity is not linked. Its
   benefit is about zero. I keep the measurement in the queue (it is cheap, and it is an honest
   check of the prediction), but there are no more hopes for it.

2. **"`min_p` is better than the ceiling" - the conclusion is withdrawn.** Those 5/36 were measured only
   by the counter, and the runs then did not yet store tokens, so non-canonicity
   is not counted for them at all. In those experiments where tokens DO exist, the picture is different:

| experiment | non-canonicity | above 5% |
|---|---|---|
| gguf-equivalent | **0.0** | 0% |
| greedy (t=0) | **0.0** | 0% |
| **ceiling 0.3 / temp 0.3** | **0.6** | 0% |
| min_p=0.2 at t=1.0 | 1.8 | 9% |
| vahy-rtn-g128 | 2.1 | 0% |
| vahy-awq-g64 | 2.4 | 0% |
| repetition penalty | 2.6 | 15% |
| baza-fp16 | 2.9 | 17% |

**The temperature ceiling is the only one that gets close to the reference** (0.6 against 0.0 for GGUF
and greedy). `min_p=0.2` gives 1.8, that is, better than the baseline but three times worse than
the ceiling. The repetition penalty 2.6 ≈ baseline - once again it is confirmed that it never worked
although the glitch counter showed a threefold improvement.

**Decision: the ceiling remains in production, the `min_p` floor is NOT enabled.** To the queue
`pidloha-005` was added - to re-measure 0.05 now with token saving, because the old
result proves nothing.

⚠️ And this is already the same lesson again: **do not draw conclusions from a measure that has not been
verified against an independent one.** First the repetition penalty burned this way, now almost
the whole `min_p` axis burned.

### 26.08, 02:00 - inventory: what this build really can do with weights

Checked in the code and on a live card, not from memory.

**Weights that really work on gfx1030:**

| format | status | source |
|---|---|---|
| W4A16, `uint4b8` (symmetric) and `uint4` (with zeros) | ✅ production | `SUPPORTED_QUANT_TYPES` in `rdna_hybrid_w4a16.py` and `triton_w4a16.py` |
| group 32 / 64 / 128 | ✅ | `SUPPORTED_GROUP_SIZES` there too |
| fp16 for layers in `ignore` | ✅ production | this is how `lm_head`, `in_proj_a/b` are kept |
| **8-bit GPTQ via exllama** | ✅ **THE KERNEL WORKS** | launched `torch.ops._C.gptq_gemm(..., bit=8)` on the card: output (4,256), all values finite |
| FP8 | ❌ no hardware | `supports_fp8()` = `on_cdna() or on_rdna4()` |
| Marlin / Machete / CUTLASS / AllSpark | ❌ | CUDA only; `awq_gemm`, `machete_mm` are absent from the build |
| GGUF | ❌ **not supported at all** | there is no `gguf.py` in `quantization/`; that is exactly why an attempt to load `.gguf` failed with `UnicodeDecodeError` |
| bf16 activations | ❌ | no `v_dot2_bf16_bf16`, only `--dtype float16` |

KV cache: our `int4_per_token_head` / `int8_per_token_head`, plus fp16/fp32.
`fp8` for KV will not work for the same reason as for weights.

**The main finding: mixed precision is technically possible.**
`_quantization_scheme_map_from_config` iterates over `config_groups` and builds
its OWN scheme for each `targets` entry, including a separate `num_bits`. And the 8-bit
kernel, as shown above, runs on this card. Therefore a config of the form
"group_0: 4 bits for everything, group_1: 8 bits on `v_proj`" is parsed and should
run. This is a direct path to what was lacking: **more bits
than 4 where they are needed, without switching to 8 bits everywhere** (27 GB does not fit into 32 GB
of VRAM).

⚠️ The KERNEL was checked, not the end-to-end path. Whether the dispatcher
`compressed-tensors` builds two different schemes in one model and whether the
loader breaks on mixed forms - is not checked. This is the next step, and it is
cheap: one model, two groups, an attempt at startup.

**For comparison - llama.cpp in LM Studio** (backend 2.30.0, `b1a064ab`):
`libggml-hip.so` is built EXPLICITLY for `gfx1030` and contains the unpacking kernels for
`q2_K q3_K q4_0 q4_1 q4_K q5_K q6_K q8_0` and all the I-quants
(`iq1_s iq1_m iq2_xxs iq2_xs iq2_s iq3_xxs iq3_s iq4_nl iq4_xs`).
So **on the same hardware llama.cpp gives 3.5-8.5 bits in steps, while our
vLLM gives exactly 4 or fp16, and nothing in between.** This is the real reason why
the GGUF reference at 5.92 bits is still unreachable in vLLM: not that the engine is better, but the choice
of formats is wider.

## 26.08 - stage 1 of the reconciliation plan: the weights of the two engines are identical

The first stage of the plan `docs/plan-reconciliation.md` is complete.

**The second model did not have to be quantized.** A ready folder
`~/models/Qwen3.8-27B-RTN-g32sym` has the scheme `int4, group_size=32,
symmetric=true, strategy=group`, and this is structurally the same as the `Q4_0` format in
llama.cpp: a block of 32 weights, one scale factor in half precision, integer
values from -8 to 7. Therefore what was needed was not re-quantization but an exact
conversion.

**Produced** `/mnt/hdd/LLMs/Qwen3.8-27B-RTN-g32sym-Q4_0.gguf`
(19.5 GB). The converter and the check are in `~/vllm-bench/tasks/`:
`convert_compressed_tensors_to_gguf.py`, `verify_tensors.py`.

**The difference is EXACTLY ZERO** on 25 randomly chosen tensors of all kinds
(fully connected, full attention, linear attention with a permutation of the V heads). The GGUF side
was unpacked by the standard `gguf.quants.Q4_0.dequantize_blocks`, that is, by code
independent of the converter.

⚠️ **Zero by itself proved nothing** - the converter and the check shared
one assumption: the order of the four-bit values in a 32-bit word and the zero offset.
Proved separately, by comparison with the original unquantized weights
(`~/vllm-bench/tasks/reconcile-with-original.py`):

* order of values: correlation with the original is 0.996, while with the reversed
  order it is 0.0002;
* zero offset: relative error 0.3171 / **0.0887** / 0.3224 for offsets 7 / 8 / 9,
  that is, a distinct minimum exactly at 8. Correlation is NOT suitable here: the constant term
  hardly shifts it (0.9941 against 0.9961).

**The file really works.** `llama-cli` loaded it on the CPU and produced
a meaningful text, that is, the architecture `qwen35` (48 GatedDeltaNet layers + 16
full-attention) this build supports, not only in the code. The speed on the CPU -
prefill 10 tokens/s, generation 1.6 tokens/s; this determines the scale of the experiments.

⚠️ `llama-cli` in this build by default goes into conversational mode, and `-no-cnv` does not
stop it: without standard input it prints prompts `>` and exits. For
non-interactive runs use `llama-completion`.

**Instruments for stage 3 are already in the build:** `llama-debug` (flags `--save-logits`
and `--tensor-filter REGEX`) and `llama-eval-callback`, which prints the numeric
values of each intermediate tensor of the graph, not just the names.

## 26.08 - instruments for the comparison are ready, and the first number of stage 2

**Three instruments.**

1. `llama-zond` - our own application in `~/llama.cpp/tools/zond/` (target
   `llama-zond`). The existing `llama-debug` and `llama-eval-callback` were NOT enough:
   the first saves logits only for the last position of the request and switches off the
   callback when it saves them; the second does not generate subsequent tokens and only prints
   slices to the screen. The probe saves the full logit vector at EACH step plus
   the intermediate tensors matched by name pattern into binary files.
2. `~/vllm-bench/reference.py` - computation in `bfloat16` on the CPU.
   ⚠️ `float32` on this Xeon E5-2699 v3 is three times faster than `bfloat16`
   (540 against 1509 ms on a small model: AVX2 FMA against software emulation), but
   27B in `float32` is 108 GB, does not fit. Therefore `bfloat16`, 50 GB in memory.
   Forward pass on 100 tokens - 420 s, generation - 17.8 s per token.
3. `~/vllm-bench/probe-vllm.py` + `vllm/v1/sample/logits_processor/dump_logits.py`.
   The handler sees the logits in float32 BEFORE `sample()`, that is, before temperature and
   the cut-offs (`sampler.py:97-102`) - checked by reading the code.
   ⚠️ The subagent did not set `dtype` and `max_model_len`; without them the engine would take
   `bfloat16` from `config.json` (does not work on RDNA2) and a window of 262144 (the cache does not
   fit). Added manually.

**The comparison instrument** - `~/vllm-bench/reconcile.py`. The main measure of stage 2 is not
the absolute difference of logits, but its ratio to the MARGIN between the first and second
candidate: it alone decides whether the deviation can flip the choice.
Checked on synthetic data: identical vectors - 0; a shift of the logits by a constant -
1.8·10⁻¹⁵ (softmax does not see it); a jump of the error at the 8th layer was detected with a ratio of
3810, against 1.11 for the largest false one.

**The first number.** The request "Stolytsia Ukrainy - tse misto" ("The capital of Ukraine is a city") splits into tokens
identically in both engines: `[212396, 63890, 4096, 175546, 1892, 159043, 151104,
149487]` - almost all from the distant tail of the vocabulary.

| step | reference bf16 | llama.cpp 4 bits | margin | max Δ | Δ/margin |
|---|---|---|---|---|---|
| 0 | `,` | `,` | 0.750 | 1.859 | 2.48 |
| 1 | ` iake` | ` iake` | 0.250 | 1.796 | 7.18 |
| 2 | ` ne` | ` shch` | 0.312 | 1.300 | choice diverged |

**The error of four-bit quantization exceeds the margin between the first and
second candidates by 2-7 times.** The choice holds on chance, and at the third step
it flips. At the same time both texts are good Ukrainian ("never sleeps"
against "receives millions of tourists every year") - quantization by itself in
greedy mode does not produce artifacts.

⚠️ **A FLAW OF THE DESIGN, found right here.** Steps 3 to 19 of this table are
NOT SUITABLE: as soon as the choice diverged, the engines went on to different texts, and further
the distributions are compared in DIFFERENT contexts. Divergence up to 27 logits there is
a property of different sentences, not of the engine. The correct way is TEACHER FORCING:
run both engines through the same chain of tokens and compare the distributions
at every position of one forward pass. Commissioned for both instruments.

## 26.08 - stage 2 complete: THE ENGINE IS NOT TO BLAME (in the checked mode)

Both engines went through the same request on BIT-IDENTICAL weights
(`~/models/Qwen3.8-27B-RTN-g32sym` and the file made from it
`Qwen3.8-27B-RTN-g32sym-Q4_0.gguf`), greedily, with a fixed seed.
llama.cpp - on the CPU, vLLM - on two cards with TP=2.

**They generated an IDENTICAL chain of 20 tokens**, character for character:
`', iake shchoroku pryimaie miliony turystiv. I, zvychai'` ("which receives millions of tourists every year. And, as usual").
Thus the context at each step was identical, and the comparison is valid for all
20 steps without teacher forcing.

| step | reference bf16 | both engines | margin | reference↔llama | reference↔vLLM | **llama↔vLLM** |
|---|---|---|---|---|---|---|
| 0 | `,` | `,` | 0.750 | 1.859 | 1.903 | **0.135** |
| 1 | ` iake` | ` iake` | 0.250 | 1.796 | 1.766 | **0.145** |
| 2 | ` ne` | ` shch` | 0.312 | 1.300 | 1.301 | **0.150** |

The median share of "engine divergence / quantization cost" - **0.011**.

**Conclusion.** Two independent implementations, with different kernels, on different hardware
(CPU against two GPUs), agree to within ~0.15 of a logit, whereas
quantization costs 1.8-1.9. The plan's hypothesis - "a small deviation in the math
of the engine" - in this mode is REFUTED. The damage is produced precisely by four-bit
quantization, not by the engine.

⚠️ **The limits of the claim, and they are essential.** The mode checked: greedy choice,
the key-value cache in fp16, `enforce_eager=True` (without graph capture),
window 4096, context 8 tokens, without speculation. The production service works differently:
**int8 cache, window 163840, captured graphs, context up to 60 thousand**. Each of these
differences is a separate place where an engine fault could live, and none of them is
touched by this experiment. The instrument now sees divergences of 0.15 logits, so
checking them is cheap, and it is needed.

**Instruments:** `~/vllm-bench/triple.py` (three-way comparison),
`~/vllm-bench/reconcile.py` (pairs), `~/vllm-bench/probe-vllm.py` +
`vllm/v1/sample/logits_processor/probe_hooks.py`.

⚠️ The hooks had to be moved to a separate module INSIDE the vLLM tree. `apply_model`
forwards the function to the worker processes, and packaging goes only by the name
"module.function": a nested function has no name
(`Can't pickle local object 'worker_init_probe.<locals>._init_fn'`), and the function
from the launch script belongs to `__main__`, which the worker does not have. The settings
are passed by environment variables, which the workers inherit themselves. It is also needed
`VLLM_ALLOW_INSECURE_SERIALIZATION=1`.

## 26.08 - refinement of the measure and check of the differences of the production mode

**The measure was corrected, and this changed the numbers threefold.** At first I took as the main measure
the LARGEST difference of the logit over the whole vocabulary. It is wrong: the largest difference
falls mostly on tokens that are not even close to competing for first place.
By it, it came out that at steps with a margin of 0.04-0.14 the choice would have to
flip - yet it did not flip EVEN ONCE out of twenty.

The correct measure is the **shift of the MARGIN ITSELF** between the first and second candidate, that is,
how much the second engine brings closer together or pushes apart the same pair of tokens. A check
on synthetic data:

| case | max difference | margin shift | what actually happened |
|---|---|---|---|
| distant token +9.0 | 9.00 | 0.0000 | choice did not change |
| second candidate +0.05 at margin 0.02 | 0.05 | threat 2.50 | choice flipped |

Numbers by the correct measure (mean absolute margin shift, 20 steps):

| source of deviation | margin shift |
|---|---|
| engine difference (llama.cpp ↔ vLLM) | **0.042** |
| eight-bit cache beyond that | **0.005** |
| four-bit quantization | **0.11-0.45** |

**The int8 cache is justified.** vLLM with `int8_per_token_head` gave THE SAME chain
of 20 tokens as the fp16 cache and as llama.cpp; its contribution (0.005) is smaller than the
divergence of the engines themselves. ⚠️ This is at a context of 8 tokens, where the cache hardly
works; a long context is checked separately.

**Small things that cost time:**
* Graph capture failed not because of a defect, but because of a lack of memory: `OutOfMemory`
  when trying to allocate 392 MiB for the capture. Repeat with a smaller share.
* `llama-zond` on 8000 tokens fails with
  `GGML_ASSERT(n_tokens_all <= cparams.n_batch)`: the default batch size is smaller
  than the request. `-b 8192` is needed. Independence from the batch size was proved
  separately (difference exactly 0.0 for `-b 1`, `-b 2`, `-b 2048`).
* Orphaned vLLM workers after the stop of the run held almost all video memory,
  and the NEXT launch failed with "0.98 GiB free of 16". This is easy to attribute to the wrong
  cause. Clean up via `vllm-stop.sh`.
* ⚠️ Subagent processes (`llama-zond`, `reference.py`) open `/dev/kfd`
  even when they compute on the CPU and when empty device visibility variables are set for them.
  The computations do run on the CPU, but a context on the card
  is created - for the purity of measurements this has to be taken into account.

**Teacher forcing is ready and verified**: the logits from `--forced-tokens` match
step-by-step generation with a difference of **exactly 0.0** at all positions and all
tokens of the vocabulary.

## 26.08 - the scale of one's own noise: the engines agree among themselves no worse than one implementation with itself

While checking teacher forcing on the reference, I came across the most important number of the whole
experiment. The `bf16` reference logits obtained in ONE pass over the whole chain do NOT
match the logits of the same reference obtained STEP BY STEP: the largest
difference 0.219, the mean 0.017. This is the same model, the same weights, the same code -
the only difference is how many tokens are processed at a time. In half precision
the order of summation changes, and so does the result.

⚠️ In `llama.cpp` the same check gave **exactly 0.0** - it computes in fp32 on
the CPU with an unchanged order of reduction. That is, this is a property NOT of the comparison, but
of half precision itself.

Hence the full scale, all in the same units (the mean absolute shift of the margin between
the first and second candidate, 20 steps):

| source of deviation | margin shift |
|---|---|
| **one implementation with itself**, only a different batch size (bf16) | **0.022** |
| two DIFFERENT implementations, different hardware (llama.cpp on CPU ↔ vLLM on 2 cards) | **0.042** |
| eight-bit cache beyond that | 0.005 |
| **four-bit quantization** | **0.11-0.45** |

**Main conclusion of stage 2.** Two independent engines agree with each other to an accuracy
of 0.042 - only twice as large as 0.022, with which ONE implementation agrees with itself
when the batch size changes. That is, the divergence of the engines does not go beyond the limits of
ordinary numerical noise of half precision. There is no defect in the mathematics of vLLM.

Quantization, by contrast, shifts the decisive quantity 5-20 times more strongly.

⚠️ **Consequence for the instrument:** the `bf16` reference has its own noise of 0.022 and therefore is NOT
suitable for measurements finer than this quantity. If better resolution is ever needed,
compute the reference in `float32` (27B does not fit into memory,
it would have to be done layer by layer) or compare only identical processing modes with each other.

## 26.08 - ⚠️ llama.cpp SUBSTITUTES the request text: handling of control sequences

The first measurement on a long context (8000 tokens) gave a margin shift of **2.16**
against 0.042 on a short one - that is, the divergence of the engines was apparently 50 times worse.
This turned out to be an INSTRUMENT DEFECT, and here is how it gave itself away.

The token chains had different lengths: 5 steps in llama.cpp against 6 in vLLM.
The alignment check showed that when shifted by one step the mean largest
difference drops from 13.4 to 3.6 - a sign of comparing different positions.

The real cause: the requests were DIFFERENT. llama.cpp counted 8002 tokens, vLLM -
8000. The divergence begins at position 7985:

```
llama.cpp: '.'    '\n'   'The'  ' capital' …
vLLM     : '.\\'  'nThe'        ' capital' …
```

In the text of the log, inside the table, there stands a LITERAL sequence of two
characters - a backslash and "n". `llama-cli`/`llama-zond` by default process
control sequences (`-e, --escape, --no-escape`) and turned it into
a real line break, that is, they SUBSTITUTED the request text.

**Rule: for comparison always `--no-escape`, and better still - teacher forcing
with a ready chain of tokens (`--forced-tokens`), which excludes the question
of tokenization altogether.** Before any comparison, verify `prompt_tokens.bin` of both
engines for identity.

⚠️ The advice from the out-of-memory message ("try
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`") on this machine is HARMFUL:
this mode breaks the allocator so that even `torch.zeros(1)` fails.

## 26.08 - long context: the engines agree here too. But the probe lies at the first step

Context of 8000 tokens (an excerpt of this same log), requests IDENTICAL (verified
element by element, 8000 tokens each, with `--no-escape`).

**The actual output of both engines is the same**: `` ` ✅ |\n\n** ``.

| alignment | margin shift | choice matches |
|---|---|---|
| step by step | 2.60 | 0 of 5 |
| **with a shift of 1** | **0.0925** | **5 of 5** |

⚠️ **A defect of the vLLM probe.** On a long request the logits handler fires an EXTRA
time - on an intermediate part of the request, because a long request is processed in parts.
This phantom record goes into `logits.bin` and `tokens.bin` FIRST, shifting everything further.
The sign is unambiguous: the first five candidates there are the beginnings of Ukrainian sentences
(` Rezult`, ` St`, ` Shcho`, ` Per`, logit 15.0), whereas the request ends
inside an English table row. In the llama.cpp distribution the token ` Rezult`
has rank **73 330**.

That the phantom does not belong to the output is proved directly: `manifest.json` shows
`"generated_text": "` ✅ |\n\n**"` - that is, the engine DISCARDED this token.

**Comparison rule:** align the vLLM logits by `generated_tokens` from
`manifest.json`, taking the LAST N records, not the first. On a short request
(8 tokens) there is no phantom, because the request fits into one part - that is exactly why it
did not show up earlier.

**Summary for context:** margin shift between the engines 0.042 at 8 tokens and
0.0925 at 8000. There is growth, but it is four times smaller than the cost of quantization
(0.11-0.45) and of the same order as the engines' own half-precision noise (0.022).

**Graph capture could NOT be verified** - five attempts, none reached
the computations: three times lack of memory at the stage `profile_cudagraph_memory` (it runs BEFORE
the allocation of the cache and itself creates intermediate quantities for the whole batch), once
`hipErrorIllegalAddress` while loading the weights (a known startup defect; the driver
survived). This is the only one of the four differences of the production mode that remained
unverified, and for it there is a precedent: garbage with MTP and 4 draft tokens was
a CUDA-graph defect.

## 26.08 - switching models on request

`~/models/model-switch.sh` - selecting the model that the service serves, without editing the unit:

```
model-switch.sh --awq     production AWQ (group 128, with calibration)
model-switch.sh --rtn     RTN-g32sym (group 32, WITHOUT calibration)
model-switch.sh --noout   AWQ-g64 with out_proj in fp16
model-switch.sh --status | --stop
```

Mechanism: the script writes one line `MODEL=/path` to
`~/models/current-model.env`, and `run-vllm-qwen.sh` reads this file BEFORE
the default value. An explicit `MODEL` variable in the environment still takes precedence, so
manual runs work as before. The unit was not changed at all.

⚠️ Only ONE model runs at a time: the weights take 19-20 GB against 32 GB across the two
cards together. "On request" here means switching (about two minutes), not
two servers side by side.

**ComfyUI node:** `video-upscale/ComfyUI/custom_nodes/vllm_qwen/` - its own,
using only the standard library. The built-in ComfyUI nodes for language models
go through the Comfy cloud service with its keys and do not allow an arbitrary
address to be set, and third-party packs would have to be pulled from the network.
⚠️ The node is only a client of an already running server; it does not occupy any GPU.
But ComfyUI itself, when started normally, takes GPU[1], that is, the same card that
vLLM needs for tensor parallelism. For text experiments, run it
with `--cpu`; at the same time, video upscaling will not work together with vLLM. This is a limit
of the hardware, not of the settings.

## 26.08 - ⚠️ IMPORTANT CORRECTION: the correctness of the FORWARD PASS is proven, not of the sampler

Artifact run on llama.cpp with BIT-FOR-BIT IDENTICAL weights
(`Qwen3.8-27B-RTN-g32sym-Q4_0.gguf`), the same test script `artifacts.py`, sampling
parameters set explicitly (`t=1.0, top_k=20, top_p=0.95, min_p=0`), 36+36 runs:

| experiment | engine / weights | runs | median non-canonicity | share > 5% |
|---|---|---|---|---|
| llamacpp-identical | llama.cpp / RTN-g32sym | 22 | **0.5** | 5% |
| base-fp16 | vLLM / **AWQ** | 23 | **2.9** | 17% |
| gguf-equal | llama.cpp / other GGUF | 22 | 0.0 | 0% |
| weights-rtn-g128 | vLLM / RTN-g128 | 11 | 2.1 | 0% |

Glitch counter: llama.cpp gave **3 of 36** Ukrainian runs with artifacts
against 15 of 36 for the vLLM base. So the repeats REPRODUCE on llama.cpp as well, but
less often.

⚠️ **The comparison above is UNEQUAL**: `llamacpp-identical` is the RTN-g32sym weights, while
`base-fp16` is vLLM with a DIFFERENT model (production AWQ, group 128, with calibration).
Both the engine and the weights differ. This table cannot support a conclusion about the engine.

**What really follows from this is the limit of what has been proven.** Stage 2 compared logits under
GREEDY selection and showed that the FORWARD PASS in vLLM is correct (divergence 0.042
against 0.022 of the own noise). But the artifacts appear only under SAMPLING, and
the sampler is a separate component that this comparison did not touch at all. At t=1.0
a difference of 0.04 in a logit splits the two generations completely, so the samplers can be compared
only statistically.

So the open question has narrowed and become concrete: **do the two engines IMPLEMENT
sampling** (the order of applying temperature, top_k, top_p, the stream
of random numbers)? The next step is the same test machine on vLLM with the SAME
RTN-g32sym weights.

## 26.08 - the samplers of the two engines apply temperature in the OPPOSITE order

Checked by reading the sources of both engines.

**vLLM** (`v1/sample/sampler.py:277-291`): temperature first, then truncation.

```python
logits = self.apply_temperature(logits, sampling_metadata.temperature, ...)
...
random_sampled, processed_logprobs = self.topk_topp_sampler(
    logits, sampling_metadata.generators,
    sampling_metadata.top_k, sampling_metadata.top_p)
```

**llama.cpp** (`common/common.h:260-270`) - the default chain, temperature LAST:

```
penalties -> dry -> top_n_sigma -> top_k -> typical_p -> top_p -> min_p
          -> xtc -> temperature
```

**Consequence.** At `t = 1,0` dividing by one changes nothing and the orders
coincide, so our artifact measurements (all at `t=1,0`) remain valid.
But as soon as the temperature moves away from one, settings that LOOK THE SAME
mean different things:

* vLLM at `t=0,3`: logits sharpen, and `top_p=0,9` cuts MORE, because on
  the sharpened distribution, 90% of the mass is reached with fewer tokens;
* llama.cpp at `t=0,3`: `top_p=0,9` works on the UNsharpened distribution and
  cuts less, and the sharpening then applies to what is left.

⚠️ This is exactly the production mode the service runs in (ceiling 0.3, `top_p` 0.9).
Comparing the engines at `t≠1` without accounting for the order means comparing
SETTINGS, not engines. The same kind of trap as the one already described in
`artifacts.py` on the default values of llama.cpp.

## 26.08 - ANSWER: the WEIGHTS are to blame, not the engine. Verified under sampling

The same test script `artifacts.py`, the same sampling parameters (`t=1,0, top_k=20, top_p=0,95,
min_p=0`), 36+36 runs, on BIT-FOR-BIT IDENTICAL `RTN-g32sym` weights.
Permutation test on the difference of median non-canonicity, 20 000 permutations:

| comparison | medians | p | conclusion |
|---|---|---|---|
| **engine** (weights identical): vLLM ↔ llama.cpp | 0.78 ↔ 0.50 | **0.077** | not significant |
| **weights** (engine the same): AWQ-g128 ↔ RTN-g32 | 2.92 ↔ 0.78 | **0.0005** | **SIGNIFICANT** |
| group 128 ↔ 32 (both RTN, same engine) | 2.14 ↔ 0.78 | 0.051 | borderline |
| calibration AWQ ↔ RTN (both g128) | 2.92 ↔ 2.14 | 0.41 | not significant |

**Main point.** Replacing the weights on the same engine gives an improvement of 3.7 times with
p = 0.0005. Replacing the engine on the same weights gives no significant difference at all.
So the conclusion of stage 2 is confirmed under sampling as well, not only under
greedy selection: **the engine is not to blame, the weights are**.

⚠️ **THIS REFUTES the earlier journal entry** "the group as a factor matters almost
nothing". That conclusion rested on the GLITCH COUNTER (`weights-awq-g64` 6/16 against
15/36 for the base), which, as established earlier, correlates with quality at −0.31.
By the honest measure the group matters the most of all the factors examined.

⚠️ Limits: `weights-rtn-g128` has only n=11, so the contributions of "finer group"
and "no calibration" cannot be separated with these data - only their combined effect is significant.
To separate them, a series of 36 RTN-g128 runs and, preferably, AWQ-g32 is needed.

**Practical consequence.** `~/models/Qwen3.8-27B-RTN-g32sym` for Ukrainian
is substantially better than the production AWQ. It is also the one running now;
`model-switch.sh --awq` switches back to the old one.

⚠️ The glitch counter here also diverged from the honest measure: it gave vLLM 11/36 against
3/36 for llama.cpp, that is, "four times worse", while non-canonicity shows no
difference (p = 0.077). It must not be trusted any further.

⚠️ The test machine reported: "in 2 of 36 English runs the token gluing does NOT equal
the server text". For Ukrainian there were no such runs, so the numbers above remain valid,
but for English these two runs should be considered invalid.

*(Section removed: the author's local client setup, not related to the engine.)*

## 26.08 - `reasoning_effort`: reaches BOTH engines; my earlier claim about llama.cpp verbosity was WRONG

**The parameter works in both.** vLLM passes it as variables of the conversation template
(`entrypoints/openai/chat_completion/protocol.py:579`), llama.cpp into
`chat_template_kwargs` (`tools/server/server-common.cpp:1312-1321`). Our GGUF
contains the SAME template (6 mentions of `reasoning_effort`), so the behavior is shared.

**All the logic is in the MODEL's template, not in the engines** (`chat_template.jinja:45-56`):

* `xhigh` (the default) - inserts the instruction "think carefully, validate key assumptions,
  consider plausible alternatives, prioritize correctness";
* `low` - "keep your thinking brief and focused, moving directly to the
  conclusion";
* `medium` - **inserts nothing**; there is no branch for it in the template.

So this is a SENTENCE-LEVEL INSTRUCTION in the system prompt, not a hard budget. Therefore
the length of reasoning changes loosely and NON-monotonically, and in the same way in both engines.

⚠️ **Valid values: `low`, `medium`, `xhigh`. The value `high` does NOT exist.**
vLLM returns 400, llama.cpp returns a Jinja exception as plain text of the response. In Open
WebUI there is a "Custom" field - that is exactly where `xhigh` must be entered.

### Correction of the earlier entry

I had written that "llama.cpp is much more verbose in reasoning" (1518 tokens against
~145 for vLLM). **This claim is false, and the cause was an UNCONTROLLED
comparison**: vLLM ran with its own settings (`top_k` 20, `top_p`
cut by the ceiling to 0.9), while llama.cpp ran with its own defaults (`top_k` 40,
`top_p` 0.95, `min_p` 0.05).

On the SAME sampling parameters (`t=0, top_k=20, top_p=0,9, min_p=0`), the same question:

| level | llama.cpp | vLLM |
|---|---|---|
| `low` | 718 tokens | 754 |
| `medium` | 781 | 820 |
| `xhigh` | 402 | 487 |

The difference is within a few percent. The engines behave the same here too, which makes this
the third independent proof of the same conclusion.

⚠️ The same kind of trap, already described twice in this journal: comparing
the engines WITHOUT an explicitly set sampling measures SETTINGS, not engines.

## 26.08 - ⚠️ two errors in the streaming of the router

The client saw: `Response payload is not completed: <TransferEncodingError: 400,
message='Not enough data to satisfy transfer length header.'>` - on BOTH
engines, that is, the defect was in the intermediary, not in the engines.

**1. The client closed before the stream was read.** It happened like this:

```python
async with httpx.AsyncClient(...) as cl:
    resp = await cl.send(req, stream=True)
    async def relay(): ...
    return StreamingResponse(relay(), ...)   # ← the block ends HERE
```

`async with` closes at `return`, while the Starlette generator reads LATER -
by then the connection is dead and the body is cut off. The client is created INSIDE
the generator.

**2. `aiter_raw()` instead of `aiter_bytes()`.** The first returns bytes TOGETHER with
the transfer encoding, and Starlette applies its own on top, a double encoding
that the client does not decode either.

Checked after the fix: directly through the router - 502 chunks and
`[DONE]`; through Open WebUI - 1502 chunks, no errors; the streamed
switch notification also arrives intact.

⚠️ Both errors are visible ONLY in streaming mode. My checks before that
were run without `stream`, which is why they did not find them. Both modes must be checked separately.

## 26.08 - ⚠️ in the LIVE chat the engines were compared with DIFFERENT settings

Measured through `/props` of the llama-server itself:

| parameter | vLLM (service) | llama.cpp (default) |
|---|---|---|
| `min_p` | 0.0 | **0.05** ← cuts off the tail of the distribution |
| order | temperature -> `top_k` -> `top_p` | `top_k` -> `top_p` -> `min_p` -> **temperature** |
| ceiling | temperature ≤ 0.3, `top_p` ≤ 0.9 | none |

So llama.cpp without explicit parameters itself suppresses rare tokens - exactly the thing
we are studying. A comparison "by eye" in the chat window measured the SETTINGS, not the
engines, and showed llama.cpp as cleaner without grounds.

⚠️ The measurements by the test script `artifacts.py` are NOT affected: there the sampling parameters are set explicitly
(`min_p: 0.0` etc.), and that is exactly why the conclusion "the engine is not to blame, the weights are"
(p = 0.0005) remains valid.

**Fixed in the router** (`zvesty_parametry`): both engines are given
identical explicit values; for llama.cpp, the following are additionally set to the neutral
position `repeat_penalty`, `typ_p`, `top_n_sigma`, `xtc_probability`,
`dry_multiplier`, and `samplers` is reordered to
`["temperature","top_k","top_p","min_p"]` to match vLLM. The service ceiling
is reproduced in the router, so llama.cpp gets the same numbers (the cut
is idempotent; in vLLM it simply changes nothing a second time).

Checked with the `/completion` response with `verbose`: llama.cpp indeed applied
`temperature 0.3, top_k 20, top_p 0.9, min_p 0.0` and the order
`['temperature','top_k','top_p','min_p']`.

The router prints the effective parameters of each request to
`~/vllm-logs/router.log` - lines of the form
`[model] t=0.3 top_p=0.9 top_k=20 min_p=0.0 reasoning=low`.

## Can vLLM be given a GGUF format with flexible UD quantization (26.08)

The question was posed as follows: can vLLM read GGUF files where DIFFERENT tensors
are quantized differently (so-called UD builds - Unsloth Dynamic, `UD-Q4_K_XL`),
and what this would cost in speed.

### Starting point: vLLM no longer has this

In our branch (commit `c296851a7`) the file
`vllm/model_executor/layers/quantization/gguf.py` **is absent altogether**. The support
has been moved out of the vLLM tree into the external application `vllm-gguf-plugin`
(`docs/features/quantization/gguf.md`, issue vllm-project/vllm#39583). The application
is connected through the standard extension point:

```toml
[project.entry-points."vllm.general_plugins"]
gguf = "vllm_gguf_plugin:register"
```

The clone is placed in `~/vllm-gguf-plugin-src` (commit `fb973ad`, 20.08.2026).

### What our UD file actually contains

Measured with `gguf.GGUFReader` over 866 tensors
`Qwen3.8-27B-UD-Q4_K_XL.gguf` (16.34 GiB):

| type | tensors | size | share |
|---|---|---|---|
| Q5_K | 191 | 7.38 GiB | 45.2% |
| IQ4_XS | 70 | 2.91 GiB | 17.8% |
| Q4_K | 69 | 2.85 GiB | 17.4% |
| Q6_K | 56 | 2.67 GiB | 16.3% |
| IQ4_NL | 6 | 0.26 GiB | 1.6% |
| Q8_0 | 110 | 0.12 GiB | 0.7% |
| Q3_K | 3 | 0.11 GiB | 0.7% |
| IQ3_S | 1 | 0.04 GiB | 0.2% |
| F32 | 360 | 0.01 GiB | 0.1% |

For comparison, our own `RTN-g32sym-Q4_0.gguf`: only Q4_0 (68.5%),
F16 (31.4%) and F32. So "flexibility" here means **nine different types in one
file**, including the IQ family, which requires lookup tables.

### Flexible quantization is supported - and even by design

The type is stored not globally but separately for each tensor, and even for
each part of a merged layer (`shard_weight_type`). `apply()` has a direct branch
for the case of parts of different types (`quantization/linear.py`):

```python
if len(set(shard_weight_types)) == 1:
    out = fused_mul_mat_gguf_op(x, qweight, shard_weight_types[0])
    ...
result = []
for idx in shard_id:
    start, end, offset = layer.qweight.shard_offset_map[idx]
    qweight_type = layer.qweight_type.shard_weight_type.get(idx, fallback_wtype)
    result.append(fused_mul_mat_gguf_op(
        x, qweight[start:end, :offset].contiguous(), qweight_type))
out = torch.cat(result, axis=1)
```

So the fusion (`qkv_proj`, `gate_up_proj`) **falls apart** into separate multiplications,
as soon as the parts have different types. Measured on our file:

* `qkv_proj` - of mixed types in **17 of 17** layers (100%);
* `gate_up_proj` - in **25 of 65** (38%).

Example of layer 63: `attn_q` Q5_K, `attn_k` Q6_K, `attn_v` Q8_0.

In addition, the parts are padded with zeros to the widest row. The calculated cost:
**+0.55 GiB** on the fused layers (+7.4% over them, +3.4% over the file), altogether about
16.89 GiB in memory, that is, **8.45 GiB per card** at TP=2.

### Our architecture is supported

The application has `weights_adapter/qwen3_5.py` - a complete adapter for Qwen3.5/3.6,
with the mapping of GatedDeltaNet names (`ssm_alpha`, `ssm_beta`, `ssm_conv1d`,
`ssm_out`), the restoration of the head layout (`GGUFHeadTilingLayout`) and even
reading the MTP draft from the `nextn` block. All the vLLM interfaces it imports
(`WeightsMapper`, `vllm.transformers_utils.configs.qwen3_5`) are present in our branch.
Half precision is supported (`config.py`: `[torch.half, torch.bfloat16,
torch.float32]`, and the kernel's default is `ScalarType::Half`), that is, the absence of bf16 on
RDNA2 is not an obstacle.

### Split between two cards: checked by arithmetic

Row-split layers (`ffn_down`, `attn_output`, `ssm_out`) are cut in
PACKED bytes in half (`params.py: load_row_parallel_weight`). Therefore
the number of blocks in a row must be even. Checked over all such
tensors of our file - **it holds everywhere**:

| layer | type | K | block | blocks/row |
|---|---|---|---|---|
| ffn_down | IQ4_XS / Q4_K / Q5_K / Q6_K / IQ3_S | 17408 | 256 | 68 |
| ffn_down | IQ4_NL | 17408 | 32 | 544 |
| attn_output, ssm_out | Q4_K / Q5_K / Q6_K / IQ4_XS | 6144 | 256 | 24 |
| ssm_out | Q8_0 | 6144 | 32 | 192 |

### Two real obstacles

**1. The build under ROCm - there is NO obstacle (checked by a run on 26.08).**

⚠️ Here I first wrote a false statement obtained from a subagent, and retold
it aloud. It was claimed that `setup.py` never declares the macro `USE_ROCM`,
although the sources rely on it in 72 places, so `hipcc` compiles the branches
for NVIDIA and the build fails. This is **false**.

In fact, the macro is added by `BuildExtension` itself from `torch.utils.cpp_extension`,
and it is the same one that converts `.cu` to `.hip`. The kernel compilation line:

```
/opt/rocm-7.2.4/bin/hipcc ... gguf_kernel.hip
    -D__HIP_PLATFORM_AMD__=1 -DUSE_ROCM=1 -DHIPBLAS_V2
    -DUSE_HIP -DUSE_ROCM --offload-arch=gfx1030
```

The build **without any edits** passes (`CODE=0`), with only warnings about
ignored `hipError_t` in `hip_compat.h`:

```bash
PYTORCH_ROCM_ARCH=gfx1030 MAX_JOBS=16 \
    ~/vllm-env/bin/pip install -e . --no-build-isolation
```

The lesson is the same as before: **the subagent's report is not evidence**. The claims about
build flags are checked by the compilation line, not by reading `setup.py`.

The kernels themselves are suitable for RDNA2: there are no matrix instructions (`mma`, `wmma`, `mfma`)
at all, `__dp4a` has a branch for `__builtin_amdgcn_sdot4`
(gfx1030 has `v_dot4_i32_i8`), the wave size of 32 is determined correctly.
There is also a fallback path **on Triton only** (`VLLM_GGUF_USE_CUDA=0`).

**2. The prefill stage will take the worst path for us.** The dispatcher
(`linear.py`):

```python
if x.shape[0] <= mmvq_safe and qweight_type in MMVQ_QUANT_TYPES:
    y = ops.ggml_mul_mat_vec_a8(...)          # narrow kernel, decode
elif qweight_type in MMQ_QUANT_TYPES:          # FUSED kernel
    y = ops.ggml_mul_mat_a8(...)
elif qweight_type in DEQUANT_TYPES:            # unpack + torch.mm
    weight = ops.ggml_dequantize(...)
    y = x @ weight.T
```

Thresholds `mmvq_safe`: 2 tokens for K types (6 for narrow layers), 8 for IQ types
(16 for narrow ones). Since `MMQ_QUANT_TYPES` contains all K types, for them the branch
with unpacking is **unreachable**: the fused kernel runs on any prefill.

This directly contradicts what we have already measured on this hardware: the fused kernel
gives 11.55 TFLOPS against 23.2 in hipBLASLt, and that is precisely why in our W4A16 from
256 tokens the weight is unpacked into a buffer. The IQ types, which are not in `MMQ_QUANT_TYPES`,
will instead take the favorable path, and the outcome is the reverse.

The application has no caching of the unpacked weight at all: the buffer is created
by `new_zeros` on every call and destroyed immediately.

### Conclusion

There are no technical obstacles: flexible quantization is supported by design,
the Qwen3.5 architecture has its own adapter, the split between the cards arithmetically
passes, half precision is allowed. It is necessary to fix `-DUSE_ROCM` in
`setup.py`. The speed cost comes from the fusion that falls apart (qkv everywhere),
the more expensive unpacking of the K/IQ types and, above all, from the fused kernel on
prefill. Not checked by running.

## GGUF/UD in vLLM: stages 1-2 completed (26.08)

The plan is `docs/plan-gguf-ud.md`.

### Stage 1: build

No edits were needed at all (see the correction of the false statement above):

```bash
cd ~/vllm-gguf-plugin-src
PYTORCH_ROCM_ARCH=gfx1030 MAX_JOBS=16 \
    ~/vllm-env/bin/pip install -e . --no-build-isolation
```

All five kernels are registered and available:
`ggml_dequantize`, `ggml_mul_mat_vec_a8`, `ggml_mul_mat_a8`,
`ggml_moe_a8`, `ggml_moe_a8_vec`. `ops._cuda_kernel_available()` returns
`True`, that is, the C++/HIP path is running, not the fallback Triton.

⚠️ `dir(torch.ops._C_gguf)` shows only TWO operations out of five - the namespace in
torch is filled lazily. The check must be done with `getattr`, otherwise it seems that
half of the kernels are missing.

### Stage 2: small model, mixed types

`Qwen3-0.6B` was converted to GGUF `Q4_K_M` - mixed by itself
(169 Q4_K tensors, 29 Q6_K, 113 F32). One card, `float16`, greedy
generation of 24 tokens, a request without a template.

Output of vLLM:

```
' Paris. The capital of the United States is Washington, D.C. The capital
 of the United Kingdom is London. The'
```

Output of `llama-zond` on the same file (CPU, greedy, the same request):
**the same line, word for word.**

This is the main check of the stage: the mixed unpacking path Q4_K + Q6_K on gfx1030
gives numerically the same result as the reference engine. Errors in the unpacking kernels
have been ruled out.

⚠️ `llama-cli` is NOT suitable for such a check: even with `-no-cnv` it
inserts the chat template and starts with reasoning. Comparison is possible only
with a raw request - `llama-zond`.

⚠️ A trap I fell into again: a background shell task dies together with
the call that hit the time limit. It must be run with `setsid nohup`, as well as
the `agy` subagents (see the memory entry `agy-detach-from-session`).

### Stage 3: our model on two cards - works

`Qwen3.8-27B-UD-Q4_K_XL.gguf`, TP=2, `float16`, without graphs.

* loading **1104.5 s** (18.4 min) - limited by reading 17.5 GB from an HDD;
* the weights took **8.97 GiB per card** (the estimate gave 8.45; the difference is overhead
  outside torch);
* KV cache - 3.24 GiB, that is, **65 054 tokens** at a window of 8192.

⚠️ The first launch failed not because of the application, but because of my script: at TP=2 vLLM
spawns workers via `spawn`, and without the guard `if __name__ == "__main__"`
the child process re-executes the whole module and creates a second engine. The error looks like
`Engine core initialization failed`, that is, it points in the wrong direction.

**Greedy generation, and here is the first meaningful sign.**

| source | "The capital of Ukraine is a city" |
|---|---|
| bf16 reference (CPU, full precision) | `, which never sleeps. Here there is always somewhere to go, what to look` |
| UD-Q4_K_XL in vLLM | `, which never sleeps. Here there is always somewhere to go, something to see, somewhere to eat` |

So the mixed quantization reproduces the full-precision reference on this segment
word for word.

On the request "Poltava is a city that", where AWQ gave glitches
("Poltava is a historic city in Ukrainiralnii Ukraine"), UD gives clean text:
"has many historical landmarks, among which a special place is held by
the Poltava Local History Museum".

⚠️ These are TWO requests under greedy generation, not a measurement. Significance cannot be
derived from them - it will be at stage 6 (`artifacts.py`, non-canonicity,
permutation test). Recorded as a reason to bring the matter to an end, not as
a result.

### Stage 4: baseline speed measurement (without graphs)

Server `vllm.entrypoints.openai.api_server`, UD-Q4_K_XL, TP=2, `float16`,
window 32768, `--enforce-eager`, KV cache 100 352 tokens.

| prompt | prefill, tokens/s | decode, tokens/s |
|---|---|---|
| 512 | 360.1 | 6.69 |
| 4096 | 386.3 | 6.65 |
| 8192 | 380.8 | 4.90 |
| 20000 | 313.2 | 2.37 |

**Prefill** - 360-386 tokens/s.

⚠️ Here I recorded a false conclusion: "at the level of the production build". The comparison
was made with numbers taken on a DIFFERENT test machine. When AWQ was re-measured on the same
test machine the same day (see below), it turned out that prefill drops by 15-27%.
The correct statement: the twice-as-bad result that I predicted because of the fused MMQ kernel
did not happen, but the drop is there.

**Decode - 6.7 against 34.5 for the production build, and it drops to 2.37 at 20 thousand.**
(AWQ drops only from 34.50 to 31.58 between 572 and 8785).

⚠️ The comparison is UNFAIR: the production numbers were measured with graph capture, while this
server was started with `--enforce-eager`. With 64 layers wrapped in GDN this is ~1650
small kernel launches per step.

⚠️ I first said that decode is "flat", having looked only at the first two rows
of the table. On the full table it drops almost threefold. Do not draw conclusions
from half of a measurement.

The test script `~/vllm-bench/measure-gguf.py`. Two things were deliberately done in it:
* every request has a UNIQUE beginning, otherwise the vLLM prefix cache would return
  a ready result and prefill would come out falsely fast;
* warm-up runs on a separate short request, so as not to place in the cache anything
  shared with what we measure;
* the number of tokens is taken from the server's `usage`, not from counting the pieces
  of the stream - on this point the test machine has already lied once.

### Graph capture WORKS (26.08) - question closed

In the list of "what is open", graph capture hung unconfirmed: earlier
there were five failed attempts (three times a memory shortage in `profile_cudagraph_memory`,
once `hipErrorIllegalAddress` while loading the weights).

On UD-GGUF it succeeded on the first try:

```
Capturing CUDA graphs (mixed prefill-decode, PIECEWISE): 5/5
Capturing CUDA graphs (decode, FULL): 4/4
Graph capturing finished in 4 secs, took 1.05 GiB
```

Conditions: TP=2, `float16`, window 32768, `--max-num-seqs 8`,
`--gpu-memory-utilization 0.90`. Because of this the KV cache fell from 100 352 to
54 613 tokens - 1.05 GiB went to graphs.

The output under graphs was checked separately (there was a precedent with garbage under graphs
with MTP): the text is clean and matches the bf16 reference at the beginning -
", which never sleeps. Here there is always somewhere to go, something to look at…".

The probable cause of the former failures is precisely the memory shortage: the AWQ weights left
less free space, while here only 1.05 GiB was needed and the limit was lowered
to 0.90.

### Measurement with graphs and where the decode actually went

| prompt | prefill, tokens/s | decode with graphs | decode without graphs |
|---|---|---|---|
| 512 | 369.8 | **21.44** | 6.69 |
| 4096 | 396.2 | 8.90 | 6.65 |
| 8192 | 389.8 | 5.35 | 4.90 |
| 20000 | 322.3 | 2.49 | 2.37 |

Graphs give three times more in a short context and **almost nothing** on
a long one (2.49 against 2.37). So at 20 thousand the bottleneck is no longer in kernel launches
but in the attention itself.

The cause is visible in the server log:

```
kv_cache_dtype=auto
Found incompatible backend(s) [TURBOQUANT] with AttentionType.DECODER.
Overriding with ROCM_ATTN out of potential backends: ['ROCM_ATTN', 'TRITON_ATTN']
```

So with `auto` the cache is sixteen-bit, our `TURBOQUANT` path is rejected,
and the fallback `ROCM_ATTN` runs - without our speed-ups (softmax segments,
a single pipeline stage). The production service runs on `int8_per_token_head`.

⚠️ This is the same error we already fell into once when comparing engines:
comparing configurations that differ in more than one thing. While
the cache differs, the difference in decode belongs not to the weights but to the attention path. The next
run is with an eight-bit cache.

### The decode collapse was NOT in the weights, but in the attention path

With an eight-bit cache (`--kv-cache-dtype int8_per_token_head`) vLLM takes
`TRITON_ATTN` - the same path for which our speed-ups were written.
The decode curve flattened out immediately:

| prompt | fp16 cache (ROCM_ATTN) | int8 cache (TRITON_ATTN) |
|---|---|---|
| 512 | 21.44 | **26.68** |
| 4096 | 8.90 | **25.72** |
| 8192 | 5.35 | **23.87** |
| 20000 | 2.49 | **23.33** |

Prefill did not change at the same time (368 / 401 / 386 / 326 tokens/s).

So the "two troubles" came down to one, and that one turned out to be a SETTING, not a
property of the weights. This is already the third time in this work that a suspicion of computation
turns out to be a suspicion of configuration: first sampling instead of the engine, then
`min_p` and the order of samplers in llama.cpp, now the attention path.

**The honest cost of UD** (both configurations with graphs and the eight-bit cache):

| | AWQ (production) | UD-Q4_K_XL |
|---|---|---|
| decode, short context | 34.50 | 26.68 |
| decode, ~8 thousand | 31.58 | 23.87 |

So roughly a quarter slower. The components are visible from the breakdown: the disintegrated
fusion `qkv` in all 17 full-attention layers, more expensive unpacking of Q5_K/Q6_K and
the IQ family, a larger weight volume (16.89 against ~15 GiB in memory).

⚠️ The AWQ numbers were taken from earlier measurements by another test machine. For the final
conclusion they should be re-measured with `~/vllm-bench/measure-gguf.py` on the same
configuration.

### Stage 6: UD quality - numbers exist, but the comparison is not yet honest

`artifacts.py --tag ud-vllm --runs 36` on the server with the eight-bit cache and
graphs. Suitable Ukrainian runs - 25.

The measure is non-canonicity (median), significance is a permutation test on the
difference of medians, 20 000 permutations (`~/vllm-bench/significance.py`).

| comparison with `ud-vllm` (median **1.40**) | median | p |
|---|---|---|
| `base-fp16` | 2.92 | **0.0415** - UD better |
| `weights-awq-g64` | 2.33 | 0.28 |
| `weights-rtn-g128` | 2.14 | 0.36 |
| `vllm-identical` | 0.78 | 0.59 |
| `gguf-equal` | 0.00 | **0.0121** - UD WORSE |

**The `gguf-equal` row must be set aside.** This is a measurement on **llama.cpp**,
not on vLLM (journal, the section on identical weights: "llama.cpp / other GGUF").
So there the engine, the weights and - most importantly - the sampler all differ. In that
same table next to it stand `greedy (t=0)` also with 0.0 and
`ceiling 0.3` with 0.6. So zero non-canonicity is the signature NOT of quality weights, but of
a muted sampling: both the greedy selection and the temperature ceiling, and the default for
llama.cpp `min_p=0,05` suppress precisely the rare tokens, of which non-canonicity and
is made up. This row cannot be compared with.

⚠️ **We also do NOT draw conclusions from the remaining rows yet.** These measurements were taken on different
days, with different server configurations and, possibly, with different
sampling settings. This is exactly where we have already been caught three times in a row (sampling instead of
the engine; `min_p` and the order of samplers in llama.cpp; the attention path instead of the weights).
The row "plain Q4_0 is better than mixed UD" is too interesting to accept it
without an honest A/B.

Therefore the next step is to re-measure the production AWQ **with the same test machine, on the same
day, with the same server configuration** (int8 cache, graphs, window 32768,
`--max-num-seqs 8`), changing ONLY the weights file.

### Honest A/B of speed: the same configuration, different only in the weights

Both servers: TP=2, `float16`, window 32768, `--max-num-seqs 8`,
`--kv-cache-dtype int8_per_token_head`, `--gpu-memory-utilization 0.90`,
graphs enabled. One test machine - `~/vllm-bench/measure-gguf.py`, the same day.

| prompt | prefill AWQ | prefill UD | difference | decode AWQ | decode UD | difference |
|---|---|---|---|---|---|---|
| 512 | 506.5 | 368.2 | −27% | 34.13 | 26.68 | −22% |
| 4096 | 520.2 | 401.3 | −23% | 32.69 | 25.72 | −21% |
| 8192 | 471.1 | 385.5 | −18% | 31.77 | 23.87 | −25% |
| 20000 | 383.4 | 325.7 | −15% | 28.97 | 23.33 | −20% |

KV cache: AWQ 125 220 tokens, UD 93 622 (the UD weights are larger).

**The test machine checked itself:** AWQ gave 34.13 tokens/s on a short context,
while the journal of earlier measurements records 33.8-34.50. The match means that
the new test machine measures the same as the old one.

**The cost of UD - levels of 15-27% on prefill and 20-25% on decode.** Constant over the whole
range, that is, this is neither a threshold nor a collapse, but a uniform surcharge. The components
are known from the breakdown: the disintegrated fusion `qkv` (three multiplications instead of one in all
17 full-attention layers), more expensive unpacking of Q5_K/Q6_K and the IQ family,
a larger weight volume.

### ⚠️ The median non-canonicity is UNSTABLE at ~20 runs (26.08)

The same server, the same AWQ weights, the same test machine, the same day.
ONLY the number of runs changed:

| experiment | suitable Ukrainian runs | median | share > 5% |
|---|---|---|---|
| `awq-honest` | 22 | **2.90** | 23% |
| `awq-long` | 57 | **1.42** | 9% |

The median fell by half from the mere increase of the sample. This is not the effect of
settings, nor a different model - this is noise.

**Consequence for the earlier conclusions.** An hour earlier I showed a table where
UD (1.40) looked twice as good as AWQ (2.90), p=0.111. With an honest sample
AWQ gives 1.42, that is, **there is no difference at all**:

```
ud-vllm:    n=25 median=1.40
awq-long: n=57 median=1.42
difference = +0.02,  p = 1.0000
```

**Broader consequence.** A large part of the tables in this journal was taken on 10-25
suitable runs: `weights-awq-g64` (10), `weights-rtn-g128` (11),
`base-fp16` (23), `vllm-identical` (19), `llamacpp-identical` (22),
`gguf-equal` (22). All numbers with such samples must be considered
APPROXIMATE. In particular, the conclusion "the difference between the AWQ-g128 and RTN-g32 weights
is significant, p=0.0005" should be re-measured.

**Rule for the future: at least 100 runs of the test machine** (yields ~55-60
suitable Ukrainian runs). 36 runs, which until now were considered the norm,
yield ~22 suitable ones - and that is not enough.

⚠️ This is the fourth time in this work that I nearly took a measurement artifact
for a property of the system. The previous three: sampling instead of the engine;
`min_p` and the order of samplers in llama.cpp; the attention path instead of the weights. Now -
the sample size.

### Stage 6, final: mixed UD quantization does NOT add quality

Both samples of 100 test-machine runs each, the same server configuration
(TP=2, `float16`, window 32768, `--max-num-seqs 8`, int8 cache, graphs),
with ONLY the weights file changed.

| weights | suitable Ukrainian runs | median non-canonicity | share > 5% |
|---|---|---|---|
| AWQ (production, int4 g128 with calibration) | 57 | **1.42** | 9% |
| UD-Q4_K_XL (mixed, 9 types) | 64 | **1.94** | 11% |

```
difference of medians (awq minus ud) = -0.52
p = 0.2541  (20 000 permutations)
NOT significant at the 0.05 level
```

Glitch counter (unreliable, but it is interesting that the direction is the same):
AWQ 30 of 100, UD 43 of 100.

**Conclusion.** The hypothesis for which everything was done - that the mixed scheme, where
the sensitive tensors remain at five-to-six bits, will remove the artifacts of Ukrainian -
**was not confirmed**. There is no difference; the point estimate is even slightly in favour of
the production AWQ.

Together with the speed measurements this gives an unambiguous answer: **UD costs 20-25%
of throughput and gives nothing measurable in return.** There is no basis for making it
the production model.

This agrees with what we already knew: the cause of the artifacts is precisely four
bits, and no recipe for DISTRIBUTING the bits cures it. Now the list of
failed recipes (group, NF4, calibration) is joined by mixed bit-width as well.

**What has been gained at the same time and remains useful:**
* vLLM now can read GGUF of any mixed quantization on gfx1030 -
  a fourth weight format for comparisons in the same engine has appeared;
* graph capture is confirmed to work;
* it was found that with `kv_cache_dtype=auto` vLLM silently takes the fallback attention path,
  losing tenfold on a long context;
* it has been established that the quality test machine needs 100 runs, not 36.

*(Section removed: the author's local client setup, not related to the engine.)*

## 28.08 - llama.cpp returned to its own default settings

The router no longer imposes on llama.cpp the temperature ceiling of 0.3 and `top_p`
0.9 and the vLLM sampler order. Now it gets exactly what `/props` shows
of this same server: `temperature 1,0`, `top_k 20`, `top_p 0,95`, `min_p 0,05` and
the native order `penalties -> dry -> top_n_sigma -> top_k -> typ_p -> top_p -> min_p
-> xtc -> temperature`, where the temperature is LAST.

The alignment remained only in the direction requested on 27.08: `min_p = 0,05`
moved from llama.cpp to vLLM.

⚠️ **A consequence to remember.** The temperature ceiling is the same
means that, per the measurements, suppressed the artifacts of Ukrainian. On llama.cpp it is no longer
present, so the artifacts may return there. And the engines are now **not comparable**:
vLLM runs at 0.3, llama.cpp at 1.0. Before the next quality measurement the ceiling
must be restored for both; for this, in `the local router` there is a switch `STELIA_DLIA_LLAMACPP`
(currently `False`) - one word instead of searching the code.

The neutral values `repeat_penalty 1,0`, `typ_p 1,0`, `top_n_sigma -1`,
`xtc 0`, `dry 0` remained: they coincide with the llama.cpp defaults (checked against
`/props`), that is, they change nothing, but only do not let the client switch this on
unnoticed. The order is also set EXPLICITLY, not by silent omission, so that an update
of llama.cpp would not change it unnoticed.

Checked end to end: the router prints `t=1.0 top_p=0.95 top_k=20
min_p=0.05`, the model responds.

## 28.08 - "RTN-g32sym does not load in llama.cpp": the card was occupied

Symptom: the model is in the Open WebUI list, but a request to it gives nothing. In the
log of `llama-server`:

```
E ggml_backend_cuda_buffer_type_alloc_buffer: allocating 7966.18 MiB
      on device 0: cudaMalloc failed: out of memory
E llama_model_load: error loading model: unable to allocate ROCm0 buffer
```

At that moment **the previous llama-server with UD-Q4_K_XL was alive** and held 12.3 GiB
on card 0 and 12.8 on card 1. That is, the router started a second model on
the occupied cards. The model itself is not to blame: on the freed cards RTN came up with the same
window of 131072 (12.2 and 13.4 GiB, decode 20.5 tokens/s).

### Why the previous server survived - `pgrep -f` again

```python
subprocess.run(["pkill", "-TERM", "-f", "llama-server -m"], ...)
for _ in range(30):
    p = subprocess.run(["pgrep", "-f", "llama-server -m"], ...)
    if p.returncode != 0:
        break
    time.sleep(1)
```

`pgrep -f` matches the full command line - its own too. The arguments of the
`pgrep` itself become a string "`pgrep -f llama-server -m`", which contains the pattern,
so the check "is anyone else still alive" answered "yes" ALWAYS, even on an empty
machine:

```
$ pgrep -af "llama-server -m"
3810799  ~/.../llama-server -m .../UD-Q4_K_XL.gguf ...
3837047  /bin/bash -c ... eval 'pgrep -af "llama-server -m"' ...   ← itself
```

Because of this the loop never ended early: it used up its 30 s and
moved on **without any confirmation** that the cards had been freed. The signal itself
arrives normally - `kill -TERM` terminated that process within a second. This is already the second
case of the same trap in this project.

*(Section removed: the author's local client setup, not related to the engine.)*

## 28.08 - the temperature ceiling REVOKED: it was the one that caused the degeneration

**The earlier conclusion "the 0.3 ceiling cures the artifacts of Ukrainian" is recognised as false.**
This is not a weakening of the measure, but a correction of the diagnosis.

The user's observation on a difficult request ("a poem on behalf of Hermione
Granger, in Ukrainian, with feelings and character"): with a ceiling of 0.3 the model
fell into a literal loop inside the chain of reasoning -

```
"candles" / "little doors" no. "candles" / "little doors" no. "candles" / "little doors" no. ...
```

and it did this **in both engines and in both quantizations** - in vLLM from the start, and in
llama.cpp - only once the vLLM sampler order had been imposed on it. After the return
of llama.cpp to its own defaults (`t=1,0`, temperature last) the same request
passed **cleanly 3 times out of 3** both for UD-Q4_K_XL and for the ordinary Q4_0. The reasoning
lasts several minutes each time - that is, the model really thinks rather than staying silent.

### Why the earlier measurement did not catch this

It measured **non-canonicity of tokens on short answers**. The ceiling indeed gives
better numbers there - it suppresses the tail of the distribution, so the fragments are not visible. But
the degeneration arises on a LONG reasoning, and there were no such runs in that measurement
at all. The instrument measured not what deteriorates - another case of the rule
"first check the instrument".

### What was changed

* `run-int4-mtp.sh`: `VLLM_ROCM_MAX_TEMPERATURE=${MAXTEMP:-0}` (was `0.3`).
  In the unit generator and in the live `/etc/systemd/system/vllm-qwen.service` the ceiling
  is now recorded EXPLICITLY as `Environment=MAXTEMP=0`, so that its state is visible in
  the unit, not only in the default value inside the script.
* `the local router`: `STELIA_TEMPERATURY = 0.0`, `STELIA_TOP_P = 0.0`.
* Both engines now get the same: `t=1,0  top_k=20  top_p=0,95
  min_p=0,05`.

### Why the different sampler order no longer matters

The whole difference between the engines came down to WHERE the temperature stands: in vLLM it is
first (`sampler.py`), in llama.cpp it is last. At `t=1,0` this step - dividing
logits by one, that is, an identity, and its place in the chain changes
nothing. The order began to matter exactly when we lowered the temperature
with the ceiling.

One small difference remains that cannot be removed: in vLLM `min_p`
is applied BEFORE `top_k`/`top_p` (it is among the argmax-invariant processors),
while in llama.cpp it is applied after. The `min_p` cut itself is relative to the peak and
does not change under permutation; for `top_p` this affects only the second order, because it sums
over a slightly different set.

## 28.08 - Ukrainian in vLLM: the diagnosis carried down to the logits

Complaint: on a difficult request (a poem on behalf of Hermione, `reasoning_effort=xhigh`)
vLLM gives either an endless reasoning without an answer, or character-by-character garbage -
and this happens on ALL four models: AWQ, RTN and both GGUFs. llama.cpp on the same
weights works.

### The main measurement

The same file `UD-Q4_K_XL`, the same parameters (`t=1,0 top_k=20 top_p=0,95
min_p=0,05`), **the same limit of 12 000 tokens**:

| engine | greedy | production ×3 | summary |
|---|---|---|---|
| llama.cpp | clean, stop | clean, stop, stop | **3/3** |
| vLLM | clean, stop | 98.2% / 95.8% / 97.2% breakdown | **0/3** |

The breakdown indicator is the share of lines of exactly one character. The pattern of the breakdown:
the model switches to a mode of "one token per line", the tokens at the same time meaningless
("soloka", "druhdruhy", "straborbalardy"), and the meaning gradually disintegrates.

⚠️ **The llama.cpp control at 12 000 appeared only tenth in the queue.** Before that
all its runs were at 2 500 tokens, that is, the engines were compared under DIFFERENT
conditions. This is a methodological error, and it should have been closed first.

### What was checked in separate runs

| node | how it was checked | result |
|---|---|---|
| temperature ceiling | `/proc/PID/environ` | disabled, does not help |
| conversation template | rendering of both templates | byte-for-byte identical, 118 tokens |
| `min_p` | `t=2,0`, 0 against 0.9 | works flawlessly |
| random draw | 1000 samples in one request | 0.0000 outside the allowed set, TV=0.018 |
| selection pipeline | `top_k=1` at `t=1,0` | clean - the pipeline is sound |
| forward pass | top-1 at 5 context lengths | matches llama.cpp |
| top-20 | 212 admitted tokens | 0.9% foreign, mean rank 6.27 |
| mass and entropy of the tail | 21 contexts | identical to the third decimal place |
| **KV cache** | `KV=auto` (fp16) | **0/3** |
| **CUDA graphs + torch.compile** | `EAGER=1` | **1/3** |
| **attention kernel** | `BACKEND=ROCM_ATTN` | **0/3** |
| weight unpacking kernels | AWQ, RTN and GGUF all fail | different paths, the same failure |

### The cause found: the RESOLUTION OF THE LOGITS

On 21 identical contexts the top-20 sets were collected from both engines and counted,
how many tokens received an **exactly identical** logit within one context:

```
vLLM      33 of 420  (7.9%)
llama.cpp  0 of 420  (0.0%)
```

Examples of glitches in vLLM:

```
logprob = -4.168166   [' d',  ' sm']
logprob = -4.597854   [' os', ' la']
logprob = -2.881869   ['\n',  ' z']     ← precisely the newline token
logprob = -4.624057   [' u',  ' ia']
```

This is the signature of fp16: the quantization step near the working logits is ~1e-3, and tokens closer
than that become indistinguishable. In the top-20 the values are still far apart,
and even there every twelfth one glues together; in the deeper tail, where they are tighter,
the share must be many times larger.

**Why this explains EVERYTHING we saw:**

* greedy generation is clean in all experiments without exception - argmax does not depend
  on the order in the tail;
* top-20, its mass and entropy coincide - the gluing does not change the sums;
* the breakdown depends on length - the more steps, the more chances to draw
  a token from the shuffled tail and not get out of it further;
* neither the cache, nor the graphs, nor the attention kernel help - they all come BEFORE the computation of the logits;
* llama.cpp computes the output projection in fp32 and does not break.

The lever exists: `HEADDT=float32` in `run-vllm-qwen.sh` (`--hf-overrides
head_dtype`). The hypothesis was already put forward on 25.08 and rejected - but the then
indicator was non-canonicity on SHORT answers, that is, an instrument that does not
see what deteriorates.

⚠️ The first attempt of the check did not come up: `CTX=131072` with the fp32 head did not
fit within 1440 s (heavier projection + memory). Repeat with `CTX=32768`.

### The instrument lied FOUR times in one day

1. `pgrep -f` matched its own line (see the section above);
2. the breakdown detector "six short tokens in a row" caught the ordinary Ukrainian
   word splitting;
3. the success criterion "answer longer than 200 characters" counted a run with 771
   lone letter as a success;
4. the text of the router's ERROR ("model did not come up within 1440 s") was counted
   as a clean answer of the model: zero single-character lines, "stopped by itself".

Test machines must fail loudly and verify that they measure the model itself.

## 28.08 - the fp32 head: four false interpretations of one error

The attempt to enable `HEADDT=float32` on the GGUF model did not come up. I named the cause
FOUR times, and three times wrongly:

1. "slow compilation of graphs for the new type" - a guess, not confirmed by anything;
2. "`torch.mm(out_dtype=)` goes through the slow GEMM branch" - refuted by a microbenchmark:
   on the shape 32768×4096 this call gives 3.35 ms against 3.62 ms in fp16, that is, it
   is FASTER;
3. "it fails regularly, ten starts out of ten" - the experiment was set up
   incorrectly: `vllm-off.sh` does NOT stop `llama-server`, and all ten attempts
   started on the cards where it held 24 GB;
4. the real cause, found in the log:

```
ValueError: A head_dtype different from the model dtype is only supported
            for an unquantized lm_head.
```

In this GGUF the head is QUANTIZED, so `head_dtype` is rejected already at
initialization - the multiplication was never reached. The check stands
in `logits_processor.py:111`, BEFORE the fp32 branch.

⚠️ The reconnaissance subagent warned about this in advance ("if in the GGUF the head weights
are quantized, a ValueError will be raised"), and I read it and did not draw the conclusion.

**Consequence for the experiments:** the fp32 head can be checked only on AWQ or RTN,
where `lm_head_quantized=False` and the head method is `UnquantizedEmbeddingMethod`.

### Microbenchmark of the ways of computing the head (N=32768, K=4096, gfx1030)

| way | time | extra memory | share of differences that are multiples of 2^-7 |
|---|---|---|---|
| `mm` fp16 (as now) | 3.62 ms | 0.12 MiB | **100%** |
| `mm(out_dtype=fp32)` | **3.35 ms** | 0.25 MiB | 0% |
| block-wise, band 8192 | 10.16 ms | 128 MiB | 0% |
| weight in fp32 in advance | 3.39 ms | 512 MiB | 0% |

Test machine: `~/vllm-bench/main-fp32.py`. It independently confirmed the diagnosis of the grid
2^-7 and at the same time CANCELLED the plan of the block-wise head: it is the slowest of the three
working ways.

### What remained in the tree

`VLLM_ROCM_HEAD_CHUNK` (default **0** - disabled) and the method
`_apply_head_fp32_chunked` in `logits_processor.py`. It is a fallback path for
the case that the standard `out_dtype` turns out to be faulty on some shape;
the chunking is restricted to ROCm, because on CUDA the standard call is faster.

⚠️ The cost of chunking, if enabled: ~1.2 GB of memory traffic per token against
240 MB in fp16 (read fp16 -> write fp32 -> read fp32).

### The host_all_reduce kernel does NOT need to be taught fp32

According to the author's own measurements of the kernel (header of `csrc/rocm/host_all_reduce.cu`), at
262144 fp16 elements it gives 141.9 µs against ~150 µs in RCCL - the advantage already
gone. 262144 fp16 = 512 KiB; the logits in fp32 are 994 KiB, that is, twice as far into
the zone where RCCL wins. Extending the type would give a path that for the logits is harmful
to enable.

## 28.08 - fp32 head: the hypothesis refuted (partially)

The switch was made, and it separated two failures that I had until now considered one.

### The grid eliminated

The measurement on the same 21 contexts as in the morning:

| | fp16 head | fp32 head | llama.cpp |
|---|---|---|---|
| exact logit matches | 17 of 399 | **0** | 0 |
| smallest differences | 0.0078125 (grid 2^-7) | 8.6e-05; 4.2e-04 | 1.4e-04 |
| share of multiples of 2^-7 | **100.0%** | **2.3%** | 2.5% |

2.3% - the level of random coincidence. The mechanism was not merely described, but switched off.

### But this did not bring back the poem

AWQ, the same weights, four runs per configuration (greedy + three production
of 12000 tokens each):

| run | fp16 head | fp32 head |
|---|---|---|
| greedy | 35722 chars, answers 0, length | 31216 chars, answers 0, length |
| production 1 | **94.6%** single-character | **1.3%** |
| production 2 | 17.8% | 24.5% |
| production 3 | **84.6%** | **22.0%** |
| summary | **0/3** | **0/3** |

### The main conclusion: there are TWO failures, and they are independent

1. **Character-by-character decay of the text** - related to the resolution
   of the logits. The fp32 head noticeably suppresses it (94.6% and 84.6% -> 1.3% and 22.0%).
   ⚠️ Three runs per configuration is an observation, not an established
   fact (see the rule on 100 runs).
2. **Endless reasoning without an answer** - does NOT depend on either the head or
   the random draw: the greedy run on AWQ does not finish in either configuration
   (35722 and 31216 characters). This failure is precisely what ruins the result.

⚠️ **AWQ behaves differently from GGUF.** On GGUF UD-Q4_K_XL the greedy run
finished with a poem after ~2500 tokens; on AWQ it does not finish at all.
So the whole picture "greedy generation is always clean", built today
mainly on GGUF, does not hold on AWQ.

### What was cleared of suspicion in one day (each item - a separate run)

temperature ceiling · conversation template · min_p, top_k, top_p · the random draw itself ·
sampling pipeline · weights in three formats · forward pass · top-20 ·
mass and entropy of the tail · KV cache · CUDA graphs with torch.compile · attention kernel ·
**resolution of the logits**

Two remain: **the recurrent state of the GDN layers** and **tensor parallelism**.
Neither has a ready switch.

### What remained in the tree

`VLLM_ROCM_HEAD_CHUNK` (default 0) and `_apply_head_fp32_chunked`. Not a cure, but
a working switch: `HEADDT=float32` removes the grid of logits and, apparently, suppresses
the character-by-character decay. ⚠️ Available ONLY where `lm_head` is unquantized -
that is, on AWQ and RTN, but not on GGUF.

### 28.08, evening - the breakdown depends on the UNCERTAINTY, not on the length

The task of the day: to check the two nodes that remained unchecked - the recurrent
state of GDN and tensor parallelism - and if not them, to search further for a correct
poem for the test request.

#### The instrument had to be reworked for the second time

The indicator "share of lines of exactly one character" gave an honest ZERO on a run
that ended with the line `*   *   *   *   …` at 6766 characters. The shape of the degeneration
differs each time, so one must measure not the shape but the periodicity: the share of characters that
belong to a cycle repetition of up to 16 characters in length, over 60. The implementation is
`score.py`, function `periodychni`. The criterion now reads:

    clean = periodicity < 5% AND single-character lines < 10%

Because of the single-indicator criterion I declared in the morning that the fp32 head weakens
the decay (94.6% -> 1.3%). Recalculation with both numbers: those runs are indeed clean,
but their answers are 0, 576 and 54 characters - there is no poem. The conclusion is withdrawn.

#### The GDN state: the divergence of the engines is real, the effect is ZERO

llama.cpp keeps the recurrent state in `GGML_TYPE_F32` (`llama-model.cpp:2316`),
vLLM - in the model's type, that is, fp16 (`mamba_utils.py:103`); the cut happens at
each step in `fused_recurrent.py:340`. The lever `--mamba-ssm-cache-dtype`
float32` changes EXACTLY the storage precision: the fused CUDA kernel on gfx1030
is unavailable in any case (it requires bf16 and SM80).

Experiment: 0/3, periodicity 72.6%, 59.5%, 89.0%. Moreover, the runs coincided
with the base CHARACTER FOR CHARACTER (9304/72.7%/6766 in both). That is, the change did not
shift a single token.

The test script `~/vllm-bench/gdn-drift.py` (CPU, real `A_log` from the weights) explained why:
the error of the fp16 state saturates by the thousandth step (1.6e-3 -> 2.1e-3) and no further
grows, because the decay `g≈0,973…0,993` makes the recursion contractive.

#### Tensor parallelism: cleared in three independent ways

1. **Direct check of our own exchange kernel.** The reviewer pointed to
   `host_all_reduce.cu:172`: `const_cast<__half&>(pdata[i])` removes `volatile`,
   so the compiler is entitled to take the value from the cache, and the double buffering
   returns to the same address every other time. The remark on C++ is fair, but
   the test script `hostar-check.py` (two processes, numbers depend on the step number, between
   the exchanges the L2 is deliberately flushed) gave **0 false exchanges out of 1800** at
   sizes 5120, 40960 and 248320 elements. The memory registered through
   `hipHostRegister(..., Mapped)` is uncached for the card.
2. **End to end without the kernel.** `VLLM_ROCM_HOST_ALL_REDUCE=0`, everything through RCCL:
   0/3 (47.1%, 10.5%, 49.8%).
3. The hypothesis about the shard boundary was already cleared on 25.08.

#### The random draw is also clean

The vLLM sampler allocates the noise `q` over the WHOLE vocabulary (248320), and after `top_k=20`
there are exactly 20 non-zero probabilities. Had the draw given exactly zero at a cut
position, `0/0 = NaN` would result, and `argmax` in PyTorch prefers NaN - that is,
a token rejected by all the filters would be emitted. The mechanism was reproduced on the CPU.
But on ROCm it is absent: **5·10¹¹ noise values - not one zero, infinity or
NaN; 2·10⁶ samples - not one outside the allowed set**.

#### What the analysis of the texts themselves showed

The test script `~/vllm-bench/collapse-onset.py` analysed 23 saved runs. All 14
degenerate ones break down **suddenly**, and in each the breakdown sets in where the model
switches to Ukrainian:

    BEFORE:    *Draft (Mental):* I saw X from the train. My world was     gone.
    AFTER: "Uskripnu     nyi na\n kh\n vol\n l\n i..."

    BEFORE:    *Keywords:* Lit (brew), charivvnist (charms), rukyylky (mistakes),
    AFTER: ight.\night.\night (maybe too repetitive),

The English reasoning before that is flawless for thousands of characters.

#### Precision table: llama.cpp computes the graph in F32, vLLM in FP16

| operation | llama.cpp | vLLM |
|---|---|---|
| residual stream | **F32** (`llama-graph.cpp:2297`) | **FP16** (`qwen3_next.py:485`) |
| residual addition | F32 (`ggml_add`) | FP16, 10-bit mantissa |
| RMSNorm | F32 (`double` on CPU) | FP16 input/output |
| RoPE | F32 | FP16 input/output |
| GDN | F32 throughout | FP16 inputs and output |
| lm_head and logits | F32 | FP16 |

The harm here is not in the mantissa as such, but in the dynamic range: the residual grows
deeper into the network, the contribution of an individual layer remains small, and adding a small value to
a large one in half precision loses part of the contribution.

#### The measurement that gave the diagnosis

`dist-vs-length.py`: both engines get IDENTICAL token IDs
(17108 tokens of Ukrainian text), top-20 at eight depths.

| L | top-1 | TV(top-20) | max\|Δlogp\| | entropy vLLM |
|---|---|---|---|---|
| 1000 | yes | 0.0002 | 0.46 | 0.011 |
| 8000 | yes | 0.0002 | 0.30 | 0.021 |
| 6000 | yes | **0.0761** | 0.63 | **1.80** |
| 10000 | yes | **0.0580** | 0.31 | **2.32** |

**The divergence does not grow with depth - it grows with ENTROPY.** Top-1
coincides at all eight depths, so greedy generation is always clean.
A maximal difference of the log-probability of 0.3-0.6 nats means that the probability
of an individual token in the tail differs from llama.cpp by a factor of one and a half to two; the grid
of fp16 (step 0.0078) is forty times finer, so the noise comes from the hidden
state, not from the head.

This explains everything known without new assumptions: Ukrainian consists of high-entropy
positions, English is confident; long generation is more dangerous only because it
contains more uncertain positions.

### 29.08, night - the numerical hypothesis closed; the instrument measured the working part

#### The teacher-forcing measurement: under identical context the engines are the same

The strongest question of all that I asked in a day. We take a READY clean poem,
composed by llama.cpp, and at each position we ask both engines what probability
they give to the token that is REALLY there (`teacher-forcing.py`):

```
positions compared: 119 of 120
the correct token DROPPED out of the top-20: vLLM 1, llama.cpp 1
mean difference of the log-probability of the correct token (vLLM − llama): -0.0056 nats
```

Zero. Not "few" - zero. So there is no systematic underestimation of Ukrainian
tokens in vLLM, and all the numerical hypotheses of the day (fp16 grid, precision
of activations, residual stream, GDN state) are closed together.

A probe of the breakpoints themselves gave the same: the whole order of the top-set coincides,
differences 0.01-0.2 nats. Moreover, the line break after "Pal" has −1.84 in vLLM and
−1.80 in llama.cpp, that is, this is a LEGITIMATE candidate of the model itself (16%), not
a distortion of the engine.

#### The conversation template is also ruled out

The sources differ (AWQ and GGUF), and the templates themselves do differ - the GGUF version
is newer, merges system messages and has the mapping `high -> xhigh`. But
the ready request text for our call comes out BYTE FOR BYTE identical:
399 characters, the match is verbatim.

#### Where I looked in the wrong place

**All measurements of the distributions were on the PREFILL.** Each request built the KV cache in one
pass. In production use the cache for thousands of tokens is written STEP BY STEP, and 48 of the 64 layers of this
model have a recurrent state, which under prefill is computed by the block kernel, and under
decode - by the step kernel.

The journal of 26.08 already contains this number: the logits of the reference in one pass and step by step
diverge by 0.017 on average and 0.219 at most, whereas in llama.cpp the same
check gives EXACTLY 0.0, because it computes in fp32 with an unchanged order
of reduction.

That is, the instrument measured the part of the system that is working. The test machine
`prefill-vs-decode.py` measures the distributions themselves (not only argmax, as
`prefill-decode.py` of 25.08 - argmax here is stable, therefore greedy generation and
clean).

⚠️ The prefix cache in this measurement MUST be disabled, otherwise the prefill
will reuse blocks written by decode, and there will be no difference by construction.

#### Ruled out this night

* llama.cpp confirmed by the honest indicator: **3/3** (letter density 69-76%,
  median line length 18-35, zero periodicity);
* vLLM over the same time: **0/15** on five configurations;
* HIP graphs and the prefix cache together (`--enforce-eager --no-enable-prefix-caching`):
  the first run 91.9% periodicity, that is, not them.

#### The instrument was corrected five times in a day

The shape of the breakdown differs each time, and each time the previous indicator gave a false "success":
single-character lines -> periodicity -> share of Cyrillic -> letter density.
Twice the periodicity detector itself was false: the period limit of 16 let through a cycle
of 20 characters, and at a large period a single random coincidence of characters marked
the whole segment as periodic, because of which a CLEAN poem showed 100%.

The final criterion (`score.py`, function `chy_dobre`) and the main rule:
after each correction of the instrument, run it on texts with a PREVIOUSLY KNOWN
answer - clean greedy ones against degenerate production ones.

### 29.08, toward morning - float32 throughout does not save it; the suspicion of the decode path was cleared by our own control

#### vLLM was taught to work in float32 on this hardware

Earlier it could not at all. Two corrections were needed, both under the flag
`VLLM_ROCM_ALLOW_FP32_GDN=1`:

* `flash_linear_attention/ops/chunk.py` - the prohibition `assert q.dtype !=
  torch.float32` was made conditional;
* `flash_linear_attention/ops/utils.py` - **one pipeline stage instead of two**.
  In float32 the tiles double, and the two-stage pipeline requires 73728 bytes
  of shared memory against 65536 on RDNA2; the GDN kernel crashed on the very first request.
  One stage is better here anyway (journal: 12.1 ms against 20.2 on prefill).

Plus `--max-num-batched-tokens 4096`, window 16384 (at 32768 the KV cache requests
2.08 GiB against 1.08 available) and `KV=auto`.

The cost turned out to be small: the greedy run **147 s against 117** in half precision.

#### Result: 0 of 3

The greedy run is clean (a poem of 2223 characters, letter density 75%). The production ones -
88.3%, 63.7% and 79.3% breakdown. That is, **full precision does not save it**, and the numerical
hypothesis in all its forms is closed.

#### The divergence of prefill from decode: the finding is withdrawn

The measurement showed that the same context, computed block-wise and step by step, gives
different distributions: on Ukrainian text TV 0.0142 in the median, that is, at EVERY
position. In float32 - 0.0136, that is, it does not depend on precision.

But the control on llama.cpp gave **0.0094** - the same divergence of the same
order. So this is a property of both engines, not a defect of vLLM, and it does not explain
the difference between them.

⚠️ I erroneously referred here to the journal entry "llama.cpp gives exactly 0.0" of 26.08.
That number referred to a DIFFERENT check - forced teacher-forcing on the CPU in fp32,
without a server and without a quantized cache. The transfer to another condition was careless.

#### What remains true about the method

Any measurement of the distribution on a finished text measures ONLY the prefill. That is precisely why
the teacher-forcing measurement showed zero difference between the engines - it structurally does not see
the decode path. This is a limit of the instrument, not a proof.

#### State at the end of the night

* llama.cpp: **3/3** by the honest indicator;
* vLLM: **0/15** on six configurations (base, fp32 GDN state, without our own
  all-reduce, fp32 residual, fp32 residual+head, without graphs and prefix cache,
  full float32);
* the cause is NOT found; twenty-one nodes ruled out, each by its own measurement.

The working recommendation is unchanged: for creative work in Ukrainian on `xhigh` -
the llama.cpp backends.

### 29.08, morning - the CAUSE FOUND: the decode path in the GDN layers

#### The chain of reasoning that led to this

All earlier measurements of the distributions were made with REQUESTS, that is, **prefill**, and
coincided with llama.cpp to the thousandths of a nat. Generation, however, goes through **decode**. For twenty
hours the instrument looked at the working half of the system.

#### Quick reproduction: 30 seconds instead of 15 minutes

Neither a long reasoning nor 12 thousand tokens are needed. It is enough to ask
to continue an already begun Ukrainian poem:

```
<|im_start|>user\n…<|im_end|>\n<|im_start|>assistant\n
<think></think>\n\n**My first year at Hogwarts**\n\nI came to the castle\n
```

At `t=1,0` vLLM produces "v sershyi razosin', SerSeredertse b'iet'sia shvydalibno", then
it disintegrates into letters. llama.cpp on the same weights file writes a normal poem.

The battery of 21 conditions (`scratchpad/battery.py`): **llama.cpp 21/21 clean**; vLLM
is clean only in English (3/3) and partially at `t=0,3` (2/3).

#### The setup has been checked: the matter is not in the seeds

⚠️ The engine has `seed=0`, so after each restart the sequence of the random draw
starts identically - and all the earlier "15 runs" were in fact THREE
trajectories, repeated five times. A run with EIGHT explicit seeds:
**0/8**. The difference is real.

#### The measurement that found the cause

`scratchpad/rank-decode-vs-prefill.py`: for each emitted token - its rank in the
distribution of DECODE against its rank in the distribution of the same context, computed by
PREFILL.

| step | token | rank in decode | logp in decode | rank in prefill |
|---|---|---|---|---|
| 2 | `shyi` | 1 | −1.027 | outside 20 |
| 13 | `tse` | 1 | −0.361 | outside 20 |
| 58 | `pro` | 1 | **−0.015** | outside 20 |

**17 positions of 160 (10.6%)** - the token was in the decode top-twenty and drops out of
the prefill top-twenty, and these are exactly the positions where the text breaks. The token `pro` has in
decode a probability of 98.5% and at the same time is not in the prefill top-twenty.

**llama.cpp agrees with the PREFILL** (transplantation of the damaged trajectory:
−0.004 nats over 142 positions). So the faulty part is precisely the decode path of vLLM.

#### Localization: GDN layers

The same check on a DENSE model without recurrent layers (Qwen3-0.6B, the same
engine, the same decode path, the same attention):

```
mean rank in decode 2.44, in prefill 2.44
positions where the token dropped out of the prefill: none
```

Against 1.68 / 2.32 and 17 drop-outs on the model with GDN. **The divergence belongs to the
Gated DeltaNet layers.**

#### What this explains without any new assumption

* why the 23 earlier nodes turned out innocent - they were checked by prefill;
* why greedy generation is always clean - argmax is usually the same, the harm is in the
  COMPOSITION of the top-twenty;
* why precisely Ukrainian suffers - it consists of rare subwords, where the tail decides,
  while the English distribution is sharp;
* why neither the fp32 head, nor the fp32 residual, nor the full float32 helped -
  the divergence is algorithmic, not numerical;
* why switching the recursion kernel did not help - it is not the only difference
  of the paths (there is also the convolution: `causal_conv1d_fn` against `causal_conv1d_update`).

#### What remains to be done

To find in the code in what exactly the block-wise and step-wise paths compute differently - the convolution
or the recursion. This is already reading the code, not measuring.

### 29.08, morning - recursion ruled out, suspicion of the convolution or of the state cache itself

#### Correction: decode with the same kernels as prefill

Added `VLLM_ROCM_GDN_DECODE_VIA_CHUNK=1` (default disabled). Under it, decode in the
GDN layers goes through the block kernel: each token is treated as a prefill of length one
(`fused_post_conv_prep` + `chunk_gated_delta_rule`).

⚠️ Three technical obstacles along the way, all mine:
1. **Early exit in the dispatcher.** The batched decode path
   (`qwen_gdn_linear_attn.py:1272`) returns control BEFORE the new branch - the correction
   silently did not act. It is bypassed with the same flag.
2. `a_non_spec`/`b_non_spec` do NOT EXIST in the decode branch - they are created only by the branch
   of prefill; `a` and `b` are needed directly.
3. `chunk_indices=None` forces the kernel to compute the indices on the CPU, and this
   is forbidden during HIP graph capture ("Cannot copy between CPU and CUDA
   tensors during CUDA graph capture"). `--enforce-eager` is required.

#### Result: replacing the RECURSION does not cure it

The correction works - the greedy run shifted (8005/1532 characters against 11145/1157 in the base
without graphs), the batteries differ in most lines. But the breakdown remained:
19.5% and 91.2% single-character on the first two seeds.

**So the step-wise recursion kernel is not the cause.**

#### What this leaves

Generation ONLY BY PREFILL is clean, replacing the recursion is not. Differences between these two
experiments remain two:

* **the convolution** - under decode `causal_conv1d_update` instead of `causal_conv1d_fn`
  (the correction was added, under test);
* **the very fact of carrying the state** - generation by prefill alone has no
  cached state at all, it recomputes the whole sequence each time. That is, it
  checks not "which kernel", but "cached state against recomputed".

The second is another class of error (indexing of cache slots, writing and reading between
steps), and it too would explain all the observations.

⚠️ Both reconnaissance subagents, having analysed the code, state: there are no algebraic divergences in the
formulas (softplus with β=1 and threshold 20, factor `k_dim^-0.5`,
L2 normalization with ε=1e-6, `beta=sigmoid(b)`, the order of the convolution window and shift -
everything matches). So the error is not in the formula, but in the implementation.

#### The convolution was also ruled out - in a way worth attention

The correction was supplemented: under decode the CONVOLUTION also goes through the block kernel
(`causal_conv1d_fn` instead of `causal_conv1d_update`, each token as a prefill
of length one).

Result: the greedy run gave **8005/1532 characters - exactly the same**, as with
the correction of the recursion alone, and the battery repeated line by line (818/19.5%,
558/91.2%, 118/clean…).

By the rule "check a flag for its effect", a character-for-character match means that
the computation did NOT CHANGE. The interpretation here is not alarming but useful: for one
token `causal_conv1d_fn` with an existing initial state computes **identically** to
`causal_conv1d_update`. That is, the convolution is sound, and this agrees with the conclusion
of the reconnaissance subagent (the order of the window and the shift in both kernels are identical).

#### What remained after removing both kernels

Neither the recursion nor the convolution is the cause. So the matter lies in the very **carrying of
the state between steps**: the storage type, the indexing of slots, writing and reading of the cache.

⚠️ And here my own conclusion of 28.08 is called into question. The experiment
`--mamba-ssm-cache-dtype float32` then gave an output that coincided with the base CHARACTER FOR
CHARACTER, and this was recorded as "effect zero, the GDN state is not to blame". But today
the rule has been derived: a character-for-character match means a NON-WORKING FLAG, not a
zero effect. The most probable cause of the non-action is HIP graph capture: the size
of the state cache is included in the graph.

The re-check is set up: the same flag, but **without graphs** and with a greedy
run as the control of the action.

### 29.08, 11:43 - THE POEM OBTAINED from vLLM

By a workaround (`scratchpad/prefill-only-test.py`): generation one token at a time
per request, each time submitting the whole context. Thus the step-wise GDN kernel is not
involved at all - the state each time is computed by the block kernel, the same as under prefill.
The request - EXACTLY the test one, verbatim, with the system line about `xhigh`; the reasoning
is skipped with an empty `<think></think>` (it is English and does not break under decode, and
at 1.4 tokens/s it would cost hours).

```
City of refuge, fire and hearths,
Steps that lead into the unknown,
...
My dreams are not about glory,
But about justice, about light,
So that the word is stronger than the sword,
And the mind - the finest magical art.
```

Numbers: **periodicity 0.0%, single-character 0.0%, Cyrillic 100%, median
line length 30, letter density 76% - CLEAN by all six components**.
420 tokens in 443 s.

#### Re-check of the GDN state type: the flag does NOT ACT

`--mamba-ssm-cache-dtype float32` without graphs: the greedy run gave **11145/1157 -
exactly the base numbers**, the battery repeated the base. The attention block size is 1552 tokens and
with the flag and without it, although the fp32 state would have to double the mamba page.

⚠️ So the conclusion of 28.08 "the GDN state is not to blame" is WITHDRAWN. The correct
formulation: **the hypothesis is not tested** - both experiments were non-acting.

#### Summary of the localization

| node | status |
|---|---|
| GDN layers | **guilty** (on a dense model without them the divergence disappears) |
| decode path | **faulty** (10.6% of tokens drop out of the prefill top-twenty; llama.cpp agrees with prefill) |
| recursion kernel | ruled out (the replacement works, does not cure) |
| convolution kernel | ruled out (computes identically) |
| precision (fp16/fp32) | ruled out (full float32 does not cure) |
| GDN state type | **NOT TESTED** (the flag does not act) |
| carrying of the state between steps | **remains the main suspect** |

In practice: for creative work in Ukrainian - llama.cpp; for vLLM there is a workaround
(generation by prefill alone, 1.4 tokens/s).

## TP ranks sampled different tokens: the cause of the Ukrainian breakdown (29.08)

A week of search, ~25 hypotheses ruled out - and the cause turned out not to lie in the computation
at all.

**Observation.** Qwen3.5-4B (fp16, no quantization) on ONE card writes
coherent Ukrainian and stops on its own: "I came here not for a fairy tale, /
I am from London, from summer, from the wind." On TWO cards all six seeds produce non-words:
"Chornyiahavske lilo, shcho vperdveri svi", then "Ya-u-u-u-u-u" or character by character
"n_i_i_s_k_n_i_i". The assessment is by reading, not by a metric.

**The measurement that decided everything.** Logging the sampled token SEPARATELY FOR EACH RANK
(`VLLM_ROCM_TRACE_SAMPLED`, an insertion into `gpu_model_runner.py` near
`sampled_token_ids`):

    steps 4000, DIVERGENT 1111 (27.8%); first divergence at the FIRST step
    step 1: rank0 8160, rank1 90700
    step 2: rank0  579, rank1   579

**Why this destroys the text.** In the V1 engine, sampling is performed on EVERY rank
independently, and the sampled token is fed to the next step directly from the GPU
(`input_batch.prev_sampled_token_ids`, `gpu_model_runner.py:1933`). For
pipeline parallelism, the broadcast of sampled tokens IS present in the code
(`_pp_broadcast_prev_sampled_token_ids`); for tensor parallelism it is ABSENT. That is,
half of the model's heads compute one text and the other half another; the outward result is
rank 0's output, computed from a state half of which tracked
another sequence.

**The source of the divergence - the random number generator.** With greedy sampling
(no random draws) 335 steps gave 0 divergences. A direct experiment
(`scratchpad/rng-probe.py`) confirmed the mechanism:

    card 0: RX 6800,    compute units 30
    card 1: RX 6800 XT, compute units 36
    the same torch.Generator, the same seed, tensor 1×248320:
    differing elements 186880 of 248320 (75.3%)
    control (same card, same seed twice): bitwise match

PyTorch random-number kernels on HIP build their grid by the number of compute
units of the device. The cards are DIFFERENT, so the mapping of elements to the Philox counter
is different, and the same seed gives different numbers.

**Confirmed down to the element:** the first divergence falls exactly on element
61440 (= 2 × 30720, that is, exactly what the grid of the SMALLER card covers per pass),
the values matched in a row from the start for exactly 61440, and then **not one match in 186880
elements**. This is not a correlation but arithmetic. ⚠️ That is exactly why others do not see the defect:
on a pair of IDENTICAL cards the match holds on its own.

**Fix.** `VLLM_ROCM_TP_SYNC_SAMPLED` (enabled by default) - immediately after
sampling `get_tp_group().broadcast(sampled_token_ids, src=0)`, that is, rank 0
imposes its choice on everyone, as is already done for PP.

**Cost - 0.4%.** A one-variable measurement on 4B, two cards, greedy generation of 300
tokens, median of three runs: without the fix 64.52 tokens/s, with it
64.26 tokens/s; prefill throughput 2020 vs. 2021 tokens/s, that is, unchanged. One collective per
step (~150 µs via RCCL) at a 15 ms step is indeed negligible.
⚠️ At first I concluded that the cost was 24%, by comparing runs with DIFFERENT server settings
(context window 8192 and 32 streams vs. 32768 and one). Only
one-variable-at-a-time comparisons are valid.

⚠️ The rank cross-check in the run WITH the fix sits AFTER the broadcast, so zero
divergences there is inevitable by construction: it only confirms that the broadcast
actually runs, and says nothing about quality. The evidence of quality is THE TEXT ITSELF:
on two cards the verses became coherent Ukrainian ("At the railway window the bells
I did not hear, / Here there was no room left for the usual fear"), two of six seeds
stopped on their own - whereas before the fix all six gave non-words.

**27B, two cards, six seeds** (the request was given directly, with the thinking tag closed in advance,
because the parser swallows the whole output if the reasoning block is not closed before the
token limit): all six stopped on their own after 550-970 tokens, genuine Ukrainian
poetry: "I had no parents who would wait for me at home, / Living in libraries, among
fragrances and silence", "In the library - silence like a prayer, / Here it smells of old
parchment and time." The remaining flaws are purely semantic (invented names, the Russianism
"chary"), that is, the quality of the model itself.

**Control on ONE card with the fix enabled:** 45.03 tokens/s, three seeds, all three
stopped on their own, the text is coherent - the condition `world_size > 1` indeed bypasses
the single-card mode. At the same time, the gain from splitting is visible: 45.0 -> 64.3 tokens/s
(1.43×).

**What was ruled out along the way - and why it stayed silent.**

* **Precision.** Full `float32` on two cards breaks in the same way
  ("Zalyshyvv(u) v_s_m_u_l_", then "_v_a_v_a_"). The divergence is discrete.
* **The exchange kernel through host memory.** It is enabled only for fp16 and
  tensors of up to 262144 elements, that is, EXACTLY at the decode step (1×2560) and not at
  prefill (millions of elements) - a perfect match with the breakdown conditions. And yet
  it is innocent: in the `float32` run it does not work at all, and the text is corrupted.
  ⚠️ A good match of conditions is not proof.
* **The computation as such.** Layer-by-layer comparison of the hidden state (one card
  vs. two, first decode step, `VLLM_ROCM_TRACE_LAYERS`) gives a difference
  1e-4…8e-4 - one or two lowest-order bits of fp16; none of the 32 layers stands out,
  and it does not grow over eight steps. Each rank computes CORRECTLY, but its OWN text.

**A methodological error to avoid from now on.** Six causes were "ruled out"
by a probe "rank of the emitted token in decode vs. prefill". A critic rightly remarked,
that in real generation prefill runs once, so the probe is a guideline rather than
proof. The refutations he made had to be withdrawn. The verdict is the text itself,
read by a human.

## The int4 kernel computed in fp32: half of its cost was wasted (30.08)

**Background.** Measurements of 29.08 on Qwen3.5-9B q4 showed that the fourth bit
of the KV cache costs three times as much as the eighth. A fit of the prefill time
`t(L) = c + a·L + b·L²` separates this into two independent overheads:

| format | linear term a | quadratic term b |
|---|---:|---:|
| int8 | 5.793·10⁻⁴ | 1.821·10⁻⁸ |
| int4 | 6.881·10⁻⁴ (+19%) | 3.164·10⁻⁸ (+74%) |

The linear term is what is done for each token independently of the context
(the Hadamard transform on Q and on the output, the quantized cache write). The quadratic
term is the loop over the cache tiles, that is, the attention itself.

**Cause.** The `_attn_packed` kernel raised EVERYTHING to single precision:

```python
Q_s0 = tl.load(...).to(tl.float32)      # int4_per_token_head.py:456
K_s0 = K_s0_u.to(tl.float32)            # :539
V_s0 = V_s0_u.to(tl.float32)            # :542
P_v  = (P * v_token_head_scales[None, :]).to(tl.float32)
```

whereas the int8 kernel unpacks into the query type, that is, into fp16 (`data.to(Q.dtype)`).
On gfx1030 the difference is exactly a factor of two: `v_dot2c_f32_f16` performs two multiply-accumulates
per clock per lane, `v_fmac_f32` performs one.

Raising to fp32 gave NO additional precision: the nibbles are integers 0..15
(fp16 is exact up to 2048), and Q itself already sits in memory as fp16, because it is written there by
`single_rht(q.float()).to(q_orig_dtype)`. Accumulation in `tl.dot`
is done in fp32 anyway.

**Fix.** The flag `VLLM_ROCM_INT4_FP16_DOT` (enabled by default). In fp32
two reductions are deliberately kept, where half precision really falls short: the sum
`Q_sum` for the zero-point correction (128 terms) and `Pv_zp_sum` per tile.

**Measurement, two cards, 9B q4, same test machine and same lengths:**

| | fp32 (as before) | fp16 (as now) |
|---|---:|---:|
| linear term a | 7.030·10⁻⁴ | 7.002·10⁻⁴ |
| quadratic term b | 3.114·10⁻⁸ | **1.608·10⁻⁸** |
| prefill on 74 105 tokens | 332.1 tokens/s | **528.3** (+59%) |
| decode at context of 37 thousand | 41.54 tokens/s | **51.31** (+24%) |
| decode at empty context | 69.63 | 69.94 |
| perplexity (18 148 tokens of Ukrainian text) | 5.9457 | 5.9504 |

The quadratic term fell by half, exactly as much as the instructions differ,
and became LOWER than int8 (1.821·10⁻⁸). The linear term did not shift, as it
should: the Hadamard transform stayed in place. That is, int4 is now faster than int8 on
long prefill with a cache half the size.

**On quality.** The perplexity difference of 0.0047 is smaller than the scatter between two runs
of ONE configuration (5.9457 today vs. 5.9538 yesterday - 0.0081; the runs
differ only by a random marker at the start of the prompt). That is, the change is below the
resolution of the instrument.

**A control that the flag really takes effect** - not a report and not a speed figure, but the
machine code of the most recent kernel:

```
FP16_DOT=1 ->  v_dot2c_f32_f16=512…1024   v_fmac_f32=40…106
FP16_DOT=0 ->  v_dot2c_f32_f16=0          v_fmac_f32=1030…2118
```

and the numbers at `FP16_DOT=0` reproduce yesterday's to a tenth (533.9 vs.
533.3 tokens/s at 37 thousand).

### ⚠️ Two instruments that lied along the way

**`find -newermt "-30 minutes"` silently matches NOTHING.** GNU find does not
understand the relative form in this parameter and does not complain - it simply returns
nothing. The check "whether the kernel was recompiled" through it always said
"no". Only absolute time (`-newermt "2026-08-30 03:30"`) or sorting by
`-printf "%T@"`.

**The Triton kernel cache does NOT live in `~/.triton/cache`.** vLLM redirects
`TRITON_CACHE_DIR` into its own compilation cache:
`~/.cache/vllm/torch_compile_cache/torch_aot_compile/<hash>/inductor_cache/triton/`.
The `~/.triton/cache` still holds files from 19.08, and the first conclusion "the int4 kernel does not
contain any `v_dot2c`" was drawn from exactly those, that is, from an old version of the code.
The conclusion happened to be correct, but the proof was invalid.

### What follows for W4A8

Triton on gfx1030 **can** do integer products - verified by compiling
`tl.dot(int8, int8, out_dtype=tl.int32)` with an explicit target `GPUTarget("hip",
"gfx1030", 32)`:

| `tl.dot` | instruction | instruction count for the same task |
|---|---|---:|
| `int8 × int8 -> int32` | `v_dot4c_i32_i8` | 64 |
| `fp16 × fp16 -> fp32` | `v_dot2c_f32_f16` | 128 |

That is, half as many instructions as in the current fp16, and four times fewer than
in fp32. No assembler patching is needed.

Separately, it was verified that the COMPILER itself does not find these instructions: the ordinary
the int8 multiplication loop in HIP is folded into `v_mul_i32`/`v_mad_i32_i24`, whereas
the same fp16 loop folds into `v_dot2c_f32_f16`. These instructions can be reached only
through `tl.dot` in Triton or through `__builtin_amdgcn_sdot4/sdot8` in HIP.

For the W4A4 path there is no route through Triton: a four-bit type does not exist in it, and
`v_dot8_i32_i4` is available only through inline assembly.

## W4A8: queries in eight bits, keys in four (30.08)

**The idea.** After moving the int4 loop to fp16 (see the previous entry)
the quadratic term of prefill time fell to 1.608·10⁻⁸ - already better than int8, but
gfx1030 has one more reserve: `v_dot4c_i32_i8` performs FOUR multiplications with
accumulation per clock per lane versus two in `v_dot2c_f32_f16`. To get there,
both factors must be integers: the keys are already four-bit,
so only the queries remained to be quantized.

**Why eight bits for the queries.** The keys are stored with an error of about
3% per element (four bits), the queries in int8 - about 0.45%. That is, the error
of the queries is six times smaller than the existing one, and the total error of the score grows by only
one and a half percent of its own value. The quantization is symmetric, without a zero point:
after the Hadamard transform the distribution of Q is almost Gaussian and centered.

**What exactly was done.**

* In the `unified_attention_int4` wrapper, after the Hadamard transform the
  `q_scale = max|q| / 127` is computed for each pair (token, head) and
  an integer query tensor is built.
* In the `_attn_packed` kernel the product Q·K is computed as
  `tl.dot(Q_i8, K_i8, out_dtype=tl.int32)`, and the scales are applied ONCE
  per cell of the result: `(raw − Q_sum·k_zp) · (scale · q_scale · k_scale)`.
  The sum `Q_sum` is now exact: it is a sum of integers, 256 terms each not larger than 127.
* The product P·V is DELIBERATELY kept in fp16: the scale of the values is set per column,
  that is, along the reduction axis, and it cannot be fused into an integer without changing the cache format.

The flag `VLLM_ROCM_INT4_W4A8`, enabled by default.

**Machine code** (the most recent kernel, two cards, 9B):

```
W4A8=1 ->  v_dot4c_i32_i8=256   v_dot2c_f32_f16=512   (Q·K in integers, P·V in fp16)
W4A8=0 ->  v_dot4c_i32_i8=0     v_dot2c_f32_f16=1024  (both in fp16)
```

**Measurement, two cards, 9B q4, same test machine:**

| | fp32 (start) | fp16 | W4A8 |
|---|---:|---:|---:|
| quadratic term b | 3.114·10⁻⁸ | 1.608·10⁻⁸ | **9.417·10⁻⁹** |
| prefill, 18 thousand tokens | 792.5 | 1005.7 | **1138.4** |
| prefill, 37 thousand tokens | 533.9 | 764.5 | **943.8** |
| prefill, 74 thousand tokens | 332.1 | 524.9 | **712.3** |
| decode, context 37 thousand | 41.54 | 51.36 | **55.38** |
| decode, empty context | 69.63 | 70.20 | 68.37 |
| by fit at 163 840 | 172 | 299 | **445** |

The control `W4A8=0` reproduced the morning measurement to the fourth significant digit
(b = 1.608·10⁻⁸ both times), so the test machine can be trusted.

In total, from the initial state: the quadratic term is **three and a third times smaller**,
prefill on 74 thousand tokens is **more than twice as fast** (332 -> 712 tokens/s).
For comparison, the int8 cache gives 517 tokens/s at the same length - that is, int4
is now faster than int8 by 38% with a cache half the size.

**Quality: a paired comparison.** The first measurement gave a difference "in favor of" W4A8
(5.9353 vs. 5.9528), which has no physical basis - so the instrument is coarser than
the effect. The cause: the marker at the start of the prompt shifts the boundaries of ALL tokens, so two
runs with different markers measure different sequences. `--seed` was added, and
the comparison was repeated on IDENTICAL texts:

| seed | W4A8 | control | difference |
|---|---:|---:|---:|
| 101 | 5.9580 | 5.9718 | −0.0138 |
| 202 | 5.9522 | 5.9872 | −0.0350 |
| 303 | 5.9772 | 5.9678 | +0.0094 |

The mean −0.013 with an error of ±0.013 and a non-constant sign: zero within
the resolution. That is, eight bits for the queries do not cost quality.

**What remains expensive.** The linear term did not shift at all (7.05·10⁻⁴ versus
7.12·10⁻⁴ in the control) - this is the Hadamard transform on Q and on the output, plus
the quantized cache write. On long prefill its share is now larger than
half, and at decode with a short context it determines everything: 68.4 versus
77.7 tokens/s for int8. The next target is precisely this one.

**On W4A4.** A four-bit type does not exist in Triton, so `v_dot8_i32_i4`
is available only through inline assembly. But the QUESTION OF QUALITY can be
answered without any assembler: quantize the queries to 16 levels, and compute
with the same integer product as int8. The speed will not change in the process, but
it will become visible whether a model with four-bit queries survives at all - and only in
the case of success should one take up the assembler.

## W4A4: a quality probe without any assembler (30.08)

**The idea of the probe.** A four-bit type does not exist in Triton, so `v_dot8_i32_i4`
is available only through inline assembly. But the question "whether a model with
four-bit queries survives" does not depend on the assembler: it is enough to quantize the queries to
16 levels, and to store and multiply them by the same integer path as int8.
The speed does not change BY CONSTRUCTION - the kernel does not know the bit width -
but exactly the loss a genuine W4A4 would cause becomes visible.

Implemented via the variable `VLLM_ROCM_INT4_QBITS` (default 8). Symmetric quantization,
`q_scale = max|q| / (2^(bits−1) − 1)`. Measured at 8, 6 and 4 bits: six -
so that it is visible where exactly the breakdown occurs, and not merely that it exists.

**Perplexity, paired comparison on identical texts:**

| seed | 8 bits | 6 bits | 4 bits |
|---|---:|---:|---:|
| 101 | 5.9616 | 5.9631 | 5.9844 |
| 202 | 5.9668 | 5.9576 | 5.9733 |
| 303 | 5.9618 | 5.9486 | 6.0078 |
| mean | 5.9634 | 5.9564 | 5.9885 |

Differences against eight bits:

* **six bits**: +0.0015, −0.0092, −0.0132 - the sign is not constant, that is, zero;
* **four bits**: +0.0228, +0.0065, +0.0460 - **all three positive**, mean
  +0.0251, that is, **+0.42%**.

Three identical signs are not evidence at a statistical significance level, but against the sign inconsistency in
all previous comparisons (fp16 versus fp32, W4A8 versus fp16, six bits
versus eight) the contrast is obvious: here the effect is visible for the first time.

The magnitude is indicative: +0.42% - exactly the same order of magnitude as the whole loss from
four-bit KEYS (+0.48% versus the fp16 cache). That is, four-bit queries
DOUBLE the total quantization error.

**Texts.** Four samples per bit width were read (a poem and an explanation,
greedily and at temperature 0.7). The greedy texts are clean at all three
bit widths - coherent Ukrainian, correct physics. The samples at 0.7 are too
unstable to rank them by: the 8-bit run produced "Zalymala meni
doshka" and "terp'ia", the 4-bit run a merger "ya iRon Weasley". That is, READING here
does not distinguish the three variants, and the only reliable signal came from perplexity.

**Conclusion: W4A4 is not worth the effort.** The price is a doubling of the quantization error.
The gain is an upper bound: in the current W4A8 kernel, a tile accounts for 256
`v_dot4c_i32_i8` (product Q·K) and 512 `v_dot2c_f32_f16` (product P·V). Four
bits would halve the first, that is, 128 + 512 = 640 versus 768 - 17% fewer
arithmetic instructions, while end to end at most a few percent. For this
one would have to write the kernel with inline assembly and live with a doubled error.

**Where to look instead.** The same count shows that after W4A8 most
of the arithmetic in a tile is now NOT Q·K but P·V: 512 instructions out of 768. Speeding it up
with integers is hindered by the fact that the scale of the values is set per COLUMN, that is,
along the reduction axis. A workaround is known (quantize the values per channel, as
QServe does), but this is a change of the cache format, and according to the KVQuant table per-channel
quantization helps keys, not values. The second target, cheaper and more certain, -
the Hadamard transform: it holds the entire linear term (7.05·10⁻⁴) and fully
determines decode at a short context.

## Hadamard: the hypothesis about the linear term REFUTED (30.08)

**What I asserted yesterday.** That the entire excess of the linear term in int4 (+19%
versus int8) is held by the Hadamard transform, and that it is precisely what determines decode at
a short context. The first turned out to be false, the second partly correct.

**What was done.** The transform was rewritten: the signs and the normalization `1/head_size`
are fused into the matrix itself (it became constant for the whole session), and the computation runs in the type
of the input instead of being raised to fp32.

There were three passes over the full tensor plus two type conversions:

```python
out_f = single_rht(out.float(), inverse=True) / head_size   # .float(), signs, GEMM, division
out.copy_(out_f.to(q_orig_dtype))                           # .to(), copy_
```

It became a single matrix factor:

```python
out.copy_(single_rht(out, inverse=True, scale=1.0 / head_size))
```

The algebra was checked on the CPU and matches **bitwise**: the forward
`(x·d₁) @ H = x @ (H·d₁[:,None])`, the inverse `(x @ H)·d₁ = x @ (H·d₁[None,:])`,
the round trip restores the input with an accuracy of 2.6·10⁻⁶.

Flags: `VLLM_ROCM_INT4_RHT_FUSED` (enabled by default) and
`VLLM_ROCM_INT4_RHT` - a switch for the measurement.

**Measurement, 9B, two cards, W4A8:**

| | old Hadamard | fused | disabled | int8 cache |
|---|---:|---:|---:|---:|
| linear term a | 7.053·10⁻⁴ | 6.910·10⁻⁴ | 6.972·10⁻⁴ | 5.793·10⁻⁴ |
| prefill, 74 thousand tokens | 712.3 | 713.6 | 714.8 | 516.9 |
| decode, empty context | 68.37 | **70.44** | 72.92 | 77.73 |
| decode, context 37 thousand | 55.38 | **56.78** | 58.17 | 57.16 |

**Main point: the Hadamard transform is not visible at all in prefill.** With it and without it - 713.6
versus 714.8 tokens/s, that is, the entire cost of the transform on a long prompt is less than
half a percent. The linear term with the transform disabled is the same (6.972·10⁻⁴
versus 6.910·10⁻⁴). Hence the 19% excess over int8 is NOT held by the Hadamard transform.

At decode it is visible: 6.2% at an empty context and 4.8% at 37 thousand.
The nature is different - not memory bandwidth but kernel launches: each decode step accounts for one
token, so everything comes down to overhead. The fusion removes two or three
launches out of four and returns exactly half: +3.0% and +2.5%. At a context
of 37 thousand int4 has now caught up with int8 (56.78 versus 57.16).

**Check that the switch works** - without it, "the speed did not change" would mean nothing
because a flag that stays silent would look exactly the same. Without the Hadamard transform
perplexity **17.40 versus 5.96**, that is, almost three times worse, and the text shows the classic
looping ("it smells of old books / it smells of antique volumes / like
an antique book"). The transform was indeed switched off.

In passing, this also gives a measure of its usefulness: on this model it saves not "+5%"
perplexity of naive int4" from the KVQuant table, but an almost threefold breakdown. The cause
is obvious: head_size=256 and asymmetric quantization per (token, head) without
any outlier handling - exactly the case where the rotation decides everything.

**Quality of the fused variant** (the same three seeds as in W4A8): 5.9630,
5.9737, 5.9622 versus 5.9616, 5.9668, 5.9618. The difference is +0.05%, that is, noise:
the matrix multiplication in fp16 accumulates identically to fp32, and the only thing that gave the lift in fp32
was the doubled memory volume on each pass.

### Where the linear term really is

At 74 thousand tokens, the time is now divided almost equally: the linear part 51.7 s,
the quadratic part 51.9 s. In int8 the linear part would be 42.9 s, that is, the int4 excess -
8.8 s out of 104, or 8.5% of all time. Candidates, excluding the Hadamard transform:

* the int4 cache-write kernel - an asymmetric search for the minimum and maximum,
  steganography of the zero point in the mantissa of the scale, nibble packing (versus
  the simpler symmetric int8 kernel);
* the prologue of the attention kernel for each query block - TWO loads of Q with stride 2
  (even and odd streams) instead of one contiguous load, the reduction `Q_sum`,
  and a split accumulator with two stores in the epilogue.

### The next step, which hits both terms at once

`BLOCK_M = 32`. This doubles `BLOCK_Q` (for 9B from 4 to 8), that is, **halves
the number of query blocks** - and with it the prologue for each block
(the linear term), and the multiplicity of cache re-reads (the quadratic term). The calculation
of local memory is already done: 48 KiB of 64 at `head_size=256` and a tile of 32,
does not affect correctness (masking, softmax, and the store proceed in order).
The risk is register pressure: an estimate of 140-190 VGPR out of 256, that is, one wavefront per
SIMD instead of two.

## BLOCK_M: a larger query block - for prefill only (30.08)

**The idea.** One workgroup of the attention kernel processes `BLOCK_Q = BLOCK_M /
`num_queries_per_kv` query tokens, and it must read the whole earlier
prefix. With the default `BLOCK_M = 16` this is 4 tokens (9B) or 2 (27B). Doubling
should hit both terms of time: half as many blocks - half the prologue
and half the multiplicity of cache re-reads.

Implemented via the variable `VLLM_ROCM_ATTN_BLOCK_M` (0 = default). An override fails
loudly if the value is not a power of two or is smaller than `num_queries_per_kv`.

**Measurement, 9B, two cards, everything in one session:**

| | int4, BM=16 | int4, BM=32 | int8, BM=16 | int8, BM=32 |
|---|---:|---:|---:|---:|
| prefill, 74 thousand tokens | 717.7 | **742.3** | 534.8 | 535.6 |
| quadratic term b | 9.267·10⁻⁹ | 8.933·10⁻⁹ | 1.711·10⁻⁸ | 1.719·10⁻⁸ |
| decode, empty context | 71.79 | 71.64 | 77.09 | 77.15 |
| decode, context 37 thousand | 57.91 | **52.24** | 57.05 | **39.96** |

Two conclusions, both unexpected.

**First: on decode the larger block harms, and badly** - −9.8% for int4 and −30%
for int8. The cause is simple: at decode the query has ONE token, the extra rows of the block
are masked anyway, and the register pressure is the same.

**Second: on prefill only int4 gains** (+3.4%), while int8 gains nothing
(535.6 versus 534.8). That is, the re-reading of the cache is not the bottleneck - it is
absorbed by the Infinity Cache of 128 MiB; what helps is the lighter prologue, and the heavy
prologue belongs precisely to the int4 kernel (two loads of Q with stride 2, `Q_sum`,
the split accumulator).

⚠️ At first I compared int8 with YESTERDAY's measurement (516.9) and saw "+3.6%". This
was drift between sessions, not an effect: the control in the same session gave 534.8.
Compare only within a single run.

**Decision: split the paths.** `BLOCK_M = 32` only when `max_seqlen_q > 8`,
that is, exactly when the three-dimensional decode path is already impossible. Measured:

| | control (BM=16) | BM=32 everywhere | **split** |
|---|---:|---:|---:|
| prefill, 74 thousand tokens | 717.7 | 742.3 | **759.2** |
| quadratic term b | 9.267·10⁻⁹ | 8.933·10⁻⁹ | **8.530·10⁻⁹** |
| decode, empty context | 71.79 | 71.64 | **73.59** |
| decode, context 37 thousand | 57.91 | 52.24 | **59.47** |

The split variant is better than both uniform ones **in all four numbers**.
Prefill +5.8% versus the control, decode lost nothing.

Perplexity at `BLOCK_M = 32` (three seeds): 5.9462, 5.9700, 5.9610 versus
5.9630, 5.9737, 5.9622 - noise, as it should be: the block size does not change the
mathematics, only the partitioning into workgroups.

### Summary of the day: int4 KV on 9B

| | prefill 74 thousand | decode 37 thousand | quadratic term |
|---|---:|---:|---:|
| morning (fp32) | 332.1 | 41.5 | 3.114·10⁻⁸ |
| fp16 in the loop | 524.9 | 51.4 | 1.608·10⁻⁸ |
| + W4A8 | 712.3 | 55.4 | 9.417·10⁻⁹ |
| + fused Hadamard | 713.6 | 56.8 | 9.545·10⁻⁹ |
| + BLOCK_M split | **759.2** | **59.5** | **8.530·10⁻⁹** |
| int8 cache for comparison | 534.8 | 57.1 | 1.711·10⁻⁸ |

In total **2.29×** on prefill. Perplexity did not shift over the whole day: 5.96 at
the start and 5.96 at the end.

## Layout of the int4/W4A8 pipeline by stage (31.08)

The full analysis is in `docs/pipeline-int4-w4a8.md`; here only what changes
the picture of how it works.

**The two parts of a decode step run into DIFFERENT limits.** Per step the model reads
5.383 GB of weights in 12.5 ms - that is 431 GB/s, that is, **84% of the 512 peak**. The linear
layers on decode have nothing to speed them up with. The attention kernel reads 268 MB in 8.9 ms, that is,
**30 GB/s - 5.9% of the peak**. The entire speed margin of decode lies precisely there.
On prefill the picture is reversed: linear layers 60% of the time, attention 29%, GDN 7%.

**The most expensive stage inside the kernel is not multiplication but nibble unpacking:**
17.2% of the decode kernel's time and 15.3% of the prefill kernel's. The second is the correction for
the zero point of V (4.9% and 9.6%).

**The kernels sit at the ceiling of 256 vector registers** and spill them to memory
(380 registers in the prefill kernel, 47 in the decode kernel). The proof that the limit is precisely
register-bound, not compute-bound: the marginal cost of an ADDED pair of multiplications on prefill -
57% for Q·K and 50% for P·V, together more than the whole kernel. An eighth warp does not
help: it is worse everywhere (+9.7% on prefill, +48% on decode).

**Two one-line changes worth making:**

* a key tile of 16 instead of 32 on prefill: −7.4% at 4096, −7.9% at 8192,
  **−9.0% at 16384** - the gain grows with the prompt length;
* `BLOCK_M` = the number of query heads per KV head, when the query has one token: at
  BLOCK_M=16 and eight heads half of the block's rows are masked and counted
  for nothing. The output matches bitwise, the time falls by 18.9% at a context
  of 32 thousand and by 23.2% at 128 thousand. ⚠️ But only with FOUR KV heads: with
  two (the shape of the production 27B at TP=2) the grid is half as narrow, the kernel runs into
  memory latency, and the change gives nothing.

**Found a loss that also concerns the production model.**
`vllm_gguf_plugin/quantization/linear.py:256`: when the q/k/v shards have different
quantization types, each layer call copies the weight slice via `.contiguous()`.
On the 9B test machine this is 8 copies of ~40 MB per pass, 1.33 ms per decode step (6%).
In `Qwen3.8-27B-UD-Q4_K_XL.gguf` **all 17 of 17** layers have different types with
separate q/k/v: 835 MB per pass, 417 MB per card at TP=2, that is,
**≈1.85 ms per step** - 6% of the measured 29.8 ms. The weights do not change, so
it is enough to store contiguous shards at load time.
⚠️ At first I wrote that this does not concern the production model, "because it is AWQ there". This
is false: the unit serves GGUF, while the fork's own path `rdna_hybrid_w4a16.py`
serves AWQ and GPTQ, not GGUF.

**Refuted:** the claim in the journal about "~1650 small GDN kernels per step" -
in fact 72 launches and 0.51 ms (1.9% of the step); the benefit of the contiguous layout
of nibbles (4% on prefill, 0.5% on decode instead of the expected); the need to change
the rule for choosing the number of softmax segments (256 is best both at 4 and at 2 heads
KV, checked up to 131072).

## Implementation of the int4/W4A8 work queue: prefill +20% (31.08)

Details and tables are in `docs/pipeline-int4-w4a8.md`, §8. The main points are here.

**P·V in integers gave what everything was done for: end-to-end prefill on
74 thousand tokens 731.2 -> 878.9 tokens/s (+20.2%), at 37 thousand +12.9%.**
The quadratic term of time fell by a third - that is, exactly by the share of attention.
Perplexity with paired seeds did not worsen. And this came out **cheaper than planned**:
per-channel quantization of V with a cache growth of 6-20% was planned, whereas
it is enough to quantize P per row - the cache format does not change at all.

**The most expensive error of the session was the instrument, not the code.** The A/B test machine did not set
the flag of the new fix explicitly, but took its default value. Because of this, the "new
fix" was in fact measured on top of ANOTHER enabled fix, and the same kernel
showed now −25%, now +17%. The end-to-end run then gave +1.6% instead of
twenty, and I nearly went looking for the cause in the shape of the prefill.
The rule: **in the instrument set every flag must be set explicitly in both
states**; there are no default values.

**A speed-up that slows things down.** Skipping the mask computation for tiles inside
of the causal triangle - it looked like a clean gain, but it costs +4.9% on its own
and +56% over P·V in int8. The mechanism is not clarified: from the ISA dump both
builds have the same 256 VGPRs, nearly the same number of spill slots (298 versus
300) and a loop body of 3497 versus 3503 instructions of the same composition. Disabled
by default (`VLLM_ROCM_INT4_EDGE_MASK=0`).

**The item "multiplication straight from nibbles" is closed by measurement.** The instruction
`v_dot8_i32_i4` exists, the math is exact, but the gain is zero: the 4-bit variant (without
unpacking at all!) gives −0.8% versus the current kernel with unpacking, and
the 8-bit one - +50.7%. The cost comes not from the instruction but from the recomposition of the factors:
`tl.inline_asm_elementwise` requires both arguments in the form of the result, so
each step over channels builds them anew, whereas `tl.dot` rearranges once
per tile. Within Triton this is a dead end.

**The cache of contiguous GGUF shards gave ~1%, not 6%, and it was disabled.** It indeed
is switched on (8 layers, 24 shards, 99 MiB per rank), but end to end it is +0.9…+1.0%
of decode and nothing on prefill. The estimate by the sum of the profile rows was inflated
at least threefold. And the price turned out to be real: in 27B there are 17 mixed layers, and
the service ran short of memory for KV - "2.69 GiB needed, available 1.89 GiB",
**five failed launches of the production server in a row**. Disabled by default.
⚠️ The lesson is broader than this case: a fix that adds memory must be checked on
the production configuration with its window, and not only on the 9B test machine with a window of 98304.
Two traps that cost empty runs:
* **do not free `qweight`** - it is a module parameter: torch.compile keeps it as an input
  of the graph with a hard-coded shape, and the graph cache key does not account for the flag;
  the graph of the previous branch crashes the server at start with
  `wrong number of dimensions1 for op: input`. Comparing branches requires
  wiping `~/.cache/vllm/torch_compile_cache` before each one;
* **the plugin's logger was invisible** - vLLM configures handlers only for the
  `vllm.*` tree, so `init_logger("vllm_gguf_plugin...")` writes nowhere. Two
  diagnostic runs because of this showed "is never switched on even once".

**Fusing RMSNorm is not needed - it was a profiling artifact.** The profile
is taken with `enforce_eager=True` (otherwise decode runs as a captured graph and
the profiler sees a single call), and that is exactly where the normalization decomposes into
`aten::mean/pow/rsqrt/mul/add`. The server has `VLLM_COMPILE` enabled, and inductor
fuses them itself: of 802 generated code files, 362 contain `rsqrt`, and in 352
of them the same kernel contains a reduction - names like
`triton_red_fused__to_copy_add_fused_add_rms_norm_1`. The broader conclusion: measurements
under `enforce_eager` are valid for kernels, but false for everything that inductor
fuses.

⚠️ **The production service is almost not affected by this.** It runs on
`int8_per_token_head`, and that one goes through a unified kernel, not the packed int4. Of
all that is listed, only the cache of shards affects it. The next natural step -
moving P·V to int8 in the unified kernel: V there is also an integer.

## Integer P·V for the production kernel: prefill 27B +31% (31.08)

A code review found in the unified kernel (`triton_unified_attention.py`, cache
`int8_per_token_head`) the same unused opportunity that was closed in the morning in
the packed int4: the values sit in the cache as **integers**, but `_cast_kv_tile`
converts them to fp16, and the P·V product runs in floating point. Here it is even simpler -
the quantization is symmetric (scale `max|x|/127`, no zero point), so no corrections
are needed at all.

**Production Qwen3.8-27B, window 163840, both branches in one run:** prefill on
74 thousand tokens 162.4 -> 212.7 tokens/s (+31.0%), at 37 thousand +21.7%;
the quadratic term of time −35.8%; by fit at the working window 90 -> 127 tokens/s
(+41%). Decode barely changed (+2.9%). The share of attention at the window 163840 fell from
81.9% to 74.1%.

⚠️ **At first I also attributed to the fix a growth of the KV cache by 15.8%** (175 542 ->
203 337 tokens). This turned out to be an artifact: four runs showed that
the number is bimodal and does not depend on the flags - the memory measurement in vLLM
takes the peak consumption of the trial run, and it wanders between two values.
The cache is actually enlarged only by the switch to the int4 format.

Checked on the 9B test machine by perplexity with paired seeds: +0.0015 against a noise limit
of 0.018. The flag `VLLM_ROCM_INT8_PV_INT8`, default 1 (prefill only; on decode
there is no gain, as in the packed kernel).

⚠️ The rule that follows: **look for `.to(V.dtype)` or `.to(Q.dtype)`
before `tl.dot`** - this is exactly the place where integers are needlessly converted to floating point.
The next step of the same idea is Q·K, where the keys are also integers.

## 01.09 - "previously it was 34 tokens/s": the culprit is neither the window nor the configuration, but the WEIGHT FILE

The question: decode of the production 27B fell from 33.8-34.5 (August) to 25.5, and prefill on
short prompts - from ~520 to ~435. Suspicion fell on the window (32768 -> 163840),
since it is the most visible configuration change.

**The experiment.** Three configurations of ONE binary, one test machine (`kv9b.py`), one
day, all flags set explicitly in each branch:

| | A: window 163840, 1 stream, int4 | B: window 32768, 1 stream, int4 | C: window 32768, 8 streams, int8 |
|---|---:|---:|---:|
| prefill 2 390 | 435.2 | 436.1 | 416.6 |
| prefill 8 763 | 414.5 | 415.3 | 417.6 |
| prefill 18 148 | 385.8 | 383.1 | 390.6 |
| decode ~0 | 25.46 | 25.33 | 26.21 |
| decode 8 192 | 23.31 | 24.41 | 24.68 |
| KV cache | 324 949 | 324 949 | 175 542 |

Branch A reproduced yesterday's numbers to a tenth (435.2 versus 434.8;
decode 25.46 versus 25.47) - the test machine is stable from day to day.

**The window is irrelevant.** A fivefold reduction changed nothing on prefill, and on
decode gave 0.5% in the REVERSE direction. The KV cache is identical in both branches: it
is limited by memory, not by the window.

⚠️ At the same time, another suspect was ruled out without spending a measurement: with chunked prefill
`max_num_batched_tokens` does NOT depend on `max_model_len`
(`arg_utils.py:2803` takes it from `get_batch_defaults`; the branch with `max_model_len` -
only for NON-chunked prefill). Hence the window could not have acted through the chunk size.

**The August configuration as a whole (branch C) does not reproduce the August numbers:**
26.21 tokens/s instead of 34.13. That is, the matter is not in the configuration.

### The real cause: the production server loads UD-GGUF, not AWQ

```
'model_tag': '/mnt/hdd/LLMs/unsloth/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-Q4_K_XL.gguf'
'tokenizer': '~/models/Qwen3.8-27B-AWQ'
```

The selector `~/models/current-model.env` (read by `run-vllm-qwen.sh:12`)
was left over from the experiments of 26-27.08 and points to UD-Q4_K_XL. The journal shows
`model='~/models/Qwen3.8-27B-AWQ'` - but this is the source of the CONFIG and
tokenizer, while the weights are taken from `model_weights`. Because of this, the launch line of
27.08 was read as "production AWQ", although the weights were already different.

**This is exactly the price we ourselves measured on 27.08** (section "Honest A/B
speed"): UD costs 15-27% of prefill and 20-25% of decode. The comparison agrees:

| | AWQ (27.08) | UD (27.08) | UD today |
|---|---:|---:|---:|
| prefill ~4 thousand | 520.2 | 401.3 | 417.6 (8.8 thousand) |
| prefill ~20 thousand | 383.4 | 325.7 | 390.6 (18 thousand) |
| decode short | 34.13 | 26.68 | 26.21 |

That is, the present 26.21 is the UD number, not a regression. Our work on the UD kernels
even slightly RAISED it (at 20 thousand: 325.7 -> 390.6).

⚠️ **Consequence for the previous entries.** All of yesterday's table of KV formats
(int8 fp16 / int8+P·V / int8+P·V+Q·K / int4+W4A8) was measured on UD. The conclusions about
the FORMATS do not depend on the weights and remain valid, but the absolute numbers -
434.8 / 336.9 / 273.4 and the cache 379 562 - these are UD numbers, not AWQ.

⚠️ **And the main point.** Already on 27.08 this same journal recorded: "UD costs 20-25%
of throughput and gives nothing measurable in return. There is no ground for making it the production
one" (100 runs per sample, median non-canonicality 1.42 versus
1.94, p=0.2541). That is, the production service has been running for five days on weights that we
ourselves recognized as worse - simply because of the unchanged line in the selector.

### Honest A/B of the weights on the current binary: AWQ versus UD

The configuration is production in both branches (window 163840, 1 stream, int4 cache, W4A8,
without speculative decoding), test script `kv9b.py`, the same lengths as in the 27b3 queue.

⚠️ The UD branch did NOT come up in this queue: by setting `MODEL` explicitly, I switched off the reading
of the selector, and with it `EXTRA_ARGS='--tokenizer .../AWQ'`; GGUF with its own
tokenizer crashes `--reasoning-parser qwen3`
(`ReasoningConfig: failed to tokenize reasoning strings`). As the UD reference the
yesterday's branch `q4w4a8` was taken: today's control at 10:00 reproduced it on three
common lengths with a discrepancy of 0.3%, so the curve is reliable.

| prompt | UD-Q4_K_XL | AWQ | difference |
|---:|---:|---:|---:|
| 2 390 | 434.8 | **560.2** | +28.8% |
| 8 763 | 413.1 | **542.8** | +31.4% |
| 18 148 | 384.8 | **495.2** | +28.7% |
| 37 389 | 336.9 | **419.5** | +24.5% |
| 74 105 | 273.4 | **326.4** | +19.4% |
| 163840 (fit) | 187 | **211** | +12.8% |
| decode ~0 | 25.47 | **32.91** | +29.2% |
| decode 32 thousand | 21.94 | **27.26** | +24.2% |
| KV cache | 324 949 | **344 064** | +5.9% |

**The breakdown of the fit explains everything and confirms the prediction.** Before the measurement
it was stated: the quadratic term does not depend on the weight format (these are our attention
kernels), only the linear term should differ; hence the expectation of ~553 tokens/s at
2.4 thousand and ~317 at 74 thousand. Measured: 560.2 and 326.4.

| | UD | AWQ |
|---|---:|---:|
| linear `a` | 2.266e-03 | **1.684e-03** (−25.7%) |
| quadratic `b` | 1.879e-08 | 1.862e-08 (−0.9%) |

That is, **all our work on attention transfers to AWQ entirely** (`b` is the
same), and instead the linear term returns, which on the GGUF path cost
a quarter. This is not "either-or": AWQ gives both.

For comparison with August: then AWQ had `a`=1.763e-03 and `b`=4.215e-08. The linear
term even improved slightly, the quadratic one - by a factor of 2.26.

⚠️ **CORRECTION to what was written above on the same day.** I wrote that "our
W4A16/W4A8 kernels do not work on AWQ, there the native path is compressed-tensors". This
is false twice over, and it is checked by one line of the server log:

```
Using RDNAHybridW4A16LinearKernel for CompressedTensorsWNA16
```

* **The AWQ linear layers are served by OUR kernel** -
  `vllm/model_executor/kernels/linear/mixed_precision/rdna_hybrid_w4a16.py`,
  with unpacking into a buffer and `torch.mm` on prefill (`VLLM_ROCM_W4A16_DEQ_MIN`),
  `wvSplitK_int4_g` on decode and splitting by tokens
  (`VLLM_ROCM_W4A16_SPLIT_MAX`). That is, all of August's work on the linear
  layers on the production model is ENGAGED.
* **`VLLM_ROCM_INT4_W4A8` is not about linear layers but about attention**
  (`int4_per_token_head.py:1185`): queries in int8, keys in int4, the Q·K product
  in integers. It does not depend on the weight format and works the same on AWQ.

Hence the +29% is not "AWQ instead of our kernels", but the difference of the weight FORMATS themselves:
GGUF k-quants with superblocks are more expensive to unpack, plus the scattered fusion of
`qkv`. The promised "one more layer of gain from the transfer" does not exist - there is
nothing to transfer.

⚠️ One real limit does exist all the same: the fast prefill path requires zero points
(`w_zp is not None`, line 589), because without them the unpacking formula is different. On
SYMMETRIC W4A16 weights prefill stays on the fused Triton kernel, that is, twice as
slow. The production 27B is asymmetric, so its branch is fast.

## 01.09 - the 9B-AWQ test machine and the chunk size of chunked prefill

### Weights of the test machine: the first attempt was unsuitable

Downloaded `meteorain/...INT4-asym_openr1-math` - by config everything matched the
production one (compressed-tensors, pack-quantized, 4 bits, group 128, asymmetric).
**But I did not check the COVERAGE.** The breakdown of the file:

| category | GiB |
|---|---:|
| embeddings and head | 3.79 |
| **`linear_attn` (GDN) in BF16** | **3.00** |
| 4-bit weights (packed) | 2.47 |
| vision block | 0.85 |
| MTP | 0.45 |

Only 128 linear layers were quantized, against 400 in the production 27B: the entire GDN block
was left in BF16. The measurement confirmed this independently of the configuration - prefill +14%, and
**decode −12%** (64.05 versus 73.08 for GGUF): three superfluous gigabytes per step.

Suitable weights are `atalsharma/Qwen3.5-9B-AWQ`: asymmetric g128, `zp_dtype
int8`, with only `lm_head` among the exceptions, 7.14 GiB. Verified IN THE TENSORS THEMSELVES:
248 quantized layers (120 GDN, 32 full attention, 96 MLP).

| | 9B GGUF | 9B AWQ, GDN in BF16 | 9B AWQ full |
|---|---:|---:|---:|
| prefill 74 105 | 878.9 | 1004.1 | **1016.4** |
| linear `a` | 6.763e-04 | 5.450e-04 | **5.318e-04** |
| decode ~0 | 73.08 | 64.05 | **79.30** |
| decode 32 thousand | 60.90 | 54.82 | **65.65** |

⚠️ **Rule: read the `ignore` list in `quantization_config` right away.** The format,
bit width and group coincide across dozens of models, but the coverage does not, and it is precisely
it that decides whether the model passes through the path under study.

### The warm-up of the test machine had a gap

`kv9b.py` was warmed up with a request of ~770 tokens. The boundary of the compilation ranges
of inductor is derived from `max_num_batched_tokens` and equals 2048
(`compile_ranges_endpoints`), so the short warm-up compiled only the shapes
BELOW the boundary. A second warm-up of ~4700 tokens was added.

The cost of the gap is visible in the old sweep of chunk sizes: there the 8192 branch looked
**+33%** faster than 2048 on a prompt of 1183 tokens - although both
fit such a prompt in one piece and the work there is the same. After the warm-up
at the same point the difference is **−0.2%**.

### Chunk size: +5% prefill, and a gain in the QUADRATIC term

The production run uses `max_num_batched_tokens = 2048` - the lowest step
of `get_batch_defaults` (`arg_utils.py:2612`), which vLLM hands out to all cards
smaller than 70 GiB, with the note "TODO: Tune the default values for other
hardware". For RDNA2 nobody tuned it.

The 9B-AWQ test machine, TP=2, int4 cache, window 98304, all flags fixed:

| prompt | 2048 | 8192 | difference |
|---:|---:|---:|---:|
| 1 183 | 1692.2 | 1689.1 | −0.2% |
| 2 390 | 1714.0 | 1804.5 | +5.3% |
| 4 542 | 1739.5 | 1834.3 | +5.4% |
| 8 763 | 1680.4 | 1722.7 | +2.5% |
| 18 148 | 1560.8 | 1605.5 | +2.9% |
| 37 390 | 1311.0 | 1347.7 | +2.8% |
| 74 105 | 1016.4 | **1068.3** | **+5.1%** |
| decode ~0 | 79.30 | 80.17 | +1.1% (noise) |
| KV cache | 2 037 398 | 2 010 413 | −1.3% |

**Drift checked by repeating the first branch at the end** (a round-robin
is impossible - each branch is a new server): agreement within 0.7% on prefill and
1% on decode, that is, +5% is a signal.

⚠️ **The mechanism is not the one I predicted.** I expected a gain in the linear term
from amortization of weight unpacking (the fixed cost per chunk is divided over more
tokens). In fact the linear term did NOT change (5.373e-04 versus 5.318e-04,
even slightly worse), while the quadratic one fell: **5.392e-09 versus 6.091e-09, by
11.5%**. The cause is different: under chunked prefill each chunk re-reads the KV of all
preceding ones, so fewer larger chunks = fewer repeated cache reads. This is an effect
of attention, not of the weights.

⚠️ The 16384 branch crashed in the first pass with the known `hipErrorIllegalAddress`
at startup (~50% of launches) already AFTER "Application startup complete" - at
the very first request. This is not a property of the chunk; it was re-run separately.

## 01.09 - integers in the LINEAR layers: the ladder works, the gain is small

The question: is it worth moving the multiplication of linear layers from fp16 to int8 or int4,
as we did in attention. The hardware ladder of multiplications per clock per lane is confirmed
by the assembler (`llvm-mc -mcpu=gfx1030`, real encodings):

| instruction | multiplications per clock | present on gfx1030 |
|---|---:|---|
| `v_dot2c_f32_f16` | 2 | yes |
| `v_dot4_i32_i8` / `v_dot4c_i32_i8` | 4 | yes |
| `v_dot8_i32_i4` | 8 | yes (VOP3; the `v_dot8c` form is ABSENT) |

### Measurement: int8 gives only +7…+10%

Shapes of the production 27B at TP=2, warm-up of 15 iterations, sweep over tiles:

| shape (M×K×N) | `torch.mm` fp16 | Triton int8, best tile | difference |
|---|---:|---:|---:|
| 2048×5120×17408 | 20.22 TOPS | 21.55 | +7% |
| 2048×8704×5120 | 19.49 | 21.41 | +10% |
| 512×5120×17408 | 19.23 | 20.95 | +9% |

The best tile is the same everywhere: 64×128×32, warps=4, one stage.

### Why twice the multiplications give ten percent

**Not because the instruction is not used.** In the generated code
`v_dot4c_i32_i8` - 512 instances, and it is dominant (the next by frequency
`v_mov_b32` - 133). The ladder works.

The point is the efficiency relative to ITS OWN ceiling:

| path | ceiling on 60 CU at 2.1 GHz | achieved | efficiency |
|---|---:|---:|---:|
| hipBLASLt fp16 | 32.3 TFLOPS | 20.2 | **63%** |
| Triton int8 | 64.5 TOPS | 21.5 | **33%** |

That is, the twice-higher ceiling is eaten up by a twice-worse efficiency, and ~10% remains.
The cause is in the dump next to it: **VGPR 246** at a ceiling of 256 - the same register limit
against which the attention kernels have already run. At such occupancy there is nothing to hide
memory latency with.

### Consequence for int4

At the same efficiency of 33%, int4 (ceiling ~129 TOPS) would give ~43 TOPS, that is,
**twice as much as the current path**. This is already worth the effort - but requires
two separate pieces of work: Triton has no int4 type, so the multiplication has to be written
with inline assembly (`tl.inline_asm_elementwise` with `v_dot8_i32_i4`), and
separately one must demonstrate the acceptability of 4-bit ACTIVATIONS (W4A4), which are much
more sensitive than 4-bit weights.

⚠️ The comparison with our own rejection of W4A4 in attention (30.08, +0.42% perplexity)
does NOT carry over here: there the 4 bits applied to the Q·K product, here to the activations
of linear layers. These are different tensors with different outliers, and the question must
be measured anew.

### Prefill chunk on the production 27B (AWQ): +4…+6%, carries over

The same binary, AWQ weights, window 163840, 1 stream, int4 cache; the check of
`max_num_batched_tokens` is printed by the server itself in each branch.

| prompt | 2048 | 8192 | difference |
|---:|---:|---:|---:|
| 2 390 | 552.3 | **586.4** | +6.2% |
| 8 763 | 526.8 | 544.1 | +3.3% |
| 18 148 | 494.9 | 514.6 | +4.0% |
| 37 390 | 417.5 | 435.2 | +4.2% |
| 74 105 | 326.1 | **340.8** | +4.5% |
| 163840 (fit) | 211.7 | **222.1** | +4.9% |
| decode ~0 | 32.80 | 33.08 | +0.9% (noise) |
| decode 32 thousand | 27.12 | 27.30 | +0.7% (noise) |

The control branch reproduced the AWQ measurement taken two hours earlier, within
1.5% at short lengths and 0.1% at long ones (326.1 versus 326.4).

⚠️ KV cache: 415 061 versus 327 680. Attributing the whole bite of the chunk is NOT allowed -
with an identical configuration we had already seen both 344 064 and 415 061
(the bimodality of the memory measurement). The margin over the window 163840 in any
case remains twofold.

## 01.09 - the ceiling of the instructions themselves: the ladder is REAL, the bottleneck is in the kernel

So far we compared the Triton int8 kernel with hipBLASLt fp16 and saw only +7…+10%.
This did not separate two different questions: whether the ladder does not work on this chip, or whether
our kernel is bad. The test script `~/vllm-bench/dot-peak.hip` separates them: the instructions themselves
in registers, eight independent accumulators, no memory, no tiles.

⚠️ **This is the ceiling of ONE card, and precisely the weaker one.** Both test machines (`dot-peak` and
`dot-ladder`) run on GPU 0 - RX 6800, 30 WGP. GPU 1 is the RX 6800 XT with 36
WGP. For planning the kernel under TP=2 this is the right choice, because the pace is set
by the slower card, but these numbers may not be called the "ceiling of the machine".

| instruction | RX 6800 (30 WGP) | RX 6800 XT (36 WGP) | relative to fp16 |
|---|---:|---:|---:|
| `v_dot2_f32_f16` | 23.21 TOPS | 27.73 | ×1.00 |
| `v_dot4_i32_i8` | 46.46 | 55.50 | **×2.00** |
| **`v_dot8_i32_i4`** | **92.58** | **110.58** | **×3.99** |

⚠️ The first run of the same test machine gave 43.29 TOPS for int8 (×1.86) - it was taken
while the production server was RAISED, that is, through competition for the card. On free
cards the ladder is exact: exactly ×2.00 and ×3.99 on both.

⚠️ **The clock is 1600 MHz, not 2475/2575 as the test machine prints.** `clockRate` in
HIP properties is the table boost; the real one is set by `SCLK_MAX=1600` in
`gpu-tune.sh` (1900 gave 95 °C on the die and an emergency shutdown).
Checked with `rocm-smi --showgpuclocks` during the run.

Hence the peaks are computed as `lanes × operations per clock × 1.6 GHz`, and the measurement falls
almost exactly on them - which confirms the suitability of the test machine:

| | lanes | peak at 1600 MHz | measured | efficiency |
|---|---:|---:|---:|---:|
| RX 6800 fp16 | 3840 | 24.58 | 23.21 | 94.4% |
| RX 6800 int8 | 3840 | 49.15 | 46.46 | 94.5% |
| RX 6800 int4 | 3840 | 98.30 | 92.58 | 94.2% |
| RX 6800 XT fp16 | 4608 | 29.49 | 27.73 | 94.0% |
| RX 6800 XT int8 | 4608 | 58.98 | 55.50 | 94.1% |
| RX 6800 XT int4 | 4608 | 117.96 | 110.58 | 93.7% |

94% on all six - the rest is eaten by the loop counter and branching.

**After replacing the thermal paste and returning to 1900 MHz** all numbers are multiplied by
1.19: the int4 peak on the RX 6800 will become 116.7 TOPS. Prefill, which runs into
computation, should grow by approximately the same amount.

**int4 gives exactly fourfold - the ladder is real.** Hence the bottleneck lies not in
the architecture but in the kernel:

| path (all on GPU 0) | peak at 1600 MHz | achieved | efficiency of peak |
|---|---:|---:|---:|
| hipBLASLt fp16 | 24.58 | 20.2 | **82%** |
| our Triton int8 | 49.15 | 21.5 | **44%** |

hipBLASLt reaches 87% of the attainable - that is why it is hard to outpace it with a kernel that is twice worse
in efficiency. But **int4, even at the present efficiency of 44%, would give 43.3 TOPS,
that is, 2.1× the production path.** This is no longer an estimate from the datasheet, but the product of two
measured numbers.

⚠️ Indirectly this explains the earlier discrepancy: the August journal records that
hipBLASLt gives 23.2 TFLOPS, while now 20.2 was measured at a ceiling of 23.21 - together this
would give an efficiency of 99.7%, which does not happen. The simplest explanation: that measurement was taken on
the XT, where the ceiling is 27.73, and then the efficiency is 84%, which agrees with the present 87%.
The hypothesis is not verified.

⚠️ Correction to yesterday's estimate: I computed the ceiling from the datasheet's 60 CU and
2.1 GHz and got 32.3 TFLOPS for fp16 and 64.5 TOPS for int8. The measured -
23.26 and 43.29. Hence the efficiency of hipBLASLt is actually 87%, not 63%, and of our
int8 kernel 50%, not 33%.

## 01.09 - W4A4 prototype: it works and outperforms hipBLASLt by 40%

`~/vllm-bench/int4-gemm.hip` - a separate prototype, both operands are 4-bit,
the product is computed via `__builtin_amdgcn_sdot8` (`v_dot8_i32_i4`). The operand layout
is deliberately the same as in the AWQ production path: the weights already lie as `[N, K/8]`
packed in groups of 8 nibbles into `int32`, i.e. **along K it is exactly what the product needs,
with no repacking**. Scales are handled properly: int32 is reduced
within a group (128 values along K), then converted to float and multiplied by
the row and group scales.

Correctness is checked in the test machine itself - 12 random elements against
a direct computation with nibble unpacking. All numbers given here were taken on
the kernel that passes this check.

### Path from 9.63 to 28.4 TOPS

| step | TOPS | what was done |
|---|---:|---|
| first version | 9.63 | tile 64×64, microtile 4×4, LDS without padding |
| +1 word of row padding in LDS | **23.13** | a row had exactly 16 words; neighboring rows were shifted by 16 of the 32 banks, so 32 lanes hit TWO banks - a 16-fold conflict |
| several groups per load | 23.56 | half as many barriers; the gain is small, so barriers were not the bottleneck |
| **strided microtile** | **28.38** | with a contiguous microtile, neighboring lanes read rows with a stride of 4, and banks repeat every eight - a twofold conflict remained. Neighboring lanes now take NEIGHBORING rows |

So that is 2.9× the initial version, and both steps concern the LDS layout, not
arithmetic.

### Stability across shapes (GPU 0, RX 6800, 1600 MHz)

| shape M×K×N | int4, our prototype | hipBLASLt fp16 | ratio |
|---|---:|---:|---:|
| 2048×5120×17408 | 28.38 | 20.22 | **×1.40** |
| 2048×8704×5120 | 28.52 | 19.49 | **×1.46** |
| 512×5120×17408 | 28.23 | 19.23 | **×1.47** |
| 8192×5120×17408 | 28.57 | - | - |

Efficiency relative to the int4 peak (98.30 TOPS at 1600 MHz) is **29%**, i.e. there is still headroom
to spare: hipBLASLt holds 82% of its own peak.

⚠️ **So far this is only multiplication speed.** No end-to-end gain follows from this:
in the production path, activation quantization to 4 bits is added before each multiplication call,
and, most importantly, it is not studied what 4-bit ACTIVATIONS do to quality. Our rejection of
W4A4 in attention (30.08) does not carry over here:
that concerned the product Q·K, not the activations of linear layers.

### Efficiency proof: five layouts, and the limit turned out to be in LDS

Next come attempts to raise 29 TOPS. All variants compute THE SAME and pass the same
correctness check; only the layout and access differ.

| variant | what was changed | TOPS |
|---|---|---:|
| **v1** | row-major LDS `[row][word]`, padding +1, strided microtile | **29.07** |
| v2 | `[word][row]`, contiguous microtile, scalar reads | 15.07 |
| v3 | the same, but EXPLICIT `ds_read_b128` | 14.47 |
| v3′ | v3 with the corrected order of the fetch | 6.87 |
| v4 | v1 + prefetching of the operands into registers | 26.07 |
| v5 | v1, but reads in PAIRS of words (`ds_read_b64`) | 29.04 |

**What follows from this.**

*Wide reads and conflict-freedom are mutually exclusive (v2, v3).* To take
four words with one instruction, the microtile must be contiguous - and then
neighboring lanes read with a stride, and banks repeat. In v3 the
`ds_read_b128` instructions were indeed issued (verified in the machine code), and still twice as
slow.

*Two desirable traversal orders are also mutually exclusive (v3′).* When the
fastest-changing index is the word, the reads from GLOBAL memory are contiguous, but the writes to LDS
hit one bank; when it is the row, it is the reverse. The "fix" of the order dropped
the speed fourfold.

*Prefetching hurts (v4).* Eight extra registers cut
occupancy, and the compiler already schedules the reads ahead.

### Where the limit really is: diagnostics without LDS

Measurement of the instruction mix in the hot block (ceiling by density = share of
multiplications × 92.58 TOPS):

| variant | instructions | multiplications | density | ceiling | measured | from ceiling |
|---|---:|---:|---:|---:|---:|---:|
| v1 | 47 | 16 | 34.0% | 31.5 | 29.07 | **92%** |
| v5 | 63 | 32 | 50.8% | 47.0 | 29.04 | 62% |
| v4 | 36 | 16 | 44.4% | 41.1 | 26.07 | 63% |
| v3 | 36 | 16 | 44.4% | 41.1 | 14.47 | 35% |

Variant 1 is limited by its own density (92% of it). Variant 5 raised
the density from 34% to 51% and the ceiling from 31.5 to 47.0, but the speed did NOT change.
So behind the density stands a second limit.

**It was found with a diagnostic kernel**, in which the operands are loaded once before the loop,
so only the multiplications themselves remain inside (it computes incorrectly, this is a measurement only):

```
DIAGNOSTIC without LDS: 5.710 ms, 63.93 TOPS   (versus 29.06 for the real one)
```

So **the path through local memory costs 2.2×**, and it is that, not the multiplication,
global memory or occupancy, that holds the kernel back. Moreover, the number of instructions
LDS is irrelevant - v5 halved it without any effect - so it is about
the data volume or the latency.

The consequence for further work: the arithmetic PER BYTE from LDS must be raised, that is,
to increase the microtile. The obstacle is known and measured: 8×8 needs 251
registers (64 integer accumulators + 64 float accumulators), which gives an occupancy of 4 waves
instead of 10.

### ⚠️ CORRECTION: the limit is not in the LDS crossbar but in waiting for the fetch

Above I wrote that the kernel is held back by the LDS crossbar, and cited a diagnostic kernel
without accesses to LDS (63.93 versus 29.06). **The diagnostic was wrong**: together with the
LDS reads, it also removed ALL the fetch from global memory, that is, it measured
the sum of two causes, and I attributed everything to one of them.

An honest experiment keeps the fetch and the barriers in place and removes only the LDS reads
in the inner loop:

| experiment | TOPS |
|---|---:|
| D1: no LDS reads and no fetch | 63.95 |
| **D2: fetch IS present, no LDS reads** | **30.60** |
| working kernel | 29.06 |

Removing ALL LDS reads gives only +5%. So the crossbar is irrelevant.

Two further probes clarified what exactly costs the time:

* **not the volume of global traffic.** A 128×128 tile with a 4×4 microtile and 1024
  threads halves the repeated reads - and gives 24.66, i.e. worse;
* **but the waiting.** Double-buffering of the LDS with prefetching the
  next tile into registers gave **31.37 TOPS** versus 29.07.

This also removes my earlier explanation of why variants 5 and 6
(paired reads and exchange via DPP) did not help: they reduced the work where there was little of it
anyway.

### Summary of the W4A4 prototype

| shape M×K×N | v1 (before) | **v8, double buffer** | hipBLASLt fp16 | ratio |
|---|---:|---:|---:|---:|
| 2048×5120×17408 | 29.07 | **31.37** | 20.22 | ×1.55 |
| 2048×8704×5120 | 28.52 | **31.77** | 19.49 | ×1.63 |
| 512×5120×17408 | 28.23 | **30.95** | 19.23 | ×1.61 |
| 8192×5120×17408 | 28.57 | **31.52** | - | - |

Correctness of each variant is checked against a direct computation (12 random
elements) in the test machine itself.

Efficiency relative to the int4 peak (98.30 TOPS at 1600 MHz) is **32%**. The next target
follows from D1: without the fetch the same kernel gives 63.95, so the headroom is still
about twice, and it must be sought in the path "global memory -> LDS", not in
the arithmetic or the LDS reads.

### Work on the fetch: 29.1 -> 37.3 TOPS

When it became clear that the path "global memory -> LDS" is what costs time, the next
steps went there, and each gave a gain, unlike all the attempts to touch
the inner loop.

| step | TOPS | what was done |
|---|---:|---|
| v1 | 29.07 | the best that could be reached by corrections of the inner loop |
| v8 | 31.37 | double buffer of LDS + prefetching the next tile into registers |
| v9 | 35.74 | WIDE global reads: one 128-bit instead of four separate ones; tile 128×64, microtile 8×4 |
| v10 | 36.64 | ONE barrier per group instead of two (with double buffering the second one is superfluous) |
| **v11** | **37.14** | two groups per fetch |

In total from the first working version - **3.9×** (9.63 -> 37.3).

| shape M×K×N | v11 | hipBLASLt fp16 | ratio |
|---|---:|---:|---:|
| 2048×5120×17408 | 37.14 | 20.22 | **×1.84** |
| 2048×8704×5120 | 36.26 | 19.49 | ×1.86 |
| 512×5120×17408 | 36.65 | 19.23 | ×1.91 |
| 8192×5120×17408 | 37.30 | - | - |

Efficiency relative to the int4 peak - **38%** (versus 82% for hipBLASLt relative to its own).

⚠️ **Variant 11 first computed INCORRECTLY, and the built-in
check caught it.** The buffer index stayed `g & 1`, while `g` now grows by two,
so it was always zero, and the kernel read a stale buffer. The speed at that point was the
same (37.25 versus 37.14 after the fix), because reading stale data costs
exactly as much. That is why the test machine checks each variant against a direct computation: without
it, the error would have passed unnoticed and entered the report as a gain.

⚠️ The winner's occupancy is only 6 waves per SIMD at 180 registers, and it is still
the fastest. After prefetching appeared, occupancy stopped
deciding: the latency is now hidden by the pipeline, not by a reserve of waves.

## 01.09 - why only 37 TOPS: an investigation by three subagents, and the answer 50

The question "why 38% of the peak" was assigned to three lines of inquiry at once: static analysis
of the machine code, external sources about others' kernels, and our own measurements on free
cards (the production server was deliberately stopped).

### What the external source gave: 100% of the peak is structurally unreachable

| precision | RX 6800 peak | taken by libraries | share |
|---|---:|---:|---:|
| fp16 | 24.58 | 20.2-20.6 (hipBLASLt) | 82-84% |
| int8 | 49.15 | 25-31 (rocBLAS) | 51-63% |
| int4 | 98.30 | NO published kernels exist | - |

The cause is architectural: on CDNA one `MFMA` occupies the matrix pipeline for 16-32
cycles, and during all that time the issue port is free for reads and address arithmetic.
On RDNA2 `v_dot8_i32_i4` executes in exactly ONE cycle, so to reach the peak,
the SIMD must issue exactly the multiplications and nothing else. Every read or
address increment takes a cycle.

⚠️ The int8 numbers for rocBLAS were given by a subagent from general references to
repositories, without a concrete measurement. A guideline, not a fact.

### What the static analysis gave: density 53%

In the hot block of variant 11, for every 32 `v_dot8_i32_i4` there are 28 auxiliary
instructions - 12 `ds_read_b32`, 11 `s_waitcnt lgkmcnt`, the rest address
arithmetic. The density ceiling is 49.4 TOPS, and idle time on
LDS latency at an occupancy of 4 waves cuts it further.

### What the measurements gave: the culprit is the GROUP SCALES

The most valuable finding came from isolating the factors:

| kernel state | TOPS |
|---|---:|
| as before (scales present, loop not unrolled) | 36.70 |
| with scales, loop unrolled | 64.40 |
| **without scales**, loop not unrolled | **73.22** |
| without scales, unrolled | 93.27 (full peak) |

The cause: `As` and `Bs` were read from GLOBAL memory right in the epilogue of each
group - 8+4 reads per thread at full latency, and the conversion of the accumulators
depends on them. Tiles A and B we fetched into LDS, while the scales -
did not.

The measurements also ruled out two suspicions: the memory bandwidth is used at 45%
(not the limit), and higher occupancy does not help at all
(`waves_per_eu` from 1 to 4 gives the same 37.2-37.4).

### Fix: scales also in LDS

Variant 12 fetches the scales of a pair of groups into LDS together with the tiles (128+64 values
versus 256x12 separate reads), with the same double buffering.

| shape M×K×N | v11 | **v12** | hipBLASLt fp16 | ratio |
|---|---:|---:|---:|---:|
| 2048×5120×17408 | 37.20 | **50.05** | 20.22 | **×2.48** |
| 2048×8704×5120 | 36.26 | **50.11** | 19.49 | **×2.57** |
| 512×5120×17408 | 36.65 | **48.14** | 19.23 | **×2.50** |

**51% of the int4 peak** - that is exactly the share that AMD libraries take for
int8. From the first working version - 5.2× (9.63 -> 50.1).

⚠️ Variant 12 first gave 51.25 TOPS and computed INCORRECTLY: the insertion
of the scale fetch was not applied because of a template mismatch, and the kernel
read the scales of the first pair of groups for all forty. The built-in
check caught it. This is already the SECOND such case in the session, and both times the incorrect kernel
was not slower than the correct one.

### Loop unrolling: tested and rejected, 52.1 TOPS by another route

Factor isolation suggested that after the scales the most gain comes from unrolling
of the inner loop (in the diagnostic kernel 36.7 -> 64.4). On the real kernel
a sweep of the multiplier showed the opposite:

| multiplier | VGPR | TOPS |
|---:|---:|---:|
| **1** | **136** | **50.09** |
| 2 | 148 | 49.33 |
| 4 | 172 | 48.60 |
| 8 | 220 | 46.23 |
| 16 | 148 | 35.08 |

The discrepancy is explained simply: the diagnostic kernel has no LDS accesses, so
unrolling only removes the loop overhead and costs nothing. In the
real kernel each unrolled iteration holds one more set of LDS addresses and
the read values.

**But the goal of unrolling - raising the share of useful instructions - is correct**, and
it was achieved differently: not by repeating the body, but by reducing the number of
instructions in it.

| variant | LDS reads per word | TOPS |
|---|---:|---:|
| v12 (per word) | 12 | 50.03 |
| **v13 (in pairs, `ds_read_b64`)** | **6** | **52.12** |
| v14 (in fours, `ds_read_b128`) | 3 | 47.70 |

Fours lose: twelve four-word operands hold too many
registers. The optimum is on pairs.

⚠️ **The same technique in variant 5 gave NOTHING** (29.04 versus 29.07). Then
the group scales were the bottleneck, and the density of instructions had no effect on
anything. This is a general rule: **a negative result is valid only for the
bottleneck under which it was obtained**, and after the limit shifts, the techniques should be
re-measured.

Summary over three shapes: 52.08 / 52.00 TOPS, i.e. **×2.58 relative to hipBLASLt
fp16** and **53% of the int4 peak**. From the first working version - 5.4×.

## 01.09 - W4A4 in the production format and integration into vLLM

### Two discrepancies with the production format, both resolved

**Nibble order.** The production weights are laid out with the exllama permutation
`[0,2,4,6,1,3,5,7]`, while the prototype computed the sequential order. It turned out that
nothing needs to be repacked: `v_dot8` sums all eight positions, so
it is enough to pack the ACTIVATIONS in the same order. The cost is zero.

**Zero points.** The production weights are asymmetric, the nibbles are unsigned. Resolved
via `v_dot8_u32_u4` (available on gfx1030) and an identity, where the activation
`x = (a' - 8)*sa`, and the weight `W = (q - zp)*sw`:

```
S x*W = sa*sw*[ udot8(a', q) - zp*Sa' + (8*zp*G - 8*Sq) ]
```

The last term does NOT depend on the row, so its whole sum over groups
collapses into one vector of length N, computed once when the weights are loaded:
`D[n] = S_g sw*(8*zp*G - 8*Sq)`, and in the kernel what remains is `C = sa*(F + D)`. This
removed a whole array from LDS and SPED UP the kernel: 48.86 -> 50.65 TOPS.

| kernel | TOPS | vs hipBLASLt fp16 |
|---|---:|---:|
| prototype, symmetric weights | 52.1 | ×2.58 |
| **production format, asymmetric** | **50.65** | **×2.50** |

### Activation quantization: 2.4%

The first version computed the group sums via `atomicAdd` on every word - 1.3
million atomic additions, 27 GB/s instead of 500, an overhead of 13.2%. When each thread
started taking the WHOLE group and writing the sum in a single store: **0.179 ms versus 7.2 ms
of multiplication, i.e. 2.4%**.

### Integration

* `vllm/model_executor/kernels/linear/mixed_precision/w4a4/` - the extension
  is built on the first call via `torch.utils.cpp_extension.load`, without
  rebuilding all of vLLM;
* the correction `D` is computed in `process_weights_after_loading`;
* it is enabled by `VLLM_ROCM_W4A4` - this is a THRESHOLD on the number of tokens: in decode
  there is no gain, because there the limit is not arithmetic but reading the weights.

⚠️ **The first launch attempt failed not on the computation but on tracing.** The branch
called the extension directly from inside the region compiled by torch, and failed in
`_dummy_run`. The existing path is wrapped in `direct_register_custom_op` precisely for
this reason; done the same way (`torch.ops.vllm.w4a4_apply` with a fake
implementation for tracing).

### Correctness

Against the reference with QUANTIZED activations the relative error is **0.000168** - the kernel
computes what it should. Against the fp16 reference - **13.4%** on random data, and this is
no longer an error but the price of four bits in the activations. Therefore it is not this
measurement that decides, but perplexity.

### End-to-end measurement of W4A4 on 9B: the speed is there, the quality is broken

Test machine 9B-AWQ, TP=2, context window 32768, chunk 8192, both branches in one run:

| prompt | baseline | W4A4 | difference |
|---:|---:|---:|---:|
| 2 390 | 1791.5 | **3153.2** | **+76.0%** |
| 8 763 | 1720.8 | **2759.6** | +60.4% |
| 18 148 | 1599.2 | **2451.4** | +53.3% |

That is, ×2.5 on the multiplication itself turns into +53…+76% end-to-end - exactly
as much as should be expected given the share of linear layers in the prefill stage.

**But the text is corrupted**: "Probytsivlialoseservnorsnbsrrrrrr" instead of a coherent
answer.

⚠️ Here an important circumstance matters: the prompt of that check has about 20 tokens,
that is, BELOW the enabling threshold of 256. The W4A4 path should not have been engaged on it
at all. So this is not simply coarse quantization - something corrupts the state. Post-mortem:
leave the buffer registration in place, raise the threshold to an unreachable value and see whether
the text recovers.

### Cause: the symbolic shape froze the branching in the graph

The threshold post-mortem confirmed the suspicion: at `VLLM_ROCM_W4A4=100000000` (that is, the path
is unreachable, but the buffer `w4a4_d` is still registered) the text was flawless -
"Kyiv. According to the Constitution of Ukraine…". At `256`, garbage. So the culprit is not
the weight preparation at loading, but the kernel call itself.

The enabling condition was in `apply_weights`:

```python
if ... and x_2d.shape[0] >= envs.VLLM_ROCM_W4A4:
    return torch.ops.vllm.w4a4_apply(...)
```

`apply_weights` is **traced** by `torch.compile`, and `x_2d.shape[0]` under
dynamic shapes is a symbolic quantity. A comparison of a symbol with a number
is evaluated ONCE, during tracing, on the shape with which the graph was built
(warm-up runs with a long prompt), and it freezes in the graph as a constant. Then the graph
executes for any length - and the twenty-token request also goes through
the four-bit activations, for which it was not designed.

**Rule.** In a traced function one must not branch on the shape of the input if
the branch has to act at run time. Either the threshold is checked INSIDE
the operation itself (it is opaque to the tracer), or the shape is marked
as static. The first option was chosen:

```python
def _w4a4_apply_impl(x_2d, w_q, w_s, w_zp, w_d, cu_count, group_size):
    if x_2d.shape[0] < envs.VLLM_ROCM_W4A4:
        return _rdna_hybrid_w4a16_apply_impl(...)   # fallback
    ...
```

In `apply_weights` only static conditions remain: the environment variable, the presence
of the quantization zero points, the buffer `w4a4_d`, the fp16 type, group 128.

This is already the FOURTH consecutive tracing trap in this same function (a direct call to
the extension, `is_current_stream_capturing`, `cpp_extension.load` in the hot
path, and now the shape). All four have one nature: `apply_weights` looks
like an ordinary method, but in fact it is the body of the graph.

### End-to-end measurement after the fix

The same test machine, both branches in one run, the texts on the short prompt
match character for character:

| prompt | baseline | W4A4 | difference |
|---:|---:|---:|---:|
| 2 390 | 1787.8 | **3171.2** | **+77.4%** |
| 8 763 | 1722.8 | **2771.8** | +60.9% |
| 18 148 | 1596.7 | **2450.9** | +53.5% |

The linear part of the fit: 1882 -> **3075 tokens/s**, i.e. where the linear
layers live, the gain is 1.63×. The quadratic term (attention) has hardly changed
(5.12e-09 versus 4.72e-09) - and was not supposed to.

The speed is now confirmed, but the match of texts is still NOT proof of quality: the sample
has ~20 tokens, i.e. it goes through the fallback. Perplexity on a long prompt decides
(12288 tokens), where the kernel really works.

### Perplexity: W4A4 destroys the model

Test machine 9B-AWQ, TP=2, the same text for both branches (the comparison is paired by
construction), 8 763 tokens:

| position range | baseline | W4A4 |
|---|---:|---:|
| 0-512 | 8.62 | 187.25 |
| 512-2048 | 7.74 | 184.15 |
| 2048-4096 | 5.86 | 141.34 |
| 4096-8192 | 6.54 | 168.56 |
| **whole** | **6.70** | **168.30** |

The text sample on a prompt of 5 430 tokens (that is, with the kernel enabled) this
confirms: the baseline answers to the point, and W4A4 literally retells the background of the prompt
in circles.

**This is not the price of four bits, but the failure of the scheme.** Published W4A4 recipes
(QuaRot, Atom, SpinQuant) pay single-digit percentages, not twenty-five
times. So either the activation quantization scheme is unsuitable, or the implementation has
an error.

⚠️ Before reworking the kernel, the measurement tool must be separated from the phenomenon.
Suspicion: the scale is taken for the WHOLE ROW (`quant_rows`: `sa = max|x|/7` over all
K = 5120 values). Transformer activations have outliers on individual channels, and
one such outlier raises `sa` so much that the remaining values fall into the zero-to-second
level. The weights have the scale set per group of 128 - the activations have one per
row.

A measurement that will resolve this: `VLLM_ROCM_W4A4_SIM` - the same quantization by means of
PyTorch with immediate dequantization, after which the ORDINARY W4A16 path performs the multiplication.
The kernel itself is not engaged, so:

* if the "per row" substitution also gives ~168 - the kernel computes correctly, the scheme is to blame;
* if the substitution gives ~7 and the kernel 168 - there is an error in the kernel;
* the "per group 128" substitution immediately shows whether the transition to
  group scales is worth the effort.

### Fixed following the subagent's review

The review of the integration (agy, gemini-3.7-flash-high) gave six remarks; four
were accepted, two were rejected.

Accepted:

* **the group must be exactly 128.** In the preparation of `w4a4_d` `_g = 128` is hard-coded, and
  `w_s_skinny` has the shape `[N, K//group_size]` - with a group of 32 or 64 the shapes
  would not match and loading would fail.
* **K must be a multiple of 256.** The kernel processes groups in PAIRS (`g += 2`) and
  unconditionally reads group `g+1`; with an odd number of groups the last step would go
  beyond the array. On the current models this holds (27B: 5120 / 8704 / 2560;
  9B: 4096 / 6144 / 2048), but this is a coincidence, not a guarantee.
  Both conditions are checked at LOAD time: if the shape does not fit, the buffer
  `w4a4_d` is simply not created, and the static condition in `apply_weights` itself
  sends the layer to the ordinary path.
* **empty batch.** A launch with a grid of 0 returns `hipErrorInvalidValue`;
  an early exit was added in both wrappers.
* **operand checks.** `gemm_w4a4` accepted anything; added
  `TORCH_CHECK` for types, contiguity and lengths.

Rejected:

* "hard-coded `--offload-arch=gfx1030`" - the whole fork is exactly for gfx1030;
* "`ext is None` will give an `AttributeError`" - formally so, and a fallback was added, but
  the case is unreachable: the buffer `w4a4_d` is created only where the extension has already
  been built, in the same process.

### Post-mortem: the scheme is to blame, not the kernel

The substitution with PyTorch (`VLLM_ROCM_W4A4_SIM`) finally separated the instrument from the phenomenon:

| branch | perplexity | sample |
|---|---:|---|
| without quantization | **6.656** | a meaningful answer |
| scale per ROW (as in the kernel) | **168.735** | "what-is-it, what-is-it, what-is-it…" |
| scale per GROUP 128 | **8.149** | meaningful, with repetitions |

**The kernel computes correctly.** The per-row substitution gave 168.735, the kernel itself 168.301;
the discrepancy is 0.26%, i.e. within the difference of the order of operations. The hypothesis "error in the
kernel" was closed by measurement, not by reviewing the code.

**The scale over the whole row is to blame.** One channel outlier among 5 120 values
raises `sa = max|x|/7` so much that the rest falls into the lowest levels, the first and second of
sixteen. The transition to a group of 128 (the same unit as for the weights) reduces
the perplexity from 168 to 8.15 - twenty times.

⚠️ But 8.149 versus 6.656 is **+22.4%**, and for production this is not enough: for
comparison, int4-KV cost 0.4%. So the group scales move W4A4 from
"destroyed" to "expensive", and not to "ready".

The next step is cheap and does not require the kernel: the same substitution, but selectively by
layer types. In transformers the channel outliers are concentrated at the inputs of `down_proj`
and `o_proj` (exactly `RowParallelLinear` in vLLM), whereas `qkv` and `gate_up`
take as input the output of normalization, which behaves much more calmly. If
the overhead lives exactly there, then the W4A4 path can be given to only half of the layers - and
keep most of the gain for a small part of the price.

### Cost by layer type

The same substitution, but selectively (`VLLM_ROCM_W4A4_SIM` 3 and 4):

| what is quantized, scale per group | perplexity | versus baseline 6.656 |
|---|---:|---:|
| nothing | 6.656 | - |
| all linear layers | 8.149 | +22.4% |
| only `qkv` and `gate_up` | **7.007** | **+5.3%** |
| only `down_proj` and `o_proj` | 7.393 | +11.1% |

The outliers indeed sit at the inputs of `down_proj` and `o_proj` (in vLLM this is exactly
`RowParallelLinear`): they cost twice as much as the rest, although they carry only
35% of the multiplications (by parameters: `qkv` 26.2 million + `gate_up` 178.3 million versus
`o_proj` 21.0 million + `down` 89.1 million). Together the cost is larger than the sum of the parts -
the layer errors compound.

Hence the switch `VLLM_ROCM_W4A4_SKIP_ROW`: do not admit W4A4 into these two layers.
Coverage falls from 100% to 65% of the multiplications, but the quality cost goes from +22.4% to +5.3%.

### Occupancy: not the limit, and this is proven

Measurement `~/vllm-bench/occ-sweep.hip` (the correctness of each variant is checked against
a direct computation, error ~1.7e-07):

| variant | LDS per block | blocks/CU | waves/SIMD | TOPS |
|---|---:|---:|---:|---:|
| current (double buffers, padding) | 55 296 | 1 | 2.0 | 52.1 |
| **single sA** | 36 864 | 1 | 2.0 | **54.8** |
| without row padding | 52 224 | 1 | 2.0 | 11.2 |
| both single | 27 648 | **2** | **4.0** | 32.8 |

**Doubling the occupancy makes it worse by 37%.** So the hypothesis "there are not enough waves"
is closed, and together with it the entire basis for direct loading into LDS
(`buffer_load ... lds`): it frees registers, and registers are not the limit anyway
(148 while the ceiling would allow six waves).

**A single buffer for sA gives +5.2%** (54.71-54.83 versus 51.97-52.11 in three
runs, spread 0.15%) - and this is NOT due to occupancy, it did not change. The gain
comes from simpler addressing: the term `cur*BM*34` disappears in every read of sA,
146 registers instead of 148.

**Row padding must never be removed**: 11.2 versus 52.1, that is
bank conflicts cost more than everything else taken together.

### Kernel with group scales: summary

Production format (unsigned nibbles, zero points), M=2048 K=5120 N=17408:

| kernel | TOPS | versus hipBLASLt fp16 (20.2) |
|---|---:|---:|
| scale per row, double buffers | 50.5 | ×2.50 |
| scale per group, double buffers | 46.8 | ×2.32 |
| **scale per group + single sA** | **49.3** | **×2.44** |

That is, the quality fix costs 2.5% of the speed, not 7.3%: the single sA
recovers most of what was lost.

The arithmetic changed as follows. The activation scale is no longer factored out of the parentheses,
so the reduced vector `D[n]` decomposes into a correction per group:

```
fout += sa[m][g] * sw[n][g] * (udot8(a',q) - zp[n][g]*Sa'[m][g] + E[n][g])
E[n][g] = 8*(G*zp[n][g] - Sq[n][g])
```

`E` is an INTEGER within ±15360 (zp ≤ 15, Sq ≤ 128·15), so it is stored as
int16: exact and twice as cheap as float. The overhead in weight memory is 3.1%.

The activation quantizer was rewritten to **one wave per pair (row, group)**:
a lane reads four adjacent values, the wave covers exactly 128 = 256 contiguous
bytes, the maximum is reduced by exchange between lanes without shared memory, and packs
the first half of the wave (sixteen lanes, one word each).

⚠️ When checking against fp16, the `exllama` permutation is mandatory: the K axis in
the unpacked weights runs in the order (word, position), not the natural one. Without
the permutation the error looks like 94.5% instead of the true 17.9%. I got caught on this
and almost declared the kernel broken for the second time.

### End-to-end measurement of the integrated version

Test machine 9B-AWQ, TP=2, context window 32768, chunk 4096, all three branches in one run:

| branch | 2 390 | 8 763 | 18 148 | linear part | perplexity |
|---|---:|---:|---:|---:|---:|
| baseline W4A16 | 1795 | 1732 | 1610 | 1886 | **6.675** |
| W4A4, all layers | **3186** | **2855** | **2504** | 3265 | 8.003 |
| W4A4, without `down`/`o` | 2570 | 2377 | 2140 | 2653 | **7.089** |

Gain: +77.5 / +64.8 / +55.5% for all layers and +43.2 / +37.2 / +32.9% with
`down_proj` and `o_proj` disabled. The linear part of the fit grows by 1.73 and
1.41 times, respectively.

**The kernel confirmed the prediction of the substitution.** The substitution gave 8.149 and 7.007,
the kernel gave 8.003 and 7.089 - a discrepancy of 1.8% and 1.2%, i.e. the instrument built
before the kernel was written correctly predicted its behavior. This closes the question
about the integration: it does exactly what was intended.

**Off in production.** The cheapest variant costs +6.2% perplexity, whereas
the switch of KV to int4 at the time cost 0.4%. The project has a documented
sensitivity to the quality of Ukrainian generation, and an overhead of this size would
surely worsen it. The default value is `VLLM_ROCM_W4A4=0`; enabling is a deliberate
decision for a task where precisely the prefill matters. The status and next steps are
in `docs/plan-w4a4.md`.

### The Hadamard rotation removes almost all of the overhead

The substitution with rotation within the group (`VLLM_ROCM_W4A4_SIM` 5 and 6): the activations
are rotated, quantized and rotated back, `q(xH)·H^T`, while the weight stays
as is. This shows the PURE contribution of the rotation on the activation side - the baseline 6.656 already
contains 4-bit weights.

| branch | perplexity | versus baseline |
|---|---:|---:|
| per group, all layers | 8.149 | +22.4% |
| **Hadamard + per group, all layers** | **6.915** | **+3.9%** |
| per group, without `down`/`o` | 7.007 | +5.3% |
| **Hadamard + per group, without `down`/`o`** | **6.767** | **+1.7%** |

The rotation reduces the cost 5.7 times on all layers and 3.1 times on the subset.
This is expected: the Hadamard transform spreads the channel outliers over the whole group,
so the group maximum falls, and with it the quantization step.

⚠️ **This is an optimistic bound, not a result.** In the substitution `x'` comes out
16-bit, i.e. the multiplication is still W4A16 - there is no speed-up here at all. For
the four-bit activations to really enter the product, the weight must be kept in
the INVERTED basis: `y = q(xH)·(WH)^T`. So requantization of the weights is needed, and
it will add its own error - in particular because the AWQ scale selection will disappear.

The next measurement is precisely about this: invert and requantize the weights at loading,
and leave the activations 16-bit. If this action alone costs more than +1.7%, then
the rotation gives nothing compared with the simple `SKIP_ROW` switch.

⚠️ A trap on which the first run did not start at all: the Hadamard matrix
was built on the CPU and copied to the card at the first call, and the first
call fell on CAPTURING OF GRAPHS - `Cannot copy between CPU and CUDA tensors
during CUDA graph capture`. Tellingly, the production kernel did not have this trap: it has a threshold on batch size,
and the capture runs on 1-2 tokens, i.e. below
the threshold. The substitution, however, has no threshold. Fixed by building entirely on the card by
the Sylvester identity `H[a][b] = (-1)^popcount(a & b)` plus a cache warm-up in
`process_weights_after_loading`.

### The rotation for real: a dead end

The rotation is actually implemented - the weights are rotated by the Hadamard transform within
the group and requantized at loading (`VLLM_ROCM_W4A4_ROT`),
the activations are rotated before the multiplication. Three branches on the test machine 9B-AWQ:

| branch | prefill 2 390 | 8 763 | perplexity |
|---|---:|---:|---:|
| baseline | 1796 | 1727 | **6.651** |
| weight rotation only, activations fp16 | 1680 | 1625 | **7.020** |

**The requantization of the weights itself costs +5.6% perplexity** - almost as much as
the whole simple variant without rotation with `down_proj`/`o_proj` disabled
(7.089, i.e. +6.2%). Plus, the rotation of the activations takes another ~6% of the prefill.

The reason is clear: in the substitution the weight remained quantized in the ORIGINAL basis, with
the scales selected by AWQ. A real rotation destroys this selection - one has to
requantize, and our requantization is simple (RTN by the minimum and maximum
of the group). QuaRot at this point has GPTQ in the inverted basis, i.e. a selection with
calibration on data. This is a separate large project, and without it the rotation does not
give anything.

The synthetic estimate predicted this: the overhead of the rotation and requantization
equaled 9.91%, while the 4-bit weight itself costs 10.07%. That is,
requantization doubles the weight error - and the gain on the activation side
(21.02% -> 12.32%) is eaten away.

The full inverted W4A4 confirmed this definitively:

| variant | prefill 2 390 | 8 763 | perplexity |
|---|---:|---:|---:|
| baseline W4A16 | 1796 | 1727 | 6.651 |
| W4A4 all layers, without rotation | 3186 | 2855 | 8.003 |
| **W4A4 without `down`/`o`, without rotation** | 2570 | 2377 | **7.089** |
| weight rotation only, activations fp16 | 1680 | 1625 | 7.020 |
| rotation + W4A4 all layers | 2698 | 2566 | 7.449 |

The inverted variant gives WORSE quality (7.449 versus 7.089) at almost the same
speed (2698 versus 2570). That is, it loses to the simple `SKIP_ROW` switch
on both measures at once.

**Conclusion: the Hadamard rotation for W4A4 is closed.** The practical path lies not
through rotation, but through EIGHT bits in the activations, where outliers simply have
nothing to spoil it with: 256 levels instead of 16.

## 02.09 - W4A8 for linear layers

After the 4-bit activations proved too costly in quality (see
above), the natural next step is eight bits. There outliers simply have nothing
to spoil: 256 levels instead of 16.

### Signed activations remove the correction

The original design took unsigned activations with an offset of +128 and `v_dot4_u32_u8`.
Then a term `128·(G·zp − Sq)` appears in the layout, which has to be
stored for each pair (column, group) - about 195 MiB per card for 27B.

Signed activations do not need this. Instead we shift the WEIGHTS:
`q_s = q − 8`, `zp_s = zp − 8`, and then

```
Σ x·W = sa_g·sw_g·[ sdot4(a, q_s) − zp_s,g·Sa_g ]
```

where `a` is signed 8-bit (`sa = max|x|/127`), `Sa_g = Σ a_k` - the signed sum over
the group. **No correction on the weight side.** The offset by 8 is performed where we
rewrite the weight into LDS anyway.

⚠️ A trap into which I almost led the subagent: subtracting 8 from all bytes with one
32-bit word (`lo - 0x08080808`) must NOT be done: for nibbles smaller than 8
an inter-byte borrow arises. The subagent correctly rejected this and subtracted per each
nibble separately.

### Prototype numbers

| kernel | ms | TOPS | share of ceiling |
|---|---:|---:|---:|
| W4A4 (`v_dot8_u32_u4`, ceiling 92.58) | 7.39 | 49.38 | 53.3% |
| W4A8 unsigned (ceiling 46.46) | 14.60 | 25.00 | 53.8% |
| **W4A8 signed** | **14.40** | **25.33** | **54.5%** |
| hipBLASLt fp16 `torch.mm` | 18.07 | 20.21 | 87% of 23.21 |

The share of the ceiling is the same in both integer paths - that is, the implementation
is equally efficient, and the difference between them is exactly the difference in instruction ceilings.

The quantizer: **0.107 ms versus 14.40 - 0.73%** overhead (for the four-bit one
it is 2.4%, because there only half of the wave packs). The dequantization error is 2.04%.

The cost of eight bits versus fp16 on data with outliers ×60: **2.39%** versus 17.9%
for four bits. An independent check against the specification (a separate subagent that
did NOT see the implementation) gave 2.1-2.3% versus 17-21% and proved the integer
identity of the decomposition exactly, with zero difference.

### Integration

The kernels were added to the same extension as W4A4 (`w4a4_ext.hip`) - so as not to pay
for a second build at startup. The new constants are named `WORDS8` and `WORDS8_RAW`: in
the four-bit path `WORDS = GS/8`, while here the activations occupy a byte, so the number of words per
group is twice as large. ⚠️ The first build failed precisely on this: the copied kernel
picked up a foreign `WORDS` and got a division by zero.

The flag `VLLM_ROCM_W4A8` is a threshold in tokens. Unlike W4A4, here no
separate buffer is needed at loading, nor a switch for the layers with
outliers.

### End-to-end measurement of W4A8 on 9B

Test machine 9B-AWQ, TP=2, context window 32768, chunk 4096, both branches in one run:

| indicator | baseline W4A16 | W4A8 | change |
|---|---:|---:|---:|
| prefill 2 390 | 1785.9 | **2281.1** | **+27.7%** |
| prefill 8 763 | 1723.4 | **2121.0** | +23.1% |
| prefill 18 148 | 1601.5 | **1925.3** | +20.2% |
| linear part | 1877 | 2341 | **×1.25** |
| decode, empty context | 79.20 | 78.93 | −0.3% |
| **perplexity** | 6.6487 | **6.7029** | **+0.82%** |

Decode did not change - the fallback below the threshold works as intended (at one token
a 128×64 tile would be pointless).

**This is a fundamentally different trade-off from W4A4.** A comparison on the same test machine:

| path | prefill 2 390 | perplexity | cost |
|---|---:|---:|---|
| baseline | 1786 | 6.65 | - |
| W4A4 all layers | 3186 (+78%) | 8.00 | +20% perplexity |
| W4A4 without `down`/`o` | 2570 (+44%) | 7.09 | +6.2% |
| **W4A8** | 2281 (+28%) | 6.70 | **+0.82%** |

For reference: the switch of the KV cache to int4 cost 0.4% perplexity, and it was taken into
production. So W4A8 is the first integer path whose cost is of the same order.
The text in the sample matches the baseline character for character.

⚠️ An error found by the reviewer: in the static condition I wrote
`(w_q.shape[1] * 8) % 128 == 0`, forgetting that the weight is stored as `int8` of shape
`[N, K/2]`. The multiplier should have been 2, not 8, so the condition in fact checked
`K % 32` and was too lenient. On the current models this changed nothing
(all K are multiples of 128), but on another shape the kernel would go beyond the array.

### W4A8 on the PRODUCTION 27B

The configuration is production (window 163840, one stream, int4 cache, chunk 8192), changed
only `VLLM_ROCM_W4A8`:

| prompt | baseline | W4A8 | gain |
|---:|---:|---:|---:|
| 2 390 | 582.6 | **719.9** | **+23.6%** |
| 8 763 | 557.6 | 669.1 | +20.0% |
| 18 148 | 511.6 | 599.0 | +17.1% |
| 37 390 | 432.0 | 499.5 | +15.6% |
| 74 106 | 339.8 | **378.4** | +11.4% |
| linear part | 600 | 740 | ×1.23 |
| decode, empty context | 33.04 | 32.95 | −0.3% |
| decode, 32 thousand | 27.29 | 27.24 | −0.2% |
| by fit at 163840 | 223 | 238 | +6.7% |

The gain falls with the prompt length, and this is expected: at 74 thousand tokens attention
already takes 63-68% of the time, so ×1.23 on the linear part gives only +11% end-to-end.
On short prompts, where the linear layers dominate, the gain is full.

Decode did not change either on an empty context or at 32 thousand - the threshold
of enabling (256 tokens) works, and the decode step goes the old path.

⚠️ So W4A8 accelerates precisely the part that is the bottleneck on SHORT and
medium prompts. For a long context the next lever is the attention kernel
(list of experiments in `docs/attn-prefill-opportunities.md`).

### Quality of W4A8 on the production 27B and enabling

Three independent checks on the production model itself:

| check | baseline | W4A8 |
|---|---:|---:|
| perplexity (4 541 tokens of the log) | 3.7988 | **3.8009** (+0.055%) |
| fact retrieval in a context of 26 thousand characters | 14/16 | **14/16** |
| token-stream match of generation on 8 tasks | - | 3 of 8 identical, average shared prefix 60.5% |

⚠️ On 27B the cost turned out to be **fifteen times smaller** than on 9B (+0.055%
versus +0.82%). A larger model tolerates activation quantization better.

The divergence of generation is not a loss in itself: any numerical change sooner
or later shifts one token, and the texts then go on along different but equivalent
paths. Checked by hand: in the C++ code the divergence starts at the comment
"Fill the table" versus "Fill the DP table", in the HIP kernel both versions are valid,
the Ukrainian reasoning in both is coherent. There is no deterioration.

**Enabled in production** (`VLLM_ROCM_W4A8=256`, i.e. a threshold in tokens). Measured on
the live service before and after the restart:

| prompt | before | after | gain |
|---:|---:|---:|---:|
| 2 390 | 584.1 | **718.6** | +23.0% |
| 8 763 | 557.8 | 656.3 | +17.7% |
| 37 390 | 431.7 | **493.5** | +14.3% |
| linear part | 619 | 725 | ×1.17 |

The numbers match the A/B run performed before enabling (719.9 / 669.1 / 499.5), that is,
the service really runs in the mode that was measured.

⚠️ A trap at enabling, on which I spent an extra restart: the service is launched
by the chain `vllm-service.sh -> vllm-start-retry.sh -> run-vllm-qwen.sh`, and none of
them passes intermediate variables on. At first I put in the unit
`Environment=W4A8=256`, counting on `export VLLM_ROCM_W4A8=${W4A8:-256}` in
`run-int4-mtp.sh` - but that script does NOT launch the service. The unit came up, the path
remained disabled, and this could be seen only from the fact that the speed did not
change and the extension was never built. The unit must itself set
`VLLM_ROCM_W4A8`.

At the same time the prefill chunk 8192 (`BATCHTOK` in `run-vllm-qwen.sh`) also went into production,
measured earlier as +4.5…6.2%.

### Four experiments with the attention kernel: none helped

Test machine 9B-AWQ, window 131072, chunk 8192, each flag separately; with all
flags at zero the code matches the original bit for bit (control branch).

| branch | 8 192 | 32 768 | 65 536 | quadratic term |
|---|---:|---:|---:|---:|
| control | 1729.0 | 1369.4 | 1067.6 | 5.664e-09 |
| key tile 64 instead of 32 | −3.2% | −9.6% | **−14.6%** | 7.965e-09 |
| remove masking in inner tiles | −0.5% | +0.1% | −0.1% | 5.741e-09 |
| block balancing under the causal mask | −0.3% | +0.2% | +0.0% | 5.714e-09 |
| query scale in the prologue | −1.5% | −1.4% | −0.1% | 5.361e-09 |

**Tile 64 loses, and the loss is precisely in attention**: the quadratic term grew by 40%,
while the linear part did not change (1940 versus 1982 tokens/s). ⚠️ The explanation "spilled
into slow memory" is WRONG: in the compiled kernel `vgpr_spill_count` equals
zero and there is not a single access instruction to scratch. Both prefill kernels
sit exactly at the ceiling of 256 registers. The true mechanism is not clarified, and
it is not worth inventing it - it is enough that the direction is closed by measurement.

**The other three are within noise.** In particular the balancing of work groups gave
nothing: the causal imbalance is already balanced by the segmented softmax, the number
of segments, which scales with the context length.

⚠️ The estimates with which the subagent proposed these experiments (−10…14%, −2…4%, −5…8%,
−1…2%) were NOT confirmed by ANY. This is no reproach to the research: it honestly called them
estimates. This is one more confirmation that on this machine static analysis does not
replace measurement.

The variants file is saved as `~/vllm-bench/attn-variants/int4_per_token_head.py`,
the engine was returned to the original state.

## 03.09 - offloading the embedding table to RAM and the phantom of memory accounting

Goal: free video memory for a configuration with 4 streams, without losing
speed. Candidate - the embedding table `embed_tokens`: 1.18 GiB per rank,
from which a few rows are read per step. It can be kept in RAM and mapped
into the address space of the card (UVA), then reads go over the bus directly.

The standard vLLM offloading (`--cpu-offload-params`) does not reach here: `wrap_modules`
is called only for the decoder layers (`models/utils.py:812`). Therefore the hook
was added in `VocabParallelEmbedding.process_weights_after_loading`.

### The first measurement looked like a failure

| | weights | consumed | cache | tokens |
|---|---:|---:|---:|---:|
| without UVA | 8.00 GiB | 9.54 | 4.38 | 513 012 |
| with UVA | **6.82** | 9.27 | 4.62 | 544 019 |

The weights at loading fell by 1.18 GiB, while "consumed" only by 0.27. The remaining
0.91 GiB was taken by the "non-torch" counter. It looked as if the offloading gave nothing:
the memory is simply moved from one column to another.

### A trap of the instrument: a bimodal trace

At first the gain looked larger - 70 469 tokens. This turned out to be an artefact of the measurement.
Two branches with THE SAME arguments gave 513 012 and 473 550 tokens - 39 462
tokens of difference out of nothing.

A formula that settles the question (checked on nine launches with an accuracy of
0.03 GiB):

```
cache (GiB) = UTIL × 15.98 − «consumed (weights + non-torch)» − «activation peak»
```

"CUDAGraph memory" is not subtracted separately - it is already in the consumed.

⚠️ **Bimodal is precisely the SUM of these two terms, and not either of them.** How it
is split between the columns - by chance, and looking at one column is misleading:

| branch | weights | consumed | peak | **sum** | tokens |
|---|---:|---:|---:|---:|---:|
| vyvant-bazovyj | 8.00 | 9.52 | 1.28 | **10.80** | 513 012 |
| rozkyd-bez-1…3 | 8.00 | 9.52-9.53 | 1.26-1.28 | **10.78-10.81** | 513 012 |
| uva-bazovyj | 8.00 | 9.30 | **1.84** | **11.14** | 473 550 |
| vyvant-vyvant | 8.00 | 9.30 | **1.84** | **11.14** | 473 550 |
| avto-kontrol | 8.00 | **9.86** | 1.31 | **11.17** | 473 550 |
| uva-uva | 6.82 | 9.27 | 1.30 | 10.57 | 544 019 |
| komp-utl97 | 6.82 | 9.27 | 1.28 | 10.55 | 580 663 |

Two clusters - 10.78-10.81 and 11.14-11.17, a difference of 0.35 GiB ≈ 40 thousand tokens.
`uva-bazovyj` and `avto-kontrol` lie in one cluster, but the first has a peak of 1.84
at consumed 9.30, and the second - 9.86 at a peak of 1.31. The cache can be compared between branches
only at an equal SUM; adjacency in one queue does not save it from this.

Hence also the honest estimate of the offloading: 10.80 − 10.56 = **0.24 GiB** of 1.18,
physically freed. The rest is the phantom of accounting.

### Check: whether those 0.91 GiB are really occupied

Two ways to recover the memory, both under real load - prefill on
74 106 tokens and decode on a context of 32 thousand:

| branch | cache | over the window 262144 | verdict |
|---|---:|---:|---|
| without UVA (baseline) | 513 012 | 1.96× | - |
| UVA, counter alone | 544 019 | 2.08× | - |
| UVA + UTIL 0.97 | 580 663 | 2.21× | ✅ survived |
| **UVA + explicit cache 5.76 GiB** | **676 500** | **2.58×** | ✅ **survived** |

**Raising UTIL compensates nothing.** The gain of 36 644 tokens equals
0.313 GiB, while the additional budget from 0.95 -> 0.97 is 0.02 × 15.98 =
0.320 GiB. The match is 98%: UTIL simply spends the safety margin, and the same gain
would have been there without any offloading.

**Explicitly setting the cache compensates fully.** `--kv-cache-memory-bytes 6184752906`
gave 676 500 tokens - by 163 488 (+31.9%) more than the baseline - and the server withstood
the load. The speed did not change: 380.6 tokens/s of prefill at 74 thousand versus
392.0 for the baseline, decode 28.20 versus 27.02 (spread of the branches ±2%).

### Cause

`hipMemGetInfo` counts the mapping of host memory as occupied VIDEO memory, although
the pages remain in RAM. vLLM takes the budget from there:

```python
result.total_consumed = (
    result.before_create.free_memory - result.after_profile.free_memory
)                                          # vllm/utils/mem_utils.py
```

So it subtracts the same memory a second time.

### Fix

`register_uva_phantom_bytes()` in `mem_utils.py` accumulates phantom bytes, and
`memory_profiling` returns them into `total_consumed`. The size is NOT hard-coded as a constant -
the offloader measures it with the instrument: it reads `mem_get_info` before and after
the transfer and takes the difference between what should have been freed and what the driver
actually returned. Outside `VLLM_ROCM_EMBED_UVA` the counter is zero, and the accounting does not
change at all.

### Confirmation of the automatic accounting

`~/vllm-bench/queue-uva-avto.sh`, two branches at UTIL 0.95 and window 262144:

| branch | weights | consumed | peak | cache | tokens | load |
|---|---:|---:|---:|---:|---:|---|
| control (UVA disabled) | 8.00 | 9.86 | 1.31 | 4.02 | 473 550 | - |
| **auto (UVA + correction)** | **6.82** | **8.42** | 1.28 | **5.48** | **642 675** | ✅ survived |

The number was obtained WITHOUT `--kv-cache-memory-bytes`. The speed did not change at all:
prefill 394.7 tokens/s on 74 106 tokens versus 392.0 without offloading, decode
28.20 at 32 thousand versus 27.02.

⚠️ The instrument reported "the driver returned **0.00 GiB**": free memory according to
the driver did not increase by a single byte - the freeing of the weights and the mapping of
host memory cancel out exactly to zero. Because of this the correction could not be derived
from `mem_get_info` alone; an experiment with an explicitly set cache was needed, which
proved that the memory is indeed free.

Enabled by default in `~/models/mode-threads.sh` (`EMBEDUVA=1`, further into the unit as
`Environment=VLLM_ROCM_EMBED_UVA`). In the mode with MTP it remains disabled until
it is measured there separately.

## 03.09 - degeneration of long reasoning: what was refuted

The production service at 02:27 produced 11 thousand characters of reasoning, broke down into garbage
(hieroglyphs, "primary primary primary") and **gave no answer at all** - after
`</details>` zero characters.

### Instrument

`~/vllm-bench/degeneration.py` - three signs together, because the shape of the breakdown is different each time:
foreign script, the longest run of a repeated word in a row, **periodicity** (the share of
repeated 5-grams, `variety()` from `prompts.py`). Threshold: >3 / ≥5 / >0.05.

The probe is a Ukrainian poem (`zapyt-virsh.txt`), `t=1.0 top_p=0.95 top_k=20`,
8 seeds, ~10 min per branch without restarting the server. Healthy runs give
periodicity 0.003-0.037, the broken ones - 0.18-0.75.

⚠️ The field with the reasoning in the answer is called `reasoning`, and NOT
`reasoning_content`. An error in it gives 0 characters and a false verdict "clean" -
I caught myself on this with the very first run.

### The kernel is sound, the sampling breaks

The same server, the same request (a metro scene, in English):

| | periodicity | tail |
|---|---:|---|
| greedy `t=0` | **0.0084** | coherent text, 26 720 characters |
| stochastic `t=1.0` | **0.4226** | `-\n-\n-\n…` until the end |

Speculation is lossless for the greedy choice - and the output confirms this, that is,
the computations are correct.

⚠️ **BUT the conclusion "the sampling path breaks" was false.** This observation
is on ONE request (a metro scene). On the poem the greedy pass degenerates in the same
way: periodicity **0.7743**, the tail spins
`"mahla" (Muggle) is "mahla"? Let's use…` until the end of 8000 tokens. There is no break at
the boundary "greedy / sampling" - the model locks into a loop also at `t=0`.
The cause is not in the sampler.

### Three "obvious" causes - all refuted

| branch | what was changed | broken |
|---|---|---:|
| `baza` | nothing (production) | 5 of 8 |
| `lm16` | `lm_head` in fp16 instead of int8 | 7 of 8 |
| `bezmtp` | speculation disabled | 6 of 8 |
| `minp` | `min_p=0,05` | 2 of 2 |

None changes the frequency of breakdowns. In particular **`min_p` does not cure** - and it is
precisely that which I pointed to as the cause when MTP forbade it.

### Temperature acts in the OPPOSITE way

| temperature | broken |
|---:|---:|
| **1.0** | **5 of 8** |
| 0.8 | 8 of 8 |
| 0.7 | 8 of 8 |
| **0.6** (recommended for Qwen3) | **8 of 8** |

Lowering the temperature makes it strictly worse. This is the signature of looping: the
more deterministic the sampling, the more reliably the model locks into a loop.
Together with the clean greedy pass this means that the matter is not in the amount
of randomness, but in the SHAPE of the distribution from which one samples.

### The presence penalty helps, but does not cure

| `presence_penalty` | broken |
|---:|---:|
| 0.0 | 5 of 8 |
| 0.5 | 5 of 8 |
| **1.0** | **3 of 8** |
| 1.5 | 3 of 8 |

It reaches a plateau of 3 of 8.

### Our speed-ups are NOT to blame - proven directly

`~/vllm-bench/queue-degeneration-3.sh`, branch `konserv`: **all the integer
paths are disabled** - the cache `int8_per_token_head`, `VLLM_ROCM_INT8_PV_INT8=0`,
`VLLM_ROCM_QK_INT8=0`, `VLLM_ROCM_INT4_W4A8=0`, `VLLM_ROCM_INT4_PV_INT8=0`,
`VLLM_ROCM_LMHEAD_INT8=0`, `VLLM_ROCM_W4A8=0`, speculation disabled. That is, a state
close to 29.08, when the long answer passed cleanly.

**Result: 5 of 8 broken - exactly as in the production one (5 of 8).**

Thus the degeneration is caused neither by the int4 cache, nor by integer products
of attention, nor by W4A8, nor by the 8-bit output projection, nor by speculation. This is not
a regression from the speed-ups at all. At the same time this answers the guess about
the int8 cache: it does NOT help.

What remains is a property of the model itself at 4 bits: in the reasoning mode, with
sampling (not greedy), in ~5 of 8 cases it locks into a loop
inside the chain and does not reach the answer.

### Penalties, temperature and width - summary of measures

| measure | broken of 8 |
|---|---:|
| nothing (production) | 5 |
| `min_p=0,05` | 2 of 2 |
| temperature 0.6-0.8 | 8 |
| `frequency_penalty=0,3` | 5 |
| `repetition_penalty=1,05` | 7 |
| **`presence_penalty≥1,0`** | **3** |
| conservative arithmetic | 5 |

### Reasoning budget: an answer always appears, but does not become good

`thinking_token_budget` (a request field of the OpenAI API; it works, because the production configuration has
`--reasoning-parser qwen3`) forces the reasoning block to be closed when the budget
is exhausted.

| branch | usable of 8 | **empty** | mean answer length |
|---|---:|---:|---:|
| production, control 1 | 2 | **4** | 269 |
| production, control 2 | 3 | **3** | 285 |
| budget 1024 | 3 | **0** | 2786 |
| budget 2048 | 2 | **0** | 1483 |
| budget 2048 + presence 1.0 | 1 | **0** | 1622 |

⚠️ **The two controls are THE SAME configuration, measured twice: 2 of 8 and 3 of 8.**
That is, the spread of ±1 of 8 is noise, and all differences of such size do not
mean anything. Only large effects are reliable.

There is one large effect here: **there are no empty answers any more**. Previously in
half of the runs there was nothing after `</details>`; with the budget the answer is
always present.

⚠️ But the loop simply moves into the answer itself. Example (`b1024-105`):

```
Let's write actual poem:  "First year / To me ..."
No more. I'll finalize with:  "First year / To me ..."
Let's now compose in final directly:  "First year / To me ..."
```

The model goes on reasoning aloud in the answer field. Therefore the "usable" answers remain
1-3 of 8 under any sampling settings.

⚠️ **An instrument error.** The summary line of the queues `queue-budget.sh` counts by
the OLD criterion (the counter replacement was not applied), so it overstates: it said
"5 of 8", while recalculation from the files gives 1 of 8. The status marks ✅/⚠️ are correct.
Take the numbers by recalculation, not from the summary line.

### 4 bits versus 5: the direction is there, the proof is not

`~/vllm-bench/queue-quant.sh` - the same 8 seeds, the same parameters
(`t=1.0 top_p=0.95 top_k=20 min_p=0`, `max_tokens=4000`), with different weights only.

| | clean reasoning (period ≤0.02) | genuine answers | median period. | worst |
|---|---:|---:|---:|---:|
| AWQ, 4 bits (production) | 2 of 8 | **1 of 8** | 0.0823 | 0.2658 |
| UD-Q5_K_XL, 5 bits | 4 of 8 | **3 of 8** | 0.0382 | 0.1367 |

Both models, when they do not loop, give a GENUINE poem - coherent,
in Ukrainian, with structure. The difference is only in frequency.

⚠️ **Paired permutation test: p = 0.1719, the sign is positive in 4 of 8.**
That is, on eight seeds the advantage of five bits is NOT proven. The direction is visible from
three independent measures (clean reasoning 2->4, answers 1->3, median
0.082->0.038), but this is precisely a direction, not a conclusion.

### ⚠️ Test machine error: its own token limit

In the AWQ branch **seven of eight answers are zero**, and almost all runs ran up against
the `max_tokens=4000` limit with reasoning of 9-12 thousand characters (~3-4 thousand tokens).
That is, no room was left for the answer AT ALL, and the "empty answer" could
mean not a looping, but the exhausted limit of the test machine.

The periodicity indicator does not suffer from this (it looks at the shape of the text),
but "the usability of the answer" does. The control with `max_tokens=12000` is
`queue-capacity.sh`.

### The temperature curve is complete: t=1.0 - the best of all

| temperature | broken |
|---:|---:|
| 0 (greedy) | 1 of 1 |
| 0.05 | 6 of 6 |
| 0.2 | 6 of 6 |
| 0.4 | 6 of 6 |
| 0.6 / 0.7 / 0.8 | 8 of 8 |
| **1.0** | **5 of 8** |

There is no break at the boundary "greedy / sampling": the greedy pass on the poem gives
periodicity 0.7743. The hypothesis of a sampler defect is withdrawn.

### Disabling the reasoning - much worse, but this is a good INSTRUMENT

`chat_template_kwargs.enable_thinking=false`: **0 good of 8**, periodicity
of the answer 0.80-0.97. Example: "Hermiony **Hreynnier** … **sviyi** world, where
**tihiia**", then the text falls apart into one character per line.

The reasoning chain (mostly in English) serves as scaffolding; without it
Ukrainian generation breaks at once - with the same sticking together on rare
tokens as described for 4 bits. But this mode shows the damage directly,
within seconds and without the noise of length - therefore it was taken as the instrument for comparing
quantizations (`queue-bits-no-thinking.sh`, 16 seeds per branch).

## 03.09 - CAUSE FOUND: speculation breaks generation in Ukrainian

All night I measured on tasks with REASONING and saw no effect of MTP, because the model
there it loops independently in the chain of thought (5-7 of 8, both with speculation and without
it). That noise completely masked the defect.

The instrument that revealed it - the mode `enable_thinking=false` - shows direct
generation without the chain of thought, in seconds, on short answers.

### Clean pair

`~/vllm-bench/queue-mtp-no-thinking.sh`: the same weights (AWQ), context window 262144, KV cache
int4, `lm_head` int8, `t=1.0 top_p=0.95 top_k=20`, **16 identical seeds**,
`max_tokens=2000`, without reasoning. The ONLY difference is in `SPEC_N`.

| | good out of 16 |
|---|---:|
| **MTP enabled (`SPEC_N=2`)** | **0** |
| **MTP disabled** | **16** |

The failure pattern with MTP: half of the runs cut off in a fragment after 20-100 tokens
(49-236 characters), the other churns up to the limit with "scatter" 0.95-0.99 - one
character per line:

```
v
o
l
o
d
i
e
r
u
.
```

Corrupted words: "Hermiony **Hreynnier**", "**sviyi** svit", "**tihiia**".

Without MTP the same request yields a genuine poem, periodicity 0.0000.

### There is NO difference between 4 and 5 bits in direct generation

`queue-bits-no-thinking.sh`, 16 seeds, without reasoning, without MTP:

| | good out of 16 |
|---|---:|
| AWQ, 4 bits | **16** |
| UD-Q5_K_XL, 5 bits | **16** |

⚠️ That is, yesterday's conclusion "five bits are better" (3 of 8 vs 1 of 8) was noise
from loops in reasoning, not a property of the weights.

### ⚠️ "Speculation does not cost quality" - a false claim

It holds ONLY WITH GREEDY CHOICE, the one on which the six depths were checked
on 02.09 ("output identical byte for byte"). With sampling (`t>0`) MTP breaks
generation. This very claim misled me for a full day.

### What was done

* the production mode became `mode-threads.sh` (speculation disabled, 4 streams,
  offloading of the embedding table, KV cache **682 138 tokens, 2.60× the context window**);
* `mode-mtp.sh` renamed to "ONLY FOR MEASUREMENTS" and equipped
  with a warning;
* in `the local router` added `thinking_token_budget = 6000` - against looping
  of the chain of thought, which is unrelated to MTP.

The cost of disabling MTP - ~51% of decoding on a long context.

*(Section removed: the author's local client setup, not related to the engine.)*

## 03.09 - speed indicator simply in Open WebUI

Open WebUI 0.6.33 has NO speed indicator of its own. The only thing it can do -
display the `usage` block as JSON in the tooltip under the ⓘ icon
(`ResponseMessage.svelte:1139`), and even that only when the engine has sent the block.
There is no live line anywhere, and it understands the `timings` field only from
llama.cpp (`utils/middleware.py:2380`).

Two parts were done.

**1. The router asks vLLM for a counter in every chunk.**

```python
dani["stream_options"] = {"include_usage": True,
                          "continuous_usage_stats": True}
```

⚠️ `include_usage` by itself puts `usage` ONLY in the last chunk; the live
counter is provided precisely by `continuous_usage_stats` (`engine/protocol.py:296`).
Verified: in a stream of 25 chunks `usage` is present in each, with correct
`prompt_tokens` and `completion_tokens`. Hence the numbers are the exact counter
of the server, not an estimate based on the number of chunks.

**2. Open WebUI filter `shvydkist`** (`~/models/openwebui/shvydkist.py`,
installed in the database as a global one). It computes the speed and shows the line
as a `status` event - precisely the one Open WebUI displays above the answer while it
is being written:

```
⚡ 24.7 tokens/s · 100 tokens · prefill 2 390 tokens in 5.5 s (434 tokens/s) · total 9.5 s
```

⚠️ **Updating more often is not possible, and there are two reasons.** First, `Chat.svelte`
does `message.statusHistory.push(data)`, that is, the lines ACCUMULATE and
are stored together with the conversation. Second, `get_event_emitter` on each event
`status` rewrites the conversation record in the database (`socket/main.py:679`), and this record
contains the whole conversation in full. Therefore the update step grows with the duration -
`duration/30`, within 1…15 s: an answer of 30 s gets about 30
updates, a ten-minute one - about 120, not 600.

⚠️ **Bypassing this record with a direct `sio.emit("events", …, to=session_id)` did NOT
WORK, and the failure was silent.** `session_id` from the metadata is not the name of a room
of socket.io, so the event vanished without any error: the filter counted correctly,
the log showed a successful send, but nothing reached the client. Only
a direct question "is the session among the rooms" - `False` - revealed this. Open WebUI's own events
arrive because `get_event_emitter` also sends to all sessions of the user from
`USER_POOL` (`socket/main.py:645`). Therefore, in the final
version everything goes through `__event_emitter__`, like all other events.

⚠️ An exception inside the filter STOPS THE RESPONSE: `process_filter_functions`
does `raise e` (`utils/filter.py:127`). Because of this, every handler is wrapped in
try/except and always returns whatever it got.

## 03.09 - CAUSE OF THE BREAKDOWN WITH MTP: the recurrent state is shifted BEFORE the broadcast

Yesterday it was established WHAT breaks (speculation with sampling), but not why.
Today the cause was found in the code and confirmed by measurements.

### The chain of events

1. **The decision to accept or reject the draft is random.**
   `generate_uniform_probs` (`v1/sample/rejection_sampler.py:608`) makes a tensor
   `(num_tokens,)` of uniform numbers on EACH rank separately, from its own
   generator of each card.
2. **On this machine these numbers differ across ranks.** The cards have a different number of
   compute units, and the offset of the philox counter depends on the launch grid.
   Measured on 29.08: from the same seed only the first 61 440 numbers are identical.
3. **With greedy choice, randomness takes no part at all.**
   `rejection_random_sample_kernel` exits immediately
   (`if is_greedy: return`, `rejection_sampler.py:791`), and the greedy kernel checks
   the draft against `argmax`. That is why the greedy pass was byte-identical - this is
   the only branch that cannot break.
4. **Ranks accept a DIFFERENT number of drafts.** Measured below: 23.0% of steps.
5. **The model is hybrid: 48 of 64 layers are `linear_attention`.** For them
   `_update_states_after_model_execute` (`gpu_model_runner.py:1622`) shifts
   the recurrent state by the number of accepted tokens:
   `num_accepted_tokens.gpu = (output_token_ids != -1).sum(dim=1)`.
6. **And this shift happens BEFORE the broadcast.** The call stands at line 4761, right
   after `_sample`; while the broadcast of the selected tokens between ranks
   (`VLLM_ROCM_TP_SYNC_SAMPLED`) lives in `_bookkeeping_sync`, which is called only
   at line 4896.

Hence the broadcast aligns the TOKENS, but the recurrent state on the second card is already
shifted by a different number of positions. Unlike the KV cache, where the discarded
positions are simply overwritten by the next tokens, the recurrent state
is cumulative - nothing overwrites it, and the divergence remains forever.

### Measurements

Test machine - `Qwen3.5-9B-AWQ-asym`: the only small model that HAS an MTP head
(`model_mtp.safetensors`, 15 keys). The regular `Qwen3.5-9B-AWQ` has none.
The same instrument that gave 0 of 16: a poem without reasoning, 16 seeds, `t=1.0`,
`top_p=0.95`, `top_k=20`.

| | TP=1 | TP=2 |
|---|---:|---:|
| without MTP | 14 of 16 | 16 of 16 (on 27B) |
| **with MTP** | **15 of 16** | **4 of 16** |

⚠️ **Speculation by itself is harmless.** On one card it is no worse than
its absence (15 vs 14 - a difference within the noise, and the drafts indeed
were made: the counter `spec_decode_num_drafts_total` is non-zero). It is
precisely the combination of speculation with tensor parallelism that breaks it.

⚠️ The gap "TP=1 measured on 9B, and TP=2 on 27B" is closed: both columns of the upper
table are the same 9B, the same weights, seeds and request. Only the number of
cards changes.

Direct check of ranks (tracing `VLLM_ROCM_TRACE_SAMPLED`, broadcast disabled,
because the tracing sits AFTER it and with it would give zero by construction):

|   | steps | different tokens | **different NUMBER accepted** |
|---|---:|---:|---:|
| without MTP | 200 | 47.0% | **0.0%** |
| with MTP | 139 | 67.6% | **23.0%** |

The bottom cell of the right column is exactly what does not exist on the non-speculative path:
without speculation there is exactly one token per step, so the ranks cannot diverge in NUMBER,
and the broadcast is sufficient. With speculation the ranks diverge in number on
every fourth step, and it is this divergence that bypasses the broadcast.

### What follows from this

The fix suggests itself: make the broadcast of the selected tokens BEFORE
`_update_states_after_model_execute`, not in `_bookkeeping_sync`. Then both
ranks would shift the recurrent state by the same number. Not verified.

### Fix: the broadcast moved before the state shift (03.09, verified)

The change is minimal - the broadcast code itself is unchanged, only the PLACE of the call changed.
The block was moved out of `_bookkeeping_sync` into a separate method
`GPUModelRunner._tp_sync_sampled_tokens`, and `execute_model` calls it right
after `_sample` (line 4785), that is, BEFORE
`_update_states_after_model_execute` (4787). Previously the broadcast sat in
`_bookkeeping_sync`, which is called only at line 4922.

The result on the same test machine, with the same 16 seeds and request:

| 9B, TP=2, MTP=2 | good out of 16 |
|---|---:|
| before the fix | **4** |
| after the fix | **15** |
| for comparison, TP=1 | 15 |

Hence speculation on two cards is now no worse than on one. Seed 111 fails
in both cases equally (periodicity 0.1199) - this is a property of the model on
this request, not of the parallelism.

⚠️ **The first verification attempt declared the fix dead - and was wrong.**
The safeguard searched the log for the line printed at the FIRST selection, but
looked there right after the server start, when no request had yet been made.
The safeguard itself worked correctly: without it the measurement would have gone on and
its result would have meant nothing. Fixed: first a warm-up request,
then the log check.

⚠️ The cost is zero: the broadcast was one per step and remained so. Previously
the measured 0.4% of decoding concerns the broadcast itself, not its relocation.

⚠️ The non-speculative path is not affected: the production service with the same changes
responds normally.

**Not yet done:** the fix was verified on 9B, but not on the production 27B, where
0 of 16 was measured. Until this is done, enabling MTP in production is premature - all the more so
since a separate defect, unrelated to this, remains in it: a worker hang on
an aborted request.

### Verified on 27B and enabled in production (03.09, 20:33)

The conditions are exactly those that gave 0 of 16: UTIL 0.95, window 262144, MTP n=2, one stream,
int4 cache, tile 8, 8-bit lm_head, the same 16 seeds, the same request without
reasoning, `EMBEDUVA=0` (as in that queue - so that the pair remained a pair).

| 27B, TP=2, MTP=2 | good out of 16 |
|---|---:|
| before the fix | **0** |
| after the fix | **16** |

Hence speculation no longer costs quality at all: 16 of 16 - exactly as many as
the production service WITHOUT it gave.

**The production mode became `mode-mtp.sh`** (it now also enables UVA by default):

```
window 262144, one stream, speculation n=2, int4-KV, W4A8, tile 8,
lm_head int8, embedding table in RAM
KV cache 570 230 tokens, 2.18× the window
```

Measured right after the switch: decode **41 tokens/s** on an empty context
(three runs: 39.4 / 41.0 / 40.9), 201 drafts accepted out of 380, that is 52.9%.
For comparison, the documented decode without speculation - 25.5 tokens/s.
⚠️ This comparison is NOT paired: 25.5 was measured earlier and in a separate run.

Verified end to end: the broadcast line is in the log on BOTH ranks
(`Worker_TP0` and `Worker_TP1`, 20:33:20); the speculation counters grow; a live
request through the router yields clean Ukrainian text; the `min_p` self-healing
worked as intended - the log shows "[min_p] server rejected - removing and
retrying", then 200.

⚠️ **The worker hang on an aborted request is NOT fixed.** This is a separate defect
(`num_accepted_tokens_event.synchronize()`, 21.08), and it remains. The risk
was accepted by the user's decision: "earlier instabilities are not relevant now".
What works against it now: long time limits on the clients (the router holds
3600 s, Open WebUI has no limit at all) - that is, the client has no reason to cut off a request
in the middle of prefill.

⚠️ The price of the switch is **streams**: MTP pays off only on one request at a time.
If several concurrent clients are needed, return to
`bash ~/models/mode-threads.sh` (4 streams without speculation, 93.4 tokens/s
in total versus 52.7 with speculation).

⚠️ The second price is `min_p`: vLLM does not accept it together with speculation, so
the router removes it. For generation this means sampling without a lower
probability threshold. According to the 03.09 measurements this did not affect quality.


## 04.09 - plan of the next phase: vision, video, agentic multithreading

The speed of the linear layers and attention has been brought to a ceiling visible to the instruments;
the open remainder - the GDN wrapper on decode - goes into the queue AFTER the applied
tasks, not before them. The next phase consists of two branches:

* **vision and video** - the model is multimodal, the tower in the checkpoint is COMPLETE (333
  tensors), but vision is disabled in production (`MM=0`) and **over the whole log not a single image
  passed through it**. The goal is local video recognition with
  separate audio transcription on the CPU;
* **agentic work** - four concurrent streams with prefix cache and
  offloading of the inactive cache to RAM; MTP speculation with multithreading
  is incompatible, so the modes differ.

The key point that emerged while drafting the plan: `longest_edge` in
`video_preprocessor_config.json` is the **product of pixels**, not a side.
The current `25165824` = 24 576 vision tokens for the whole video; the recommendation
of the model card for an hour-long scale is `469762048` = **458 752 tokens**. The second
number is LESS than our KV cache (570 230), that is, memory for an hour-long video already
is sufficient; everything hinges on prefill, and it is precisely that which must be measured, not
extrapolated from a fit on the 163 840 window.

The full plan with the order of work, readiness criteria and the rationale for the order -
`docs/plan-video-agents.md`.


## 04.09 - vision: the very first attempt showed where it gets stuck

Through the visual tower, over the whole time this work existed, not a single
image has passed. The first attempt to fix this gave a negative, but quite definite
result, and it is worth recording separately, because it does not match what
the comment in the launch script assumed.

**Test machine.** `Qwen3.5-9B-AWQ-asym` - the same architecture as the production 27B, the
same 333 vision tensors and the same tower (27 blocks, hidden 1152), but
fits on ONE card. A run costs minutes instead of hours.

**What happens.** The server with vision enabled does not start up at all.
Four attempts in a row, the engine dies at one and the same place - right after

```
Encoder cache will be initialized with a budget of 16384 tokens,
and profiled with 1 image items of the maximum feature size.
```

Before dying, the process holds the card at 99% for six minutes, and then dies **without
a Python traceback**. The absence of a traceback here is the diagnosis: this is a failure at the level
of the card, not an exception in the code.

**Why exactly 16384.** Profiling runs on ONE image
of maximum size, and the maximum is taken from `size.longest_edge` in
`preprocessor_config.json`: 16 777 216 pixels. One vision token covers
32×32 pixels (`patch_size` 16 × `merge_size` 2), so 16 777 216 / 1024 =
**16 384 vision tokens** in one pass through the tower. This is the same point that
§6.9 called the site of a periodic `hipErrorIllegalAddress`, - only now
it is visible that it is not "periodic" but deterministic, as soon as vision is enabled.

⚠️ **The comment in `run-vllm-qwen.sh` must be corrected.** It explains `MM=0` by the fact
that at encoder cache initialization "a page fault periodically fires". In fact
with vision enabled this is not periodicity but stable behaviour, and conversely - §6.9
correctly says that DISABLING vision does not save from that failure. These are two different things,
which in the comment were merged into one.

**A lever that is being checked.** `--mm-processor-kwargs '{"max_pixels": N}'`
overrides `size.longest_edge` (`qwen3_vl.py:940`), and the number of vision
tokens equals `N // 1024`. The test images 640×480 are about 300
tokens, that is, they pass even above the limit of 256.

### Three suspicions, dismissed the same day

* **`deepstack_visual_indexes` is empty** - the same also in the official config
  `Qwen/Qwen3.8-27B`. The quantization recipe lost nothing. ⚠️ But
  `use_deepstack` is computed as `hasattr(...)` (`qwen3_5.py:492`), that is, with
  an empty list it is True with zero levels; if a shape error ever surfaces,
  look here first.
* **`vision_config.model_type`** here is `qwen3_5_vision`, officially `qwen3_5` -
  the string `qwen3_5_vision` is absent from the vLLM sources altogether, so nothing is dispatched by
  this field.
* **The tower is copied to each rank** - no, it is shared: `ColumnParallelLinear` /
  `RowParallelLinear` with `disable_tp=use_data_parallel`
  (`qwen3_vl.py:411-428`), and `use_data_parallel` is enabled only when
  `mm_encoder_tp_mode == "data"`. Hence at TP=2 the tower costs about 0.4 GiB per
  card, not 0.8.

The fix that moves ViT to Triton is live and fires: the log contains
`Using Triton backend for ViT model on RDNA2` (`rocm.py:786`) and
`Using AttentionBackendEnum.TRITON_ATTN for MMEncoderAttention`.


## 04.09 - vision on the production 27B: works, 4 correct of 4

The negative result on the 9B test machine turned out to be a property of the TEST MACHINE, not of the model.
The tower is shared between ranks, so at TP=1 it lies entirely on one card; on
the production 27B with TP=2 vision starts both with the `max_pixels` limit and without it (it does not
start only at 32768 tokens). Measured with `MAXPIX=1048576` (1024 vision tokens):

```
GPU KV cache size: 275 636 tokens
Encoder cache will be initialized with a budget of 8192 tokens
  ✅ text.png  «HELLO 42»  -> 'HELLO 42'   prompt 338 tokens, finish=stop
  ✅ kolir.png «chervonyi»  -> 'Chervonyi'   330
  ✅ kruhy.png «7»         -> '7'          332
  ✅ cyfry.png «5831»      -> '5831'       334
  SUMMARY: correct 4 of 4
```

A 640×480 image costs about 330 prompt tokens together with the question, that is,
the picture itself - about 300. The window remained at 32768 throughout.

⚠️ The `max_pixels` limit is needed not for operation but for STARTUP: profiling
runs one image of maximum size through the tower, and 16384 tokens on
9B/TP=1 kill the engine without a Python traceback. On 27B/TP=2 the same limit
saves from long profiling, but is no longer mandatory.

## 04.09 - first video: the model understands both the content and the TIME

Test video of 20 seconds, 480×360, four five-second segments with large
digits 1, 2, 3, 4 on different backgrounds. Three questions, each in a separate request.

| Question | Model answer | Verdict |
|---|---|---|
| which numbers and in what order | "first 1, then 2, next 3, and finally 4" | ✅ |
| at which second does 3 appear | "at about the 11th second" (actually 10-15) | ✅ |
| how many different numbers | "4 different numbers" | ✅ |

The same at fps=2 and fps=1 - 6 correct of 6. **The model really understands time**, and
not only the content of the frames: it relies on the time stamps that the loader supplies.

### `do_sample_frames` must be FALSE

The first attempt gave HTTP 400 on all six requests, and the vLLM error text hides
the internal exception. Reproducing the processor call outside the server revealed it
at once:

```
IndexError: index 51 is out of bounds for axis 0 with size 40
  transformers/video_processing_utils.py:206, _decode_and_sample_videos:
  sampled_videos.append(video[indices])
```

The vLLM loader ALREADY selected the frames (40 of them for 20 s at fps=2) and set
`do_sample_frames = False` in the metadata. When the client passes `true`, the processor
HuggingFace tries to select AGAIN - by the indices of the source
500-frame video (`[0, 13, 26, 38, 51, …]`), which are not in an array of 40 frames.
In the vLLM sources this is stated directly (`qwen3_vl.py:1311`):
"Make sure that do_sample_frames in mm_kwargs is false for presampled videos".

⚠️ The model card's advice ("`--media-io-kwargs '{"video":{"num_frames":-1}}'`
together with `do_sample_frames: True`") does NOT work on this build.

### The cost of video in tokens - exactly linear

Measured by a processor call without any card (480×360, `max_pixels` 1 048 576):

| frames | tokens |
|---|---|
| 2 | 176 |
| 4 | 349 |
| 8 | 696 |
| 20 | 1 737 |
| 40 | 3 472 |

That is, **~87 tokens per frame**; the frames go in pairs, hence ~174 per pair. For
an hour-long video at 2 frames/s this is 7 200 frames × 87 ≈ 626 thousand tokens - more
than the 458 752 recommended by the model card, because we have higher resolution and frame rate.

### ⚠️ Open: control of the number of frames

The server reported **602 prompt tokens at fps=2 and 597 at fps=1**, that is, about
SIX frames in both cases, and the frame rate in the request did not affect this. By
the table above, 40 frames would give 3 472 tokens, not 602.

The selection rule is in `vllm/multimodal/video.py:1066-1074`:

```python
num_frames_to_sample = total_frames_num
if num_frames > 0:  num_frames_to_sample = min(num_frames, total_frames_num)
if fps > 0:         num_frames_to_sample = min(num_frames_to_sample,
                                               math.floor(duration * fps))
```

That is, the frames are determined by the LOADER, and it is controlled by the server flag
`--media-io-kwargs`, not by request fields. How many frames actually arrived and
what to control it with is a separate experiment, and without an answer to it, planning an hour-long
video is impossible: this very number determines both the cost and the temporal resolution.

### Power outage on 04.09 at 17:34 - the autostart chain held

A sudden power cut in the middle of the configuration sweep. After power was restored
the machine came up by itself and fully: `vllm-qwen.service` active, `gpu-tune` and
`gpu-thermal-guard` active, `gpu-health.sh` returns code 0, the server responds.
This is the second real (not simulated) check of the unit order after 21.08.

⚠️ Noted in passing: the KV cache after this start is **626 983 tokens**, against
570 230 on the same production configuration of 03.09. This is the same bimodality
of memory profiling already described above; the configuration itself did not change.

⚠️ The practical conclusion for the configuration sweep: arrange it so that the service
is NOT reconfigured (start the servers directly, leave the unit on the production mode).
Then any power failure returns the machine precisely to the production state, not to the state
of the experiment. That is exactly what happened.

### The driver-health guard would NEVER have fired (found 04.09)

A subagent's review of my own edits found a flaw that proved to be not only mine, but
a shared one: **fifteen test-machine scripts checked after `gpu-health.sh`
for code `2`, which it never returns.**

`gpu-health.sh` documents itself directly in its header: "Code 0 - it is fine to work.
Code 1 - the driver must be restored by a reboot". Code `2` is returned by a DIFFERENT
script - `vllm-start-retry.sh` (line 57). The confusion came from a line in
`project notes`, where these two scripts are mentioned in one sentence, and from there
was copied across all test machines, including the reference `run9b-awq.sh`.

Consequence: the guard, set up precisely against the failure that twice took down
the machine here, silently let a damaged driver pass and went on to start vLLM on it.

⚠️ This is the same kind of error as "checking a flag for an action", but
more insidious: **a guard that does not fire is outwardly indistinguishable from
a guard that let a healthy state pass.** Both stay silent. The only way
to notice it is to compare the exit codes with what is being checked.

Fixed to `-ne 0` in fifteen files; the sixteenth (`queue-agenty.sh`)
was fixed after the run that was going on it had finished.


## 04.09 - agentic modes: one stream with speculation versus four without it

The question for which the instrument was built: does the switch to four
concurrent streams, needed for the work of subagents, degrade quality? MTP speculation with
multithreading is incompatible, so the choice is between two configurations, not
between settings.

The matrix: two server configurations; in each, the instrument ran with one client
and with four. This separates two effects that would otherwise merge into one -
the mode itself and the load.

| configuration | clients | quality | wall time |
|---|---|---|---|
| MTP n=2, 1 slot (production) | 1 | 15/18 | 650 s |
| MTP n=2, 1 slot (production) | 4 | 15/18 | 647 s |
| 4 slots, without speculation | 1 | 16/18 | 960 s |
| 4 slots, without speculation | 4 | 15/18 | **411 s** |

**Quality does not depend on the mode.** 15, 15, 16, 15 - on one seed this is
pure noise, and a difference of one task means nothing. That is, the choice of mode is
a decision about throughput and latency, and NOT about quality. This is exactly the
answer that was missing: previously there was no means to judge this.

**Throughput.** Four slots with four clients give 411 s versus
647 s in the production mode - a gain of **1.57×**.

**Latency of one client.** Here speculation wins, and also noticeably: 650 s versus
960 s, that is, **1.48×**. This is consistent with the known gain in decode.

⚠️ **The trade-off flips sharply.** Four slots with ONE client (960 s) are worse than the production
mode with FOUR (647 s). That is, switching to streams is worthwhile only when
the parallelism is actually used; with mostly sequential work
the production mode is better even during short bursts.

⚠️ **Four slots - not four full windows.** In the startup log: "Maximum
concurrency for 262,144 tokens per request: **1.82x**". With a full window
fewer than two requests fit at once, the rest of the parallelism remains on
paper. The KV cache meanwhile is 476 369 tokens versus 626 983 in the production mode.

**What follows for subagents.** If agentic sessions really run four at a time -
take four slots. But for the parallelism to be real,
either the window per request must be smaller than 262144, or the inactive cache must
be offloaded to RAM. Both levers are checked separately.

### Instrument: 10 of 18 was an instrument fault, not a model fault

The first run gave 10 successes of 18. Six "failures" had an EMPTY answer
with 64-1500 tokens spent: the model has a reasoning mode, the server has
a reasoning parser, so the thought goes into `reasoning_content`, and `max_tokens` was
set for the length of the ANSWER itself. The budget was insufficient to reach it.
The `tools` group meanwhile gave 100% - there the answer is a tool call, and
the thought does not get in the way; it was precisely this contrast that revealed the flaw.

After splitting the budget into two numbers (`answer_tokens` + `thinking_budget`) and
introducing a separate category "did not reach the answer", the same server gives 15 of 18.
The format rose from 40% to 100%, the long context - from 0% to 100%.

⚠️ The lesson is broader than this case: **an empty answer with tokens spent - this is
not a failure of the model but a failure of measurement.** The category "did not reach" should be present in
any instrument that measures a model with reasoning.

The group of loops remains invariably failed (0 of 3 in three branches of
four) - and this is already a real property of the model, the same one described in
the section on the degeneration of long reasoning.

### Narrow window and prefix cache: parallelism for free

A continuation of the same experiment. With the full window of 262144 four slots give
only "Maximum concurrency 1.82x", that is, no real fourfold parallelism
exists. It was checked what narrowing the window to 65536 costs.

| window per request | parallelism | KV cache | warm run |
|---|---|---|---|
| 262 144 | 1.82× | 476 369 | 411 s |
| 65 536 | **6.04×** | 395 556 | 414 s |

**Narrowing the window costs nothing.** The wall time is the same within the error
(411 versus 414 s), while the real parallelism grows from 1.82× to 6.04×. For
agentic work, where the subagent's prompt rarely exceeds 60 thousand tokens, this is
a pure gain.

**The prefix cache gives 1.48× on repeated work.** The same instrument on the
same server:

| run | prefix cache hits | wall time |
|---|---|---|
| first (cold cache) | 0 | 614 s |
| second (warm) | 91 200 tokens | **414 s** |

⚠️ **This changes the reading of the previous table.** The 411 s figure of the four-slot branch was
a WARM run - there the instrument had already run before it with one
client. One must compare warm with warm, and in such a comparison the conclusion
remains valid, but the "cold" cost of the first pass is about 600 s in
any mode.

### Offloading the cache to RAM: the connector never started

`OffloadingConnector` was written into the launch script long ago, but was never once
tried. The very first attempt showed why: the engine crashes at startup with
`AssertionError` at `offloading/config.py:95`.

```python
tokens_per_block = unique_tokens_per_block.pop()
assert tokens_per_chunk_int % tokens_per_block == 0
```

The script had `"block_size": 784`, while the true KV block size of this model is
**3040-3088 tokens** (the line "Setting attention block size to N tokens" in the
startup log), and it CHANGES depending on the cache format and window. Hence
784 was never a multiple of it and could not be.

Fixed: the `block_size` key was removed altogether. The connector has an alternative
parameter `blocks_per_chunk`, default 1, and it does not depend on the block size
at all (`config.py:67-81`). Setting both at once is forbidden.

**What the offloading gave after the fix.** The connector started (KV cache
515 831 tokens, parallelism 1.97×), but on this load it gave nothing:

| configuration | cold | warm | prefix cache hits |
|---|---|---|---|
| 4 slots, window 65536, without offloading | 614 s | 414 s | 91 200 |
| 4 slots, window 262144, offloading 32 GB | 626 s | 426 s | 91 200 |

The difference is within 2%, and the number of prefix cache hits is **identical down to the token**.
That is, the offloading path was not engaged even once - and this is expected: it
works only when the KV cache on the card overflows and starts evicting
blocks. The instrument with 18 tasks up to 515 thousand tokens of cache does not even approach this.

⚠️ **A conclusion about offloading must not be drawn from this measurement.** A correct
check requires a load that REALLY evicts: a dozen different prompts
of 60 thousand tokens each, that is, over 515 thousand in total. Until then the honest wording is:
the connector now starts, but its benefit has not been measured.

### The number of frames is governed by `max_pixels`, not by the frame rate - and this is a budget for the WHOLE video

Experiment: one server start, six requests with the same 20-second video
(480×360, 500 frames), each time only one field is changed.

| what was passed in the request | tokens | frames |
|---|---|---|
| only `do_sample_frames: false` | 631 | ~6 |
| + `media_io_kwargs {video:{fps:2}}` | 631 | ~6 |
| + `media_io_kwargs {video:{fps:1}}` | 626 | ~6 |
| + `media_io_kwargs {video:{num_frames:40}}` | 631 | ~6 |
| + `media_io_kwargs {video:{num_frames:8}}` | 631 | ~6 |
| + `mm_processor_kwargs {fps:2}` | 631 | ~6 |

**No request field has any effect.** The explanation is simple and checked by arithmetic:

```
1 048 576 / (480 × 360) = 6.07  ->  6 frames
```

`max_pixels` for video is a budget of pixels for the **WHOLE video together**, not for
a frame. We ourselves set `--mm-processor-kwargs '{"max_pixels": 1048576}'` to
survive encoder profiling, and thereby limited the video to six frames.
The frame rate did not matter, because the limit took effect before it.

This is the same quantity as `longest_edge` in `video_preprocessor_config.json`
(the product of pixels), and the same one by which the model card sets the hour-long scale:
`469762048` = 458 752 vision tokens.

⚠️ **From this follows a tension that must be resolved for long video.** To
give the video more frames, `max_pixels` must be raised. But the profiling of the cache
of the encoder at startup runs on ONE element of maximum size - and
it was precisely because of it that the engine died at the typical limit of 16 384 tokens. Raising the limit to
458 752 means profiling on an element five times larger than the one that already
had killed the engine.

Hence the next question for long video is formulated precisely: **can one
set a budget for VIDEO without raising the maximum size of ONE element,
on which the profiling runs?** Until then, long video is limited by the same budget as
a single image.

### ⚠️ Trap: the variable `MODEL` in the subagent and in the launch script are different things

The experiment failed at the first attempt, and the cause deserves a separate record. Subagents are
launched as `MODEL=claude-opus-4-6-thinking agy-agent "…"`. Such a prefix
puts `MODEL` into the ENVIRONMENT, and all descendants inherit it - including
`run-vllm-qwen.sh`, where `MODEL` means something entirely different: **the path to the weights**
(`MODEL=${MODEL:-~/models/Qwen3.8-27B-AWQ}`). The subagent started the server
with the "model" `claude-opus-4-6-thinking` and got an `OSError`.

The trap sleeps as long as the Gemini quota suffices: the wrapper substitutes the default model
itself, and `MODEL` does not appear in the environment. It wakes up exactly when
the model is set explicitly, - that is, on a fallback to the backup.

Fixed in `agy-agent.sh`: the model choice was moved into its own variable
`AHY_MODEL`, and `MODEL` from the environment is removed via `unset` before
the launch.

### ⚠️ Correction: the ceiling of a vision element is higher than I decided

The sweep on the PRODUCTION 27B (TP=2) showed that the conclusion "vision does not start without
a size limit" I generalized too early - it holds on the 9B test machine, but not on the
production model.

| element, tokens | prefill chunk | encoder cache budget | start | KV cache |
|---|---|---|---|---|
| 4 096 | 8 192 | 8 192 | ✅ | 258 288 |
| 8 192 | 8 192 | 8 192 | ✅ | 258 288 |
| 16 384 | 8 192 | **16 384** (grew by itself) | ✅ | 212 028 |
| 16 384 | 32 768 | 32 768 | ❌ | - |

Two conclusions, both important.

**First: the encoder cache budget is not equal to `max_num_batched_tokens`.** In
the third step the prefill chunk was 8192, and the budget became 16384 - that is, it
rises at least to the size of the largest element. Hence the hypothesis that
the ceiling is set by the prefill chunk is **false**, and my earlier attempt to derive this from
`config/scheduler.py:239` was incomplete.

**Second: the true limit is the encoder cache budget itself, and it lies between 16 384 and
32 768.** The fourth step differs from the third ONLY by the prefill chunk
(which raised the budget to 32768) - and it is precisely this one that did not start.

⚠️ **Why 9B behaved differently.** There it was TP=1, one card. The visual tower
is shared between ranks (`ColumnParallelLinear`/`RowParallelLinear`), so at TP=2
each card holds half, and at TP=1 - everything. That is why on 9B the profiling at
16384 tokens died (0 starts of 4), while on 27B with two cards it
passes. The symptom is the same, the cause is different.

⚠️ **What this means for the typical limit.** In the production 27B the typical maximum for
an IMAGE is exactly 16 384 tokens (`longest_edge` 16 777 216 / 1024), that is,
precisely the quantity that is being raised. Hence for work with images the limit
`max_pixels` is NOT mandatory. But for VIDEO the typical maximum is 24 576 tokens
(`longest_edge` 25 165 824 / 1024), and this lies between what works and what does not.
Therefore the automatic limit at `MM=1` remains a reasonable default value: it
not only insures against the unknown zone, but also returns 46 thousand tokens of KV cache
(258 288 versus 212 028).

**The ceiling for video in practical units.** 16 384 vision tokens - this is about
188 frames of 480×360, that is, **roughly one and a half minutes at 2 frames/s** as a single
element. For a longer video it will have to be cut manually: automatic
splitting of video into elements is absent in vLLM (checked by a search in
`vllm/multimodal/video.py`), but several items in one request are allowed -
their number is limited by `--limit-mm-per-prompt` and `max_model_len / tokens per element`
(`encoder_budget.py:166`).

### Transcription on the CPU: the pipeline is ready, quality not verified

A separate environment `~/whisper-env` (so as not to touch `vllm-env` with
the patches), `faster-whisper` 1.2.1 on `ctranslate2` 4.8.2, the `small` model in
8 bits. The script `~/vllm-bench/transcription.py` extracts the track via ffmpeg and
prints segments with time stamps - exactly what is needed to match with the
time in the video.

Speed on Xeon E5-2699 v3 (36 cores), `small` model:

| threads | wall-clock time per audio minute | CPU time |
|---|---|---|
| 4 | 20.4 s | 95.7 s |
| 8 | 18.5 s | 152.6 s |
| 16 | 15.7 s | 248.3 s |

That is, **three to four times faster than real time**, and transcription will keep up with
the video analysis on the cards with a margin. Four to eight threads are enough: beyond that
only the CPU time grows, not the speed.

`large-v3-turbo` will take 1.51 GB; by estimate it will remain faster than real time
(about 35-50 s per minute of audio), but it will consume noticeably more CPU.

⚠️ **Quality in Ukrainian is NOT verified, and the subagent's report here was too
optimistic.** The check was done in a closed loop "synthesis espeak-ng ->
recognition", and the engine indeed identified the language as Ukrainian with confidence 1.00 -
but the text itself came out distorted:

```
[00:00:01.000 -> 00:00:03.000] Zakhovni mity z lyma system avtomatychna.
[00:00:03.000 -> 00:00:05.000] Raspiliavanni mablinni obideia.
```

This says nothing about the real quality: the input was robotic synthesized
speech, and the smallest model was taken. The choice of engine and model size must rest
on a measurement **on a real recording**, and this remains up to the user.

### Long video: 90 seconds as one element, splitting works, timing does not

A video of 90 seconds, 480×360, six fifteen-second segments with digits 1-6,
limit `max_pixels = 16 777 216`.

**The whole video as one element - 3 correct answers of 3.** 8 752 tokens
of prompt, that is, **97 frames, or 1.1 frames/s**. The most revealing answer: "number 4
appears at the 46th second" against the true interval of 45-60 s.

**Splitting into two `video_url` elements in one request works** and bypasses
the ceiling of one element: 15 674 tokens, that is, twice as many frames as fit into
one. The order of the numbers and their count are correct.

⚠️ **But the time breaks with splitting, and this is our problem, not the model's.** To
the question about number 4 the model answered "at the 15th second". This is CORRECT for
the second segment, whose own time starts from zero: 45 + 15 = 60. The model
answered exactly what it saw. The time shift between segments must be done by the system
that supplies them, - either shifting the time stamps itself, or writing in the prompt from which
second each segment begins.

### Refinement of the formula: video has half as many tokens as an image

The `max_pixels` limit is the same, but frames are processed in **pairs**
(`temporal_patch_size` 2), so for video:

```
frames  = max_pixels / (width * height)
tokens = max_pixels / 2048           (for an image it was / 1024)
```

Check: 16 777 216 / 172 800 = 97 frames; 97 × 87 ≈ 8 439 tokens plus
text = 8 752. Matches.

**The practical consequence:** to reach the ceiling of an element of 16 384 tokens, for
VIDEO the limit may be set twice as large - about 33.5 million pixels. This will give
about 194 frames as one element, that is, **about three minutes at 1 frame/s**
or one and a half at 2 frames/s. With four elements per request - up to a quarter of an hour.
An hour-long video will require several requests and its own stitching of the answers.

### ⚠️ The doubled limit for video does not work: the element is rejected by the encoder cache

I had derived that for video the limit may be set twice as large (because the frames go
in pairs), and that this would give ~194 frames as one element. **A measurement refuted this.**

With `max_pixels = 33 554 432` the server starts, but every request with the whole
90-second video gets HTTP 400 with a very telling text:

```
The decoder prompt contains a(n) video item with 14850 embedding tokens,
which exceeds the pre-allocated encoder cache size 12288.
```

That is, the limit is not the profiling ceiling at startup, but the **size of the encoder cache**, and
one media element must fit into it entirely. Profiling at startup
passed (the budget became 12 288), but the request itself did not.

| `max_pixels` limit | encoder cache budget | element 90 s | result |
|---|---|---|---|
| 16 777 216 | 8 192 | ~7 900 tokens | ✅ 3 answers of 3 |
| 33 554 432 | 12 288 | 14 850 tokens | ❌ HTTP 400 on every request |

**Splitting works in both cases**: two elements of ~7 400 tokens each
pass and give 15 674 tokens together. Hence the only way to take more frames is
**to cut the video into elements**, not to raise the limit.

⚠️ I record this separately, because this is my second extrapolation this evening that the
measurement refuted. The formula "tokens = max_pixels / 2048" is correct, but it does NOT follow
that the limit can be raised: another quantity is what limits it.

**The measured working range** (not the derived one):

* one element at `max_pixels = 16 777 216` - **97 frames for 90 seconds**
  (1.1 frames/s), 3 correct answers of 3, time named to the accuracy of a second;
* several `video_url` elements in one request - multiply this number;
* ⚠️ the time in each segment starts from zero, the shift is done by the system.

### Offloading the cache to RAM: 12 times on repeated work

The previous measurement showed nothing, and the cause was in the instrument: the instrument with 18
tasks did not approach a cache of half a million tokens, so eviction
did not occur and offloading was not engaged at all.

Here the condition was created deliberately: the cache was reduced (window 32768, `UTIL` 0.75 -
**67 463 tokens**), and the load was composed of six different prompts of ~30 thousand
tokens each, that is, **181 112 tokens versus 67 thousand of cache**. Each prompt is guaranteed
to be evicted before its turn comes a second time. Two passes in a row, the pair
differs ONLY by offloading.

| branch | pass 1 | pass 2 | cache hits on the card | external cache hits |
|---|---|---|---|---|
| without offloading | 341 s | 339 s | **0** of 362 224 | 0 |
| offloading 32 GB | 342 s | **28 s** | 0 of 362 224 | **170 240** |

**Repeated work sped up 12 times** (339 -> 28 s). The first pass
is identical to the second within a second - the connector costs nothing as long as there is nothing to return.

⚠️ The control shows how merciless the eviction without offloading is: **zero
hits on 362 thousand requests**. That is, without RAM the repeated pass pays the full
cost of prefill, no matter how much memory there is on the host.

**Reproducibility.** The control branch was run twice independently: 340/339 s and
341/339 s. The spread is one second, so the difference from 28 s needs no statistics.

⚠️ **The cost: the connector itself eats video memory.** The first attempt at this pair did not
start at all: with a window of 65536 and `UTIL` 0.72, after the connector only
0.39 GiB remained versus the 0.67 needed ("To serve at least one request with the model's
max seq len"). Therefore the window was narrowed to 32768 for BOTH branches - the pair must differ
only by offloading.

**What this means for agentic work.** Precisely this case was the goal: several
subagents with long similar prompts that do not fit in the cache on the cards
at the same time. Until now offloading looked unnecessary only because we measured it
where the cache did not overflow.

## 05.09.2026 - the fused GDN kernel: the measurement declared invalid

The "engine" step of the plan `plan-video-agents.md` has been started. The kernel
`fused_gdn_decode_post_conv_mtp` (HIP extension,
`vllm/model_executor/kernels/gdn_fused/gdn_fused_ext_hip.hip`, written as early as
02.09) was built under ROCm and brought up under the flag
`VLLM_ROCM_GDN_FAST_DECODE=2`, registered in `envs.py` with default 0.
Numerical agreement with the Triton reference was checked at batch sizes 1, 2, 4, 8,
fp32/fp16 states and non-sequential ordering of `state_indices`; the set of methods
of `QwenGatedDeltaNetAttention` was checked against `git HEAD` (104 methods).

**The end-to-end measurement, however, is invalid.** The dispatcher
`_can_use_fused_gdn_mtp_decode` (`qwen_gdn_linear_attn.py:1987`) requires
`attn_metadata.num_spec_decodes > 0` and `spec_sequence_masks is not None`, that is,
the path exists ONLY under speculative decoding - as the name of the kernel itself indicates.
Both branches of the 9B test machine were started with `speculative_config=None`, so the kernel
did not fire even once:

| run | decode, tokens/s |
|---|---|
| 9B, `FAST_DECODE=0` | 42.02 |
| 9B, `=2` | 42.26 |
| 9B, `=2`, repeat | 41.84 |
| 9B, `=2`, clean graph cache | 42.72 |

These are not four branches, but the same program four times; the spread ±1% is the spread of the baseline.
The numbers enter no conclusion.

⚠️ **A consequence for the method.** Reading the dispatcher's condition does not protect
from this error: the condition was fully visible, but no one checked it against the configuration
of the test machine. It is more reliable to require that the change ITSELF prints a one-time line to
the log at the place of the real call (with a logger with the prefix `vllm.*`), and to consider
invalid any run in whose log this line is absent.

The correct test machine for this kernel is one with MTP speculation n=2. Both models have
weights: `Qwen3.5-9B-AWQ-asym/model_mtp.safetensors` and
`Qwen3.8-27B-AWQ/model-mtp.safetensors`, so the fast 9B test machine is suitable.
The step was stopped upon exhaustion of the `agy` quota.

## 05.09.2026 - fused GDN kernel: +6% of pure decode, zero end to end

The "engine" step is closed. The kernel `fused_gdn_decode_post_conv_mtp` (HIP extension,
built via `torch.utils.cpp_extension.load` and cached) fuses the update
of the delta rule with gated normalization, saving one kernel launch per layer.
The flag `VLLM_ROCM_GDN_FAST_DECODE`, default value 0.

⚠️ **The path exists ONLY under speculation** - the dispatcher requires `num_spec_decodes > 0`.
A measurement without MTP measures the baseline twice (see the entry above about the invalid measurement).

**Speed (27B, TP=2, MTP n=2, three runs per branch with alternation).**

| context | baseline | fused kernel | gain |
|---|---|---|---|
| 27 tokens, pure decode | 55.58 tokens/s | 59.03 | **+6.22%** |
| 19 935 tokens, pure decode | 46.14 | 49.23 | **+6.70%** |
| 19 935 tokens, end to end | 6.39 | 6.41 | **+0.3%** |

⚠️ **End to end there is no gain.** Prefill on 20 thousand tokens takes 40 seconds and
consumes all the decode saving. For agentic work, where the prompt grows to
tens of thousands of tokens, the kernel gives nothing; it matters only where long
generation on a short request.

⚠️ **The price of the first call.** The branch with the fused kernel systematically has a larger
time to first token: 2.31-2.43 versus 2.13-2.14 s. The difference is stable.

⚠️ **The instrument was lying, and this is worth remembering.** The first protocol counted tokens/s as
`300/total_time`, that is, TOGETHER with the time to first token, and gave "+1.48%".
On a long context the same script counted without TTFT - as a result it came out
physically impossible: decode on 20 thousand tokens (46 tokens/s) supposedly faster than on
twenty-seven (39.7). Both quantities must be of one nature.

**The output is NOT identical on 27B.** The branches diverge at the 76th token (short
context) and at the 11th (long); within each branch generation is deterministic.
On 9B (24 GDN layers) the change was identical, on 27B (48 layers) the change of the order
of addition in fp16 flips the argmax on close logits.

**Quality: no difference is visible.** A paired comparison on 12 cases (a poem in Ukrainian
and synthetic prompts, indicators - repeats and periodicity): baseline 4 degenerations
of 12, the fused kernel 5 of 12. Fisher's exact test gives **p = 1.000**; only
two degenerations from seven different seeds coincide, that is, this is a resampling of the same frequency.
To detect a small difference, about a hundred runs per branch are needed.

**Decision: do NOT enable in production.** There is no end-to-end gain under production load,
the output is not identical, and the instrument's resolution is insufficient to
exclude a small quality loss. The flag remains at default 0; to enable it
with one line, if fast decode on short requests is needed.

**Where the rest of the decode step goes.** The kernel saves ~15 µs per layer - exactly
the launch cost of a small operation on this hardware. The rest is limited by the
memory bandwidth when reading the weights, that is, the direction of GDN fusion is exhausted.

## 05.09.2026 - production mode "agentic-4" and the 4 versus 8 bit matrix

The production mode was switched to the configuration for subagent work: window **262144**,
**four** concurrent streams, offloading of the cache to RAM (32 GB), **vision
enabled**, KV cache int4, speculation disabled (incompatible with streams).
The mode script is `~/models/mode-agent4.sh`, the eight-bit variant with the same
script: `KVBITS=8`.

| | int4 (production) | int8 |
|---|---|---|
| KV cache | 606 031…634 219 tokens | 335 544 |
| parallelism on window 262144 | 2.31…2.42× | 1.28× |

⚠️ The spread 606/634 thousand at the same setting is the familiar bimodality
of memory profiling, not a consequence of the edits.

**Three defects, fixed along the way.**

1. ⚠️ **The offloading buffer REMAINS in `/dev/shm` after the server is stopped.**
   Two starts with `OFFLOAD_GB` 8 and 32 left 40 GiB of abandoned files, after which
   the start with 64 GB failed with "Insufficient space in /dev/shm: 65513 MiB required,
   23337 MiB free". That is, **a second restart of the production mode with offloading simply would not
   have started**. Cleanup of orphans (those not held by any process) was added to
   `run-vllm-qwen.sh` at STARTUP - so it survives both an emergency crash and
   a power outage.
2. ⚠️ **The default cache format in the script was int8**, although the project notes state
   int4. Because of this, the connector-cost test silently measured a cache twice as costly.
   Fixed to `int4_per_token_head`.
3. ⚠️ **`MM` and `MAXPIX` were not passed to the unit** - vision in the installed SERVICE would not
   be enabled at all, although it worked in a manual launch. Added to
   `run-int4-mtp.sh`.

**The agentic work matrix (instrument `agentnyj`, 18 tasks, window 262144 in both
branches, in each branch the first run is a warm-up and is not included in the table).**

| KV cache | clients | quality | time |
|---|---|---|---|
| int8 | 1 | 15/18 | 702 s |
| int8 | 4 | 15/18 | **406 s** |
| int4 | 1 | 16/18 | 719 s |
| int4 | 4 | 15/18 | **409 s** |

**There is no difference either in quality or in speed.** The times coincide within 2.4% on
one client and 0.7% on four. The quality gave 15, 15, 16, 15 - the same
pattern as the matrix of agentic modes of 04.09, that is, one task out of eighteen
floats independently of quantization. Four clients give 1.73× in both branches.

**The only cost of eight bits is the size of the cache**, and hence the parallelism: 1.28× versus
2.31× on the full window. One does not pay for speed and quality.

⚠️ The cold runs of both branches coincided: 910 and 903 s versus 702 and 719 warm.
This is the prefix cache, and without warm-up it would measure itself instead of quantization.

---

## 08.09.2026 - IQ3_S in production: three kernels, no gain, and the limit turned out to be in the group

The previous handover of the work
named the fp16 unpacking traffic of IQ3_S as the bottleneck and proposed
porting the MMQ kernel of llama.cpp. Both claims were checked, the first **refuted**.

### Instrument: paired measurement of prefill

`~/vllm-bench/util097.sh` - stop via `vllm-off.sh`, check
`gpu-health.sh` (code **0 or 1**, not 2), service start, waiting for the port,
then `bench.py` on 300/2300/5900/19600 tokens. The AWQ and IQ3_S numbers were taken one
after another on the same day, on the same test machine.

| Prompt | AWQ | IQ3_S | Ratio |
|---|---:|---:|---:|
| 300 | 656.2 | 247.8 | 0.38× |
| 2 300 | 753.0 | 446.5 | 0.59× |
| 5 900 | - | 491.6 | |
| 19 600 | - | 417.6 | |

The numbers of the handover are confirmed to within ~4%.

### Refutation of the diagnosis

Layer profiling showed: **unpacking - 0.90 ms of 79.7 ms, that is, 1.1%**
of the layer time. The fp16 traffic is not the bottleneck, and fusing the unpacking into the GEMM
cannot gain by definition - there is no ceiling there.

The true limit is **the group size**. IQ3_S has its own scale for every 32 weights,
AWQ - for 128. Four times more frequent scales mean four times more
loads and a broken pipeline, and this is a property of the FORMAT, not of the implementation.

### Three kernels, all correct, none faster

1. **MMQ in the style of llama.cpp** (branch `mmq-iq3s`, commit `90ec907`).
   A new loader modeled on `Q6_K` - copying the current one from llama.cpp
   did not work, the template signatures are incompatible. Layout of `block_iq3_s` (110 B):
   `d` @0, `qs[64]` @2, `qh[8]` @66, `signs[32]` @74, `scales[4]` @106.
   End to end: 386.7 / 398.3 / 324.8 tokens/s - **worse than the current path**.
   ⚠️ Along the way a separate defect was found: the `switch` in `ggml_mul_mat_a8` had no
   `default`, so an unsupported type **silently returned zeros** (Y is taken from
   `new_zeros`). `STD_TORCH_CHECK` was added - precisely it, because `TORCH_CHECK`
   is not available under the headers of the stable ABI.
2. **W3A8 with group 32** (Triton, in the style of our W4A8 for AWQ). The error
   of the output 0.536% - the same as in `Q6_K`, that is, the kernel is correct.
   102.8 ms versus 45.8 for the current path: **0.45×**.
3. **W3A8 per superblock** (one scale per 256 weights). 36.05 ms versus 45.76,
   that is, 1.27× - but the error grows to 1.019%, almost twofold. The gain was bought
   by precisely that from which the format protects.

All three remained in the code behind switches (disabled by default). The branch `mmq-iq3s`
was merged into `main` of the plugin by fast-forward; it was not pushed to `origin`.

### What did win

Writing the unpacked weight at once as `[K, N]` instead of transposing it in the GEMM
(`VLLM_GGUF_KN_MIN`, default **8192**). ⚠️ The first measurement promised +24% on all
layers - and was **false**: the shapes were taken for TP=1. On the real TP=2 shapes
the gain is only on `ffn_down` at M=8192 (+19…24%), while at M=2048-4096 this is
a loss. Hence the high threshold too. This is once again the same lesson: first check
the instrument.

### Side findings

**`num_stages≥2` is mandatory for int8-GEMM.** The rule "one stage everywhere",
learned on the attention kernels, is reversed here: the first version of W3A8 with one
stage and scales inside the loop gave 388 ms, with `tl.static_range(G)` and
two stages - 208 ms, and on superblocks - 36 ms. The one-stage rule
applies precisely to ATTENTION.

**The ceiling of `UTIL` is 0.978, and it is hardware.** `UTIL=0.99` broke the start
deterministically (`vllm/v1/worker/utils.py:454`, BEFORE the weights are loaded):
the display is attached to card 0, the desktop holds ~0.35 GiB, free 15.63 of
15.98 GiB versus the required 15.82. `UTIL` does not affect speed at all -
all prefill points at 0.95 and 0.97 are within the noise of ~4%; the gain is only in the cache:
**673 681 tokens** versus the 262144 window, that is, 2.57×.

**`Restart=on-failure` without a limit cost hours of downtime.** `vllm-service.sh`
makes five attempts of its own; systemd stacked another five restarts on top -
25 model loads in a row on an error that could never pass. Added
`StartLimitIntervalSec=3600` / `StartLimitBurst=2`, and in `--start`/`--restart` -
`systemctl reset-failed`, so that a manual start would not run into the same limit.
Test machines that start the service now stop it themselves on the failure branch.

*(Section removed: the author's local client setup, not related to the engine.)*

*(Section removed: the author's local client setup, not related to the engine.)*

*(Section removed: the author's local client setup, not related to the engine.)*
