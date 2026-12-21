# Breakdown of the int4/W4A8 pipeline: where the time actually goes

Study dated 31.08.2026. The goal is to break prompt processing and generation down into separate
stages, measure each one, and name what is worth speeding up.

## 1. Instruments and caveats

The problem was measured deliberately with **three independent instruments**, because each one sees only
its own level, and none of them alone gives the full picture.

| Instrument | What it sees | File |
|---|---|---|
| End-to-end profile by kernels | time of EACH kernel in a real model run | `~/vllm-bench/profil9b.py`, summary `layer-breakdown.py` |
| Stage breakdown inside the kernel | cost of individual stages inside `_attn_packed` | `~/vllm-bench/stage-probe.py` |
| Machine code analysis | instruction mix, registers, register spilling | `~/vllm-bench/isa.py` |
| Sweep of launch parameters | warps, tile, BLOCK_M, segments | `~/vllm-bench/warps-tile.py`, `attnbench.py` |

**Test machine:** Qwen3.5-9B q4 (GGUF), one RX 6800 card, TP=1, context window 40960, prefix
cache disabled, `enforce_eager=True`.

Three caveats without which the numbers can be misread.

1. **`enforce_eager` inflates the absolute decode time**, because each kernel
   is launched separately instead of as one captured graph. But the time of
   EACH kernel does not depend on the launch method, so the shares remain honest.
   That is why both shares and absolute numbers are given everywhere below.
2. **The linear path of the test machine and of the production model is IDENTICAL** - both GGUF,
   both use the `mul_mat_q*` kernels from llama.cpp, plus occasional unpacking into a
   buffer via hipBLASLt. ⚠️ At first I wrote the opposite here ("in production, AWQ and
   the fork's own path"): that was an error. The fork's own path
   (`rdna_hybrid_w4a16.py`) serves AWQ and GPTQ, not GGUF, and the production unit
   runs exactly `Qwen3.8-27B-UD-Q4_K_XL.gguf`. Hence the conclusions carry over to
   27B for both attention and linear layers, with a correction for its own matrix shapes.
3. **Stage breakdown by disabling** has a known trap: when the computation is removed,
   the data loads that the compiler deems superfluous can be removed along with it.
   Hence, where that is risky, the cost was measured the other way round, by **adding**:
   a pair of identical multiplications was added to the kernel and the difference halved.
   Such a measurement cannot be spoiled by eliminating dead code.

## 2. End-to-end breakdown

### 2.1. Prefill of 32768 tokens

| category | int4 KV cache, ms | share | int8 KV cache, ms | share |
|---|---:|---:|---:|---:|
| linear layers | 35 161 | 60.4% | 35 073 | 48.2% |
| **attention** | **16 867** | **29.0%** | **31 639** | **43.4%** |
| Gated DeltaNet | 4 214 | 7.2% | 4 215 | 5.8% |
| small torch operations | 1 441 | 2.5% | 1 407 | 1.9% |
| copying | 313 | 0.5% | 309 | 0.4% |
| activations | 173 | 0.3% | 175 | 0.2% |
| KV cache writes | 11 | 0.02% | 0.5 | 0.001% |
| mRoPE | 4 | 0.01% | 4 | 0.01% |
| **total** | **58 184** | | **72 823** | |

The linear layers agree to within 0.3% (35 161 against 35 073). This is a control
of the instrument: the only thing that changed was indeed the cache format.

**Attention at 4 bits is twice as cheap as at 8** (16.9 against 31.6 s). Writing to the
cache costs practically nothing: 11 ms for 32 thousand tokens, that is 0.02%.

### 2.2. One decode step

| category | context 32 thousand, ms | share | context 64, ms |
|---|---:|---:|---:|
| linear layers | 12.51 | 45.4% | 15.06 |
| **attention** | **8.92** | **32.4%** | 0.43 |
| small torch operations | 5.29 | 19.2% | 5.25 |
| copying | 0.46 | 1.7% | 0.44 |
| Gated DeltaNet | 0.51 | 1.9% | 0.51 |
| activations | 0.33 | 1.2% | 0.17 |
| KV cache writes | 0.07 | 0.2% | 0.06 |
| **total** | **27.5** | | **21.9** |

Of the 8.92 ms of attention, 8.55 ms falls on the kernel itself (`_attn_packed`, 8 launches, one
per full-attention layer) and 0.38 ms on the reduction of the softmax segments.

With an 8-bit cache, attention costs 12.25 ms, so **the 4-bit cache is also
27% cheaper in decode**, even at half the volume.

### 2.3. Main conclusion: the two parts of the step run into DIFFERENT limits

Per decode step, the model reads **5.383 GB** of weights (4.549 GB of layers plus 0.834 GB of the
output matrix; the input embedding is not read during decode). The measured 12.51 ms for the
linear layers gives **430.6 GB/s, 84% of the 512 GB/s peak**.

The attention kernel reads 268 MB of cache in the same 8.92 ms (8 layers × 4 KV heads ×
32768 × 256 × 0.5 B × 2), that is **30 GB/s, 5.9% of peak**.

> In decode there is nothing to speed up in the linear layers: they are already almost at the
> memory bandwidth limit, and the only way is to shrink the weights themselves. **All the headroom
> for decode speed lies in the attention kernel and in the small operations around it.**
> Prefill is the reverse: there the linear layers dominate (60%), and they are
> compute-bound, not memory-bound.

## 3. What is inside the attention kernel

### 3.1. Composition of the machine code

Compiled code (`~/.triton/cache`, the kernels from exactly this run):

| | prefill kernel (BLOCK_M 32, tile 32) | decode kernel (16, 16) |
|---|---:|---:|
| instructions in total | 7 517 | 2 904 |
| vector registers | 256 (ceiling) | 256 (ceiling) |
| **registers spilled** | **380** | 47 |
| instructions in the tile loop | 3 840 | 1 446 |
| of which matrix multiplications | 1 536 (**40.0%**) | 384 (**26.6%**) |
| of which register spilling | 186 (4.8%) | 16 (1.1%) |
| of which real memory accesses | 377 (9.8%) | 67 (4.6%) |
| of which shifts and masks (nibbles) | 266 (6.9%) | 38 (2.6%) |
| of which waits and barriers | 302 (7.9%) | 137 (9.5%) |

Both kernels sit at the hardware ceiling of 256 vector registers. The main
cause is the accumulators `acc_s0` and `acc_s1`: two [BLOCK_M, 128] arrays in fp32,
that is, at BLOCK_M = 32, 64 registers per lane, a quarter of the whole register file.

It is worth noting separately how the keys are read. In the prefill loop, each
iteration involves **64 single-byte loads** (`buffer_load_ubyte`) and
as many single-byte writes to local memory (`ds_write_b8`): this is a transpose of the K tile,
which the compiler is forced to do byte by byte, because K is read as [channels, tokens], while in memory
the contiguous dimension is the channels.

### 3.2. Cost of individual stages

Disabling (negative numbers) and adding (positive numbers):

| stage | decode, seq 32 thousand | prefill, 4096×4096 |
|---|---:|---:|
| **unpacking of the K and V nibbles** | **−17.2%** | **−15.3%** |
| zero-point correction for V | −4.9% | −9.6% |
| scaling of the accumulators by α | measurement invalid | −6.6% |
| contiguous layout of the nibbles | −0.5% | −4.0% |
| causal mask | −0.3% | −3.6% |
| zero-point correction in Q·K | measurement invalid | −3.0% |
| bitwise extraction of the scales | +0.7% | −2.1% |
| both Q·K products (upper bound) | +10.7% | +57.1% |
| both P·V products (upper bound) | +4.1% | +50.0% |

Three points worth reading carefully.

**The most expensive stage is not the multiplication but the unpacking of the nibbles.** 17% of the
decode kernel's time and 15% of the prefill kernel go to turning half-bytes into numbers.

**The upper-bound cost of the added multiplications in prefill exceeds 100% (57 + 50).** This is
impossible if the stages were independent, and that is exactly why it is evidence: the kernel is bound
by REGISTERS, not by compute capability. Each added live value
pushes others out to memory. Hence the 57% and 50% figures are an upper bound, not a share.

**Two decode measurements are invalid** (marked): the replacement for the removed computation
contained `tl.sum`, which is a cross-lane reduction, costlier than what was removed. The error
of the test machine is visible from the fact that removing work "slowed" the kernel by 5-6%.

### 3.3. Sweep of launch parameters

| change | prefill | decode |
|---|---:|---:|
| 8 warps instead of 4 | +9.7% | +48.0% |
| **key tile 16 instead of 32** | **−7.4% / −7.9% / −9.0%** | +3.2% |
| BLOCK_M 16 instead of 32 | +9.6% | - |
| **BLOCK_M 8 instead of 16 (heads per KV = 8)** | - | **−18.9% / −23.2%** |
| softmax segments 128 instead of 256 | - | −2.1% at 32 thousand, +5.5% at 128 thousand |

Three values for the tile, at lengths 4096, 8192 and 16384: **the gain grows with the
prompt length**, that is, exactly where it is most needed.

The hypothesis "spread the register pressure over more warps"
**is refuted**: 8 warps are worse everywhere, and in decode they are one and a half times worse.

The rule for choosing the number of segments (`clamp(window/128, 64, 256)`) turned out to be nearly
optimal: at 131072 the best is exactly 256, at 32768 the loss is 2%. For the shapes of the
production 27B (12 query heads / 2 KV) it was checked separately: 256 is also the best there,
while 512 and 1024 are one and a half to two times worse.

### 3.4. BLOCK_M at decode: half of the rows work in vain

At BLOCK_M = 16 and eight query heads per KV head, the workgroup
covers BLOCK_Q = 2 query positions. At decode there is only one position, so **exactly
half of the block's rows are masked and computed in vain**. If one takes
BLOCK_M = 8, that is, exactly as many as there are heads per KV head, no excess
rows remain:

| shape | BLOCK_M 16 | BLOCK_M 8 | change |
|---|---:|---:|---:|
| 9B TP=1 (32/4), context 32 thousand | 0.913 ms | 0.747 ms | **−18.9%** |
| 9B TP=1 (32/4), context 128 thousand | 3.044 ms | 2.339 ms | **−23.2%** |
| 27B TP=2 (12/2), context 32 thousand | 0.743 ms | 0.748 ms | +0.7% |
| 9B TP=2 (16/2), context 32 thousand | 0.760 ms | 0.763 ms | +0.4% |

The output at the same time **is bit-identical** (the largest difference is 0.0), so the change
is safe.

⚠️ But only the first shape gains, and this is not a contradiction. With two KV heads
the grid is twice as narrow (2 × 256 segments = 512 workgroups against 1024), and the kernel
is bound no longer by the amount of work but by memory latency: reducing the work per
group makes no sense if there are already too few groups to occupy 72 compute
units. **For the production 27B at TP=2 this change gives nothing**, whereas for the 9B
test machine on one card it is almost a quarter of the kernel time.

## 4. Losses outside the attention kernel

### 4.1. Copying the weights on every pass - 1.33 ms per step

`vllm_gguf_plugin/quantization/linear.py:256`: when the shards q, k and v have different quantization types,
the layer takes the piecewise path, and each shard is taken as
`qweight[start:end, :offset].contiguous()`, that is, **fully copied on each
call**. In Qwen3.5-9B UD-Q4_K_XL this is how all 8 full-attention layers are quantized:
six q4_K [8192, 2304] and two q5_K [8192, 2816], ~318 MB in total per
pass.

By the profile, the cost is 1.33 ms per decode step (about 6% of the step) and ~1.15 ms per
prefill chunk. The weights do not change, so it is enough to make the copy once
at load time.

⚠️ **The end-to-end measurement of 31.08 did NOT confirm this estimate** - see §8.6. The cache
is indeed enabled (8 layers, 24 shards, 99 MiB per rank), but it gives ~1% of decode and
nothing on prefill. The copy volume was also overstated here: 318 MB was counted without division
across the cards; the true figure is 99 MiB per rank.

⚠️ **This applies to the production 27B in the same way, and even more so.** In
`Qwen3.8-27B-UD-Q4_K_XL.gguf` the DIFFERENT quantization types apply to all **17 of 17**
layers with separate q/k/v, that is, each of them goes down the slow path. Together this is
835 MB per pass, that is 417 MB per card at TP=2 - about **1.85 ms per step
of decode** (at 450 GB/s of read and write bandwidth). At the measured 33.6 tokens/s
(29.8 ms per step) this is **6% of every generated token**, and the same amount on
each chunk of prefill.

### 4.2. Normalization split into separate torch operations

⚠️ **A profiling artifact, see §8.8:** it looks like this only under
`enforce_eager=True`. In the server, inductor fuses these operations into one
kernel, so nothing needs to be done here.

`aten::mean`, `pow`, `rsqrt`, `mul`, `add` - 81 calls each per step, in total
about 1.3 ms. This is RMSNorm, which was not fused into one kernel. Part of this will be hidden
by the scheduler during graph capture, but the work itself remains.

### 4.3. Hadamard transform - 0.28 ms per step (1%)

Four matrix multiplications per full-attention layer (forward for q, k, v and inverse
for the output), 32 launches per step. After folding the signs, the matrix and the normalization
into one matrix, this is already cheap, and there is nothing to speed up here.

### 4.4. Cache writes - 0.07 ms per step, 11 ms per 32 thousand tokens

The write kernel is the only one in the pipeline that has neither register spilling nor
occupancy problems. There is nothing to speed up.

## 5. Hypotheses checked that were NOT confirmed

1. **"The GDN wrapper launches ~1650 small kernels per step."** Measured: the whole
   GDN path in decode is 72 launches and 0.51 ms (1.9% of the step). The number 1650
   referred to the unfused PyTorch path and has nothing to do with the current code.
2. **"More warps will relieve the register pressure."** Worse everywhere (see 3.3).
3. **"A contiguous layout of the nibbles will give a lot."** It gives 4% on prefill and 0.5% on
   decode, ten times less than expected from the number of single-byte
   accesses.
4. **"Register spilling eats up to 44% of the loop"** (an assumption from a subagent's analysis).
   Own check: 4.8% in the prefill loop and 1.1% in the decode loop. The spilling
   is concentrated in the prologue, not in the hot loop.
5. **"Re-reading the cache is the bottleneck of prefill."** Refuted already on 30.08:
   doubling BLOCK_M halves the traffic, but for the 8-bit kernel this gives nothing: the reads
   are absorbed by the Infinity Cache of 128 MiB.

## 6. What to do: work queue

⚠️ The section is given in the form in which it was written BEFORE the implementation,
as a fixed forecast. What came true and what did not is in §8.
The largest discrepancies are in items 3 (6% promised, ~1% obtained) and 5 (a speed-up promised,
a slow-down obtained).

Ordered by the ratio of expected gain to risk.

| № | What to do | Gain | Risk | Scope |
|---|---|---|---|---|
| 1 | Key tile 16 on prefill (`_get_tile_size`) | **−8…−9% of the attention kernel** | none | one line |
| 2 | Move the zero-point correction for V out of the loop into the epilogue | −9.6% prefill, −4.9% decode | medium (math with α) | ~15 lines |
| 3 | Cache the contiguous weight shards in the GGUF plugin | **−6% of the decode step on both the test machine and the production 27B** | none | ~10 lines |
| 4 | BLOCK_M = heads per KV, when the query has one token | −19…−23% decode at 4 KV heads, 0 at 2 | none (output bit-identical) | one line |
| 5 | Split the loop into inner and edge tiles (mask) | −3.6% prefill | medium | ~30 lines |
| 6 | Remove the unpacking: the product directly from the nibbles | −15…−17% of the kernel | high | large |
| 7 | P·V in integers (per-channel quantization of V) | up to −13% of the prefill loop | high | large + cache format |
| 8 | Fuse RMSNorm into one kernel | ~−1.3 ms per step | low | medium |

**About item 6.** On gfx1030 there is the instruction `v_dot8_i32_i4`: eight multiplications of
4-bit numbers per clock per lane, twice as many as the current `v_dot4c_i32_i8`.
Triton has no int4 type, so it can be reached only through inline
assembly, which is in effect a hand-written matrix multiplication instead of `tl.dot`. But there is
a way to do this **without loss of quality**: split the 8-bit query into two
4-bit halves (`Q = 16·Q_high + Q_low`) and run two passes of
`v_dot8`. The number of clocks per multiplication stays the same as now, but
the unpacking of the keys disappears entirely - and that is the very 15-17%.

**About item 7.** Currently `P·V` is computed in fp16 (1024 instructions per iteration
versus 512 for the integer `Q·K`), because the value scale is set per token, that is, it
lies on the reduction axis, and it cannot be moved out of the product. If V is quantized
**per channel within a block** (16 tokens), the scale ends up on the output axis, and
the product becomes integer. The price: the V scales grow from 4 B per token to
32 B (or 8-16 B with larger groups), that is, the cache grows by 6-20%.

**What is not worth doing.** Increasing the number of warps; reducing BLOCK_M on
prefill (this is the opposite of item 4, which concerns ONLY decode); touching the
rule for choosing segments; speeding up cache writes, the Hadamard
transform, or GDN. All of this has been measured and gives nothing.

## 7. Where things are

* Profiles by kernel: `~/vllm-logs/pipeline/prof-i4.json`, `prof-i8.json`,
  `prof-shapes.json`; summary - `python3 ~/vllm-bench/layer-breakdown.py i4 i8`.
* Run logs: `~/vllm-logs/pipeline/cherga{1..5}.log`;
  implementation and verification - `cherga-pv{1..8}.log` in the same place.
* Subagent analyses (verify, do not trust): `A-stages.md`, `B-isa.md`,
  `C-layer-ops.md`, `D-gdn.md` in the same place.
* Summary table of speed over two days: `docs/int4-speed-timeline.md`
  (built from `~/vllm-logs/kv9b-*.json`; the numbers are not retyped by hand).
* Measurement scripts: `profil9b.py`, `stage-probe.py`, `isa.py`, `warps-tile.py`,
  `layer-breakdown.py` in `~/vllm-bench/`.
* Check scripts for the edits, in the same place: `ab-int4.py` (A/B in rounds),
  `xcheck.py` (cross-check against the 16-bit kernel on the same data),
  `dot8-probe.py` (item 6), `vgpr-pv.py` (ISA dump under `isa.py`).

## 8. What was done from the work queue and what it gave (31.08.2026)

Items 1-5 and 7 were implemented; item 6 was closed by a measurement; item 8 was not touched.
All numbers below are medians of runs in rounds (the variants alternate, because
successive measurements diverged by up to 20% due to the card heating up), with a spread of
0.5-3%.

### 8.1. Main result: prefill 20% faster

End to end, Qwen3.5-9B UD-Q4_K_XL, TP=2, cache `int4_per_token_head`, W4A8:

| tokens | old kernel | new kernel | change |
|---:|---:|---:|---:|
| 1 183 | 1367.6 | 1373.4 | +0.4% |
| 4 542 | 1345.5 | 1365.3 | +1.5% |
| 8 763 | 1300.6 | 1342.6 | +3.2% |
| 18 148 | 1175.5 | 1267.1 | +7.8% |
| 37 390 | 971.0 | 1096.3 | **+12.9%** |
| 74 105 | 731.2 | 878.9 | **+20.2%** |

The quadratic term of the fit `t(L)` fell from 9.25e-09 to 6.21e-09, exactly by a
third, that is, by precisely the share that attention occupies. Extrapolation to a window of
163840: 455 -> 590 tokens/s. Decode at a context of 32 thousand: 58.87 -> 60.90 tokens/s
(+3.4%), on an empty context 72.41 -> 73.08.

Quality did not suffer: perplexity with paired seeds (101/202/303) 5.9680 /
5.9670 / 5.9627 versus 5.9655 / 5.9644 / 5.9518 - all three slightly lower, that is,
the difference is within the noise.

⚠️ **This applies ONLY to the int4 path.** The production service runs on
`int8_per_token_head`, and that goes through the unified kernel
(`triton_unified_attention.py`), not the packed one. Of what was done, only
item 3 applies to it. The natural next step is to port item 7 to the unified kernel: V there
is also integer, so the same technique should give the same −25%.

### 8.2. Item 7 (P·V in integers) - turned out cheaper than planned

The plan had per-channel quantization of V with a cache growth of 6-20%. This
was not needed: **P is quantized per row** (row maximum -> scale per
row), while V is taken in the form in which it already lies in the cache. The scale
ends up on the output axis, the product becomes `tl.dot(int8)`, and **the cache format does not
change at all**.

| shape | without item 7 | with item 7 | change |
|---|---:|---:|---:|
| prefill, square 4096 | 71.63 | 55.01 ms/layer | **−23.2%** |
| prefill, qlen=2048 at 32768 (server shape) | 541.43 | 401.74 | **−25.8%** |
| decode, context 32768 | 0.8605 | 0.8615 ms/layer | +0.1% |

The error against the 16-bit kernel on the same data did not grow: 1.961e-03 ->
1.963e-03 on prefill, identical to the fourth significant digit on decode.

At decode there is no gain (the tile and block are small, the fixed costs of the row maximum
eat up the saved instructions), so the flag is off there:
`VLLM_ROCM_INT4_PV_INT8=1` - prefill only, `=2` - decode as well, for comparisons.

### 8.3. Item 5 (mask only for edge tiles) - HARMFUL, switched off

The idea was not to compute the sequence mask for tiles that lie entirely
inside the causal triangle. The measurement showed the opposite:

| variant | square 4096 | qlen=2048 at 32768 |
|---|---:|---:|
| initial state | 71.63 | 541.43 |
| + item 5 | 75.13 (**+4.9%**) | 559.21 (**+3.3%**) |
| + item 7 | 55.01 (−23.2%) | 401.74 (−25.8%) |
| + item 7 and item 5 together | 86.03 (**+20.1%**) | 624.27 (**+15.3%**) |

That is, together with item 7 it costs +56% on top of item 7 alone. The mechanism is **not established**:
by the ISA dump both builds have the same 256 VGPR and 107 SGPR, an almost equal
number of spill slots (298 versus 300) and a tile loop body 3497
versus 3503 instructions long with the same composition. Neither register pressure nor code
size explains 56%; what remains is the runtime condition itself inside the loop.
The code is kept behind the flag `VLLM_ROCM_INT4_EDGE_MASK` (default 0).

⚠️ **It was this very item that spoiled the first end-to-end measurement.** It stood
enabled by default, and the `ab-int4.py` harness did not set the flag
explicitly, that is, both arms took its default value, and "item 7" was in fact
measured on top of item 5. This is where both the false +17% in the microbenchmark and the meagre
+1.6% end to end came from. A rule for the future: **every flag must be set in
the tool's configuration explicitly in both states**; one cannot rely on the default value.

### 8.4. Item 4 (BLOCK_M by the number of heads at decode) - confirmed

Decode, context 32768, heads 32/4: 0.8605 -> 0.6699 ms/layer (**−22.2%**), the output
is bit-identical. With two KV heads per rank (the 27B shape at TP=2) there is no
gain: the grid is twice as narrow, and the kernel is bound by memory latency.

### 8.5. Item 1 (tile 16 on prefill) - not merely unnecessary but harmful

⚠️ At first this said "gives −0.0…−0.4%". That was **an error of the tool, not of the measurement**:
the line "+ tile 16" in `ab-int4.py` sets `VLLM_ROCM_INT4_TILE=0`, and zero
means "by the common rule", that is, the same 32. The arm compared a state with
itself, hence the zeros. The same oversight as with the item 5 flag: one cannot rely
on a default value anywhere.

The real measurement comes from the `warps-tile.py` sweep (31.08, after the switch to
integer P·V), and it is unambiguous:

| warps | tile | qlen=8192 | qlen=2048 at 32768 |
|---:|---:|---:|---:|
| 4 | 16 | 284.94 | 533.45 |
| 4 | **32** | **219.57** | **398.57** |
| 4 | 64 | 277.03 | 520.46 |
| 8 | 16 | 360.13 | 678.95 |
| 8 | 32 | 325.19 | 605.86 |
| 8 | 64 | 301.55 | 572.29 |

Tile 16 costs +30% of kernel time versus 32, tile 64 costs +26…+31%. Eight warps
are worse everywhere, as before. At decode tiles 16 and 32 taken separately are indistinguishable
(0.7716 versus 0.7792 ms), tile 64 is worse by 30%.

Both old conclusions (tile 32, four warps) were re-measured precisely because they had been
made BEFORE item 7, and that changed the register pressure (spill slots 376 -> 298).
They held.

### 8.6. Item 3 (cache of contiguous GGUF shards) - gets enabled but gives ~1%

The cache works: 8 layers, 24 shards, **99 MiB per rank**. End to end it gave +0.9%
of decode on an empty context and +1.0% at 32 thousand, and nothing on prefill, whereas
the profile promised 6%. The estimate in §4.1 is overstated at least threefold; such
things must be measured end to end, not by the sum of profile rows.

⚠️ **Disabled by default, because it brought down the production server.** The mixed layers in the 27B number
17, not 8, and the copies live alongside the combined tensor (it cannot
be freed, see below). At a window of 163840 and `gpu-memory-utilization 0.86` the service
ran out of memory: "2.69 GiB KV cache is needed, which is larger than the
available KV cache memory (1.89 GiB)" - five failed starts in a row, until
I matched the time of the failures against my own edit. One percent of decode is not worth
a third of the context window, so `VLLM_GGUF_SHARD_CACHE` defaults to `0`.

Two pitfalls were found along the way, both cost empty runs:

* **`qweight` must not be freed.** It is a module parameter, and torch.compile
  keeps it as a graph input with a hard-coded shape. The graph cache key does not
  take `VLLM_GGUF_SHARD_CACHE` into account, so a graph compiled without the cache
  is picked up by a run with the cache, and the server crashes right at start-up with
  `wrong number of dimensions1 for op: input`. This is exactly how the run failed to come up
  three times in a row. Now the combined tensor stays in place (the price is those
  99 MiB), and the harness erases `~/.cache/vllm/torch_compile_cache` before each
  arm: otherwise the second arm silently executes the graph of the first.
* **The plugin logger was invisible.** vLLM configures handlers only for the
  `vllm.*` tree; messages of a logger named `vllm_gguf_plugin.*` disappeared
  without a trace. Because of this two diagnostic runs showed "the cache was not enabled
  even once", although it was being enabled. The name was changed to `vllm.gguf_plugin.linear`.

### 8.7. Item 6 (multiplication directly from the nibbles) - closed by a measurement

Product 32×256×32, 64 iterations, the baseline is the existing kernel (`tl.dot(int8)` **together
with the unpacking of the nibbles**):

| method | µs | against baseline | correctness |
|---|---:|---:|---|
| `tl.dot(int8)` + unpacking (as now) | 36.64 | - | reference |
| `v_dot8`, 8-bit query, two passes | 55.23 | +50.7% | difference 0 |
| `v_dot8`, two instructions in one insertion | 90.51 | +147.0% | ⚠️ wrong, 1133 |
| `v_dot8`, 4-bit query, one pass | 36.37 | −0.8% | difference 0 |

The four-bit variant is the limit of the possible: there is no unpacking in it at all,
and the gain is still zero, that is, the multiplication itself through inline assembly is
about 15% slower than `tl.dot`. The reason is not the instruction but the
**rebuilding of the operands**: `tl.inline_asm_elementwise` requires both
arguments in the shape of the result `[M, T]`, so each of the 32 steps over the channels
builds two such tensors anew, whereas `tl.dot` keeps them in local
memory and permutes them once per tile. This cannot be worked around within Triton;
what remains is to write the matrix multiplication in assembly from scratch, and that is a separate job.

### 8.8. Item 8 (fuse RMSNorm) - nothing needs to be done

The profile in §4.2 showed normalization split into `aten::mean`, `pow`,
`rsqrt`, `mul`, `add` - 81 calls each per step. But the profile was taken with
`enforce_eager=True` (`profil9b.py:108`), because otherwise decode goes through the captured
graph and the profiler sees one single call. **The server does not work that
way**: `CompilationMode.VLLM_COMPILE` is enabled in it, and inductor fuses these
operations on its own.

Verified by the generated code in `~/.cache/vllm/torch_compile_cache` after
starting the production 27B: of 802 files, 362 contain `rsqrt`, and in 352 of them the same
kernel has a reduction. The kernel names speak for themselves:
`triton_per_fused__to_copy__unsafe_view_add_clone_mean_mul_pow_rsqrt_silu_…`
and `triton_red_fused__to_copy_add_fused_add_rms_norm_…`.

⚠️ **The more general conclusion: the numbers of §4.2 describe a program other than the one that runs.**
A measurement under `enforce_eager` is truthful for the kernels (they are the same) but false for
everything that inductor fuses, that is, precisely for chains of small torch
operations. Next time such profile rows must first be checked against the
generated code, and only then put into the work queue.

## 9. Code review of 31.08: what else turned up

### 9.1. The same technique gives +24% to the production int8 path

The unified kernel (`triton_unified_attention.py`) serves the
`int8_per_token_head` cache, the very one the service runs on. The values there lie
in the cache **already as integers**, but `_cast_kv_tile` casts them to fp16, and the product
P·V runs in fp16, exactly as it did in the packed kernel before §8.2. Moreover, here
it is even simpler: the quantization is symmetric (scale `max|x|/127`, no
zero point), so no correction is needed at all.

End to end on 9B, int8 cache, TP=2:

| tokens | before | after | change |
|---:|---:|---:|---:|
| 4 542 | 1272.5 | 1301.0 | +2.2% |
| 8 763 | 1215.2 | 1268.1 | +4.4% |
| 18 148 | 1065.8 | 1152.6 | +8.1% |
| 37 390 | 822.1 | 946.9 | **+15.2%** |
| 74 105 | 559.7 | 691.6 | **+23.6%** |

The quadratic term 1.552e-08 -> 1.060e-08 (−31.7%). By the fit, at a window of
163840 this is 315 -> 418 tokens/s (+32.7%), and it is exactly there that attention takes 80% of
prefill time. Perplexity with paired seeds: +0.0028, +0.0020, −0.0002; the mean
+0.0015 against a noise bound of 0.018, that is, ten times smaller than the tool's error.
Flag `VLLM_ROCM_INT8_PV_INT8`, default 1 (prefill only).

### 9.2. Byte reads of KV: an attempt and a failure

The breakdown of machine code by source lines showed where the time really is:

| what | instructions | of which |
|---|---:|---|
| unpacking the nibbles (`unpack_int4_nibbles`) | 415 | only 128 are the arithmetic itself; the other 287 are moves through local data share one byte at a time (`ds_write_b8` × 128) |
| loading K | 111 | 32 × `buffer_load_ubyte`, a byte per lane |
| loading V | 122 | the same |

That is, **the unpacking arithmetic is cheap, and what is expensive is the data movement**. Two
attempts to fix this gave NOTHING:

* the hints `tl.max_contiguous` and `tl.multiple_of` on offsets and strides:
  the machine code did not change by **a single instruction**;
* removing the mask along the head axis (it is identically true when the head divides
  into the packing without remainder, and it was precisely what should have prevented merging): also
  no change at all.

Conclusion: the byte granularity here is a consequence of **the layout of the operands
of `tl.dot`**, which Triton chooses to suit the multiplication itself, and not a consequence of masks or
a lack of hints. It can be fixed only by writing the loading and
the moves through local data share by hand, that is, at the same price as
item 6. The dummy levers have been removed from the kernel.

### 9.3. Why item 5 slows things down - still unknown

The hypothesis was this: the runtime condition breaks up the memory clauses (there turned out
to be 18 of them in the build with item 5 instead of 48), and on RDNA2 there is nothing else to hide
the latency of global reads with: there is no asynchronous copy.

It was not possible to test it with a clean experiment, and the reason is instructive. The probe,
a branch whose both arms compute the same thing, **the compiler merged back into
one**: `if c: X else: X` is simplified to `X` by any optimizer. The second
attempt took the condition `context_len >= 0`, hoping that the sign was unknown
to the compiler, but it was folded too. The machine code of both variants has exactly 71
branches, the same as the baseline.

So the hypothesis is neither confirmed nor refuted. What IS known for certain: the difference
is not in register pressure (256 VGPR in both), not in the number of spill slots
(298 versus 300), not in code size (3497 versus 3503 loop instructions), and not in
the composition of instructions. The practical conclusion does not depend on this: item 5 is switched off.

### 9.4. Checked and rejected

* **Fold the zero point of V into the product itself** instead of the correction accumulator: V has
  the shape [tile, head/2], so the subtraction would cost 8192 operations per
  iteration versus 2048 for the current reduction. More expensive.
* **Remove the row mask from the scores.** `q_mask` is identical to the write mask, so
  invalid rows do not end up anywhere anyway. The gain is 0.2%, while the change affects
  what invalid rows compute in the three-dimensional path. Not worth the risk.
* **Glue the query quantization into one kernel.** Currently these are six separate torch
  passes over Q, but they are outside the bottleneck: ~0.2% of prefill time.
* **The redundant `& 0xF` after a shift by 4.** The compiler already eliminates it: only
  the shift itself remains in the machine code.

### 9.5. End to end on the PRODUCTION model: +31% prefill, +41% at the working window

Qwen3.8-27B UD-Q4_K_XL, cache `int8_per_token_head`, window 163840, TP=2,
the service configuration, both arms in one run:

| tokens | fp16 | integers | change |
|---:|---:|---:|---:|
| 2 390 | 396.7 | 409.5 | +3.2% |
| 8 763 | 369.2 | 399.2 | +8.1% |
| 18 148 | 323.9 | 360.2 | +11.2% |
| 37 390 | 242.3 | 294.8 | **+21.7%** |
| 74 105 | 162.4 | 212.7 | **+31.0%** |
| decode, empty context | 25.91 | 26.66 | +2.9% |
| decode, context 32 thousand | 20.60 | 21.12 | +2.5% |
| quadratic term `b` | 5.568e-08 | 3.573e-08 | **−35.8%** |
| prefill at 163840 (fit) | 90 | 127 | **+41.1%** |
| KV cache, tokens | 175 542 | 203 337 | **+15.8%** |

The share of attention at the production window fell from 81.9% to 74.1%. The gain grows with
the prompt length precisely because the quadratic term decreases, and this hits
the bottleneck of agentic work directly.

⚠️ **Correction: "the KV cache grew by 15.8%" was an artifact, not an effect.**
At first I attributed to the edit a cache growth from 175 542 to 203 337 tokens. Four
starts in a row showed that this number is **bimodal and does not depend on the
flags**: PV=0 gave 175 542, PV=1 gave 203 337, then PV=1 gave 175 542 again, and
PV=1 with Q·K gave 203 337. Memory measurement in vLLM takes the peak consumption of
a trial run, and it wanders between two values depending on what
managed to get compiled and allocated. This difference cannot be attributed
to the edit.

Real cache growth comes only from changing the format: int4 instead of int8 is 379 562
tokens against 175-203 thousand, that is, almost twice as many.

### 9.6. Q·K in integers: int8 caught up with int4

The next step of the same idea. In the unified kernel the keys lie in the cache
as integers but are cast to fp16 together with the query. We quantize the queries on
the host to int8 with a scale per (token, head): the scale ends up on
the ROW of the score, that is, off the reduction axis. Both quantizations are symmetric, so
there are no zero-point corrections on either side (unlike int4, where
`Q_sum · k_zp` has to be subtracted).

9B, int8 cache, TP=2, end to end:

| configuration | prefill 74 thousand | `b` | at 163840 (fit) |
|---|---:|---:|---:|
| as it was, both products in fp16 | 559.7 | 1.552e-08 | 315 |
| + integer P·V | 701.7 | 1.054e-08 | 422 |
| **+ integer Q·K** | **877.1** | **6.396e-09** | **584** |
| for comparison: int4 + W4A8 | 878.9 | 6.211e-09 | 590 |

Altogether int8 became **1.57 times** faster on prefill, and the quadratic term fell by
58.8%. Perplexity with paired seeds: −0.0003, −0.0009, +0.0031: zero within the
noise of 0.018.

⚠️ **A consequence that changes the choice of cache format.** Until recently int4 was faster than
int8 on prefill (which is exactly why on 21.08 the production service was left on int8: int4 gave
~110 tokens/s versus 221 on a prompt of 60 thousand). Now the two paths have converged: 877.1
versus 878.9 tokens/s, quadratic terms 6.40e-09 versus 6.21e-09, a difference
within the drift of the test machine. So the choice is no longer about speed:

* **quality**: int8 is better: perplexity 5.940 versus 5.965, that is, int4 costs
  about 0.4% (the same order for which W4A4 was rejected);
* **window**: int4 holds twice as much, and only with it does 262144 fit.

Flag `VLLM_ROCM_QK_INT8`; it requires `VLLM_ROCM_INT8_PV_INT8` to be enabled,
because without it the values are cast to the query type, and that is now integer.

### 9.7. Choosing the cache format for the service: three arms on the 27B itself

Window 163840, three configurations in one run
(`~/vllm-bench/queue-27b3.sh`):

| configuration | 37 thousand | 74 thousand | 163840* | decode 32 thousand | KV cache |
|---|---:|---:|---:|---:|---:|
| int8, both products in fp16 (as in the morning) | 242.3 | 162.4 | 90 | 20.60 | 175 542 |
| int8 + integer P·V | 302.0 | 223.3 | 136 | 21.60 | 175 542 |
| int8 + integer P·V and Q·K | 342.4 | 270.5 | 179 | 21.20 | 203 337 |
| **int4 + W4A8 (both integer)** | 336.9 | **273.4** | **187** | **21.94** | **379 562** |

`*`: by the fit `t(L) = c + a·L + b·L²`, not by measurement.

Two conclusions. First, **the int8 path was sped up 1.67 times** on a long
prompt (162.4 -> 270.5) and twofold at the working window (90 -> 179). Second,
**int4 and int8 became equal in speed** (273.4 versus 270.5), so the reason
to keep the service on int8 is gone, while int4 gives an almost twice larger cache.

The service was moved to `int4_per_token_head` on 31.08. The price is quality: on the 9B test machine
the perplexity of int4 is 5.965 versus 5.940 for int8, about 0.4%; on the 27B it was not measured.
Reverting is `KV=int8_per_token_head` in `run-int4-mtp.sh`; the speed will be
practically the same.
