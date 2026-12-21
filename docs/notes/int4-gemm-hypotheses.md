# int4 GEMM on gfx1030: list of hypotheses and their status

Updated 01.09.2026. The best kernel is `gemm_i4_v13<128, 64, 8, 4>`,
**52.1 TOPS** against 20.2 for hipBLASLt fp16 (×2.58), 56% of the peak 92.58.
Measurement script: `~/vllm-bench/int4-gemm.hip`, the correctness of each variant is checked
against a direct calculation (12 random elements).

## Measured breakdown of losses

| kernel state | TOPS | cost of the component |
|---|---:|---:|
| real kernel | 52.14 | - |
| without scale arithmetic (D3) | 53.45 | 2.5% |
| without LDS reads in the loop (D4) | 55.82 | 7.1% |
| neither LDS nor staging (D5) | 57.81 | 10.9% |
| ceiling of the `v_dot8_i32_i4` instruction | 92.58 | - |

⚠️ Even with EVERYTHING removed, a gap of 1.6 times remains. It is created by the operand
supply: 64 multiplications need 12 reads, and this cannot be removed as long as
the micro-tile is 8×4. The number 93.27 from "D1 unrolled without scales" is NOT an achievable
target: there the compiler folds the operands into constants, and only the
multiplications remain, that is, it is the same `dot-peak`, not GEMM.

## Checked and closed

| hypothesis | verdict | numbers |
|---|---|---|
| ladder int8 ×2 / int4 ×4 | confirmed | 23.21 / 46.46 / 92.58 |
| we hit the memory bandwidth | NO | 45% used |
| higher occupancy would help | NOT ESTABLISHED (the measurement was wrong) | see below |
| the LDS crossbar is to blame | NO | reads cost 7.1% |
| the amount of global traffic is to blame | NO | half as much - worse |
| group scales from global memory | **YES** | 37 -> 50 |
| unrolling the inner loop | harmful | 50.1 -> 46.2 (registers 136 -> 220) |
| reading in pairs (`ds_read_b64`) | **helps** | 50.0 -> 52.1 |
| reading in fours (`ds_read_b128`) | harmful | 47.7 |
| micro-tile 8×8 | harmful | 38.8 |
| micro-tile 4×8 | harmful | 50.1 |
| double buffer + read-ahead | **helps** | 29.1 -> 31.4 |
| wide global reads | **helps** | 31.4 -> 35.7 |
| one barrier instead of two | **helps** | 35.7 -> 36.6 |
| two groups per staging | **helps** | 36.6 -> 37.1 |
| addressing with immediate offsets | already so | 2 increments for 12 reads |
| `s_setprio` around the staging | at the noise level | 52.32 against 52.02 (+0.6%) |
| changing the block order | harmful | 50.43 - the data is in the Infinity Cache anyway |

## Not checked

| hypothesis | why interesting | cost of checking |
|---|---|---|
| **direct load into LDS** (`buffer_load ... lds`) | bypasses registers, and they are what limits (148 out of 128 for 8 waves) | medium; the path is CONFIRMED - see the caveat below |
| **XOR swizzling** instead of padding | frees 6% of LDS, may allow a larger tile | medium |
| **exchange through DPP** - RE-MEASUREMENT | gave zero under the old limit | LOW VALUE: LDS reads cost only 7.1%, that is, this is the ceiling of the gain, and DPP adds vector instructions instead |
| behaviour on RX 6800 XT | with TP=2 the slower card sets the pace | low |
| cost of activation quantization | estimated at ~2%, not measured | medium |

## Checked 01.09: occupancy is limited by LDS, not by registers

The kernel takes **55 296 B of LDS** per block of 256 threads. On gfx1030 in CU mode
one CU has 65 536 B - that is, exactly ONE block fits: 8 waves per CU,
**2 per SIMD**. The kernel takes 148 registers, which would be enough for 6 waves.

Measurement with the `amdgpu_waves_per_eu(N,N)` attribute (`~/vllm-bench/occ-sweep.hip`):

| waves requested | VGPR | TOPS |
|---:|---:|---:|
| 1 | 148 | 52.04 |
| 2 | 148 | 51.95 |
| 3 | 148 | 51.58 |
| 4 | 148 | 52.03 |
| 6 | 148 | 52.03 |
| 8 | 148 | 32.30 |

Neither the registers nor the time change from 1 to 6 - precisely because the real limit
is different, and the request does not touch it. So the old conclusion "higher occupancy
does not help" is NOT proven: the occupancy never changed. The question remains
open, and it can be checked only by cutting LDS.

⚠️ The numbers 52.04 were obtained with a harness in which the correctness check was WRONG:
the reference took unsigned half-bytes, while the prototype `v13` computes signed ones. This does not
spoil the timing (the same machine code, and it agrees with the 52.14 of the main measurement script), but
the example itself is one more case of the rule "check the instrument first".

Ready variants with reduced LDS (size computed, build passes):

| variant | LDS per block | blocks per CU |
|---|---:|---:|
| current | 55 296 B | 1 |
| `gemm_lds_nopad` (without padding) | 52 224 B | 1 |
| `gemm_lds_a` (single sA) | 36 864 B | 1 |
| `gemm_lds_single` (both single) | **27 648 B** | **2** |

That is, only a complete abandonment of double buffering gets to two blocks per CU.
And it once gave +8% - but that was at the 37 TOPS limit.

## Checked 01.09: `buffer_load ... lds` exists but has a rigid layout

The builtin `__builtin_amdgcn_raw_ptr_buffer_load_lds` compiles for
gfx1030 and gives exactly what the ISA document promises:

```
s_mov_b32 m0, 0
buffer_load_dword v0, s[4:7], 0 offen lds
```

⚠️ But the mapping of lanes to addresses is **rigid**: lane `i` writes to address
`M0 + offset + i·4`. Therefore:

* the layout in LDS must be contiguous - **row padding is impossible**;
* XOR swizzling on write is also impossible.

And it was row padding that once gave the largest single jump
(9.63 -> 23.13 TOPS). That is, direct load and padding are mutually exclusive,
and the gain from freeing registers would have to be paid for with bank conflicts.
This can be bypassed only by choosing a tile shape such that the contiguous layout itself
causes no conflicts (for example, when the tile row is not a multiple of 32 words).

Besides, the D4/D5 measurement bounds the prize itself: staging (global memory ->
registers -> `ds_write`), which direct load removes completely, costs
55.82 -> 57.81, that is, **3.6%**. The rest of the justification is freed registers and through
them occupancy, and that is an assumption obtained under the OLD 37 TOPS limit. So first
re-measure occupancy (`~/vllm-bench/occ-sweep.hip`), and only if it really
drives the speed - take up direct load.

## Next steps

1. **Integration into vLLM** and an end-to-end measurement - the main goal.
2. The main unused lever in the kernel itself is **direct load into LDS**:
   it frees registers, and they are what keeps us from the 8×8 micro-tile
   (38.8 TOPS because of register pressure against 52.1 on 8×4). This is the only way
   to reduce 12 reads per 64 multiplications, that is, the only way past 60 TOPS.
3. XOR swizzling is the same goal from another side: freeing 6% of LDS.
4. The A8 variant with the same harness.
5. Perplexity on 9B after integration.
