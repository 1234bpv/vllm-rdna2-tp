# W4A4 on gfx1030: state and next steps

Updated 01.09.2026, after the end-to-end measurement of the integrated version.

## What was done

The "4-bit weights AND 4-bit activations" path for linear layers: a custom HIP kernel on
`v_dot8_u32_u4`, an activation quantizer, integration into vLLM under the flag
`VLLM_ROCM_W4A4` (a threshold by token count; on decode it falls back to W4A16).

### Kernel

| kernel | TOPS | vs hipBLASLt fp16 (20.2) |
|---|---:|---:|
| prototype, signed nibbles, scale per row | 54.8 | ×2.71 |
| production format, scale per row | 50.5 | ×2.50 |
| **production format, scale per group + single sA** | **49.3** | **×2.44** |
| instruction ceiling `v_dot8` | 92.6 | — |

### End to end on the 9B-AWQ measurement script (TP=2, window 32768, chunk 4096)

| branch | prefill 2 390 | 8 763 | 18 148 | linear part | perplexity |
|---|---:|---:|---:|---:|---:|
| baseline W4A16 | 1795 | 1732 | 1610 | 1886 | **6.675** |
| W4A4, all layers | 3186 | 2855 | 2504 | 3265 | 8.003 |
| W4A4, `SKIP_ROW=1` | 2570 | 2377 | 2140 | 2653 | 7.089 |

That is, +77…+55% of prefill for +19.9% of perplexity, or +43…+33% for +6.2%.

## Why it is still DISABLED in production

The quality price is too high. For comparison, moving KV to int4 cost 0.4% of
perplexity, while here the cheapest variant costs 6.2%. The project has a documented
sensitivity precisely to the quality of Ukrainian generation (degeneration, glitch of
rare tokens), and a surcharge of this size would certainly worsen it.

Therefore the default value is `VLLM_ROCM_W4A4=0`. Enabling it is a deliberate decision for
a task where prefill speed matters, not text quality.

## Hypotheses: state

| hypothesis | verdict | numbers |
|---|---|---|
| activation scale per row | **unusable** | perplexity 168.7 against 6.66 |
| scale per group of 128 | **works** | 8.15 in the substitute, 8.00 in the kernel |
| outliers sit in `down_proj`/`o_proj` | **confirmed** | these two layers 7.39, the rest 7.01 |
| the kernel computes correctly | **confirmed** | substitute 168.735 against kernel 168.301 |
| occupancy is the kernel limit | **NO** | doubling the waves gave −37% |
| direct load into LDS | **removed from the plan** | it frees registers, but the limit is not in them |
| single sA buffer | **works** | +5.2% |
| padding rows in LDS | **mandatory** | without it 11.2 against 52.1 |
| Hadamard rotation on the activation side | being measured | — |

## What is left to check

1. **The full Hadamard rotation** (QuaRot). The measurement above checks only
   the activation side: we rotate, quantize, rotate back, the weight is unchanged. This is
   an optimistic bound. A real implementation requires rotating and REquantizing
   the weights offline - that is, unpack, rotate within groups of 128,
   requantize with RTN, pack back. Hours of work, and it adds its own
   error (the AWQ scale fitting is lost). Take it up only if the activation
   measurement shows a substantial gain.
2. **An exception for individual channels** (the Atom approach): keep the worst activation
   channels in fp16. Cheaper than rotation, but breaks the evenness of groups of 128,
   on which the whole kernel rests.
3. **Variant A8** (8-bit activations, 4-bit weights) as a compromise: the quality price
   should be within a percent, and the gain between W4A16 and W4A4. The kernel framework is the
   same, only the instruction (`v_dot4_i32_i8`) and the LDS layout change.
   ⚠️ This is the most probable practical path: 8 bits for activations remove
   the outlier problem almost entirely.
4. **The rest of the gap in the kernel**: 49.3 against a ceiling of 92.6. It was measured that neither
   occupancy, nor LDS reading, nor traffic volume is the limit; what remains is the operand
   feed with an 8×4 microtile. Ideas: another tile shape with single sA
   (LDS is now freer), a permutation of the thread↔output correspondence.

## Instruments

* `VLLM_ROCM_W4A4` - threshold in tokens (0 = disabled).
* `VLLM_ROCM_W4A4_SKIP_ROW` - do not let W4A4 into `down_proj` and `o_proj`.
* `VLLM_ROCM_W4A4_SIM` - a PyTorch substitute without a custom kernel: 1 scale per
  row, 2 per group, 3 only non-Row, 4 only Row, 5 Hadamard all, 6 Hadamard
  non-Row. Serves to separate the scheme from the implementation.
* `~/vllm-bench/int4-prodg1.hip` - prototype of the production kernel, self-checking.
* `~/vllm-bench/occ-sweep.hip` - measurements of occupancy and LDS variants.
* `~/vllm-bench/queue-group.sh` - end-to-end measurement of three branches.

---

# W4A8 for linear layers: the design

Written 02.09.2026, before implementation.

## Why A8

The quality price of 4-bit activations is too high even with rotation. Eight bits give
256 levels instead of 16, so channel outliers cease to be a problem almost
entirely - by estimate, the price is within a percent without any rotation.

## Expected gain

Instruction ceiling on RX 6800: `v_dot4_u32_u8` - **46.46 TOPS** against 92.58 for
`v_dot8_u32_u4`, that is, half as much. By our implementation share (49.3 of 92.6
= 53%) one should expect **~24.6 TOPS**.

The current prefill path - unpack the weight into a buffer and multiply `torch.mm`
through hipBLASLt: 20.1-23.2 TOPS minus ~15% for the unpacking itself, that is,
effectively ~17.2.

A model fitted on the measured W4A4 (linear part ×1.73 with a kernel
of 49.3 against 17.2): let `T = G + R`, where `G` is the GEMM time, `R` is the rest.
From ×1.73 it follows `R = 0,54·G`. Then for A8 (`G8 = G·17,2/24,6 = 0,70·G`)
the time becomes `1,24·G` against `1,54·G`, that is **×1.24 on the linear part**.
Plus the unpacking buffer disappears (178 MiB per rank).

## Arithmetic

```
x_k = (u_k - 128)·sa_g,  u unsigned 8-bit
W_k = (q_k - zp_g)·sw_g, q unsigned 4-bit
Σ x·W = sa_g·sw_g·[ udot4-sum − zp_g·Su_g + 128·(G·zp_g − Sq_g) ]
```
`Su_g` is the sum of unsigned bytes over the group (given by the quantizer),
`E_g[n] = 128·(G·zp_g − Sq_g)` is up to ±245760, so **float, not int16**
(unlike W4A4, where 8·(G·zp − Sq) fit into int16).

## Layout

⚠️ `udot4` requires FOUR BYTES in each operand, while the weights lie in nibbles.
So the weight has to be unpacked into bytes **when writing to LDS**:
```
lo = (v & 0xF) | ((v & 0xF0) << 4) | ((v & 0xF00) << 8) | ((v & 0xF000) << 12)
```
one weight word (8 nibbles) gives two LDS words of 4 bytes.

Because of this a group in both activations and weights takes 32 words instead of 16, and per
iteration we take ONE group, not two:

| array | size | bytes |
|---|---|---:|
| `sA[128][34]` single | activations as bytes | 17 408 |
| `sB[2][64][34]` double | weights unpacked into bytes | 17 408 |
| scales | Su, sa, sw, zp, E | ~2 560 |
| **total** | | **~37 400** |

One block per CU fits - just as in W4A4 (where it was measured that no more is
needed: doubling occupancy makes it WORSE by 37%).

The ratio of reads to multiplications is the same as in W4A4: per word 8 reads of A and 4
reads of B give 32 `udot4` instructions. There are twice as many instructions per group
(32 words × 32 against 16 × 32), which exactly matches the twice lower ceiling.

⚠️ The byte order must match the nibble order in the weights. The weights lie in
the exllama shuffle: position `p` of word `w` carries `k = w*8 + shuf[p]`,
`shuf = {0,2,4,6,1,3,5,7}`. So activation word `2w` carries `shuf[0..3]`, and
`2w+1` carries `shuf[4..7]`.

## State of work

Three subagents were launched in parallel: the GEMM kernel, the activation quantizer, and
a reconnaissance of existing multiplication paths in vLLM for integration points.

## Refinement of the design: SIGNED activations remove the correction

The original design took unsigned activations with offset +128 and `v_dot4_u32_u8`. Then
the term `128·(G·zp − Sq)` appears in the expansion, which has to be stored for each
pair (column, group). For 27B that is 2 bytes × parameters/128 ≈ **195 MiB per
card** - too expensive, and one more array in LDS.

Signed activations do not need this. Let us shift the weights into the signed range:
`q_s = q − 8` (from −8 to 7), `zp_s = zp − 8`. Then
```
W_k = (q_k − zp_g)·sw_g = (q_s,k − zp_s,g)·sw_g
Σ x·W = sa_g·sw_g·[ Σ a_k·q_s,k − zp_s,g·Sa_g ]
      = sa_g·sw_g·[ sdot4(a, q_s) − zp_s,g·Sa_g ]
```
where `a` is SIGNED 8-bit (`sa = max|x|/127`), `Sa_g = Σ a_k` (a signed sum,
may be negative). **No correction on the weight side.**

The offset by 8 is applied while unpacking nibbles into bytes, that is, where we
have to rewrite the weight into LDS anyway:
```
byte = ((nibble − 8) & 0xFF)      // two's complement, −8..7
```
There is no overflow: |a·q_s| ≤ 127·8 = 1016, per group of 128 ≤ 130 048, int32
with a large margin.

The instruction is `__builtin_amdgcn_sdot4` (`v_dot4c_i32_i8`, the compact VOP2 form,
that is, the code is also twice shorter).

⚠️ The prototype already written and checked (`~/vllm-bench/int8-prod.hip`) is
unsigned. Its speed must be the same (the same number of instructions,
one addend fewer in the epilogue), so we measure it, and for integration we make
the signed variant.

## Measurements of W4A8 prototypes (02.09, 00:35-00:50)

| kernel | ms | TOPS | correctness |
|---|---:|---:|---|
| `int8-prod` (unsigned activations + correction E) | 14.60 | 25.00 | matches |
| **`int8-prods` (signed, without correction)** | 14.40 | **25.33** | matches |
| for comparison: W4A4 (`int4-prodg1`) | 7.39 | 49.38 | matches |
| for comparison: hipBLASLt fp16 `torch.mm` | 18.07 | 20.21 | — |

The signed variant not only removes ~195 MiB per card, but is also slightly FASTER
(25.33 against 25.00) - one array fewer in LDS and one addend fewer in the epilogue.
LDS 36 864 B against 37 376.

Share of the instruction ceiling: 25.33 / 46.46 = **54.5%** - the same as for
the four-bit kernel (49.4 / 92.6 = 53.3%). That is, the implementation is equally efficient
in both, and the difference between the paths is exactly the difference of ceilings.

Activation quantizer: **0.107 ms** against 14.4 ms of multiplication = **0.73%**
(for the four-bit one it was 2.4%). Dequantization error 2.04%.

The price of eight bits against fp16 on data with ×60 outliers: **2.39%** (for four
bits 17.9%). An independent check from the specification gave 2.1-2.3% against
17-21% - that is, 8-9 times less.

⚠️ A hint that the subagent correctly rejected: I suggested subtracting 8 from
all bytes with one word (`lo - 0x08080808`). This is WRONG - for nibbles
smaller than 8 in 32-bit arithmetic an inter-byte borrow arises. It has to be subtracted
for each nibble separately.
