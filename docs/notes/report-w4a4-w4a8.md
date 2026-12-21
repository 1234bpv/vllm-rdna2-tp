# W4A16, W4A4 and W4A8: speed, quality, memory

Report on the measurements of 01-02.09.2026. All numbers are measured, except those explicitly marked
as calculated from tensor shapes. Machine: RX 6800 (60 CU) + RX 6800 XT (72 CU),
gfx1030, 1600 MHz, tensor parallelism 2, ROCm 7.2.4.

## 1. What these three paths are

| path | weights | activations | instruction | instruction ceiling |
|---|---|---|---|---:|
| **W4A16** (original) | 4 bit | fp16 | unpack the weight into a buffer, then `torch.mm` through hipBLASLt | 23.21 TOPS (fp16) |
| **W4A8** | 4 bit | 8 bit, signed, scale per group of 128 | `v_dot4c_i32_i8` | 46.46 TOPS |
| **W4A4** | 4 bit | 4 bit, unsigned with offset, scale per group of 128 | `v_dot8_u32_u4` | 92.58 TOPS |

The ceilings were measured with a separate script `kernels/dot-peak.hip` and are 94%
of the theoretical `clock × 60 CU × 64 lanes × N operations`.

## 2. Speed of the multiplication itself

Shape M=2048, K=5120, N=17408 is the `gate_up` layer of the production 27B at chunk 2048.

| kernel | ms | TOPS | of ceiling | vs W4A16 |
|---|---:|---:|---:|---:|
| W4A16: `torch.mm` (hipBLASLt) | 18.07 | 20.21 | 87% | 1.00× |
| **W4A8, signed activations** | 14.40 | **25.33** | 54.5% | **1.25×** |
| W4A4, scale per group + single sA | 7.39 | **49.38** | 53.3% | **2.44×** |
| W4A4, scale per row (unusable in quality) | 7.23 | 50.52 | 54.6% | 2.50× |

⚠️ Both integer kernels take the same share of their ceiling (53-55%), that is, the
implementation is equally efficient, and the whole difference between them is the difference of ceilings.
hipBLASLt gives 87% because it is a mature library with per-shape tuning.

Activation quantization is a separate kernel before the multiplication:

| | ms | share of the multiplication |
|---|---:|---:|
| W4A4 (packs half a wave) | 0.179 | 2.4% |
| W4A8 (packs a whole wave) | 0.107 | **0.73%** |

## 3. End-to-end speed, 9B-AWQ measurement script

Window 32768, chunk 4096, TP=2. ⚠️ The W4A8 and W4A4 branches were measured in DIFFERENT queues,
so they have different baseline runs - the 0.5% discrepancy of the baseline shows the spread
between sessions.

| branch | 2 390 tok | 8 763 | 18 148 | linear part | decode |
|---|---:|---:|---:|---:|---:|
| baseline W4A16 (W4A8 queue) | 1785.9 | 1723.4 | 1601.5 | 1877 | 79.20 |
| **W4A8** | **2281.1** | **2121.0** | **1925.3** | **2341** | 78.93 |
| | +27.7% | +23.1% | +20.2% | ×1.25 | −0.3% |
| baseline W4A16 (W4A4 queue) | 1795.1 | 1732.4 | 1610.0 | 1886 | - |
| **W4A4, all layers** | **3185.5** | **2855.3** | **2504.0** | **3265** | - |
| | +77.5% | +64.8% | +55.5% | ×1.73 | - |
| **W4A4, without `down_proj`/`o_proj`** | 2570.1 | 2377.2 | 2139.7 | 2653 | - |
| | +43.2% | +37.2% | +32.9% | ×1.41 | - |

**Decode does not change on any path.** Both are enabled by a threshold of 256
tokens in the batch, and a decode step has one token, so it goes the previous way.

## 4. End-to-end speed, production 27B

Production configuration: window 163840, one stream, int4 cache, chunk 8192.

⚠️ **Three branches** - W4A16, W4A4 all layers and W4A4 without `down`/`o` - were measured
in one queue on 02.09 from 12:19 to 12:59 (`~/vllm-bench/queue-a4-27b.sh`), so
they are strictly comparable. **The W4A8 column is taken from a separate queue** at 01:22
(`queue-w4a8-27b.sh`), and its comparability rests on the fact that the control
branch of the new queue reproduced the old one: 582.6 / 559.1 / 510.0 / 435.2 / 338.9
against 582.6 / 557.6 / 511.6 / 432.0 / 339.8, discrepancy below 0.8%.

⚠️ The KV cache meanwhile did NOT reproduce: 346 794 tokens against 327 680 in the old
queue, that is 5.8%. vLLM memory profiling has its own spread between sessions
(see 6.3), and that is exactly why all memory comparisons below are taken only within
one queue.

| prompt | W4A16 | W4A8 | W4A4 all | W4A4 without `down`/`o` |
|---:|---:|---:|---:|---:|
| 2 390 | 582.6 | 719.9 | **1047.2** | 839.1 |
| 8 763 | 559.1 | 669.1 | **943.9** | 781.9 |
| 18 148 | 510.0 | 599.0 | **813.9** | 688.1 |
| 37 390 | 435.2 | 499.5 | **637.4** | 557.2 |
| 74 106 | 338.9 | 378.4 | **451.7** | 408.8 |
| linear part | 613 | 740 | **1097** | 885 |
| decode (0 / 32 thousand) | 32.98 / 27.12 | 32.95 / 27.24 | 33.16 / 27.35 | 32.75 / 27.13 |
| by the fit at 163840 | 220 | 238 | **264** | 248 |

Against the current production one (W4A8), W4A4 gives +45.5% on a short prompt,
+27.6% at 37 thousand and +19.4% at 74 thousand.

### 4.1. The fit decomposition confirms where exactly the change acts

Prefill time follows `t(L) = c + a·L + b·L²`, where the linear term is matrix
multiplications and GDN, and the quadratic one is full attention.

| branch | `a` (linear) | `b` (quadratic) | linear part |
|---|---:|---:|---:|
| W4A16 | 1.630e-03 | 1.781e-08 | 613 tok/s |
| W4A8 | 1.352e-03 | 1.742e-08 | 740 |
| W4A4, all | **9.118e-04** | 1.758e-08 | **1097** |
| W4A4, without `down`/`o` | 1.130e-03 | 1.776e-08 | 885 |

⚠️ **The quadratic term is constant within 2%, while the linear one falls 1.21 and 1.79
times.** This is the cleanest evidence that both integer paths act exactly
where they should, and do not touch attention. The speed-up of the linear term (×1.79) is
close to the speed-up of the multiplication itself on the kernel script (×2.44 for W4A4
vs W4A16), and the gap is explained by GDN and the other layers that stay in fp16.

**Decode does not change in any branch.** The spread of the four branches is 32.75…33.16
(1.25%) on an empty context and 27.12…27.35 (0.85%) at 32 thousand: this is the measurement
noise floor, not an effect. The reason is the threshold: both paths are enabled from 256
tokens in the batch, and a decode step has one token.

⚠️ The gain falls with prompt length, and this is not an implementation defect: by the fit
at 74 thousand tokens attention takes **44.7% of prefill time in W4A16 and already 58.8% in
W4A4**, and at the full window of 163 840 it is 64.2% and 76.0%. ONLY
the linear layers are sped up, so with prompt length the accelerated share melts.

Check on the live service after enabling: 584.1 -> 718.6 and 557.8 -> 656.3
tok/s, that is, the A/B reproduced.

## 5. Perplexity

The same text for both branches, `echo=True, logprobs=1`, that is, the prefill
path is measured - exactly the one where these changes act.

### 9B measurement script, 8 763 tokens

⚠️ The branches were measured in TWO queues, each with its OWN control, and each percentage
is counted against its own control - otherwise the comparison is not paired.

| queue | branch | perplexity | cost |
|---|---|---:|---:|
| `cherga-w4a8` | control W4A16 | 6.6487 | - |
| | **W4A8** | **6.7029** | **+0.82%** |
| `cherga-grupa` | control W4A16 | 6.6754 | - |
| | W4A4, all layers | 8.0030 | +19.9% |
| | W4A4, without `down`/`o` | 7.0889 | +6.2% |
| | W4A4, scale per ROW | 168.3 | ×25 (model destroyed) |

⚠️ Two controls of one model differ by 0.40% (6.6487 vs 6.6754) - this is
the same order as the noise floor of 0.48% measured on 27B, and an independent
confirmation of it on a second model.

### Production 27B, 4 542 tokens

Queue of 02.09, 12:59-13:4x (`~/vllm-bench/queue-a4ppl-27b.sh`), three branches
in a row on identical text. Conditions: `util 0,75`, prefill chunk 4096,
window **163 840**.

⚠️ The window is indeed 163 840, though the queue set `CTX=32768`. The wrapper
`run-int4-mtp.sh` prints "launch: window 32768", while vLLM in the same log
shows `max_model_len: 163840` - that is, the variable gets lost somewhere along the way
(being investigated separately; the 9B measurement script via `run9b-awq.sh` sets the window correctly,
its logs have `max_model_len: 32768`). This does not affect the comparability of the branches:
all three had the same window. But the conditions label in previous reports was wrong,
and the same applies to the W4A8 quality queue from 02:10.

| branch | perplexity | cost |
|---|---:|---:|
| baseline W4A16 | 3.8013 | - |
| **W4A4, without `down`/`o`** | 3.9843 | **+4.81%** |
| **W4A4, all layers** | 4.2232 | **+11.10%** |

Over position bands the increase is even, that is, this is not an edge effect:

| band | W4A16 | W4A4 without `down`/`o` | W4A4 all |
|---|---:|---:|---:|
| 0-512 | 5.3074 | 5.5816 (+5.2%) | 5.7823 (+8.9%) |
| 512-2048 | 4.0191 | 4.2159 (+4.9%) | 4.4674 (+11.2%) |
| 2048-4096 | 3.3427 | 3.5156 (+5.2%) | 3.7163 (+11.2%) |
| 4096-4543 | 3.8628 | 3.9598 (+2.5%) | 4.3673 (+13.1%) |

**So 27B indeed tolerates four-bit activations better than 9B** (+11.1% vs
+19.9% in the full branch, +4.8% vs +6.2% in the branch with the switch), but even
the mildest option costs **twelve times** more than the move of the KV cache
to int4 (0.4%), which was taken into production back then.

⚠️ **The greedy generation sample in all three branches is byte-for-byte identical, and this is
NOT evidence of quality.** The prompt "The capital of Ukraine is" has about six
tokens, that is, below the threshold of 256 - all three branches executed it by the same
W4A16 path. The match confirms only the reproducibility of the measurement script.

### The cost of W4A8 on 27B: why the old number is refuted

Measured on 02.09 at 01:32-02:40: baseline 3.7988, W4A8 3.8009, that is, supposedly +0.055%
and fifteen times cheaper than on 9B. **This difference cannot be trusted**, and
the reason is in the instrument, not in the model:

* the script prepends to the text a RANDOM mark `[measurement NNNNNNNNN]` to
  bypass the prefix cache; a nine-digit number is tokenized into two, three,
  or four tokens, so each run measures a shifted text;
* the source of the text is the working journal `docs/vllm-gfx1030.md` itself, which I
  keep appending to as the work goes.

The second is plainly visible: control W4A16 at 13:02 gave **3.8013** against **3.7988** at
02:10 - the same path, the same model, a difference of 0.0025 only because the
journal grew at 03:05. That is MORE than the supposedly found W4A8 effect (0.0021).

#### The noise floor is measured

`~/vllm-bench/queue-noise2-27b.sh`, W4A16 branch, text of 2 390 tokens:

| mode | runs | numbers | spread | RMS |
|---|---:|---|---:|---:|
| **same** mark (seed 12345) | 3 | 4.0203 / 4.0203 / 4.0203 | **0.0000** | 0.0000 |
| **fresh** mark every time | 5 | 4.0163 / 4.0239 / 4.0292 / 4.0339 / 4.0147 | **0.0192** (0.477%) | 0.0082 (0.204%) |

Two conclusions, and both are needed:

1. **The computation is fully deterministic.** With the same seed three runs
   give a byte-for-byte identical number. So there is no irreproducibility of computation, and
   the whole spread comes only from the TEXT.
2. **The spread from the mark is 0.204% RMS.** The claimed W4A8 cost
   of +0.055% is **a quarter of one RMS** even on a
   shorter text, where the mark weighs MORE. This is noise with a random sign.

Direct confirmation: on identical text (seed 12345, 4 542 tokens) W4A16
gave 3.7976, and W4A8 **3.7956**, that is, W4A8 came out 0.0020 BETTER than
its own control. Activation quantization can only add error, so this is
not an improvement but a sign that on a single text the systematic component drowns in
the random one.

#### The real cost of W4A8: paired comparison on 12 texts

`~/vllm-bench/queue-para3-27b.sh`, twelve identical texts in each
branch (seeds 101-112, 1 183 tokens each), differences PAIRWISE:

| | value |
|---|---:|
| pairs | 12 |
| **mean difference** | **+0.0063 (+0.130%)** |
| range | −0.0259 … +0.0397 |
| RMS of differences | 0.0190 |
| **standard error of the mean** | **0.0055 (0.113%)** |
| sign positive in | 8 of 12 |

**The cost of W4A8 on 27B is +0.13% ± 0.11%.** This is 1.15 standard errors of the mean,
that is, not distinguishable from zero; the upper bound at two errors is **+0.36%**.
The point estimate is positive, as it must be (quantization can only add
error), but the sign is inconsistent even with 12 pairs: in four texts W4A8
came out "better". This is the sign of an effect smaller than its own spread.

For reference: the move of the KV cache to int4 cost 0.4% and was taken into production, while
W4A4 costs +11.1% - that is **85 standard errors of the mean**.

⚠️ So the correct wording is: **the cost of W4A8 on 27B could not be measured,
because it is below the resolution of the measurement script; it certainly does not exceed
0.36%**. The number "+0.055%" that stood here before was not an estimate of the effect but
a single realization of noise.

⚠️ None of this affects the conclusions about W4A4: +4.81% and +11.10% are 24 and 54
RMS. The effect is real with a huge margin.

### Why W4A4 is so expensive

Dequantization error on data with ×60 channel outliers:

| | error vs fp16 |
|---|---:|
| 8 bit per group | **2.4%** |
| 4 bit per group | 17.9% |
| 4 bit per ROW | over 90% |

Eight bits give 256 levels instead of 16, so channel outliers stop being
a problem. An independent check from the specification (a separate subagent that did
not see the implementation) gave 2.1-2.3% against 17-21% and proved the integer identity
of the decomposition exactly, with zero difference.

### Hadamard rotation does not save W4A4

A substitution in which the activations are rotated, quantized and rotated back gave
6.915 instead of 8.149 - that is, rotation seemingly removes almost all of the increase. But this is
an optimistic bound: there the weight stayed in the ORIGINAL basis. A real implementation
requires keeping the weight rotated, that is, requantizing it, and the measurement showed:

| branch | perplexity |
|---|---:|
| baseline | 6.651 |
| rotation of weights only, activations fp16 | **7.020** (+5.6%) |
| rotation + W4A4 all layers | 7.449 |
| W4A4 without rotation, without `down`/`o` | **7.089** |

That is, requantization of the weights alone costs as much as the whole simple
option, and together it comes out WORSE than it at the same speed.
The reason: our requantization is plain RTN by the minimum and maximum of the group,
without calibration; QuaRot has GPTQ in this place.

## 6. Memory

### 6.1. Persistent buffers (calculated from checkpoint tensor shapes)

| buffer | when needed | 9B | 27B |
|---|---|---:|---:|
| correction `w4a4_e`, int16 `[N, K/128]` | **only W4A4** | 52 MiB/card | **181 MiB/card** |
| weight unpacking buffer, fp16 `[K, N]` | **only W4A16** at batch ≥256 | 48 MiB/rank | **170 MiB/rank** |
| persistent buffers of W4A8 | - | **0** | **0** |

⚠️ This is the main feature of the implementation as to memory. **W4A8 needs no
persistent buffer at all**, and it is precisely for this that the activations are taken as SIGNED:
with unsigned ones with offset +128 the decomposition gets the term
`128·(G·zp − Sq)`, which would have to be stored as a float per each
(column, group) pair - that is 362 MiB per card for 27B. By shifting the weights instead
(`q_s = q − 8`, `zp_s = zp − 8`), the term disappears entirely.

W4A4 has no such possibility: there the offset of activations by 8 is needed for the
unsigned product, and the correction stays, though it does fit in int16
(it is integral within ±15360).

⚠️ **Fixed on 02.09.** Previously 85 MiB for 27B stood here - that is the size of
`down_proj`, but there is one buffer shared per device and it grows to the LARGEST weight,
which is `gate_up` [17408, 5120] per rank, that is 170 MiB.

The correction `w4a4_e` was verified twice. The calculation from checkpoint shapes for 64 layers
(48 with GDN, 16 with full attention) at TP=2 gives 181 MiB per rank; the measured
growth of the vLLM line "Model loading took" is from 8.60 to 8.78 GiB, that is
+0.18 GiB. The numbers agree.

### 6.2. Temporary buffers on each call

They grow with the prefill CHUNK, not with the context window. For the largest layer of 27B
(K=8704 per rank) at chunk 8192:

| path | activation buffer | size |
|---|---|---:|
| W4A16 | none (the weight is in the persistent buffer) | - |
| W4A4 | `[M, K/8]` int32 | 35.7 MB |
| W4A8 | `[M, K/4]` int32 | **71.3 MB** |

Plus sums and scales per group, 2 × `[M, K/128]` float - 4.5 MB.

### 6.3. Measured effect on the KV cache

**9B measurement script**, util 0.35, chunk 4096, window 32768:

| branch | KV cache | change |
|---|---:|---:|
| baseline W4A16 | 68 985 tokens | - |
| W4A8 | 63 811 | −7.5% (−42 MB) |
| W4A4, all layers | 51 738 | −25.0% (−141 MB) |
| W4A4, without `down`/`o` | 48 289 | −30.0% (−170 MB) |

⚠️ The branch without `down`/`o` loses MORE than the full one: the correction `w4a4_e`
is created at load time for ALL layers regardless of the switch, and on
`down_proj` and `o_proj` the unpacking buffer additionally remains needed.

**Production 27B**, util 0.86, chunk 8192, window 163840:

| branch | KV cache | margin over the window | change |
|---|---:|---:|---:|
| W4A16 | 346 794 tokens | 2.12× | - |
| **W4A8** | **363 178** | **2.22×** | +4.7% |
| W4A4, all layers | 300 373 | 1.83× | **−13.4%** |
| W4A4, without `down`/`o` | 278 528 | 1.70× | **−19.7%** |

#### Where the loss comes from: the breakdown is measured, not derived

vLLM prints the breakdown itself, in the line "Actual usage is …". Three branches from one queue:

| branch | weight loading | non-torch | activation peak | KV cache |
|---|---:|---:|---:|---:|
| W4A16 | 8.60 GiB | 1.10 | **1.00** | 3.05 |
| W4A4, all | 8.78 (+0.18) | 0.75 | **1.56** | 2.65 |
| W4A4, without `down`/`o` | 8.78 (+0.18) | 1.02 | **1.47** | 2.47 |

The balance agrees to hundredths of a gigabyte:

* all layers: +0.18 (correction) + 0.56 (peak) − 0.35 (less non-torch, because
  hipBLASLt is no longer called for large multiplications) = **+0.39**, and the cache
  fell by 0.40;
* without `down`/`o`: +0.18 + 0.47 − 0.08 = **+0.57**, the cache fell by 0.58.

⚠️ **This refutes my previous explanation.** It was stated here before that the loss of
cache "is explained by the correction `w4a4_e`". In fact the correction gives only 0.18 GiB
out of 0.39-0.58, that is, less than a third, and the main term is the **activation peak
of the trial pass**, which on the W4A4 path is larger by 0.47-0.56 GiB. The static
buffers alone would predict a completely different scale: the correction of 181 MiB per rank
replaces the unpacking buffer of 170 MiB, that is, the net difference is only
11 MiB per rank, or about 1 400 tokens of cache. But 46 421 tokens were measured,
that is, **thirty-three times** more.

I have not proved the mechanism of the peak growth. The most plausible reason: a custom
`torch.ops` operation is opaque to the buffer rebuilding in inductor, so it
cannot reuse intermediate tensors through it. This is a guess, not a result.

⚠️ The branch without `down`/`o` loses MORE than the full one, and the reason was found in the code
(`rdna_hybrid_w4a16.py:1017-1023`): the condition for creating the correction checks
`VLLM_ROCM_W4A4` but does NOT check `VLLM_ROCM_W4A4_SKIP_ROW`, which is read
only at call time (lines 1144-1147). So the correction is allocated for all
layers even when two of them will not use it, and `down_proj` and
`o_proj` additionally raise the unpacking buffer. Measured confirmation:
the "Model loading took" line is the same in both W4A4 branches (8.78 GiB), while
non-torch is larger exactly where hipBLASLt stayed (1.02 vs 0.75).

The fix is obvious - add the same check to the creation condition; it
would save 62.5 MiB per card. I am not doing it: the branch with the switch was rejected on
quality (+4.8% perplexity), so there is no point saving memory in it.

⚠️⚠️ **FIXED on 03.09.** It was stated here before that the difference 327 680 vs
346 794 is a "profiling spread of 5.8%", and on that basis the effect of W4A8 on
memory was declared to lie within the error. **This was wrong.**

vLLM memory profiling is **deterministic**: eight starts in a row
(`queue-spread-cache.sh`) gave a spread of exactly 0.0% - 5 times 475 642 tokens with
MTP and 3 times 513 012 without it.

The real reason for that discrepancy is the **activation peak of the profiling
pass**, with completely identical launch arguments (verified, 0 differences):

| | a8off | a4kontrol16 |
|---|---:|---:|
| consumed | 9.49 GiB | 9.71 |
| **activation peak** | **1.39** | **1.00** |
| cache | 327 680 | 346 794 |

The balance agrees: a difference of 0.17 GiB per card gives 21 300 tokens against
the measured 19 114.

So these numbers say NOTHING about the effect of W4A8 on memory - they are from different
queues and not comparable. Memory can be compared only within one queue.

### 6.4. What this means for the maximum window

The measured cache cost is **15 965 bytes per token** for 27B (calculated from the
vLLM hint `--kv-cache-memory=2,70 GiB` per rank and 363 178 tokens).
This agrees with the calculation: 16 full-attention layers × 4 key heads ×
256 × 2 × 0.5 byte = 16 384 B/token.

* The present window of 163 840 takes **2.62 GiB** of cache on both cards and has
  a margin of 2.22×.
* W4A4 takes away (measured, not estimated) **46 421 tokens** of cache, that is 13.4%;
  300 373 tokens and a margin of **1.83×** remain. The estimate of "6.5%" that stood here
  before counted only the correction `w4a4_e` and turned out to be half the real value -
  see the breakdown in 6.3.
* The branch without `down`/`o` leaves 278 528 tokens, margin 1.70×.
* A window of 262 144 fits in all variants: even the worst gives a margin of
  1.06×.

**So none of the three paths limits the maximum window on this machine.**
The window here is bound not by auxiliary buffers but by what remains after the weights:
on 27B that is 8.28 GiB of weights per card out of 13.74 GiB available at util 0.86.

⚠️ The only implementation subtlety that can really touch the window is
the prefill CHUNK. The temporary buffer of W4A8 is twice the buffer of W4A4 and grows
linearly with the chunk: at 8192 it is 71 MB, at 16384 it would be 143 MB. That is exactly why
in the chunk measurement 16384 showed −1.5% of decode: the larger buffer took from the cache.

## 7. Summary

| | W4A16 | W4A8 | W4A4 (without `down`/`o`) | W4A4 (all) |
|---|---:|---:|---:|---:|
| kernel, TOPS | 20.2 | 25.3 | 49.4 | 49.4 |
| prefill 27B, 2 390 tok | 583 | **720** | 839 | **1047** |
| prefill 27B, 74 106 tok | 339 | 378 | 409 | **452** |
| prefill 27B, linear part | 613 | 740 | 885 | **1097** |
| prefill 9B, 2 390 tok | 1786 | 2281 | 2570 | 3186 |
| decode | unchanged in all (spread 1.3%) |  |  |  |
| perplexity 9B ⁽¹⁾ | 6.649 / 6.675 | 6.703 | 7.089 | 8.003 |
| **perplexity 27B** | 3.8013 | **+0.13% ± 0.11%** ⁽²⁾ | 3.9843 (+4.8%) | 4.2232 (+11.1%) |
| persistent memory | buffer 170 MiB/rank | **0** | +181 MiB/card | +181 MiB/card |
| measured KV cache 27B | 346 794 | 363 178 | 278 528 (−19.7%) | 300 373 (−13.4%) |
| in production | - | **enabled** | disabled | disabled |

⁽²⁾ Paired comparison on 12 identical texts; not distinguishable from zero,
upper bound +0.36%. The absolute numbers are different because they were measured on a shorter text.

⁽¹⁾ Two baseline values - W4A8 and W4A4 on 9B have DIFFERENT controls, because the branches were measured
by different queues (6.6487 and 6.6754). The percentages in 5.1 are each counted against
their own; the 0.40% difference of the controls themselves is the measure of noise.

**W4A8 is the only one of the integer paths whose cost is of the same order as
decisions already taken into production** (the move of the KV cache to int4 cost 0.4%
of perplexity).

**Main conclusion of the W4A4 measurement on 27B (02.09).** Earlier W4A4 was rejected
on quality on the 9B measurement script and was not measured on 27B at all. Now it is measured, and both
halves of the answer turned out stronger than expected:

* **the speed gain is larger than what was carried over from the measurement script**: +79.7% prefill against
  W4A16 and +45.5% against the present production W4A8 on a short prompt; even
  at 74 thousand tokens +19.4% against production;
* **but the cost is also large and confirmed**: +11.1% perplexity in the full branch and
  +4.8% in the branch with the switch - against the 0.4% that the move of the cache to int4 cost.

That is, the decision does not change - **W4A4 stays disabled** - but now it
rests on a measurement on the production model itself, not on a carry-over from the measurement script.
It also shows how much speed this decision costs: 45% of prefill.

⚠️ The open question this measurement raised: **why does 27B tolerate four-bit
activations noticeably better than 9B** (+11.1% vs +19.9%). If the dependence on
model size is stable, then on larger-scale models W4A4 may become
acceptable - but there is nothing on this machine to check it with.
