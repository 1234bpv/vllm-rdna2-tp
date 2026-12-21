# Study results: TP=2, MTP and the attention kernel (Triton vs HIP C++)

**Date:** 2026-09-28  
**Code revision:** `e7e3cfe81a`  
**Model:** `~/models/Qwen3.8-27B-AWQ` (27B-AWQ, KV int4_per_token_head)  
**Launch configuration:** TP=2 (GPU0,1 gfx1030), PP=1, UTIL=0.92, BATCHTOK=8192, LONGPREFILL=2048, CTX=262144, MAXSEQ=8  
**Measurement scripts and tooling:** `tests/tools/mtp-sweep-run.sh`, `tests/tools/pp3-sweep.sh`, `tests/tools/kv-concurrency.py`, `tests/tools/decode-greedy-compare.py`  

> **Correction 29.09.2026 (Claude Opus 5.5).** The tables of sections 1-3
> were checked against the raw data (`work/dani/kv-concurrency.jsonl`, the last 36
> records; `logs/mtp-*-spec2-*-spec-metrics.jsonl`) - the numbers are correct.
> The explanations were wrong. Sections 4, 6 and 7 were rewritten, section 8 was added:
>
> 1. "HIP does not help under MTP because attention is only 1.3% of the step" - wrong.
>    The HIP kernel is launched only with `max_seqlen_q == 1`
>    (`src/vllm/vllm/v1/attention/ops/int4_per_token_head.py:1008`), and the verification
>    step with `SPEC_N=2` has 3 query tokens (1 + 2 drafts), not 2.
>    In the `new`+MTP profile: 30 HIP launches against 510 Triton `_attn_packed`.
>    Attention of the main model under MTP is computed entirely by Triton.
> 2. "MTP step 220 ms" and the step shares are from a run under the profiler
>    (decode under it is 4.2 tok/s per stream). The real MTP step on one
>    stream is 41.6 ms at 300 tokens and 82.8 ms at 125k (section 8).
> 3. The MTP drop on several streams is not a "natural advantage of batching
>    on RDNA2" but the known ceiling of the skinny kernel: above 5 tokens per step
>    (above 3 in `down_proj`) the linear layers are called several times and
>    reread the weight (memory `skinny-kernel-token-ceiling`, 14.09).
> 4. The need of 4 × 125k under MTP is 4 × 53 = 212 blocks (the measured peak of one
>    request is 53), not 4 × 47 = 188.

---

## 1. General summary of decode speed (tok/s)

All points were measured on the same seeds (`2809300x`, `2832000x`, `2812500x`) with generation of 256 tokens per stream (checked by `token_ids_v2`, 0 errors in counted points, 0 cache preemptions).

| Context | Streams | Triton no-MTP (spec0) | HIP no-MTP (spec0) | Triton MTP (spec2) | HIP MTP (spec2) | Triton->HIP under MTP (%) | MTP vs no-MTP (HIP) (%) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **300** | 1 | 34.49 | 34.55 | 71.35 | 68.62 | **-3.82%** | **+98.63%** |
| **300** | 2 | 60.33 | 61.06 | 60.28 | 59.33 | **-1.57%** | **-2.83%** |
| **300** | 4 | 98.32 | 99.49 | 58.74 | 59.20 | **+0.78%** | **-40.49%** |
| **32 768** | 1 | 31.59 | 33.32 | 53.65 | 53.91 | **+0.49%** | **+61.82%** |
| **32 768** | 2 | 51.80 | 57.04 | 54.92 | 54.97 | **+0.10%** | **-3.62%** |
| **32 768** | 4 | 77.45 | 90.57 | 50.44 | 51.03 | **+1.18%** | **-43.66%** |
| **125 000** | 1 | 25.14 | 31.03 | 34.21 | 34.41 | **+0.58%** | **+10.91%** |
| **125 000** | 2 | 36.64 | 49.73 | 33.08 | 33.39 | **+0.94%** | **-32.86%** |
| **125 000** | 4 | *timeout 3540s* | *skipped* | *does not fit* | *does not fit* | - | - |

---

## 2. Prefill speed and latency (TTFT)

Prefill runs along the same path (chunked prefill, BATCHTOK=8192, LONGPREFILL=2048) regardless of the decode kernel. Below are the mean time to first token (TTFT) and the total prefill speed:

| Context | Streams | TTFT no-MTP Triton | TTFT no-MTP HIP | TTFT MTP Triton | TTFT MTP HIP | Prefill tok/s (MTP) | Prefill tok/s (no-MTP) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **300** | 1 | 0.480 s | 0.494 s | 0.503 s | 0.527 s | ~570-596 | ~610-624 |
| **300** | 2 | 0.808 s | 0.829 s | 6.662 s | 6.063 s | ~90-99 | ~723-742 |
| **300** | 4 | 1.219 s | 1.381 s | 1.586 s | 1.273 s | ~756-1058 | ~1107-1161 |
| **32 768** | 1 | 59.261 s | 59.097 s | 61.757 s | 61.731 s | ~530.8 | ~554.5 |
| **32 768** | 2 | 112.270 s | 112.103 s | 115.988 s | 115.898 s | ~566.0 | ~585.0 |
| **32 768** | 4 | 223.984 s | 223.928 s | 232.977 s | 232.841 s | ~563.9 | ~585.9 |
| **125 000** | 1 | 442.083 s | 441.968 s | 462.245 s | 462.348 s | ~270.4 | ~282.8 |
| **125 000** | 2 | 845.520 s | 845.438 s | 884.208 s | 884.241 s | ~282.7 | ~295.7 |

---

## 3. Speculative decoding metrics (MTP SPEC_N=2)

The metrics were recorded through deltas of Prometheus `/metrics` counters between the start and the end of each test (`tests/tools/mtp-metrics.py`):

| Point | Context | Streams | Drafts | Draft tokens | Accepted tokens | Acceptance rate (Rate) | Accepted / draft |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **short1** | 300 | 1 | 86.0 | 172.0 | 171.0 | **99.42%** | **1.988** |
| **short2** | 300 | 2 | 175.0 | 350.0 | 339.0 | **96.86%** | **1.937** |
| **short4** | 300 | 4 | 367-374 | 734-748 | 651-658 | **87.03% - 89.65%** | **1.741 - 1.793** |
| **med1** | 32 768 | 1 | 90.0 | 180.0 | 165.0 | **91.67%** | **1.833** |
| **med2** | 32 768 | 2 | 176.0 | 352.0 | 338.0 | **96.02%** | **1.920** |
| **med4** | 32 768 | 4 | 345.0 | 690.0 | 677.0 | **98.12%** | **1.962** |
| **long1** | 125 000 | 1 | 90.0 | 180.0 | 166.0 | **92.22%** | **1.844** |
| **long2** | 125 000 | 2 | 184.0 | 368.0 | 330.0 | **89.67%** | **1.793** |

*Note:* The draft acceptance level is very high (87-99%), which confirms the high quality of the MTP head of Qwen3.8-27B. The Triton and HIP figures are identical within the determinism of generation.

---

## 4. Actual kernel path in the profiles

*Rewritten 29.09.2026: the previous version presented times from a profiled
run as step time and wrongly explained why HIP does not act under MTP.*

The profiles (`logs/profile-mtp-*`) were taken at the point 4 × 300 tokens, 64 response
tokens, under the torch profiler. The profiler slows down the server
several times over: in the run `profile` without MTP decode is 4.2 tok/s per stream against
24.9 at the same point without the profile. Therefore **absolute times from the profile
("step 220 ms", "attention 2.9 ms = 1.3% of the step") are not step time** and are not
suitable for conclusions about shares. The real step times are in section 8.

Attention kernel launch counter, rank 0 (from `*.pt.trace.json.gz`):

| run | HIP `int4_decode_attn_kernel` | Triton `_attn_packed` | `reduce_segments` |
|---|---:|---:|---:|
| `new`, MTP | **30** | **510** | 506 |
| `triton`, MTP | 0 | 540 | 506 |
| `new`, without MTP | 448 | 32 (prefill) | 448 |

The reason is the HIP call condition: `use_3d and max_seqlen_q == 1 and
VLLM_ROCM_INT4_DECODE_KERNEL == "new"`
(`src/vllm/vllm/v1/attention/ops/int4_per_token_head.py:1008`). With
`SPEC_N=2` every step of the main model verifies 1 + 2 = **3** query
tokens (not 2, as stated earlier). Such steps go along the three-dimensional Triton
path (`VLLM_ROCM_ATTN_3D_SPEC=1`, hence `reduce_segments` is present), but not HIP.
HIP catches only isolated steps with one token. So **under MTP
the `new` switch does not change the attention kernel of the main model at all** - hence
the speed difference within noise (−3.8…+1.2%), and not because of a small share of attention.
---

## 5. Quality control of greedy generation (Greedy Output)

Checked via `tests/tools/decode-greedy-compare.py`:

1. **Triton MTP against HIP MTP:**
   - Full 100% bitwise token match: **256 of 256 tokens** for all 4 test prompts.
   - Mean and maximum logit divergence: `|Δlp| = 0.0000`.
   - *Corrected 29.09.2026:* this used to say "the HIP kernel in speculative mode works equivalently to Triton". The match does not prove that: under MTP the HIP kernel is almost never called (section 4), so both runs compute attention with the same Triton.
2. **MTP against no-MTP (HIP):**
   - Divergences appear at borderline tokens (where the difference between top-1 and top-2 is <0.2 logprob), which is a natural property of speculative decoding because of a different order of addition and verification of candidates.

---

## 6. Points not run

*Numbers corrected 29.09.2026.*

**4 × 125 000 with MTP.** The starting cache is 158 blocks against 215-219 without MTP
(weights and buffers of the draft head). The measured peak of one 125k request with
MTP is **53 blocks** (`long1`, without MTP - 48), so four requests need
about 212 blocks, not 188, as stated earlier. `212 > 158`: the maximum is
2 requests with a margin (two were measured: peak 106). The point was deliberately skipped.

**4 × 125 000 without MTP, Triton.** There is a record in `kv-concurrency.jsonl`
(`point=long4`, 21:21:36), but it is invalid: four responses returned
HTTP 200 after 1314.6 s without the `usage` summary ("prompt length None"),
the preemption counter could not be read, peak 169 blocks of 215. The server
was cut off by its own 3540 s limit in the middle of the 4 × 125k prefill (about 1700 s by
a linear estimate from 2 × 125k = 845 s). The point was not measured, rather than
"did not fit". For HIP without MTP it was deliberately skipped (`SKIP_LONG4=1`).

**Anomaly, not explained:** the first token at point 300 × 2 with MTP is 6.7 and
6.1 s against 0.8 s without MTP and 0.5 s on one stream with MTP. It does not
affect decode speed (shared window), but the cause has not
been found; "prefill ~90-99 tok/s" in section 2 is a consequence of this delay,
not the prefill speed.

---

## 7. Conclusions

*Rewritten 29.09.2026.*

1. **MTP on one stream** gives +99% at 300 tokens, +62% at 32k and only
   +11% at 125k (HIP without MTP as the baseline). The decline with context is caused by
   the attention of the verification step (section 8), not by speculation itself.
2. **MTP on 2-4 streams loses** (−3…−44%). The cause is the ceiling of the W4A16
   skinny kernel: a portion of no more than 5 tokens per call (in `down_proj` - 3), and
   the excess goes in repeated calls with rereading of the weight. MTP on
   2 streams is 6 tokens per step, on 4 - 12. The MTP step grows from
   41.6 ms (1 stream) to 96.5 (2) and 177 ms (4), while without MTP it goes
   from 29.0 to 33.2 and 40.7 ms. The 4 × 300 profiles (rank 0; absolute times
   are inflated by the profiler, compared only with each other) show
   growth specifically of the linear layers: `wvSplitK_int4` - 87 ms per step with MTP
   (calls with N=5 and N=3) against 24 ms without MTP, `Cijk` (hipBLASLt) -
   18.9 against 0.5 ms.
   This is the cause known since 14.09 (`skinny-kernel-token-ceiling`), not
   a property of RDNA2.
3. **The HIP kernel without MTP removes ≈70% of the context term of the step** - that is,
   the part that grows with context length and in total over generation gives
   quadratic time (section 8): 86.5 -> 26.3 µs per thousand context
   tokens per step of one stream. End to end: +23.4% at 125k × 1,
   +35.7% at 125k × 2, +16.9% at 32k × 4.
4. **Under MTP the HIP kernel does not work** (section 4). For MTP to get the same
   gain, the HIP kernel has to be taught to accept `qlen` up to 3 (or up to 8, like
   the three-dimensional Triton path).
5. **Quality.** Triton+MTP and `new`+MTP match 256/256, but this is not a
   check of the HIP kernel: under MTP it is almost never called.

---

## 8. Step time and the context term

*Added 29.09.2026.* Step time without MTP = streams / total speed
(one token per request per step). With MTP the number of steps = drafts / streams
(the `drafts` counter), step = shared decode window / steps.

**Without MTP, ms per step:**

| streams | context | Triton | HIP |
|---:|---:|---:|---:|
| 1 | 300 | 28.99 | 28.95 |
| 1 | 32 768 | 31.66 | 30.02 |
| 1 | 125 000 | 39.78 | 32.23 |
| 2 | 300 | 33.15 | 32.75 |
| 2 | 125 000 | 54.59 | 40.22 |
| 4 | 300 | 40.69 | 40.21 |
| 4 | 32 768 | 51.64 | 44.16 |

The slope over context for one stream (difference of 125k and 300 ÷ 124.7 thousand
tokens): Triton - **86.5** µs per thousand tokens, HIP - **26.3**
(3.3 times less). For two streams - 86.0 and 29.9 µs per thousand per
stream, for four at 32k - 84.4 and 30.5. The constant term of the step (≈29 ms on
one stream) is the same for both kernels. So the HIP kernel shortens specifically
the context term; over a generation of N tokens it gives a contribution proportional
to N × context, that is, quadratic in the length of the dialogue.

**With MTP (`SPEC_N=2`), one stream:**

| context | Triton step, ms | `new` step, ms | tokens per step |
|---:|---:|---:|---:|
| 300 | 41.6 | 43.2 | 2.99 |
| 32 768 | 52.8 | 52.6 | 2.83 |
| 125 000 | 82.8 | 82.3 | 2.84 |

The slope of the MTP step is **330** µs per thousand tokens: 3.8 times larger
than that of Triton without MTP, and 12.5 times larger than that of HIP. A direct measurement
of what share of this slope comes from verification attention with 3 query tokens
has not been done yet. **A forecast, not a measurement:** if the verification step had the slope
of the HIP kernel (26 µs per thousand), the MTP step at 125k would be ≈45 ms instead of 82.8,
that is, ≈60 tok/s instead of 34.4 on one stream.
