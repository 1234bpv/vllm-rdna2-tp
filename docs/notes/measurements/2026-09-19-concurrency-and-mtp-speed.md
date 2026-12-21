# Concurrency, two cards and MTP at long context: full measurements

**What question it answers.** How many concurrent requests of ≈125 000
tokens 9B and 27B sustain, at what speed, and what the second card and
speculative decoding (MTP) give.

**Current** since 19.09.2026. The grounds for the decisions are in
`docs/decisions/2026-09-19-prefix-cache-and-prefill-threshold.md`, the course of
the study in `work/plans/plan-kv-memory-anomaly.md` §1-31, what was broken in
`docs/measurements/known-defects.md`.

## Conditions common to all rows

Prompt 125 000 tokens, output 200 tokens, `ignore_eos` and `min_tokens`
enabled (otherwise some streams produce 1-6 tokens and the decode measurement
is meaningless). Window 131072, `MAXSEQ=8`, `UTIL=0,95`, prefix cache
**enabled**, KV cache `int4_per_token_head`. All bring-ups are **warm**:
`torch.compile` is outside the profiling window, otherwise it permanently eats
1.48 GiB of cache. Preemptions are zero in every row.

Weights: `~/models/Qwen3.5-9B-AWQ`,
`~/models/Qwen3.8-27B-AWQ`.

## How speeds are computed

Both quantities are given **both per stream and aggregate**, because they answer
different questions: per stream is what one client feels, aggregate is what
the machine produces.

* **Per stream** - for each stream separately: prefill
  `prompt / time_to_first_token`, decode `(tokens − 1) / (time_of_last
  − time_of_first)`. The tables give the range from the slowest stream
  to the fastest.
* **Aggregate prefill** - the sum of the per-stream values. It is legitimate because the prefill windows
  coincide: the spread of time to first token does not exceed 1% of its
  duration, and `num_requests_waiting` is zero for the whole measurement.
* **Aggregate decode** - computed **in the window where all streams are decoding**
  (from the last first token to the first last one), not as a sum of the
  per-stream values. The sum would overstate it, because the stream windows differ in length: on 27B
  with four streams the sum gives 33.69, and the window 37.12 tokens/s.

⚠️ Two rows with MTP on 27B were recomputed by hand: the instrument then counted
stream chunks, not tokens, and under speculation showed 37% of the
truth (10.09 instead of 27.12). Fixed 19.09; details are in §27 of the plan.

## 9B: one card against two, with and without MTP

| TP | streams | MTP | chunk | threshold | blocks | peak blocks | prefill per stream, tokens/s | prefill aggregate, tokens/s | decode per stream, tokens/s | decode aggregate, tokens/s |
|---:|---:|:--|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | - | 8192 | 1024 | 326 | 68 | 379.2 | 379.2 | 30.17 | **30.17** |
| 1 | 4 | - | 8192 | 1024 | 327 | 272 | 106.2-106.3 | 425.0 | 10.36-11.06 | **43.46** |
| 1 | 4 | - | 2048 | 512 | 307 | 272 | 103.6-103.7 | 414.4 | 10.33-11.10 | **43.63** |
| 1 | 1 | n=2 | 8192 | 1024 | 250 | 73 | 336.3 | 336.3 | 49.15 | **49.15** |
| 1 | 4 | n=2 | 2048 | 512 | 301 | 292 | 94.4-94.5 | 377.6 | 11.56-12.34 | **48.57** |
| 2 | 1 | - | 8192 | 1024 | 1240 | 68 | 694.0 | 694.0 | 53.12 | **53.12** |
| 2 | 4 | - | 8192 | 1024 | 1240 | 269 | 203.7-206.1 | 817.1 | 11.89-20.47 | **73.31** |
| 2 | 8 | - | 8192 | 1024 | 1240 | 541 | 102.5-103.9 | 821.6 | 5.72-10.43 | **78.71** |

Eight streams worked for 1238.2 s - all eight answers over 125 000
tokens in 20.6 minutes.

## 27B (always TP=2)

| streams | MTP | chunk | threshold | blocks | peak blocks | prefill per stream, tokens/s | prefill aggregate, tokens/s | decode per stream, tokens/s | decode aggregate, tokens/s |
|---:|:--|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | - | 2048 | 512 | 194 | 48 | 226.7 | 226.7 | 20.50 | **20.39** |
| 4 | - | 2048 | 512 | 195 | 189 | 64.0-64.6 | 256.6 | 5.36-9.44 | **37.12** |
| 1 | n=2 | 2048 | 512 | 144 | 53 | 208.4 | 208.4 | 27.12 | **27.12** |
| 2 | n=2 | 2048 | 512 | 144 | 103 | 112.5-113.4 | 226.0 | 9.16-16.72 | **25.89** |

The row "4 streams without MTP" is the achievement of the goal on 27B: peak 189 blocks
out of 195 (97%), preemptions 0, queue 0, 1973.6 s in total, VRAM 15.64 and
15.31 out of 15.98 GiB.

⚠️ **27B with MTP for 4 streams is impossible because of memory:** 53 blocks per request with
144 available gives 212 against 144. The run was replaced with 2 streams before launch.

## What follows from these numbers

**The second card multiplies capacity by four, not two** - 1240 blocks against
326. Both the weights on the card and each cache block are halved. At 68 blocks per
request the ceiling is about **18 requests** of 125 000 tokens.

| transition | prefill | decode |
|---|---:|---:|
| 9B, 1 stream: TP=1 -> TP=2 | +83% | +76% |
| 9B, 4 streams: TP=1 -> TP=2 | +97% | +69% |
| 9B, TP=2: 4 -> 8 streams | +0.6% | +7.4% |

Between 4 and 8 streams the throughput hardly grows: the bottleneck is
computation, not memory. At the same time there is still twice as much room in the cache
as is occupied (541 out of 1240).

**MTP wins at low concurrency and almost vanishes at high:**

| model | streams | without MTP | with MTP | gain |
|---|---:|---:|---:|---:|
| 9B | 1 | 30.17 | 49.15 | **+63%** |
| 9B | 4 | 43.63 | 48.57 | **+11.3%** |
| 27B | 1 | 20.39 | 27.12 | **+32%** |

Prefill loses at the same time: 9B on one stream 336.3 against 379.2 tokens/s
(−11.3%), on four 94.4 against 103.6 (−8.8%).

**The memory price of MTP is double.** A request takes 73 blocks instead of 68, and
at the same time the total capacity falls from 326 to 250 at chunk 8192 - four
streams (292 blocks) do not fit there. Before a run check
`streams × 73 <= blocks`.

## Short probes on two cards (4000 tokens)

Taken while narrowing down the cause of a one-time crash; useful as an
upper bound of speed without pressure on the cache.

| window | chunk | blocks | peak | prefill, tokens/s | decode, tokens/s |
|---:|---:|---:|---:|---:|---:|
| 8192 | 2048 | 1118 | 8 | 856.2 | 78.85 |
| 131072 | 8192 | 1141 | 8 | 1330.2 | 77.02 |

## Working configurations

```
9B, 4 or more streams:
  TP=2  CTX=131072  MAXSEQ=8  BATCHTOK=8192  UTIL=0.95
  --enable-prefix-caching --long-prefill-token-threshold 1024

9B, one card:
  TP=1  CTX=131072  MAXSEQ=8  BATCHTOK=2048  UTIL=0.95
  --enable-prefix-caching --long-prefill-token-threshold 512

27B, 4 streams:
  TP=2  CTX=131072  MAXSEQ=8  BATCHTOK=2048  UTIL=0.95
  --enable-prefix-caching --long-prefill-token-threshold 512

MTP (SPEC_N=2): only at low concurrency.
```

A constraint common to all: `chunk >= streams × threshold`, otherwise the streams
are serialized.

## What it was measured with

`tests/tools/kv-speed.sh` (speed, N streams, with or without MTP),
`tests/tools/kv-meta.sh` (summary run with a check of a warm
request), `tests/tools/kv-concurrency.py` (the measurement itself). Raw numbers are in
`work/dani/kv-concurrency.jsonl`, run summaries in
`work/dani/zhurnaly/speed-*.out`.
