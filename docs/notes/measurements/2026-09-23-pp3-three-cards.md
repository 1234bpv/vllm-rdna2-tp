# PP=3 on three cards: 125 000 tokens, 1-2-4 streams, heat and capacity

**What question it answers.** How much pipeline parallelism gives on three
cards (27B-AWQ) on prompts of 125 000 tokens with different numbers of
streams, how this affects temperatures and fans, and what the
largest context that fits is.

**What follows from it.**

* Aggregate prefill saturates at **≈410 tokens/s** already with two streams
  (1 stream - 356.6; 2 - 413.3; 4 - 402.4). For comparison, TP=2 on two
  cards, one request of 125 000 - ≈277 tokens/s.
* Aggregate decode: **10.5 -> 21.1 -> 22.8 tokens/s**. It scales from 1 to 2 and
  hardly grows from 2 to 4.
* The bottleneck is the third stage (`0b`, PCIe 2.0 x1): in prefill it is
  loaded at 95 % against 82 % and 69 % on the other two. The layer split is
  the default, `[21,22,21]`, and on the third stage there is also `lm_head`.
* Capacity: **323 blocks of 3040 tokens at `UTIL=0.97`** (TP=2 - 229):
  3 requests of 262 144 or 6 of 125 000 at once, up to 963 680 cache tokens
  for one request (the model is designed for 262 144). But at `UTIL=0.97` four
  simultaneous prefills bring down the third stage with OOM, the working value is
  `UTIL=0.93`: **284 blocks**, 3 × 262 144 or 5 × 125 000.
* Heat: the hottest die is `0b`, **91 °C** (average in steady
  prefill 84 °C), the watchdog panic is 93 °C. Card fans go up to 2600-3200
  rpm, case fans from ~820-1200 at idle to 1760.

**Validity.** Current as of 23.09.2026 for this card layout (the third card
in the chipset slot). After moving the third card into a processor root port
re-measure: both the stage exchange and, possibly, the bottleneck will change.

## Conditions

* Weights `Qwen3.8-27B-AWQ`, PP=3 TP=1, `HIP_VISIBLE_DEVICES=0,1,2`. Stages:
  1 - `04:00.0` RX 6800 with the display; 2 - `07:00.0` RX 6800 XT;
  3 - `0b:00.0` RX 6800 on PCIe 2.0 x1 through the chipset.
* **Transfer between stages through RAM and gloo** (`VLLM_PP_HOST_TRANSFER=1`,
  fork): RCCL does not launch kernels on the third card - there are no PCIe
  atomic operations (`known-defects.md`, section on the third card). The copies are synchronous.
* Production variables, except incompatible ones: KV `int4_per_token_head`, W4A8 256 with
  tile 8, int8 head, UVA for embeddings, chunk 8192, long prefill
  threshold 2048, `min_p` floor 0.05. Disabled: KV offload, vision,
  parsers, REASONEND. `--no-async-scheduling`, pipeline micro-batches
  (enabled by default), `CTX=262144`, `MAXSEQ=8`, answer 256 tokens.
* Prompts with different seeds - the prefix cache does not help.
* 1 and 2 streams - `UTIL=0.97` (323 blocks), 4 streams - `UTIL=0.93`
  (284 blocks; at `0.97` it crashes, see below). `UTIL` does not affect
  speed (`project notes`).
* The measurement script is `tests/tools/pp3-sweep.sh` (one bring-up for several points, limit
  60 min), the sensor log is `tests/tools/thermal-log.sh` (step 2 s),
  the summary is `tests/tools/thermal-summary.py`.
* ⚠️ Known defect A4 (`known-defects.md`): with TP=1 the W4A16 splitting on
  `down_proj` (K=17408) goes at one launch per token - decode may be
  understated precisely because of TP=1, not because of the pipeline.

## Speed

Aggregate prefill - the sum of prompt tokens / time to the LAST first token.
Aggregate decode - in the window where all streams generate (`kv-concurrency.py`).

| streams | prefill per stream, tokens/s | **aggregate prefill, tokens/s** | last first token, s | decode per stream, tokens/s | **aggregate decode, tokens/s** | peak blocks | preemptions |
|---:|---|---:|---:|---|---:|---:|---:|
| 1 | 356.6 | **356.6** | 351 | 10.47 | **10.5** | 51 | 0 |
| 2 | 211.7; 206.7 | **413.3** | 605 | 6.6; 10.5 | **21.1** | 101 | 0 |
| 4 | 104.5; 100.6 × 3 | **402.4** | 1243 | 3.0; 6.6 × 3 | **22.8** | 201 | 0 |

The records are in `work/dani/kv-concurrency.jsonl`, stage `pp3-27b-3karty`,
19:10, 19:22 and 19:54 23.09.2026. All answers are complete (125 000 prompt
tokens, 256 of output).

**For comparison (not the same conditions):** TP=2 on two cards, 27B-AWQ,
one request of 125 000 with threshold 2048 - 451 s, that is, ≈277 tokens/s
(`2026-09-23-long-prefill-threshold-27b.md`). TP=2 decode at a short
context is 32-34 tokens/s (`perf-numbers.md`); there is no TP=2 decode measurement at
125 000 in the records.

**What is visible.**

* Three cards in a pipeline give on one long prompt +29 % prefill against
  two with tensor parallelism, and with two or more streams - +45-49 %.
* Pipeline decode on one stream is three times slower than TP=2 at a short
  context: each token passes three stages sequentially, each transition
  is two synchronous copies through RAM. An additional stream almost doubles the sum
  (the stages overlap), and beyond that the ceiling is ≈22-23 tokens/s.
* In prefill the third stage works at 95 %, the first at 82 %, the second (XT,
  the fastest card) at 69 %. It is worth trying `VLLM_PP_LAYER_PARTITION`
  with fewer layers on the third stage and more on the XT (not
  measured).

## Capacity and the largest context

An attention block is 3040 tokens; a request needs `ceil(L / 3040) + 6` blocks
(6 is the GDN state). The number of blocks is `num_gpu_blocks` from the startup log
(`logs/pp3-2026-09-23.env`, server log).

| configuration | blocks | 125 000 (48 blocks) | 262 144 (93 blocks) | cache for one request |
|---|---:|---:|---:|---:|
| TP=2, 2 cards, `UTIL=0.97` | 229 | 4 | 2 | 677 920 |
| PP=3, 3 cards, `UTIL=0.97` (cold compilation) | 323 | 6 | 3 | 963 680 |
| **PP=3, 3 cards, `UTIL=0.93`** (warm compilation) | **284** | **5** | **3** | 845 120 |

* The model itself is designed for 262 144 (`max_position_embeddings`); a longer
  context only with YaRN, so "the largest context" for one request
  runs into the model, not the memory. Three cards win in the number of
  simultaneous long requests: 3 × 262 144 instead of 2.
* The number of blocks is limited by the first stage (the card with the display): 6.89 GiB for
  KV against 7.88 on the XT at `UTIL=0.97`. Each stage holds the same
  number of blocks for its layers.

**Crash at `UTIL=0.97` with four streams.** 17 s after the start of the
four, the third stage got `torch.OutOfMemoryError` in `w4a8_apply`
(474 MiB; free 0; 2.97 GiB reserved by PyTorch but fragmented), the engine
died. Card memory grows with the number of streams beyond the profiled peak:

| streams | peak `04`, GB | peak `07`, GB | peak `0b`, GB (out of 17.16) |
|---:|---:|---:|---:|
| 1 (`0.97`) | 14.76 | 14.21 | 16.20 |
| 2 (`0.97`) | 15.33 | 14.86 | 16.77 |
| 4 (`0.97`) | 17.00 | 16.71 | 17.14 -> OOM |
| 4 (`0.93`) | 16.16 | 15.75 | 17.00 |

Profiling measures one batch, while the pipeline keeps several in flight. At
`0.93` the margin on `0b` is 0.16 GB, that is, five streams of 125 000 (the
cache holds them) may crash again. Not measured.

## Heat and fans

Full tables (all phases, average / maximum) are in
`2026-09-23-pp3-three-cards-thermal.md`, raw data in
`logs/thermal-pp3-2026-09-23.csv`, phase marks in the `.marks` file next to it.
Below is steady prefill (the last third of the phase; prefill lasts 6-21 min,
decode 24-39 s and hardly affects heat).

**Die (junction), °C, average / maximum:**

| phase | `04` RX 6800, display | `07` RX 6800 XT | `0b` RX 6800, x1 |
|---|---:|---:|---:|
| idle without a model (18:56) | 55 / 56 | 42 / 42 | 41 / 42 |
| idle with a model (19:01) | 55 / 56 | 46 / 47 | 46 / 47 |
| 1 stream, prefill | 69 / 77 | 72 / 80 | 75 / 82 |
| 2 streams, prefill | 76 / 83 | 78 / 87 | 83 / 89 |
| 4 streams, prefill (21 min) | 78 / 88 | 79 / 89 | **84 / 91** |
| 3 min after stopping | 60 / 63 | 56 / 58 | 58 / 60 |

**Card fans, rpm, average / maximum:**

| phase | `04` | `07` | `0b` |
|---|---:|---:|---:|
| idle with a model (19:01) | 79 / 529 | 0 / 0 | 0 / 0 |
| 1 stream, prefill | 1408 / 1649 | 1891 / 2823 | 1682 / 2132 |
| 2 streams, prefill | 1946 / 2522 | 2476 / 3064 | 2261 / 2911 |
| 4 streams, prefill | 2070 / 2618 | 2578 / 3214 | 2489 / 2898 |

**Power in prefill, W, average / maximum (4 streams):** `04`
107 / 134, `07` 128 / 188, `0b` 123 / 141. The `0b` clock in prefill
stays at 1559-1600 MHz (ceiling `SCLK_MAX=1600`), load 95 %.

**System, average / maximum:**

| phase | CPU 0, °C | CPU 1, °C | case fans, rpm | NVMe, °C |
|---|---:|---:|---:|---:|
| idle without a model (18:44) | 43 / 45 | 40 / 43 | 818-822 / 914 | 43 / 44 |
| 1 stream, prefill | 56 / 58 | 52 / 56 | 1410-1436 / 1495 | 55 / 56 |
| 2 streams, prefill | 63 / 65 | 56 / 59 | 1624-1646 / 1728 | 61 / 62 |
| 4 streams, prefill | 63 / 66 | 55 / 61 | 1643-1657 / 1762 | 63 / 64 |
| 3 min after stopping | 52 / 55 | 47 / 50 | 1240-1264 / 1510 | 59 / 62 |

* The `0b` die on 4 streams reached 91 °C in 21 min, which is 2 °C below
  the thermal watchdog panic (93 °C). The watchdog is active, there are no records
  in its log (`journalctl -u gpu-thermal-guard`) for the measurement time. A longer prefill or a warmer room may
  cross the boundary; the card is a reference one, with the factory phase-change
  material.
* The card with the display (`04`) at idle holds 55 °C die temperature and spins its
  fan, the others stop their fans at idle (0 rpm).
* We do not take the board temperature `SYSTIN` (15-21 °C, falls under load) as an
  indicator: it is below room temperature and moves the opposite way.
* The processors and NVMe stay far from the limits. The case fans go
  from ~820 rpm at idle without a model to ~1650 in prefill - twice as much; an already
  loaded model without requests keeps them at ~1270.

## Caveats

* The 4-stream point comes from a different bring-up (`UTIL=0.93`, warm compilation) than
  1 and 2. Speed does not depend on this, capacity does (table).
* The stage exchange is synchronous through RAM; on a processor root port with RCCL
  the figures will be different - first of all decode.
* Each point is one run.
