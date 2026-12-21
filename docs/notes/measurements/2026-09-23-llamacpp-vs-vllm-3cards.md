# llama.cpp against vLLM on three cards: 125 000 tokens, 1-2-4 streams, capacity

**What question it answers.** How llama.cpp with layer splitting works on
the same three cards and the same prompts as vLLM PP=3
(`2026-09-23-pp3-three-cards.md`); where the difference comes from; why the vLLM pipeline does not give
"three times faster" and "twice the context", and what to take from this for
speed-up.

**What follows from it.**

* **vLLM PP=3 is faster than llama.cpp at 125 000 at all points**: prefill
  357-413 against 209-231 tokens/s (×1.5-1.9), decode 10.5-22.8 against 6.7-7.9
  (×1.6-2.9). llama.cpp processes the slot prompts in turn, so aggregate
  prefill does not grow with streams (231 -> 217 -> 209), and generation of the already
  ready streams almost stops while another prompt is being prefilled (0.1-0.4 tokens/s).
* **Capacity in llama.cpp is larger**: 7 slots of 125 000 (888 832 tokens) with
  pipeline mode, 8 without it; vLLM PP=3 - 6 at `UTIL=0.97` (but then 4
  streams fail with OOM) and 5 at the working 0.93. In windows of 262 144 -
  3 in both (llama.cpp - 4 without pipeline mode).
* **vLLM loses almost a third of its KV cache**: of the 19.65 GiB allocated to
  KV on three cards, ≈13.6 GiB work. The cause is the padding layers of the hybrid
  group (the split 21/22/21 is not a multiple of 4) and the stage with `lm_head`, which limits
  the number of blocks for all. The split **24/24/16** removes both; the estimate is
  ≈375 blocks instead of 284 (not measured).
* **vLLM prefill is already at the compute limit of three cards** relative to TP=2
  (413 / 277 = 1.49 with a compute unit ratio of 192 / 132 =
  1.45). "Three times" relative to two cards is unreachable by construction. There is headroom in
  decode and in the balance of stages.

**Validity.** Current as of 23.09.2026 for llama.cpp `058df67` (17.08.2026) and
the third card in the chipset slot.

## Conditions

| | vLLM PP=3 | llama.cpp |
|---|---|---|
| weights | `Qwen3.8-27B-AWQ` (W4, g128), 14.5 GiB | `unsloth Qwen3.8-27B-Q4_0.gguf`, 14.94 GiB |
| splitting | PP=3, stages 21/22/21 layers | `-sm layer` (default proportions) |
| KV | `int4_per_token_head` | `q4_0` (`-fa on`) |
| prefill chunk | 8192, long prefill threshold 2048 | `-b 2048 -ub 512` (default), pipeline mode |
| stage exchange | RAM + gloo (`VLLM_PP_HOST_TRANSFER`), synchronous | copies through RAM by means of HIP |
| speculation | none | none (MTP disabled) |
| slots | `MAXSEQ=8`, window 262 144 | `-np N`, slot window 126 976 |

The same probe: `tests/tools/kv-concurrency.py` (for llama.cpp -
`--rushij llamacpp`), prompts of random token ids with a different
seed per stream, `temperature=0`, 256 answer tokens with `ignore_eos`.
Aggregate prefill - the sum of prompts / time to the LAST first token;
aggregate decode - in the window where all streams generate. The llama.cpp measurement script is
`tests/tools/llamacpp-sweep.sh`, the records are in
`work/dani/kv-concurrency.jsonl` (stage `llamacpp-3karty`), the server log in
`logs/llamacpp-server-2026-09-23.log`.

A probe before the series (`llama-bench`, short context): pp2048 **429.5**,
tg64 **20.5** tokens/s (`logs/llamacpp-preflight-2026-09-23.log`).

## Speed at 125 000 tokens

| streams | engine | prefill per stream, tokens/s | **aggregate prefill** | last first token, s | decode per stream, tokens/s | **aggregate decode** |
|---:|---|---|---:|---:|---|---:|
| 1 | vLLM PP=3 | 356.6 | **356.6** | 351 | 10.5 | **10.5** |
| 1 | llama.cpp | 230.7 | **230.7** | 542 | 6.6 | **6.7** |
| 2 | vLLM PP=3 | 211.7; 206.7 | **413.3** | 605 | 6.6; 10.5 | **21.1** |
| 2 | llama.cpp | 226.8; 108.7 | **217.4** | 1150 | 0.4; 4.2 | **7.6** |
| 4 | vLLM PP=3 | 104.5; 100.6 × 3 | **402.4** | 1243 | 3.0; 6.6 × 3 | **22.8** |
| 4 | llama.cpp | 225.1; 106.9; 70.1; 52.3 | **209.3** | 2389 | 0.1-2.9 | **7.9** |

All answers are complete (125 000 of prompt, 256 of output), no errors in the records.

**How streams work in llama.cpp.** The streams get the first token in turn:
after 555, 1169, 1784 and 2389 s - every ≈600 s, that is, exactly the prefill time
of one prompt. The server processes the prompt of one slot, then the next, and
all that time the generation of the already ready streams goes at a few tokens per minute
(0.1-0.4 tokens/s). vLLM divides every step among all requests, so the first tokens
arrive almost simultaneously (1197 and 1243 s), and the three stages work on
different micro-batches.

**Context costs llama.cpp a factor of three in decode:** 20.5 tokens/s at a short
context against 6.6 at 125 000. For vLLM PP=3 the short context was not measured,
so there is nothing yet to split its 10.5 into the price of context and the price of stage
exchange.

## Capacity

For llama.cpp - a bring-up probe: the server allocates the whole KV cache and compute
buffers at startup, so a successful bring-up means that the window fits
(`logs/llamacpp-capacity-2026-09-23.log`, `work/dani/llamacpp-capacity.jsonl`).
A real load of 7 × 125 000 was not launched (more than an hour).

| windows | vLLM TP=2 (2 cards) | vLLM PP=3, `UTIL=0.97` | vLLM PP=3, `UTIL=0.93` | llama.cpp, pipeline mode | llama.cpp without it |
|---|---:|---:|---:|---:|---:|
| × 125 000 | 4 | 6 (but 4 streams -> OOM) | 5 | **7** | 8 |
| × 262 144 | 2 | 3 | 3 | 3 | 4 |
| cache tokens in total | 696 160 | 981 920 | 863 360 | 888 832 | 1 048 576 |

Video memory occupancy of llama.cpp (GB on cards `04` / `07` / `0b`):
1 × 262 144 - 9.89 / 9.36 / 9.62; 3 × 262 144 - 15.17 / 15.23 / 14.89;
7 × 126 976 - 15.31 / 16.03 / 15.54.

**What limits llama.cpp:** not the cache but the compute buffer. The `q4_0` cache costs
≈18 KiB per token, while occupancy grows by ≈30 KiB: the attention compute buffer
is proportional to the whole window (5.2 GB on card `07` at 1 048 576 tokens), and
pipeline mode keeps several copies of it. At 4 × 262 144 and 8 × 126 976 these
copies no longer fit, and llama.cpp switches to sequential mode by itself
(`sched_reserve: compute buffer allocation failed, retrying without
pipeline parallelism`).

## Why vLLM PP=3 does not give "twice the context"

The owner of the machine expected ≈30 GB for the cache on three cards against ≈15 on two.
Memory breakdown according to the PP=3 startup log (`UTIL=0.93`, GiB):

| | `04` (stage 1) | `07` (stage 2) | `0b` (stage 3) | total |
|---|---:|---:|---:|---:|
| weights and memory outside torch | 5.84 | 6.09 | 8.15 | 20.08 |
| activation peak (chunk 8192) | 1.63 | 1.63 | 1.61 | 4.87 |
| graphs | 0.35 | 0.38 | 0.36 | 1.09 |
| **KV cache allocated** | **7.40** | **7.15** | **5.10** | **19.65** |
| layers / padding layers | 21 / 4 | 22 / 3 | 21 / 3 | |
| blocks the stage can hold (estimate) | ≈394 | ≈381 | ≈283 | **284** (actual) |

1. **≈19.7 GiB remain for the cache on three cards, not 30.** Each stage
   keeps its own reserve for activations (1.6 GiB), its own HIP context (≈1.7 GiB
   outside torch per process) and its share of the `UTIL` margin. On stage 3 there is also
   the whole `lm_head`: fp16 (2.37 GiB) plus an int8 copy (`VLLM_ROCM_LMHEAD_INT8`,
   ≈1.2 GiB). In TP=2 it is split in half between two cards.
2. **Almost a third of what is allocated (31 %) does not work.** vLLM packs the stage layers into groups
   of the hybrid cache, and the attention group must equal the GDN group in size.
   Attention is on every fourth layer; with 21 layers (5 attention + 16 GDN)
   groups of 5 require 20 GDN layers - 4 are empty (`Add 4 padding layers,
   may waste at most 25.00% KV cache memory`). Then the number of blocks is
   the same for all stages, so the weakest one counts - `0b` with `lm_head`.
   A block for all 64 layers costs ≈49.2 MiB (TP=2: 11.0 GiB / 229 blocks);
   dividing what is allocated by (layers + padding) × 0.77 MiB gives for the stages
   ≈394 / ≈381 / ≈283 blocks - the actual 284 matches the weakest one.
   In total: 284 × 49.2 MiB = 13.6 GiB useful out of 19.65 (69 %).
3. **Each request also pays 6 blocks for the GDN state** (`align` mode) -
   at 125 000 that is 6 out of 48 blocks.

**The fix that follows from the breakdown (not measured):**
`VLLM_PP_LAYER_PARTITION=24,24,16`. The boundaries 24 and 48 are multiples of 4: each stage
gets whole periods "3 GDN + 1 attention" (6+18, 6+18, 4+12), the padding
disappears. The stage with `lm_head` takes 5 layers fewer. The estimate by the same
breakdown (a weight layer of ≈0.196 GiB moves between stages together with the layer):
the stages hold ≈378 / ≈375 / ≈506 blocks -> **≈375 blocks** (+32 % over
284; 1.6× over TP=2; 7 × 125 000, as in llama.cpp). The same change unloads
stage 3, which in prefill is busy at 95 % against 69 % on the XT.

## Why not "three times faster"

* **One stream in the pipeline does not speed up by construction:** a token passes
  the three stages sequentially, each card computes a third of the model, and the other two
  are idle at that time. It is the same in llama.cpp - and its one stream at 125 000
  is slower (6.6 against 10.5 tokens/s).
* **Prefill of several streams is already at the compute limit.** vLLM gave 413 tokens/s
  against 277 with TP=2 on two cards: ×1.49 with ×1.45 compute units
  (60+72+60 against 60+72). The cards in prefill are busy at 82 / 69 / 95 %
  (`2026-09-23-pp3-three-cards-thermal.md`) - the headroom is only in the balance of
  stages (split above). In llama.cpp the cards are busy at 40-50 %, hence its
  209-231 tokens/s.
* **Decode is where the real headroom is.** Aggregate vLLM decode grows from 10.5 to 21.1 with
  two streams (the stages overlap), but with four only to 22.8.
  Candidates, from the cheapest:
  1. the stage exchange is synchronous, through RAM and gloo (bypassing RCCL for a card without
     atomic operations) - the copies sit on the processor and do not overlap with
     computation; a card in a processor root port would bring RCCL back;
  2. defect A4 (`known-defects.md`): with TP=1 the W4A16 kernel on `down_proj`
     is launched once per token;
  3. the known decode overheads, constant per layer (42 % of a step, measured earlier).

  The 10.5 tokens/s cannot be split between these causes without a PP=3 measurement at a short
  context - this is the first next measurement.

## Heat

Full tables are in `2026-09-23-llamacpp-vs-vllm-3cards-thermal.md`. During
prefill (4 streams, average / maximum):

| | die `04`, °C | die `07`, °C | die `0b`, °C | power, W (`04`/`07`/`0b`) | occupancy, % |
|---|---:|---:|---:|---|---|
| vLLM PP=3 | 78 / 88 | 78 / 89 | 82 / 91 | 107 / 128 / 123 | 82 / 69 / 95 |
| llama.cpp | 66 / 74 | 66 / 74 | 67 / 77 | 66 / 71 / 54 | 43 / 40 / 47 |

llama.cpp is cooler exactly because the cards spend half the time waiting for one
another: less work per second - less heat.

## What to take for speeding up vLLM

1. `VLLM_PP_LAYER_PARTITION=24,24,16` - capacity and balance of stages; one
   server bring-up, the check is `num_gpu_blocks` and the absence of the line
   `padding layers`.
2. A PP=3 measurement at a short context - to split decode into the price of context and
   the price of exchange.
3. The card into a processor root port (NVMe x4 riser) - RCCL instead of RAM.
4. `VLLM_ROCM_LMHEAD_INT8=0` under PP - minus 1.2 GiB on stage 3 (this lever was found
   unsuitable for TP as well, `memory`: lmhead-int8-works-but-peak-eats-it).
5. There is nothing to adopt from llama.cpp in scheduling: with several streams it is
   worse. Its advantage in capacity comes from the absence of padding and of a
   separate activation reserve per stage, which in vLLM is cured by item 1.
