# Night studies of 29.09.2026: MTP at TP=2 and PP=3 - results

**Question.** Whether the goals N0-N7 of the plan `work/plans/plan-night-2026-09-29.md` are reached;
for the ones not reached - what cause has been established by measurement.

**Document status:** interim, being appended during the night. The final check
against each item of the plan is at the end.

## Instrument and configuration

9B measurement script: Qwen3.5-9B-AWQ, TP=2 (cards 0,1), int4-KV, `night-mtp-sweep.sh new`,
MAXSEQ=8, UTIL=0.92, MAXTOK=256, prompts of random
identifiers, `temperature=0`, `ignore_eos`. Speed is `shvydkist_dekodu_tok_s` from
`work/dani/kv-concurrency.jsonl` (mean per stream / total), acceptance rate is from
`logs/<stage>-spec-metrics.jsonl` (`mtp-metrics.py`, fixed 29.09).
Fork revision: n1 - `night-2026-09-29` before the merge; n7 - fd83333d4b.

⚠️ The prompts degenerate into loops: an acceptance rate of 0.9-0.97 at 300 tokens
overstates the MTP gain against real texts (review N0).

## 9B TP=2: N1 and N7 (tok/s, per stream / total; `a` is the acceptance rate)

| run | 300×1 | 300×2 | 300×4 | 8192×1 | 8192×4 |
|---|---|---|---|---|---|
| spec0 | 79.0 | 70.7 / 141 | 53.7 / 221 | 76.4 | 42.3 / 215 |
| spec2 | 113.0 a0.90 | 52.2 / 111 a0.97 | 29.5 / 114 a0.85 | 85.5 a0.59 | 25.3 / 104 a0.78 |
| spec2 + SMALLN | ⚠️ 79.8 | ⚠️ 47.6 / 100 | 38.7 / 153 a0.85 | 85.5 a0.59 | 32.9 / 143 a0.84 |
| spec2 + SMALLN + QLEN=3 | 112.5 a0.90 | 55.3 / 117 a0.97 | 37.9 / 143 a0.75 | 81.4 a0.52 | 33.6 / 151 a0.85 |
| schedule `[[1,1,2],[2,8,0]]` | 72.2 | 21.6 / 43 | 33.9 / 147 | 56.2 | 35.2 / 153 |

⚠️ the marked points coincided with HIP compilation and a torch reference on the CPU (67
threads) - step 35 ms against 24.8 with identical 91 drafts and 164 accepted;
SMALLN has no effect at M=3, and the same SMALLN in the next run gave 112.5.
Do not use.

9B conclusions:
* **N1 reproduces on 9B**: the draft schedule is slower than constant spec2
  on 1 stream (72 vs 113) and collapses on 2 (43 vs 111).
* **N7 reproduces**: spec2 on 2 streams (111) loses to spec0 (141).
  A step with M=6 costs ≈53 ms against ≈25 ms at M=3 and 14 ms of spec0 M=2.
* **SMALLN** (small M without the slow paths) gives +30-40 % on 4 streams
  (114 -> 153 and 104 -> 143), but spec2 stays below spec0 (221/215).
* **QLEN=3** on 8192: the step is the same (≈25 ms; the lower speed is from the lower
  acceptance rate 0.52 vs 0.59, the text differs because of different arithmetic).
  On 9B at 8192 attention is not decisive - the effect of N3 is measured on 27B.

## Cause of N7: the skinny kernel of the linear layers

`logs/mtp-step-model-2026-09-29-smalln.json` (27B TP=2, card 2, graph), ms per
step: `gate_up` M=1 6.17 -> M=3 7.98 -> M=5 11.87 -> M=6 (5+1) 18.39; `down`
M=3 4.50 -> M=4 (3+1) 8.29. The kernel `wvSplitK_int4_g` already within one call
gets more expensive by ≈22 µs per row (`gate_up`), while dot2+LDS per row is an estimate
of 7-10 µs; int4 unpacking and the zero point sit inside the loop behind the activation
rows. Above 5 rows (`down` - above 3 because of LDS) the weight is read twice.
Being checked with the kernel `night-n7-skinny` (in progress).

## N3: HIP kernel for qlen 1…4

* Accuracy against the fp32 reference: the tester's test `tests/tools/e3b-decode-qlen-accept.py`
  (56 checks) - PASSED on `night-n3-fdot2` (worst 9.6e-4, the plan's
  threshold 1e-3 - met). The orchestrator's own reference - 20 cases, ≤9.7e-4.
* Review (Sonnet, `ab4bfc76accde005e`): no correctness defects; `q_len > QL`
  silently left rows unwritten - fixed (NaN).
* Microbenchmark (card 2, 12/2 heads, block 3040, 256 segments, `--timer graph`,
  ms/layer "together", two repeats, spread <0.5 %; `logs/attn-fdot2-2026-09-29.{log,jsonl}`):

  | qlen | context | batch | N3 `night-n3-qlen` | N3 + fdot2 `night-n3-fdot2` | ratio |
  |---|---|---|---|---|---|
  | 1 | 32 768 | 1 | 0.215 | 0.204 | 0.95 |
  | 1 | 32 768 | 4 | 0.408 | 0.359 | 0.88 |
  | 1 | 125 000 | 1 | 0.404 | 0.344 | 0.85 |
  | 1 | 125 000 | 4 | 1.038 | 0.884 | 0.85 |
  | 3 | 32 768 | 1 | 0.370 | 0.364 | 0.98 |
  | 3 | 32 768 | 4 | 0.950 | 0.891 | 0.94 |
  | 3 | 125 000 | 1 | 0.846 | 0.759 | 0.90 |
  | 3 | 125 000 | 4 | 2.652 | 2.295 | 0.87 |

  **The goal "qlen=3 at 125k ≤1.3× of HIP qlen=1" is not reached**: 0.759 / 0.403
  (HIP qlen=1 before fdot2) = 1.88×. The cause is computation: at qlen=3 there are three times more
  rows (18 for two waves of 9), and P·V is already at the dot2 limit (1152 `v_dot2c_f32_f16`
  per wave and tile = 2304 multiplications, the minimum for fp16 weights). Further only by reducing
  arithmetic (e.g. P in int8 for `sdot4`), which hurts accuracy; not done.
  A side gain: the same fdot2 also speeds up ordinary decode (qlen=1) at 125k by 15 %.
* End to end 27B: queue `night-queue-n3-27b.sh` (pending).

## 27B TP=2 (measurement script `night-mtp-sweep.sh`)

⚠️ **Do not compare speed in tok/s between measurement scripts.** The plan's baseline (28.09,
`mtp-sweep-run.sh`) and the night script have different prompts, and the acceptance
rate of drafts depends strongly on the text (300×1: 0.70 here). What is compared is the **step
time** = 1000 / (tok/s per stream / (1 + accepted per draft)) -
`tests/tools/mtp-step-time.py`. For several streams - the median of the streams
(a stream whose prefill overlapped another's decode is understated).

| point | plan baseline, ms/step | spec2 + SMALLN (`n7-27b-spec2-smalln`) |
|---|---|---|
| 300×1 | 41.6 | 43.7 (a 0.70) |
| 300×2 | 96.5 | 88.7 (a 0.91) - −8 % |
| 300×4 | - | 140.6 |
| 32k×1 | - | 52.8 |
| 32k×2 | - | 121.2 (streams 16.2 / 30.8 - prefill overlapped) |
| 125k×1 | - | 81.5 (a 0.99) |
| 125k×2 | - | 207.4 (streams 19.1 / 8.7) |

Total of two streams at 300: 63.7 tok/s (goal N7 ≥ 70.2) - **not reached**
with SMALLN alone. Next - the skinny kernel N7-B (M=6: 45.4 -> 24.3 ms of linear layers per
step by the microbenchmark, reproduced by the orchestrator).

## N1: full graphs for dynamic speculation

Fork branch `night-n1-dyngraph` (b174c114f0, switch `VLLM_DYN_SD_FULL_GRAPHS`,
default 0): full decode graphs are captured for each query length from the schedule
(1 + K), not only for the largest one; without the switch MRV1 forcibly lowered the mode
to PIECEWISE. Script `tests/tools/dyn-sd-graph-check.py` (9B-AWQ offline, TP=1,
card 2, greedy, 128 tokens, three repeats, median; schedule `[[1,1,2],[2,8,0]]`;
`logs/dyn-sd-graph-check-2026-09-29.json`):

| mode | 1 request, tok/s | steps | 4 requests, tok/s per request | steps |
|---|---|---|---|---|
| a no speculation | 54.1 | FULL q=1 | 39.8 (39.4-39.9) | FULL q=1 |
| b constant K=2 | 68.9 | FULL q=3 | 18.5 | 153 PIECEWISE + 12 FULL |
| c schedule + full graphs | **70.4** | 100 % FULL q=3 | **36.5** (36.5 ×3) | 100 % FULL q=1 |
| d schedule, old behaviour | 63.2 | PIECEWISE | 33.8 | PIECEWISE |

* 1 stream: the goal is met - the schedule gives the speed of constant K=2 (102 %), whereas
  without the switch it lost 8 % to PIECEWISE.
* 4 streams: 91.7 % of the mode without speculation, the goal ≥95 % **is not reached**.
  The cause was established by reading code, not guessed: at K=0 the MTP drafter
  still performs its model pass so that the KV cache of the draft layer stays
  synchronous in case K>0 returns (`vllm/v1/spec_decode/llm_base_proposer.py`,
  branch `num_speculative_tokens == 0` - returns an empty tensor AFTER the pass).
  The step difference 27.4 − 25.1 = 2.3 ms ≈ one MTP layer with its launch. The repeats
  are stable (36.5 ×3), so this is not noise, although the window coincided with the start of the
  27B server on cards 0,1 (CPU load ≈5, `logs/cpu-load-n3-27b-spec2-smalln-qlen.log`).
  The remedy is to skip the drafter pass at K=0 and catch up its KV cache
  with a prefill of the skipped positions when K becomes >0 again; not done.
* Character-for-character match with mode a: the divergence appears no earlier than with
  constant K=2 (121 vs 93 on 1 request; 57 vs 17 on 4) - this is a divergence
  of greedy text between paths with different arithmetic, not a defect.

## 27B start failure with QLEN_MAX=3 (05:04)

The run `n3-27b-spec2-smalln-qlen` crashed in `profile_run` (`determine_available_memory`):
`CUDA error: an illegal memory access`, the error surfaced on `quant_act8` in
`w4a8_apply`; kernel: `[gfxhub] page fault … address 0x0 … Faulty UTCL2 client
ID: TCP (0x8)`, `PERMISSION_FAULTS: 0x3`, `RW: 0x0` (a shader read at the zero
address), card `04:00.0`, TP0. The workers exited cleanly, `gpu-health.sh` = 0.

`QLEN_MAX` has no effect on this pass: `_dummy_run(is_profile=True)` builds attention
metadata only with `force_attention` or a FULL graph (`gpu_model_runner.py`), so
the fork to the HIP kernel (`int4_per_token_head.py:1007`) is not
reached in profiling. A run with the same tree and `QLEN_MAX=1` (n7-27b-spec2-smalln)
and 9B with `QLEN_MAX=3` started. So it is most likely a random start failure
(historically 23 of 59 starts); the cause is not established. The next queue
(`night-queue-n3b-n7b-27b.sh`) was reordered so that the run without
`QLEN_MAX=3` goes first.

### 27B: skinny kernel (`n7b-27b-spec2-skinny`, SMALLN + `VLLM_ROCM_SKINNY_EXT=1`, QLEN_MAX=1, live tree b3658d5a78) - interim

| point | spec2 + SMALLN, ms/step | + skinny, ms/step | total of streams, tok/s |
|---|---|---|---|
| 300×1 | 43.7 | 39.1 (a 0.70) | 61.1 |
| 300×2 | 88.7 | **66.7** (a 0.91) | **84.7** (goal N7 ≥ 70.2) |

The acceptance rates in the two runs are identical (0.70 and 0.91): the texts are the same,
so the tok/s difference is from the step, not from the text.

The full run `n7b-27b-spec2-skinny` (05:11-05:51, rc=0), ms/step (in brackets - SMALLN without skinny):
300×1 39.1 (43.7); 300×2 66.7 (88.7); 32k×1 50.2 (52.8); 32k×2 98.9 (121.2);
125k×1 79.6 (81.5); 125k×2 186.9 (207.4). Total of streams: 300×2 84.7; 32k×2 57.6
(goal N7 at 32k ≥ 65.6 - **not reached**); 125k×2 31.1. On a long context
the step is determined by attention, so the gain of the linear layers dissolves (−2…−10 %).

### 27B: N3 end to end and the baseline without MTP (queue finished 06:56, all rc=0)

Tok/s per stream (total), `a` is the acceptance rate, step in ms. Live tree b3658d5a78, SMALLN=1, skinny=1.

| point | spec0 (`n7b-27b-spec0-skinny`) | spec2, QLEN=1 (`n7b-…-skinny`) | spec2, QLEN=3 (`n3b-…-skinny-qlen`) | MTP vs spec0 |
|---|---|---|---|---|
| 300×1 | 38.1 | 61.1 (a 0.70) | 58.6 (a 0.64) | +54 % |
| 300×2 | 35.0 (70.0) | 42.4 (84.7) | 42.7 (**85.5**) | +22 % |
| 32k×1 | - | 54.3 | **65.4** (a 0.85), step 41.2 | - |
| 32k×2 | 25.7 (51.3) | 28.8 (57.6) | 35.4 (**70.8**), step 79.5 | +38 % |
| 125k×1 | - | 37.4, step 79.6 | **63.9** (a 0.99), step 46.6 | - |
| 125k×2 | 21.6 (43.3) | 15.5 (31.1) | 27.1 (**54.2**), step 107.2 | +25 % |

Check against the goals:
* **N7 is met**: the total of two streams is 85.5 at 300 (goal ≥70.2) and 70.8 at 32k
  (goal ≥65.6); MTP on two streams is now faster than spec0 at all three
  lengths of the same measurement script (+22…+38 %). The reason it was reached: the skinny kernel
  (linear layers of small M) plus HIP attention for qlen=3.
* **N3 end to end is met**: spec2 125k×1 = 63.9 (goal ≥45), 32k×1 = 65.4
  (goal ≥56). Acceptance rate: 32k 0.85 vs 0.86, 125k 0.99 vs 0.99;
  at 300×1 0.64 vs 0.70 (−6 p.p., the threshold of 3 p.p. is exceeded at one point of
  six - the text diverges because of different attention arithmetic; a measurement on
  real texts is needed, not on random identifiers). The microbenchmark goal
  "qlen=3 ≤ 1.3× qlen=1" is not reached (1.88×), but end to end HIP qlen=3
  shortens the step at 125k×1 from 79.6 to 46.6 ms, because it replaces the Triton path.
* The 05:04 start failure with QLEN=3 did not repeat (the run came up on the first attempt).

## N1: repeat on a quiet machine (06:57, `night-n1-dyngraph` 59ba4b5ac5 - with the idempotent addition)

a: 55.0 / 40.1; b: 68.9 / 18.5; c: **70.5 / 36.2**; d: 63.2 / 33.8 (1 / 4 requests, tok/s per
request). On 4 requests c = 90.4 % of a (first run - 91.7 %): the lag is
systematic, not from load. The cause is the drafter pass at K=0 (see
above). Goal N1 is met on 1 stream, not on 4. The reviewer added a hypothesis:
steps with mixed draft lengths at a K transition go eager; there are none
here (381 steps, 100 % FULL q=1), so for this script the hypothesis is rejected.

## N4: breakdown of the PP=3 microbatch (07:06-07:20, Triton, 24/24/16, `VLLM_PP_STAGE_TRACE=1`)

The trace of one server is cut by the marks of `logs/pp3-trace-2026-09-29/marks.tsv` into
the directories `300x1`, `300x2`, `300x3`; summary `tests/tools/pp-stage-trace-summary.py DIR --skip 20`.

Instrument check: 300×1 - critical path 52.5 ms (median 50.4) against a period
of 51.6 ms and 51.4 ms from the plan: agrees within 2 %.

300×3 (41.7 tok/s in total, like 41.5 in the matrix of 27.09), ms per microbatch:

| stage | CPU launch | GPU | sending* | logits+sampling | idle | GPU utilization |
|---|---|---|---|---|---|---|
| 0 | 7.27 | 15.84 | 16.27 | - | 0.39 | 66 % |
| 1 | 6.95 | 15.88 | 15.77 | - | 0.35 | 66 % |
| 2 | 9.86 | 10.79 | - | 2.82 + 13.06 | 0.21 | 58 % |

\* sending includes waiting for the end of the pass on the GPU (the card->host copy is synchronous).

The period is 23.9 ms against the bound of the longest stage of 15.9 ms (≈17.5 ms with overheads).
**The cause is established, the breakdown explains 100 % of the difference**: the cycle of stage 0 =
CPU launch 7.27 + GPU 15.84 + idle 0.39 + ≈0.4 = 23.9 ms. The CPU launch
of the next microbatch does NOT overlap with the computation of the current one, because
`isend_tensor_dict` (`vllm/distributed/parallel_state.py:1055`) at
`VLLM_PP_HOST_TRANSFER=1` copies the output to the host synchronously (`_to_host`) - the stage
thread stands for the whole GPU time, and only then takes the next microbatch. The stages
are balanced (GPU 15.8/15.9/10.8 + logits 2.8), so the hypothesis "uneven stages"
is rejected; "a shared host resource" - only partly (CPU launch grows from 3.3 ms
at 300×1 to 7.3 at 300×3 - competition of processes for the CPU).

## N5: not done - the change exceeds the plan's limit

The fix: for transfer through RAM - an asynchronous copy into pinned memory with
a HIP event, waiting for the event and `isend` in a background thread of the stage (FIFO), a buffer
pool with a check that the previous send has completed. Size ≈100 lines and
parallel use of the gloo group from two threads - a risk of a pipeline hang,
that is, of a stuck vLLM process on the live machine. The plan allowed only a change of up to
~50 lines with a switch; so only an estimate: with overlap the period ≈ max(GPU 15.9;
CPU 7.3) + ≈1 ms ≈ 17 ms -> 300×3 ≈ 58 tok/s (goal N5 ≥ 50). The decision is for the human.

## N6: PP=3 with the HIP attention kernel (07:22-08:03, 24/24/16, `KERNEL=new`, fdot2)

The HIP kernel is loaded on all three stages (server log), the answers are complete
(256 tokens in each stream), 0 preemptions.

| point | total decode, tok/s | for comparison |
|---|---|---|
| 300×3 | 41.7 | Triton in N4: 41.7 - bound by the host (N4), not by attention |
| 32k×3 | 34.2 | - |
| 125k×1 | 14.1 | - |
| 125k×3 | 29.7 | Triton 27.09: 25.3 (+17 %) |

**N6 is met** (measured, complete answers, 0 preemptions); 4×125k was not measured -
the end of the night.

## N1 on 27B (`n1-27b-dyn-fullgraph`, 08:26-08:47, fork 5b70ae7b19)

Schedule `[[1,1,2],[2,8,0]]`, `VLLM_DYN_SD_FULL_GRAPHS=1`, SMALLN + skinny + HIP
qlen≤3. Comparison is with runs of the same night on the same measurement script.

| point | dynamic schedule, tok/s per stream (total) | baseline | ratio | goal |
|---|---|---|---|---|
| 300×1 | 58.2 | spec2 K=2: 58.6 | 99.3 % | ≥95 % - met |
| 32k×1 | 64.6 | 65.4 | 98.8 % | met |
| 125k×1 | 63.3 | 63.9 | 99.1 % | met |
| 300×4 | 23.6 (89.6) | spec0: 27.5 (111.3) | 86 % (total 80.5 %) | ≥95 % - **not reached** |

The price of full graphs for two query lengths: capture 2.31 GiB against 1.24 GiB, KV
cache 316 194 tokens against 426 997 (−26 %; server logs of the same runs).
On 27B the lag on 4 streams is larger than on 9B (86 % vs 90 %): at K=0
the drafter pass (the MTP layer with its own TP exchanges) stays in every step,
≈ +6 ms to the 36.4 ms step of spec0. The further way is to skip the drafter pass
at K=0 and catch up its KV cache when K>0 returns; not done.

## N2: share of verification attention in the slope of the MTP step

Microbenchmark `logs/attn-qlen-2026-09-29.json` (card 2, 12/2 heads, block 3040, 256
segments, `--timer graph`, ms per layer "together"):

| kernel | qlen | 32k × 1 | 125k × 1 | 32k × 4 | 125k × 4 |
|---|---|---|---|---|---|
| Triton | 1 | 0.328 | 0.824 | 0.838 | 2.775 |
| HIP (before fdot2) | 1 | 0.213 | 0.403 | 0.387 | 1.030 |
| Triton | 3 | 0.840 | 2.627 | 2.973 | 10.019 |
| HIP + fdot2 | 3 | 0.364 | 0.759 | 0.891 | 2.295 |

In 27B there are 16 full-attention layers (out of 64). The slope of Triton qlen=3: 16 × (2.627 − 0.840) /
92.2 thousand tokens = **310 µs per thousand tokens ≈ 94 % of the slope of the MTP step (330)**.
HIP qlen=3 lowers the slope to 16 × (0.759 − 0.364) / 92.2 = 69 µs. Forecast of
the savings at 125k×1: 16 × (2.627 − 0.759) = 29.9 ms of the step; measured end to end
79.6 -> 46.6 = 33.0 ms (the forecast explains 91 %). **N2 is met.**

## Summary by goals (checked against the plan's table of goals)

⚠️ N1, N3, N7 were measured on the night script `night-mtp-sweep.sh` (prompts of
random identifiers, acceptance rate 0.85-0.99 outside 300×1). The plan's thresholds
in absolute tok/s are tied to the 28.09 script, so the relative
statement of the goal on the same script is checked as well. MTP on two streams wins only while
the acceptance rate is above the break-even point: by step time (66.1 vs 28.6 ms
at 300×2, 79.5 vs 39.0 at 32k×2) - **0.66 at 300 and 0.52 at 32k**. On
real texts the rate has not been measured yet.

| goal | state | number | grounds |
|---|---|---|---|
| N0 | **met** | review: 12 findings, the critical ones fixed; 6, 9, 10, 11 closed 29.09 | `work/reports/2026-09-29-hip-kernel-review.md` |
| N1 | 1 stream - **met** (27B: 99.3/98.8/99.1 % of K=2 at 300/32k/125k); 4 streams - **not reached** (27B: 86 %, 9B: 90.4 %; cause - drafter pass at K=0); price - −26 % of KV cache | | sections "N1" |
| N2 | **met** | attention qlen=3 = 94 % of the slope of the MTP step | section "N2" |
| N3 | accuracy - met (≤9.7e-4); microbenchmark 1.3× - **not reached** (1.88×, dot2 limit); end to end - **met** (125k×1 63.9 ≥ 45; 32k×1 65.4 ≥ 56); acceptance rate - at 5 of 6 points within 3 p.p., 300×1 −6 p.p. | | sections "N3", "27B" |
| N4 | **met** | the breakdown explains 100 % of the difference 23.9 − 17.5 ms: the CPU launch of the stage (7.3 ms) does not overlap with the GPU because of the synchronous copy to the host | section "N4" |
| N5 | **not reached** | change of ≈100 lines, over the plan's limit; estimate 300×3 ≈ 58 tok/s | section "N5" |
| N6 | **met** (except 4×125k - end of the night) | 300×3 41.7; 32k×3 34.2; 125k×1 14.1; 125k×3 29.7; 0 preemptions | section "N6" |
| N7 | **met** on the night script | 2 streams: 300 - 85.5 (≥70.2; +22 % to spec0 of that script), 32k - 70.8 (≥65.6; +38 %) | section "27B" |

Decisions left to the human: whether to enable by default the skinny kernel (`VLLM_ROCM_SKINNY_EXT`),
HIP attention with `QLEN_MAX=3`, full graphs of the dynamic schedule; whether to make the N5 change
(asynchronous transfer between PP stages); merging the night branch of the fork
`night-2026-09-29` (5b70ae7b19) into production.
