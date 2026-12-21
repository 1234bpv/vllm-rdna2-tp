# MTP: mechanics, limitations and flaws

A summary of memory records for 02.09–15.09.2026. Answers the question: **what
does MTP speculation break, under what conditions and why.**

Performance numbers are NOT duplicated here - they are in
`docs/measurements/2026-09-15-mtp-vs-threads-baseline.md`, and that
document has to be read starting from §10, which revises §5-§9.

## 1. Correctness: MTP destroyed generation in Ukrainian - fixed 03.09

**Measurement.** A clean pair, the difference only in speculation: the same weights (AWQ), window
262144, int4 cache, `lm_head` int8, `t=1.0 top_p=0.95 top_k=20`, 16 identical
seeds, `max_tokens=2000`, `enable_thinking=false`.

| | good of 16 |
|---|---:|
| MTP enabled (`SPEC_N=2`) | **0** |
| MTP disabled | **16** |

Form of the breakdown: half of the runs stop at 20–100 tokens with a fragment
(49–236 characters), the other half grinds to the limit with "scatter" - one character per
line. Word corruption: "Hermiony **hreynnier**", "**sviii** svit".
Both AWQ and UD-Q5_K_XL gave 16 of 16 without MTP, that is, there is no difference at all between 4 and 5 bits in
direct generation.

⚠️ **Why it was not noticed earlier:** measurements were on tasks with REASONING, where the breakdown
is hidden.

**Cause (found in code and confirmed by measurement).** The decision to accept
a draft is random - `generate_uniform_probs`
(`v1/sample/rejection_sampler.py:608`) has its own generator on each
rank. The ranks accept a different number of drafts (measured on 23.0% of steps).
The model is hybrid (48 `linear_attention` layers of 64), so
`_update_states_after_model_execute` (`gpu_model_runner.py:1622`) shifts
the recurrent state by this number - while the broadcast `VLLM_ROCM_TP_SYNC_SAMPLED`
lives in `_bookkeeping_sync` much later. The broadcast equalizes the tokens, but
the state has already been shifted differently. The KV cache would survive this (rejected positions
are overwritten), the recurrent state would not: it is cumulative.

**Why the greedy pass was clean:** `rejection_random_sample_kernel`
exits immediately on `is_greedy`, randomness is not involved. That is exactly why
the check of six depths on 02.09 saw nothing.

**Fix:** the broadcast of the sampled tokens between TP ranks was moved BEFORE
the shift of the recurrent state. After that 16 good of 16.

## 2. MTP forbids `min_p` and `logit_bias`

`vllm/sampling_params.py:995`:

```python
if self.min_p > _SAMPLING_EPS or self.logit_bias:
    raise VLLMValidationError(...)
```

Text: "The min_p and logit_bias sampling parameters are not yet supported
with speculative decoding". Measured on production: `min_p` not sent - 200,
`min_p=0` - 200, `min_p=0.05` - **400**. `top_k`, `top_p` and an empty
`logit_bias` - 200.

**The source of `min_p` is the router, not OpenWebUI**: in the OpenWebUI database not one
model and not one user stores sampling parameters. The floor
`MINPFLOOR` in `verify()` deliberately skips the speculation case
(`speculative_config is None` in the condition) - the warning about this mine had been lying in
the code since 26.08 and went off exactly as described there.

## 3. The hang on request abort CANNOT be bypassed by asynchrony

The hypothesis from the open questions (21.08) was checked on 02.09 by reading code and
**refuted**. The method `qwen3_5_mtp` really is part of `EagleModelTypes`
(`config/speculative.py:37-68`), so vLLM does not disable asynchronous
scheduling. But that does not bypass synchronization (`gpu_model_runner.py:2171`):

```python
needs_cpu_accepted_counts = event is not None and not (
    use_async_scheduling and mamba_cache_mode != "align")
```

Qwen3.5 is hybrid, and an enabled prefix cache forces
`mamba_cache_mode = "align"` (`model_executor/models/config.py:603`). Then
`not (True and False)` = `True`, and `synchronize()` is executed on every step.
The only bypass is to disable the prefix cache, which must not be done: the hit rate in
a live session is 46.9%.

✅ **But the main thing was found out:** this path exists ONLY with speculation -
`num_accepted_tokens_event` is created under the condition `if self.num_spec_tokens`
(`gpu_model_runner.py:970-973`). Without MTP the event is `None`, and the hang is
structurally impossible. So modes without speculation do not have this flaw.

## 4. Mechanics of the attention kernel: why MTP is more expensive than it seems

The kernel processes a block of `BLOCK_M` rows, where a row is a pair (query token ×
query head). Query tokens in the block: `BLOCK_Q = BLOCK_M /
num_queries_per_kv`. For Qwen3.8-27B per rank at TP=2: 12 query heads,
2 KV heads, that is `num_queries_per_kv = 6`.

| mode | `max_seqlen_q` | `BLOCK_M` | `BLOCK_Q` | passes over KV |
|---|---:|---:|---:|---:|
| decode without MTP | 1 | 8 | 1 | 1 |
| MTP n=1 | 2 | 16 | 2 | 1 |
| **MTP n=2** | **3** | **16** | **2** | **2** |
| MTP n=3 | 4 | 16 | 2 | 2 |
| MTP n=4 | 5 | 16 | 2 | **3** |

Three verification tokens do not fit into a block of two, and the whole cache is reread
twice. At a context of 200 thousand this is **+30.2 ms per step** - exactly as much
as the context itself costs. Checked by a direct call of `_resolve_block_m`
(`vllm/v1/attention/ops/triton_unified_attention.py`).

### 4.1. `BLOCK_M=32` cures this at n=4 and crashes the server at n=2

Crash condition: `max_seqlen_q < BLOCK_Q`. At n=2 (`max_seqlen_q = 3`,
`BLOCK_Q = 32/6 = 5`) the very first request gives

```
Triton kernel JIT compilation during inference: _attn_packed
CUDA error: an illegal memory access was encountered
Worker proc VllmWorker-0 died unexpectedly -> EngineDeadError
```

and in `dmesg`: `amdgpu: in page starting at address 0x0 from client 0x1b
(UTCL2)`. ✅ The machine survived, `gpu-health.sh` = 0.

At n=4 (`max_seqlen_q = 5`) it coincides with `BLOCK_Q = 5` and everything works:
180 thousand tokens, warm, preemptions 0 -

| configuration | tok/s | step | accepted per step |
|---|---:|---:|---:|
| without MTP | 17.48 | — | — |
| MTP n=2, default block | 26.58 | 108.5 ms | 2.90 |
| **MTP n=4 + `BLOCK_M=32`** | **30.61** | **133.3 ms** | **4.08** |

This is the first case where depth 4 beats depth 2 (+15%), and it cancels
the old rule "the optimum is depth 2" for long context. The output is coherent
(fingerprint `caa92f2e9288eaa2`), that is, the flaw "n=4 gives garbage under CUDA graphs"
did not reproduce here.

⚠️ The gain was measured with tracing enabled on both branches. Against the production baseline
without tracing it is smaller: +5.6% and +2.9%, not +7.8% and +13.7%.

### 4.2. `BLOCK_M=64` halves decode

| server | `MAXSEQ` | prefill | decode |
|---|---:|---:|---:|
| default `BLOCK_M` (baseline) | 4 | 343.2 | 23.09 |
| `EDGE_MASK=1` | 1 | 246.2 | **23.10** |
| `BLOCK_M=64` | 1 | 237.0 | **10.34** |

`BLOCK_M=64` does not harm prefill (237.0 against 246.2 in the neighbour with the same
`MAXSEQ` - 3.7%, noise), while decode drops twofold. The mechanism is consistent with
register pressure: the Q tile and accumulator are four times larger.

⚠️ **Retracted statement:** at first I declared that `BLOCK_M=64` worsens
prefill by 31%, comparing 237.0 with the baseline 343.2. The baseline had been taken on a server
with `MAXSEQ=4`, and both flag runs with `MAXSEQ=1`. The comparison
is incorrect; the table above is the valid one.

## 5. Refuted: CUDA graphs do NOT pad the MTP batch

On 15.09 I saw `capture_sizes: [1, 2, 4]` in the startup log and decided that
the verification batch (M=3) is padded to 4 on every step, doubling the traffic of
`down_proj`. **No.** That line is a configuration dump from before the last step of
setup. Further on, `adjust_cudagraph_sizes_for_spec_decode`
(`vllm/config/compilation.py:1519-1564`) rounds each size up to
a multiple of `uniform_decode_query_len = 1 + num_speculative_tokens` and discards
what went over the ceiling. The ceiling itself is also not the one in the formula
`max_num_seqs*(1+n)*2`: after the list is built it is truncated to
the largest bucket size (`config/vllm.py:1987-1993`).

Confirmed by the number of captured graphs in the logs of two live servers.

## 6. What of this is valid for production

* MTP has been enabled in production since 03.09.2026; both reasons to keep it disabled
  are removed (the destruction of generation is fixed, the hang risk is deemed
  acceptable). The hang flaw itself remains unfixed - §3.
  ⚠️ **Since 05.09.2026 production runs without MTP** (mode "agent-4", `SPEC_N=0`):
  speculation is incompatible with four streams. The item above is history; enable
  MTP again only in the single-stream mode `mode-mtp.sh`. (Clarified 22.09.)
* Do not send `min_p` through the router - §2.
* Depth: 2 on short prompts, 4 together with `BLOCK_M=32` on long ones;
  never enable `BLOCK_M=32` at n=2 - §4.1.

## 7. Refuted explanations and attempted fixes

These three records did not get into the baseline document, because none gave a number
that could be relied on. They are worth keeping precisely as refutations.

### 7.1. Dynamic speculation depth does not remove the conflict

On 14.09 `speculative_config.num_speculative_tokens_per_batch_size`
(`vllm/config/speculative.py:181`) was checked as an attempt to reconcile "fast single stream"
and "four streams" by different branches of ONE launch. Configuration
`[[1,1,2],[2,4,0]]`: with one active request K=2 drafts, with 2-4
requests K=0, that is, theoretically "disabled".

| configuration | total decode |
|---|---:|
| 1 stream, dynamic scheme (expected K=2) | 47.37 tok/s, not 66 |
| 4 streams, dynamic scheme (expected K=0) | **23.00** - the same as always-MTP |

That is, K=0 still makes the forward pass of the draft. The lever does not work.

### 7.2. Weight traffic model: the mechanism yes, the forecasts no

The measurement script counts the bytes the kernel has to read per decode step, from the real shapes
of the weights (safetensors), without a run on the card. For Qwen3.8-27B-AWQ, TP=2, bandwidth
430 GB/s:

| M tokens | traffic | weight time | kernel launches |
|---:|---|---|---:|
| 1-3 | 7.59 GB | 17.65 ms | 401 |
| 4-5 | 9.07 GB | 21.10 ms | 465 |
| 6 | 13.91 GB | 32.35 ms | 801 |
| 12 | 21.71 GB | 50.49 ms | 1265 |

The steps are `chunk_m = min(5, 32768//K)`: for `down_proj` (K=8704)
`chunk_m=3`, for the rest 5. So M=6 costs twice as much as M=3, and the mechanism
is described correctly.

⚠️ **But the model's forecasts did not come true.** It predicted a request cost of
×1.00 / ×2.00 / ×2.33 on 1/2/3 streams, measured ×1.00 / ×2.51 / ×5.72.
It erred towards optimism. Later it turned out that the measured ×2.51 and ×5.72
are themselves largely an instrument artifact - see §10 of the baseline document. So
the model is neither refuted nor confirmed: there is simply nothing to check it against
until the measurement script is fixed.

### 7.3. "80+ tok/s with four streams" is WITHOUT MTP

I repeatedly measured MTP together with four streams (23 tok/s) and arrived at
a false generalization that "four streams with 80+ tok/s" are unreachable at all.
It was the generalization that was false: the goal never required MTP with four
streams. Sources that show this:

* `configs/mode-threads.sh` (documented 02.09.2026): "4 streams, WITHOUT
  speculation: 32.7 / 93.4 tok/s" - per stream and total;
* vLLM's own counter `Avg generation throughput` on a live server
  04.09: steady 74–97.9 tok/s.

**Conclusion:** MTP and multi-streaming are two DIFFERENT modes, each with its own
ceiling, not addends. They can be compared only at the same prompt
length, and the crossover lies somewhere at 44–88 thousand tokens.
