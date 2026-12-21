# List of known defects and open questions

**Opened:** 18.09.2026, extracted from `project notes` during reorganization.
**Current.** Permanent - do not delete; an item is closed by a note about what
and when it was closed, not by deletion.

The first part - measurement traps: places where the test machine or the profile misleads.
The second part - what is broken or unresolved.

---

## Measurement traps

**An SSE fragment is not equal to a token even without speculation** (27.09).
On the paired E4 at 125k, fragments merged at SPEC_N=0. Old numbers
are marked as estimates; thresholds of +25/+50% cannot be accepted on their basis.
`kv-concurrency.py` now requests token_ids, checks the count against
usage, counts tokens in the shared window. CPU tests and a real smoke
test PP=3 (300 prompt tokens, 32 responses) passed. The time measured is the
client's receipt of the response, not GPU execution. New measurement-tool fingerprint `token_ids_v2`.

**A single RCCL test is noise.** Collective failure is unstable (~50/50),
it is decided at communicator initialization and then stays stable for the whole process.
6-8 runs are needed. Several "found cures" were not confirmed on repeat.

**A profile taken under a FULL graph cannot be trusted.** Absolute numbers are inflated fourfold,
the kernel that waits on the collective is shown as "busy", although during that time a neighboring card does useful
work. Because of this I twice made a wrong diagnosis. Check with
end-to-end A/B comparisons (`VLLM_ROCM_SKIP_ALL_REDUCE=1` etc.).

**`ast.parse` does not catch a truncated class.** A module-level function with zero indentation,
inserted before a method, drops the remaining methods from the class - the syntax stays
valid, and the server fails with `AttributeError`. After every edit to the vLLM sources
check the set of class methods against `git HEAD`.

**A request aborted in the middle of prefill hangs the worker.** On 21.08 the client (Claude Code)
gave up two seconds before the end of prefill on 47 thousand tokens - and the worker stayed
forever in `num_accepted_tokens_event.synchronize()`
(`gpu_model_runner.py:2176`, MTP path). From outside this is indistinguishable from work:
both cards at 99%, the workers at 300% CPU each, because `synchronize()` on ROCm spins
the processor. `/metrics` tells them apart: `generation_tokens_total` stays at 1, and
`spec_decode_num_drafts_total` - at 0, that is, it hung at the very first step
of speculation. It had to be killed with SIGKILL (the driver survived that time, `dmesg`
clean). Prevention - do not let the client abort: `API_TIMEOUT_MS`
is set in `the local client` (the local client has its own, already 1800000).

**During prefill vLLM is silent, which looks like a hang.** The statistics line
goes to INFO only when throughput is nonzero, and prompt tokens
are counted all at once only when the request emits its first token - so two minutes
of prefill give zero lines, and then "Avg prompt throughput: 23627 tokens/s"
(this is 47 254 tokens divided by a 2 s window, not a speed). Fixed in
`loggers.py`: `engine_is_idle` now also takes `num_running_reqs` and
`num_waiting_reqs` into account, so during prefill a line appears every `STATS_SEC` seconds
with the growing KV-cache occupancy. The true prefill speed is ~380 tokens/s.

**The sum from `moe-speed.py` over several streams is wrong** (30.09.2026, M12). The speed of each stream
is measured in its own window, and the windows do not coincide: a stream whose prompt is already in the prefix cache decodes
on its own while the others are in prefill, and the prefill duration at spec2 jumps (TTFT 0.5-7.8 s). So on 29.09
the result "MTP on 4 streams −34%" was obtained for 35B-A3B, although in fact +24% (with correct
graph sizes). For several streams - `tests/tools/moe-speed2.py` (unique prompts, server counter
in the shared window). For a single stream `moe-speed.py` is suitable.

**Speculation silently changes the sizes of captured graphs** (30.09.2026, M12).
`adjust_cudagraph_sizes_for_spec_decode` rounds them to multiples of 1 + K: typical
[1, 2, 4, 8, 16, 24] at K = 2 become {3, 6, 9, 18, 24}. A step of 4 streams (12 tokens)
is padded to 18, and dense fp16 layers with n > 16 go to hipBLASLt instead of `wvSplitK` - on
35B-A3B this is 216 -> 153 tokens/s. The fix is explicit sizes:
`--compilation-config '{"cudagraph_capture_sizes":[1,2,3,4,6,8,9,12,16,18,24]}'`
(`CG_SIZES` in `tests/tools/moe-35b-tp2.sh` and `tests/tools/pp3-sweep.sh`). ⚠️ An explicit set is rounded
the same way, so it must contain only multiples of 1 + K for the needed steps (12, 15, 21 …) -
16 would become 18 all the same. The production `configs/run-vllm-qwen.sh` does not set them -
for the 27B MTP modes this is not verified.

**`rocprofv3` does not work with torch from a venv** (26.09.2026). It crashes before the first
kernel: `api registration failed with error code 16: Configuration request
occurred outside of valid rocprofiler configuration period`. `libtorch_cpu.so`
pulls in its own `torch/lib/librocprofiler-sdk.so.1`, and that one initializes
alongside the system one (ROCm/TheRock#6695, fix ROCm/rocm-systems#10725).
`LD_PRELOAD` of the system `librocprofiler-sdk`/`-register`/`hsa-runtime`/
`amdhip64` does not help. There are no hardware counters for kernels under torch;
kernel time - `torch.profiler`, memory bandwidth - by a reference kernel
(`work/reports/e2-attention-decode-notes.md`).

---

## Open items

## New default switches crash production 27B TP=2: page fault at address 0x0 (29.09.2026, open)

The switches `VLLM_ROCM_SMALLN_FIX=1`, `VLLM_ROCM_SKINNY_EXT=1`,
`VLLM_ROCM_INT4_DECODE_KERNEL=new`, `VLLM_ROCM_INT4_DECODE_QLEN_MAX=3`, enabled by default
(fork a80c046785), brought the production service down on the first request of the baseline check (35 tokens
of prompt): `[gfxhub] page fault … address 0x0 … UTCL2 client TCP`, card 04:00.0 (TP0).
The same sign appeared in the night run at 05:04 (SMALLN + QLEN=3 + HIP, without skinny, `profile_run`).
Default values were rolled back (f11fd510e1).

What is already ruled out (29.09):
* 9B on a third card (the same RX 6800, 60 CU), all four switches + vision +
  KV offload, prompts of 8..65 tokens - no failure (`tests/tools/compat-9b-card2.sh`,
  `logs/compat-9b-all4-mm-off.status`);
* the skinny kernel on 27B shapes at TP=2, M = 1..64 - bitwise match with the old path
  (`tests/tools/compat-skinny-27b-shapes.py`), measurement tool checked (5 calls of the extension at M=35);
* a night run of 27B spec0 with SMALLN + skinny + HIP at QLEN=1 worked.
Common to both failures: 27B TP=2, `QLEN_MAX=3`, HIP attention kernel. Runs of 27B with QLEN=3:
2 failures out of 4 starts; with QLEN=1: 0 out of 3.

On the test machine, `tests/tools/compat-27b-tp2.sh` (production arguments, all four switches, QLEN=3),
11:00-11:20: **4 clean starts out of 4** - with `AMD_SERIALIZE_KERNEL=3`, without it, with prompts
of 1-3 tokens (including mixed with three decodes - the only thing that without speculation enables
QLEN=3) and with cold compilation (`VLLM_DISABLE_COMPILE_CACHE=1`). The cause was not
reproduced. The same signature (0x0, TCP, 04:00.0) the card gave on 19.08 and 15.09 without these
switches (`docs/arkhiv/journal-2026-08-19.md`, `mtp-notes.md` §4.1).
Decision of 29.09: in production SMALLN, skinny, HIP - default; `QLEN_MAX` default 1 (3 - only in
MTP modes, `run-int4-mtp.sh`). Production with them: baseline check and 41/41 prompts.

**Repeat on 29.09 15:38 - with `QLEN_MAX=1`**, so the hypothesis "common to both - QLEN=3" is refuted.
The production service (fork e5cf386ae5, SMALLN + skinny + HIP default, in the unit
`VLLM_ROCM_INT4_DECODE_QLEN_MAX=1`) failed on the first request of the baseline check after start-up:
the same signature, 2 lines of `page fault` on 04:00.0 from pid TP0, address 0x0, client TCP.
Now failures occur also with QLEN=1 (previously 0 out of 3, before the compat-27b-tp2 test-machine run and the production start-up
after the decision); the exact count of starts was not tallied. TP1
(07:00.0, no page fault) got stuck; cleared at 20:31 with the script `configs/kill-stuck-rank.sh`,
KFD empty, gpu-health 0.

**Reproduction on another model - 29.09 22:52.** Qwen3.5-35B-A3B (`cyankiwi/…-AWQ-4bit`, tree
`src/vllm-moe`@9243d6330b, MoE kernel RDNA2, SMALLN + skinny + HIP default, `QLEN_MAX=1`) with
`SPEC_N=2` (MTP) failed on the very first request (50 prompt tokens): illegal memory access, in the kernel
`page fault … address 0x0 … UTCL2 client TCP (0x8)`, `PERMISSION_FAULTS 0x3`, card 04:00.0,
pid TP0 - the same signature. The same checkpoint without MTP (`SPEC_N=0`) - clean (probe, speed,
0 page faults). TP1 got stuck - cleared with `configs/kill-stuck-rank.sh`, driver intact. The isolation
of the switches - queue `tests/tools/queue-pf0-bisect-mtp.sh`, summary - `logs/queue-pf0-bisect.results`:
**all four start-ups are clean**, including `rep` with the same flags, `oldsw` (Triton attention,
SKINNY=0, SMALLN=0), Triton attention alone, MoE Triton. So the defect is random (spec2 on 35B-A3B -
1 failure in 5 start-ups), and one run per variant does not separate it; separation needs ≥5-10
start-ups per variant or an instrument that catches the first access to address 0 (e.g.
`AMD_SERIALIZE_KERNEL=3` + `HIP_LAUNCH_BLOCKING=1` on rank TP0).

Incidentally found: the HIP-extension build directories are shared by all working trees, and
`vllm_w4a4_rdna` - also without a hash in the name; a change of tree rebuilds `.so` (14 times since 02.09
in `.ninja_log`). There were no rebuilds before the failures, but while a process holds `.so`,
a rebuild from another tree is a risk.

A side defect found meanwhile: the TP1 process after the TP0 failure got stuck in the RCCL broadcast,
the torch watchdog after 10 min wrote `terminate called`, but the process did not exit (Rl, 16 GB
on card 1); removed with SIGKILL with permission from a human, the driver survived.

## int4 attention did not compile on models with a sliding window (01.10.2026, fixed in `moe-rdna2`)

`int4_per_token_head.py`: the window mask `tl.where(sw_mask[:, None], V_s0, 0.0)` upcast int8 V
to fp32, and the `tl.dot` of the int8 P·V product failed at compilation - `Both operands must be same dtype. Got
int8 and fp32`; the engine died on the first request of Gemma 4 with `KV=int4_per_token_head`. Fixed
with `tl.zeros_like` (fork `moe-rdna2` 34a76c57ec), test `test_int4_unified_attention_sliding_window`.
⚠️ In the `src/vllm` tree (27B, production) the line is old: for Qwen without a sliding window the branch does not apply, but
before any model with a window - port it over.

## vLLM itself sends SIGKILL at every stop (29.09.2026, fixed the same day)

`--shutdown-timeout` defaults to 0: the API server sends EngineCore SIGTERM and immediately
`kill_process_tree` (SIGKILL to all descendants, including the worker processes on the cards) -
`vllm/v1/utils.py`, "force killing remaining processes". The line is present in every
log of the production service (`logs/service.rot-0923-*.log`, `service-0918-*.log`: 2 each).
So the rule "do not kill vLLM via SIGKILL" is circumvented by the standard shutdown. The remedy -
`--shutdown-timeout 60` at launch (verified on 9B: shutdown without forcing).
**Fixed 29.09:** `configs/run-vllm-qwen.sh` - `--shutdown-timeout 30`; in the fork
`VLLM_ROCM_NO_SIGKILL=1` (default) - both process managers in `v1/utils.py` and
`multiproc_executor` do not finish off the processes but write the live ones to the log (96d025cd38).


* **PPL with a large prefill portion may cause OOM on TP=2** (27.09).
  `_get_prompt_logprobs_dict` collects logits via all-gather: an allocation request
  of 1.89 GiB with 768 MiB of free memory. For the auxiliary paired
  check, separate servers with BATCHTOK=LONGPREFILL=128 were used,
  identically for both kernels; the checks passed. The speed-measurement conditions
  stayed 8192/2048. The allocation code was not patched, the defect is open.
  Evidence - `2026-09-27-decode-continuation.md`.


* **At exactly 4 streams PP=3 binds only two of three micro-batches**
  (25.09.2026, from the code). The cap `ceil(decoding / pp_size)` also counts requests in
  flight, so 4 requests are split 2 + 2, and the third engine-queue slot stays
  empty (`scheduler.py:538-566`). The total decode of 4 streams (22.8)
  is therefore almost equal to 2 streams (21.1). The fix - a cap from ready
  requests and free slots (2 + 1 + 1), estimate ≈32 tokens/s. **Fixed in
  code, 25.09** (fork `1e256c78ab`, tests `test_pp_microbatch_cap.py`);
  end-to-end check on the server - stage 5.1 of the plan
  `work/plans/plan-decode-scaling-2026-09-25.md`.
  Analysis - `2026-09-25-decode-scaling-analysis.md`, section 1.
  **Server, 26.09 (stages 5.1, 5.1b): the cap did not shift the ceiling** - 3 and 4 streams
  give ≈22 (the earlier attention launch) and ≈25 tokens/s (the new one), that is, ×2.1-2.2
  of one stream. The micro-batch schedule is not the limit; the suspicion is unequal
  stages, to be checked by the profile of stage 5.2.
  **Clarification 27.09:** E5.3 - 26.383 on four, 33.042 on six,
  exact token_ids_v2; the target ≥30 on four remains open. The HIP
  correlation profile broke down the GPU graph N=2 (29.985/27.694/32.047 ms), but
  the CPU model has an error of up to 5.94%. Do not call hipGraphLaunch synchronous:
  it returns before the GPU graph finishes. Evidence -
  `2026-09-27-pp-step-cost.md`, `2026-09-27-pp-capacity.md`.
* **An SDMA copy failure on the third card in the middle of prefill PP=3**
  (26.09.2026, one case). At 17:03:30 on 4 × 125 000 under the profiler
  (even before its launch) stage 2 (card2, `0b:00.0`, RX 6800 behind a
  chipset port) failed with `[gfxhub] page fault … Faulty UTCL2 client ID: SDMA0`,
  `GCVM_L2_PROTECTION_FAULT_STATUS:0x00801A31`, `PERMISSION_FAULTS: 0x3`
  at a user-space address (`0x73274be00000`); then gloo of stage 1
  "Connection closed by peer" and `EngineDeadError`. The kernel held
  `kfd_process_wq_release` >10 ms eight times - the same queue that brought down
  the system on 19.08; this time it passed, `gpu-health.sh` gave 0. The same
  signature is described in ROCm/amdgpu#204 (RDNA3, Linux kernels 6.17-6.18): it
  is linked to pinned host memory, ComfyUI with
  `--disable-pinned-memory` has no failure. In ~6 hours of PP=3 servers on 26.09 this is
  the first case; there are no others in the kernel log since 20.09. The hypothesis is not
  verified: host->card copies from a pinned vLLM buffer freed before
  the end of the DMA. If it recurs - a run with pinned memory disabled
  under the same load; there is no variable for this in the fork, the switch
  must go into `is_pin_memory_available` (`platforms/rocm.py:565`).
  Log - `logs/pp3-server-2026-09-26.log`, lines ~76670-76950.
  A related defect of the test machine: the profile watchdog in `pp3-sweep.sh` polled for 26 min
  the metrics of a dead server - fixed (exit after 60 s of silence).
* **Decode attention with int4-KV reads the cache at ~12% of bandwidth** (25.09.2026,
  microbenchmark): 2.08 ms per layer at 125 000 tokens on the PP stage (61 GB/s),
  1.21 ms per rank at TP=2 (53 GB/s). At 4 streams this is two thirds of the TP step.
  Tile and segment count do not fix this (≤7% and ≤10%). Same place,
  section 2.
  **Clarification 27.09:** the Triton tuning sped up the kernel by about
  1.5 times, HIP with a reduction gives 0.531/0.319 ms and passes 66/66
  numerical checks. End-to-end TP2 +21.533/+52.054% on 1/4 streams;
  the first threshold of +25% not met, Triton kept as the default. Generations
  are coherent but different; the PPL control measures prefill. The speed defect
  improved, full acceptance of the new default kernel has not passed.
  `2026-09-27-decode-continuation.md`.
* **A mixed decode batch, a multiple of three, ran twice as slowly**
  (25.09.2026, microbenchmark; **fixed in the working tree of the fork**).
  The grid of the 3D path `_attn_packed` was `(q-blocks, heads, segments)`:
  the workgroups of one sequence were spaced by `2n`, and at `n`,
  a multiple of 3, a long sequence was presumably routed to one of three
  RX 6800 shader engines (hypothesis, not confirmed by counters).
  The batch 125 000 + 17 + 17 took 4.17 ms against 2.02 ms for one
  sequence (24/4); on 12/2 - 1.68 against 1.13, on six - 1.80.
  The grid was reordered to `(segments, heads, q-blocks)`: 2.02 and 1.13 ms,
  the output is bitwise identical to that of the old grid (24/4 and 12/2, lengths
  17/3039/3040/3041/125 000). The int8/fp16 path
  (`triton_unified_attention.py`) has the same grid and is unchanged - in production
  it does not run. Notes - `work/reports/e2-attention-decode-notes.md`.

* speeding up IQ3_S did not succeed: THREE kernels were written (MMQ in the style of llama.cpp,
  W3A8 with group 32, W3A8 per superblock) - all numerically correct, none
  faster than the current path "unpack with a kernel + `torch.mm`". The limit is not in
  unpacking (it is 1.1% of layer time), but in the group size: IQ3_S has a scale for
  every 32 weights versus 128 in AWQ. All three remained behind switches
  (`VLLM_GGUF_MMQ_IQ3S`, disabled by default); the branch was merged into the plugin's `main`
  on 08.09.2026, NOT pushed to `origin`. ✅ **Closed 22.09.2026:** the branches
  of the plugin were pushed to its own private repository (there it is now
  `origin`; upstream - `upstream`)
* the only win found on this path - writing the unpacked weight at once as
  `[K, N]` (`VLLM_GGUF_KN_MIN`, default 8192): on `ffn_down` at M=8192 it gives
  +24%, below 8192 it loses, so the threshold is so high
* pipeline parallelism (PP=2) produced garbage and hangs - and this is the most natural
  mode for a machine without P2P (`send`/`recv` here are flawless, collectives are not).
  ⚠️ **THE CAUSE WAS FOUND AND BYPASSED, 20.09.2026.** To blame is the asynchronous
  scheduling path under PP, and nothing else. With the flag `--no-async-scheduling`
  PP=2 on 9B works correctly: HTTP 200 in 7.47 s, the text of the reply
  matches CHARACTER FOR CHARACTER the control run on one card (323
  characters, greedy selection). Without the flag - a hang on the first request,
  twice in a row, identically: `shm_broadcast.py:801 No available shared memory
  broadcast block found in 60 seconds`, `Running: 1 reqs`, generation stalls.

  Location: `gpu_model_runner.py`, `_pp_receive_prev_sampled_token_ids_to_input_batch`
  (lines 5088-5100). The buffer `recv = torch.empty(...)` is uninitialized
  (5093); `torch.distributed.broadcast` runs only under the condition at 5096;
  while the assignment `prev_sampled_token_ids = recv` stands OUTSIDE the condition (5100).
  The predicate `_is_all_reqs_chunked_prefill` (4385-4392) each rank computes from
  its OWN local `discard_request_mask`, so the ranks can diverge.
  Hence two symptoms of one defect: the condition is true on the receiver -
  uninitialized memory becomes the "previous token" (garbage 19.08);
  the ranks diverged - one entered the collective, the other did not, both wait
  (hang 20.09).

  Asynchronous scheduling turns itself on: in `config/vllm.py` the last
  `else` branch sets `async_scheduling = True`, including when there is no speculation.
  Therefore the defect hit every time, and nobody set this flag deliberately.

  ⚠️ A previously known trace - the skip of `_update_states_after_model_execute`
  via an early exit at 4794 - REFUTED as the cause: the function at
  1655-1656 exits immediately if there is no speculation or the model is not hybrid,
  that is, without MTP it is dead under any PP.

  ⚠️ **THIS IS NOT OUR DEFECT, established 20.09.2026.** Combining PP with
  asynchronous scheduling in vLLM for the V1 engine is simply not proven, and this is
  written in vLLM itself: `config/vllm.py:556`,
  `# V1 Model Runner does not fully support async scheduling with PP.`
  The decode-pace throttle `next_decode_eligible_step`, which holds
  `pp_size` steps between neighboring decodes of the same request "so as not to
  diverge from the token-broadcast slot ring", is set only in
  `v1/core/sched/async_scheduler.py:49` under the V2 engine; in
  `v1/request.py:175` it is initialized to zero. Our
  `Qwen3NextForCausalLM` and `Qwen3_5ForCausalLM` are not in the list
  `DEFAULT_V2_MODEL_RUNNER_ARCHITECTURES` (`config/vllm.py:69-78`), so
  for them the throttle is dead under default settings (but enabling it IS
  POSSIBLE - see below, and it does not help).

  Consequence: editing `gpu_model_runner.py` is pointless. The defect lives one level higher -
  in the scheduler, which admits more steps into the pipeline than it
  can process. An attempt to fix the symmetry of the collectives was made
  (an unconditional broadcast, `torch.zeros` instead of `torch.empty`, mirrored
  call conditions) - the hang REMAINED, which confirms this very cause.
  The change is kept as a safeguard: if the path ever revives, the buffer degrades to
  token 0, and not to the contents of freed memory.

  **Therefore `--no-async-scheduling` is not a workaround, but the only correct
  configuration for PP on these models.**

  ⚠️ **The cost was measured 21.09.2026:** the flag costs prefill nothing
  (TP=2 on one stream, 689.2 against 694.0 tokens/s - half a percent, noise),
  for decode it costs 21.7% (42.20 against 53.92). This is less than the loss from
  the pipeline itself: PP=2 with the same flag gives 19.32, that is, another
  factor of 0.46. Details - `2026-09-21-pipeline-parallel-speed.md`.

  ⚠️ **The path `VLLM_USE_V2_MODEL_RUNNER=1` was checked 21.09.2026 - it does not
  save.** `config/vllm.py:615-618` checks this variable FIRST and
  returns its value at once, bypassing both the list of architectures and the screening
  of hybrid models at 686-689, so the throttle can be enabled. Measured:
  PP=2 + `VLLM_USE_V2_MODEL_RUNNER=1` WITHOUT `--no-async-scheduling`.
  The server started, V2 indeed was enabled (`gpu_worker.py:396`, `Using V2
  Model Runner`), and the very first request killed the engine with the signature of 19.08:
  `TimeoutError: RPC call to sample_tokens timed out`, then
  `EngineDeadError`. The throttle alone is insufficient; probably accompanying
  upstream changes are missing - the fork stalled at commit 18.08, while the merge that made V2
  the default for all models on ROCm, dated 27.08. Log:
  `work/dani/zhurnaly/tekst-pp2-v2-async.log`.
* ⚠️ **UPDATED 22.09.2026: it starts after the fixes, but SPOILS THE OUTPUT.**
  Three layers of the defect are removed (`SupportsPP` on `Qwen3_5MTP`; branching
  of `forward` by input instead of rank; the `has_drafter` field for five places
  that accessed the draft on all ranks). The server comes up and
  responds, but the text comes out with doubled tokens ("the the",
  "request request") and cuts off three times sooner than the control,
  draft acceptance 0.0%. The weight of the draft embeddings was checked - it
  loads correctly (norm 58.4688 against the reference 58.4260).
  The cause is a divergence in the accounting of accepted tokens between stages, the same
  defect as in the upstream issue #57755. **The launch is blocked in
  `config/vllm.py` with a clear explanation; the switch `VLLM_ALLOW_PP_SPEC=1`
  only for further work.** Details -
  `2026-09-21-pp-microbatch-fix.md`.

  History (as it was before the fixes): MTP together with the pipeline did not launch
  at all, established 21.09.2026:
  `NotImplementedError: Pipeline parallelism is not supported for this
  model. Supported models implement the SupportsPP interface.` It fails in
  `config/model.py:1387` for the DRAFT model when building the
  speculation configuration - the server does not come up. `Qwen3_5MTP`
  (`model_executor/models/qwen3_5_mtp.py:211`) inherits
  `LocalArgmaxMixin, nn.Module, SupportsMultiModal` without `SupportsPP`; of
  the nineteen draft heads in the fork, four declare the interface.
  Adding the ancestor is not enough and is unverified: `self.layers` is built
  unconditionally on every rank (neither `get_pp_indices` nor `make_layers` is in
  the file), so with two stages the single head layer would be computed
  twice - silently, without a crash.
* MTP hangs workers on a request abort (see the rule above). ⚠️ Since 03.09 this is already NOT
  a reason to keep speculation disabled: it was in production (03.09-05.09; from
  05.09 production without MTP, `SPEC_N=0`, mode "agent-4"), and the risk was recognized
  acceptable. The defect remains unfixed.
  ⚠️ **The trace via `EagleModelTypes` proved false, 04.09.** The condition in
  `gpu_model_runner.py:2171` skips synchronization only with asynchronous
  scheduling AND `mamba_cache_mode != "align"`, while Qwen3.5 supports ONLY
  `align` (`qwen3_5.py:325`) and switches to it itself when the prefix cache is on
  (`models/config.py:602`). That is, this path cannot be turned off by a setting.
  ✅ **Instead the main point was established: the path exists ONLY under speculation.**
  `num_accepted_tokens_event` is created under the condition `if self.num_spec_tokens`
  (`gpu_model_runner.py:970-973`), so without MTP the event is `None`, and the hang
  is structurally impossible. Therefore the modes without speculation (several streams, video)
  do not have this defect, and there is no need to add a separate fix for them
* garbage with MTP with 4 drafts - a CUDA graphs error (under `EAGER=1` the output
  is correct); of little practical weight, since n=4 is already slower than n=2
* periodic `hipErrorIllegalAddress` at start-up (~50%)
* KV offload to RAM (`OffloadingConnector`) not verified.
  ✅ **Closed 22.09.2026 by a note:** measured three times
  (`docs/measurements/offload-kv.md`, `2026-09-05-offload-connector-vram-cost.md`)
  and since 05.09 it runs in production (`OFFLOAD_GB=32`). The open defect is
  `MAXSEQ=4` + offload - `offload-kv.md`
* **Hypothesis (12.09.2026, not confirmed): the TP crash via `host_all_reduce`
  could have caused `OffloadingConnector`.** At 13:27:19 both ranks fell -
  `host_all_reduce: kernel gave up waiting on the neighbor (timeout 20 s)` ->
  `EngineDeadError` -> systemd restarted the service, `/metrics` reset to zero.
  At that very moment `dmesg`: `workqueue: svm_range_deferred_list_work
  [amdgpu] hogged CPU for >10000us` - the driver's SVM/HMM subsystem, which
  uses KV offload to RAM (32 GiB). Only a coincidence in time: one rank could
  have got stuck on an offload operation longer than the timeout, and the other judged "the neighbor
  died". Context/the local client has nothing to do with it - `/context` showed 47%, correctly.
  Details - `publish/docs/vllm-gfx1030.md`, "Not done"
* comparison of the quality of KV quantizations - the test machine is ready, the run is not finished
* the rest of the gap in decode - the wrapper of the GDN layers: ~1650 small kernels per step
* restore the clock to 1900 MHz after replacing the thermal paste (+13%)
* `lactd` - a dormant mine: active and `enabled`, has its own config with
  `voltage_offset` −25/−30, `max_core_clock: 2000` (versus `SCLK_MAX=1600`) and
  `max_memory_clock: 1025` - while MCLK above 1000 cuts generation by 26%. Currently it does not
  harm BY CHANCE: in `/etc/lact/config.yaml` the cards are recorded at addresses
  `03/08/0f:00.0`, while in fact they are at `04:00.0` and `07:00.0`, so the daemon writes
  "could not find GPU" and applies nothing. If the addresses match - it
  will start every 5 s (`apply_settings_timer`) overriding `gpu-tune`
* one genuine machine check failure (`mce: [Hardware Error]`) on 17.08 at 15:11 -
  the only one in the whole log since 03.06; in the hangs of 21.08 the MCA banks are clean.
  There is nothing to decode it with: neither `mcelog` nor `rasdaemon` is installed

Details with causes and measurements - `publish/docs/vllm-gfx1030.md`.

## Findings of the review of 22.09.2026, not fixed by it

A full review of code and documentation on 22-23.09 (`work/plans/plan-audit-2026-09-22.md`,
reports - `work/reports/audit-2026-09-22/`). Recorded here is what the review found,
but deliberately did not fix: a GPU, a human decision or separate work is needed.
The mark in parentheses is the number in the report.

**Kernels and engine** (`a-kernels.md`, `b-runtime.md`):

* **Token-wise splitting of W4A16 degenerates at K > 16384** (A4).
  `rdna_hybrid_w4a16.py:546-564`: the chunk `min(5, 32768 // K)` on `down_proj`
  of 27B without tensor split (TP=1, each stage PP=2) equals 1, and the limit
  `VLLM_ROCM_W4A16_SPLIT_MAX=64` remains the same. A batch of M tokens goes
  in M launches, each reads the whole weight of the layer (~44.6 MB). Production TP=2 is not
  affected; **could have entered the PP measurements of 20-21.09.** Check - microbenchmark
  `rdna_hybrid_w4a16_apply` at K=17408, N=5120, M=4…64 with SPLIT_MAX=64 against 0.
  The fix - limit the number of launches to `ceil(M / chunk_m)`, not to the number of tokens.
* **The gfx10 test is a copy of the upstream one and does not check the fork's code paths** (A6).
  `tests/kernels/quantization/test_rdna_w4a16_gfx10.py` differs from
  the upstream one only in `skipif` conditions. Splitting, unpacking with `torch.mm`,
  W4A8 (both tiles), W4A4 and nibble shift are not covered by tests; the cases
  `M=6_prefill`, `M=64_prefill` already do not go to Triton, as stated in
  the docstring. The defect in W4A8 at the tail of N, not a multiple of 128, will pass all tests.
  To be written by the tester from the specification.
* **Incompatible combinations of experimental flags are not cut off at
  start-up** (B-7): `LMHEAD_INT8=1` (production) + `HEADDT=float32` reads the freed
  storage `lm_head.weight`; `VLLM_ROCM_REPLICATE_VOCAB=2` with
  `tie_word_embeddings` silently yields logits of only half of the vocabulary;
  `VLLM_ROCM_FP32_RESIDUAL=1` under PP passes fp32 across the stage boundary into a buffer
  of the model's dtype. All are disabled by default. The fix - one check at start-up.

**Service and test machines** (`c-ops.md`):

* **The `min_p` floor does not work in the service** (review item 1). The unit sets `MINPFLOOR=0.05`
  "for requests bypassing the router", but the translation into `VLLM_ROCM_MIN_P_FLOOR`
  is done only by `run-int4-mtp.sh:547` in the branch of launch from a terminal; the chain
  of the service (`vllm-service.sh` -> `vllm-start-retry.sh` -> `run-vllm-qwen.sh`)
  does not do it. Direct clients on 8100 generate without the floor. ⚠️ Not
  fixed deliberately: adding the translation to `run-vllm-qwen.sh` means
  enabling the floor on all of the human's test machines, and with MTP `min_p` is forbidden
  (`mtp-notes.md`). The decision - together with R22. Check after start-up:
  `tr '\0' '\n' < /proc/<pid>/environ | grep MIN_P`.
  ✅ **Closed 23.09:** the translation was added to `run-vllm-qwen.sh` with default 0 -
  the test machines do not set MINPFLOOR, so they are not changed; under speculation the floor
  does not act by itself (`sampling_params.py`), so with MTP there is no conflict. The live
  environment - see `work/plans/plan-decisions-2026-09-23.md`.
* **Default values of the modes diverge from the production unit** (review item 2).
  `mode-threads.sh` sets `UTIL=0.95` and does not pass `MM`, `OFFLOAD_GB`, so
  it disables vision and KV offload; `mode-agent4.sh` by default is also 0.95. The production
  mode - `mode-agent4.sh` with `UTIL=0.97` (project notes fixed 22.09), but
  the default values themselves were not changed: these are the modes that the human is now
  switches between experiments.
  ✅ **Partially closed 23.09:** `mode-agent4.sh` sets 0.97 by default.
  `mode-threads.sh` is left as is - project notes explicitly warn that it
  disables vision and offload.
* **The queue snapshot does not protect against editing scripts that are running** (V12).
  `tests/tools/cherha.sh` captures only the command line; `kv-stage.sh`,
  `vllm-start-retry.sh`, `run-vllm-qwen.sh` run from live files, and
  `vllm-service.sh`: bash reads it on the fly for the whole life of the service via a symlink into
  the working directory. An in-place edit shifts bytes - this is how nine measurements failed
  on 15.09. The workaround for now is only atomic replacement of files (a rule of the audit plan).
  The fix - copy the stage script into the run directory; give the service a separately
  installed copy.
* **`publish/scripts/` lag behind `configs/`** (V17; work R21). There
  `"block_size":784` for KV offload (with it the engine crashed at start-up),
  default KV int8, no `mode-agent4.sh`, `up.sh`, `qwen-agent.sh`.
  Synchronize before publication or generate
  by copying with a check.
* **Minor** (D4-D7, D11):
  - `kv-stage.sh:24` - `systemctl reset-failed` without sudo always
    fails, `|| true` swallows it;
  - `mode-*.sh` pass `VLLM_ROCM_INT4_W4A8`, `…_INT4_PV_INT8`,
    `…_INT4_EDGE_MASK`, `…_INT8_PV_INT8`, `…_QK_INT8`, which the unit template does not
    write - now they coincide with the defaults, but an override will silently have no effect;
  - `run-int4-mtp.sh:348` - default `EMBEDUVA=0` against the production 1: a direct
    `--install` without a mode will silently disable UVA;
  - `pcie-probe.py:97-108` - the limit via SIGALRM will not fire on a hang in
    a native HIP call; an external `timeout` is needed;
  - `openwebui/shvydkist.py` without `usage` counts stream fragments as tokens -
    the same trap as in `bench.py`; an interface metric, not a measurement.
  - ✅ Closed 22.09 (O1, commit b1b2e67): `up.sh:33` with the dead
    `systemctl --user` (D4) - the line disappeared together with the fallback launch;
    `gpu-health.sh` hid the cause of the failed probe (D9) - now it prints
    the last lines of stderr.

## The unit template executed comment text (fixed 23.09.2026)

`configs/run-int4-mtp.sh --install` writes the unit through an unquoted heredoc, so
backticks in the comments inside it were EXECUTED by bash. On 23.09 when
installing the production unit, this is how the names `mode-threads.sh`,
`mode-mtp.sh`, `--install` and `thinking_budget_state.py:_daty_pilhu`
("command not found", the comment in the unit came out mangled). Nothing
was launched only because none of these names exists in PATH. Fixed:
the backticks were replaced with empty quotes, a warning was left in the block; the check -
in the heredoc there are neither backticks nor command substitution.

## The third card behind a chipset port: RCCL launches no collective on it (23.09.2026, bypassed in the fork)

The card `0b:00.0` on a riser in the chipset port `00:1c.1` (PCIe 2.0 x1). The port does not
have PCIe atomic operations (`lspci -vv`: `AtomicOpsCap: 32bit- 64bit-`;
on the CPU's root ports `32bit+ 64bit+`), the driver writes
`amdgpu 0000:0b:00.0: PCIE atomic ops is not supported`.

Symptom: vLLM PP=3 fails at start-up in `PyNcclCommunicator` (warm-up
all-reduce of the PP group): `NCCL error: unhandled cuda error`. Minimal
reproducer (`torch.distributed` all-reduce, without vLLM): a pair of cards `0,1`
works; any pair with card `2` - `[FATAL ERROR]: HIP failure: 'the
operation cannot be performed in the present state'` at the first kernel launch,
after full communicator initialization. The transport does not matter (SHM direct,
SHM via copying, sockets - the same). One card works by itself (RCCL with
a single participant does not launch kernels); ordinary torch kernels, pinned memory and
atomic operations in the card's memory work on it.

Cause (upstream: ROCm/ROCm#6074, #6520, rocm-systems PR #11277): RCCL kernels
2.27-2.30 declare a hidden hostcall buffer, and ROCr refuses to launch
such a kernel on a card without PCIe atomic operations (`hipErrorIllegalState`).
The machine has only RCCL 2.27.7 (torch and ROCm 7.2.4); environment variables
do not get around this.

Ways out: a card on a CPU root port (atomic operations are present); or transfer
between PP stages via RAM and gloo instead of RCCL - in `parallel_state.py`
CPU-memory tensors already go through `cpu_group`.

**Workaround in the fork (23.09.2026): `VLLM_PP_HOST_TRANSFER=1`.** The PP group
is built without the card's communicator, stage tensors go through RAM and gloo
(`GroupCoordinator.tensors_via_host`). PP=3 on three cards with it works -
measurements in `docs/measurements/2026-09-23-pp3-three-cards.md`, check -
`tests/tools/repro/pp-host-transfer.py` (both receive branches and the refusal).
Limits: only `--no-async-scheduling`, the V1 executor, without Ray - otherwise
initialization fails with `ValueError`, because those paths send through RCCL bypassing
the flag. The copies are synchronous: the stage exchange is on the CPU.

**PP=3 at `UTIL=0.97` fails on four simultaneous prefills.** Stage 3
(`0b`) got `torch.OutOfMemoryError` in `w4a8_apply` (474 MiB, free 0,
2.97 GiB reserved by PyTorch but fragmented). The card's memory grows with
the number of streams above the profiled peak: the peak on `0b` 16.20 GB at one
stream, 16.77 at two, 17.14 (the whole card) at four. Profiling measures
one batch, while the pipeline keeps several in flight. The working value for four
streams - `UTIL=0.93` (284 blocks instead of 323).

⚠️ Incidentally: on an initialization failure the vLLM executor itself sends the worker processes
SIGKILL (`multiproc_executor.py`: "sending SIGKILL count=2"). This time - before
the weights were loaded, the driver remained healthy (`gpu-health.sh` -> 0), but
the rule "do not kill vLLM via SIGKILL" this path bypasses.

*(Section removed: the author's local client setup, not related to the engine.)*

## The 9B AWQ build did not contain the MTP head (fixed 19.09.2026)

`~/models/Qwen3.5-9B-AWQ/` had only `model.safetensors`: the pipeline
of quantization discarded the `mtp.*` weights, although `config.json` declares
`mtp_num_hidden_layers = 1`. Because of this, speculative decoding on 9B was
impossible, and all MTP measurements were made only on 27B, which had
`model-mtp.safetensors` from the start.

**Fixed:** 15 `mtp.*` tensors extracted from `Qwen/Qwen3.5-9B`
by HTTP range requests - `tools/fetch-mtp-head.py`. The safetensors format
keeps the offsets of each tensor in the header, so instead of 19.3 GB of the repository
464 MiB were downloaded. The tensors lay in three of the four shards.

**Checked before installation:**
- all 15 names and shapes match the contents of `model-mtp.safetensors` in 27B;
- data sizes match the shapes, all values are finite, norms around
  one, linear weights are centered on zero;
- **origin of the weights**: the `lm_head.weight` of the local AWQ matches byte for byte
  `Qwen/Qwen3.5-9B` (the same md5 on the first megabyte), that is, the head
  was taken from exactly the model that was quantized. Without this check
  a mismatched head would give zero draft hits and a slowdown
  instead of a speed-up - silently.

**The head alone did not start - one more fix of `config.json` is needed.**
The very first launch with `SPEC_N=2` failed:

```
ValueError: There is no module or parameter named 'fc.weight' in
Qwen3_5MultiTokenPredictor. The available parameters belonging to fc
(ColumnParallelLinear) are: {'fc.weight_packed', 'fc.weight_zero_point',
'fc.weight_shape', 'fc.weight_scale'}
```

Cause: `quantization_config.config_groups.group_0.targets` in 9B is
`["Linear"]`, that is, **all** linear layers, while `ignore` contained only
`lm_head`. The compressed-tensors loader therefore created a quantized
`mtp.fc`, whereas the extracted weights are in BF16 (in 27B they are also BF16 - from
the very beginning).

**Fixed:** eight modules were added to `ignore` - exactly those that stand in
`ignore` of the working 27B:

```
mtp.fc, mtp.layers.0.mlp.{down,gate,up}_proj,
mtp.layers.0.self_attn.{k,o,q,v}_proj
```

The copy before the edit - `config.json.do-mtp.bak`. Cost: the head weighs 464 MiB
instead of ≈130 MiB at 4 bits, but the weights are exact.

**One more fix - in the engine itself.** After the quantization fix
the server failed differently, during the profiling run:

```
RuntimeError: rotary_embedding, pos_encoding_kernels.hip:141,
query, key and positions must have the same batch_size and seq_len
```

The chain of causes:

1. `model_executor/models/config.py` removes `mrope_section` and
   `mrope_interleaved` from the text configuration of `Qwen3_5ForCausalLM` -
   the text model has one-dimensional positions. The removal affects only
   the **main** model.
2. `config/speculative.py:897` builds the draft configuration as a **separate**
   `ModelConfig` object from the same directory, and does so BEFORE
   the configuration check (`config/vllm.py:1044`). In it `mrope_section`
   remains.
3. `v1/spec_decode/llm_base_proposer.py:226` reads
   `draft_model_config.uses_mrope` - true - and `:433` passes
   `mrope_positions[:, :n]`, that is, the shape (3, n_tokens).
4. The attention layer of the MTP head at this point builds an ordinary `RotaryEmbedding`
   (`model_executor/models/qwen3_next.py:283`), and the HIP kernel rejects
   two-dimensional positions.

27B does not see this: for `Qwen3_5ForConditionalGeneration` the removal does not
run at all, so both configurations remain mrope-compatible.

**Fixed** in `model_executor/models/config.py`: the removal also goes
through the draft configuration, when there is one. Checked with a probe on 4000 tokens -
the server started, 174 blocks, decode 75.7 tokens/s.

Enabled the same way as on 27B: `SPEC_N=2`.


## Closing the decode plan of 27.09.2026

[Final report](2026-09-27-decode-scaling-results.md) does not close
the unmet speed targets: PP3 at 3/4 below 27/30, HIP TP2 on 1 gives
+21.533% instead of +25%, the full CPU model has an error of up to 5.94%. Default Triton.
Ts10 is also not reached; a parameter sweep on the actual qkv7168/gate_up17408
gave no gain, so there is no change to skinny. The growth of the time of the old qkv4096
should not be transferred to gated qkv7168. Full short PP measurements now exist:
[matrix](2026-09-27-pp-final-matrix.md). This closes the absence of data,
but not the scaling defects. The PPL-OOM and the previously observed SDMA failure
are also not closed merely because the subsequent runs passed.

## HIP int4 decode: at G = 1 part of the segments remains NaN (01.10.2026, open)

The acceptance test script `tests/tools/e3c-decode-head512-window-accept.py` (tester, from the specification):
`h256 G=1 kv=2 without window L=2049 qlen=1 blk=2048 seg=16` - `segm_output` not written for ≈2/3 of the pairs
(head, segment), all 256 dimensions NaN; `segm_max`/`segm_expsum` written; `rel_err=inf`. Reproduced on
L = 17, 33, 2049, 8192 and kv = 1, 2, 4. G = 2…8 pass. The previous test machines e3/e3b checked only G = 4 and 6.
The production 27B has G = 6 (the defect does not act), but `_hip_supports` declares G = 1…8. The fix - in progress
(branch `gemma-attn-512`).

## HIP int4 decode for Gemma 4 (branch gemma-attn-512, 81e2cb2335): illegal memory access on a live server (01.10.2026, open)

The microbenchmark test machines e3/e3b/e3c are green (138/138), but the Gemma 4 server with `VLLM_ROCM_INT4_DECODE_KERNEL=new` fails
on the first request (`hipErrorIllegalAddress`, `logs/gemma4-h512-hip1.server.log`); with `=triton` the same
tree works. Reviewer: the segment buffer the builder allocates for the model's maximum head (512), and
`reduce_segments` for head 256 indexes it by the 256-dimensional layout, while the HIP kernel writes by
the tensor's actual strides. The test machines allocated buffers exactly for the head and did not see the discrepancy. In progress.

## A new git worktree of the fork without compiled .so (01.10.2026, resolved for src/vllm-gemma-attn)

Without `vllm/_C.abi3.so` and the rest the server starts, and the first request gives illegal memory access.
`tests/tools/gemma4-tp2.sh` since 01.10 checks `_C.abi3.so` in `TREE`.

## The MoE RDNA2 kernel is nondeterministic: atomic accumulation in fp16 (01.10.2026, in progress)

`moe_q_gemm_rdna2.hip`: partial sums of split-K (`blockIdx.z`, chunks of 256 along K) and - on down GEMM with
`output_topk` - the contributions of 8 experts are summed in the fp16 output buffer by atomic CAS (`atomic_add_pk4_f16`).
The order is random, each addition rounds in fp16. Measured on Gemma 4 26B-A4B (TP=2, fp16-KV,
`tests/tools/topk-dump.py`, 24 232 positions; `logs/gemma-determinism-compare.txt`):

| comparison | KL | top-1 match |
|---|---:|---:|
| MoE RDNA2: the same request twice on the same server | 0.041 | 93.1% |
| MoE Triton: the same; and between two restarts | 0.000 | 100% (bitwise) |
| MoE RDNA2 against Triton | 0.044 | 93.2% |

Implications: (1) the paired perplexity "RDNA2 = Triton" (M1, 3.5) is true on average, but per token the kernel
deviates; (2) all KL values of the KV cache taken from MoE RDNA2 (0.144 / 0.306) have a floor of ≈ 0.04 from the MoE kernel;
(3) greedy comparisons on MoE RDNA2 diverge between repeats. This also concerns Qwen3.5-35B-A3B (the same kernel).
The fix - branch `moe-rdna2-det` (1b6372a2c2: fp32 partial sums and reduction in a fixed order,
switch `VLLM_ROCM_MOE_RDNA2_DETERMINISTIC`, default 1). End-to-end (09:24): a repeat on the same
server - KL 0, top-1 100%; perplexity against Triton +0.21% ± 0.33% (7 of 12).

**Clarification 09:40: the accuracy of the kernel did not suffer.** The distance RDNA2 -> Triton remained 0.042 after
the fix, and replacing the exact fp16 attention of Triton with FLEX_ATTENTION (with the same MoE Triton) gives the
same distance - KL 0.045, top-1 93.1%. Thus, ≈ 0.04 - **a chaotic floor** of the measure on raw text
Gemma: any numerically correct change of rounding gives that much. The nondeterminism of the old kernel was a defect
of reproducibility, not of accuracy; the conclusions "RDNA2 = Triton in quality" remain in force.

**Tester's test machine** `tests/tools/moe-rdna2-determinism.py` (from the specification: 20 repeats bitwise,
error against fp32 ≤ 1.25 × the Triton error; M = 1…2048, shapes qwen35 and gemma4, card 2):
`src/vllm-moe` (old kernel) - 0 of 8 on each shape (all repeats differ; max. absolute error 6.0e-2
against 2.5e-2 in Triton - in individual elements the old kernel is coarser than Triton); `src/vllm-moe-det`
b99f77d01f - 8 of 8 on both shapes. Report - `work/reports/2026-10-01-moe-rdna2-determinism.md`.

**Speed end-to-end, Gemma 4** (01.10 10:13-11:05, `tests/tools/queue-moe-det-speed.sh` + repeats,
tree `src/vllm-moe-det` b99f77d01f, CUDA graphs, KV fp16, the same server test machine; switch 0 - the old
atomic path, 1 - deterministic; decode - single-stream, tokens/s):

| run | 300×1 | 300×4 (per stream) | 23 thousand×1 decode | 23 thousand TTFT |
|---|---:|---:|---:|---:|
| det=0 (a) | 55.43 | 39.81 | 45.68 | 26.75 s |
| det=0 (c) | 55.16 | 37.42 | 45.61 | 26.74 s |
| det=1 (r) | 55.44 | 40.07 | 46.05 | 26.81 s |
| det=1 (c) | 55.48 | 39.19 | 46.02 | 26.84 s |

The difference is within the spread of repeats; on Gemma determinism costs nothing. The branch was merged into `moe-rdna2`
(b99f77d01f, pushed). The first start-up of det=1 (d1a) failed on the FIRST request with illegal memory access; the repeat
passed - see the next entry.

**Speed end-to-end, Qwen3.5-35B-A3B** (01.10 10:55-11:22, `tests/tools/queue-moe-det-35b.sh`, `src/vllm-moe`
b99f77d01f, measurement tool M3 `kv-concurrency.py`, aggregate decode in the shared window, tokens/s):

| run | 300×1 | 300×4 | 32k×1 decode | 32k prefill |
|---|---:|---:|---:|---:|
| det=0 a | 53.99 | 178.0 | 35.5 | 1526 |
| det=1 a | 53.74 | 176.5 | 37.8 | 1110 |
| det=0 b | 53.65 | 176.6 | 52.2 | 1642 |
| det=1 b | 53.29 | 175.6 | 52.3 | 1638 |

Decode 300: difference −0.5…−0.9% (within the spread of repeats 0.6%). Pair "a" at 32k is noisy (decode 35-38 against
52 in pair "b", prefill det=1 1110) - the first pass of the queue; pair "b" is equal. The microbenchmark "−14-17% of prefill
Qwen" (eager) end-to-end with graphs was not confirmed. ⚠️ After d1b EngineCore hung in the standard shutdown
(futex, SIGTERM/SIGINT have no effect, the workers exited) - awaits the human's decision.

## Random illegal memory access on the first request, rank TP0 / card 04:00.0 (01.10.2026, open)

Five cases in a day on different trees and kernels: h512-tr1 (tree without `.so`), h512-hip1 and h5b-hip
(HIP attention, graphs), kl-fp16a (`src/vllm-moe`, fp16-KV, old MoE - a repeat of the same configuration passed),
mds-d1a (deterministic MoE - the repeat passed). Each time rank TP0 falls (card 0, the screen is connected to it), rank
TP1 remains and needs `kill-stuck-rank.sh`. For HIP attention with graphs the failure is reproducible (2 of 2), in eager -
no; for the rest - random. Probably the same open defect as the page fault 0x0 on 04:00.0 in 27B (stage 5 of the plan).

**Isolation of the cause 01.10 13:00-13:48** (`tests/tools/queue-hip512-graph-diag.sh`, `src/vllm-gemma-attn` 7a4b1f450e,
int4-KV, CUDA graphs, MoE Triton, steps probe + pdc): triton ×2, new ×2, new + `AMD_SERIALIZE_KERNEL=3`,
new + `QLEN_MAX=0` - **6 of 6 passed, illegal memory access 0**. The morning "HIP + graphs fails 2 of 2" was not reproduced by the same
code; moreover, the programmer showed from the h5b-hip log that the failure happened at PREFILL
(47 tokens, `max_seqlen_q` > `QLEN_MAX`=1), where the HIP decode kernel is not called. Conclusion: the morning failures
of the HIP branch are manifestations of this random defect, not of the head-512 kernel. Offline check by the programmer (capture
of `unified_attention` in CUDAGraph with placeholders `seq_len=0`, sizes 1/4, lengths 47…30000) - the graph and eager
match bitwise.
Further on 01.10: hg3-tr1 (Triton, failure on the first request), ct-tr and c2-tr2 (Triton), hg4-tr1 first launch
(Triton, page fault 0x0 from rank TP0 already at START, 17:58; the engine did not come up in 600 s, both ranks became orphaned and
spun in state R; cleared with `kill-stuck-rank.sh` 20:12/20:26 - TP0 already with the human's permission despite its own page fault,
without consequences, gpu-health 0). In total ≈ 9 cases in a day, all on card 04:00.0, on both attention kernels.

**Asynchronous scheduling is not to blame** (01.10 23:07 - 02.10 00:47, `tests/tools/queue-async-fault.sh`, alternating
control (async enabled by default - `vllm/config/vllm.py:1197`) and `--no-async-scheduling` (in the server configuration
`async_scheduling: False`); Triton, int4-KV, graphs, probe only): valid start-ups 17 - control 2 page faults of 9
(a4 on the first request, b3 at START, 2 min after launch), without asynchronous 1 of 8 (a3, on the first request). The remaining
22 queue lines are invalid: after b3 the ranks remained on the cards (the test machine was cut off by the queue limit 1500 s before it wrote
STOP-FAIL), and the next test machines came out with `VLLM-OFF-FAIL`, and the queue counted them as "ok" - a defect of the instrument, fixed in
`tests/tools/queue-fault-serial.sh` ("ok" only on a successful probe, cleanup by KFD state after each start-up).
So the failure occurs both at start-up (profiling run / graph capture) and on the first request - it is not a defect of the request.

**Serialization of kernels removes the failure** (02.10 03:41-05:06, `tests/tools/queue-fault-serial.sh`, `AMD_SERIALIZE_KERNEL=3`,
the rest as above): **0 page faults in 20 start-ups** against 3 of 17 without it the same night (probability 0/20 at ≈15% - ≈4%).
Thus the failure depends on timing relations between kernels/streams (a race), not on the kernel or card as such.
Code reconnaissance (built-in researcher, 02.10): the kernels of the fork have no own threads; candidates - (1) the native broadcast
RCCL of the selected tokens (`gpu_model_runner.py:3855-3935`, the first call - on the first request, lazy creation
of the third communicator; the code documents an RCCL defect of this pair with the same signature 0x0/TCP/04:00.0),
(2) unprotected `non_blocking` copies from pinned memory in `_dummy_run` (`prepare_inputs_event is None` without async;
`gpu_model_runner.py:4119-4122, 6397-6399`) - for start-up failures, (3) the own host all-reduce
(`VLLM_ROCM_HOST_ALL_REDUCE=1` takes effect despite `--disable-custom-all-reduce`). Check (1) -
`tests/tools/queue-fault-ab.sh`, `VLLM_ROCM_TP_SYNC_VIA_ALLREDUCE=0/1`.

**Summary of the night experiments 01-02.10** (Gemma 4, `src/vllm-gemma-attn` 7a4b1f450e, Triton, int4-KV, graphs, GPUS=0,1,
probe only). Phase: "start" - after `torch.compile took`, at the first `_dummy_run` of the profiling run, before the first
request; "first request" - at the step where the selected tokens are broadcast for the first time.

| experiment | token broadcast | start-ups | failure at start | failure on the first request |
|---|---|---:|---:|---:|
| `queue-async-fault.sh` (async and without) | native RCCL | 17 | 1 | 2 |
| `queue-fault-serial.sh`, `AMD_SERIALIZE_KERNEL=3` | native RCCL | 20 | 0 | 0 |
| `queue-fault-ab.sh` s1-s6, arm A | native RCCL | 36 | 0 | 3 |
| `queue-fault-ab.sh` s1-s6, arm B (`VLLM_ROCM_TP_SYNC_VIA_ALLREDUCE=1`) | bypass via all_reduce | 36 | 4 | 0 (of 32 that reached the request) |

Conclusions (with a degree of certainty):
* **Failures at start-up do not depend on the broadcast path**: the flag acts only in `_tp_sync_sampled_tokens`, which is called only by
  `execute_model` (`gpu_model_runner.py:4925`); 4 against 0 across the arms - a random distribution. Without serialization in total 5 of 89
  (≈6%). The cause is open; the candidate of the reconnaissance - unprotected `non_blocking` copies from pinned memory in `_dummy_run`.
* **Failures on the first request - only with the native RCCL broadcast**: 5 of 52 (the async experiment + arm A), with the bypass 0 of 32.
  Taken separately this difference is weak (probability 0 of 32 at 7-10% ≈ 0.04-0.1), but it coincides with the mechanism: the failure precisely at the step
  of the first broadcast, when the third RCCL communicator is created lazily, and the code documents a defect of RCCL of this pair
  with the same signature (0x0, TCP, 04:00.0). **Working hypothesis, not proven.**
* Kernel serialization removes both phases (0 of 20).

**03.10, PP=2 Gemma (gp-pp2):** `hipErrorIllegalAddress` on the first request, page fault 0x0 on 04:00.0 - in
the pipeline (TP=1) there is no broadcast of the selected tokens between TP ranks at all. Thus a first-request failure is possible even without
the native RCCL broadcast: hypothesis (1) does not explain all cases, the mechanism is common to TP and PP (a single
observation).

A defect of the instrument: the chain of queues s3-s6 had an external limit `timeout 6000`, s6 (12 start-ups ≈ 60-90 min with pauses for cleanup)
exceeded it - the last start-up s66-B (failure at start 11:57) was not recorded in the queue summary, the ranks remained on the cards until
13:23. The limit of the chain must exceed the longest queue with a margin.

## Reversed card order (`HIP_VISIBLE_DEVICES=1,0`) hangs the first decode step (01.10.2026, open)

Gemma 4 26B-A4B, TP=2, `src/vllm-gemma-attn` 7a4b1f450e, Triton, int4-KV, graphs (`tests/tools/queue-card0-fault.sh`,
test machine variable `GPUS`): with `GPUS=1,0` (rank TP0 on 07:00.0) **3 of 3** start-ups hung on the first request -
`TimeoutError: RPC call to sample_tokens timed out`, no page fault, no illegal memory access; the ranks remain
and need `kill-stuck-rank.sh`. With `GPUS=0,1` in the same queue - 4 of 4 without failure. The cause is not established; because of this
the experiment "swap the cards to separate the defect of rank 0 from card 0" could not be set up (see the previous entry).

## Gemma 4 at PP=3: OOM of the MoE RDNA2 working buffer on four long prefills (03.10.2026)

`cap-pp3` (`tests/tools/gemma4-tp2.sh`, PP=3, `UTIL=0.97`, `CTX=262144`, `MAXSEQ=16`, tree `src/vllm-moe`
a8de020c41): point 125 thousand × 4 - `torch.OutOfMemoryError: … Tried to allocate 352.00 MiB. GPU 0 … 0 bytes is free`
in `moe_q_gemm_rdna2_ext().moe_gemm` (stage 0, card with the screen), the server fell; 250 thousand × 1 passed before that.
The working buffer of the MoE kernel depends on the distribution of tokens across experts and is not accounted for by the memory profiling at start-up;
at TP=2 the same point passes (intermediate tensors per rank are half as large). The workaround - a lower `UTIL` for PP (not verified);
the fix - reserve the working buffer for the worst case during profiling. Log `logs/gemma4-cap-pp3.server.log`.

## Gemma 4: illegal memory access in MoE RDNA2 during profiling at start-up (03.10, single case)

03.10 07:27, run thinkend4096 (`moe-rdna2` ae8d772674, TP=2, `UTIL=0.97`, `CTX=131072`, `MAXSEQ=16`, chunk 8192):
after a cold `torch.compile` (119 s) `profile_run` failed in `moe_forward` (`_apply_quant_method`) with
`hipErrorIllegalAddress`; in the kernel - PERMISSION_FAULTS on 0000:04:00.0. Rank 1 got stuck, did not respond to SIGTERM;
cleared with `kill-stuck-rank.sh` after SIGTERM to the engine (the rank became orphaned), gpu-health = 0. The same launch from
the same tree at 06:43 (think4096, only a different reasoning-closing phrase) and at 07:44 (N6, `CTX=262144`) started.
Among 220 Gemma logs there are three more isolated illegal memory access cases (gp-pp2, gf-tr2, fab-s65-A), unrelated to MoE.
Not reproduced; suspicion - a race or the limit of the working buffer of the MoE kernel at chunk 8192. Log:
`logs/gemma4-thinkend4096.server.start-fault1.log`.
