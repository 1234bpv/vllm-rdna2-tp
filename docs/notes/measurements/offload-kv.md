# Offloading the KV cache to RAM: summary

**Created:** 18.09.2026, by consolidating nine memory records during
tidying up. **Current.** Imperishable.

The investigation lasted 04-14.09.2026 and twice reversed its conclusion.
Here is collected what withstood checking, and separately named is what
was refuted - because a refuted hypothesis left without a mark costs
more than its absence.

---

## What it is

`OffloadingConnector` keeps the preempted KV cache in **shared host memory**
(`/dev/shm/vllm_offload_*.mmap`), not in video memory. It is enabled by
`OFFLOAD_GB` in `run-vllm-qwen.sh`.

⚠️ TP ranks share **one** region: TP0 creates it, TP1 opens the existing one.
That is, `OFFLOAD_GB=32` is 32 GB in total, not 32 per card.

## Setup: why it did not come up for years

`AssertionError` in
`kv_transfer/kv_connector/v1/offloading/config.py:95`:
`assert tokens_per_chunk_int % tokens_per_block == 0`.

The script had `"block_size": 784`, while the real KV block size of this
model is **3040-3088 tokens**, and it **changes** depending on the cache format
and window (the line "Setting attention block size to N tokens" in the startup
log).

**Fix:** the key `block_size` was removed entirely; there is `blocks_per_chunk`
(default 1), which does not depend on the block size (`config.py:67-81`).
Setting both at the same time is forbidden.

## Benefit: measured three times, confirmed

| what was measured | without offload | with offload | date |
|---|---:|---:|---|
| repeat pass of 18 tasks | 339 s | **28 s** (×12) | 05.09 |
| repeat access to a preempted context of 90 thousand | 288.77 s | **10.52 s** (×27.4) | 14.09 |
| realistic parallelism, 8 streams × 28 thousand | 152.1 s | **112.7 s** (+26%) | 13.09 |

**The decisive proof that it is offload and not a coincidence:** the indicator
`External prefix cache hit rate` stayed exactly 0.0% for the whole first phase
(contexts without a common prefix) and jumped to **14.0% exactly at the moment of
the repeat request**.

⚠️ **Offload must be checked precisely by this indicator in the live server
log**, not by `kv_offload_cpu_cache_usage_perc` from `/metrics`:
the latter reflects the load of active transfers, not the fact of
using the cache, and stays 0% even when reading from RAM really
happens.

**Purpose of the lever:** offload is almost idle when every context
is read once, and saves on **repeat** access to an already preempted one.

## The real flaw that remained: the transfer queue is serialized

The mechanism was found by reading code, not by guessing.

1. **`blocks_per_chunk=1`** - every GPU block (~3040-3088 tokens) becomes
   a SEPARATE transfer task. A prompt of 200 thousand -> about 65 tasks by
   itself; under four parallel sessions - hundreds at once.
2. **The queue is shared per process and fully sequential** -
   `v1/kv_offload/cpu/gpu_worker.py:641-646`: each new task waits for the
   `end_event` of the previous one. One transfer is 0.03-0.11 s; with hundreds in the queue
   this gives 30-45 s.
3. **Visible hang:** `cpu/manager.py:125-127` returns `HIT_PENDING`
   while `block.is_ready == False`; `offloading/scheduler.py:982-986`
   postpones such a request and polls every step until the WHOLE queue empties.

The consequence was measured on 13.09: with `MAXSEQ=4` only 3 requests progress, one
hangs a whole hour in `Deferred`.

**What to do:** increase `blocks_per_chunk`; or limit `CONC` when
offload is enabled; or disable offload for sessions with several
parallel subagents, leaving it for sequential work.

## Open: TP crash with a fingerprint in the driver

Twice (12.09 and 13.09.2026) `EngineCore` died with
`TimeoutError: RPC call to sample_tokens timed out` - one rank silently
hung. Both times, in the kernel log right after the crash:

```
workqueue: svm_range_deferred_list_work [amdgpu] hogged CPU for >10000us
```

This is the SVM/HMM subsystem of the driver, which is used precisely by offload to RAM.
A plausible chain: under the pressure of hundreds of small transfers the subsystem
gets overloaded, holds the CPU for long, and the service RPC between `EngineCore` and
the workers (`shm_broadcast`, sensitive to OS delays) does not make it within
the timeout. **Two independent cases with an identical fingerprint - but a causal
link is not proven.**

## Orphans in /dev/shm

The connector **does not clean up** its region after the server stops. On 05.09 two
bring-ups left 24 abandoned files of 40 GiB; the next start with
`OFFLOAD_GB=64` failed with "Insufficient space in /dev/shm".

Cleanup of orphans (only those not held by any process) was added to
`run-vllm-qwen.sh` **at start**, not at stop - this way it survives both
a crash and a power outage.

⚠️ **The protection sits in the wrapper, not in vLLM.** Any manual `vllm serve`
bypassing `run-vllm-qwen.sh` does not have it: before such a launch check
`df -h /dev/shm` and `du -sh /dev/shm/vllm_*`.

---

## Refuted - do not try again

**"HIT_PENDING starves concurrency".** Hypothesis: when 8 requests have
an identical not-yet-computed prefix, the first blocks the rest through
`HIT_PENDING`. **Refuted by a control run** with `OFFLOAD_GB=0`,
where the connector is physically absent from the command line: the behaviour is IDENTICAL -
`Running` never above 1, `Waiting` stuck at 7.

**The cause was trivial: lack of capacity.** One request of 203 044 tokens
with a window of 262144 takes about 98% of the KV cache. There is physically no
room for a second one, regardless of deduplication: the vLLM prefix cache works only for
COMPLETED, already computed blocks. My test was scaled incorrectly.

**Lesson for the measurement script:** before explaining behaviour by properties of
a subsystem, check whether the load fits into capacity at all.
