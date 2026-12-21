# Continuation of E3-E4 and check of the E5.2 profile, 27.09.2026

The last assignment from the Claude Code history was restored: analyse the
E5.2b profile, merge `e3-decode-kernel` and run E4.1/E4.2.

## PP=3 profile (E5.2b)

Repeat command:

```bash
~/vllm-env/bin/python tests/tools/pp-profile-summary.py \
  logs/profile-e5.2b-2026-09-26
```

The result is `logs/profile-e5.2b-summary-2026-09-27.txt`, the source profiles
are from 26.09. Each has 30 steps, the average batch is 1.33 requests (2+1+1).

| stage | kernels, ms/step | CPU step, ms | pace, ms | GPU occupancy | hipGraphLaunch, ms |
|---|---:|---:|---:|---:|---:|
| 0 | 23.46 | 44.48 | 72.89 | 32 % | 24.12 |
| 1 | 21.93 | 46.25 | 73.61 | 30 % | 25.11 |
| 2 | 27.74 | 41.76 | 74.17 | 37 % | 24.00 |

Stage 2 does have more expensive kernels, including lm_head (2.81 ms), but
it does not have the longest CPU step. Between steps each stage waits
27.6-32.7 ms. So the simple hypothesis of uneven layers as the only
cause of the ceiling is not confirmed. This is a profiled run: do not equate the absolute
speed from it with an ordinary server measurement.
An exact model with error ≤5 % (Ts7) is not yet proven by this summary.

## Code and instruments

The fork `gfx1030-live` was fast-forwarded from `dbeacb95f4` to
`e7e3cfe81a`. Review v2 in the saved Claude history has no blockers.
The default kernel is still `triton`.

The initial repeat of E3: `logs/e3-accept-2026-09-27.{json,log}` -
66/66, not a single OOM skip, the number checks and the switch checks passed.
**The time in this file includes GPU housekeeping operations**, because the inherited
analyzer added up all profiler events. The numbers 0.660/0.426 ms and
the speed-ups ×2.25/×2.01 should not be called the time of attention with reduction alone.
After that the instrument was fixed: it counts only `_attn_packed` or
`int4_decode_attn_kernel` plus `reduce_segments`; mode `new` requires
precisely the HIP kernel, not an arbitrary compute event.

Other fixes:

* `pp3-sweep.sh`: the kernel is written into the server state and checked on
  reuse. Otherwise E4.2 could have measured Triton again.
* `vllm-stop.sh`: processes hung after SIGTERM give a non-zero code;
  SIGKILL removed. `vllm-off.sh` passes this error to the caller.
* `tests/tools/test_experiment_safety.py`: four CPU tests passed
  (hung stop, kernel change, time without fill, rejection of a fake HIP).

## E4 conditions

Reproduction of one variant:

```bash
timeout 3600 bash tests/tools/e4-tp2-run.sh triton
timeout 3600 bash tests/tools/e4-tp2-run.sh new
```

AWQ, TP=2, cards 0/1, MAXSEQ=8, CTX=262144, int4 KV,
LONGPREFILL=2048, BATCHTOK=8192, no speculation. The measurement script inherits
MM=0 and OFFLOAD_GB=0 from earlier experiments: this is an isolated text
measurement, not a check of the full production mode with vision and offload.
`UTIL=0.92` on both variants: before the start the desktop occupied
1.20 GB of VRAM on GPU0, so the production 0.97 exceeded the available memory.
Autostart of the production service is disabled,
the thermal watchdog is active.

The E4.1 server base was started; at startup 205 KV blocks were obtained,
`torch.compile` - 143.54 s. First points (short context):

| context | streams | Triton, tokens/s | HIP, tokens/s |
|---|---:|---:|---:|
| 300 | 1 | 33.715 | 34.129 |
| 300 | 4 | 96.379 | 97.524 |
| 125000 | 1 | ≈24.288 | ≈30.035 |
| 125000 | 4 | ≈42.025 | ≈62.730 |

Preemptions 0; `prychyna_vidsutnosti_sukupnoi_shvydkosti=null` on both.
For the long context preemptions are also 0, peak blocks 48/189. The speed
is marked as an estimate: there are fewer stream chunks than tokens. The text
of the instrument's warning mentions speculation, but SPEC_N=0: the instrument itself does not
establish the cause of the merging.

### Stop on PPL and recovery

All 6 Triton generations are saved in
`logs/decode-greedy-e4-triton-2026-09-27.json`. The long prompts are actually
52871/38408 tokens (not the nominal ≈32000).

At 14:56:35 the first pair-ppl seed ended with HTTP 500: in
`GPUModelRunner._get_prompt_logprobs_dict` the logits of the whole prefill chunk
were gathered through TP all-gather. An allocation of 1.89 GiB with 768 MiB of free
VRAM gave `torch.OutOfMemoryError`. This is not a failure of the new HIP kernel: the server
used Triton. The stop worked, the port and VRAM were freed.

Deviation from the plan: the auxiliary PPL check was moved into separate runs
with BATCHTOK=128 and LONGPREFILL=128, the same for both variants.
The number of scoring tokens and the seeds remain as before; only
the chunk of simultaneous logits was reduced. The conditions of the speed measurements do not change.
Recovery is `tests/tools/e4-recover-pair.sh`, without repeating the already collected
long Triton measurements. Acceptance of Ts4-Ts6 is still open.

## Recovery result (16:26)

All planned E4 points and quality checks were collected. The refined
microbenchmark is 66/66; attention + reduction only: 0.531 ms (24/4) and
0.319 ms (12/2), speed-up ×2.58 and ×2.35 at batch 1.

On the server the long context sped up by estimates by +23.662%
and +49.268%, which is below the thresholds +25/+50%; rounding up to a pass
is not allowed. Short context +1.228/+1.188%, no drop.
There are no preemptions in the new variant either.

Paired PPL: mean difference +0.062%, signs 3/6, error of the mean
0.0027 with a mean absolute difference of +0.0025. Long PPL on
50689 tokens: 2.8293 -> 2.8283. This is a prefill control. Generations
of short prompts agree up to positions 174/7/57/80 out of 256; of long ones -
153/16, mean |Δlogprob| on the common prefix 0.0233/0.0296.
The presence of divergences by itself does not prove degradation, but
there is no formal acceptance of decode quality yet.

The default kernel remains Triton. Next: analysis of measurement accuracy and
E4 quality, E5.3/5.4 (PP=3), E6 (linear kernels and overheads),
the summary report E7. The automatic chain has ended, the next
stages have not yet been started.

## Continuation after 17:00

Counting of chunks was replaced with `return_token_ids`: each ID gets
the time at which its chunk was received. The match with usage and the requested
length is checked; an empty final chunk does not add a token. The left boundary of the shared
window is excluded, the right one included. This is the exact number of delivered tokens,
but not internal GPU times. The instrument has a new fingerprint `token_ids_v2`;
a formal comparison requires both variants with this version.
12 CPU tests passed, including merged chunks, empty text,
usage mismatch, short answer and different stream starts.

Six pairs of saved generations were decoded with a local tokenizer.json:
`logs/e4-decoded-text-2026-09-27.json`. Both branches give coherent text
on topic, divergences are often rephrasing. However, most answers
are still in reasoning at the limit of 256 tokens; this test did not check
completed answers. A Triton against repeated Triton control is still needed to
separate variability from the kernel change.

E5.3, six streams, was started at 17:05 as a separate limited run
`tests/tools/e5-partition-run.sh 6`. The new split 24/24/16, the old attention
Triton 2/1, UTIL=0.93; a check of capacity and real SSE before 125k.
Four streams are a separate run, so as not to exceed an hour per server.

## Refined Triton base (19:35)

Four points were checked by `e4_precise_summary.measurements`: the same
day, TP=2, MAXSEQ=8, token_ids_v2, full answers of 256, without errors,
preemptions or estimated counting.

| Context | Streams | Tokens/s | Shared window, s |
|---|---:|---:|---:|
| 300 | 1 | 34.427 | 7.407 |
| 300 | 4 | 98.527 | 10.251 |
| 125000 | 1 | 25.101 | 10.159 |
| 125000 | 4 | 48.809 | 20.242 |

This is the new base for the refined HIP run; the previous estimate 42.025
on four streams is not mixed with it. The seeds were fixed the same
for the two new variants. The label is
`e4-precise-triton-2026-09-27-precise-triton`.

Control of four short prompts of 300 tokens: a repeat of Triton on
the same server gave a full match of 256/256 tokens and Δlogprob=0
for each prompt. The record is
`logs/e4-precise-triton-repeat-control-2026-09-27.json`. This confirms
the repeatability of these four generations, not of all server modes.
Six main generations with top-5 were also saved; the comparison with HIP
is still ahead. At the time of the check a short TP profile was being taken.

## Refined paired acceptance of E4 (20:32)

Both runs are COMPLETE; HIP finished at 20:23:23, the server was stopped
properly. `logs/e4-precise-summary-2026-09-27.json` checks the common
conditions, seeds, completeness, token_ids_v2, zero preemptions and errors.

| Context | Streams | Triton, tokens/s | HIP, tokens/s | Change | Threshold |
|---|---:|---:|---:|---:|---|
| 300 | 1 | 34.427 | 34.708 | +0.816% | ≥−2% ✓ |
| 300 | 4 | 98.527 | 99.577 | +1.066% | ≥−2% ✓ |
| 125000 | 1 | 25.101 | 30.506 | +21.533% | ≥+25% **no** |
| 125000 | 4 | 48.809 | 74.216 | +52.054% | ≥+50% ✓ |

Ts4 is not met because of one stream; Ts6 is met. Triton remains the default,
E5.4 is also with Triton: the condition for enabling the new kernel in the plan did not occur.
The old estimated points are not used for this comparison.

Repeatability control of both kernels on four short prompts:
256/256 identical tokens, |Δlogprob|=0 in all eight repeats.
Between the kernels the common prefixes are: 92/41/24/24 tokens on the short ones,
153/16 on the long ones. The mean |Δlogprob| on them are respectively
0.01581/0.00799/0.00540/0.01748 and 0.02334/0.02964.
At the first divergence of the new and old greedy choice the
order of the top-5 competitors changes. This is a reproducible numerical change between kernels,
not random variability of a repeat. Not all initial margins are close to zero:
for the fourth short prompt the margin of the old top-1 over top-2 is ≈0.494.
So explaining all divergences only by nearly equal probabilities
would be excessive.

All 12 saved texts were reviewed: coherent, on topic, without obvious
looping or a random set of characters. Most break off still
in reasoning after 256 tokens; this set does not accept completed answers, code correctness
or broad quality. Ts5: the prefill PPL threshold and
sample coherence are met, equality of decode quality in the broad sense
is not proven. A positive E3 numerical check does not remove this limitation.

The next queue `tests/tools/e5-final-queue.sh` was started at 20:33:
a base skinny microbenchmark on GPU2 without servers, then E5.4 short,
long12, long3. The completed four/six long streams of E5.3 were kept
as part of the matrix; the capacity difference of their launches is not hidden.
