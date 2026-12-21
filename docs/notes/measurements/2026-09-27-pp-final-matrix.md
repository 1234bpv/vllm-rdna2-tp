# Final PP=3 matrix, 27.09.2026

E5.4 finished at 21:39:12; all three servers were stopped normally. Split
24/24/16, TP1 PP3, AWQ, KV int4_per_token_head, UTIL0.93, MAXSEQ8,
8192/2048, Triton 2 warps / waves_per_eu1, 256 response tokens.
Triton was chosen because HIP did not pass the E4 threshold on one stream.

| Prompt, tokens | 1 stream | 2 | 3 | 4 | 6 |
|---|---:|---:|---:|---:|---:|
| 300 | 19.442 | 37.704 | 41.474 | 50.282 | 67.396 |
| 32768 | 16.631 | 32.038 | 31.407 | 37.715 | 50.060 |
| 125000 | 11.961 | 24.309 | 25.273 | 26.383 | 33.042 |

The numbers are total tok/s in the shared decode window. All 15 points
have complete responses, zero preemptions and errors; token_ids_v2 checks the IDs
against usage. Client timestamps are not GPU kernel execution time.
The driver checked the exact set of 15 pairs (length, streams), without duplicates.

The long 4/6 are taken from the already finished E5.3 on the same fork version and
flags; these expensive prefills were not repeated. Six streams ran
before the reboot with 316 blocks, four after it with 374. Both without
preemptions; the effect of different runs is not isolated. This is a final matrix,
not a clean paired experiment on the contribution of one change. The historical SSE estimates
of 26.09 are not used as an exact baseline for a percentage gain.

Ts9 is met: all short points 1/2/3/4 at 300 and 32768 exist; there are also
six streams. Ts12 is met: six at 125000 give 33.042 ≥28,
and the short 1/3/6 are collected. Ts1 is not met: 25.273 <27 on three and
26.383 <30 on four. This matrix does not support any new forecast of reaching
these thresholds.

Reproduction: `tests/tools/e5-final-queue.sh 2026-09-27` (do not repeat
automatically on top of completed marks); groups `tests/tools/e5-matrix-run.sh`.
Sources: `work/dani/kv-concurrency.jsonl`,
`logs/e5-final-2026-09-27-summary.json`, `logs/e5.4-{short,long12,long3}-2026-09-27.log`.
Long 4/6 and capacity - [a separate report](2026-09-27-pp-capacity.md).
