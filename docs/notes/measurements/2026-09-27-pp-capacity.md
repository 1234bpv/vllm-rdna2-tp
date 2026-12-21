# The 24/24/16 split: 316 blocks on the first start, 374 on the repeated one

Start of E5.3 on 27.09, `UTIL=0.93`, MAXSEQ=8, BATCHTOK=8192,
LONGPREFILL=2048, Triton 2/1. Fork `e7e3cfe81a`, clean tree.
Sources: `logs/pp3-server-2026-09-27-e5.3-6.log` and the corresponding `.env`.

**316 blocks of 3040 tokens** were obtained, there are no messages about padding
layers. The goal ≥350 was not reached at this launch. For six requests of
125000 the measurement script estimates the need as `6 × (ceil(125000/3040) + 6) = 288`;
the speed run is still going on, its success does not follow from this calculation.

| Stage | Weights, GiB | Non-KV by profile, GiB | KV budget, GiB |
|---|---:|---:|---:|
| 0 (24 layers) | 4.69 | 8.84 | 5.67 |
| 1 (24 layers) | 4.69 | 7.67 | 6.84 |
| 2 (16 layers and lm_head) | 4.35 | 8.54 | 6.05 |

The KV budget is given before reducing all ranks to a common number of
blocks; these numbers should not be added up as the actually allocated cache. In the code
of `get_kv_cache_configs` the number is limited by the minimum over the workers.

The forecast ≈375 in the 23.09 report carried the average cost of a weight layer between
stages. In fact two stages of 24 layers each have the same 4.69 GiB of weights,
but a non-KV difference of **1.17 GiB**. So that model does not account for a substantial
asymmetry outside the weights. By later diagnostics after graph capture
the activation peak of stage 0 is 2.85 GiB against 1.65 GiB on stage 1.
The specific cause of the difference is still to be investigated; a simple proportion of layers
by itself does not prove ≥350 blocks.

Raising UTIL or lowering BATCHTOK would be a separate change of conditions,
not a confirmation of the initial forecast. The current run and the queued
run of four streams keep the conditions 0.93 and 8192/2048.

## Result of six streams

The run finished at 17:46, proper stop at 17:47:37. All six
prompts are exactly 125000 tokens, each answer 256; token_ids and
usage match, one token in each of the 256 chunks.

* Aggregate decode: **33.042 tokens/s**, shared window 42.673 s.
* Preemptions: **0**, check errors: **0**.
* Peak of occupied cache: **276 blocks** out of 316 (by the probe).
* The Ts12 threshold ≥28 tokens/s is passed, margin +18.0%.
* The Ts8 threshold ≥350 blocks is not passed: six requests work even at 316.

The primary record is `work/dani/kv-concurrency.jsonl`, label
`etap=e5.3-2026-09-27-e5.3-6`, time `2026-09-27 17:46:04`.
The driver recorded COMPLETE only after checking the result and the stop;
port 8100 was freed, autostart remained disabled.
The autonomous queue at 17:50 launched a separate run of four streams.

## Repeat after reboot: 374 blocks

A human rebooted the PC; the run of four ended with SIGTERM at 18:02
without a long result. After checking the GPUs it was repeated with a separate
label `2026-09-27-e5.3-4-reboot1`. The code, split, UTIL, BATCHTOK,
LONGPREFILL and attention are the same, but the start gave **374 blocks of 3040 tokens**,
there are no messages about padding. **Ts8 ≥350 is met on this start.**

The cause of the difference is visible in the memory accounting in the log: on stage 0 non-KV
fell from 8.84 to 7.75 GiB, the increment of peak torch memory from 2.53 to
1.33 GiB; the KV budget grew from 5.67 to 6.73 GiB. On stage 1 the budget is
6.74 GiB. The weights remained 4.69 GiB on both stages.

At the same time `torch.compile` shortened from 73.05 to 0.81 s, and the memory
profiling of stage 0 from 148.84 to 8.96 s. The probable source of the excess peak
of the first launch is cold compilation; this is not yet isolated proof of its
causal influence. The reboot by itself should not be declared
a fix. The earlier conclusion about a constantly overstated forecast of 375 is
narrowed: it does not describe the first start, but the repeated start reproduced it.

Sources: `logs/pp3-server-2026-09-27-e5.3-4-reboot1.log` and `.env`.
The speed of four streams was still being measured at the time of writing.

## Result of four streams

At 18:47:34 4 × 125000 with answers of 256 tokens each was finished:
**26.383 tokens/s** in the shared window of 38.055 s, preemptions 0, errors 0,
peak 201 blocks. There is no estimated counting, token_ids_v2 was used.
The proper stop finished at 18:49:08, after which the queue moved to E4.

E5.3 is fully collected: 4/6 streams - 26.383/33.042 tokens/s. Ts8 ≥350
blocks and the long threshold Ts12 ≥28 on six are met. Four streams are still
below Ts1 ≥30. The results were obtained before/after the reboot and with different
capacity (316/374), so we do not call the difference between them an isolated
effect of the number of streams; both runs passed without preemptions.
