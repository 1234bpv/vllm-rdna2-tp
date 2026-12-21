# Decode scaling: summary of the 25.09 plan, checked 27.09.2026

Experiments E1-E6 are completed; this report is E7. Completion of the study does not
mean that all thresholds are reached. **Ts1, Ts4, Ts7, Ts10 are not reached**;
Ts2 has a historical check with a limitation of comparability. The default attention
remains Triton, HIP is available only with an explicit switch. There are no new
skinny changes or fusions. The production service was not enabled.

## Each goal: before, after, decision

| Goal | Before / plan threshold | Verified result | Decision |
|---|---|---|---|
| Ts1: PP=3, 3/4 streams | 4 streams 22.8; need ≥27/30 | 125k: 25.273/26.383, token_ids_v2; the 2+1+1 cap is implemented | **Not reached**; the cap alone did not remove the ceiling |
| Ts2: PP=3, 1/2 without regression | 10.47/21.1, tolerance −3% | E5.1 10.31/20.80, historically within tolerance; E5.4 11.961/24.309 already with changed attention and split | Historically passed; E5.4 is not a clean pair for the cap's contribution |
| Ts3: attention+reduce 125k | ≤1.0 ms PP, ≤0.6 TP | HIP 0.530911/0.319325 ms; in the same pair Triton 1.368466/0.750552 | Passed, ×2.578/×2.350; 66/66 numerical checks |
| Ts4: TP=2, 1/4 long | ≥+25/+50% over this day's base | 25.101->30.506 (+21.533%); 48.809->74.216 (+52.054%) | **Not reached on one**; do not enable HIP by default |
| Ts5: quality | PPL≤0.2%, coherence | mean PPL +0.062%, long 2.8293->2.8283; 12 texts coherent, repeats of each kernel exact | These criteria are passed on the samples; PPL measures prefill, completed answers/broad decode quality are not proven |
| Ts6: short TP=2 | ≥−2% at 1/4 | +0.816/+1.066% at 300 tokens | Passed |
| Ts7: PP N=2≈30 ms | breakdown + model ≤5% | GPU graph 29.985/27.694/32.047 ms broken down; deferred part: GPU ≤0.91%, CPU up to 5.94% | **Not fully reached**; the CPU model is outside 5% |
| Ts8: capacity 24/24/16 | ≥350 blocks, without padding | first start 316, repeat 374 at UTIL=0.93, without padding | Passed on the repeat; a different non-KV peak documented |
| Ts9: short PP=3 | 300/32768 ×1/2/3/4 | all points; additionally 6 streams | Passed |
| Ts10: skinny N=4 | ≥15% qkv/gate_up, N1 without losses, N1…5 bit for bit | 120/120 isolated checks; the current 4/1 is the best among those tested for the actual 7168/17408 | **Not reached**; closed without a change by the gain<5% rule |
| Ts11: layer overheads | operations and candidates with time | PP/TP by HIP correlation, tables per layer type; candidates ≈1.8 ms/graph | Study done; ≥10% is not substantiated for a new fusion plan |
| Ts12: PP=3, 6 streams | 125k≥28;32768×1/3/6 | 33.042; short 16.631/31.407/50.060 | Passed |

The Ts2 comparison with past days is weaker than the common rule of a strict
base of the same day and instrument. It is kept as historical evidence,
not as a new formal paired acceptance. The full Ts1 is not passed anyway.

## Full PP=3 matrix, tokens/s in the shared window

| Prompt | 1 | 2 | 3 | 4 | 6 |
|---|---:|---:|---:|---:|---:|
| 300 | 19.442 | 37.704 | 41.474 | 50.282 | 67.396 |
| 32768 | 16.631 | 32.038 | 31.407 | 37.715 | 50.060 |
| 125000 | 11.961 | 24.309 | 25.273 | 26.383 | 33.042 |

All 15 points are complete, without errors and preemptions. The long 4/6 were kept from
E5.3; different launches before/after reboot,316/374 blocks. This is not an isolation
of the effect of one change. Conditions and provenance are in
[the final matrix](2026-09-27-pp-final-matrix.md).

## What changed in the code and what it was checked with

Fork `gfx1030-live`, HEAD `e7e3cfe81a`:

* `1e256c78ab`: a cap by ready requests and slots, ceiling ceil(N/PP).
  The invariants of groups, fairness, prefill, async and without PP are covered by
  `test_pp_microbatch_cap.py`; together scheduler/async **352 passed**,
  25.09, 146.86 s. The direct record of tool stdout is saved in the Claude history
  `b0596742-af9d-4c9a-9c14-c099a54407c3`, timestamp 16:58:37 UTC.
  This is a historical run; it was not repeated without a code change.
* `799dadf3ce`: the order of the attention grid axes fixed mixed batches
  that are multiples of 3; the output is bit for bit.
* `dbeacb95f4`: tuning of Triton 2 warps / waves1. The sweep gave ≈1.5×,
  not enough for 2×, so according to the plan HIP was chosen.
* HIP v2 `92152b6749` with checks `889cae3364`/`e7e3cfe81a`:
  the switch is registered in envs.py, default triton; prefill and qlen>1 remained
  on the old path. Refined E3:66/66, 0 failed,0 skipped,
  `logs/e3-accept-2026-09-27-corrected.json`. Review v2 was completed
  without blockers, launch/build errors were fixed in the final commit.
* Instruments: actual token_ids instead of the number of SSE chunks,
  usage check, completeness of matrices, comparability of conditions, correlation of graphs,
  fail-closed on an error/incomplete sample. The final CPU set is
  **18/18**, `logs/cpu-tests-2026-09-27-final.log`.
* E6.1: base 20 points and 120 bit-wise checks of the isolated sweep.
  The installed `_rocm_C` and the fork were not changed during the experiment.

## Deviations, failed attempts and limits of proof

1. `rocprofv3` did not work under torch (error16). Instead of its counters,
   Triton metadata and a read reference of 463 GB/s against 66 in the kernel were used.
   E2 details: `work/reports/e2-attention-decode-notes.md`.
2. The first HIP v1 was correct but slow; it was replaced by v2. The old
   microbenchmark time included housekeeping operations, the refined one counts only
   attention and reduce. Both are kept, not mixed.
3. The initial long TP SSE estimates were replaced with an exact token_ids_v2 pair
   of one day/seeds/conditions. This is the number of delivered tokens, not
   timestamps of the internal completion of each GPU token.
4. PPL caused OOM in logits at 8192/2048; the prefill control was moved
   into separate runs 128/128. We do not present it as HIP decode quality.
   The greedy texts differ between kernels, repeats of each are exact. The limit of 256
   often cuts off reasoning; this is a limitation of the samples, not proven degradation.
5. E5.0 actually already had the cap change; for 1/3/6 the groups are unchanged.
   E5.1b separately isolated the Triton tuning. The old estimated 3/4 streams
   are not mixed with the new exact matrix.
6. The PP profile was repeated after an SDMA failure. It slows down the server;
   the wide TP time filter mixed in prefill. Replacing it with HIP correlation
   separated the decode graph. CPU/GPU overlap, the claim about the
   synchronicity of hipGraphLaunch was withdrawn; the full model is still inexact.
7. A reboot interrupted the first E5.3 at 4 with SIGTERM/143; it was not counted.
   The completed 6 were not repeated. The capacity 316->374 is explained by the measured
   non-KV 8.84->7.75 GiB; cold compilation is a hypothesis, not proof that
   a reboot is needed for capacity.
8. E5.4 was left on Triton, because E4 is not passed. Server groups are limited
   by timeout 3540 with a proper stop; nine streams were not tried.
9. The historical qkv4096 does not equal the actual gated qkv 7168.
   A gain of 40.4% in time on the old shape was not counted towards Ts10. The first
   isolated graph instrument kept the old stream and measured an empty
   graph - its times were discarded. In v2 the stream is taken during capture,
   the replay must overwrite NaN; v2 is the proof.
10. A separate TP acceptance of skinny and the implementation of fusions were not launched:
    there is no candidate change with the required gain. These are conditional steps
    of the plan, their preconditions did not occur.

## Evidence and final decision

* [E3-E4, exact pair and quality](2026-09-27-decode-continuation.md).
* [PP components and the limit of the model](2026-09-27-pp-step-cost.md).
* [Capacity and long 4/6](2026-09-27-pp-capacity.md).
* [Full PP matrix](2026-09-27-pp-final-matrix.md).
* [Skinny: base and sweep](2026-09-27-skinny-study.md).
* [Small operations per layer](2026-09-27-layer-overhead.md).

The plan ends with a report with unmet goals, as provided for by E7.
It gives no grounds to declare all speed-ups successful or to change the
default attention. Further work for the PP ceiling, a full CPU model, broader
quality acceptance or other skinny implementations needs a new study;
they are not marked here as done. Defects without sufficient proof remain
open. Bringing up the production service was not part of this plan.
