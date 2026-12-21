# E6.2: layer operations and fusion candidates

Sources: the PP profile of 26.09 (`logs/e5.2-correlated-2026-09-27.json`)
and the short TP=2 of 27.09 (`logs/e6-tp-correlated-2026-09-27.json`).
Both were analysed with `tests/tools/decode_step_breakdown.py` by HIP correlation.
In TP 27 graphs with batch 4 were taken; the first graph with batch 1 was discarded.
The numbers below are medians of the sums of durations of the corresponding kernels in a graph.

The ordinary summary of the whole TP profile interval is unsuitable for this:
between the first decode steps it captures additional prefill. In particular,
`gemm_w4a8_k` and `chunk_gated_delta_rule` from such a summary are not
components of a clean N=4 decode graph.

## Short TP=2, 300 tokens

On each rank - all 64 layers: 48 GDN and 16 attention. For specific
operations the number of calls directly matches the number of the corresponding layers.
The common normalization, MLP and linear projection operations are given separately:
their average over 64 layers does not assign the same cost to GDN and attention.

| Operation | Calls per graph | Rank 0 / 1, ms per graph | Rank 0 / 1, µs per corresponding layer |
|---|---:|---:|---:|
| GDN recurrent | 48 | 1.227 / 1.165 | 25.55 / 24.28 |
| GDN causal conv update | 48 | 0.160 / 0.167 | 3.34 / 3.47 |
| int4 attention | 16 | 0.431 / 0.417 | 26.95 / 26.09 |
| reduce_segments | 16 | 0.609 / 0.582 | 38.09 / 36.39 |
| int4 KV write | 16 | 0.107 / 0.105 | 6.69 / 6.58 |
| preparation/quantization of Q: abs, max, cast, round, clamp | 144 | 0.442 / 0.432 | 27.64 / 27.01 |
| norms and rsqrt fusions, common group | 209 / 289 | 0.744 / 1.001 | 11.62 / 15.64 on average |
| MLP silu/mul | 64 | 0.263 / 0.164 | 4.10 / 2.56 |
| cat after splitting the linear layer | 64 | 0.209 / 0.208 | 3.27 / 3.25 |
| int4 linear projections | 320 | 24.215 / 23.894 | 378.36 / 373.34 on average |

The names for the Q group are given as operations, not as a separately proven place
in the source Python code: part of the common cast/clamp may serve
neighbouring transformations. The full names and counts are saved in JSON, so
the estimate can be refined without a new GPU run.

For comparison, PP=3, batch 2, 125k: GDN recurrent ≈23-24 µs per layer,
conv ≈3.1-3.4 µs. Attention with reduction ≈2.25-2.67 ms per layer; at long
context small operations are much less important than KV reads and linear ones.

## What can be fused and how much it potentially gives

| Candidate | GPU time that one can try to remove, ms per TP graph |
|---|---:|
| Writing the down_proj parts directly into the shared output instead of cat | ≤0.21 |
| Fusing the int8 Q preparation (abs/max/cast/round/clamp) | ≤0.44 |
| Including silu/mul in the neighbouring linear operation | ≤0.26 |
| Further fusion of norms and rsqrt fusions | ≤1.00; this is the whole group, not a realistic full gain |

These are upper estimates of the **eliminated time of the listed kernels**, not a promise
of end-to-end speed-up. Completely removing all four groups would mean
about 1.8 ms per graph on the side that is slower for them; the real gain
is smaller because the arithmetic and data exchange still have to be performed.
For scale, an ordinary short run with four gives 98.527 tokens/s,
that is, ≈40.6 ms per four tokens; 1.8 ms is ≈4.5%. This is only a comparison
of orders of magnitude: the profile and the ordinary measurement have different overheads.
The effect of removing the gaps between launches was not measured separately.

The profile also contains 129 host all-reduce per graph. The median of their sum is
59.47 ms on rank 0 and 4.97 ms on rank 1; this includes waiting for the other
card and the influence of the profiler. These 59 ms must not be counted as an independent computational
overhead, nor the time of both ranks added.

**E6.2 decision:** the list of operations and the estimates are compiled. There is no evidence of ≥10%
end-to-end gain from fusion, so a separate plan for implementing
fusions is not opened for now. The constant 12.6 ms from the previous analysis is not
confirmed as the sum of small kernels. Speeding up the E6.1 linear kernel
remains a separate unfinished job.

## Refinement of the E6.1 microbenchmark

The current attention has an output gate: qkv on a TP=2 rank is
`5120 -> (2×24×256 + 2×4×256)/2 = 7168`, not 4096.
For GDN qkvz is 8192, gate_up is 17408. The old shape 4096 was left as an
additional control case; we do not substitute the production estimate with it.
The microbenchmark will check all four shapes at N=1…5.

In the TP profile metadata ROCm reports `numSms=30/36`, although the cards have
60/72 physical CU. It is `multi_processor_count` that is passed to the skinny kernel
dispatcher. When analysing YTILE thresholds one should not substitute 60/72:
it gives a wrong prediction of the chosen branch.
