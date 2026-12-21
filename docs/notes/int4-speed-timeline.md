# Speed of the int4 path over two days: from where and to where

Qwen3.5-9B UD-Q4_K_XL, TP=2 on RX 6800 + RX 6800 XT, cache
`int4_per_token_head`, W4A8. Prefill is tokens per second on a prompt of
the corresponding length, decode is tokens per second on an empty context
and at 32 thousand. `b` is the quadratic term of the fit of prefill time
`t(L) = c + a·L + b·L²`; it is the one responsible for attention and it is the one to
be reduced.

The numbers were taken with one measurement script (`kv9b.py`) on one and the same
test server; each row is a separate server launch.

## Chain of changes

| state | 8.8 thousand | 18 thousand | 37 thousand | 74 thousand | decode 0 | decode 32k | b |
|---|---:|---:|---:|---:|---:|---:|---:|
| start of the day: inner loop in fp32 | 1017.5 | 792.5 | 533.9 | 332.1 | 69.6 | 41.5 | 3.114e-08 |
| fp16 in the inner loop | 1174.4 | 1005.7 | 766.8 | 528.3 | 69.9 | 51.3 | 1.608e-08 |
| + W4A8: Q in int8, Q·K in integers | 1261.5 | 1138.4 | 943.8 | 712.3 | 68.4 | 55.4 | 9.417e-09 |
| + fused Hadamard transform | 1272.9 | 1149.7 | 947.2 | 713.6 | 70.4 | 56.8 | 9.545e-09 |
| + BLOCK_M 32 on prefill only | 1319.5 | 1161.2 | 1000.5 | 759.2 | 73.6 | 59.5 | 8.530e-09 |
| + P·V in int8, BLOCK_M by heads | 1342.6 | 1267.1 | 1096.3 | 878.9 | 73.1 | 60.9 | 6.211e-09 |

## The same state measured twice - how much the drift costs

| run | 8.8 thousand | 18 thousand | 37 thousand | 74 thousand | decode 0 | decode 32k | b |
|---|---:|---:|---:|---:|---:|---:|---:|
| state before the BLOCK_M rules (30.08, 21:49) | 1291.9 | 1103.5 | 956.1 | 717.7 | 71.8 | 57.9 | 9.267e-09 |
| the same state, re-measured (31.08, 09:13) | 1300.6 | 1175.5 | 971.0 | 731.2 | 72.4 | 58.9 | 9.249e-09 |

## For comparison: int8 cache (the production service runs on it)

| run | 8.8 thousand | 18 thousand | 37 thousand | 74 thousand | decode 0 | decode 32k | b |
|---|---:|---:|---:|---:|---:|---:|---:|
| int8 cache, BLOCK_M 16 (30.08) | 1128.1 | 1080.6 | 805.2 | 534.8 | 77.1 | 57.1 | 1.711e-08 |
| int8 cache, BLOCK_M 32 (30.08) | 1134.5 | 1080.6 | 809.9 | 535.6 | 77.1 | 40.0 | 1.719e-08 |

## One card against two

The same run, the same flags, int4 cache + W4A8, window 98304.
TP=1 is GPU 0, that is, **RX 6800 (60 CU)**; TP=2 is the same card paired with
RX 6800 XT (72 CU). The ideal for the pair is not 2.2× but 2×: tensor parallelism
divides the work equally, so the slower card sets the pace.

| what | one card | two cards | speed-up |
|---|---:|---:|---:|
| prefill, 1.2 thousand | 759.3 | 1346.7 | 1.77× |
| prefill, 8.8 thousand | 732.5 | 1318.5 | 1.80× |
| prefill, 18 thousand | 684.0 | 1235.4 | 1.81× |
| prefill, 37 thousand | 593.0 | 1061.3 | 1.79× |
| prefill, 74 thousand | 473.0 | 861.6 | 1.82× |
| decode, empty context | 49.51 | 71.08 | 1.44× |
| decode, context 32 thousand | 39.46 | 59.57 | 1.51× |
| linear term `a` | 1.247e-03 | 7.110e-04 | 1.75× |
| quadratic term `b` | 1.169e-08 | 6.072e-09 | 1.93× |
| KV cache, tokens | 747 881 | 2 259 064 | 3.02× |

Three conclusions.

**Prefill scales almost ideally - 1.8× out of a possible 2×.** That is 90%
efficiency on a machine WITHOUT P2P between the cards, where collectives go through
the host. The quadratic term, that is, attention itself, scales even better -
1.93×: it is divided by heads and needs almost no exchange.

**Decode scales half as well - 1.44-1.51×.** It is limited by memory
bandwidth (84% of peak, see `docs/pipeline-int4-w4a8.md` §2.3), not by
computation, so two cards give double bandwidth only ideally; the
difference is eaten by the all-reduce across ranks on every layer and by the twice narrower grid of
workgroups.

**The cache grows not twofold but threefold.** On one card the weights eat 6 GB out of 16,
on two - 3 GB out of 16 each, so 22.6 GB remain for the cache against 7.5.
In practice that is 747 881 tokens against 2 259 064 - both with a large margin over the
window 98304.

⚠️ **When one card is better.** Divergence of sampling between the ranks with TP=2 is a
known defect of this fork: the ranks pick DIFFERENT tokens on 28% of steps, and it is this that
spoils Ukrainian. On one card the problem does not exist by construction. The price is prefill
twice as slow and decode by one and a half times; the choice depends on what is
more expensive.

## What follows from this

* **Over two days prefill at 74 thousand tokens grew 2.65 times** (332.1 -> 878.9 tokens/s), decode at 32 thousand - by 47% (41.5 -> 60.9 tokens/s).
* **Against yesterday's best state - +15.8% on prefill** (759.2 -> 878.9) and +2.4% on decode. The whole gain came from the P·V product in integers.
* **The quadratic term decreased 5.01 times** (3.114e-08 -> 6.211e-09), and it is what determines the price of a long prompt. By the fit at window 163840 this is 172 -> 590 tokens/s (yesterday it was 480).
* **Against the int8 cache on which the production service runs - 1.64 times on prefill** (534.8 -> 878.9) with a twice smaller cache; on decode at 32 thousand 57.1 -> 60.9.

⚠️ **How much of this can be trusted.** Two runs of the SAME build on different days diverged by 1.9% (717.7 against 731.2) - this is drift of the test machine: card temperature, state of the compiled graph cache, order of runs. So cross-day comparisons here are good only for large numbers; each individual change was checked A/B within one run, in rotation, with the median.

⚠️ **These numbers do NOT concern the production service.** It runs on `int8_per_token_head` (the lower table) and on 27B, not 9B. The int8 path goes through the unified kernel, so none of the listed changes touched it. Carrying P·V in int8 over there is a separate job: V there is also integer.
