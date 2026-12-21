# Measured speeds

**Created:** 18.09.2026, by extraction from `project notes` during tidying up.
**Current as history.** Imperishable - do not delete.

⚠️ **Every number has a date, and without a date it is unusable.** The bottleneck
moves, so a measurement a month old is no longer a baseline for comparison: to
compare, one has to re-measure both sides on the same measurement script on the
same day.

⚠️ **The weight format in the launch line MAY lie.** The only reliable evidence is
`curl -s http://<server-address>:8100/v1/models | jq -r .data[0].root`.

---

## Production configuration, IQ3_S, 08.09.2026

`UTIL=0.97`, measurement script `tests/util-0.97.sh`, report `logs/prefil-iq3s-util097.txt`.

| Prompt, tokens | Prefill, tok/s | Decode, tok/s |
|---|---:|---:|
| 300 | 247.8 | 25.4 |
| 2 300 | 446.5 | 25.0 |
| 5 900 | 491.6 | 24.6 |
| 19 600 | 417.6 | 23.3 |

KV cache - **673 681 tokens**: the window 262144 fits with a margin of 2.57×.

**AWQ on the same day on the same measurement script:** 656.2 tok/s at 300 and 753.0
at 2 300; decode 33.8 and 32.7. That is, **AWQ prefill is about 1.7 times
faster**, and IQ3_S was chosen despite this - for the sake of cache size and quality.

## AWQ, int4 + W4A8, 31.08.2026

⚠️ **Note of 04.11.2026:** according to the log record of 01.09 (`vllm-gfx1030.md`) these measurements and the cache 379 562 were taken on UD-Q4_K_XL weights, not AWQ, window 163840. The conclusions about formats hold, the absolute numbers belong to UD. The KV cache is bimodal: for int8 175 542 or 203 337.

Both attention products are integer.

| Prompt | Prefill, tok/s |
|---|---:|
| 2.4 thousand | 434.8 |
| 37 thousand | 336.9 |
| 74 thousand | 273.4 |
| 163840 (fitting) | 187 |

Decode 25.5 on empty context, 21.9 at 32 thousand. KV cache - **379 562
tokens**, margin 2.3×.

**The same day before the edits** (int8, products in fp16): 162.4 tok/s at 74 thousand
and 90 when fitting to the window. So prefill on a long prompt was sped up by
**1.68 times**.

## MTP speculation, since 03.09.2026

Decode **41 tok/s** on empty context against 25.5 without it; 52.9% of
drafts are accepted; KV cache 570 230 tokens.

⚠️ The flaw of the worker hang on request abort is NOT fixed - see
`known-defects.md`. The risk is deemed acceptable, the flaw remained.

## Baseline check, 18.09.2026

Taken by `tests/baseline-check.sh`, records - `baseline.jsonl`. Taken before and
after tidying up; the output match is the same, that is, behaviour did not change.

| label | weights | window | decode, tok/s | output match |
|---|---|---:|---:|---|
| BEFORE the move | AWQ | 262144 | 32.70 | `c5a3dce8a19a5657` |
| after phase A | AWQ | 262144 | 33.93 | `c5a3dce8a19a5657` |
| before phase B | AWQ | 262144 | 32.10 | `c5a3dce8a19a5657` |
| after phase B | AWQ | 262144 | 33.35 | `c5a3dce8a19a5657` |

(The last two rows were added 22.09 from `baseline.jsonl`: the records existed, the table did not
show them. These four records have no `prylad` fields - they are older than
the schema `docs/specs/measurement-schema.md`.)

---

## Why int4, not int8 (21.08 -> 31.08)

**The bottleneck of agent work is prefill, not decode.** The Claude Code prompt in
a developed session grows to 60 thousand tokens.

On 21.08 int8 was chosen precisely for this reason: int4 was then twice slower at such a
length (~110 against 221 tok/s). **On 31.08 this reason disappeared.** After
moving both attention products to integers (Q·K via W4A8, P·V via
quantization of P per row) the paths converged: at 74 thousand tokens int4 gives
273.4 tok/s, int8 - 270.5.

The speed is the same, so int4 was chosen: it gives an almost twice larger cache
(379 562 tokens against 203 337) and makes the window 262144 possible.

⚠️ The price is quality: on the 9B measurement script int4 perplexity is 5.965 against 5.940 for int8,
about 0.4%. Not measured on 27B. If quality matters more -
`KV=int8_per_token_head` in `run-int4-mtp.sh`, the speed will be practically the
same.
