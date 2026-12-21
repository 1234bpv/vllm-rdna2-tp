# GPU checks: recorded runs

Two runs of 2 December 2026 on the reference machine, on an unchanged configuration. Every number
below is the same in both runs unless two values are given. What each check does, and where its
limit comes from, is in [README.md](README.md).

## Subject and instrument

| | |
|---|---|
| Release | 0.1.0, release commit `55f0565`, patch `patches/vllm-rdna2-tp-0.1.0.patch` on vLLM `c296851a7d` |
| Installation | Fresh, by `install.sh --prefix DIR` of this tree on the same day; then `pip install pytest tblib` into its venv |
| Checks | `tests/gpu/` as in the commit that adds this file |
| Cards | AMD Radeon RX 6800 (device 0, 60 CU, a display is attached to it) and AMD Radeon RX 6800 XT (device 1, 72 CU); a third RX 6800 was present and not used |
| GPU clock | Limited to 1600 MHz, as for all measurements of this release |
| Host | 2 × Intel Xeon E5-2699 v3, Kubuntu 24.04, kernel 6.8.0-151-generic with its in-tree amdgpu driver |
| ROCm, PyTorch, Python | ROCm 7.2.4 (HIP 7.2.53211), PyTorch 2.13.0+rocm7.2, Python 3.12.3 |
| Model for the server checks | Qwen3.8-27B, AWQ int4 weights (`philbert440/Qwen3.8-27B-W4A16-AWQ`, local copy), preset `qwen3.8-27b` unchanged: window 262,144, int4 KV cache, W4A8 from 256 rows, int8 `lm_head`, tensor parallel 2 |

Commands. The server checks ran first, against one running server; then the server was stopped
with `stop.sh` and the other checks ran on the free cards:

    numactl --cpunodebind=0 --preferred=0 ./serve.sh qwen3.8-27b --model DIR --tries 1 --start-timeout 900
    RDNA2_GPU_TEST_URL=http://127.0.0.1:8100 timeout 5400 python3 -B -I -m unittest discover -s tests/gpu -p "test_gpu_server.py" -v
    ./stop.sh
    timeout 7200 python3 -B -I -m unittest discover -s tests/gpu -v

Each of the two test commands ran twice. `VLLM_RDNA2_HOME` pointed at the install home and
`RDNA2_GPU_RECORD` at a file that received the values below.

The server was started under `numactl` because the first start of the day, without it, hung while
a rank loaded the weights ([KNOWN_ISSUES.md](../../docs/KNOWN_ISSUES.md), KI-40). One start
without binding and two with it: the evidence for the cause is thin. `serve.sh` was changed after
these runs to do this binding itself (`--numa`); one more start that day, through that change,
worked (`NUMA: node 0 (numactl)`, the probe answered in 1.1 s).

## Summary

| Command | Run 1 | Run 2 |
|---|---|---|
| Server checks | `Ran 5 tests`, `OK` | `Ran 5 tests`, `OK` |
| All checks, server stopped | `Ran 25 tests in 533.637s`, `OK (skipped=5)` | `Ran 25 tests in 431.059s`, `OK (skipped=5)` |

The 5 skipped tests of the second command are the server checks: no server was running then.

## Kernels of the patch against float64 references

Relative L2 error, the largest over the cases of three seeds. "Ten seeds" is the largest error of
the earlier ten-seed run from which the limit was set.

| Kernel | Cases | Worst case | Error | Ten seeds | Limit |
|---|---:|---|---:|---:|---:|
| Fused Gated DeltaNet decode, fp16 output | 12 | 4 requests of 1, 2, 4 and 8 tokens | 3.06e-4 | 3.07e-4 | 6e-4 |
| The same, float32 state written back | 12 | the same | 7.74e-8 | 7.74e-8 | 2e-7 |
| `lm_head` matrix-vector, fp16 weights | 57 | 1031 × 2064, 1 row | 2.17e-4 | 2.17e-4 | 5e-4 |
| `lm_head` matrix-vector, int8 weights, same stored weights | 57 | 124160 × 5120, 2 rows | 1.28e-7 | 1.28e-7 | 3e-7 |
| The same against the unrounded weights (cost of 8 bits) | 57 | 124160 × 5120, 1 row | 8.82e-3 | 8.84e-3 | 2e-2 |
| MoE W4A16 through the layer method | 96 | Qwen 35B-A3B shape, asymmetric, 1 row | 5.30e-4 | 5.62e-4 | 1.2e-3 |
| Linear W4A16, 1 to 64 rows | 48 | 8704 → 5120, 1 row | 2.12e-4 | 2.12e-4 | 5e-4 |
| Linear W4A8, 256 and 2048 rows (includes 8-bit activations) | 12 | 5120 → 8704, 256 rows | 6.49e-3 | 6.51e-3 | 1.3e-2 |
| Decode attention, int4 cache: HIP against Triton | 24 | 30,000 tokens of context | 3.23e-4 | 3.49e-4 | 1e-3 |
| Decode attention, HIP against the original keys and values, worst single sequence | 24 | head 512, 8 query heads per KV head | 0.170 | 0.178 | 0.25 |
| The same for Triton, whole batch | 24 | 30,000 tokens of context | 0.158 | 0.163 | 0.25 |

Other conditions that held in every case: all results finite; the Gated DeltaNet kernel left
the state slots of no token unchanged bit for bit; the HIP decode kernel was launched in every HIP
case and in no Triton case; the W4A8 result differed from W4A16 on the same input.

Control of the MoE check: against a reference with every zero point shifted by one, the smallest
error was 0.533 (it must be at least 0.1). The check does tell a wrong zero point from a right one.

The 0.16 of the attention rows is not a kernel error. It is what 4 bits per element cost on random
Gaussian keys and values, the hardest input for this cache; both kernels show the same number, and
the row "HIP against Triton" is the one that judges the HIP kernel.

## Kernel tests carried by the patch

| File in the vLLM tree | Collected | Passed | Expected failures | Failed | Seconds, run 1 / run 2 |
|---|---:|---:|---:|---:|---:|
| `tests/kernels/attention/test_int4_prefill_attn.py` | 198 | 198 | 0 | 0 | 86.6 / 86.4 |
| `tests/kernels/attention/test_int4_prefill_attn_spec.py` | 110 | 100 | 10 | 0 | 54.4 / 54.6 |
| `tests/kernels/quantization/test_rdna_w4a16_gfx10.py` | 83 | 83 | 0 | 0 | 47.6 / 47.2 |
| `tests/kernels/quantization/test_w8a16_skinny_spec.py` | 127 | 127 | 0 | 0 | 22.2 / 22.1 |
| `tests/quantization/test_per_token_kv_cache.py` | 112 | 112 | 0 | 0 | 53.1 / 52.6 |
| Total | 630 | 620 | 10 | 0 | |

The 10 expected failures are cases of `test_batch_independence`, which the file marks as a
non-strict expected failure: a sequence alone and the same sequence in a batch can differ by one
unit in the last place after the inverse rotation. 12 further cases of that test passed.

## Standalone kernels

All eight files in `kernels/` built with `hipcc` and ran. `int4-prod`, `int4-prodg1`,
`int8-prods` and `int4-gemm` printed that the result agrees with direct computation (12 random
elements each); `quant-act8` agreed on its 8 checked groups, with a relative dequantization error
of 2.04e-2 on its fixed input (limit 2.5e-2); `occ-sweep` reported no mismatch. `dot-peak` and
`quant-act` have no self-check: they built and ran.

## All-reduce through host memory, two cards

| Rank | Checks | Errors | Latency at 5120 / 10240 / 40960 fp16 elements, µs, run 1 | Run 2 |
|---|---:|---:|---|---|
| 0 | 150 | 0 | 17.5 / 22.4 / 63.7 | 20.5 / 25.5 / 73.8 |
| 1 | 150 | 0 | 17.4 / 22.3 / 63.7 | 20.4 / 25.5 / 73.9 |

The latency is recorded and not judged.

## Running server, Qwen3.8-27B

These runs used the Ukrainian perplexity text and the Ukrainian prompts of `bench/needle.py`. The
text was later removed with its check, and the prompts were replaced with English ones; the
numbers below stay as the record of what was run.

| Check | Run 1 | Run 2 | Limit |
|---|---|---|---|
| `scripts/smoke-test.py` | passed, 23 prompt tokens | passed | pass |
| The same with `--needle 30000` | number found, 26,040 prompt tokens | number found, 26,177 prompt tokens | found |
| `bench/needle.py`, 16 questions, 11,636 prompt tokens | 16 of 16 | 16 of 16 | 16 |
| Perplexity, English text, 378 tokens | 7.637054 | 7.637054 | 7.72 |
| Perplexity, Ukrainian text, 535 tokens | 4.216626 | 4.216626 | 4.26 |
| Spread between two scorings of the same text | 0 | 0 | 1e-3 |

Both runs used the same server. Before them, the same values had been measured on an earlier
start of that day: the two perplexities were identical to the last printed digit in eight scorings
over the two starts, and the needle check gave 16 of 16 in four runs. The KV cache held 580,663
tokens on the first start and 617,306 on the second (KI-39).

## What these runs do not show

- One machine, one day, one model for the server checks. The other four presets were not started.
- No measurement of the variation between cards: the single-card checks ran on device 0 only.
- That earlier start ended in a server crash caused by the author of these checks: five
  simultaneous requests for prompt log-probabilities, one of them long, ran both ranks out of memory
  (`Tried to allocate 1.89 GiB`). That is KI-24, already listed as open. The checks themselves score
  one short text at a time.
- The rest is listed under "Not covered" in [README.md](README.md).
