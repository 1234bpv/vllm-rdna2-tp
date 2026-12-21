# GPU checks

These checks run the kernels and the server on real gfx1030 cards and compare the results with
references computed without the code under test. They are separate from the tests in `tests/`,
which need no GPU and run on every commit. Nothing here runs in GitHub Actions: a self-hosted
runner on a public repository would run code from any pull request on the machine with the cards.

The last recorded runs are in [RESULTS.md](RESULTS.md).

## Run

Install the release first (`install.sh`). Then, from the release root:

    timeout 7200 python3 -B -I -m unittest discover -s tests/gpu -v

On a host without gfx1030 cards, without ROCm or without the installation, every test is skipped
with the reason. That is not a pass: the summary line says `OK (skipped=N)` and the reasons are
printed.

Settings, all optional:

| Variable | Meaning | Default |
|---|---|---|
| `VLLM_RDNA2_HOME` | Install home, the `--prefix` of `install.sh` | `~/.local/share/vllm-rdna2` |
| `ROCM_PATH` | ROCm root | `/opt/rocm` |
| `RDNA2_GPU_TEST_DEVICES` | Card indices. Single-card checks use the first, the all-reduce check the first two | `0,1` |
| `RDNA2_GPU_TEST_URL` | Address of a running server, for example `http://127.0.0.1:8100`. Without it the server checks are skipped | not set |
| `RDNA2_GPU_RECORD` | File that receives every measured value with its limit, one JSON object per line | not set |

Two groups need something that `install.sh` does not provide:

- **The tests carried by the patch** (`test_gpu_patch_tests.py`) need pytest and tblib in the venv
  (the test suite of vLLM imports tblib): `<install home>/venv/bin/python -m pip install pytest tblib`.
  Without them they are skipped.
- **The server checks** (`test_gpu_server.py`) need a server that is already running. Start it
  with `serve.sh PRESET`, wait until it answers, set `RDNA2_GPU_TEST_URL`, and run the command
  above. The tests never start or stop a server. Stop the server before running the kernel
  checks on a card it uses: they need the memory of that card.

Do not run these checks while something else uses the cards.

## What is checked

| File | Checks | Reference | Needs |
|---|---|---|---|
| `test_gpu_standalone_kernels.py` | Each `kernels/*.hip` builds with `hipcc` and runs; the kernels with a self-check agree with direct computation | The host computation inside each kernel | 1 card, `hipcc` |
| `test_gpu_kernels.py` | Kernels of the patch at production shapes: fused Gated DeltaNet decode, decode attention over the int4 KV cache, W4A16 and W4A8 linear layers, the `lm_head` matrix-vector kernels, the MoE W4A16 kernel | Plain torch in float64 on the same inputs, written from the formulas | 1 card, installation |
| `test_gpu_patch_tests.py` | The pytest files that the patch adds to the vLLM tree: int4 prefill attention, W4A16 and W8A16 linear kernels, the per-token int4 KV cache | The references inside those files | 1 card, installation, pytest, tblib |
| `test_gpu_host_all_reduce.py` | All-reduce through host memory between two ranks: 150 exact sums per rank | Known sums, compared bit for bit | 2 cards, installation |
| `test_gpu_server.py` | A running server: `smoke-test.py`, a number at the start of a long prompt, `bench/needle.py` (16 questions), perplexity of a fixed English text scored twice | Limits recorded per served model | A running server |

`_gpu.py` is the harness and `probes/` holds the torch scripts that `test_gpu_kernels.py` runs in
the venv. `data/` holds the English text for perplexity; it was written for this purpose, so no
model has seen it in training.

The second perplexity text, in Ukrainian, was removed together with its test and the limit
`ppl_uk`, so that the repository holds English data only. The English check is unchanged and keeps
its limit. The runs in [RESULTS.md](RESULTS.md) still list the Ukrainian text.

The prompts of `bench/needle.py` are now in English. The limit `needle_hits` was recorded with the
earlier Ukrainian prompts and has to be confirmed again on the cards. The haystack is
`docs/notes/vllm-gfx1030.md`, so the prompt length also depends on the text of that file. `--ctx 28000` counts characters: the
recorded run had 11,636 tokens with the Ukrainian notes, and the English notes probably give fewer
(not measured). Until `--ctx` is adjusted on the cards to about the same number of tokens, a pass of
this check covers a shorter context than the recorded run.

## Dependencies

The test modules and the harness use the standard library only, like the rest of `tests/`. The
processes they start do not: the probes import torch and vLLM from the installed venv, the
standalone kernels need `hipcc`, and the patch tests need pytest. This is why the directory is
not part of `unittest discover -s tests`: it has no `__init__.py`, and that command does not
descend into it.

## Limits and time limits

- Every process has a time limit. At the limit it gets SIGTERM and 30 more seconds. SIGKILL is
  never sent: killing a process with pending GPU faults can hang the driver
  ([KNOWN_ISSUES.md](../../docs/KNOWN_ISSUES.md), KI-2). A process that survives SIGTERM is
  reported with its PID and left running; the test fails.
- A kernel fails its test when a result is not finite, when the error against the reference is
  above the limit, or when the kernel that should have run did not (the decode attention probe
  counts the launches of the HIP kernel; the W4A8 probe requires a result that differs from
  W4A16).
- The limits of `test_gpu_kernels.py` come from repeats: each probe was run with ten seeds, and
  the limit is about twice the largest error seen. The numbers are in [RESULTS.md](RESULTS.md)
  and next to each limit in the test file. A run of the test file uses three seeds.
- The limits of `test_gpu_server.py` are per served model. A model without recorded limits is
  measured, the values go to `RDNA2_GPU_RECORD`, and the comparison is skipped with that reason.

## Not covered

- Speed. These are checks of correctness; the latency and throughput they happen to print are
  recorded and not judged. Measurements are in [docs/PERFORMANCE.md](../../docs/PERFORMANCE.md).
- Cards other than gfx1030, and ROCm versions other than the one in RESULTS.md.
- The matrix-product kernels in `kernels/` beyond their own self-check, which looks at 12 random
  elements of the result.
- W4A4 linear layers (`VLLM_ROCM_W4A4`): off in every preset, not checked here.
- Speculative decoding with the MTP head, vision inputs, tool calls and the KV offload to host
  memory: the server checks use one stream of plain text.
- Pipeline parallelism and three cards.
- A long soak: each check runs for seconds or minutes, and a fault that appears once in hours of
  load is outside their reach.
