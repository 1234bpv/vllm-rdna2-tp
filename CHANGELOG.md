# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/). Before 1.0.0, presets, scripts and switches can change between minor versions.

## Unreleased

### Added

- GitHub Actions workflow `tests.yml`: the tests of the release tools (`tests/`, no GPU) run on every push and pull request.
- GPU checks in `tests/gpu/`, run by hand on real gfx1030 cards with one command: the standalone kernels, the kernels of the patch against float64 references at production shapes (fused Gated DeltaNet decode, int4 decode attention, W4A16 and W4A8 linear layers, `lm_head`, MoE), the pytest files carried by the patch, all-reduce through host memory between two cards, and a running server (smoke test, long-context recall, perplexity of a fixed English text). Hosts without the cards skip them with the reason. The recorded runs of 2 Dec 2026 are in `tests/gpu/RESULTS.md`.

- `serve.sh --numa auto|off|N`: on a host with several NUMA nodes the server is started under `numactl --cpunodebind=N --preferred=N` on the node of the cards (default `auto`). It needs `numactl`; without it, or when the cards are on different nodes, `serve.sh` warns and starts unbound.

### Changed

- `docs/ARCHITECTURE.md` and `docs/notes/measurements/2026-12-30-kernel-clock.md`: the linear-layer kernels measured again at one recorded clock, so W4A16 can be compared with W4A8 and W4A4 directly.
- The patch, the copies in `src/` and the working notes in `docs/notes/` are in English. In the code of the patch, comments, message strings and the spelling of 47 identifiers that contained Cyrillic letters changed. The numbers in the notes are unchanged; long dashes and arrows became ASCII.
- `results/make_tables.py` prints `-` instead of a long dash in empty table cells.
- `docs/RELATED_WORK.md` covers papers and engines next to the public projects. `docs/ARCHITECTURE.md` names the cause of the MTP divergence: the PyTorch generator on HIP splits the sequence by the number of compute units, so different cards draw different values from the same seed.
- The messages and comments of the standalone kernels in `kernels/` are in English; the GPU test that reads the verdicts matches the new strings. The error texts in `results/kv-concurrency.jsonl` are translated; keys and numbers are unchanged.
- The prompts in `bench/needle.py`, `bench/compat-prompts.py` and `bench/moe-speed2.py` are in English. The measurements in `results/` were taken with the earlier Ukrainian prompts, and the length in tokens is now different. The `needle_hits` limit of the GPU server check has to be confirmed again on the cards, and `--ctx` in that check adjusted: it counts characters, and the English filler probably gives fewer tokens than the 11,636 of the recorded run.

### Removed

- The Ukrainian perplexity text `tests/gpu/data/ppl-uk.txt`, its test and the limit `ppl_uk`. The English text `ppl-en.txt` and its limit are unchanged.

### Fixed

- KI-40: on a host with two CPU sockets and automatic NUMA balancing, a start could hang while a rank loaded the weights. `serve.sh` now binds the server to the NUMA node of the cards. Seen on 2 Dec 2026: one start without binding hung, three with binding worked (the last one through `--numa auto`).

## 0.1.0 - 2026-11-05

First public release. A patch against vLLM `c296851a7d`, with an installer, presets for five models, and all measurements.

### Added

**Tensor parallelism without P2P**

- All-reduce through shared host memory for two ranks: 17 µs against about 164 µs through RCCL at the decode size in a microbenchmark, and about +7 % decode with one stream on Qwen3.8-27B and Qwen3.5-9B. It also works inside captured CUDA graphs (`VLLM_ROCM_HOST_ALL_REDUCE`, on by default).
- `all_gather` and `reduce_scatter` built from all-reduce, because the RCCL versions return wrong data on this pair (`VLLM_ROCM_COLLECTIVES_VIA_ALLREDUCE`, on by default).
- Agreement of sampled tokens between TP ranks (`VLLM_ROCM_TP_SYNC_SAMPLED`).

**Platform**

- Detection of gfx10 in `vllm/platforms/rocm.py`, with tile sizes tuned for gfx1030.

**Kernels**

- W4A8 and W4A4 linear layers through `v_dot4` and `v_dot8`, W8A16 for unquantized layers, a matrix-vector kernel for `lm_head`.
- W4A16 kernel for up to 8 rows, which removed the loss of MTP with two streams (`skinny_int4_ext`, `VLLM_ROCM_SKINNY_EXT`, on by default).
- Native W4A16 kernel for MoE experts, with reproducible results by default (`VLLM_ROCM_MOE_RDNA2`).
- int4 KV cache with one scale per token and head, HIP decode attention and HIP prefill attention.
- Fused decode for Gated DeltaNet layers (`VLLM_ROCM_GDN_FAST_DECODE`).

**Operation**

- `scripts/kill-stuck-rank.sh --force` and `serve.sh --kill-stuck`: SIGKILL for a rank that survives SIGTERM, only if the kernel log can be read and has no page fault from it or on its card. Off by default.

**Three cards**

- Pipeline parallelism through host memory for cards without PCIe AtomicOps (`VLLM_PP_HOST_TRANSFER`).

**Tools**

- `install.sh`: installs at pinned versions and never uses `sudo`.
- `serve.sh`, `stop.sh`: start with retries, a driver check and a first test request; stop without SIGKILL.
- `scripts/`: `doctor.sh`, `gpu-health.sh`, `kill-stuck-rank.sh`, `download-model.sh`, `add-mtp-head.py`, `awq-to-ct.py`, `install-service.sh`, `smoke-test.py`.
- Presets for Qwen3.8-27B, Qwen3.5-9B, Qwen3.5-35B-A3B, Qwen3.6-35B-A3B and Gemma 4 26B-A4B.
- `bench/`: throughput matrix, all-reduce latency and correctness, long-context retrieval.
- `results/`: the measurement records and the generator of every table in the documentation.
- `tests/`: tests of the scripts and tables, with no GPUs needed.

### Fixed against upstream vLLM on this target

- MTP on hybrid models with TP=2: ranks accepted different draft counts under random sampling, which broke the recurrent state.
- `ROCM_ATTN` and the generic kernel branches being selected, because gfx10 belongs to no GPU family in the platform code.
- vLLM's skinny GEMM kernels return wrong results on gfx1030. They stay disabled for gfx10; the cause is not known.
- SIGKILL of workers at every stop (`VLLM_ROCM_NO_SIGKILL`, on by default).

### Known limits

See [docs/KNOWN_ISSUES.md](docs/KNOWN_ISSUES.md). The main ones: random faults at start or on the first request, a hang on a client abort during prefill with MTP, and no authentication in the server.
