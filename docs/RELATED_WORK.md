# Related work

Other public projects that run LLMs on gfx1030 or that exchange data through host memory. This list comes from searches in November and December 2026, and it may be incomplete.

**The numbers are self-reported by each project and were not reproduced here.** Conditions differ. In particular, the PRO V620 has the same chip as the tested cards, but 32 GB of memory and 72 CUs, while the RX 6800 has 16 GB and 60 CUs.

| Project | What it is | Kernels without matrix units | TP without P2P through the host | Reported results |
|---|---|---|---|---|
| [opengfx1030/vllm-rdna](https://github.com/opengfx1030/vllm-rdna) | Fork of vLLM v0.31.0 for the PRO V620. The closest project | Yes: W4A16 through `v_dot2_f32_f16`, optional W4A8 through `sdot4` | No: its push all-reduce requires P2P. With `P2P=0` it uses the stock RCCL path | With MTP, one stream: 81.74 and 96.45 tokens/s per request (model not named in the part that was checked). In [a vLLM issue comment](https://github.com/vllm-project/vllm/issues/38107): a model named only "27B", INT4 weights, TP=2, MTP, on Radeon PRO V620: 45.0 tokens/s |
| [exaroot/gfx1030-vllm-rdna2-extras](https://hub.docker.com/r/exaroot/gfx1030-vllm-rdna2-extras) | Docker image of vLLM for gfx1030 | Yes: W4A16 | No: usual TP=2 | Qwen3.8-27B AWQ, 2 × V620: TP=1 17.2, TP=2 28.5 tokens/s |
| [darkkernel/vllm-gfx1030](https://hub.docker.com/r/darkkernel/vllm-gfx1030) | Docker image of vLLM 0.19.1 for gfx1030 | No | No | None |
| [sebastianmechno-sys/vllm-rocm-windows-rdna2](https://github.com/sebastianmechno-sys/vllm-rocm-windows-rdna2) | vLLM on Windows, RX 6750 XT (gfx1031) | W4 GEMV, technique not checked | No | 4B model: 59.4 tokens/s |
| [stew675/llama-cpp-rdna-boosts](https://github.com/stew675/llama-cpp-rdna-boosts) | llama.cpp patches, gfx1030 described as best effort | K-quant kernels | No: its host-staged block targets RDNA4 | [Qwen3.8-27B Q6_K_XL, V620](https://github.com/stew675/llama-cpp-rdna-boosts/pull/165): pp1024 478.1, tg128 18.12 tokens/s |
| [tuandat3019/rdna2-llamacpp-optimizations](https://github.com/tuandat3019/rdna2-llamacpp-optimizations) | llama.cpp on Windows, RX 6800 + RX 6600 | No | Reports TP without P2P on Windows as unusable, TG 4.11 tokens/s | RX 6800, Qwen3.8-27B IQ4_XS: 117.07 tokens/s at 8K, with MTP |
| [Kmic-68/llama.cpp, PR 12](https://github.com/Kmic-68/llama.cpp/pull/12) | The closest method: exchange through a host flag without P2P, but on NVIDIA P100 with CUDA | | Yes, on other hardware and another engine | pp512 +20 %, tg256 +2 % |
| [warpfront/hipfire](https://github.com/warpfront/hipfire) | Own engine in Rust. RDNA2 marked as unvalidated | | No | RDNA3 and RDNA4 only |

**Papers and engines.** The descriptions come from the publications themselves; nothing was reproduced here.

- **Exchange through host memory.** llama.cpp has had an all-reduce for TP on two GPUs without NVLink since May 2026 ([PR 22299](https://github.com/ggml-org/llama.cpp/pull/22299)): one kernel passes the data through pinned host memory and waits on a flag there. Since September 2026 it is also enabled for ROCm ([PR 27825](https://github.com/ggml-org/llama.cpp/pull/27825)). There the exchange number is a kernel argument; here it is stored in memory, so that the kernel can be replayed inside a captured HIP graph. [HFReduce](https://arxiv.org/abs/2408.14158) copies data to host memory and sums it on the CPU, for training on PCIe A100 nodes. [CoMoE](https://arxiv.org/abs/2610.09424) routes the token exchanges of MoE expert parallelism through host memory on 8 × RTX 5090 without P2P. This is not the dense all-reduce of tensor parallelism.
- **Cheaper all-reduce.** [Flash Communication](https://arxiv.org/abs/2412.04964) and [Echo](https://arxiv.org/abs/2610.14277) compress the messages, [SiFAR](https://arxiv.org/abs/2607.08973) removes separate synchronization with double buffers, and [SCIN](https://arxiv.org/abs/2603.28239) moves the summation into the switch. They are designed for GPUs with NVLink or P2P over PCIe.
- **Kernels for 4-bit weights.** [QServe](https://arxiv.org/abs/2405.04532) (W4A8 with a 4-bit KV cache), [LiquidGEMM](https://arxiv.org/abs/2509.01229) (W4A8) and [COMET](https://arxiv.org/abs/2410.12168) (W4A4) use the tensor units of NVIDIA GPUs. [T-MAC](https://arxiv.org/abs/2407.00088) uses lookup tables on CPUs.
- **Speculative decoding of hybrid models.** Rejected draft tokens cannot simply be dropped from a recurrent state: [SGLang](https://pytorch.org/blog/hybrid-models-meet-sglang-more-than-full-attention/), [TreeWY](https://arxiv.org/abs/2608.20961) and [HybridSpec](https://arxiv.org/abs/2611.04055) keep copies or snapshots of it. Known defects ([transformers PR 45513](https://github.com/huggingface/transformers/pull/45513), [vLLM PR 51508](https://github.com/vllm-project/vllm/pull/51508)) concern one process. [vLLM PR 44698](https://github.com/vllm-project/vllm/pull/44698) deals with ranks under pipeline parallelism that do not receive the number of accepted tokens, and [vLLM PR 49027](https://github.com/vllm-project/vllm/pull/49027) with TP ranks that disagree on running the draft head near the window limit. The defect described in [ARCHITECTURE.md](ARCHITECTURE.md) is a divergence of the recurrent state between TP ranks caused by the random generator.
- **Performance models.** The performance analysis of this project builds on the [roofline model](https://doi.org/10.1145/1498765.1498785), applied to LLM inference in [this survey](https://arxiv.org/abs/2402.16363), and adds the cost of exchanges under TP.
- **TP on consumer AMD cards.** [dual-radeon-vllm](https://github.com/cadamcat/dual-radeon-vllm) runs vLLM with TP=2 on two RDNA3 cards without P2P over the standard RCCL. [ALU](https://github.com/FaisalBiyari/ALU), a set of vLLM kernels for gfx1030, requires P2P for TP by default.

No papers about LLMs on RDNA2 were found on arXiv or through web search of ACM and IEEE; dblp and the ACM and IEEE sites could not be searched directly.

**Upstream.** [vLLM PR 52391](https://github.com/vllm-project/vllm/pull/52391) proposed RDNA2 work and was closed by its author without merge and without a review by the code owners, so it says nothing about the view of vLLM on this target.

**ROCm.** AMD lists gfx1030 only as W6800 and V620.

## What is different here

The combination of tensor parallelism in vLLM with an own all-reduce through host memory on cards without P2P. If your cards have P2P access, for example PRO V620 in one server, look at `opengfx1030/vllm-rdna` first.

No comparison with these projects was measured, so no claim is made about which one is faster or who did what first.
