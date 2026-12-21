# Qwen3.6-35B-A3B: configuration for an agent session - summary of the 06.10 plan (07.10.2026)

**Question.** With what configuration to run vLLM with Qwen3.6-35B-A3B on two RX 6800/6800 XT cards and what it costs
in quality. Plan - `work/plans/plan-qwen36-quality-speed-2026-10-06.md` (progress, incidents, raw numbers).
**Conclusion.** vLLM, CT-INT4 + W8A16, TP=2, MTP 2 drafts, int4-KV, window 262144 - `configs/q36-session-up.sh`.
Verified end to end 07.10 04:37-05:01. **Current.**

Tools: tree `src/vllm-w8`@2439264a0b, llama.cpp 058df67, ROCm 7.2.4, cards 04 and 07 (0B not used).
Speed instrument - `tests/tools/kv-concurrency.py` (output 256, random tokens; for MTP the absolute numbers are inflated,
compare only within one table). The repeat tolerance on an unchanged configuration was not taken - do not interpret differences smaller than
≈ 5 %.

## 1. Speed (total decode, tok/s)

| point | vLLM spec0, 131k (E0) | vLLM MTP, 131k (E0) | vLLM MTP int4-KV, 262k (E1) | vLLM MTP int8-KV, 262k (E1) | llama.cpp Q5_K_M q8-KV, 262k, without MTP (E3) |
|---|---:|---:|---:|---:|---:|
| 300 × 1 | 65.7 | 96.2 | 102.9 | 105.4 | 58.6 |
| 300 × 4 | 206.1 | 236.1 | 218.9 | 200.0 | 140.6 |
| 32 thousand × 1 | 64.0 | 124.6 | 126.0 | 105.8 | 38.8 |
| 32 thousand × 2 | 114.7 | 167.8 | 174.7 | 123.6 | 60.2 |
| 125 thousand × 1 | 60.8 | 115.9 | 118.6 | 52.2 | 20.3 |
| 125 thousand × 2 | 101.4 | 136.5 | 132.3 | 43.6 | 28.2 |
| "GPU KV cache size", tokens | 739 380 | 542 161 | 634 664 | 353 324 | - |

* **MTP** (E0): on single-stream long segments decode ×1.9; on the agent suite with 4 clients wall time
  −5.6 % (189.8 -> 179.1 s). Share of accepted drafts - 76.7 % (E0); in the final check - 58 827 / 80 416 = 73.2 %.
* **int8-KV** is 2.3-3 times slower at 125 thousand: HIP attention kernels exist only for int4-KV, int8 goes through generic Triton.
  This is the absence of a kernel, not a flaw.
* **llama.cpp** is three to four times slower on long context. The branch with MTP at 262k was not brought up (KV cache
  of the draft - OOM 512 MiB). The repeat at 131k was cancelled on the human's instruction (07.10 ≈ 03:40).
* **A third card** in vLLM is possible only with a pipeline (PP=3: decode ×0.5-0.73, MTP does not start with PP). Hence TP=2.

## 2. Quality: KLD to Q6_K (E2a, E1c)

Corpus 54 696 tokens (ua 13, en 8, code 5 portions × 1023 positions), reference AesSedai Q6_K (llama.cpp). Instrument -
`tests/tools/kld-cross-engine.py`, top-20 of the candidate + pooled tail (a lower bound: on Q5_K_M it gives 83 % of the exact KLD).

| candidate | KLD all | ua | en | code | top-1 all | top-1 ua | 99.9 % |
|---|---:|---:|---:|---:|---:|---:|---:|
| GGUF Q5_K_M (AesSedai) | 0.0090 | 0.0121 | 0.0064 | 0.0050 | 96.1 % | 94.4 % | 0.44 |
| vLLM CT-INT4 + W8A16, int8-KV | 0.0216 | 0.0282 | 0.0165 | 0.0125 | 94.2 % | 92.0 % | 1.03 |
| vLLM CT-INT4 + W8A16, **int4-KV** | 0.0271 | 0.0349 | 0.0210 | 0.0163 | 93.3 % | 90.8 % | 1.18 |

* Exact KLD of Q5_K_M to Q6_K by llama-perplexity - 0.0108; PPL Q6_K 4.2878, Q5_K_M 4.2958.
* Our configuration loses about three times more than Q5_K_M. The share of int4-KV in this is about a quarter
  (0.0271 against 0.0216). The rest is 4-bit experts with group 32 and the difference of engines. Because of the engine difference
  the vLLM rows are an upper estimate.
* Ukrainian suffers twice as much as code in all candidates.
* ⚠️ **Instrument flaw, fixed 07.10.** The `llama-perplexity` compression writes everything below max − 16 as one floor value
  instead of −∞. On a vocabulary of 248 320 tokens this is an artificial mass ≈ 0.027, and the first run gave vLLM KLD 0.095 - all of it in the tail
  bucket. Between two llama.cpp files the floor cancels out, so E2a was not affected (0.0088 -> 0.0090). Now
  `row_logprobs(floor=False)` removes the floor for the distribution and keeps it for the NLL of the true token.
* ΔNLL in the vLLM rows is negative (−0.011…−0.015): the model is "more confident" than the reference. This looks like a difference of engines
  (fp16 logits, a different computation template), not a quality gain. Do not interpret.
* **E4 is not launched.** The advantage of 5 bits exists (KLD ×3), but an MoE kernel for 5-8-bit experts is a separate human decision.
  The price: a third card only via a pipeline, that is without MTP, and that is ×0.5 of decode. The data for the decision are here.

## 3. Quality: long context and tasks

* **"Needle"** (`tests/needle.py`, int4-KV, MTP, greedy): 119 444 tokens - **16/16**; 199 158 tokens - **7/7**.
  The eighth request was cut off by the measurement script's time limit, not by the model.
* **Agent suite** `tests/agentnyj` (18 tasks, 4 clients) on the final configuration - **18/18, 172.6 s**.
* **Suite `quality-2026-09`** on the final configuration (`output/q36-session`, 9 responses, 0 request errors).
  Objective checks (`logs/q36-quality-objective.log`):

| check | Qwen3.6 (q36-session) | Qwen3.8-27B AWQ (production) | Sonnet 5 |
|---|---|---|---|
| UTF-8 decoder, 1256 cases | **looping** (limit 180 s) | 1256 mismatches (AttributeError) | 0 mismatches |
| TTLCache: tests catch the flaw / fix passes | **no / no** | yes / 2 of 3 | yes / yes |
| performance roof: 4 numbers of 4 | 3 (7.43 ms is missing) | 4 | 4 |
| ballad: form and words | 2 of 3 (one cut off) | 2 of 3 | 1 of 1 |
| story: length and forbidden words | 3 of 3 | 0 of 3 | 0 of 1 (604 words, "boitsia" ("is afraid")) |

  Blind review of task1-task2 (`agy`, read-only; keys - `tests/quality-2026-09/keys/q36-task*.txt`), mean
  score out of 10:

| | ballad | story |
|---|---:|---:|
| Qwen3.6 | 2.0 (3, 0, 3) | **4.7** (6, 6, 2) |
| Qwen3.8-27B AWQ | 2.3 (2, 4, 1) | 2.3 (4, 1, 2) |
| Sonnet 5 | **8** | 5 |

  The reviewer faults Qwen3.6 for calques and broken rhyme. The Qwen3.6 stories are the only ones where all formal
  conditions are met. Ballad task1-1 is cut off: thinking exhausted the budget of 6160 tokens, and the response came down to one line.
  This is a flaw of behaviour at the thinking limit, not of the engine.

**The plan goal checked item by item:**
1. Decode no lower than in the island (spec0), and higher with MTP - **met** (×1.9 at 32 and 125 thousand × 1).
2. Quality no worse than in the island - **impossible to check**: the quality suite and the "needle" were not run in the island.
   Instead - a comparison with the production 27B: Qwen3.6 is no worse on literary texts and the agent suite, weaker
   on two programming tasks (UTF-8, TTLCache).
3. The gap from 5-6-bit GGUF - **measured**: KLD ×3 to Q5_K_M.

Cancelled by the human: llama.cpp with MTP and the quality suite on llama.cpp. The full KLD cycle E2 with `pair-ppl.py` was replaced
by KLD on common identifiers.

## 4. Final configuration and what was verified in it

`bash configs/q36-session-up.sh` -> `http://<server-address>:8100`, name `qwen3.8-27b`, that is, the router and
`the local client` work without changes. Stop - `vllm-off`. End-to-end check `tests/tools/q36-session-check.sh`
(`logs/q36-session-check.status`): bring-up on the first attempt (≈ 7 min), KV cache 655 360 tokens; agent suite 18/18;
quality suite without errors; lines with flaws in the log 0; `vllm-off` clean, gpu-health 0.

⚠️ Known limitations:
* With MTP vLLM does not build the `min_p` processor, so the router's floor 0.05 silently does not act.
* The start sometimes fails with illegal memory access in TP0 (≈ 1 of 3-4). The script itself frees the cards and tries a second time.
* Requests with `thinking_token_budget`: thinking limit = budget + phrase + grace 2048. Trial requests with budget 256 and
  `max_tokens` 2048 did not reach an answer: the limit does not fit into `max_tokens`, so this is a flaw of the probe, not of the engine. On
  the quality suite the phrase fired 8 times out of 9, each time with an answer after the thinking.
