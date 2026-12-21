# Cost of a PP=3 microbatch by HIP correlation

The source is three profiles `logs/profile-e5.2b-2026-09-26`, 30 steps each
(20 with one request, 10 with two). Reproduction command:

```bash
~/vllm-env/bin/python tests/tools/decode_step_breakdown.py \
  logs/profile-e5.2b-2026-09-26 \
  --output logs/e5.2-correlated-2026-09-27.json
```

Graph kernels are tied to `hipGraphLaunch` by `correlation`, and the launch
to the CPU annotation of the step. This accounts for asynchronous kernels that end after
the CPU annotation, and does not mix in foreign operations through an arbitrary widening of the window.
A separate CPU test checks exactly this case. The numbers below concern
the forward graph; copies outside the graph and lm_head are not included here.

| Stage | Requests in step | All graph kernels, ms | Linear, ms | Attention + reduction, ms | Other, ms |
|---|---:|---:|---:|---:|---:|
| 0 | 1 | 19.757 | 11.492 | 7.031 | 1.234 |
| 0 | 2 | 29.985 | 14.952 | 13.488 | 1.545 |
| 1 | 1 | 18.736 | 11.676 | 5.965 | 1.095 |
| 1 | 2 | 27.694 | 15.092 | 11.246 | 1.356 |
| 2 | 1 | 20.721 | 11.317 | 8.315 | 1.089 |
| 2 | 2 | 32.047 | 14.688 | 16.012 | 1.347 |

Thus ≈30 ms of kernels with two requests is broken down as: about 15 ms of linear
operations, 11-16 ms of attention and 1.3-1.5 ms of the rest. Going from one request
to two adds mostly attention (5.3-7.7 ms) and linear operations (3.4 ms).

Norms and activations take 0.38-0.57 ms per graph; GDN - 0.28-0.45 ms.
These GPU times alone are not enough to justify ≥10% end-to-end
gain from fusing small operations. E6.2 still needs a short
TP profile and a breakdown by layer type; fusion is not implemented for now.

## Limits of the time model

The mean time of `hipGraphLaunch` is 23-27 ms; from the start of the first to the end
of the last kernel of the corresponding graph it is 31-43 ms. Therefore the earlier wording
"graph launch is effectively synchronous" was too strong: the call is expensive,
but it does not cover all the GPU work of the graph. These intervals overlap,
and CPU launch time cannot be added to GPU time as independent components.

A simple model was checked: the mean time by microbatch size from the first
15 steps predicts the last 15. The errors for the total time of graph kernels:
−0.91 / −0.08 / −0.13% on stages 0/1/2. For the CPU step:
−5.94 / −4.67 / −4.83%; for the period between step starts:
−5.62 / −4.62 / −2.50%. The GPU component is stable, but the full model still
does not fit within 5% on stage 0. **Ts7 is not fully closed.**

This is a check inside a profiled run. It does not transfer
its absolute times to normal operation: the profiler noticeably slows down
this server. Engine waiting time and microbatch round trip remain
separate components that the kernel list alone does not explain.
