"""Linear layers with 4-bit weights against a float64 reference, at production shapes.

Two paths of `rdna_hybrid_w4a16.py`, called through the custom ops the layer uses:

- W4A16 (`rdna_hybrid_w4a16_apply`): fp16 activations. With 1 to 8 rows this is the
  HIP kernel `skinny_int4_ext`, the decode path; with more rows the Triton kernel.
- W4A8 (`w4a8_apply`): activations rounded to 8 signed bits per group of 128, then
  the integer product. It starts at `VLLM_ROCM_W4A8` rows (256 in the presets), so
  it is the prompt-processing path.

The reference multiplies the unrounded activations by the dequantized weights in
float64. The W4A16 error is therefore the error of the kernel; the W4A8 error also
contains the rounding of the activations, which is the larger part of it.

Shapes: the MLP of Qwen3.8-27B as one TP=2 rank holds it (5120 -> 8704 and
8704 -> 5120), group 128, asymmetric zero points. Prints one JSON object.
"""

import json
import os
import sys

os.environ.setdefault("VLLM_ROCM_W4A8", "256")

import torch  # noqa: E402

import vllm.model_executor.kernels.linear.mixed_precision.rdna_hybrid_w4a16 as hybrid  # noqa: E402
from vllm.utils.platform_utils import num_compute_units  # noqa: E402

DEVICE = "cuda"
GROUP = 128


def reference(x, w, scale, zero):
    weight = (w.double() - zero.double().repeat_interleave(GROUP, dim=1)) \
        * scale.double().repeat_interleave(GROUP, dim=1)
    return x.double() @ weight.T


def rel(got, want):
    return (torch.linalg.norm(got.double() - want) / torch.linalg.norm(want)).item()


def make_layer(generator, k, n):
    w = torch.randint(0, 16, (n, k), device=DEVICE, dtype=torch.int32, generator=generator)
    scale = (0.002 + 0.01 * torch.rand(n, k // GROUP, device=DEVICE, generator=generator)).half()
    zero = torch.randint(0, 16, (n, k // GROUP), device=DEVICE, generator=generator).half()
    packed = hybrid.pack_int4_exllama_shuffle(w).view(torch.int8)
    return w, scale, zero, packed


def run(seed):
    generator = torch.Generator(device=DEVICE).manual_seed(seed)
    cu = num_compute_units()
    cases = []
    for k, n in ((5120, 8704), (8704, 5120)):
        w, scale, zero, packed = make_layer(generator, k, n)
        for rows in (1, 2, 3, 4, 5, 8, 9, 64):
            x = torch.randn(rows, k, device=DEVICE, generator=generator).half()
            want = reference(x, w, scale, zero)
            got = torch.ops.vllm.rdna_hybrid_w4a16_apply(x, packed, scale, zero, None, cu, GROUP)
            torch.cuda.synchronize()
            cases.append({"name": f"w4a16_{k}to{n}_rows{rows}", "path": "w4a16", "seed": seed,
                          "finite": bool(torch.isfinite(got).all()), "rel": rel(got, want)})
        for rows in (256, 2048):
            x = torch.randn(rows, k, device=DEVICE, generator=generator).half()
            want = reference(x, w, scale, zero)
            got = torch.ops.vllm.w4a8_apply(x, packed, scale, zero, cu, GROUP)
            fp16 = torch.ops.vllm.rdna_hybrid_w4a16_apply(x, packed, scale, zero, None, cu, GROUP)
            torch.cuda.synchronize()
            cases.append({"name": f"w4a8_{k}to{n}_rows{rows}", "path": "w4a8", "seed": seed,
                          "finite": bool(torch.isfinite(got).all()), "rel": rel(got, want),
                          "w4a16_rel_same_input": rel(fp16, want),
                          # The integer path really ran: its result differs from fp16.
                          "differs_from_w4a16": not torch.equal(got, fp16)})
        del w, scale, zero, packed
        torch.cuda.empty_cache()
    return cases


def main():
    seeds = [int(arg) for arg in sys.argv[1:]] or [1]
    cases = []
    for seed in seeds:
        cases.extend(run(seed))
    print(json.dumps({"device": torch.cuda.get_device_name(0),
                      "w4a8_threshold": int(os.environ["VLLM_ROCM_W4A8"]), "cases": cases}))


if __name__ == "__main__":
    main()
