"""Matrix-vector kernels of `lm_head` against float64 references.

`rdna2_matvec` multiplies fp16 activations by fp16 weights; `rdna2_matvec_int8`
multiplies them by int8 weights with one scale per row and returns float32. Both
accumulate in float32. The references use the same stored weights (the fp16 values,
or int8 * scale), so the error measured here is the error of the kernel alone,
not of the 8-bit rounding of the weights. That rounding is reported separately
as `quant_rel`: the int8 result against the result with the original weights.

Shapes: the hidden size and half the vocabulary of Qwen3.8-27B as one TP rank
holds them (124160 x 5120), a row count that is not a multiple of the tile, and
every row count from 1 to 16. Prints one JSON object.
"""

import json
import sys

import torch

from vllm.model_executor.layers.rdna2_matvec import rdna2_matvec, rdna2_matvec_int8
from vllm.model_executor.layers.w8a16_skinny import quantize_w8

DEVICE = "cuda"


def rel(got, want):
    return (torch.linalg.norm(got.double() - want) / torch.linalg.norm(want)).item()


def reference(x, weight):
    # In chunks: a float64 copy of 124160 x 5120 at once would take 5 GiB.
    parts = [x.double() @ weight[i:i + 16384].double().T for i in range(0, weight.size(0), 16384)]
    return torch.cat(parts, dim=1)


def case(rows_out, hidden, n, seed):
    generator = torch.Generator(device=DEVICE).manual_seed(seed)
    weight = (torch.randn(rows_out, hidden, generator=generator, device=DEVICE) * 0.02).half()
    x = torch.randn(n, hidden, generator=generator, device=DEVICE).half()
    weight_int8, scale = quantize_w8(weight)

    want = reference(x, weight)
    got = rdna2_matvec(x, weight)
    dequant = weight_int8.float() * scale.float()[:, None]
    want_int8 = reference(x, dequant)
    got_int8 = rdna2_matvec_int8(x, weight_int8, scale.float())
    torch.cuda.synchronize()
    return {
        "name": f"{rows_out}x{hidden}_n{n}",
        "seed": seed,
        "finite": bool(torch.isfinite(got).all() and torch.isfinite(got_int8).all()),
        "fp16_rel": rel(got, want),
        "int8_rel": rel(got_int8, want_int8),
        "quant_rel": rel(got_int8, want),
        "int8_dtype": str(got_int8.dtype),
    }


def main():
    seeds = [int(arg) for arg in sys.argv[1:]] or [1]
    cases = []
    for seed in seeds:
        for n in range(1, 17):
            cases.append(case(124160, 5120, n, seed))
        for n in (1, 3, 8):
            cases.append(case(1031, 2064, n, seed))
    print(json.dumps({"device": torch.cuda.get_device_name(0), "cases": cases}))


if __name__ == "__main__":
    main()
