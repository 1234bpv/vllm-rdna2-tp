"""MoE W4A16 kernel for gfx1030 against a float32 reference, through the method vLLM uses.

The path under test is `CompressedTensorsWNA16RDNA2MoEMethod`: weight repacking in
`process_weights_after_loading`, then `apply` (routing, the HIP kernel for gate/up
and for down, SiLU, weighted sum). The reference dequantizes the same int4 weights
and does the same in float32 with plain torch, one expert at a time.

Weights are synthetic; shapes follow the two MoE presets of the release at TP=2:
Qwen3.5/3.6-35B-A3B (hidden 2048, intermediate 512, 256 experts, top-8, group 128)
and Gemma 4 26B-A4B (hidden 2816, intermediate 704, 128 experts, top-8, group 32).
Symmetric weights use the synthesized zero point 8; asymmetric ones store the true
zero point, as compressed-tensors does.

Control: the same output against a reference whose zero points are shifted by one
must be far outside the limit. Without it a kernel that ignores zero points, or a
reference that repeats a kernel mistake, would pass unnoticed.

Prints one JSON object with the relative Frobenius error of every case.
"""

import json
import sys
from types import SimpleNamespace

import torch

DEVICE = "cuda"
SHAPES = {
    "qwen-35b-a3b": dict(hidden=2048, inter=512, experts=256, topk=8, group=128),
    "gemma-4-26b-a4b": dict(hidden=2816, inter=704, experts=128, topk=8, group=32),
}
ROWS = [1, 2, 3, 4, 8, 16, 64, 512]


def to_i32(x):
    x = x & 0xFFFFFFFF
    return torch.where(x >= 2 ** 31, x - 2 ** 32, x).to(torch.int32)


def pack_weights(q):
    """q [E, K, N] with values 0..15 -> [E, K/8, N] int32, q[8r+i] in bits 4i."""
    e, k, n = q.shape
    v = q.view(e, k // 8, 8, n).to(torch.int64)
    w = torch.zeros(e, k // 8, n, dtype=torch.int64, device=q.device)
    for i in range(8):
        w |= v[:, :, i] << (4 * i)
    return to_i32(w)


def pack_zero_points(zp):
    """zp [E, G, N] with values 0..15 -> [E, G, N/8] int32, column 8c+i in bits 4i."""
    e, g, n = zp.shape
    v = zp.view(e, g, n // 8, 8).to(torch.int64)
    w = torch.zeros(e, g, n // 8, dtype=torch.int64, device=zp.device)
    for i in range(8):
        w |= v[..., i] << (4 * i)
    return to_i32(w)


def make_weights(generator, shape, k, n, asymmetric):
    experts, group = shape["experts"], shape["group"]
    q = torch.randint(0, 16, (experts, k, n), dtype=torch.uint8, device=DEVICE, generator=generator)
    scale = (torch.rand(experts, k // group, n, device=DEVICE, generator=generator) * 0.02 + 0.005).half()
    if asymmetric:
        zp = torch.randint(0, 16, (experts, k // group, n), dtype=torch.uint8, device=DEVICE,
                           generator=generator)
    else:
        zp = torch.full((experts, k // group, n), 8, dtype=torch.uint8, device=DEVICE)
    return q, zp, scale


def dequantize(weights, expert, group, zp_shift=0):
    q, zp, scale = weights
    zero = (zp[expert].float() + zp_shift).repeat_interleave(group, dim=0)
    return (q[expert].float() - zero) * scale[expert].float().repeat_interleave(group, dim=0)


def reference(x, topk_weights, topk_ids, w13, w2, shape, zp_shift=0):
    rows = x.shape[0]
    out = torch.zeros(rows, shape["hidden"], dtype=torch.float32, device=DEVICE)
    flat_expert = topk_ids.reshape(-1)
    flat_token = torch.arange(rows, device=DEVICE).repeat_interleave(topk_ids.shape[1])
    flat_weight = topk_weights.reshape(-1).float()
    for expert in torch.unique(flat_expert).tolist():
        selected = (flat_expert == expert).nonzero().squeeze(1)
        token = flat_token[selected]
        gate_up = x.float()[token] @ dequantize(w13, expert, shape["group"], zp_shift)
        half = gate_up.shape[1] // 2
        hidden = torch.nn.functional.silu(gate_up[:, :half]) * gate_up[:, half:]
        y = hidden @ dequantize(w2, expert, shape["group"], zp_shift)
        out.index_add_(0, token, y * flat_weight[selected, None])
    return out


def make_method(symmetric, group):
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_wna16_rdna2 import (  # noqa: E501
        CompressedTensorsWNA16RDNA2MoEMethod,
    )

    method = object.__new__(CompressedTensorsWNA16RDNA2MoEMethod)
    method.symmetric = symmetric
    method.group_size = group
    return method


def make_layer(w13, w2, asymmetric, experts):
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation

    layer = SimpleNamespace(
        w13_weight_packed=pack_weights(w13[0]),
        w2_weight_packed=pack_weights(w2[0]),
        w13_weight_scale=w13[2].clone(),
        w2_weight_scale=w2[2].clone(),
        activation=MoEActivation.SILU,
        apply_router_weight_on_input=False,
        global_num_experts=experts,
        expert_map=None,
    )
    if asymmetric:
        layer.w13_weight_zero_point = pack_zero_points(w13[1])
        layer.w2_weight_zero_point = pack_zero_points(w2[1])
    return layer


def rel(got, want):
    return ((got.float() - want).norm() / want.norm()).item()


def run_shape(model, seed):
    shape = SHAPES[model]
    hidden, inter = shape["hidden"], shape["inter"] // 2   # one TP=2 rank
    cases = []
    for asymmetric in (False, True):
        generator = torch.Generator(device=DEVICE).manual_seed(seed * 100 + asymmetric)
        w13 = make_weights(generator, shape, hidden, 2 * inter, asymmetric)
        w2 = make_weights(generator, shape, inter, hidden, asymmetric)
        method = make_method(not asymmetric, shape["group"])
        layer = make_layer(w13, w2, asymmetric, shape["experts"])
        method.process_weights_after_loading(layer)
        for rows in ROWS:
            x = torch.randn(rows, hidden, device=DEVICE, generator=generator).half()
            scores = torch.rand(rows, shape["experts"], device=DEVICE, generator=generator)
            topk_ids = scores.topk(shape["topk"], dim=1).indices.to(torch.int32)
            topk_weights = torch.softmax(
                torch.rand(rows, shape["topk"], device=DEVICE, generator=generator), dim=1).float()
            want = reference(x, topk_weights, topk_ids, w13, w2, shape)
            got = method.apply(layer, x, topk_weights, topk_ids, None, None)
            torch.cuda.synchronize()
            entry = {
                "name": f"{model}_{'asym' if asymmetric else 'sym'}_rows{rows}",
                "seed": seed,
                "finite": bool(torch.isfinite(got).all()),
                "rel": rel(got, want),
            }
            if rows == 64:
                shifted = reference(x, topk_weights, topk_ids, w13, w2, shape, zp_shift=1)
                entry["control_rel_shifted_zero_point"] = rel(got, shifted)
            cases.append(entry)
        del w13, w2, layer
        torch.cuda.empty_cache()
    return cases


def main():
    seeds = [int(arg) for arg in sys.argv[1:]] or [1]
    cases = []
    for seed in seeds:
        for model in SHAPES:
            cases.extend(run_shape(model, seed))
    print(json.dumps({"device": torch.cuda.get_device_name(0), "cases": cases}))


if __name__ == "__main__":
    main()
