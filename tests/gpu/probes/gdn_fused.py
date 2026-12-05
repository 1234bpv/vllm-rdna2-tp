"""Fused Gated DeltaNet decode kernel against a float32 reference.

The reference below is written from the recurrence, not from the kernel:

    q = normalize(q) * scale,  k = normalize(k)
    decay = exp(-exp(A_log) * softplus(a + dt_bias)),  beta = sigmoid(b)
    S <- decay * S;  S <- S + outer((v - S k) * beta, k);  o = S q
    out = o * rsqrt(mean(o^2) + eps) * norm_weight * silu(gate)

A request reads its state from the slot of its last accepted token and writes the
state after token t to slot state_indices[request, t]. Slot 0 is the null slot.

Prints one JSON object: the relative L2 error of the output and of the stored
states for each case.
"""

import json
import sys

import torch
import torch.nn.functional as F

DIM = 128
EPS = 1e-5
DEVICE = "cuda"


def reference(mixed_qkv, a, b, a_log, dt_bias, state_indices, cu_seqlens, accepted, state,
              gate, norm_weight, key_heads, value_heads, scale):
    state = state.double().clone()
    out = torch.zeros(mixed_qkv.size(0), value_heads * DIM, dtype=torch.float64, device=DEVICE)
    repeat = value_heads // key_heads
    for request in range(state_indices.size(0)):
        first, last = int(cu_seqlens[request]), int(cu_seqlens[request + 1])
        s = state[int(state_indices[request, int(accepted[request]) - 1])].clone()
        for t, token in enumerate(range(first, last)):
            row = mixed_qkv[token].double()
            q = row[:key_heads * DIM].view(key_heads, DIM).repeat_interleave(repeat, 0)
            k = row[key_heads * DIM:2 * key_heads * DIM].view(key_heads, DIM).repeat_interleave(repeat, 0)
            v = row[2 * key_heads * DIM:].view(value_heads, DIM)
            q = q * torch.rsqrt((q * q).sum(-1, keepdim=True) + 1e-6) * scale
            k = k * torch.rsqrt((k * k).sum(-1, keepdim=True) + 1e-6)
            decay = torch.exp(-torch.exp(a_log.double()) * F.softplus(a[token].double() + dt_bias.double()))
            beta = torch.sigmoid(b[token].double())
            s = s * decay[:, None, None]
            delta = (v - torch.einsum("hvk,hk->hv", s, k)) * beta[:, None]
            s = s + torch.einsum("hv,hk->hvk", delta, k)
            o = torch.einsum("hvk,hk->hv", s, q)
            # The kernel rounds o to fp16 before the norm; the reference does not.
            o = o * torch.rsqrt((o * o).mean(-1, keepdim=True) + EPS)
            o = o * norm_weight.double()[None, :] * F.silu(gate[token].double())
            out[token] = o.reshape(-1)
            state[int(state_indices[request, t])] = s
    return out, state


def rel(got, want):
    return (torch.linalg.norm(got.double() - want) / torch.linalg.norm(want)).item()


def case(name, key_heads, value_heads, tokens_per_request, seed):
    from vllm.model_executor.kernels.gdn_fused import fused_gdn_decode_post_conv_mtp

    generator = torch.Generator(device=DEVICE).manual_seed(seed)

    def randn(*shape, dtype=torch.float16, mul=1.0):
        return (torch.randn(*shape, generator=generator, device=DEVICE) * mul).to(dtype)

    requests = len(tokens_per_request)
    width = max(tokens_per_request)
    total = sum(tokens_per_request)
    slots = 1 + requests * (width + 1)
    scale = DIM ** -0.5

    mixed_qkv = randn(total, 2 * key_heads * DIM + value_heads * DIM, mul=0.5)
    a = randn(total, value_heads)
    b = randn(total, value_heads)
    a_log = randn(value_heads, dtype=torch.float32)
    dt_bias = randn(value_heads, dtype=torch.float32)
    gate = randn(total, value_heads, DIM, mul=0.5)
    norm_weight = torch.rand(DIM, generator=generator, device=DEVICE) + 0.5
    state = randn(slots, value_heads, DIM, DIM, dtype=torch.float32, mul=0.1)
    state[0] = 0

    # Each request owns width + 1 slots: its tokens write to the first ones, and it
    # reads from the slot of its last accepted token, here always the first.
    state_indices = torch.zeros(requests, width, dtype=torch.int32, device=DEVICE)
    for request in range(requests):
        for t in range(tokens_per_request[request]):
            state_indices[request, t] = 1 + request * (width + 1) + t
    cu = [0]
    for count in tokens_per_request:
        cu.append(cu[-1] + count)
    cu_seqlens = torch.tensor(cu, dtype=torch.int32, device=DEVICE)
    accepted = torch.ones(requests, dtype=torch.int32, device=DEVICE)

    want_out, want_state = reference(mixed_qkv, a, b, a_log, dt_bias, state_indices, cu_seqlens,
                                     accepted, state, gate, norm_weight, key_heads, value_heads, scale)
    got_state = state.clone()
    got_out = fused_gdn_decode_post_conv_mtp(mixed_qkv, a, b, a_log, dt_bias, state_indices,
                                             cu_seqlens, accepted, got_state, gate, norm_weight,
                                             None, scale, EPS)
    torch.cuda.synchronize()
    written = state_indices[state_indices > 0].long()
    untouched = torch.ones(slots, dtype=torch.bool, device=DEVICE)
    untouched[written] = False
    return {
        "name": name,
        "seed": seed,
        "finite": bool(torch.isfinite(got_out).all() and torch.isfinite(got_state).all()),
        "out_rel": rel(got_out.reshape(total, -1), want_out),
        "state_rel": rel(got_state[written], want_state[written]),
        # Slots that no token writes to must keep their bytes.
        "other_slots_unchanged": bool(torch.equal(got_state[untouched], state[untouched])),
    }


def main():
    seeds = [int(arg) for arg in sys.argv[1:]] or [1]
    cases = []
    for seed in seeds:
        cases.append(case("qwen27b_rank_h8_v24_decode_4_requests", 8, 24, [1, 1, 1, 1], seed))
        cases.append(case("h16_v32_decode_1_request", 16, 32, [1], seed))
        cases.append(case("h8_v16_mtp_3_tokens", 8, 16, [3, 3], seed))
        cases.append(case("h8_v16_mixed_1_to_8_tokens", 8, 16, [1, 2, 4, 8], seed))
    print(json.dumps({"device": torch.cuda.get_device_name(0), "cases": cases}))


if __name__ == "__main__":
    main()
