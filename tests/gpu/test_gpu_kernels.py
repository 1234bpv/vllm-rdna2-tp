"""The HIP and Triton kernels of the patch against float64 references, on one card.

Each test runs a probe from `probes/` in the installed venv. A probe builds random
inputs of production shapes, runs the kernel through the entry point the server
uses, computes the same thing with plain torch in float64, and prints the errors.
The test compares them with the limits below.

Where the limits come from. Every probe was run with ten seeds on the reference
machine; the largest error of those runs is written next to each limit. A limit
is about twice that largest error, rounded up: wide enough for another seed or
card, far below what a wrong kernel gives. The controls show the scale of "wrong":
a zero point shifted by one in the MoE reference moves the error to 53-90 %.
Each run of this file uses three seeds.
"""

import unittest

import _gpu

PROBE_LIMIT_S = 1800
SEEDS = ["1", "2", "3"]

# Relative L2 (Frobenius) error against the float64 reference, unless said otherwise.
# In the comments: the largest value over ten seeds on an RX 6800, 2 Dec 2026.
LIMITS = {
    "gdn_out": 6e-4,            # 3.07e-4: fp16 output of the fused Gated DeltaNet step
    "gdn_state": 2e-7,          # 7.74e-8: float32 recurrent state written back
    "matvec_fp16": 5e-4,        # 2.17e-4: lm_head, fp16 weights, fp16 result
    "matvec_int8": 3e-7,        # 1.28e-7: lm_head, int8 weights, float32 result
    "matvec_int8_quant": 2e-2,  # 8.84e-3: the same against the unrounded weights
    "moe": 1.2e-3,              # 5.62e-4: routed experts, W4A16
    "moe_control_min": 0.1,     # 0.533 at least: a shifted zero point must be this far off
    "w4a16": 5e-4,              # 2.12e-4: linear layer, fp16 activations, 1 to 64 rows
    "w4a8": 1.3e-2,             # 6.51e-3: linear layer, 8-bit activations, 256 and 2048 rows
    # Decode attention over the int4 cache. Against the original keys and values the
    # error is the 4-bit rounding of random Gaussian data, the same for both kernels
    # (0.104 to 0.163 over all cases, 0.178 for the worst single sequence), so that
    # number cannot tell a slightly wrong kernel from a right one. The sharp limits
    # are the two below it: HIP against Triton on the same cache.
    "attn_worst_sequence": 0.25,   # 0.178
    "attn_hip_vs_triton": 1e-3,    # 3.49e-4
    "attn_hip_over_triton": (1.1, 1e-3),   # hip <= triton * 1.1 + 1e-3, as in the patch tests
}


class KernelTest(_gpu.GpuTest):

    def cases(self, probe):
        report = self.probe(probe, SEEDS, timeout=PROBE_LIMIT_S)
        self.assertTrue(report["cases"], "the probe returned no cases")
        for case in report["cases"]:
            self.assertTrue(case["finite"], f"not finite: {case}")
        return report["cases"]

    def worst(self, check, cases, field, limit):
        """Largest value of field over the cases, recorded and compared with limit."""
        entry = max(cases, key=lambda case: case[field])
        self.check_at_most(check, field, entry[field], limit, worst_case=entry["name"],
                           seed=entry["seed"], cases=len(cases))

    def test_fused_gdn_decode_matches_the_recurrence(self):
        cases = self.cases("gdn_fused")
        for case in cases:
            self.assertTrue(case["other_slots_unchanged"],
                            f"the kernel wrote to a state slot of no token: {case}")
        self.worst("gdn-fused", cases, "out_rel", LIMITS["gdn_out"])
        self.worst("gdn-fused", cases, "state_rel", LIMITS["gdn_state"])

    def test_lm_head_matvec_fp16_and_int8(self):
        cases = self.cases("lmhead_matvec")
        for case in cases:
            self.assertEqual(case["int8_dtype"], "torch.float32", case)
        self.worst("lm-head-matvec", cases, "fp16_rel", LIMITS["matvec_fp16"])
        self.worst("lm-head-matvec", cases, "int8_rel", LIMITS["matvec_int8"])
        self.worst("lm-head-matvec", cases, "quant_rel", LIMITS["matvec_int8_quant"])

    def test_moe_w4a16_matches_dequantized_experts(self):
        cases = self.cases("moe_w4a16")
        self.worst("moe-w4a16", cases, "rel", LIMITS["moe"])
        controls = [case["control_rel_shifted_zero_point"] for case in cases
                    if "control_rel_shifted_zero_point" in case]
        self.assertTrue(controls, "no control case ran")
        _gpu.record("moe-w4a16", {"name": "control: shifted zero point, smallest error",
                                  "value": min(controls), "at_least": LIMITS["moe_control_min"],
                                  "ok": min(controls) >= LIMITS["moe_control_min"]})
        self.assertGreaterEqual(min(controls), LIMITS["moe_control_min"],
                                "the check cannot tell a shifted zero point from a right one")

    def test_linear_w4a16_decode_and_small_batches(self):
        cases = [case for case in self.cases("w4_linear") if case["path"] == "w4a16"]
        self.worst("linear-w4a16", cases, "rel", LIMITS["w4a16"])

    def test_linear_w4a8_prompt_processing(self):
        cases = [case for case in self.cases("w4_linear") if case["path"] == "w4a8"]
        for case in cases:
            self.assertTrue(case["differs_from_w4a16"],
                            f"the W4A8 result equals W4A16 bit for bit, so W4A8 did not run: {case}")
        self.worst("linear-w4a8", cases, "rel", LIMITS["w4a8"])

    def test_int4_decode_attention_hip_kernel(self):
        cases = self.cases("int4_decode_attn")
        factor, margin = LIMITS["attn_hip_over_triton"]
        for case in cases:
            self.assertTrue(case["hip_launched"], f"the HIP kernel did not run: {case}")
            self.assertTrue(case["triton_did_not_use_hip"], f"the Triton run used HIP: {case}")
            self.assertLessEqual(case["hip_rel"], case["triton_rel"] * factor + margin, case)
        self.worst("int4-decode-attn", cases, "hip_vs_triton_rel", LIMITS["attn_hip_vs_triton"])
        self.worst("int4-decode-attn", cases, "hip_rel_worst_sequence",
                   LIMITS["attn_worst_sequence"])
        self.worst("int4-decode-attn", cases, "triton_rel", LIMITS["attn_worst_sequence"])


if __name__ == "__main__":
    unittest.main()
