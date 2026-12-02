"""The standalone kernels in kernels/: each one builds with hipcc and runs on a card.

A kernel that has a self-check compares its GPU result with direct computation on
the host and prints the verdict; the test reads that verdict. The messages of the
kernels are Ukrainian, and the test matches them as they are printed.

What this does not show: the self-check of the matrix-product kernels looks at 12
random elements of the result, not at all of them. `dot-peak.hip` and `quant-act.hip`
have no self-check; for them the test shows only that they build and run.
"""

import pathlib
import re
import tempfile
import unittest

import _gpu

BUILD_LIMIT_S = 300
RUN_LIMIT_S = 300

AGREES = "збігається з прямим рахунком"
MISMATCH_WORDS = ("ПОМИЛКА", "РОЗБІЖНІСТЬ")

# Relative error of dequantized 8-bit activations over the whole matrix, as
# quant-act8.hip prints it. The input is fixed (srand(42): uniform values in
# [-1, 1], three columns multiplied by 45 to 60), and the quantizer is integer
# arithmetic that the kernel's host check compares byte by byte, so the number
# does not vary between runs: 2.0396e-2 on the reference machine. The limit is
# that value plus a margin for a different libc rand(); a changed rounding rule
# or scale moves the error well outside it.
QUANT_ACT8_REL_LIMIT = 0.025


class StandaloneKernelTest(_gpu.GpuTest):
    NEED_INSTALL = False
    NEED_HIPCC = True

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls._tmp = tempfile.TemporaryDirectory(prefix="rdna2-kernels-")
        cls.addClassCleanup(cls._tmp.cleanup)
        cls.build_dir = pathlib.Path(cls._tmp.name)

    def build_and_run(self, name):
        source = _gpu.RELEASE / "kernels" / (name + ".hip")
        binary = self.build_dir / name
        hipcc = _gpu.ROCM / "bin" / "hipcc"
        built = _gpu.run([hipcc, "--offload-arch=gfx1030", "-O3", "-Wno-unused-value",
                          source, "-o", binary], timeout=BUILD_LIMIT_S)
        self.finished(built, BUILD_LIMIT_S)
        self.assertEqual(built.rc, 0, built.describe())
        ran = _gpu.run([binary], timeout=RUN_LIMIT_S)
        self.finished(ran, RUN_LIMIT_S)
        self.assertEqual(ran.rc, 0, ran.describe())
        self.assertTrue(ran.out.strip(), "the kernel printed nothing\n" + ran.describe())
        for word in MISMATCH_WORDS:
            self.assertNotIn(word, ran.out, ran.describe())
        _gpu.record("standalone-kernel", {"name": name, "build_s": round(built.seconds, 1),
                                          "run_s": round(ran.seconds, 1), "ok": True})
        return ran

    def assert_agrees(self, name):
        ran = self.build_and_run(name)
        self.assertIn(AGREES, ran.out, "no self-check verdict in the output\n" + ran.describe())

    def test_int4_prod_agrees_with_direct_computation(self):
        self.assert_agrees("int4-prod")

    def test_int4_prodg1_agrees_with_direct_computation(self):
        self.assert_agrees("int4-prodg1")

    def test_int8_prods_w4a8_agrees_with_direct_computation(self):
        self.assert_agrees("int8-prods")

    def test_int4_gemm_best_variant_agrees_with_direct_computation(self):
        self.assert_agrees("int4-gemm")

    def test_quant_act8_agrees_and_dequantizes_within_limit(self):
        ran = self.build_and_run("quant-act8")
        self.assertIn("УСЕ ЗБІГАЄТЬСЯ З ПРЯМИМ РАХУНКОМ", ran.out, ran.describe())
        match = re.search(r"\|\|X\|\|: [0-9.,]+% \(([0-9.eE+-]+)\)", ran.out)
        self.assertIsNotNone(match, "no relative error line\n" + ran.describe())
        self.check_at_most("standalone-kernel", "quant-act8 relative dequantization error",
                           float(match.group(1)), QUANT_ACT8_REL_LIMIT)

    def test_occ_sweep_variants_report_no_mismatch(self):
        self.build_and_run("occ-sweep")

    def test_dot_peak_builds_and_runs(self):
        self.build_and_run("dot-peak")

    def test_quant_act_builds_and_runs(self):
        self.build_and_run("quant-act")


if __name__ == "__main__":
    unittest.main()
