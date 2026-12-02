"""The kernel tests that the patch adds to the vLLM tree, run on a real card.

The patch carries pytest files next to the kernels they check; `install.sh` puts
them into the source tree but nothing runs them. This module runs each file with
the pytest of the installed venv and reads the counts from its JUnit report.

pytest and tblib (the test suite of vLLM imports it) are not installed by
`install.sh`. Without them the tests here are skipped;
tests/gpu/README.md gives the command that adds it.

Each of those files states its own limits (for example, the HIP prefill attention
may differ from the float32 reference by at most 1.1 times the error of the Triton
kernel plus 1e-3). This module does not restate them: it requires that no test
fails, that the number of tests collected is the number written here, and that no
more of them are skipped or expected to fail than written here, so a file that
silently skips everything is noticed.
"""

import tempfile
import pathlib
import unittest
import xml.etree.ElementTree as ElementTree

import _gpu

LIMIT_S = 2400

# File, relative to the vLLM source tree -> (tests collected, tests that may not pass).
# The counts come from the reference run (tests/gpu/RESULTS.md); a change of the
# patch that adds or removes tests changes them on purpose.
#
# The 22 allowed in the specification file are the cases of test_batch_independence,
# marked there as a non-strict expected failure: the inverse rotation after the
# kernel is one fp16 GEMM over the whole batch, and its tiling depends on the batch
# size, so a sequence alone and in a batch can differ by one unit in the last place.
# On the reference run 12 of them passed and 10 did not. The same property is
# strict for the kernel itself (test_direct_hip_kernel_batch_independence).
EXPECTED = {
    "tests/kernels/attention/test_int4_prefill_attn.py": (198, 0),
    "tests/kernels/attention/test_int4_prefill_attn_spec.py": (110, 22),
    "tests/kernels/quantization/test_rdna_w4a16_gfx10.py": (83, 0),
    "tests/kernels/quantization/test_w8a16_skinny_spec.py": (127, 0),
    "tests/quantization/test_per_token_kv_cache.py": (112, 0),
}

class PatchTestsOnGpu(_gpu.GpuTest):

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        probe = _gpu.run([_gpu.VENV_PYTHON, "-I", "-c", "import pytest, tblib"], timeout=120)
        if probe.rc != 0:
            raise unittest.SkipTest(
                f"pytest and tblib are not installed in {_gpu.VENV_BIN.parent} (see tests/gpu/README.md)")
        if not _gpu.VLLM_SOURCE.is_dir():
            raise unittest.SkipTest(f"no vLLM source tree at {_gpu.VLLM_SOURCE}")

    def run_file(self, relative):
        path = _gpu.VLLM_SOURCE / relative
        self.assertTrue(path.is_file(), f"the patch did not add {relative}")
        with tempfile.TemporaryDirectory(prefix="rdna2-pytest-") as tmp:
            report = pathlib.Path(tmp) / "report.xml"
            result = _gpu.run(
                [_gpu.VENV_PYTHON, "-m", "pytest", relative, "-q", "--no-header",
                 "-p", "no:cacheprovider", f"--junitxml={report}"],
                timeout=LIMIT_S, cwd=_gpu.VLLM_SOURCE)
            self.finished(result, LIMIT_S)
            self.assertTrue(report.is_file(), "pytest wrote no report\n" + result.describe())
            suite = ElementTree.parse(report).getroot()
            if suite.tag == "testsuites":
                suite = suite[0]
        counts = {name: int(suite.get(name, 0)) for name in ("tests", "failures", "errors", "skipped")}
        passed = counts["tests"] - counts["failures"] - counts["errors"] - counts["skipped"]
        tests, may_not_pass = EXPECTED[relative]
        ok = (result.rc == 0 and counts["failures"] + counts["errors"] == 0
              and counts["tests"] == tests and counts["skipped"] <= may_not_pass)
        _gpu.record("patch-tests", dict(counts, file=relative, passed=passed,
                                        seconds=round(result.seconds, 1), ok=ok))
        self.assertEqual(result.rc, 0, result.describe(8000))
        self.assertEqual(counts["failures"] + counts["errors"], 0, result.describe(8000))
        self.assertEqual(counts["tests"], tests, f"{relative}: {counts}\n{result.describe()}")
        self.assertLessEqual(counts["skipped"], may_not_pass,
                             f"{relative}: {counts}\n{result.describe()}")

    def test_int4_prefill_attention_against_reference(self):
        self.run_file("tests/kernels/attention/test_int4_prefill_attn.py")

    def test_int4_prefill_attention_specification(self):
        self.run_file("tests/kernels/attention/test_int4_prefill_attn_spec.py")

    def test_w4a16_linear_kernel(self):
        self.run_file("tests/kernels/quantization/test_rdna_w4a16_gfx10.py")

    def test_w8a16_linear_kernel_specification(self):
        self.run_file("tests/kernels/quantization/test_w8a16_skinny_spec.py")

    def test_int4_kv_cache_per_token_head(self):
        self.run_file("tests/quantization/test_per_token_kv_cache.py")


if __name__ == "__main__":
    unittest.main()
