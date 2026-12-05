"""End-to-end checks of a running server: every kernel at once, through the API.

The server is started by hand with `serve.sh` before these tests; they never start,
stop or change it. Its address comes from RDNA2_GPU_TEST_URL, for example
`http://127.0.0.1:8100`. Without that variable the tests are skipped.

Three checks, each with a different sensitivity:

- `scripts/smoke-test.py`, short and with a number hidden at the start of a long
  prompt: the server answers at all, and reads across a long context.
- `bench/needle.py`: four invented facts at four depths of a long text, sixteen
  questions. Recall from the middle of the context depends on the 4-bit KV cache
  and on the 8-bit activations of prompt processing.
- Perplexity of two fixed texts (English and Ukrainian, written for this purpose,
  so no model has seen them). Every token of the text contributes, so a kernel
  that is slightly wrong moves the number; a broken one moves it by orders of
  magnitude. The texts are scored twice and the two results are compared. The
  texts are short and are scored one at a time on purpose: prompt log-probabilities
  of long or simultaneous requests can run a TP=2 server out of memory
  (docs/KNOWN_ISSUES.md, KI-24).

The limits are per served model, taken from the reference runs in
tests/gpu/RESULTS.md. A model without recorded limits is measured and recorded,
and the comparison is skipped with that reason: there is nothing to compare to.
"""

import json
import math
import os
import pathlib
import sys
import tempfile
import unittest
import urllib.error
import urllib.request

import _gpu

URL = (os.environ.get("RDNA2_GPU_TEST_URL") or "").rstrip("/")
DATA = _gpu.GPU_TESTS / "data"
HAYSTACK = _gpu.RELEASE / "docs" / "notes" / "vllm-gfx1030.md"

SMOKE_LIMIT_S = 900
NEEDLE_TOKENS = 30000
NEEDLE_LIMIT_S = 3600
PPL_LIMIT_S = 900

# Served model name -> limits. See tests/gpu/RESULTS.md for the runs behind them.
#
# qwen3.8-27b (preset qwen3.8-27b, AWQ int4 weights, int4 KV cache, TP=2), 2 Dec 2026:
# perplexity 7.637054 (English, 378 tokens) and 4.216626 (Ukrainian, 535 tokens),
# the same to the last digit in eight scorings over two starts of the server; needle
# 16 of 16 in four runs over the same two starts. With no spread to derive a
# tolerance from, the perplexity limits are the measured values plus 1 %. For scale:
# the same model with 4-bit activations in the linear layers, a setting that is
# off in every preset, gave 168 against 6.70 on another text.
LIMITS = {
    "qwen3.8-27b": {
        "ppl_en": 7.72,
        "ppl_uk": 4.26,
        "ppl_repeat_spread": 1e-3,
        "needle_hits": 16,
    },
}


def post_json(path, body, timeout):
    request = urllib.request.Request(URL + path, json.dumps(body).encode("utf-8"),
                                     {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def perplexity(model, text):
    """exp(-mean log-probability) of the tokens of text, and the token count.

    The server scores the prompt itself (echo with logprobs) and generates one
    token, which is dropped. The first prompt token has no context and no
    probability; it is left out, not counted as zero.
    """
    answer = post_json("/v1/completions", {
        "model": model, "prompt": text, "max_tokens": 1, "echo": True, "logprobs": 1,
        "temperature": 0}, PPL_LIMIT_S)
    logprobs = answer["choices"][0]["logprobs"]["token_logprobs"]
    prompt_tokens = answer["usage"]["prompt_tokens"]
    scored = [value for value in logprobs[:prompt_tokens] if value is not None]
    if len(scored) < 100:
        raise AssertionError(f"only {len(scored)} prompt tokens were scored; echo did not work")
    return math.exp(-sum(scored) / len(scored)), len(scored)


@unittest.skipUnless(URL, "RDNA2_GPU_TEST_URL is not set (the address of a server started with serve.sh)")
class ServerTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        try:
            with urllib.request.urlopen(URL + "/v1/models", timeout=60) as response:
                models = json.load(response)
        except (urllib.error.URLError, OSError) as exc:
            raise AssertionError(f"RDNA2_GPU_TEST_URL is set but {URL} does not answer: {exc}")
        cls.model = models["data"][0]["id"]
        cls.limits = LIMITS.get(cls.model)

    def limit(self, name):
        if self.limits is None or name not in self.limits:
            self.skipTest(f"measured and recorded, but no limit '{name}' is recorded for the model "
                          f"{self.model}")
        return self.limits[name]

    def run_tool(self, argv, timeout):
        result = _gpu.run([sys.executable, "-I"] + argv, timeout=timeout, env=dict(os.environ))
        if result.survivor is not None or result.timed_out:
            self.fail(f"time limit of {timeout} s reached\n{result.describe()}")
        return result

    def test_smoke_test_passes(self):
        result = self.run_tool([_gpu.RELEASE / "scripts" / "smoke-test.py", "--url", URL, "--json"],
                               SMOKE_LIMIT_S)
        self.assertEqual(result.rc, 0, result.describe())
        report = json.loads(result.out)
        _gpu.record("server-smoke", {"model": self.model, "ok": report["passed"],
                                     "usage": report["usage"], "checks": report["checks"]})
        self.assertTrue(report["passed"], result.describe())

    def test_smoke_test_finds_the_number_at_the_start_of_a_long_prompt(self):
        result = self.run_tool([_gpu.RELEASE / "scripts" / "smoke-test.py", "--url", URL, "--json",
                                "--needle", str(NEEDLE_TOKENS), "--timeout", str(SMOKE_LIMIT_S)],
                               SMOKE_LIMIT_S + 60)
        self.assertEqual(result.rc, 0, result.describe())
        report = json.loads(result.out)
        _gpu.record("server-smoke-needle", {"model": self.model, "ok": report["passed"],
                                            "usage": report["usage"], "checks": report["checks"]})
        self.assertTrue(report["passed"], result.describe())

    def test_needle_recall_in_long_context(self):
        with tempfile.TemporaryDirectory(prefix="rdna2-needle-") as tmp:
            result = self.run_tool(
                [_gpu.RELEASE / "bench" / "needle.py", "--url", URL + "/v1", "--model", self.model,
                 "--tag", "gpu", "--ctx", "28000", "--haystack", HAYSTACK, "--dir", tmp],
                NEEDLE_LIMIT_S)
            self.assertEqual(result.rc, 0, result.describe())
            answers = json.loads((pathlib.Path(tmp) / "needle-gpu.json").read_text(encoding="utf-8"))
        hits = sum(1 for entry in answers.values() if entry["ok"])
        misses = sorted(key for key, entry in answers.items() if not entry["ok"])
        tokens = max(entry["prompt_tokens"] for entry in answers.values())
        _gpu.record("server-needle", {"model": self.model, "hits": hits, "questions": len(answers),
                                      "misses": misses, "prompt_tokens": tokens})
        self.assertEqual(len(answers), 16, result.describe())
        self.assertGreaterEqual(hits, self.limit("needle_hits"), f"missed: {misses}")

    def check_perplexity(self, language):
        text = (DATA / f"ppl-{language}.txt").read_text(encoding="utf-8")
        first, tokens = perplexity(self.model, text)
        second, _ = perplexity(self.model, text)
        spread = abs(first - second) / first
        _gpu.record("server-perplexity", {"model": self.model, "language": language,
                                          "tokens": tokens, "perplexity": first,
                                          "perplexity_repeat": second, "repeat_spread": spread})
        self.assertTrue(math.isfinite(first) and math.isfinite(second))
        self.assertLessEqual(spread, self.limit("ppl_repeat_spread"),
                             f"{language}: {first} then {second}")
        self.assertLessEqual(max(first, second), self.limit(f"ppl_{language}"))

    def test_perplexity_of_the_english_text(self):
        self.check_perplexity("en")

    def test_perplexity_of_the_ukrainian_text(self):
        self.check_perplexity("uk")


if __name__ == "__main__":
    unittest.main()
