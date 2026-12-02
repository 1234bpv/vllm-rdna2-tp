"""Shared helpers for the GPU checks. Standard library only.

The checks themselves run in other processes: the Python of the installed venv
(torch, vLLM), `hipcc`, or the binaries it builds. This module finds the
installation, decides whether the checks can run at all, starts those processes
under a time limit and collects what they measured.

Rules that every helper here keeps:

- a host without gfx1030 cards, without ROCm or without the installation skips
  every check with the reason; it never fails and never passes them;
- every process has a time limit. A process that exceeds it gets SIGTERM and
  30 more seconds. SIGKILL is never sent: killing a process with pending GPU
  faults can hang the driver (docs/KNOWN_ISSUES.md, KI-2). A process that
  survives SIGTERM is reported with its PID and left alone;
- every measured number goes into the record file named by
  RDNA2_GPU_RECORD (one JSON object per line), with the limit it was compared
  to, so a run leaves its evidence and not only "OK".
"""

import json
import os
import pathlib
import shutil
import subprocess
import sys
import time
import unittest

GPU_TESTS = pathlib.Path(__file__).resolve().parent
RELEASE = GPU_TESTS.parent.parent
PROBES = GPU_TESTS / "probes"

INSTALL_HOME = pathlib.Path(
    os.environ.get("VLLM_RDNA2_HOME")
    or os.path.join(os.path.expanduser("~"), ".local", "share", "vllm-rdna2"))
VENV_BIN = INSTALL_HOME / "venv" / "bin"
VENV_PYTHON = VENV_BIN / "python"
VLLM_SOURCE = INSTALL_HOME / "src" / "vllm"
ROCM = pathlib.Path(os.environ.get("ROCM_PATH") or "/opt/rocm")

# Single-card checks run on this device index; the two-rank check uses the first two
# indices of RDNA2_GPU_TEST_DEVICES.
DEVICES = os.environ.get("RDNA2_GPU_TEST_DEVICES", "0,1")
RECORD_FILE = os.environ.get("RDNA2_GPU_RECORD")

TERM_GRACE_S = 30


class Result:
    def __init__(self, argv, returncode, stdout, stderr, seconds, timed_out, survivor):
        self.argv = argv
        self.rc = returncode
        self.out = stdout
        self.err = stderr
        self.seconds = seconds
        self.timed_out = timed_out
        self.survivor = survivor    # PID still alive after SIGTERM, or None

    def describe(self, tail=4000):
        return (f"rc={self.rc} after {self.seconds:.1f} s: {' '.join(self.argv[:4])}\n"
                f"--- stdout (tail) ---\n{self.out[-tail:]}\n--- stderr (tail) ---\n{self.err[-tail:]}")


def _which(name, directory=None):
    if directory is not None:
        candidate = pathlib.Path(directory) / name
        return str(candidate) if candidate.is_file() and os.access(candidate, os.X_OK) else None
    return shutil.which(name)


def _gfx1030_count():
    """Number of gfx1030 agents that rocminfo lists, or a text saying why it is unknown."""
    rocminfo = _which("rocminfo", ROCM / "bin") or _which("rocminfo")
    if rocminfo is None:
        return f"rocminfo not found in {ROCM / 'bin'} or on PATH (set ROCM_PATH)"
    try:
        proc = subprocess.run([rocminfo], capture_output=True, text=True, errors="replace",
                              timeout=60)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"rocminfo did not run: {exc}"
    if proc.returncode != 0:
        return f"rocminfo exited {proc.returncode}"
    return sum(1 for line in proc.stdout.splitlines()
               if line.strip().startswith("Name:") and line.split()[-1] == "gfx1030")


def _skip_reason(need_cards):
    if os.name == "nt":
        return "the GPU checks run on Linux only"
    count = _gfx1030_count()
    if isinstance(count, str):
        return count
    if count < need_cards:
        return f"{need_cards} gfx1030 card(s) needed, rocminfo lists {count}"
    return None


_CACHE = {}


def skip_reason(need_cards=1, need_install=True, need_hipcc=False):
    """None when the checks can run on this host, else the reason to skip them."""
    key = (need_cards, need_install, need_hipcc)
    if key not in _CACHE:
        reason = _skip_reason(need_cards)
        if reason is None and need_install and not VENV_PYTHON.is_file():
            reason = (f"no installation at {INSTALL_HOME} (run install.sh, or set "
                      "VLLM_RDNA2_HOME to the install home)")
        if reason is None and need_hipcc and _which("hipcc", ROCM / "bin") is None:
            reason = f"hipcc not found in {ROCM / 'bin'} (set ROCM_PATH)"
        _CACHE[key] = reason
    return _CACHE[key]


def gpu_env(devices=None, extra=None):
    """Environment of a GPU process: venv and ROCm first on PATH, the cards to use."""
    env = dict(os.environ)
    env["PATH"] = os.pathsep.join([str(VENV_BIN), str(ROCM / "bin"), env.get("PATH", "")])
    env["ROCM_PATH"] = str(ROCM)
    env["HIP_PATH"] = str(ROCM)
    env["PYTORCH_ROCM_ARCH"] = "gfx1030"
    env["HIP_VISIBLE_DEVICES"] = devices if devices is not None else DEVICES.split(",")[0]
    env.pop("CUDA_VISIBLE_DEVICES", None)
    if extra:
        env.update(extra)
    return env


def run(argv, *, timeout, env=None, cwd=None):
    """Runs argv under a time limit. SIGTERM at the limit, never SIGKILL."""
    argv = [str(a) for a in argv]
    started = time.monotonic()
    proc = subprocess.Popen(argv, env=env if env is not None else gpu_env(), cwd=str(cwd or GPU_TESTS),
                            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True, errors="replace")
    timed_out = False
    survivor = None
    try:
        out, err = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        proc.terminate()
        try:
            out, err = proc.communicate(timeout=TERM_GRACE_S)
        except subprocess.TimeoutExpired as exc:
            survivor = proc.pid
            out = exc.stdout if isinstance(exc.stdout, str) else (exc.stdout or b"").decode("utf-8", "replace")
            err = exc.stderr if isinstance(exc.stderr, str) else (exc.stderr or b"").decode("utf-8", "replace")
    return Result(argv, proc.returncode, out or "", err or "", time.monotonic() - started,
                  timed_out, survivor)


def run_together(commands, *, timeout):
    """Starts several (argv, env) commands at once and waits for all of them under one
    time limit. Returns their Results in order. SIGTERM at the limit, never SIGKILL."""
    started = time.monotonic()
    procs = []
    for argv, env in commands:
        argv = [str(a) for a in argv]
        procs.append((argv, subprocess.Popen(
            argv, env=env, cwd=str(GPU_TESTS), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, errors="replace")))
    results = []
    deadline = started + timeout
    for argv, proc in procs:
        timed_out = False
        survivor = None
        try:
            out, err = proc.communicate(timeout=max(0.1, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            timed_out = True
            proc.terminate()
            try:
                out, err = proc.communicate(timeout=TERM_GRACE_S)
            except subprocess.TimeoutExpired:
                survivor = proc.pid
                out, err = "", ""
        results.append(Result(argv, proc.returncode, out or "", err or "",
                              time.monotonic() - started, timed_out, survivor))
    return results


def record(check, values):
    """Appends one measured record to RDNA2_GPU_RECORD, if that variable is set."""
    if not RECORD_FILE:
        return
    row = {"check": check, "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    row.update(values)
    with open(RECORD_FILE, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


class GpuTest(unittest.TestCase):
    """Base class: skips the whole class with the reason when the host cannot run it."""

    NEED_CARDS = 1
    NEED_INSTALL = True
    NEED_HIPCC = False

    @classmethod
    def setUpClass(cls):
        reason = skip_reason(cls.NEED_CARDS, cls.NEED_INSTALL, cls.NEED_HIPCC)
        if reason is not None:
            raise unittest.SkipTest(reason)

    def finished(self, result, limit):
        """Fails the test when the process hit its limit or left a survivor behind."""
        if result.survivor is not None:
            self.fail(f"time limit of {limit} s reached and PID {result.survivor} ignored SIGTERM; "
                      f"it was left running (see docs/TROUBLESHOOTING.md)\n{result.describe()}")
        if result.timed_out:
            self.fail(f"time limit of {limit} s reached\n{result.describe()}")

    def probe(self, name, args=(), *, timeout, devices=None, extra_env=None):
        """Runs probes/NAME.py in the venv and returns the JSON object of its last line."""
        argv = [VENV_PYTHON, "-I", PROBES / (name + ".py")] + list(args)
        result = run(argv, timeout=timeout, env=gpu_env(devices, extra_env))
        self.finished(result, timeout)
        self.assertEqual(result.rc, 0, result.describe())
        lines = [line for line in result.out.splitlines() if line.startswith("{")]
        self.assertTrue(lines, "the probe printed no JSON record\n" + result.describe())
        return json.loads(lines[-1])

    def check_at_most(self, check, name, value, limit, **context):
        """Records value and limit, then asserts value <= limit (NaN fails)."""
        record(check, dict(context, name=name, value=value, limit=limit,
                           ok=bool(value == value and value <= limit)))
        self.assertTrue(value == value, f"{check} {name}: not a number {context}")
        self.assertLessEqual(value, limit, f"{check} {name} {context}")


if __name__ == "__main__":
    sys.exit("not a test module; see tests/gpu/README.md")
