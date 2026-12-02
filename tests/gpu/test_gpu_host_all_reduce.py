"""All-reduce through host memory between two cards: correctness of the sums.

Two ranks run `bench/hostar_test.py`, one per card. Each rank sends 150 tensors of
three sizes (5120, 10240 and 40960 fp16 elements) whose sum is known exactly, and
compares what it gets back bit for bit. The ranks are started by hand, not with
`torchrun`: `torchrun` sends SIGKILL to a worker that survives SIGTERM.

The latency that the script prints is recorded and not judged: this is a check of
correctness, and the latency depends on what else the host is doing.
"""

import re
import socket
import unittest

import _gpu

LIMIT_S = 300
LINE = re.compile(r"\[rank (\d)\] errors (\d+)/(\d+) \|(.*)")


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class HostAllReduceTest(_gpu.GpuTest):
    NEED_CARDS = 2

    def test_two_ranks_get_exact_sums(self):
        devices = ",".join(_gpu.DEVICES.split(",")[:2])
        port = str(free_port())
        script = _gpu.RELEASE / "bench" / "hostar_test.py"
        commands = []
        for rank in (0, 1):
            env = _gpu.gpu_env(devices, {
                "RANK": str(rank), "LOCAL_RANK": str(rank), "WORLD_SIZE": "2",
                "MASTER_ADDR": "127.0.0.1", "MASTER_PORT": port})
            commands.append(([_gpu.VENV_PYTHON, script], env))
        results = _gpu.run_together(commands, timeout=LIMIT_S)
        for rank, result in enumerate(results):
            self.finished(result, LIMIT_S)
            self.assertEqual(result.rc, 0, f"rank {rank}\n{result.describe()}")
            match = LINE.search(result.out)
            self.assertIsNotNone(match, f"rank {rank} printed no summary\n{result.describe()}")
            errors, checks = int(match.group(2)), int(match.group(3))
            latency = {size: float(us) for size, us in
                       re.findall(r"(\d+):\s*([0-9.]+) us", match.group(4))}
            _gpu.record("host-all-reduce", {"rank": rank, "errors": errors, "checks": checks,
                                            "latency_us": latency, "ok": errors == 0})
            self.assertEqual(checks, 150, result.describe())
            self.assertEqual(errors, 0, result.describe())


if __name__ == "__main__":
    unittest.main()
