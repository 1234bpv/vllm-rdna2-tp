"""serve.sh: binding of the server to the NUMA node of the cards (--numa, KI-40).

On a host with several NUMA nodes the server is started under
`numactl --cpunodebind=N --preferred=N`, where N is the node that every amdgpu device reports.
serve.sh reads the layout from sysfs; the tests give it a private tree through RR_SYSFS.
The numactl stub logs its call and runs the command it was given.

Choices fixed here: one NUMA node means no binding and no message; cards on different nodes, or a
node that sysfs does not report, mean no binding and a warning that names --numa; a missing numactl
is a warning in the automatic mode and a usage error (exit 2) when a node was asked for.
The absence of numactl is staged with RR_NUMACTL, which names a program that does not exist:
the stubs come before the caller's PATH and cannot hide a numactl that is installed.
"""

import unittest

from _support import ReleaseTest, msys, parse_printed_command

PRESET = "qwen3.8-27b"
NUMACTL_STUB = r'''
{ printf 'numactl'; for a in "$@"; do printf '\t%s' "$a"; done; printf '\n'; } >> "$RT_CALLS"
while [ $# -gt 0 ]; do case $1 in --*) shift ;; *) break ;; esac; done
exec "$@"
'''
NO_NUMACTL = {"RR_NUMACTL": "numactl-is-not-installed"}


class ServeNumaTest(ReleaseTest):

    def setUp(self):
        super().setUp()
        self.sb.install_venv()
        self.pid_file = self.sb.rdh / "run" / "vllm.pid"
        self.addCleanup(self.stop_leftovers)

    def stop_leftovers(self):
        if self.pid_file.exists():
            self.sb.bash("stop.sh", ["--timeout", "5"], timeout=60)

    def printed(self, extra=(), env=None):
        result = self.sb.bash("serve.sh", [PRESET, "--print-command"] + list(extra), timeout=60, env=env)
        self.assertEqual(result.rc, 0, result.describe())
        return result, parse_printed_command(result.out)[1]

    def assert_bound(self, argv, node):
        self.assertEqual(argv[:3], ["numactl", f"--cpunodebind={node}", f"--preferred={node}"], argv)
        self.assertTrue(argv[3].endswith("/venv/bin/vllm"), argv)
        self.assertEqual(argv[4], "serve", argv)

    def assert_not_bound(self, argv):
        self.assertNotIn("numactl", argv)
        self.assertTrue(argv[0].endswith("/venv/bin/vllm"), argv)

    # ----- automatic mode -------------------------------------------------------------
    def test_two_nodes_and_cards_on_node_0_bind_to_node_0(self):
        self.sb.add_stub("numactl", NUMACTL_STUB)
        self.sb.numa(2, [0, 0])
        _, argv = self.printed()
        self.assert_bound(argv, 0)

    def test_cards_on_node_1_bind_to_node_1(self):
        self.sb.add_stub("numactl", NUMACTL_STUB)
        self.sb.numa(2, [1, 1, 1])
        _, argv = self.printed()
        self.assert_bound(argv, 1)

    def test_one_node_is_not_bound_and_says_nothing(self):
        self.sb.add_stub("numactl", NUMACTL_STUB)
        self.sb.numa(1, [0, 0])
        result, argv = self.printed()
        self.assert_not_bound(argv)
        self.assertNotIn("NUMA", result.err)

    def test_host_without_node_directories_is_not_bound(self):
        self.sb.add_stub("numactl", NUMACTL_STUB)
        result, argv = self.printed()
        self.assert_not_bound(argv)
        self.assertNotIn("NUMA", result.err)

    def test_cards_on_different_nodes_are_not_bound_with_a_warning(self):
        self.sb.add_stub("numactl", NUMACTL_STUB)
        self.sb.numa(2, [0, 1])
        result, argv = self.printed()
        self.assert_not_bound(argv)
        self.assertIn("--numa", result.err)
        self.assertIn("KI-40", result.err)

    def test_unreported_node_is_not_bound_with_a_warning(self):
        self.sb.add_stub("numactl", NUMACTL_STUB)
        self.sb.numa(2, ["-1", "-1"])
        result, argv = self.printed()
        self.assert_not_bound(argv)
        self.assertIn("--numa", result.err)

    def test_two_nodes_without_any_card_are_not_bound_with_a_warning(self):
        self.sb.add_stub("numactl", NUMACTL_STUB)
        self.sb.numa(2, [])
        result, argv = self.printed()
        self.assert_not_bound(argv)
        self.assertIn("--numa", result.err)

    def test_missing_numactl_is_a_warning_in_automatic_mode(self):
        self.sb.numa(2, [0, 0])
        result, argv = self.printed(env=NO_NUMACTL)
        self.assert_not_bound(argv)
        self.assertIn("numactl", result.err)
        self.assertIn("KI-40", result.err)

    # ----- explicit choice ------------------------------------------------------------
    def test_numa_off_is_not_bound_and_says_nothing(self):
        self.sb.add_stub("numactl", NUMACTL_STUB)
        self.sb.numa(2, [0, 0])
        result, argv = self.printed(["--numa", "off"])
        self.assert_not_bound(argv)
        self.assertNotIn("NUMA", result.err)

    def test_numa_node_overrides_what_the_cards_report(self):
        self.sb.add_stub("numactl", NUMACTL_STUB)
        self.sb.numa(2, [0, 0])
        _, argv = self.printed(["--numa", "1"])
        self.assert_bound(argv, 1)

    def test_numa_node_binds_when_cards_are_on_different_nodes(self):
        self.sb.add_stub("numactl", NUMACTL_STUB)
        self.sb.numa(2, [0, 1])
        result, argv = self.printed(["--numa", "0"])
        self.assert_bound(argv, 0)
        self.assertNotIn("KI-40", result.err)

    def test_numa_node_that_does_not_exist_is_exit_2(self):
        self.sb.add_stub("numactl", NUMACTL_STUB)
        self.sb.numa(2, [0, 0])
        result = self.sb.bash("serve.sh", [PRESET, "--print-command", "--numa", "2"], timeout=60)
        self.assertEqual(result.rc, 2, result.describe())
        self.assertIn("--numa", result.err)

    def test_bad_numa_values_are_exit_2(self):
        for value in ("on", "-1", "0,1", ""):
            with self.subTest(value=value):
                result = self.sb.bash("serve.sh", [PRESET, "--print-command", "--numa", value], timeout=60)
                self.assertEqual(result.rc, 2, result.describe())

    def test_numa_without_a_value_is_exit_2(self):
        result = self.sb.bash("serve.sh", [PRESET, "--numa"], timeout=60)
        self.assertEqual(result.rc, 2, result.describe())

    def test_numa_node_without_numactl_is_exit_2(self):
        self.sb.numa(2, [0, 0])
        result = self.sb.bash("serve.sh", [PRESET, "--print-command", "--numa", "0"], timeout=60,
                              env=NO_NUMACTL)
        self.assertEqual(result.rc, 2, result.describe())
        self.assertIn("numactl", result.err)

    # ----- launch ---------------------------------------------------------------------
    def numactl_calls(self):
        return [row[1:] for row in self.sb.calls("numactl")]

    def test_background_server_is_started_through_numactl(self):
        self.sb.add_stub("numactl", NUMACTL_STUB)
        self.sb.numa(2, [0, 0])
        result = self.sb.bash("serve.sh", [PRESET, "--tries", "1", "--start-timeout", "20"], timeout=150)
        self.assertEqual(result.rc, 0, result.describe())
        calls = self.numactl_calls()
        self.assertEqual(len(calls), 1, calls)
        self.assertEqual(calls[0][:2], ["--cpunodebind=0", "--preferred=0"])
        self.assertEqual(calls[0][2], msys(self.sb.rdh / "venv" / "bin" / "vllm"))
        self.assertEqual(calls[0][3], "serve")
        self.assertIn("NUMA:      node 0", result.out)
        # The PID file names the server itself: numactl replaced itself with it.
        self.assertTrue(self.sb.bash_alive(int(self.pid_file.read_text().strip())))

    def test_stop_finds_the_server_started_through_numactl(self):
        self.sb.add_stub("numactl", NUMACTL_STUB)
        self.sb.numa(2, [0, 0])
        started = self.sb.bash("serve.sh", [PRESET, "--tries", "1", "--start-timeout", "20"], timeout=150)
        self.assertEqual(started.rc, 0, started.describe())
        pid = int(self.pid_file.read_text().strip())
        stopped = self.sb.bash("stop.sh", ["--timeout", "20"], timeout=90)
        self.assertEqual(stopped.rc, 0, stopped.describe())
        self.assertFalse(self.sb.bash_alive(pid))

    def test_foreground_server_is_started_through_numactl(self):
        self.sb.add_stub("numactl", NUMACTL_STUB)
        self.sb.numa(2, [1, 1])
        result = self.sb.bash("serve.sh", [PRESET, "--foreground"], timeout=60, env={"RT_MAX_LIFE": "2"})
        self.assertEqual(result.rc, 0, result.describe())
        calls = self.numactl_calls()
        self.assertEqual(len(calls), 1, calls)
        self.assertEqual(calls[0][:2], ["--cpunodebind=1", "--preferred=1"])

    def test_unbound_launch_does_not_call_numactl(self):
        self.sb.add_stub("numactl", NUMACTL_STUB)
        self.sb.numa(1, [0, 0])
        result = self.sb.bash("serve.sh", [PRESET, "--tries", "1", "--start-timeout", "20"], timeout=150)
        self.assertEqual(result.rc, 0, result.describe())
        self.assertEqual(self.numactl_calls(), [])
        self.assertIn("NUMA:      not bound", result.out)


if __name__ == "__main__":
    unittest.main()
