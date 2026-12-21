# SPDX-License-Identifier: Apache-2.0
"""All-reduce of two GPUs through pinned host memory.

Needed on a pair of consumer RDNA2 cards without mutual P2P. There RCCL has to
use the SHM transport with CPU proxy threads, and the smallest exchange costs
about 150 µs. With tensor parallelism that is 130 exchanges per token, that is,
half of the decode time. The kernel in csrc/rocm/host_all_reduce.cu does the same
in about 10 µs.

Enabled only for small exchanges: on large ones RCCL is faster (see the table in
the header of the .cu file). Disable completely: VLLM_ROCM_HOST_ALL_REDUCE=0.
"""

import os

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.platforms import current_platform

logger = init_logger(__name__)

# How many recent calls to keep in the ring log. 32768 steps cover with margin
# the window between the divergence of the counters and the timeout.
_ROZMIR_ZHURNALU = 32768


class HostAllreduce:
    def __init__(self, group: ProcessGroup, device: torch.device) -> None:
        self.disabled = True
        self._max_elems = 0

        if not envs.VLLM_ROCM_HOST_ALL_REDUCE:
            return
        if not current_platform.is_rocm():
            return

        from vllm.platforms.rocm import on_gfx10

        if not on_gfx10():
            return

        world_size = dist.get_world_size(group=group)
        if world_size != 2:
            # The scheme is single-exchange and designed for exactly two ranks.
            return

        rank = dist.get_rank(group=group)

        try:
            import vllm._custom_ops as ops  # noqa: F401

            self._ops = torch.ops._rocm_C
            # The segment name is shared by both ranks. We tie it to the group
            # identifier so that several engines on one machine do not latch onto
            # a foreign segment.
            # The segment name is agreed through the cpu group (gloo - broadcast
            # works on it, unlike RCCL). The random tail is needed so that after a
            # crash and restart we do not attach to the segment of the previous
            # run.
            tag = [f"{os.getuid()}_{os.getpid()}_{torch.randint(0, 2**31, (1,)).item()}"]
            dist.broadcast_object_list(tag, src=dist.get_global_rank(group, 0), group=group)
            name = f"/vllm_host_ar_{tag[0]}"
            self._ops.host_ar_init(rank, name)
            self._max_elems = int(self._ops.host_ar_max_elems())
        except Exception as e:  # noqa: BLE001
            logger.warning("Host all-reduce disabled: %s", e)
            self._agree(group)
            return

        self.disabled = False
        # ⚠️ The decision must be shared by both ranks. If one takes this path and
        # the other RCCL, the first waits forever for an epoch that nobody will
        # publish, and both cards get stuck for good - and on this machine the
        # only way out is SIGKILL, that is, exactly what must not be done.
        self._agree(group)
        if self.disabled:
            try:
                self._ops.host_ar_destroy()
            except Exception:  # noqa: BLE001
                pass
            return
        self.rank = rank
        # ── In-memory call log ───────────────────────────────────────────────
        # ⚠️ Writes TO MEMORY and outputs NOTHING while all is well. This is
        # essential: earlier diagnostic attempts shifted the timing and the
        # failure DISAPPEARED - with tracing enabled 69 requests passed cleanly,
        # without it the engine crashed on the second. Here each call costs adding
        # a tuple to a ready list, that is, fractions of a microsecond against
        # about 10 µs of the kernel itself. Dumped to disk only at the moment of
        # desynchronization.
        self._zhurnal: list = [None] * _ROZMIR_ZHURNALU
        self._poz = 0
        logger.info(
            "Host all-reduce enabled (rank %d, up to %d fp16 elements). "
            "There is no P2P between these cards, so small exchanges via RCCL cost "
            "about 150 µs; this kernel does them in about 10 µs.",
            rank,
            self._max_elems,
        )

    def should_host_ar(self, inp: torch.Tensor) -> bool:
        if self.disabled:
            return False
        fp16 = inp.dtype == torch.float16
        sumizhnyj = inp.is_contiguous()
        elementiv = inp.numel()
        bere = fp16 and sumizhnyj and elementiv <= self._max_elems
        # EVERY call is recorded, taken or not: rank divergence is looked for in
        # the sequence of decisions, so skipped calls are just as important.
        self._zhurnal[self._poz % _ROZMIR_ZHURNALU] = (
            self._poz, tuple(inp.shape), elementiv, fp16, sumizhnyj, bere,
        )
        self._poz += 1
        return bere

    def all_reduce(self, inp: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(inp)
        try:
            self._ops.host_all_reduce(inp, out)
        except Exception:
            # The moment of desynchronization is the only one where the log has value.
            self._vyvantazhyty()
            raise
        return out

    def _vyvantazhyty(self) -> None:
        """Dump the ring log to disk. Called only on a crash."""
        shljah = os.path.join(
            envs.VLLM_ROCM_HOST_AR_DUMP_DIR,
            f"hostar-rank{self.rank}-{os.getpid()}.txt",
        )
        try:
            zapysy = [z for z in self._zhurnal if z is not None]
            zapysy.sort(key=lambda z: z[0])
            with open(shljah, "w", encoding="utf-8") as f:
                f.write(f"# rank {self.rank}, total calls {self._poz}\n")
                f.write("# number\tshape\telements\tfp16\tcontiguous\tvia_kernel\n")
                for nomer, forma, n, fp16, sum_, bere in zapysy:
                    f.write(f"{nomer}\t{forma}\t{n}\t{int(fp16)}\t"
                            f"{int(sum_)}\t{int(bere)}\n")
            logger.error("host_all_reduce: call log saved to %s", shljah)
        except Exception as e:  # noqa: BLE001
            logger.error("failed to save the call log: %s", e)

    def _agree(self, group) -> None:
        """Disable on all ranks if it failed on at least one."""
        import torch.distributed as dist

        flag = torch.tensor([0 if self.disabled else 1], dtype=torch.int32)
        try:
            dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=group)
        except Exception:  # noqa: BLE001
            self.disabled = True
            return
        if int(flag.item()) == 0:
            if not self.disabled:
                logger.warning(
                    "Host all-reduce disabled: it did not come up on the other rank")
            self.disabled = True

    def close(self) -> None:
        if not self.disabled:
            try:
                self._ops.host_ar_destroy()
            except Exception:  # noqa: BLE001
                pass
            self.disabled = True
