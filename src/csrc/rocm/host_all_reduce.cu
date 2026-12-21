/*
 * All-reduce of two GPUs through pinned host memory.
 *
 * Why it exists. On a pair of consumer RDNA2 cards without mutual P2P
 * (hipDeviceCanAccessPeer == 0 in both directions) RCCL has to use the SHM
 * transport: the data goes GPU -> host memory -> GPU, driven by CPU proxy
 * threads. Because of this the smallest exchange costs ~150 µs, although the data itself
 * accounts for a fraction of a microsecond. With tensor parallelism that is 130 exchanges
 * per token, that is ~54 ms, or half of the whole decode time.
 *
 * Here one kernel does the same without the CPU: each rank writes its vector into
 * its own slot in shared host memory, announces the step number, waits for
 * the peer and adds the peer's data. Measured on gfx1030, two processes:
 *
 *     fp16 elements   this kernel    RCCL
 *              5 120     10.3 µs    ~150 µs
 *             10 240     11.7 µs    ~120 µs
 *             40 960     26.3 µs    ~133 µs
 *            262 144    141.9 µs    ~150 µs   <- around here the advantage vanishes
 *
 * So the kernel is enabled only for small exchanges; the large ones (prefill) stay with
 * RCCL, which is faster on them.
 *
 * Suitability for graphs. The step number is kept IN MEMORY, not in a kernel
 * argument: arguments are fixed when the graph is captured, so a counter passed from
 * outside would stay constant at every replay. The data is double-buffered by
 * step parity, so a rank that ran one step ahead does not overwrite what the peer
 * has not read yet.
 */
#include <cstdlib>
#include <torch/all.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>

#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <cstring>
#include <string>
#include <stdexcept>

namespace vllm {
namespace host_ar {

// Maximum number of elements in one slot. 256 Ki elements = 512 KiB per buffer,
// 2 buffers per rank, 2 ranks -> 2 MiB of shared memory. This covers with margin
// the range where the kernel beats RCCL.
static constexpr int64_t kMaxElems = 256 * 1024;
static constexpr int kWorld = 2;

struct Slot {
  unsigned int epoch;      // how many times this rank has entered the kernel
  unsigned int aborted;    // the kernel gave up waiting for the peer
  unsigned int pad[14];    // the flag is in a separate cache line
  __half data[2][kMaxElems];
};
// Magic word at the end of the segment. Rank 1 waits for exactly this, not merely
// for the required size: otherwise it could start working before rank 0 has zeroed
// the memory, and rank 0 would wipe out its step counter.
static constexpr unsigned int kMagic = 0x48415231u;  // "HAR1"

struct Shared {
  Slot slot[kWorld];
  volatile unsigned int magic;
};

// Per-process state.
static Shared* g_host = nullptr;   // address on the CPU side
static Shared* g_dev = nullptr;    // the same memory as seen by the GPU
static int g_rank = -1;
static std::string g_name;

template <typename scalar_t>
__device__ __forceinline__ scalar_t add_(scalar_t a, scalar_t b);
template <>
__device__ __forceinline__ __half add_(__half a, __half b) {
  return __hadd(a, b);
}

__global__ void ar_kernel(Slot* __restrict__ mine, const Slot* __restrict__ peer,
                          __half* __restrict__ out, const __half* __restrict__ in,
                          int n) {
  // ⚠️ This kernel MUST be launched as a single block.
  //
  // The previous version ran in 8 blocks, and that gave two different failures, because
  // __syncthreads() and __threadfence_system() act within a block, not the grid:
  //   * block zero published the epoch after writing only its own eighth
  //     of the data: the peer read the rest from the previous epoch (silent corruption);
  //   * a block that reached the epoch read AFTER the publication took my_epoch
  //     one larger, picked the other buffer and waited for an epoch that would never
  //     come in this call: the kernel hangs forever, that is, exactly the state
  //     that on this machine has no way out without SIGKILL.
  // A single block makes both failures impossible by construction. For n <= 256Ki
  // it is still much cheaper than RCCL (10 µs against 150).
  __shared__ unsigned int my_epoch;
  int tid = threadIdx.x;
  int stride = blockDim.x;

  if (threadIdx.x == 0) my_epoch = ((volatile Slot*)mine)->epoch + 1;
  __syncthreads();
  int buf = my_epoch & 1;

  for (int i = tid; i < n; i += stride) mine->data[buf][i] = in[i];
  __threadfence_system();
  __syncthreads();

  __shared__ unsigned int s_aborted;
  __shared__ unsigned int s_timeout;  // a SEPARATE variable: see below
  // A sticky check ON THE DEVICE. The host check below is not executed during
  // CUDA graph replay, and that is exactly the decode path the kernel exists
  // for. Without this, after a time-out every following exchange of the step would again
  // spin for 20 s (there are ~64 of them), the HSA queue would be stuck for tens of minutes, and
  // stopping the server would come down to SIGKILL, that is, to the very forbidden condition
  // the time-out protects against.
  if (threadIdx.x == 0) s_aborted = ((volatile const Slot*)mine)->aborted;
  __syncthreads();
  if (s_aborted) {
    // The same NaN as in the call that gave up (see below): the own contribution
    // without the peer is half of the sum, that is, a silently wrong number.
    const __half otruta = __float2half(__builtin_nanf(""));
    for (int i = tid; i < n; i += stride) out[i] = otruta;
    return;
  }

  // ⚠️ The time-out writes into a SEPARATE variable, not into s_aborted. Otherwise there
  // would be no barrier between the read of s_aborted by all threads (above) and the write
  // of one by thread 0 (below): a late wavefront would already read one, take the
  // early return and never reach the __syncthreads() after the wait loop, where
  // the others are. That is divergence at a barrier, that is, a kernel hanging forever:
  // exactly the state that has no way out here without SIGKILL.
  if (threadIdx.x == 0) {
    s_timeout = 0u;
    ((volatile Slot*)mine)->epoch = my_epoch;
    __threadfence_system();

    // Bounded wait. Without a limit the death of the peer (and here ~half of the launches
    // once crashed with hipErrorIllegalAddress) left this kernel hanging forever,
    // the HSA queue did not drain, and a clean shutdown became impossible.
    // ⚠️ MEASURED 10.09.2026: s_memrealtime runs at exactly 100 MHz, that is, a tick
    // is 10 ns, not 100. The old formula 20000000000/100 gave 2·10⁸ ticks,
    // that is, a limit of TWO seconds instead of twenty: ten times shorter than
    // intended. Under an agentic load the cards here differ (60 CUs against 72),
    // and a peer lagging more than two seconds is commonplace: the engine crashed with
    // "Epochs are desynchronized" four times in one evening, although the logs of both
    // ranks showed an IDENTICAL sequence of 32768 calls.
    constexpr unsigned long long kTaktivNaSekundu = 100000000ULL;  // 100 MHz
    const unsigned long long kSpinLimit = 20ULL * kTaktivNaSekundu;  // 20 s
    unsigned long long t0 = __builtin_amdgcn_s_memrealtime();
    // We compare with a SIGNED difference, not with "<": the epoch is 32-bit and once per
    // 2³² exchanges it wraps through zero. With "peer < mine" the rank that wrapped to 0
    // first would see 0xFFFFFFFF < 0 as false and would not wait for the peer,
    // summing a stale buffer. The difference modulo 2³² is correct while
    // the ranks diverge by less than 2³¹ steps, and here they diverge
    // by at most one.
    while ((int)(((volatile const Slot*)peer)->epoch - my_epoch) < 0) {
      if (__builtin_amdgcn_s_memrealtime() - t0 > kSpinLimit) {
        s_timeout = 1u;
        ((volatile Slot*)mine)->aborted = 1u;
        __threadfence_system();
        break;
      }
      __builtin_amdgcn_s_sleep(1);
    }
  }
  __syncthreads();
  // Acquire barrier: without it nothing forbids hoisting the reads of the peer's data
  // above the wait, while cache lines from the epoch before last remain valid
  // (double buffering reuses the buffer every other time).
  __threadfence_system();

  // If the wait gave up, the peer's buffer holds data from the epoch BEFORE LAST
  // (double buffering reuses the buffer every other time). Summing them would
  // mean silently returning a wrong number, so we do not touch them at all.
  // ⚠️ Under CUDA graph REPLAY the host check in host_all_reduce() is not
  // executed at all. So the flag is exported as host_ar_aborted(), and
  // Python reads it after synchronizing the sampled tokens of the step.
  if (s_timeout) {
    // ⚠️ We do NOT return the own contribution: for all-reduce it is HALF of the sum, that is,
    // an equally wrong number, just wrong differently. The model does not crash
    // on it: it calmly generates garbage (spaces, periods, colons),
    // and under CUDA graph replay the host check is silent, so corrupted
    // tokens go out by the dozen until a prefill happens. We write NaN: it
    // poisons everything downstream and makes silent corruption impossible.
    const __half otruta = __float2half(__builtin_nanf(""));
    for (int i = tid; i < n; i += stride) out[i] = otruta;
    return;
  }
  const volatile __half* pdata = peer->data[buf];
  for (int i = tid; i < n; i += stride)
    out[i] = add_(in[i], const_cast<__half&>(pdata[i]));
}

}  // namespace host_ar
}  // namespace vllm

using namespace vllm::host_ar;

// Create or attach to the shared segment. Called once per rank.
void host_ar_init(int64_t rank, const std::string& name) {
  TORCH_CHECK(rank >= 0 && rank < kWorld, "host_ar supports exactly 2 ranks");
  TORCH_CHECK(g_host == nullptr, "host_ar_init has already been called");

  void* p = nullptr;
  if (rank == 0) {
    // Remove the old name: after a crash of the previous run the segment
    // is left with non-zero counters, and the peer could attach to it.
    shm_unlink(name.c_str());
    int fd = shm_open(name.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
    TORCH_CHECK(fd >= 0, "shm_open('", name, "') failed: ", strerror(errno));
    TORCH_CHECK(ftruncate(fd, sizeof(Shared)) == 0, "ftruncate failed");
    p = mmap(nullptr, sizeof(Shared), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    TORCH_CHECK(p != MAP_FAILED, "mmap failed: ", strerror(errno));
    std::memset(p, 0, sizeof(Shared));
    __sync_synchronize();
    ((Shared*)p)->magic = kMagic;   // only now is the segment ready for use
  } else {
    struct stat st;
    bool ready = false;
    for (int i = 0; i < 60000 && !ready; i++) {
      int fd = shm_open(name.c_str(), O_RDWR, 0600);
      if (fd >= 0) {
        if (fstat(fd, &st) == 0 && (size_t)st.st_size >= sizeof(Shared)) {
          void* q = mmap(nullptr, sizeof(Shared), PROT_READ | PROT_WRITE,
                         MAP_SHARED, fd, 0);
          if (q != MAP_FAILED) {
            if (((Shared*)q)->magic == kMagic) {
              p = q;
              ready = true;
            } else {
              munmap(q, sizeof(Shared));
            }
          }
        }
        close(fd);
      }
      if (!ready) usleep(1000);
    }
    TORCH_CHECK(ready, "rank 0 did not prepare segment '", name, "' within 60 s");
  }

  // Make the shared memory visible to the GPU of this particular process.
  auto err = hipHostRegister(p, sizeof(Shared), hipHostRegisterMapped);
  TORCH_CHECK(err == hipSuccess, "hipHostRegister failed: ", hipGetErrorString(err));
  void* dp = nullptr;
  err = hipHostGetDevicePointer(&dp, p, 0);
  TORCH_CHECK(err == hipSuccess, "hipHostGetDevicePointer failed: ",
              hipGetErrorString(err));

  g_host = (Shared*)p;
  g_dev = (Shared*)dp;
  g_rank = (int)rank;
  g_name = name;
}

void host_ar_destroy() {
  if (g_host == nullptr) return;
  hipHostUnregister(g_host);
  munmap(g_host, sizeof(Shared));
  if (g_rank == 0) shm_unlink(g_name.c_str());
  g_host = nullptr;
  g_dev = nullptr;
  g_rank = -1;
}

int64_t host_ar_max_elems() { return kMaxElems; }

bool host_ar_ready() { return g_dev != nullptr; }

// Whether the exchange has failed. Read from the host (the memory is shared), so it is free.
// Needed because host_all_reduce() is not called during CUDA graph replay.
bool host_ar_aborted() {
  if (g_host == nullptr) return false;
  return ((volatile const Slot*)&g_host->slot[g_rank])->aborted != 0u;
}

// The operation itself. Input and output may be the same.
void host_all_reduce(torch::Tensor& inp, torch::Tensor& out) {
  TORCH_CHECK(g_dev != nullptr, "host_ar_init has not been called");
  TORCH_CHECK(inp.scalar_type() == at::kHalf, "host_all_reduce is fp16 only for now");
  TORCH_CHECK(inp.is_contiguous() && out.is_contiguous(), "contiguous tensors are required");
  int64_t n = inp.numel();
  TORCH_CHECK(n <= kMaxElems, "too large for host_all_reduce: ", n, " > ", kMaxElems);
  // The kernel writes exactly n __half elements into out: another type, size or device
  // would mean a write beyond the tensor bounds without any error.
  TORCH_CHECK(out.scalar_type() == at::kHalf, "host_all_reduce: out must be fp16");
  TORCH_CHECK(out.numel() == n, "host_all_reduce: out has ", out.numel(),
              " elements, while inp has ", n);
  TORCH_CHECK(out.device() == inp.device(),
              "host_all_reduce: inp and out are on different devices");

  const at::cuda::OptionalCUDAGuard guard(device_of(inp));
  auto stream = at::cuda::getCurrentCUDAStream();
  // One block is mandatory, see the comment in the kernel. Since parallelism between
  // blocks is unavailable, what is left is the block width: it is tuned through
  // VLLM_ROCM_HOST_AR_THREADS, the maximum for RDNA2 is 1024.
  static const int threads = [] {
    const char* e = std::getenv("VLLM_ROCM_HOST_AR_THREADS");
    int t = e ? std::atoi(e) : 1024;
    if (t < 64 || t > 1024) t = 1024;
    return (t / 64) * 64;
  }();
  // The flag from the PREVIOUS call. The slot lives in memory shared by
  // the host and the device, so the read is free and needs no synchronization.
  // If the kernel ever gave up waiting, the epochs are desynchronized forever and all
  // further sums would come from a stale buffer: we fail loudly.
  TORCH_CHECK(((volatile Slot*)&g_host->slot[g_rank])->aborted == 0u,
              "host_all_reduce: the kernel gave up waiting for its peer (20 s timeout). "
              "The epochs are desynchronized, further results would be wrong. "
              "The most likely cause is a crash of the peer rank's process.");

  const int blocks = 1;
  hipLaunchKernelGGL(ar_kernel, dim3(blocks), dim3(threads), 0, stream,
                     &g_dev->slot[g_rank], &g_dev->slot[1 - g_rank],
                     (__half*)out.data_ptr(), (const __half*)inp.data_ptr(), (int)n);
}
