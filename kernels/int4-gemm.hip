// Prototype of W4A4 GEMM on gfx1030: both operands are 4-bit, the product goes through
// v_dot8_i32_i4 (the __builtin_amdgcn_sdot8 builtin, 8 multiplications per clock).
//
// The operand layout is deliberately the same as in the production AWQ path: the weights
// already lie as [N, K/8], packed 8 nibbles to an int32, that is, along K, which is exactly
// what the product needs. The activations are packed the same way, [M, K/8].
//
// Scales are accounted for honestly: int32 accumulates within a GROUP (128 values
// along K), then is converted to float and multiplied by the row scale and the group
// scale. Ignoring this would overstate the speed.
//
// ⚠️ Names in the code are in Latin script.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define GS 128        // group size along K
#define WORDS (GS/8)  // int32 words per group

template <int BM, int BN, int TM, int TN, int GPT>
__global__ __launch_bounds__(256) void gemm_i4(
    const int* __restrict__ A,    // [M, K/8]
    const int* __restrict__ B,    // [N, K/8]
    const float* __restrict__ As, // [M, K/GS]
    const float* __restrict__ Bs, // [N, K/GS]
    float* __restrict__ C, int M, int N, int K) {
  const int K8 = K / 8, NG = K / GS;
  const int tid = threadIdx.x;
  const int nthr = BM * BN / (TM * TN);
  // ⚠️ The microtile is STRIDED, not contiguous. With a contiguous one, neighbouring lanes
  // read rows with stride TN, and the LDS banks repeat every eight, so a
  // two-way conflict remains even with padding. Here neighbouring lanes take
  // NEIGHBOURING rows, the stride between banks becomes odd (padded row),
  // and 32 lanes fall into 32 banks.
  const int STM = BM / TM, STN = BN / TN;
  const int tm = tid / STN;
  const int tn = tid % STN;
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;

  // ⚠️ +1 padding word: without it a row has exactly 16 words, neighbouring rows
  // are shifted by 16 banks out of 32, and 32 lanes hit two banks (a 16-way
  // conflict). Padding makes the shift odd, so the rows fall into different
  // banks.
  // GPT groups per load: there are GPT times fewer barriers, and the
  // inner loop gets longer. The scales require reduction WITHIN a group, so
  // the accumulator is reset after every group, not at the end of the tile.
  __shared__ int sA[BM][GPT * WORDS + 1];
  __shared__ int sB[BN][GPT * WORDS + 1];

  float fout[TM][TN];
#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int j = 0; j < TN; ++j) fout[i][j] = 0.f;

  for (int gt = 0; gt < NG; gt += GPT) {
    const int WT = GPT * WORDS;
    for (int t = tid; t < BM * WT; t += nthr) {
      int r = t / WT, w = t % WT;
      int m = m0 + r;
      sA[r][w] = (m < M) ? A[(long)m * K8 + gt * WORDS + w] : 0;
    }
    for (int t = tid; t < BN * WT; t += nthr) {
      int r = t / WT, w = t % WT;
      int n = n0 + r;
      sB[r][w] = (n < N) ? B[(long)n * K8 + gt * WORDS + w] : 0;
    }
    __syncthreads();

#pragma unroll 1
   for (int gg = 0; gg < GPT; ++gg) {
    const int g = gt + gg;

    int acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
      for (int j = 0; j < TN; ++j) acc[i][j] = 0;

#pragma unroll 1
    for (int w = gg * WORDS; w < (gg + 1) * WORDS; ++w) {
      int av[TM], bv[TN];
#pragma unroll
      for (int i = 0; i < TM; ++i) av[i] = sA[tm + i * STM][w];
#pragma unroll
      for (int j = 0; j < TN; ++j) bv[j] = sB[tn + j * STN][w];
#pragma unroll
      for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j)
          acc[i][j] = __builtin_amdgcn_sdot8(av[i], bv[j], acc[i][j], false);
    }

#pragma unroll
    for (int i = 0; i < TM; ++i) {
      int m = m0 + tm + i * STM;
      float as = (m < M) ? As[(long)m * NG + g] : 0.f;
#pragma unroll
      for (int j = 0; j < TN; ++j) {
        int n = n0 + tn + j * STN;
        float bs = (n < N) ? Bs[(long)n * NG + g] : 0.f;
        fout[i][j] += (float)acc[i][j] * as * bs;
      }
    }
   }
    __syncthreads();
  }

#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int j = 0; j < TN; ++j) {
      int m = m0 + tm + i * STM, n = n0 + tn + j * STN;
      if (m < M && n < N) C[(long)m * N + n] = fout[i][j];
    }
}


// ── Variant 2: LDS layout [word][row] and a contiguous microtile ──
// Idea: in variant 1, 16 multiplications take 8 separate LDS reads plus
// address arithmetic, about half of the instructions are useful. Here the four
// required rows lie SIDE BY SIDE, so they are taken with one 128-bit load:
// 2 LDS instructions instead of 8 for the same 16 multiplications.
// This adds no bank conflicts: neighbouring lanes read neighbouring quads of words,
// that is, a contiguous region rather than a strided one.
template <int BM, int BN, int TM, int TN, int GPT>
__global__ __launch_bounds__(256) void gemm_i4_v2(
    const int* __restrict__ A, const int* __restrict__ B,
    const float* __restrict__ As, const float* __restrict__ Bs,
    float* __restrict__ C, int M, int N, int K) {
  const int K8 = K / 8, NG = K / GS;
  const int tid = threadIdx.x;
  const int nthr = BM * BN / (TM * TN);
  const int STN = BN / TN;
  const int tm = (tid / STN) * TM;
  const int tn = (tid % STN) * TN;
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
  const int WT = GPT * WORDS;

  __shared__ int sA[GPT * WORDS][BM];
  __shared__ int sB[GPT * WORDS][BN];

  float fout[TM][TN];
#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int j = 0; j < TN; ++j) fout[i][j] = 0.f;

  for (int gt = 0; gt < NG; gt += GPT) {
    for (int t = tid; t < BM * WT; t += nthr) {
      int r = t / WT, w = t % WT;
      int m = m0 + r;
      sA[w][r] = (m < M) ? A[(long)m * K8 + gt * WORDS + w] : 0;
    }
    for (int t = tid; t < BN * WT; t += nthr) {
      int r = t / WT, w = t % WT;
      int n = n0 + r;
      sB[w][r] = (n < N) ? B[(long)n * K8 + gt * WORDS + w] : 0;
    }
    __syncthreads();

#pragma unroll 1
    for (int gg = 0; gg < GPT; ++gg) {
      const int g = gt + gg;
      int acc[TM][TN];
#pragma unroll
      for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = 0;

#pragma unroll 1
      for (int w = gg * WORDS; w < (gg + 1) * WORDS; ++w) {
        int av[TM], bv[TN];
        // Contiguous quads: the compiler combines them into ds_read_b128.
#pragma unroll
        for (int i = 0; i < TM; ++i) av[i] = sA[w][tm + i];
#pragma unroll
        for (int j = 0; j < TN; ++j) bv[j] = sB[w][tn + j];
#pragma unroll
        for (int i = 0; i < TM; ++i)
#pragma unroll
          for (int j = 0; j < TN; ++j)
            acc[i][j] = __builtin_amdgcn_sdot8(av[i], bv[j], acc[i][j], false);
      }

#pragma unroll
      for (int i = 0; i < TM; ++i) {
        int m = m0 + tm + i;
        float as = (m < M) ? As[(long)m * NG + g] : 0.f;
#pragma unroll
        for (int j = 0; j < TN; ++j) {
          int n = n0 + tn + j;
          float bs = (n < N) ? Bs[(long)n * NG + g] : 0.f;
          fout[i][j] += (float)acc[i][j] * as * bs;
        }
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int j = 0; j < TN; ++j) {
      int m = m0 + tm + i, n = n0 + tn + j;
      if (m < M && n < N) C[(long)m * N + n] = fout[i][j];
    }
}


// ── Variant 3: [word][row] + EXPLICIT 128-bit reads ──
// Variant 2 failed not because of the idea: I wrote a scalar loop and hoped
// that the compiler would combine it into ds_read_b128 itself. It does not, because it
// cannot prove the alignment, and the result was four separate strided reads,
// that is, a bank conflict.
//
// From the ISA document: conflicts are evaluated by PHASES, and for b128 a phase has 8 lanes.
// Eight lanes of four words each are exactly 32 banks, so the access is conflict-free
// by construction. Here the reads are explicit (type int4) and the alignment is guaranteed:
// the array is aligned to 16 bytes, BM and BN are multiples of 4, tm and tn of TM/TN.
typedef int int4v __attribute__((ext_vector_type(4)));

template <int BM, int BN, int TM, int TN, int GPT>
__global__ __launch_bounds__(256) void gemm_i4_v3(
    const int* __restrict__ A, const int* __restrict__ B,
    const float* __restrict__ As, const float* __restrict__ Bs,
    float* __restrict__ C, int M, int N, int K) {
  static_assert(TM == 4 && TN == 4, "variant 3 is designed for a 4x4 microtile");
  const int K8 = K / 8, NG = K / GS;
  const int tid = threadIdx.x;
  const int nthr = BM * BN / (TM * TN);
  const int STN = BN / TN;
  const int tm = (tid / STN) * TM;
  const int tn = (tid % STN) * TN;
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
  const int WT = GPT * WORDS;

  __shared__ __align__(16) int sA[GPT * WORDS][BM];
  __shared__ __align__(16) int sB[GPT * WORDS][BN];

  float fout[TM][TN];
#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int j = 0; j < TN; ++j) fout[i][j] = 0.f;

  for (int gt = 0; gt < NG; gt += GPT) {
    // ⚠️ Traversal order: the ROW changes fastest, not the word. In the
    // [word][row] layout neighbouring words are BM positions apart, that is,
    // BM mod 32 = 0 banks, so all lanes would write to ONE bank (a 32-way
    // conflict). Traversing by row makes the write contiguous.
    for (int t = tid; t < BM * WT; t += nthr) {
      int w = t / BM, r = t % BM;
      int m = m0 + r;
      sA[w][r] = (m < M) ? A[(long)m * K8 + gt * WORDS + w] : 0;
    }
    for (int t = tid; t < BN * WT; t += nthr) {
      int w = t / BN, r = t % BN;
      int n = n0 + r;
      sB[w][r] = (n < N) ? B[(long)n * K8 + gt * WORDS + w] : 0;
    }
    __syncthreads();

#pragma unroll 1
    for (int gg = 0; gg < GPT; ++gg) {
      const int g = gt + gg;
      int acc[TM][TN];
#pragma unroll
      for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = 0;

#pragma unroll 1
      for (int w = gg * WORDS; w < (gg + 1) * WORDS; ++w) {
        const int4v av = *(const int4v*)(&sA[w][tm]);
        const int4v bv = *(const int4v*)(&sB[w][tn]);
#pragma unroll
        for (int i = 0; i < TM; ++i)
#pragma unroll
          for (int j = 0; j < TN; ++j)
            acc[i][j] = __builtin_amdgcn_sdot8(av[i], bv[j], acc[i][j], false);
      }

#pragma unroll
      for (int i = 0; i < TM; ++i) {
        int m = m0 + tm + i;
        float as = (m < M) ? As[(long)m * NG + g] : 0.f;
#pragma unroll
        for (int j = 0; j < TN; ++j) {
          int n = n0 + tn + j;
          float bs = (n < N) ? Bs[(long)n * NG + g] : 0.f;
          fout[i][j] += (float)acc[i][j] * as * bs;
        }
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int j = 0; j < TN; ++j) {
      int m = m0 + tm + i, n = n0 + tn + j;
      if (m < M && n < N) C[(long)m * N + n] = fout[i][j];
    }
}


// ── Variant 4: variant 1 + read-ahead from LDS ──
// Measuring the instruction mix showed that in the hot block of variant 1, seven of 47
// instructions are s_waitcnt: multiplications wait for reads that have just been issued.
// Here the operands of the next word are requested BEFORE the computation on the
// current one starts, so the wait is overlapped by useful work.
// ⚠️ This is NOT the software pipeline of Triton, which hurt on RDNA2: there
// TILES in LDS were doubled and occupancy was cut, here it is only about eight
// registers.
template <int BM, int BN, int TM, int TN, int GPT>
__global__ __launch_bounds__(256) void gemm_i4_v4(
    const int* __restrict__ A, const int* __restrict__ B,
    const float* __restrict__ As, const float* __restrict__ Bs,
    float* __restrict__ C, int M, int N, int K) {
  const int K8 = K / 8, NG = K / GS;
  const int tid = threadIdx.x;
  const int nthr = BM * BN / (TM * TN);
  const int STM = BM / TM, STN = BN / TN;
  const int tm = tid / STN, tn = tid % STN;
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
  const int WT = GPT * WORDS;

  __shared__ int sA[BM][GPT * WORDS + 1];
  __shared__ int sB[BN][GPT * WORDS + 1];

  float fout[TM][TN];
#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int j = 0; j < TN; ++j) fout[i][j] = 0.f;

  for (int gt = 0; gt < NG; gt += GPT) {
    for (int t = tid; t < BM * WT; t += nthr) {
      int r = t / WT, w = t % WT;
      int m = m0 + r;
      sA[r][w] = (m < M) ? A[(long)m * K8 + gt * WORDS + w] : 0;
    }
    for (int t = tid; t < BN * WT; t += nthr) {
      int r = t / WT, w = t % WT;
      int n = n0 + r;
      sB[r][w] = (n < N) ? B[(long)n * K8 + gt * WORDS + w] : 0;
    }
    __syncthreads();

#pragma unroll 1
    for (int gg = 0; gg < GPT; ++gg) {
      const int g = gt + gg;
      int acc[TM][TN];
#pragma unroll
      for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = 0;

      const int w0 = gg * WORDS, w1 = (gg + 1) * WORDS;
      int av[TM], bv[TN], an[TM], bn[TN];
#pragma unroll
      for (int i = 0; i < TM; ++i) av[i] = sA[tm + i * STM][w0];
#pragma unroll
      for (int j = 0; j < TN; ++j) bv[j] = sB[tn + j * STN][w0];

#pragma unroll 1
      for (int w = w0; w < w1; ++w) {
        // Request the next word BEFORE computing on the current one.
        if (w + 1 < w1) {
#pragma unroll
          for (int i = 0; i < TM; ++i) an[i] = sA[tm + i * STM][w + 1];
#pragma unroll
          for (int j = 0; j < TN; ++j) bn[j] = sB[tn + j * STN][w + 1];
        }
#pragma unroll
        for (int i = 0; i < TM; ++i)
#pragma unroll
          for (int j = 0; j < TN; ++j)
            acc[i][j] = __builtin_amdgcn_sdot8(av[i], bv[j], acc[i][j], false);
#pragma unroll
        for (int i = 0; i < TM; ++i) av[i] = an[i];
#pragma unroll
        for (int j = 0; j < TN; ++j) bv[j] = bn[j];
      }

#pragma unroll
      for (int i = 0; i < TM; ++i) {
        int m = m0 + tm + i * STM;
        float as = (m < M) ? As[(long)m * NG + g] : 0.f;
#pragma unroll
        for (int j = 0; j < TN; ++j) {
          int n = n0 + tn + j * STN;
          float bs = (n < N) ? Bs[(long)n * NG + g] : 0.f;
          fout[i][j] += (float)acc[i][j] * as * bs;
        }
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int j = 0; j < TN; ++j) {
      int m = m0 + tm + i * STM, n = n0 + tn + j * STN;
      if (m < M && n < N) C[(long)m * N + n] = fout[i][j];
    }
}


// ── Variant 5: layout of variant 1, but reading PAIRS of words (ds_read_b64) ──
// The idea follows from the phase rule: for b64 a phase has 16 lanes. With padding to
// an even stride (WORDS+2 = 18 words), sixteen lanes reading neighbouring
// ROWS give addresses 18*l + w; modulo 32 these are sixteen different EVEN
// banks, and each lane takes two neighbouring words, exactly 32 banks in total, so
// there is no conflict. LDS instructions are half as many as in variant 1.
typedef int int2v __attribute__((ext_vector_type(2)));

template <int BM, int BN, int TM, int TN, int GPT>
__global__ __launch_bounds__(256) void gemm_i4_v5(
    const int* __restrict__ A, const int* __restrict__ B,
    const float* __restrict__ As, const float* __restrict__ Bs,
    float* __restrict__ C, int M, int N, int K) {
  const int K8 = K / 8, NG = K / GS;
  const int tid = threadIdx.x;
  const int nthr = BM * BN / (TM * TN);
  const int STM = BM / TM, STN = BN / TN;
  const int tm = tid / STN, tn = tid % STN;
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
  const int WT = GPT * WORDS;
  const int LD = GPT * WORDS + 2;  // EVEN stride, required for b64

  __shared__ __align__(8) int sA[BM][GPT * WORDS + 2];
  __shared__ __align__(8) int sB[BN][GPT * WORDS + 2];

  float fout[TM][TN];
#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int j = 0; j < TN; ++j) fout[i][j] = 0.f;

  for (int gt = 0; gt < NG; gt += GPT) {
    for (int t = tid; t < BM * WT; t += nthr) {
      int r = t / WT, w = t % WT;
      int m = m0 + r;
      sA[r][w] = (m < M) ? A[(long)m * K8 + gt * WORDS + w] : 0;
    }
    for (int t = tid; t < BN * WT; t += nthr) {
      int r = t / WT, w = t % WT;
      int n = n0 + r;
      sB[r][w] = (n < N) ? B[(long)n * K8 + gt * WORDS + w] : 0;
    }
    __syncthreads();

#pragma unroll 1
    for (int gg = 0; gg < GPT; ++gg) {
      const int g = gt + gg;
      int acc[TM][TN];
#pragma unroll
      for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = 0;

      // WORDS is even (16), and gg*WORDS is even too, so pairs do not cross group
      // boundaries and the 8-byte alignment holds.
#pragma unroll 1
      for (int w = gg * WORDS; w < (gg + 1) * WORDS; w += 2) {
        int2v av[TM], bv[TN];
#pragma unroll
        for (int i = 0; i < TM; ++i)
          av[i] = *(const int2v*)(&sA[tm + i * STM][w]);
#pragma unroll
        for (int j = 0; j < TN; ++j)
          bv[j] = *(const int2v*)(&sB[tn + j * STN][w]);
#pragma unroll
        for (int i = 0; i < TM; ++i)
#pragma unroll
          for (int j = 0; j < TN; ++j) {
            acc[i][j] = __builtin_amdgcn_sdot8(av[i][0], bv[j][0], acc[i][j], false);
            acc[i][j] = __builtin_amdgcn_sdot8(av[i][1], bv[j][1], acc[i][j], false);
          }
      }

#pragma unroll
      for (int i = 0; i < TM; ++i) {
        int m = m0 + tm + i * STM;
        float as = (m < M) ? As[(long)m * NG + g] : 0.f;
#pragma unroll
        for (int j = 0; j < TN; ++j) {
          int n = n0 + tn + j * STN;
          float bs = (n < N) ? Bs[(long)n * NG + g] : 0.f;
          fout[i][j] += (float)acc[i][j] * as * bs;
        }
      }
    }
    __syncthreads();
  }
  (void)LD;

#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int j = 0; j < TN; ++j) {
      int m = m0 + tm + i * STM, n = n0 + tn + j * STN;
      if (m < M && n < N) C[(long)m * N + n] = fout[i][j];
    }
}


// ── Diagnostic kernel: the same arithmetic WITHOUT LDS accesses in the loop ──
// ⚠️ COMPUTES WRONG RESULTS and is meant for measurement only. The operands are taken once
// before the loop, so only multiplications and the counter remain inside. If
// such a kernel reaches the density ceiling, LDS is the bottleneck; if it
// stops at the same ~29 TOPS, the limit is elsewhere.
template <int BM, int BN, int TM, int TN, int GPT>
__global__ __launch_bounds__(256) void gemm_i4_diag(
    const int* __restrict__ A, const int* __restrict__ B,
    const float* __restrict__ As, const float* __restrict__ Bs,
    float* __restrict__ C, int M, int N, int K) {
  const int K8 = K / 8, NG = K / GS;
  const int tid = threadIdx.x;
  const int STM = BM / TM, STN = BN / TN;
  const int tm = tid / STN, tn = tid % STN;
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;

  int av[TM], bv[TN];
#pragma unroll
  for (int i = 0; i < TM; ++i) av[i] = A[(long)(m0 + tm + i * STM) % M * K8];
#pragma unroll
  for (int j = 0; j < TN; ++j) bv[j] = B[(long)(n0 + tn + j * STN) % N * K8];

  float fout[TM][TN];
#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int j = 0; j < TN; ++j) fout[i][j] = 0.f;

  for (int g = 0; g < NG; ++g) {
    int acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
      for (int j = 0; j < TN; ++j) acc[i][j] = 0;
#pragma unroll 1
    for (int w = 0; w < WORDS; ++w) {
#pragma unroll
      for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j)
          acc[i][j] = __builtin_amdgcn_sdot8(av[i] + w, bv[j], acc[i][j], false);
    }
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
      for (int j = 0; j < TN; ++j) fout[i][j] += (float)acc[i][j] * 1e-6f;
  }

#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int j = 0; j < TN; ++j) {
      int m = m0 + tm + i * STM, n = n0 + tn + j * STN;
      if (m < M && n < N) C[(long)m * N + n] = fout[i][j];
    }
}


// ── Variant 6: operand exchange between lanes through DPP (quad_perm) ──
// A measurement showed that the kernel is limited by the LDS crossbar: without accessing it
// the same kernel gives 63.9 TOPS against 29.1. The crossbar delivers 32 words per clock
// regardless of instruction width, so it is the NUMBER of words read that must be reduced.
//
// Idea: the lanes of one quad need the same four columns of B.
// Let each read only ONE word of B and take the other three from its neighbours through
// quad_perm, a modifier of an arithmetic instruction that does not occupy the crossbar.
// Reads become 4 (A) + 1 (B) = 5 instead of 8.
//
// Layout: q = lane within the quad, Q = quad number.
//   quad columns:  cbase = (Q % 16) * 4, the lane reads cbase + q;
//   lane rows:     rbase = (Q / 16) * 16 + q * 4, then rbase + i.
// Because of this the four lanes of a quad have DIFFERENT rows and the same columns, so
// they do not duplicate work. Reads of A are broadcast (only 4 distinct addresses per wave),
// reads of B with the odd stride 17 give 32 distinct banks, so there are no conflicts.
template <int BM, int BN, int GPT>
__global__ __launch_bounds__(256) void gemm_i4_v6(
    const int* __restrict__ A, const int* __restrict__ B,
    const float* __restrict__ As, const float* __restrict__ Bs,
    float* __restrict__ C, int M, int N, int K) {
  const int TM = 4, TN = 4;
  const int K8 = K / 8, NG = K / GS;
  const int tid = threadIdx.x;
  const int nthr = BM * BN / (TM * TN);
  const int q = tid & 3, Q = tid >> 2;
  const int cbase = (Q % (BN / 4)) * 4;
  const int rbase = (Q / (BN / 4)) * (4 * TM) + q * TM;
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
  const int WT = GPT * WORDS;

  __shared__ int sA[BM][GPT * WORDS + 1];
  __shared__ int sB[BN][GPT * WORDS + 1];

  float fout[TM][TN];
#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int j = 0; j < TN; ++j) fout[i][j] = 0.f;

  for (int gt = 0; gt < NG; gt += GPT) {
    for (int t = tid; t < BM * WT; t += nthr) {
      int r = t / WT, w = t % WT;
      int m = m0 + r;
      sA[r][w] = (m < M) ? A[(long)m * K8 + gt * WORDS + w] : 0;
    }
    for (int t = tid; t < BN * WT; t += nthr) {
      int r = t / WT, w = t % WT;
      int n = n0 + r;
      sB[r][w] = (n < N) ? B[(long)n * K8 + gt * WORDS + w] : 0;
    }
    __syncthreads();

#pragma unroll 1
    for (int gg = 0; gg < GPT; ++gg) {
      const int g = gt + gg;
      int acc[TM][TN];
#pragma unroll
      for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = 0;

#pragma unroll 1
      for (int w = gg * WORDS; w < (gg + 1) * WORDS; ++w) {
        int av[TM];
#pragma unroll
        for (int i = 0; i < TM; ++i) av[i] = sA[rbase + i][w];
        const int bmine = sB[cbase + q][w];
        // quad_perm[k,k,k,k]: all four lanes of the quad take the value of
        // lane k. Codes 0x00, 0x55, 0xAA, 0xFF.
        int bv[TN];
        bv[0] = __builtin_amdgcn_mov_dpp(bmine, 0x00, 0xf, 0xf, true);
        bv[1] = __builtin_amdgcn_mov_dpp(bmine, 0x55, 0xf, 0xf, true);
        bv[2] = __builtin_amdgcn_mov_dpp(bmine, 0xAA, 0xf, 0xf, true);
        bv[3] = __builtin_amdgcn_mov_dpp(bmine, 0xFF, 0xf, 0xf, true);
#pragma unroll
        for (int i = 0; i < TM; ++i)
#pragma unroll
          for (int j = 0; j < TN; ++j)
            acc[i][j] = __builtin_amdgcn_sdot8(av[i], bv[j], acc[i][j], false);
      }

#pragma unroll
      for (int i = 0; i < TM; ++i) {
        int m = m0 + rbase + i;
        float as = (m < M) ? As[(long)m * NG + g] : 0.f;
#pragma unroll
        for (int j = 0; j < TN; ++j) {
          int n = n0 + cbase + j;
          float bs = (n < N) ? Bs[(long)n * NG + g] : 0.f;
          fout[i][j] += (float)acc[i][j] * as * bs;
        }
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int j = 0; j < TN; ++j) {
      int m = m0 + rbase + i, n = n0 + cbase + j;
      if (m < M && n < N) C[(long)m * N + n] = fout[i][j];
    }
}


// ── Diagnostic 2: fetching STAYS, only the LDS reads in the loop disappear ──
// ⚠️ The first diagnostic was flawed: it removed both the LDS reads AND all
// fetching from global memory, so it measured the sum of two causes. Here global
// reads, LDS writes and barriers stay exactly as in the working kernel, and in the
// inner loop the operands come from registers. COMPUTES WRONG RESULTS.
template <int BM, int BN, int TM, int TN, int GPT>
__global__ __launch_bounds__(256) void gemm_i4_diag2(
    const int* __restrict__ A, const int* __restrict__ B,
    const float* __restrict__ As, const float* __restrict__ Bs,
    float* __restrict__ C, int M, int N, int K) {
  const int K8 = K / 8, NG = K / GS;
  const int tid = threadIdx.x;
  const int nthr = BM * BN / (TM * TN);
  const int STM = BM / TM, STN = BN / TN;
  const int tm = tid / STN, tn = tid % STN;
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
  const int WT = GPT * WORDS;

  __shared__ int sA[BM][GPT * WORDS + 1];
  __shared__ int sB[BN][GPT * WORDS + 1];

  float fout[TM][TN];
#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int j = 0; j < TN; ++j) fout[i][j] = 0.f;

  int av[TM], bv[TN];
#pragma unroll
  for (int i = 0; i < TM; ++i) av[i] = i + tid;
#pragma unroll
  for (int j = 0; j < TN; ++j) bv[j] = j - tid;

  for (int gt = 0; gt < NG; gt += GPT) {
    for (int t = tid; t < BM * WT; t += nthr) {
      int r = t / WT, w = t % WT;
      int m = m0 + r;
      sA[r][w] = (m < M) ? A[(long)m * K8 + gt * WORDS + w] : 0;
    }
    for (int t = tid; t < BN * WT; t += nthr) {
      int r = t / WT, w = t % WT;
      int n = n0 + r;
      sB[r][w] = (n < N) ? B[(long)n * K8 + gt * WORDS + w] : 0;
    }
    __syncthreads();

#pragma unroll 1
    for (int gg = 0; gg < GPT; ++gg) {
      const int g = gt + gg;
      int acc[TM][TN];
#pragma unroll
      for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = 0;
#pragma unroll 1
      for (int w = gg * WORDS; w < (gg + 1) * WORDS; ++w) {
#pragma unroll
        for (int i = 0; i < TM; ++i)
#pragma unroll
          for (int j = 0; j < TN; ++j)
            acc[i][j] = __builtin_amdgcn_sdot8(av[i] + w, bv[j], acc[i][j], false);
      }
#pragma unroll
      for (int i = 0; i < TM; ++i) {
        int m = m0 + tm + i * STM;
        float as = (m < M) ? As[(long)m * NG + g] : 0.f;
#pragma unroll
        for (int j = 0; j < TN; ++j) {
          int n = n0 + tn + j * STN;
          float bs = (n < N) ? Bs[(long)n * NG + g] : 0.f;
          fout[i][j] += (float)acc[i][j] * as * bs;
        }
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int j = 0; j < TN; ++j) {
      int m = m0 + tm + i * STM, n = n0 + tn + j * STN;
      if (m < M && n < N) C[(long)m * N + n] = fout[i][j];
    }
}


// ── Variant 7: the same scheme, but a 128x128 TILE and 1024 threads ──
// Diagnostic 2 showed that the kernel is limited by fetching tiles from global
// memory, not by the LDS crossbar: removing ALL LDS reads in the loop gave only
// +5%. So the lever is fewer repeated reads, that is, a larger tile. Earlier
// 128x128 lost because it went with an 8x8 microtile and 249 registers; here
// the microtile stays 4x4 and threads are added, which does not touch registers.
template <int BM, int BN, int TM, int TN, int GPT>
__global__ __launch_bounds__(1024) void gemm_i4_v7(
    const int* __restrict__ A,    // [M, K/8]
    const int* __restrict__ B,    // [N, K/8]
    const float* __restrict__ As, // [M, K/GS]
    const float* __restrict__ Bs, // [N, K/GS]
    float* __restrict__ C, int M, int N, int K) {
  const int K8 = K / 8, NG = K / GS;
  const int tid = threadIdx.x;
  const int nthr = BM * BN / (TM * TN);
  // ⚠️ The microtile is STRIDED, not contiguous. With a contiguous one, neighbouring lanes
  // read rows with stride TN, and the LDS banks repeat every eight, so a
  // two-way conflict remains even with padding. Here neighbouring lanes take
  // NEIGHBOURING rows, the stride between banks becomes odd (padded row),
  // and 32 lanes fall into 32 banks.
  const int STM = BM / TM, STN = BN / TN;
  const int tm = tid / STN;
  const int tn = tid % STN;
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;

  // ⚠️ +1 padding word: without it a row has exactly 16 words, neighbouring rows
  // are shifted by 16 banks out of 32, and 32 lanes hit two banks (a 16-way
  // conflict). Padding makes the shift odd, so the rows fall into different
  // banks.
  // GPT groups per load: there are GPT times fewer barriers, and the
  // inner loop gets longer. The scales require reduction WITHIN a group, so
  // the accumulator is reset after every group, not at the end of the tile.
  __shared__ int sA[BM][GPT * WORDS + 1];
  __shared__ int sB[BN][GPT * WORDS + 1];

  float fout[TM][TN];
#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int j = 0; j < TN; ++j) fout[i][j] = 0.f;

  for (int gt = 0; gt < NG; gt += GPT) {
    const int WT = GPT * WORDS;
    for (int t = tid; t < BM * WT; t += nthr) {
      int r = t / WT, w = t % WT;
      int m = m0 + r;
      sA[r][w] = (m < M) ? A[(long)m * K8 + gt * WORDS + w] : 0;
    }
    for (int t = tid; t < BN * WT; t += nthr) {
      int r = t / WT, w = t % WT;
      int n = n0 + r;
      sB[r][w] = (n < N) ? B[(long)n * K8 + gt * WORDS + w] : 0;
    }
    __syncthreads();

#pragma unroll 1
   for (int gg = 0; gg < GPT; ++gg) {
    const int g = gt + gg;

    int acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
      for (int j = 0; j < TN; ++j) acc[i][j] = 0;

#pragma unroll 1
    for (int w = gg * WORDS; w < (gg + 1) * WORDS; ++w) {
      int av[TM], bv[TN];
#pragma unroll
      for (int i = 0; i < TM; ++i) av[i] = sA[tm + i * STM][w];
#pragma unroll
      for (int j = 0; j < TN; ++j) bv[j] = sB[tn + j * STN][w];
#pragma unroll
      for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j)
          acc[i][j] = __builtin_amdgcn_sdot8(av[i], bv[j], acc[i][j], false);
    }

#pragma unroll
    for (int i = 0; i < TM; ++i) {
      int m = m0 + tm + i * STM;
      float as = (m < M) ? As[(long)m * NG + g] : 0.f;
#pragma unroll
      for (int j = 0; j < TN; ++j) {
        int n = n0 + tn + j * STN;
        float bs = (n < N) ? Bs[(long)n * NG + g] : 0.f;
        fout[i][j] += (float)acc[i][j] * as * bs;
      }
    }
   }
    __syncthreads();
  }

#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int j = 0; j < TN; ++j) {
      int m = m0 + tm + i * STM, n = n0 + tn + j * STN;
      if (m < M && n < N) C[(long)m * N + n] = fout[i][j];
    }
}



// ── Variant 8: double buffering in LDS + read-ahead from global memory ──
// Diagnostic 2 (fetching present, no LDS reads in the loop) gave 30.60 against
// 29.06 for the working kernel, so the inner loop is almost free. A larger
// tile, which halves the VOLUME of global traffic, did not help either
// (24.7). So the cost is not the volume but the WAITING: after a barrier all threads stall
// until the next tile arrives.
//
// Here the global reads of the next tile are issued BEFORE computing on the current one,
// and the tiles lie in two buffers, so one barrier per group remains.
// ⚠️ This is not the tile doubling that hurt in the Triton attention kernels: there it
// halved the occupancy. Here LDS is 34.8 KiB of 64, and eight registers are
// added.
template <int BM, int BN, int TM, int TN>
__global__ __launch_bounds__(256) void gemm_i4_v8(
    const int* __restrict__ A, const int* __restrict__ B,
    const float* __restrict__ As, const float* __restrict__ Bs,
    float* __restrict__ C, int M, int N, int K) {
  const int K8 = K / 8, NG = K / GS;
  const int tid = threadIdx.x;
  const int nthr = BM * BN / (TM * TN);
  const int STM = BM / TM, STN = BN / TN;
  const int tm = tid / STN, tn = tid % STN;
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
  const int PA = BM * WORDS / nthr;   // number of words of A per thread
  const int PB = BN * WORDS / nthr;   // number of words of B per thread

  __shared__ int sA[2][BM][WORDS + 1];
  __shared__ int sB[2][BN][WORDS + 1];

  float fout[TM][TN];
#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int j = 0; j < TN; ++j) fout[i][j] = 0.f;

  int ra[PA > 0 ? PA : 1], rb[PB > 0 ? PB : 1];

  // First tile.
#pragma unroll
  for (int k = 0; k < PA; ++k) {
    int t = tid + k * nthr, r = t / WORDS, w = t % WORDS;
    int m = m0 + r;
    sA[0][r][w] = (m < M) ? A[(long)m * K8 + w] : 0;
  }
#pragma unroll
  for (int k = 0; k < PB; ++k) {
    int t = tid + k * nthr, r = t / WORDS, w = t % WORDS;
    int n = n0 + r;
    sB[0][r][w] = (n < N) ? B[(long)n * K8 + w] : 0;
  }
  __syncthreads();

  for (int g = 0; g < NG; ++g) {
    const int cur = g & 1, nxt = cur ^ 1;
    // Request the next tile BEFORE computing, the reads run in parallel.
    if (g + 1 < NG) {
#pragma unroll
      for (int k = 0; k < PA; ++k) {
        int t = tid + k * nthr, r = t / WORDS, w = t % WORDS;
        int m = m0 + r;
        ra[k] = (m < M) ? A[(long)m * K8 + (g + 1) * WORDS + w] : 0;
      }
#pragma unroll
      for (int k = 0; k < PB; ++k) {
        int t = tid + k * nthr, r = t / WORDS, w = t % WORDS;
        int n = n0 + r;
        rb[k] = (n < N) ? B[(long)n * K8 + (g + 1) * WORDS + w] : 0;
      }
    }

    int acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
      for (int j = 0; j < TN; ++j) acc[i][j] = 0;
#pragma unroll 1
    for (int w = 0; w < WORDS; ++w) {
      int av[TM], bv[TN];
#pragma unroll
      for (int i = 0; i < TM; ++i) av[i] = sA[cur][tm + i * STM][w];
#pragma unroll
      for (int j = 0; j < TN; ++j) bv[j] = sB[cur][tn + j * STN][w];
#pragma unroll
      for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j)
          acc[i][j] = __builtin_amdgcn_sdot8(av[i], bv[j], acc[i][j], false);
    }
#pragma unroll
    for (int i = 0; i < TM; ++i) {
      int m = m0 + tm + i * STM;
      float as = (m < M) ? As[(long)m * NG + g] : 0.f;
#pragma unroll
      for (int j = 0; j < TN; ++j) {
        int n = n0 + tn + j * STN;
        float bs = (n < N) ? Bs[(long)n * NG + g] : 0.f;
        fout[i][j] += (float)acc[i][j] * as * bs;
      }
    }

    if (g + 1 < NG) {
      __syncthreads();
#pragma unroll
      for (int k = 0; k < PA; ++k) {
        int t = tid + k * nthr, r = t / WORDS, w = t % WORDS;
        sA[nxt][r][w] = ra[k];
      }
#pragma unroll
      for (int k = 0; k < PB; ++k) {
        int t = tid + k * nthr, r = t / WORDS, w = t % WORDS;
        sB[nxt][r][w] = rb[k];
      }
      __syncthreads();
    }
  }

#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int j = 0; j < TN; ++j) {
      int m = m0 + tm + i * STM, n = n0 + tn + j * STN;
      if (m < M && n < N) C[(long)m * N + n] = fout[i][j];
    }
}


// ── Variant 9: variant 8 + WIDE global reads ──
template <int BM, int BN, int TM, int TN>
__global__ __launch_bounds__(256) void gemm_i4_v9(
    const int* __restrict__ A, const int* __restrict__ B,
    const float* __restrict__ As, const float* __restrict__ Bs,
    float* __restrict__ C, int M, int N, int K) {
  const int K8 = K / 8, NG = K / GS;
  const int tid = threadIdx.x;
  const int nthr = BM * BN / (TM * TN);
  const int STM = BM / TM, STN = BN / TN;
  const int tm = tid / STN, tn = tid % STN;
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
  const int PA = BM * WORDS / nthr;   // number of words of A per thread
  const int PB = BN * WORDS / nthr;   // number of words of B per thread

  __shared__ int sA[2][BM][WORDS + 1];
  __shared__ int sB[2][BN][WORDS + 1];

  float fout[TM][TN];
#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int j = 0; j < TN; ++j) fout[i][j] = 0.f;

  // ⚠️ Global reads are WIDE: one 128-bit read instead of four separate ones.
  // Each thread takes four NEIGHBOURING words of one row, so four threads
  // cover the row contiguously. The write to LDS stays as four words: the row
  // stride there is odd (17), so a 128-bit write cannot be aligned to it, and the
  // stride must not change: conflict-free reads in the loop depend on it.
  const int RPT = BM / (nthr / (WORDS / 4));  // rows per thread per pass
  int4v ra[(PA / 4) > 0 ? (PA / 4) : 1], rb[(PB / 4) > 0 ? (PB / 4) : 1];
  (void)RPT;

  // First tile.
  const int W4 = WORDS / 4;          // 128-bit chunks in a row
  const int rowsA = nthr / W4;       // number of rows the block takes per pass
#pragma unroll
  for (int k = 0; k < PA / 4; ++k) {
    int r = tid / W4 + k * rowsA, w = (tid % W4) * 4;
    int m = m0 + r;
    int4v v = (m < M) ? *(const int4v*)(&A[(long)m * K8 + w]) : (int4v)(0);
#pragma unroll
    for (int e = 0; e < 4; ++e) sA[0][r][w + e] = v[e];
  }
#pragma unroll
  for (int k = 0; k < PB / 4; ++k) {
    int r = tid / W4 + k * rowsA, w = (tid % W4) * 4;
    int n = n0 + r;
    int4v v = (n < N) ? *(const int4v*)(&B[(long)n * K8 + w]) : (int4v)(0);
#pragma unroll
    for (int e = 0; e < 4; ++e) sB[0][r][w + e] = v[e];
  }
  __syncthreads();

  for (int g = 0; g < NG; ++g) {
    const int cur = g & 1, nxt = cur ^ 1;
    // Request the next tile BEFORE computing, the reads run in parallel.
    if (g + 1 < NG) {
#pragma unroll
      for (int k = 0; k < PA / 4; ++k) {
        int r = tid / W4 + k * rowsA, w = (tid % W4) * 4;
        int m = m0 + r;
        ra[k] = (m < M) ? *(const int4v*)(&A[(long)m * K8 + (g + 1) * WORDS + w])
                        : (int4v)(0);
      }
#pragma unroll
      for (int k = 0; k < PB / 4; ++k) {
        int r = tid / W4 + k * rowsA, w = (tid % W4) * 4;
        int n = n0 + r;
        rb[k] = (n < N) ? *(const int4v*)(&B[(long)n * K8 + (g + 1) * WORDS + w])
                        : (int4v)(0);
      }
    }

    int acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
      for (int j = 0; j < TN; ++j) acc[i][j] = 0;
#pragma unroll 1
    for (int w = 0; w < WORDS; ++w) {
      int av[TM], bv[TN];
#pragma unroll
      for (int i = 0; i < TM; ++i) av[i] = sA[cur][tm + i * STM][w];
#pragma unroll
      for (int j = 0; j < TN; ++j) bv[j] = sB[cur][tn + j * STN][w];
#pragma unroll
      for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j)
          acc[i][j] = __builtin_amdgcn_sdot8(av[i], bv[j], acc[i][j], false);
    }
#pragma unroll
    for (int i = 0; i < TM; ++i) {
      int m = m0 + tm + i * STM;
      float as = (m < M) ? As[(long)m * NG + g] : 0.f;
#pragma unroll
      for (int j = 0; j < TN; ++j) {
        int n = n0 + tn + j * STN;
        float bs = (n < N) ? Bs[(long)n * NG + g] : 0.f;
        fout[i][j] += (float)acc[i][j] * as * bs;
      }
    }

    if (g + 1 < NG) {
      __syncthreads();
#pragma unroll
      for (int k = 0; k < PA / 4; ++k) {
        int r = tid / W4 + k * rowsA, w = (tid % W4) * 4;
#pragma unroll
        for (int e = 0; e < 4; ++e) sA[nxt][r][w + e] = ra[k][e];
      }
#pragma unroll
      for (int k = 0; k < PB / 4; ++k) {
        int r = tid / W4 + k * rowsA, w = (tid % W4) * 4;
#pragma unroll
        for (int e = 0; e < 4; ++e) sB[nxt][r][w + e] = rb[k][e];
      }
      __syncthreads();
    }
  }

#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int j = 0; j < TN; ++j) {
      int m = m0 + tm + i * STM, n = n0 + tn + j * STN;
      if (m < M && n < N) C[(long)m * N + n] = fout[i][j];
    }
}

// ── Variant 10: variant 9 with ONE barrier per group ──
// With double buffering the second barrier is redundant: in group g threads read buffer
// cur and write to nxt, so nobody reads what is being written. The only thing to
// guarantee is that the reads of buffer nxt at step g-1 have finished; the
// barrier at the end of step g-1 does exactly that.
template <int BM, int BN, int TM, int TN>
__global__ __launch_bounds__(256) void gemm_i4_v10(
    const int* __restrict__ A, const int* __restrict__ B,
    const float* __restrict__ As, const float* __restrict__ Bs,
    float* __restrict__ C, int M, int N, int K) {
  const int K8 = K / 8, NG = K / GS;
  const int tid = threadIdx.x;
  const int nthr = BM * BN / (TM * TN);
  const int STM = BM / TM, STN = BN / TN;
  const int tm = tid / STN, tn = tid % STN;
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
  const int PA = BM * WORDS / nthr;   // number of words of A per thread
  const int PB = BN * WORDS / nthr;   // number of words of B per thread

  __shared__ int sA[2][BM][WORDS + 1];
  __shared__ int sB[2][BN][WORDS + 1];

  float fout[TM][TN];
#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int j = 0; j < TN; ++j) fout[i][j] = 0.f;

  // ⚠️ Global reads are WIDE: one 128-bit read instead of four separate ones.
  // Each thread takes four NEIGHBOURING words of one row, so four threads
  // cover the row contiguously. The write to LDS stays as four words: the row
  // stride there is odd (17), so a 128-bit write cannot be aligned to it, and the
  // stride must not change: conflict-free reads in the loop depend on it.
  const int RPT = BM / (nthr / (WORDS / 4));  // rows per thread per pass
  int4v ra[(PA / 4) > 0 ? (PA / 4) : 1], rb[(PB / 4) > 0 ? (PB / 4) : 1];
  (void)RPT;

  // First tile.
  const int W4 = WORDS / 4;          // 128-bit chunks in a row
  const int rowsA = nthr / W4;       // number of rows the block takes per pass
#pragma unroll
  for (int k = 0; k < PA / 4; ++k) {
    int r = tid / W4 + k * rowsA, w = (tid % W4) * 4;
    int m = m0 + r;
    int4v v = (m < M) ? *(const int4v*)(&A[(long)m * K8 + w]) : (int4v)(0);
#pragma unroll
    for (int e = 0; e < 4; ++e) sA[0][r][w + e] = v[e];
  }
#pragma unroll
  for (int k = 0; k < PB / 4; ++k) {
    int r = tid / W4 + k * rowsA, w = (tid % W4) * 4;
    int n = n0 + r;
    int4v v = (n < N) ? *(const int4v*)(&B[(long)n * K8 + w]) : (int4v)(0);
#pragma unroll
    for (int e = 0; e < 4; ++e) sB[0][r][w + e] = v[e];
  }
  __syncthreads();

  for (int g = 0; g < NG; ++g) {
    const int cur = g & 1, nxt = cur ^ 1;
    // Request the next tile BEFORE computing, the reads run in parallel.
    if (g + 1 < NG) {
#pragma unroll
      for (int k = 0; k < PA / 4; ++k) {
        int r = tid / W4 + k * rowsA, w = (tid % W4) * 4;
        int m = m0 + r;
        ra[k] = (m < M) ? *(const int4v*)(&A[(long)m * K8 + (g + 1) * WORDS + w])
                        : (int4v)(0);
      }
#pragma unroll
      for (int k = 0; k < PB / 4; ++k) {
        int r = tid / W4 + k * rowsA, w = (tid % W4) * 4;
        int n = n0 + r;
        rb[k] = (n < N) ? *(const int4v*)(&B[(long)n * K8 + (g + 1) * WORDS + w])
                        : (int4v)(0);
      }
    }

    int acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
      for (int j = 0; j < TN; ++j) acc[i][j] = 0;
#pragma unroll 1
    for (int w = 0; w < WORDS; ++w) {
      int av[TM], bv[TN];
#pragma unroll
      for (int i = 0; i < TM; ++i) av[i] = sA[cur][tm + i * STM][w];
#pragma unroll
      for (int j = 0; j < TN; ++j) bv[j] = sB[cur][tn + j * STN][w];
#pragma unroll
      for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j)
          acc[i][j] = __builtin_amdgcn_sdot8(av[i], bv[j], acc[i][j], false);
    }
#pragma unroll
    for (int i = 0; i < TM; ++i) {
      int m = m0 + tm + i * STM;
      float as = (m < M) ? As[(long)m * NG + g] : 0.f;
#pragma unroll
      for (int j = 0; j < TN; ++j) {
        int n = n0 + tn + j * STN;
        float bs = (n < N) ? Bs[(long)n * NG + g] : 0.f;
        fout[i][j] += (float)acc[i][j] * as * bs;
      }
    }

    if (g + 1 < NG) {
#pragma unroll
      for (int k = 0; k < PA / 4; ++k) {
        int r = tid / W4 + k * rowsA, w = (tid % W4) * 4;
#pragma unroll
        for (int e = 0; e < 4; ++e) sA[nxt][r][w + e] = ra[k][e];
      }
#pragma unroll
      for (int k = 0; k < PB / 4; ++k) {
        int r = tid / W4 + k * rowsA, w = (tid % W4) * 4;
#pragma unroll
        for (int e = 0; e < 4; ++e) sB[nxt][r][w + e] = rb[k][e];
      }
      __syncthreads();
    }
  }

#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int j = 0; j < TN; ++j) {
      int m = m0 + tm + i * STM, n = n0 + tn + j * STN;
      if (m < M && n < N) C[(long)m * N + n] = fout[i][j];
    }
}

// ── Variant 11: variant 10, but TWO groups per fetch ──
// Half as many barriers, and twice as much work between them. The price is a twice
// larger LDS buffer and twice as many registers for read-ahead.
// With double buffering the second barrier is redundant: in group g threads read buffer
// cur and write to nxt, so nobody reads what is being written. The only thing to
// guarantee is that the reads of buffer nxt at step g-1 have finished; the
// barrier at the end of step g-1 does exactly that.
template <int BM, int BN, int TM, int TN>
__global__ __launch_bounds__(256) void gemm_i4_v11(
    const int* __restrict__ A, const int* __restrict__ B,
    const float* __restrict__ As, const float* __restrict__ Bs,
    float* __restrict__ C, int M, int N, int K) {
  const int K8 = K / 8, NG = K / GS;
  const int tid = threadIdx.x;
  const int nthr = BM * BN / (TM * TN);
  const int STM = BM / TM, STN = BN / TN;
  const int tm = tid / STN, tn = tid % STN;
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
  const int PA = BM * 2 * WORDS / nthr;   // number of words of A per thread
  const int PB = BN * 2 * WORDS / nthr;   // number of words of B per thread

  __shared__ int sA[2][BM][2 * WORDS + 1];
  __shared__ int sB[2][BN][2 * WORDS + 1];

  float fout[TM][TN];
#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int j = 0; j < TN; ++j) fout[i][j] = 0.f;

  // ⚠️ Global reads are WIDE: one 128-bit read instead of four separate ones.
  // Each thread takes four NEIGHBOURING words of one row, so four threads
  // cover the row contiguously. The write to LDS stays as four words: the row
  // stride there is odd (17), so a 128-bit write cannot be aligned to it, and the
  // stride must not change: conflict-free reads in the loop depend on it.
  const int RPT = BM / (nthr / (WORDS / 4));  // rows per thread per pass
  int4v ra[(PA / 4) > 0 ? (PA / 4) : 1], rb[(PB / 4) > 0 ? (PB / 4) : 1];
  (void)RPT;

  // First tile.
  const int W4 = 2 * WORDS / 4;          // 128-bit chunks in a row
  const int rowsA = nthr / W4;       // number of rows the block takes per pass
#pragma unroll
  for (int k = 0; k < PA / 4; ++k) {
    int r = tid / W4 + k * rowsA, w = (tid % W4) * 4;
    int m = m0 + r;
    int4v v = (m < M) ? *(const int4v*)(&A[(long)m * K8 + w]) : (int4v)(0);
#pragma unroll
    for (int e = 0; e < 4; ++e) sA[0][r][w + e] = v[e];
  }
#pragma unroll
  for (int k = 0; k < PB / 4; ++k) {
    int r = tid / W4 + k * rowsA, w = (tid % W4) * 4;
    int n = n0 + r;
    int4v v = (n < N) ? *(const int4v*)(&B[(long)n * K8 + w]) : (int4v)(0);
#pragma unroll
    for (int e = 0; e < 4; ++e) sB[0][r][w + e] = v[e];
  }
  __syncthreads();

  for (int g = 0; g < NG; g += 2) {
    // ⚠️ g grows BY TWO, so `g & 1` would always be zero and the kernel would read
    // a stale buffer. Alternate by the ITERATION number.
    const int cur = (g >> 1) & 1, nxt = cur ^ 1;
    // Request the next tile BEFORE computing, the reads run in parallel.
    if (g + 2 < NG) {
#pragma unroll
      for (int k = 0; k < PA / 4; ++k) {
        int r = tid / W4 + k * rowsA, w = (tid % W4) * 4;
        int m = m0 + r;
        ra[k] = (m < M) ? *(const int4v*)(&A[(long)m * K8 + (g + 2) * WORDS + w])
                        : (int4v)(0);
      }
#pragma unroll
      for (int k = 0; k < PB / 4; ++k) {
        int r = tid / W4 + k * rowsA, w = (tid % W4) * 4;
        int n = n0 + r;
        rb[k] = (n < N) ? *(const int4v*)(&B[(long)n * K8 + (g + 2) * WORDS + w])
                        : (int4v)(0);
      }
    }

#pragma unroll 1
   for (int gg = 0; gg < 2 && g + gg < NG; ++gg) {
    int acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
      for (int j = 0; j < TN; ++j) acc[i][j] = 0;
#pragma unroll 1
    for (int w = gg * WORDS; w < (gg + 1) * WORDS; ++w) {
      int av[TM], bv[TN];
#pragma unroll
      for (int i = 0; i < TM; ++i) av[i] = sA[cur][tm + i * STM][w];
#pragma unroll
      for (int j = 0; j < TN; ++j) bv[j] = sB[cur][tn + j * STN][w];
#pragma unroll
      for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j)
          acc[i][j] = __builtin_amdgcn_sdot8(av[i], bv[j], acc[i][j], false);
    }
#pragma unroll
    for (int i = 0; i < TM; ++i) {
      int m = m0 + tm + i * STM;
      float as = (m < M) ? As[(long)m * NG + g + gg] : 0.f;
#pragma unroll
      for (int j = 0; j < TN; ++j) {
        int n = n0 + tn + j * STN;
        float bs = (n < N) ? Bs[(long)n * NG + g + gg] : 0.f;
        fout[i][j] += (float)acc[i][j] * as * bs;
      }
    }
   }

    if (g + 2 < NG) {
#pragma unroll
      for (int k = 0; k < PA / 4; ++k) {
        int r = tid / W4 + k * rowsA, w = (tid % W4) * 4;
#pragma unroll
        for (int e = 0; e < 4; ++e) sA[nxt][r][w + e] = ra[k][e];
      }
#pragma unroll
      for (int k = 0; k < PB / 4; ++k) {
        int r = tid / W4 + k * rowsA, w = (tid % W4) * 4;
#pragma unroll
        for (int e = 0; e < 4; ++e) sB[nxt][r][w + e] = rb[k][e];
      }
      __syncthreads();
    }
  }

#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int j = 0; j < TN; ++j) {
      int m = m0 + tm + i * STM, n = n0 + tn + j * STN;
      if (m < M && n < N) C[(long)m * N + n] = fout[i][j];
    }
}

// ── Variant 12: group scales go through LDS too ──
// Isolating the factors showed that the main consumer is scale processing:
// without it the same kernel gives 73.2 TOPS instead of 36.7. The reason: As and Bs were read
// from GLOBAL memory right in the epilogue of every group, 8+4 reads per thread
// with full latency, and the conversion of the accumulators depends on them.
// Here they are fetched into LDS together with the tiles: 128+64 values per group against
// 256x12 separate reads.
// Half as many barriers, and twice as much work between them. The price is a twice
// larger LDS buffer and twice as many registers for read-ahead.
// With double buffering the second barrier is redundant: in group g threads read buffer
// cur and write to nxt, so nobody reads what is being written. The only thing to
// guarantee is that the reads of buffer nxt at step g-1 have finished; the
// barrier at the end of step g-1 does exactly that.
template <int BM, int BN, int TM, int TN>
__global__ __launch_bounds__(256) void gemm_i4_v12(
    const int* __restrict__ A, const int* __restrict__ B,
    const float* __restrict__ As, const float* __restrict__ Bs,
    float* __restrict__ C, int M, int N, int K) {
  const int K8 = K / 8, NG = K / GS;
  const int tid = threadIdx.x;
  const int nthr = BM * BN / (TM * TN);
  const int STM = BM / TM, STN = BN / TN;
  const int tm = tid / STN, tn = tid % STN;
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
  const int PA = BM * 2 * WORDS / nthr;   // number of words of A per thread
  const int PB = BN * 2 * WORDS / nthr;   // number of words of B per thread

  __shared__ int sA[2][BM][2 * WORDS + 1];
  __shared__ int sB[2][BN][2 * WORDS + 1];
  __shared__ float sAs[2][2][BM];   // [buffer][group in pair][row]
  __shared__ float sBs[2][2][BN];

  float fout[TM][TN];
#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int j = 0; j < TN; ++j) fout[i][j] = 0.f;

  // ⚠️ Global reads are WIDE: one 128-bit read instead of four separate ones.
  // Each thread takes four NEIGHBOURING words of one row, so four threads
  // cover the row contiguously. The write to LDS stays as four words: the row
  // stride there is odd (17), so a 128-bit write cannot be aligned to it, and the
  // stride must not change: conflict-free reads in the loop depend on it.
  const int RPT = BM / (nthr / (WORDS / 4));  // rows per thread per pass
  int4v ra[(PA / 4) > 0 ? (PA / 4) : 1], rb[(PB / 4) > 0 ? (PB / 4) : 1];
  (void)RPT;

  // First tile.
  const int W4 = 2 * WORDS / 4;          // 128-bit chunks in a row
  const int rowsA = nthr / W4;       // number of rows the block takes per pass
#pragma unroll
  for (int k = 0; k < PA / 4; ++k) {
    int r = tid / W4 + k * rowsA, w = (tid % W4) * 4;
    int m = m0 + r;
    int4v v = (m < M) ? *(const int4v*)(&A[(long)m * K8 + w]) : (int4v)(0);
#pragma unroll
    for (int e = 0; e < 4; ++e) sA[0][r][w + e] = v[e];
  }
#pragma unroll
  for (int k = 0; k < PB / 4; ++k) {
    int r = tid / W4 + k * rowsA, w = (tid % W4) * 4;
    int n = n0 + r;
    int4v v = (n < N) ? *(const int4v*)(&B[(long)n * K8 + w]) : (int4v)(0);
#pragma unroll
    for (int e = 0; e < 4; ++e) sB[0][r][w + e] = v[e];
  }
  for (int t = tid; t < 2 * BM; t += nthr) {
    int gg = t / BM, r = t % BM, m = m0 + r;
    sAs[0][gg][r] = (m < M) ? As[(long)m * NG + gg] : 0.f;
  }
  for (int t = tid; t < 2 * BN; t += nthr) {
    int gg = t / BN, r = t % BN, n = n0 + r;
    sBs[0][gg][r] = (n < N) ? Bs[(long)n * NG + gg] : 0.f;
  }
  __syncthreads();

  for (int g = 0; g < NG; g += 2) {
    // ⚠️ g grows BY TWO, so `g & 1` would always be zero and the kernel would read
    // a stale buffer. Alternate by the ITERATION number.
    const int cur = (g >> 1) & 1, nxt = cur ^ 1;
    // Request the next tile BEFORE computing, the reads run in parallel.
    if (g + 2 < NG) {
#pragma unroll
      for (int k = 0; k < PA / 4; ++k) {
        int r = tid / W4 + k * rowsA, w = (tid % W4) * 4;
        int m = m0 + r;
        ra[k] = (m < M) ? *(const int4v*)(&A[(long)m * K8 + (g + 2) * WORDS + w])
                        : (int4v)(0);
      }
#pragma unroll
      for (int k = 0; k < PB / 4; ++k) {
        int r = tid / W4 + k * rowsA, w = (tid % W4) * 4;
        int n = n0 + r;
        rb[k] = (n < N) ? *(const int4v*)(&B[(long)n * K8 + (g + 2) * WORDS + w])
                        : (int4v)(0);
      }
    }

#pragma unroll 1
   for (int gg = 0; gg < 2 && g + gg < NG; ++gg) {
    int acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
      for (int j = 0; j < TN; ++j) acc[i][j] = 0;
#pragma unroll 1
    for (int w = gg * WORDS; w < (gg + 1) * WORDS; ++w) {
      int av[TM], bv[TN];
#pragma unroll
      for (int i = 0; i < TM; ++i) av[i] = sA[cur][tm + i * STM][w];
#pragma unroll
      for (int j = 0; j < TN; ++j) bv[j] = sB[cur][tn + j * STN][w];
#pragma unroll
      for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j)
          acc[i][j] = __builtin_amdgcn_sdot8(av[i], bv[j], acc[i][j], false);
    }
#pragma unroll
    for (int i = 0; i < TM; ++i) {
      int m = m0 + tm + i * STM;
      float as = sAs[cur][gg][tm + i * STM];
#pragma unroll
      for (int j = 0; j < TN; ++j) {
        int n = n0 + tn + j * STN;
        float bs = sBs[cur][gg][tn + j * STN];
        fout[i][j] += (float)acc[i][j] * as * bs;
      }
    }
   }

    if (g + 2 < NG) {
#pragma unroll
      for (int k = 0; k < PA / 4; ++k) {
        int r = tid / W4 + k * rowsA, w = (tid % W4) * 4;
#pragma unroll
        for (int e = 0; e < 4; ++e) sA[nxt][r][w + e] = ra[k][e];
      }
#pragma unroll
      for (int k = 0; k < PB / 4; ++k) {
        int r = tid / W4 + k * rowsA, w = (tid % W4) * 4;
#pragma unroll
        for (int e = 0; e < 4; ++e) sB[nxt][r][w + e] = rb[k][e];
      }
      // Scales of the next pair of groups go to LDS too. Without this line the kernel reads
      // the scales of the FIRST pair for all groups and computes wrong results while staying
      // fast: that is exactly what happened on the first attempt.
      for (int t = tid; t < 2 * BM; t += nthr) {
        int gg2 = t / BM, r = t % BM, m = m0 + r;
        sAs[nxt][gg2][r] = (m < M) ? As[(long)m * NG + g + 2 + gg2] : 0.f;
      }
      for (int t = tid; t < 2 * BN; t += nthr) {
        int gg2 = t / BN, r = t % BN, n = n0 + r;
        sBs[nxt][gg2][r] = (n < N) ? Bs[(long)n * NG + g + 2 + gg2] : 0.f;
      }
      __syncthreads();
    }
  }

#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int j = 0; j < TN; ++j) {
      int m = m0 + tm + i * STM, n = n0 + tn + j * STN;
      if (m < M && n < N) C[(long)m * N + n] = fout[i][j];
    }
}

// ── Variant 13: variant 12 + reading LDS in PAIRS of words ──
// Loop unrolling was tried and rejected (50.1 -> 46.2 with factor 8):
// each unrolled iteration holds one more set of addresses, registers grow
// from 136 to 220. The goal of unrolling, a larger share of useful instructions,
// was reached differently: a pair of words per ds_read_b64 gives 6 reads per word
// instead of 12.
// ⚠️ The same technique in variant 5 gave nothing: the limit then was the scales.
// Isolating the factors showed that the main consumer is scale processing:
// without it the same kernel gives 73.2 TOPS instead of 36.7. The reason: As and Bs were read
// from GLOBAL memory right in the epilogue of every group, 8+4 reads per thread
// with full latency, and the conversion of the accumulators depends on them.
// Here they are fetched into LDS together with the tiles: 128+64 values per group against
// 256x12 separate reads.
// Half as many barriers, and twice as much work between them. The price is a twice
// larger LDS buffer and twice as many registers for read-ahead.
// With double buffering the second barrier is redundant: in group g threads read buffer
// cur and write to nxt, so nobody reads what is being written. The only thing to
// guarantee is that the reads of buffer nxt at step g-1 have finished; the
// barrier at the end of step g-1 does exactly that.
template <int BM, int BN, int TM, int TN>
__global__ __launch_bounds__(256) void gemm_i4_v13(
    const int* __restrict__ A, const int* __restrict__ B,
    const float* __restrict__ As, const float* __restrict__ Bs,
    float* __restrict__ C, int M, int N, int K) {
  const int K8 = K / 8, NG = K / GS;
  const int tid = threadIdx.x;
  const int nthr = BM * BN / (TM * TN);
  const int STM = BM / TM, STN = BN / TN;
  const int tm = tid / STN, tn = tid % STN;
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
  const int PA = BM * 2 * WORDS / nthr;   // number of words of A per thread
  const int PB = BN * 2 * WORDS / nthr;   // number of words of B per thread

  __shared__ __align__(8) int sA[2][BM][2 * WORDS + 2];
  __shared__ __align__(8) int sB[2][BN][2 * WORDS + 2];
  __shared__ float sAs[2][2][BM];   // [buffer][group in pair][row]
  __shared__ float sBs[2][2][BN];

  float fout[TM][TN];
#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int j = 0; j < TN; ++j) fout[i][j] = 0.f;

  // ⚠️ Global reads are WIDE: one 128-bit read instead of four separate ones.
  // Each thread takes four NEIGHBOURING words of one row, so four threads
  // cover the row contiguously. The write to LDS stays as four words: the row
  // stride there is odd (17), so a 128-bit write cannot be aligned to it, and the
  // stride must not change: conflict-free reads in the loop depend on it.
  const int RPT = BM / (nthr / (WORDS / 4));  // rows per thread per pass
  int4v ra[(PA / 4) > 0 ? (PA / 4) : 1], rb[(PB / 4) > 0 ? (PB / 4) : 1];
  (void)RPT;

  // First tile.
  const int W4 = 2 * WORDS / 4;          // 128-bit chunks in a row
  const int rowsA = nthr / W4;       // number of rows the block takes per pass
#pragma unroll
  for (int k = 0; k < PA / 4; ++k) {
    int r = tid / W4 + k * rowsA, w = (tid % W4) * 4;
    int m = m0 + r;
    int4v v = (m < M) ? *(const int4v*)(&A[(long)m * K8 + w]) : (int4v)(0);
#pragma unroll
    for (int e = 0; e < 4; ++e) sA[0][r][w + e] = v[e];
  }
#pragma unroll
  for (int k = 0; k < PB / 4; ++k) {
    int r = tid / W4 + k * rowsA, w = (tid % W4) * 4;
    int n = n0 + r;
    int4v v = (n < N) ? *(const int4v*)(&B[(long)n * K8 + w]) : (int4v)(0);
#pragma unroll
    for (int e = 0; e < 4; ++e) sB[0][r][w + e] = v[e];
  }
  for (int t = tid; t < 2 * BM; t += nthr) {
    int gg = t / BM, r = t % BM, m = m0 + r;
    sAs[0][gg][r] = (m < M) ? As[(long)m * NG + gg] : 0.f;
  }
  for (int t = tid; t < 2 * BN; t += nthr) {
    int gg = t / BN, r = t % BN, n = n0 + r;
    sBs[0][gg][r] = (n < N) ? Bs[(long)n * NG + gg] : 0.f;
  }
  __syncthreads();

  for (int g = 0; g < NG; g += 2) {
    // ⚠️ g grows BY TWO, so `g & 1` would always be zero and the kernel would read
    // a stale buffer. Alternate by the ITERATION number.
    const int cur = (g >> 1) & 1, nxt = cur ^ 1;
    // Request the next tile BEFORE computing, the reads run in parallel.
    if (g + 2 < NG) {
#pragma unroll
      for (int k = 0; k < PA / 4; ++k) {
        int r = tid / W4 + k * rowsA, w = (tid % W4) * 4;
        int m = m0 + r;
        ra[k] = (m < M) ? *(const int4v*)(&A[(long)m * K8 + (g + 2) * WORDS + w])
                        : (int4v)(0);
      }
#pragma unroll
      for (int k = 0; k < PB / 4; ++k) {
        int r = tid / W4 + k * rowsA, w = (tid % W4) * 4;
        int n = n0 + r;
        rb[k] = (n < N) ? *(const int4v*)(&B[(long)n * K8 + (g + 2) * WORDS + w])
                        : (int4v)(0);
      }
    }

#pragma unroll 1
   for (int gg = 0; gg < 2 && g + gg < NG; ++gg) {
    int acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
      for (int j = 0; j < TN; ++j) acc[i][j] = 0;
#pragma unroll 1
    for (int w = gg * WORDS; w < (gg + 1) * WORDS; w += 2) {
      int2v av[TM], bv[TN];
#pragma unroll
      for (int i = 0; i < TM; ++i)
        av[i] = *(const int2v*)(&sA[cur][tm + i * STM][w]);
#pragma unroll
      for (int j = 0; j < TN; ++j)
        bv[j] = *(const int2v*)(&sB[cur][tn + j * STN][w]);
#pragma unroll
      for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) {
          acc[i][j] = __builtin_amdgcn_sdot8(av[i][0], bv[j][0], acc[i][j], false);
          acc[i][j] = __builtin_amdgcn_sdot8(av[i][1], bv[j][1], acc[i][j], false);
        }
    }
#pragma unroll
    for (int i = 0; i < TM; ++i) {
      int m = m0 + tm + i * STM;
      float as = sAs[cur][gg][tm + i * STM];
#pragma unroll
      for (int j = 0; j < TN; ++j) {
        int n = n0 + tn + j * STN;
        float bs = sBs[cur][gg][tn + j * STN];
        fout[i][j] += (float)acc[i][j] * as * bs;
      }
    }
   }

    if (g + 2 < NG) {
#pragma unroll
      for (int k = 0; k < PA / 4; ++k) {
        int r = tid / W4 + k * rowsA, w = (tid % W4) * 4;
#pragma unroll
        for (int e = 0; e < 4; ++e) sA[nxt][r][w + e] = ra[k][e];
      }
#pragma unroll
      for (int k = 0; k < PB / 4; ++k) {
        int r = tid / W4 + k * rowsA, w = (tid % W4) * 4;
#pragma unroll
        for (int e = 0; e < 4; ++e) sB[nxt][r][w + e] = rb[k][e];
      }
      // Scales of the next pair of groups go to LDS too. Without this line the kernel reads
      // the scales of the FIRST pair for all groups and computes wrong results while staying
      // fast: that is exactly what happened on the first attempt.
      for (int t = tid; t < 2 * BM; t += nthr) {
        int gg2 = t / BM, r = t % BM, m = m0 + r;
        sAs[nxt][gg2][r] = (m < M) ? As[(long)m * NG + g + 2 + gg2] : 0.f;
      }
      for (int t = tid; t < 2 * BN; t += nthr) {
        int gg2 = t / BN, r = t % BN, n = n0 + r;
        sBs[nxt][gg2][r] = (n < N) ? Bs[(long)n * NG + g + 2 + gg2] : 0.f;
      }
      __syncthreads();
    }
  }

#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int j = 0; j < TN; ++j) {
      int m = m0 + tm + i * STM, n = n0 + tn + j * STN;
      if (m < M && n < N) C[(long)m * N + n] = fout[i][j];
    }
}

// ── Variant 16: variant 13 + s_setprio around the fetch ──
// A technique from the Tensile assembly kernels: before issuing global reads,
// raise the wave priority, then restore it. The scheduler then issues the
// fetch early and does not let it get lost among the multiplications.
// Loop unrolling was tried and rejected (50.1 -> 46.2 with factor 8):
// each unrolled iteration holds one more set of addresses, registers grow
// from 136 to 220. The goal of unrolling, a larger share of useful instructions,
// was reached differently: a pair of words per ds_read_b64 gives 6 reads per word
// instead of 12.
// ⚠️ The same technique in variant 5 gave nothing: the limit then was the scales.
// Isolating the factors showed that the main consumer is scale processing:
// without it the same kernel gives 73.2 TOPS instead of 36.7. The reason: As and Bs were read
// from GLOBAL memory right in the epilogue of every group, 8+4 reads per thread
// with full latency, and the conversion of the accumulators depends on them.
// Here they are fetched into LDS together with the tiles: 128+64 values per group against
// 256x12 separate reads.
// Half as many barriers, and twice as much work between them. The price is a twice
// larger LDS buffer and twice as many registers for read-ahead.
// With double buffering the second barrier is redundant: in group g threads read buffer
// cur and write to nxt, so nobody reads what is being written. The only thing to
// guarantee is that the reads of buffer nxt at step g-1 have finished; the
// barrier at the end of step g-1 does exactly that.
template <int BM, int BN, int TM, int TN>
__global__ __launch_bounds__(256) void gemm_i4_v16(
    const int* __restrict__ A, const int* __restrict__ B,
    const float* __restrict__ As, const float* __restrict__ Bs,
    float* __restrict__ C, int M, int N, int K) {
  const int K8 = K / 8, NG = K / GS;
  const int tid = threadIdx.x;
  const int nthr = BM * BN / (TM * TN);
  const int STM = BM / TM, STN = BN / TN;
  const int tm = tid / STN, tn = tid % STN;
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
  const int PA = BM * 2 * WORDS / nthr;   // number of words of A per thread
  const int PB = BN * 2 * WORDS / nthr;   // number of words of B per thread

  __shared__ __align__(8) int sA[2][BM][2 * WORDS + 2];
  __shared__ __align__(8) int sB[2][BN][2 * WORDS + 2];
  __shared__ float sAs[2][2][BM];   // [buffer][group in pair][row]
  __shared__ float sBs[2][2][BN];

  float fout[TM][TN];
#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int j = 0; j < TN; ++j) fout[i][j] = 0.f;

  // ⚠️ Global reads are WIDE: one 128-bit read instead of four separate ones.
  // Each thread takes four NEIGHBOURING words of one row, so four threads
  // cover the row contiguously. The write to LDS stays as four words: the row
  // stride there is odd (17), so a 128-bit write cannot be aligned to it, and the
  // stride must not change: conflict-free reads in the loop depend on it.
  const int RPT = BM / (nthr / (WORDS / 4));  // rows per thread per pass
  int4v ra[(PA / 4) > 0 ? (PA / 4) : 1], rb[(PB / 4) > 0 ? (PB / 4) : 1];
  (void)RPT;

  // First tile.
  const int W4 = 2 * WORDS / 4;          // 128-bit chunks in a row
  const int rowsA = nthr / W4;       // number of rows the block takes per pass
#pragma unroll
  for (int k = 0; k < PA / 4; ++k) {
    int r = tid / W4 + k * rowsA, w = (tid % W4) * 4;
    int m = m0 + r;
    int4v v = (m < M) ? *(const int4v*)(&A[(long)m * K8 + w]) : (int4v)(0);
#pragma unroll
    for (int e = 0; e < 4; ++e) sA[0][r][w + e] = v[e];
  }
#pragma unroll
  for (int k = 0; k < PB / 4; ++k) {
    int r = tid / W4 + k * rowsA, w = (tid % W4) * 4;
    int n = n0 + r;
    int4v v = (n < N) ? *(const int4v*)(&B[(long)n * K8 + w]) : (int4v)(0);
#pragma unroll
    for (int e = 0; e < 4; ++e) sB[0][r][w + e] = v[e];
  }
  for (int t = tid; t < 2 * BM; t += nthr) {
    int gg = t / BM, r = t % BM, m = m0 + r;
    sAs[0][gg][r] = (m < M) ? As[(long)m * NG + gg] : 0.f;
  }
  for (int t = tid; t < 2 * BN; t += nthr) {
    int gg = t / BN, r = t % BN, n = n0 + r;
    sBs[0][gg][r] = (n < N) ? Bs[(long)n * NG + gg] : 0.f;
  }
  __syncthreads();

  for (int g = 0; g < NG; g += 2) {
    // ⚠️ g grows BY TWO, so `g & 1` would always be zero and the kernel would read
    // a stale buffer. Alternate by the ITERATION number.
    const int cur = (g >> 1) & 1, nxt = cur ^ 1;
    // Request the next tile BEFORE computing, the reads run in parallel.
    if (g + 2 < NG) {
      __builtin_amdgcn_s_setprio(1);
#pragma unroll
      for (int k = 0; k < PA / 4; ++k) {
        int r = tid / W4 + k * rowsA, w = (tid % W4) * 4;
        int m = m0 + r;
        ra[k] = (m < M) ? *(const int4v*)(&A[(long)m * K8 + (g + 2) * WORDS + w])
                        : (int4v)(0);
      }
#pragma unroll
      for (int k = 0; k < PB / 4; ++k) {
        int r = tid / W4 + k * rowsA, w = (tid % W4) * 4;
        int n = n0 + r;
        rb[k] = (n < N) ? *(const int4v*)(&B[(long)n * K8 + (g + 2) * WORDS + w])
                        : (int4v)(0);
      }
    }

#pragma unroll 1
   for (int gg = 0; gg < 2 && g + gg < NG; ++gg) {
    __builtin_amdgcn_s_setprio(0);
    int acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
      for (int j = 0; j < TN; ++j) acc[i][j] = 0;
#pragma unroll 1
    for (int w = gg * WORDS; w < (gg + 1) * WORDS; w += 2) {
      int2v av[TM], bv[TN];
#pragma unroll
      for (int i = 0; i < TM; ++i)
        av[i] = *(const int2v*)(&sA[cur][tm + i * STM][w]);
#pragma unroll
      for (int j = 0; j < TN; ++j)
        bv[j] = *(const int2v*)(&sB[cur][tn + j * STN][w]);
#pragma unroll
      for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) {
          acc[i][j] = __builtin_amdgcn_sdot8(av[i][0], bv[j][0], acc[i][j], false);
          acc[i][j] = __builtin_amdgcn_sdot8(av[i][1], bv[j][1], acc[i][j], false);
        }
    }
#pragma unroll
    for (int i = 0; i < TM; ++i) {
      int m = m0 + tm + i * STM;
      float as = sAs[cur][gg][tm + i * STM];
#pragma unroll
      for (int j = 0; j < TN; ++j) {
        int n = n0 + tn + j * STN;
        float bs = sBs[cur][gg][tn + j * STN];
        fout[i][j] += (float)acc[i][j] * as * bs;
      }
    }
   }

    if (g + 2 < NG) {
#pragma unroll
      for (int k = 0; k < PA / 4; ++k) {
        int r = tid / W4 + k * rowsA, w = (tid % W4) * 4;
#pragma unroll
        for (int e = 0; e < 4; ++e) sA[nxt][r][w + e] = ra[k][e];
      }
#pragma unroll
      for (int k = 0; k < PB / 4; ++k) {
        int r = tid / W4 + k * rowsA, w = (tid % W4) * 4;
#pragma unroll
        for (int e = 0; e < 4; ++e) sB[nxt][r][w + e] = rb[k][e];
      }
      // Scales of the next pair of groups go to LDS too. Without this line the kernel reads
      // the scales of the FIRST pair for all groups and computes wrong results while staying
      // fast: that is exactly what happened on the first attempt.
      for (int t = tid; t < 2 * BM; t += nthr) {
        int gg2 = t / BM, r = t % BM, m = m0 + r;
        sAs[nxt][gg2][r] = (m < M) ? As[(long)m * NG + g + 2 + gg2] : 0.f;
      }
      for (int t = tid; t < 2 * BN; t += nthr) {
        int gg2 = t / BN, r = t % BN, n = n0 + r;
        sBs[nxt][gg2][r] = (n < N) ? Bs[(long)n * NG + g + 2 + gg2] : 0.f;
      }
      __syncthreads();
    }
  }

#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int j = 0; j < TN; ++j) {
      int m = m0 + tm + i * STM, n = n0 + tn + j * STN;
      if (m < M && n < N) C[(long)m * N + n] = fout[i][j];
    }
}

// ── Variant 17: variant 13 + reordering of the blocks ──
// Instead of a linear traversal (all columns of one row in a row) the blocks are grouped
// into bands of GROUP rows. Neighbouring blocks then share the same B tiles, and those
// stay in the cache longer.
// Loop unrolling was tried and rejected (50.1 -> 46.2 with factor 8):
// each unrolled iteration holds one more set of addresses, registers grow
// from 136 to 220. The goal of unrolling, a larger share of useful instructions,
// was reached differently: a pair of words per ds_read_b64 gives 6 reads per word
// instead of 12.
// ⚠️ The same technique in variant 5 gave nothing: the limit then was the scales.
// Isolating the factors showed that the main consumer is scale processing:
// without it the same kernel gives 73.2 TOPS instead of 36.7. The reason: As and Bs were read
// from GLOBAL memory right in the epilogue of every group, 8+4 reads per thread
// with full latency, and the conversion of the accumulators depends on them.
// Here they are fetched into LDS together with the tiles: 128+64 values per group against
// 256x12 separate reads.
// Half as many barriers, and twice as much work between them. The price is a twice
// larger LDS buffer and twice as many registers for read-ahead.
// With double buffering the second barrier is redundant: in group g threads read buffer
// cur and write to nxt, so nobody reads what is being written. The only thing to
// guarantee is that the reads of buffer nxt at step g-1 have finished; the
// barrier at the end of step g-1 does exactly that.
template <int BM, int BN, int TM, int TN>
__global__ __launch_bounds__(256) void gemm_i4_v17(
    const int* __restrict__ A, const int* __restrict__ B,
    const float* __restrict__ As, const float* __restrict__ Bs,
    float* __restrict__ C, int M, int N, int K) {
  const int K8 = K / 8, NG = K / GS;
  const int tid = threadIdx.x;
  const int nthr = BM * BN / (TM * TN);
  const int STM = BM / TM, STN = BN / TN;
  const int tm = tid / STN, tn = tid % STN;
  // Grouping of blocks into bands of GROUP rows.
  const int GROUP = 8;
  const int nb_n = gridDim.x, nb_m = gridDim.y;
  const int lin = blockIdx.y * nb_n + blockIdx.x;
  const int per_group = GROUP * nb_n;
  const int grp = lin / per_group;
  const int in_grp = lin % per_group;
  const int rows_here = (nb_m - grp * GROUP) < GROUP ? (nb_m - grp * GROUP) : GROUP;
  const int bm_i = grp * GROUP + in_grp % rows_here;
  const int bn_i = in_grp / rows_here;
  if (bm_i >= nb_m || bn_i >= nb_n) return;
  const int m0 = bm_i * BM, n0 = bn_i * BN;
  const int PA = BM * 2 * WORDS / nthr;   // number of words of A per thread
  const int PB = BN * 2 * WORDS / nthr;   // number of words of B per thread

  __shared__ __align__(8) int sA[2][BM][2 * WORDS + 2];
  __shared__ __align__(8) int sB[2][BN][2 * WORDS + 2];
  __shared__ float sAs[2][2][BM];   // [buffer][group in pair][row]
  __shared__ float sBs[2][2][BN];

  float fout[TM][TN];
#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int j = 0; j < TN; ++j) fout[i][j] = 0.f;

  // ⚠️ Global reads are WIDE: one 128-bit read instead of four separate ones.
  // Each thread takes four NEIGHBOURING words of one row, so four threads
  // cover the row contiguously. The write to LDS stays as four words: the row
  // stride there is odd (17), so a 128-bit write cannot be aligned to it, and the
  // stride must not change: conflict-free reads in the loop depend on it.
  const int RPT = BM / (nthr / (WORDS / 4));  // rows per thread per pass
  int4v ra[(PA / 4) > 0 ? (PA / 4) : 1], rb[(PB / 4) > 0 ? (PB / 4) : 1];
  (void)RPT;

  // First tile.
  const int W4 = 2 * WORDS / 4;          // 128-bit chunks in a row
  const int rowsA = nthr / W4;       // number of rows the block takes per pass
#pragma unroll
  for (int k = 0; k < PA / 4; ++k) {
    int r = tid / W4 + k * rowsA, w = (tid % W4) * 4;
    int m = m0 + r;
    int4v v = (m < M) ? *(const int4v*)(&A[(long)m * K8 + w]) : (int4v)(0);
#pragma unroll
    for (int e = 0; e < 4; ++e) sA[0][r][w + e] = v[e];
  }
#pragma unroll
  for (int k = 0; k < PB / 4; ++k) {
    int r = tid / W4 + k * rowsA, w = (tid % W4) * 4;
    int n = n0 + r;
    int4v v = (n < N) ? *(const int4v*)(&B[(long)n * K8 + w]) : (int4v)(0);
#pragma unroll
    for (int e = 0; e < 4; ++e) sB[0][r][w + e] = v[e];
  }
  for (int t = tid; t < 2 * BM; t += nthr) {
    int gg = t / BM, r = t % BM, m = m0 + r;
    sAs[0][gg][r] = (m < M) ? As[(long)m * NG + gg] : 0.f;
  }
  for (int t = tid; t < 2 * BN; t += nthr) {
    int gg = t / BN, r = t % BN, n = n0 + r;
    sBs[0][gg][r] = (n < N) ? Bs[(long)n * NG + gg] : 0.f;
  }
  __syncthreads();

  for (int g = 0; g < NG; g += 2) {
    // ⚠️ g grows BY TWO, so `g & 1` would always be zero and the kernel would read
    // a stale buffer. Alternate by the ITERATION number.
    const int cur = (g >> 1) & 1, nxt = cur ^ 1;
    // Request the next tile BEFORE computing, the reads run in parallel.
    if (g + 2 < NG) {
#pragma unroll
      for (int k = 0; k < PA / 4; ++k) {
        int r = tid / W4 + k * rowsA, w = (tid % W4) * 4;
        int m = m0 + r;
        ra[k] = (m < M) ? *(const int4v*)(&A[(long)m * K8 + (g + 2) * WORDS + w])
                        : (int4v)(0);
      }
#pragma unroll
      for (int k = 0; k < PB / 4; ++k) {
        int r = tid / W4 + k * rowsA, w = (tid % W4) * 4;
        int n = n0 + r;
        rb[k] = (n < N) ? *(const int4v*)(&B[(long)n * K8 + (g + 2) * WORDS + w])
                        : (int4v)(0);
      }
    }

#pragma unroll 1
   for (int gg = 0; gg < 2 && g + gg < NG; ++gg) {
    int acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
      for (int j = 0; j < TN; ++j) acc[i][j] = 0;
#pragma unroll 1
    for (int w = gg * WORDS; w < (gg + 1) * WORDS; w += 2) {
      int2v av[TM], bv[TN];
#pragma unroll
      for (int i = 0; i < TM; ++i)
        av[i] = *(const int2v*)(&sA[cur][tm + i * STM][w]);
#pragma unroll
      for (int j = 0; j < TN; ++j)
        bv[j] = *(const int2v*)(&sB[cur][tn + j * STN][w]);
#pragma unroll
      for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) {
          acc[i][j] = __builtin_amdgcn_sdot8(av[i][0], bv[j][0], acc[i][j], false);
          acc[i][j] = __builtin_amdgcn_sdot8(av[i][1], bv[j][1], acc[i][j], false);
        }
    }
#pragma unroll
    for (int i = 0; i < TM; ++i) {
      int m = m0 + tm + i * STM;
      float as = sAs[cur][gg][tm + i * STM];
#pragma unroll
      for (int j = 0; j < TN; ++j) {
        int n = n0 + tn + j * STN;
        float bs = sBs[cur][gg][tn + j * STN];
        fout[i][j] += (float)acc[i][j] * as * bs;
      }
    }
   }

    if (g + 2 < NG) {
#pragma unroll
      for (int k = 0; k < PA / 4; ++k) {
        int r = tid / W4 + k * rowsA, w = (tid % W4) * 4;
#pragma unroll
        for (int e = 0; e < 4; ++e) sA[nxt][r][w + e] = ra[k][e];
      }
#pragma unroll
      for (int k = 0; k < PB / 4; ++k) {
        int r = tid / W4 + k * rowsA, w = (tid % W4) * 4;
#pragma unroll
        for (int e = 0; e < 4; ++e) sB[nxt][r][w + e] = rb[k][e];
      }
      // Scales of the next pair of groups go to LDS too. Without this line the kernel reads
      // the scales of the FIRST pair for all groups and computes wrong results while staying
      // fast: that is exactly what happened on the first attempt.
      for (int t = tid; t < 2 * BM; t += nthr) {
        int gg2 = t / BM, r = t % BM, m = m0 + r;
        sAs[nxt][gg2][r] = (m < M) ? As[(long)m * NG + g + 2 + gg2] : 0.f;
      }
      for (int t = tid; t < 2 * BN; t += nthr) {
        int gg2 = t / BN, r = t % BN, n = n0 + r;
        sBs[nxt][gg2][r] = (n < N) ? Bs[(long)n * NG + g + 2 + gg2] : 0.f;
      }
      __syncthreads();
    }
  }

#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int j = 0; j < TN; ++j) {
      int m = m0 + tm + i * STM, n = n0 + tn + j * STN;
      if (m < M && n < N) C[(long)m * N + n] = fout[i][j];
    }
}

// ── Diagnostic 4: variant 13 WITHOUT LDS reads in the loop ──
// ⚠️ COMPUTES WRONG RESULTS. Fetching, double buffer, barriers and all the scale
// arithmetic stay in place; the multiplication operands come from registers
// filled before the loop. Shows the cost of the LDS reads themselves.
// Loop unrolling was tried and rejected (50.1 -> 46.2 with factor 8):
// each unrolled iteration holds one more set of addresses, registers grow
// from 136 to 220. The goal of unrolling, a larger share of useful instructions,
// was reached differently: a pair of words per ds_read_b64 gives 6 reads per word
// instead of 12.
// ⚠️ The same technique in variant 5 gave nothing: the limit then was the scales.
// Isolating the factors showed that the main consumer is scale processing:
// without it the same kernel gives 73.2 TOPS instead of 36.7. The reason: As and Bs were read
// from GLOBAL memory right in the epilogue of every group, 8+4 reads per thread
// with full latency, and the conversion of the accumulators depends on them.
// Here they are fetched into LDS together with the tiles: 128+64 values per group against
// 256x12 separate reads.
// Half as many barriers, and twice as much work between them. The price is a twice
// larger LDS buffer and twice as many registers for read-ahead.
// With double buffering the second barrier is redundant: in group g threads read buffer
// cur and write to nxt, so nobody reads what is being written. The only thing to
// guarantee is that the reads of buffer nxt at step g-1 have finished; the
// barrier at the end of step g-1 does exactly that.
template <int BM, int BN, int TM, int TN>
__global__ __launch_bounds__(256) void gemm_i4_diag4(
    const int* __restrict__ A, const int* __restrict__ B,
    const float* __restrict__ As, const float* __restrict__ Bs,
    float* __restrict__ C, int M, int N, int K) {
  const int K8 = K / 8, NG = K / GS;
  const int tid = threadIdx.x;
  const int nthr = BM * BN / (TM * TN);
  const int STM = BM / TM, STN = BN / TN;
  const int tm = tid / STN, tn = tid % STN;
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
  const int PA = BM * 2 * WORDS / nthr;   // number of words of A per thread
  const int PB = BN * 2 * WORDS / nthr;   // number of words of B per thread

  __shared__ __align__(8) int sA[2][BM][2 * WORDS + 2];
  __shared__ __align__(8) int sB[2][BN][2 * WORDS + 2];
  __shared__ float sAs[2][2][BM];   // [buffer][group in pair][row]
  __shared__ float sBs[2][2][BN];

  float fout[TM][TN];
#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int j = 0; j < TN; ++j) fout[i][j] = 0.f;

  // ⚠️ Global reads are WIDE: one 128-bit read instead of four separate ones.
  // Each thread takes four NEIGHBOURING words of one row, so four threads
  // cover the row contiguously. The write to LDS stays as four words: the row
  // stride there is odd (17), so a 128-bit write cannot be aligned to it, and the
  // stride must not change: conflict-free reads in the loop depend on it.
  const int RPT = BM / (nthr / (WORDS / 4));  // rows per thread per pass
  int4v ra[(PA / 4) > 0 ? (PA / 4) : 1], rb[(PB / 4) > 0 ? (PB / 4) : 1];
  (void)RPT;

  // First tile.
  const int W4 = 2 * WORDS / 4;          // 128-bit chunks in a row
  const int rowsA = nthr / W4;       // number of rows the block takes per pass
#pragma unroll
  for (int k = 0; k < PA / 4; ++k) {
    int r = tid / W4 + k * rowsA, w = (tid % W4) * 4;
    int m = m0 + r;
    int4v v = (m < M) ? *(const int4v*)(&A[(long)m * K8 + w]) : (int4v)(0);
#pragma unroll
    for (int e = 0; e < 4; ++e) sA[0][r][w + e] = v[e];
  }
#pragma unroll
  for (int k = 0; k < PB / 4; ++k) {
    int r = tid / W4 + k * rowsA, w = (tid % W4) * 4;
    int n = n0 + r;
    int4v v = (n < N) ? *(const int4v*)(&B[(long)n * K8 + w]) : (int4v)(0);
#pragma unroll
    for (int e = 0; e < 4; ++e) sB[0][r][w + e] = v[e];
  }
  for (int t = tid; t < 2 * BM; t += nthr) {
    int gg = t / BM, r = t % BM, m = m0 + r;
    sAs[0][gg][r] = (m < M) ? As[(long)m * NG + gg] : 0.f;
  }
  for (int t = tid; t < 2 * BN; t += nthr) {
    int gg = t / BN, r = t % BN, n = n0 + r;
    sBs[0][gg][r] = (n < N) ? Bs[(long)n * NG + gg] : 0.f;
  }
  __syncthreads();

  for (int g = 0; g < NG; g += 2) {
    // ⚠️ g grows BY TWO, so `g & 1` would always be zero and the kernel would read
    // a stale buffer. Alternate by the ITERATION number.
    const int cur = (g >> 1) & 1, nxt = cur ^ 1;
    // Request the next tile BEFORE computing, the reads run in parallel.
    if (g + 2 < NG) {
#pragma unroll
      for (int k = 0; k < PA / 4; ++k) {
        int r = tid / W4 + k * rowsA, w = (tid % W4) * 4;
        int m = m0 + r;
        ra[k] = (m < M) ? *(const int4v*)(&A[(long)m * K8 + (g + 2) * WORDS + w])
                        : (int4v)(0);
      }
#pragma unroll
      for (int k = 0; k < PB / 4; ++k) {
        int r = tid / W4 + k * rowsA, w = (tid % W4) * 4;
        int n = n0 + r;
        rb[k] = (n < N) ? *(const int4v*)(&B[(long)n * K8 + (g + 2) * WORDS + w])
                        : (int4v)(0);
      }
    }

#pragma unroll 1
   for (int gg = 0; gg < 2 && g + gg < NG; ++gg) {
    int acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
      for (int j = 0; j < TN; ++j) acc[i][j] = 0;
#pragma unroll 1
    for (int w = gg * WORDS; w < (gg + 1) * WORDS; w += 2) {
      int2v av[TM], bv[TN];
#pragma unroll
      for (int i = 0; i < TM; ++i) { av[i][0] = tm + i + w; av[i][1] = tm - i; }
#pragma unroll
      for (int j = 0; j < TN; ++j) { bv[j][0] = tn + j; bv[j][1] = tn - j + w; }
#pragma unroll
      for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) {
          acc[i][j] = __builtin_amdgcn_sdot8(av[i][0], bv[j][0], acc[i][j], false);
          acc[i][j] = __builtin_amdgcn_sdot8(av[i][1], bv[j][1], acc[i][j], false);
        }
    }
#pragma unroll
    for (int i = 0; i < TM; ++i) {
      int m = m0 + tm + i * STM;
      float as = sAs[cur][gg][tm + i * STM];
#pragma unroll
      for (int j = 0; j < TN; ++j) {
        int n = n0 + tn + j * STN;
        float bs = sBs[cur][gg][tn + j * STN];
        fout[i][j] += (float)acc[i][j] * as * bs;
      }
    }
   }

    if (g + 2 < NG) {
#pragma unroll
      for (int k = 0; k < PA / 4; ++k) {
        int r = tid / W4 + k * rowsA, w = (tid % W4) * 4;
#pragma unroll
        for (int e = 0; e < 4; ++e) sA[nxt][r][w + e] = ra[k][e];
      }
#pragma unroll
      for (int k = 0; k < PB / 4; ++k) {
        int r = tid / W4 + k * rowsA, w = (tid % W4) * 4;
#pragma unroll
        for (int e = 0; e < 4; ++e) sB[nxt][r][w + e] = rb[k][e];
      }
      // Scales of the next pair of groups go to LDS too. Without this line the kernel reads
      // the scales of the FIRST pair for all groups and computes wrong results while staying
      // fast: that is exactly what happened on the first attempt.
      for (int t = tid; t < 2 * BM; t += nthr) {
        int gg2 = t / BM, r = t % BM, m = m0 + r;
        sAs[nxt][gg2][r] = (m < M) ? As[(long)m * NG + g + 2 + gg2] : 0.f;
      }
      for (int t = tid; t < 2 * BN; t += nthr) {
        int gg2 = t / BN, r = t % BN, n = n0 + r;
        sBs[nxt][gg2][r] = (n < N) ? Bs[(long)n * NG + g + 2 + gg2] : 0.f;
      }
      __syncthreads();
    }
  }

#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int j = 0; j < TN; ++j) {
      int m = m0 + tm + i * STM, n = n0 + tn + j * STN;
      if (m < M && n < N) C[(long)m * N + n] = fout[i][j];
    }
}

// ── Diagnostic 5: neither LDS reads nor fetching ──
// ⚠️ COMPUTES WRONG RESULTS. Only the multiplications, the scale epilogue and
// the loop control remain. The difference from D4 shows the cost of fetching the tiles.
// ⚠️ COMPUTES WRONG RESULTS. Fetching, double buffer, barriers and all the scale
// arithmetic stay in place; the multiplication operands come from registers
// filled before the loop. Shows the cost of the LDS reads themselves.
// Loop unrolling was tried and rejected (50.1 -> 46.2 with factor 8):
// each unrolled iteration holds one more set of addresses, registers grow
// from 136 to 220. The goal of unrolling, a larger share of useful instructions,
// was reached differently: a pair of words per ds_read_b64 gives 6 reads per word
// instead of 12.
// ⚠️ The same technique in variant 5 gave nothing: the limit then was the scales.
// Isolating the factors showed that the main consumer is scale processing:
// without it the same kernel gives 73.2 TOPS instead of 36.7. The reason: As and Bs were read
// from GLOBAL memory right in the epilogue of every group, 8+4 reads per thread
// with full latency, and the conversion of the accumulators depends on them.
// Here they are fetched into LDS together with the tiles: 128+64 values per group against
// 256x12 separate reads.
// Half as many barriers, and twice as much work between them. The price is a twice
// larger LDS buffer and twice as many registers for read-ahead.
// With double buffering the second barrier is redundant: in group g threads read buffer
// cur and write to nxt, so nobody reads what is being written. The only thing to
// guarantee is that the reads of buffer nxt at step g-1 have finished; the
// barrier at the end of step g-1 does exactly that.
template <int BM, int BN, int TM, int TN>
__global__ __launch_bounds__(256) void gemm_i4_diag5(
    const int* __restrict__ A, const int* __restrict__ B,
    const float* __restrict__ As, const float* __restrict__ Bs,
    float* __restrict__ C, int M, int N, int K) {
  const int K8 = K / 8, NG = K / GS;
  const int tid = threadIdx.x;
  const int nthr = BM * BN / (TM * TN);
  const int STM = BM / TM, STN = BN / TN;
  const int tm = tid / STN, tn = tid % STN;
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
  const int PA = BM * 2 * WORDS / nthr;   // number of words of A per thread
  const int PB = BN * 2 * WORDS / nthr;   // number of words of B per thread

  __shared__ __align__(8) int sA[2][BM][2 * WORDS + 2];
  __shared__ __align__(8) int sB[2][BN][2 * WORDS + 2];
  __shared__ float sAs[2][2][BM];   // [buffer][group in pair][row]
  __shared__ float sBs[2][2][BN];

  float fout[TM][TN];
#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int j = 0; j < TN; ++j) fout[i][j] = 0.f;

  // ⚠️ Global reads are WIDE: one 128-bit read instead of four separate ones.
  // Each thread takes four NEIGHBOURING words of one row, so four threads
  // cover the row contiguously. The write to LDS stays as four words: the row
  // stride there is odd (17), so a 128-bit write cannot be aligned to it, and the
  // stride must not change: conflict-free reads in the loop depend on it.
  const int RPT = BM / (nthr / (WORDS / 4));  // rows per thread per pass
  int4v ra[(PA / 4) > 0 ? (PA / 4) : 1], rb[(PB / 4) > 0 ? (PB / 4) : 1];
  (void)RPT;

  // First tile.
  const int W4 = 2 * WORDS / 4;          // 128-bit chunks in a row
  const int rowsA = nthr / W4;       // number of rows the block takes per pass
#pragma unroll
  for (int k = 0; k < PA / 4; ++k) {
    int r = tid / W4 + k * rowsA, w = (tid % W4) * 4;
    int m = m0 + r;
    int4v v = (int4v)(w + m);
#pragma unroll
    for (int e = 0; e < 4; ++e) sA[0][r][w + e] = v[e];
  }
#pragma unroll
  for (int k = 0; k < PB / 4; ++k) {
    int r = tid / W4 + k * rowsA, w = (tid % W4) * 4;
    int n = n0 + r;
    int4v v = (int4v)(w - n);
#pragma unroll
    for (int e = 0; e < 4; ++e) sB[0][r][w + e] = v[e];
  }
  for (int t = tid; t < 2 * BM; t += nthr) {
    int gg = t / BM, r = t % BM, m = m0 + r;
    sAs[0][gg][r] = (m < M) ? As[(long)m * NG + gg] : 0.f;
  }
  for (int t = tid; t < 2 * BN; t += nthr) {
    int gg = t / BN, r = t % BN, n = n0 + r;
    sBs[0][gg][r] = (n < N) ? Bs[(long)n * NG + gg] : 0.f;
  }
  __syncthreads();

  for (int g = 0; g < NG; g += 2) {
    // ⚠️ g grows BY TWO, so `g & 1` would always be zero and the kernel would read
    // a stale buffer. Alternate by the ITERATION number.
    const int cur = (g >> 1) & 1, nxt = cur ^ 1;
    // Request the next tile BEFORE computing, the reads run in parallel.
    if (g + 2 < NG) {
#pragma unroll
      for (int k = 0; k < PA / 4; ++k) {
        int r = tid / W4 + k * rowsA, w = (tid % W4) * 4;
        int m = m0 + r;
        ra[k] = (int4v)(w + m);
      }
#pragma unroll
      for (int k = 0; k < PB / 4; ++k) {
        int r = tid / W4 + k * rowsA, w = (tid % W4) * 4;
        int n = n0 + r;
        rb[k] = (int4v)(w - n);
      }
    }

#pragma unroll 1
   for (int gg = 0; gg < 2 && g + gg < NG; ++gg) {
    int acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
      for (int j = 0; j < TN; ++j) acc[i][j] = 0;
#pragma unroll 1
    for (int w = gg * WORDS; w < (gg + 1) * WORDS; w += 2) {
      int2v av[TM], bv[TN];
#pragma unroll
      for (int i = 0; i < TM; ++i) { av[i][0] = tm + i + w; av[i][1] = tm - i; }
#pragma unroll
      for (int j = 0; j < TN; ++j) { bv[j][0] = tn + j; bv[j][1] = tn - j + w; }
#pragma unroll
      for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) {
          acc[i][j] = __builtin_amdgcn_sdot8(av[i][0], bv[j][0], acc[i][j], false);
          acc[i][j] = __builtin_amdgcn_sdot8(av[i][1], bv[j][1], acc[i][j], false);
        }
    }
#pragma unroll
    for (int i = 0; i < TM; ++i) {
      int m = m0 + tm + i * STM;
      float as = sAs[cur][gg][tm + i * STM];
#pragma unroll
      for (int j = 0; j < TN; ++j) {
        int n = n0 + tn + j * STN;
        float bs = sBs[cur][gg][tn + j * STN];
        fout[i][j] += (float)acc[i][j] * as * bs;
      }
    }
   }

    if (g + 2 < NG) {
#pragma unroll
      for (int k = 0; k < PA / 4; ++k) {
        int r = tid / W4 + k * rowsA, w = (tid % W4) * 4;
#pragma unroll
        for (int e = 0; e < 4; ++e) sA[nxt][r][w + e] = ra[k][e];
      }
#pragma unroll
      for (int k = 0; k < PB / 4; ++k) {
        int r = tid / W4 + k * rowsA, w = (tid % W4) * 4;
#pragma unroll
        for (int e = 0; e < 4; ++e) sB[nxt][r][w + e] = rb[k][e];
      }
      // Scales of the next pair of groups go to LDS too. Without this line the kernel reads
      // the scales of the FIRST pair for all groups and computes wrong results while staying
      // fast: that is exactly what happened on the first attempt.
      for (int t = tid; t < 2 * BM; t += nthr) {
        int gg2 = t / BM, r = t % BM, m = m0 + r;
        sAs[nxt][gg2][r] = (m < M) ? As[(long)m * NG + g + 2 + gg2] : 0.f;
      }
      for (int t = tid; t < 2 * BN; t += nthr) {
        int gg2 = t / BN, r = t % BN, n = n0 + r;
        sBs[nxt][gg2][r] = (n < N) ? Bs[(long)n * NG + g + 2 + gg2] : 0.f;
      }
      __syncthreads();
    }
  }

#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int j = 0; j < TN; ++j) {
      int m = m0 + tm + i * STM, n = n0 + tn + j * STN;
      if (m < M && n < N) C[(long)m * N + n] = fout[i][j];
    }
}

// ── Diagnostic 3: variant 13 WITHOUT the scale arithmetic ──
// ⚠️ COMPUTES WRONG RESULTS. Shows the cost of the epilogue: three instructions for each of 32
// accumulators (conversion to float and two multiplications), in every group.
// Isolating the factors showed that the main consumer is scale processing:
// without it the same kernel gives 73.2 TOPS instead of 36.7. The reason: As and Bs were read
// from GLOBAL memory right in the epilogue of every group, 8+4 reads per thread
// with full latency, and the conversion of the accumulators depends on them.
// Here they are fetched into LDS together with the tiles: 128+64 values per group against
// 256x12 separate reads.
// Half as many barriers, and twice as much work between them. The price is a twice
// larger LDS buffer and twice as many registers for read-ahead.
// With double buffering the second barrier is redundant: in group g threads read buffer
// cur and write to nxt, so nobody reads what is being written. The only thing to
// guarantee is that the reads of buffer nxt at step g-1 have finished; the
// barrier at the end of step g-1 does exactly that.
template <int BM, int BN, int TM, int TN>
__global__ __launch_bounds__(256) void gemm_i4_diag3(
    const int* __restrict__ A, const int* __restrict__ B,
    const float* __restrict__ As, const float* __restrict__ Bs,
    float* __restrict__ C, int M, int N, int K) {
  const int K8 = K / 8, NG = K / GS;
  const int tid = threadIdx.x;
  const int nthr = BM * BN / (TM * TN);
  const int STM = BM / TM, STN = BN / TN;
  const int tm = tid / STN, tn = tid % STN;
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
  const int PA = BM * 2 * WORDS / nthr;   // number of words of A per thread
  const int PB = BN * 2 * WORDS / nthr;   // number of words of B per thread

  __shared__ __align__(8) int sA[2][BM][2 * WORDS + 2];
  __shared__ __align__(8) int sB[2][BN][2 * WORDS + 2];
  __shared__ float sAs[2][2][BM];   // [buffer][group in pair][row]
  __shared__ float sBs[2][2][BN];

  float fout[TM][TN];
#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int j = 0; j < TN; ++j) fout[i][j] = 0.f;

  // ⚠️ Global reads are WIDE: one 128-bit read instead of four separate ones.
  // Each thread takes four NEIGHBOURING words of one row, so four threads
  // cover the row contiguously. The write to LDS stays as four words: the row
  // stride there is odd (17), so a 128-bit write cannot be aligned to it, and the
  // stride must not change: conflict-free reads in the loop depend on it.
  const int RPT = BM / (nthr / (WORDS / 4));  // rows per thread per pass
  int4v ra[(PA / 4) > 0 ? (PA / 4) : 1], rb[(PB / 4) > 0 ? (PB / 4) : 1];
  (void)RPT;

  // First tile.
  const int W4 = 2 * WORDS / 4;          // 128-bit chunks in a row
  const int rowsA = nthr / W4;       // number of rows the block takes per pass
#pragma unroll
  for (int k = 0; k < PA / 4; ++k) {
    int r = tid / W4 + k * rowsA, w = (tid % W4) * 4;
    int m = m0 + r;
    int4v v = (m < M) ? *(const int4v*)(&A[(long)m * K8 + w]) : (int4v)(0);
#pragma unroll
    for (int e = 0; e < 4; ++e) sA[0][r][w + e] = v[e];
  }
#pragma unroll
  for (int k = 0; k < PB / 4; ++k) {
    int r = tid / W4 + k * rowsA, w = (tid % W4) * 4;
    int n = n0 + r;
    int4v v = (n < N) ? *(const int4v*)(&B[(long)n * K8 + w]) : (int4v)(0);
#pragma unroll
    for (int e = 0; e < 4; ++e) sB[0][r][w + e] = v[e];
  }
  for (int t = tid; t < 2 * BM; t += nthr) {
    int gg = t / BM, r = t % BM, m = m0 + r;
    sAs[0][gg][r] = (m < M) ? As[(long)m * NG + gg] : 0.f;
  }
  for (int t = tid; t < 2 * BN; t += nthr) {
    int gg = t / BN, r = t % BN, n = n0 + r;
    sBs[0][gg][r] = (n < N) ? Bs[(long)n * NG + gg] : 0.f;
  }
  __syncthreads();

  for (int g = 0; g < NG; g += 2) {
    // ⚠️ g grows BY TWO, so `g & 1` would always be zero and the kernel would read
    // a stale buffer. Alternate by the ITERATION number.
    const int cur = (g >> 1) & 1, nxt = cur ^ 1;
    // Request the next tile BEFORE computing, the reads run in parallel.
    if (g + 2 < NG) {
#pragma unroll
      for (int k = 0; k < PA / 4; ++k) {
        int r = tid / W4 + k * rowsA, w = (tid % W4) * 4;
        int m = m0 + r;
        ra[k] = (m < M) ? *(const int4v*)(&A[(long)m * K8 + (g + 2) * WORDS + w])
                        : (int4v)(0);
      }
#pragma unroll
      for (int k = 0; k < PB / 4; ++k) {
        int r = tid / W4 + k * rowsA, w = (tid % W4) * 4;
        int n = n0 + r;
        rb[k] = (n < N) ? *(const int4v*)(&B[(long)n * K8 + (g + 2) * WORDS + w])
                        : (int4v)(0);
      }
    }

#pragma unroll 1
   for (int gg = 0; gg < 2 && g + gg < NG; ++gg) {
    int acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
      for (int j = 0; j < TN; ++j) acc[i][j] = 0;
#pragma unroll 1
    for (int w = gg * WORDS; w < (gg + 1) * WORDS; w += 2) {
      int2v av[TM], bv[TN];
#pragma unroll
      for (int i = 0; i < TM; ++i)
        av[i] = *(const int2v*)(&sA[cur][tm + i * STM][w]);
#pragma unroll
      for (int j = 0; j < TN; ++j)
        bv[j] = *(const int2v*)(&sB[cur][tn + j * STN][w]);
#pragma unroll
      for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) {
          acc[i][j] = __builtin_amdgcn_sdot8(av[i][0], bv[j][0], acc[i][j], false);
          acc[i][j] = __builtin_amdgcn_sdot8(av[i][1], bv[j][1], acc[i][j], false);
        }
    }
#pragma unroll
    for (int i = 0; i < TM; ++i) {
      int m = m0 + tm + i * STM;
#pragma unroll
      for (int j = 0; j < TN; ++j) {
        fout[i][j] += (float)(acc[i][j] & 1);
      }
    }
   }

    if (g + 2 < NG) {
#pragma unroll
      for (int k = 0; k < PA / 4; ++k) {
        int r = tid / W4 + k * rowsA, w = (tid % W4) * 4;
#pragma unroll
        for (int e = 0; e < 4; ++e) sA[nxt][r][w + e] = ra[k][e];
      }
#pragma unroll
      for (int k = 0; k < PB / 4; ++k) {
        int r = tid / W4 + k * rowsA, w = (tid % W4) * 4;
#pragma unroll
        for (int e = 0; e < 4; ++e) sB[nxt][r][w + e] = rb[k][e];
      }
      // Scales of the next pair of groups go to LDS too. Without this line the kernel reads
      // the scales of the FIRST pair for all groups and computes wrong results while staying
      // fast: that is exactly what happened on the first attempt.
      for (int t = tid; t < 2 * BM; t += nthr) {
        int gg2 = t / BM, r = t % BM, m = m0 + r;
        sAs[nxt][gg2][r] = (m < M) ? As[(long)m * NG + g + 2 + gg2] : 0.f;
      }
      for (int t = tid; t < 2 * BN; t += nthr) {
        int gg2 = t / BN, r = t % BN, n = n0 + r;
        sBs[nxt][gg2][r] = (n < N) ? Bs[(long)n * NG + g + 2 + gg2] : 0.f;
      }
      __syncthreads();
    }
  }

#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int j = 0; j < TN; ++j) {
      int m = m0 + tm + i * STM, n = n0 + tn + j * STN;
      if (m < M && n < N) C[(long)m * N + n] = fout[i][j];
    }
}

static inline int nibble(int word, int k) {  // signed 4-bit
  int v = (word >> (4 * k)) & 0xF;
  return (v & 8) ? v - 16 : v;
}

int main(int argc, char** argv) {
  int M = argc > 1 ? atoi(argv[1]) : 2048;
  int K = argc > 2 ? atoi(argv[2]) : 5120;
  int N = argc > 3 ? atoi(argv[3]) : 17408;
  int K8 = K / 8, NG = K / GS;
  hipDeviceProp_t p; (void)hipGetDeviceProperties(&p, 0);
  printf("device: %s   M=%d K=%d N=%d\n", p.name, M, K, N);

  std::vector<int> hA((long)M * K8), hB((long)N * K8);
  std::vector<float> hAs((long)M * NG), hBs((long)N * NG);
  srand(1);
  for (auto& v : hA) v = rand();
  for (auto& v : hB) v = rand();
  for (auto& v : hAs) v = 0.01f + (rand() % 100) * 1e-4f;
  for (auto& v : hBs) v = 0.01f + (rand() % 100) * 1e-4f;

  int *dA, *dB; float *dAs, *dBs, *dC;
  hipMalloc(&dA, hA.size() * 4);   hipMalloc(&dB, hB.size() * 4);
  hipMalloc(&dAs, hAs.size() * 4); hipMalloc(&dBs, hBs.size() * 4);
  hipMalloc(&dC, (long)M * N * 4);
  hipMemcpy(dA, hA.data(), hA.size() * 4, hipMemcpyHostToDevice);
  hipMemcpy(dB, hB.data(), hB.size() * 4, hipMemcpyHostToDevice);
  hipMemcpy(dAs, hAs.data(), hAs.size() * 4, hipMemcpyHostToDevice);
  hipMemcpy(dBs, hBs.data(), hBs.size() * 4, hipMemcpyHostToDevice);

  double best = 1e30; const char* bestName = "";
#define PROBA(BM, BN, TM, TN, GPT)                                            \
  {                                                                           \
    dim3 blk(BM * BN / (TM * TN));                                            \
    dim3 grd((N + BN - 1) / BN, (M + BM - 1) / BM);                           \
    if (blk.x <= 256 && blk.x >= 64) {                                        \
      for (int i = 0; i < 5; ++i)                                             \
        gemm_i4<BM, BN, TM, TN, GPT><<<grd, blk>>>(dA, dB, dAs, dBs, dC, M, N, K); \
      hipDeviceSynchronize();                                                 \
      hipEvent_t e0, e1; hipEventCreate(&e0); hipEventCreate(&e1);            \
      const int rep = 20; hipEventRecord(e0);                                 \
      for (int r = 0; r < rep; ++r)                                           \
        gemm_i4<BM, BN, TM, TN, GPT><<<grd, blk>>>(dA, dB, dAs, dBs, dC, M, N, K); \
      hipEventRecord(e1); hipEventSynchronize(e1);                            \
      float ms = 0; hipEventElapsedTime(&ms, e0, e1); ms /= rep;              \
      double tops = 2.0 * M * N * K / (ms / 1e3) / 1e12;                      \
      printf("  %3dx%-3d / %dx%d groups=%d : %7.3f ms  %6.2f TOPS\n", BM, BN, \
             TM, TN, GPT, ms, tops);                                          \
      if (ms < best) { best = ms; bestName = #BM "x" #BN "/" #TM "x" #TN "/g" #GPT; } \
    }                                                                         \
  }
#define PROBA2(BM, BN, TM, TN, GPT)                                           \
  {                                                                           \
    dim3 blk(BM * BN / (TM * TN));                                            \
    dim3 grd((N + BN - 1) / BN, (M + BM - 1) / BM);                           \
    if (blk.x <= 256 && blk.x >= 64) {                                        \
      for (int i = 0; i < 5; ++i)                                             \
        gemm_i4_v2<BM, BN, TM, TN, GPT><<<grd, blk>>>(dA, dB, dAs, dBs, dC, M, N, K); \
      hipDeviceSynchronize();                                                 \
      hipEvent_t e0, e1; hipEventCreate(&e0); hipEventCreate(&e1);            \
      const int rep = 20; hipEventRecord(e0);                                 \
      for (int r = 0; r < rep; ++r)                                           \
        gemm_i4_v2<BM, BN, TM, TN, GPT><<<grd, blk>>>(dA, dB, dAs, dBs, dC, M, N, K); \
      hipEventRecord(e1); hipEventSynchronize(e1);                            \
      float ms = 0; hipEventElapsedTime(&ms, e0, e1); ms /= rep;              \
      double tops = 2.0 * M * N * K / (ms / 1e3) / 1e12;                      \
      printf("  v2 %3dx%-3d / %dx%d groups=%d : %7.3f ms  %6.2f TOPS\n", BM,  \
             BN, TM, TN, GPT, ms, tops);                                      \
      if (ms < best) { best = ms; bestName = "v2 " #BM "x" #BN "/" #TM "x" #TN "/g" #GPT; } \
    }                                                                         \
  }
  PROBA(64, 64, 4, 4, 1)
  PROBA(64, 64, 4, 4, 2)
  PROBA(64, 64, 4, 4, 4)
  PROBA(128, 64, 8, 4, 2)
  PROBA(128, 64, 8, 4, 4)
  PROBA(64, 64, 8, 8, 4)
  PROBA(128, 128, 8, 8, 2)
  PROBA2(64, 64, 4, 4, 1)
  PROBA2(64, 64, 4, 4, 2)
  PROBA2(128, 64, 8, 4, 2)
  PROBA2(128, 128, 8, 8, 2)
  PROBA2(64, 128, 4, 4, 2)
#define PROBA3(BM, BN, TM, TN, GPT)                                           \
  {                                                                           \
    dim3 blk(BM * BN / (TM * TN));                                            \
    dim3 grd((N + BN - 1) / BN, (M + BM - 1) / BM);                           \
    if (blk.x <= 256 && blk.x >= 64) {                                        \
      for (int i = 0; i < 5; ++i)                                             \
        gemm_i4_v3<BM, BN, TM, TN, GPT><<<grd, blk>>>(dA, dB, dAs, dBs, dC, M, N, K); \
      hipDeviceSynchronize();                                                 \
      hipEvent_t e0, e1; hipEventCreate(&e0); hipEventCreate(&e1);            \
      const int rep = 20; hipEventRecord(e0);                                 \
      for (int r = 0; r < rep; ++r)                                           \
        gemm_i4_v3<BM, BN, TM, TN, GPT><<<grd, blk>>>(dA, dB, dAs, dBs, dC, M, N, K); \
      hipEventRecord(e1); hipEventSynchronize(e1);                            \
      float ms = 0; hipEventElapsedTime(&ms, e0, e1); ms /= rep;              \
      double tops = 2.0 * M * N * K / (ms / 1e3) / 1e12;                      \
      printf("  v3 %3dx%-3d / %dx%d groups=%d : %7.3f ms  %6.2f TOPS\n", BM,  \
             BN, TM, TN, GPT, ms, tops);                                      \
      if (ms < best) { best = ms; bestName = "v3 " #BM "x" #BN "/" #TM "x" #TN "/g" #GPT; } \
    }                                                                         \
  }
  PROBA3(64, 64, 4, 4, 1)
  PROBA3(64, 64, 4, 4, 2)
  PROBA3(64, 64, 4, 4, 4)
  PROBA3(128, 64, 4, 4, 2)
  PROBA3(64, 128, 4, 4, 2)
  PROBA3(128, 128, 4, 4, 2)
#define PROBA4(BM, BN, TM, TN, GPT)                                           \
  {                                                                           \
    dim3 blk(BM * BN / (TM * TN));                                            \
    dim3 grd((N + BN - 1) / BN, (M + BM - 1) / BM);                           \
    if (blk.x <= 256 && blk.x >= 64) {                                        \
      for (int i = 0; i < 5; ++i)                                             \
        gemm_i4_v4<BM, BN, TM, TN, GPT><<<grd, blk>>>(dA, dB, dAs, dBs, dC, M, N, K); \
      hipDeviceSynchronize();                                                 \
      hipEvent_t e0, e1; hipEventCreate(&e0); hipEventCreate(&e1);            \
      const int rep = 20; hipEventRecord(e0);                                 \
      for (int r = 0; r < rep; ++r)                                           \
        gemm_i4_v4<BM, BN, TM, TN, GPT><<<grd, blk>>>(dA, dB, dAs, dBs, dC, M, N, K); \
      hipEventRecord(e1); hipEventSynchronize(e1);                            \
      float ms = 0; hipEventElapsedTime(&ms, e0, e1); ms /= rep;              \
      double tops = 2.0 * M * N * K / (ms / 1e3) / 1e12;                      \
      printf("  v4 %3dx%-3d / %dx%d groups=%d : %7.3f ms  %6.2f TOPS\n", BM,  \
             BN, TM, TN, GPT, ms, tops);                                      \
      if (ms < best) { best = ms; bestName = "v4 " #BM "x" #BN "/" #TM "x" #TN "/g" #GPT; } \
    }                                                                         \
  }
  PROBA4(64, 64, 4, 4, 1)
  PROBA4(64, 64, 4, 4, 2)
  PROBA4(128, 64, 8, 4, 2)
  PROBA4(64, 64, 4, 8, 2)
  PROBA4(64, 64, 8, 4, 2)
#define PROBA5(BM, BN, TM, TN, GPT)                                           \
  {                                                                           \
    dim3 blk(BM * BN / (TM * TN));                                            \
    dim3 grd((N + BN - 1) / BN, (M + BM - 1) / BM);                           \
    if (blk.x <= 256 && blk.x >= 64) {                                        \
      for (int i = 0; i < 5; ++i)                                             \
        gemm_i4_v5<BM, BN, TM, TN, GPT><<<grd, blk>>>(dA, dB, dAs, dBs, dC, M, N, K); \
      hipDeviceSynchronize();                                                 \
      hipEvent_t e0, e1; hipEventCreate(&e0); hipEventCreate(&e1);            \
      const int rep = 20; hipEventRecord(e0);                                 \
      for (int r = 0; r < rep; ++r)                                           \
        gemm_i4_v5<BM, BN, TM, TN, GPT><<<grd, blk>>>(dA, dB, dAs, dBs, dC, M, N, K); \
      hipEventRecord(e1); hipEventSynchronize(e1);                            \
      float ms = 0; hipEventElapsedTime(&ms, e0, e1); ms /= rep;              \
      double tops = 2.0 * M * N * K / (ms / 1e3) / 1e12;                      \
      printf("  v5 %3dx%-3d / %dx%d groups=%d : %7.3f ms  %6.2f TOPS\n", BM,  \
             BN, TM, TN, GPT, ms, tops);                                      \
      if (ms < best) { best = ms; bestName = "v5 " #BM "x" #BN "/" #TM "x" #TN "/g" #GPT; } \
    }                                                                         \
  }
  PROBA5(64, 64, 4, 4, 1)
  PROBA5(64, 64, 4, 4, 2)
  PROBA5(128, 64, 8, 4, 2)
  PROBA5(64, 64, 4, 8, 2)
#define PROBA6(BM, BN, GPT)                                                   \
  {                                                                           \
    dim3 blk(BM * BN / 16);                                                   \
    dim3 grd((N + BN - 1) / BN, (M + BM - 1) / BM);                           \
    if (blk.x <= 256 && blk.x >= 64) {                                        \
      for (int i = 0; i < 5; ++i)                                             \
        gemm_i4_v6<BM, BN, GPT><<<grd, blk>>>(dA, dB, dAs, dBs, dC, M, N, K);  \
      hipDeviceSynchronize();                                                 \
      hipEvent_t e0, e1; hipEventCreate(&e0); hipEventCreate(&e1);            \
      const int rep = 20; hipEventRecord(e0);                                 \
      for (int r = 0; r < rep; ++r)                                           \
        gemm_i4_v6<BM, BN, GPT><<<grd, blk>>>(dA, dB, dAs, dBs, dC, M, N, K);  \
      hipEventRecord(e1); hipEventSynchronize(e1);                            \
      float ms = 0; hipEventElapsedTime(&ms, e0, e1); ms /= rep;              \
      double tops = 2.0 * M * N * K / (ms / 1e3) / 1e12;                      \
      printf("  v6-DPP %3dx%-3d groups=%d : %7.3f ms  %6.2f TOPS\n", BM, BN,  \
             GPT, ms, tops);                                                  \
      if (ms < best) { best = ms; bestName = "v6-DPP " #BM "x" #BN "/g" #GPT; }\
    }                                                                         \
  }
  PROBA6(64, 64, 1)
  PROBA6(64, 64, 2)
  PROBA6(64, 64, 4)
#define PROBA7(BM, BN, TM, TN, GPT)                                           \
  {                                                                           \
    dim3 blk(BM * BN / (TM * TN));                                            \
    dim3 grd((N + BN - 1) / BN, (M + BM - 1) / BM);                           \
    if (blk.x <= 1024) {                                                      \
      for (int i = 0; i < 5; ++i)                                             \
        gemm_i4_v7<BM, BN, TM, TN, GPT><<<grd, blk>>>(dA, dB, dAs, dBs, dC, M, N, K); \
      hipDeviceSynchronize();                                                 \
      hipEvent_t e0, e1; hipEventCreate(&e0); hipEventCreate(&e1);            \
      const int rep = 20; hipEventRecord(e0);                                 \
      for (int r = 0; r < rep; ++r)                                           \
        gemm_i4_v7<BM, BN, TM, TN, GPT><<<grd, blk>>>(dA, dB, dAs, dBs, dC, M, N, K); \
      hipEventRecord(e1); hipEventSynchronize(e1);                            \
      float ms = 0; hipEventElapsedTime(&ms, e0, e1); ms /= rep;              \
      double tops = 2.0 * M * N * K / (ms / 1e3) / 1e12;                      \
      printf("  v7 %3dx%-3d / %dx%d threads=%4d groups=%d : %7.3f ms  %6.2f TOPS\n", \
             BM, BN, TM, TN, (int)blk.x, GPT, ms, tops);                      \
      if (ms < best) { best = ms; bestName = "v7 " #BM "x" #BN "/" #TM "x" #TN "/g" #GPT; } \
    }                                                                         \
  }
  PROBA7(128, 128, 4, 4, 1)
  PROBA7(128, 128, 4, 4, 2)
  PROBA7(128, 256, 4, 4, 1)
  PROBA7(256, 128, 4, 4, 1)
  PROBA7(128, 128, 8, 4, 1)
  PROBA7(128, 128, 4, 8, 1)
#define PROBA8(BM, BN, TM, TN)                                                \
  {                                                                           \
    dim3 blk(BM * BN / (TM * TN));                                            \
    dim3 grd((N + BN - 1) / BN, (M + BM - 1) / BM);                           \
    if (blk.x <= 256 && blk.x >= 64) {                                        \
      for (int i = 0; i < 5; ++i)                                             \
        gemm_i4_v8<BM, BN, TM, TN><<<grd, blk>>>(dA, dB, dAs, dBs, dC, M, N, K); \
      hipDeviceSynchronize();                                                 \
      hipEvent_t e0, e1; hipEventCreate(&e0); hipEventCreate(&e1);            \
      const int rep = 20; hipEventRecord(e0);                                 \
      for (int r = 0; r < rep; ++r)                                           \
        gemm_i4_v8<BM, BN, TM, TN><<<grd, blk>>>(dA, dB, dAs, dBs, dC, M, N, K); \
      hipEventRecord(e1); hipEventSynchronize(e1);                            \
      float ms = 0; hipEventElapsedTime(&ms, e0, e1); ms /= rep;              \
      double tops = 2.0 * M * N * K / (ms / 1e3) / 1e12;                      \
      printf("  v8-dbl-buffer %3dx%-3d / %dx%d : %7.3f ms  %6.2f TOPS\n",     \
             BM, BN, TM, TN, ms, tops);                                       \
      if (ms < best) { best = ms; bestName = "v8 " #BM "x" #BN "/" #TM "x" #TN; } \
    }                                                                         \
  }
  PROBA8(64, 64, 4, 4)
  PROBA8(128, 64, 8, 4)
  PROBA8(64, 128, 4, 8)
#define PROBA9(BM, BN, TM, TN)                                                \
  {                                                                           \
    dim3 blk(BM * BN / (TM * TN));                                            \
    dim3 grd((N + BN - 1) / BN, (M + BM - 1) / BM);                           \
    if (blk.x <= 256 && blk.x >= 64) {                                        \
      for (int i = 0; i < 5; ++i)                                             \
        gemm_i4_v9<BM, BN, TM, TN><<<grd, blk>>>(dA, dB, dAs, dBs, dC, M, N, K); \
      hipDeviceSynchronize();                                                 \
      hipEvent_t e0, e1; hipEventCreate(&e0); hipEventCreate(&e1);            \
      const int rep = 20; hipEventRecord(e0);                                 \
      for (int r = 0; r < rep; ++r)                                           \
        gemm_i4_v9<BM, BN, TM, TN><<<grd, blk>>>(dA, dB, dAs, dBs, dC, M, N, K); \
      hipEventRecord(e1); hipEventSynchronize(e1);                            \
      float ms = 0; hipEventElapsedTime(&ms, e0, e1); ms /= rep;              \
      double tops = 2.0 * M * N * K / (ms / 1e3) / 1e12;                      \
      printf("  v9-wide %3dx%-3d / %dx%d : %7.3f ms  %6.2f TOPS\n",           \
             BM, BN, TM, TN, ms, tops);                                       \
      if (ms < best) { best = ms; bestName = "v9 " #BM "x" #BN "/" #TM "x" #TN; } \
    }                                                                         \
  }
  PROBA9(64, 64, 4, 4)
  PROBA9(128, 64, 8, 4)
  PROBA9(128, 64, 4, 4)
  PROBA9(128, 128, 8, 8)
  PROBA9(128, 128, 4, 8)
  PROBA9(128, 128, 8, 4)
  PROBA9(64, 128, 4, 8)
#define PROBA10(BM, BN, TM, TN)                                               \
  {                                                                           \
    dim3 blk(BM * BN / (TM * TN));                                            \
    dim3 grd((N + BN - 1) / BN, (M + BM - 1) / BM);                           \
    if (blk.x <= 256 && blk.x >= 64) {                                        \
      for (int i = 0; i < 5; ++i)                                             \
        gemm_i4_v10<BM, BN, TM, TN><<<grd, blk>>>(dA, dB, dAs, dBs, dC, M, N, K); \
      hipDeviceSynchronize();                                                 \
      hipEvent_t e0, e1; hipEventCreate(&e0); hipEventCreate(&e1);            \
      const int rep = 20; hipEventRecord(e0);                                 \
      for (int r = 0; r < rep; ++r)                                           \
        gemm_i4_v10<BM, BN, TM, TN><<<grd, blk>>>(dA, dB, dAs, dBs, dC, M, N, K); \
      hipEventRecord(e1); hipEventSynchronize(e1);                            \
      float ms = 0; hipEventElapsedTime(&ms, e0, e1); ms /= rep;              \
      double tops = 2.0 * M * N * K / (ms / 1e3) / 1e12;                      \
      printf("  v10-1barrier %3dx%-3d / %dx%d : %7.3f ms  %6.2f TOPS\n",      \
             BM, BN, TM, TN, ms, tops);                                       \
      if (ms < best) { best = ms; bestName = "v10 " #BM "x" #BN "/" #TM "x" #TN; } \
    }                                                                         \
  }
  PROBA10(128, 64, 8, 4)
  PROBA10(64, 64, 4, 4)
  PROBA10(128, 128, 8, 8)
#define PROBA11(BM, BN, TM, TN)                                               \
  {                                                                           \
    dim3 blk(BM * BN / (TM * TN));                                            \
    dim3 grd((N + BN - 1) / BN, (M + BM - 1) / BM);                           \
    if (blk.x <= 256 && blk.x >= 64) {                                        \
      for (int i = 0; i < 5; ++i)                                             \
        gemm_i4_v11<BM, BN, TM, TN><<<grd, blk>>>(dA, dB, dAs, dBs, dC, M, N, K); \
      hipDeviceSynchronize();                                                 \
      hipEvent_t e0, e1; hipEventCreate(&e0); hipEventCreate(&e1);            \
      const int rep = 20; hipEventRecord(e0);                                 \
      for (int r = 0; r < rep; ++r)                                           \
        gemm_i4_v11<BM, BN, TM, TN><<<grd, blk>>>(dA, dB, dAs, dBs, dC, M, N, K); \
      hipEventRecord(e1); hipEventSynchronize(e1);                            \
      float ms = 0; hipEventElapsedTime(&ms, e0, e1); ms /= rep;              \
      double tops = 2.0 * M * N * K / (ms / 1e3) / 1e12;                      \
      printf("  v11-2groups %3dx%-3d / %dx%d : %7.3f ms  %6.2f TOPS\n",       \
             BM, BN, TM, TN, ms, tops);                                       \
      if (ms < best) { best = ms; bestName = "v11 " #BM "x" #BN "/" #TM "x" #TN; } \
    }                                                                         \
  }
  PROBA11(128, 64, 8, 4)
  PROBA11(64, 64, 4, 4)
#define PROBA12(BM, BN, TM, TN)                                               \
  {                                                                           \
    dim3 blk(BM * BN / (TM * TN));                                            \
    dim3 grd((N + BN - 1) / BN, (M + BM - 1) / BM);                           \
    if (blk.x <= 256 && blk.x >= 64) {                                        \
      for (int i = 0; i < 5; ++i)                                             \
        gemm_i4_v12<BM, BN, TM, TN><<<grd, blk>>>(dA, dB, dAs, dBs, dC, M, N, K); \
      hipDeviceSynchronize();                                                 \
      hipEvent_t e0, e1; hipEventCreate(&e0); hipEventCreate(&e1);            \
      const int rep = 20; hipEventRecord(e0);                                 \
      for (int r = 0; r < rep; ++r)                                           \
        gemm_i4_v12<BM, BN, TM, TN><<<grd, blk>>>(dA, dB, dAs, dBs, dC, M, N, K); \
      hipEventRecord(e1); hipEventSynchronize(e1);                            \
      float ms = 0; hipEventElapsedTime(&ms, e0, e1); ms /= rep;              \
      double tops = 2.0 * M * N * K / (ms / 1e3) / 1e12;                      \
      printf("  v12-scales-in-LDS %3dx%-3d / %dx%d : %7.3f ms  %6.2f TOPS\n",\
             BM, BN, TM, TN, ms, tops);                                       \
      if (ms < best) { best = ms; bestName = "v12 " #BM "x" #BN "/" #TM "x" #TN; } \
    }                                                                         \
  }
  PROBA12(128, 64, 8, 4)
  PROBA12(64, 64, 4, 4)
#define PROBA13(BM, BN, TM, TN)                                               \
  {                                                                           \
    dim3 blk(BM * BN / (TM * TN));                                            \
    dim3 grd((N + BN - 1) / BN, (M + BM - 1) / BM);                           \
    if (blk.x <= 256 && blk.x >= 64) {                                        \
      for (int i = 0; i < 5; ++i)                                             \
        gemm_i4_v13<BM, BN, TM, TN><<<grd, blk>>>(dA, dB, dAs, dBs, dC, M, N, K); \
      hipDeviceSynchronize();                                                 \
      hipEvent_t e0, e1; hipEventCreate(&e0); hipEventCreate(&e1);            \
      const int rep = 20; hipEventRecord(e0);                                 \
      for (int r = 0; r < rep; ++r)                                           \
        gemm_i4_v13<BM, BN, TM, TN><<<grd, blk>>>(dA, dB, dAs, dBs, dC, M, N, K); \
      hipEventRecord(e1); hipEventSynchronize(e1);                            \
      float ms = 0; hipEventElapsedTime(&ms, e0, e1); ms /= rep;              \
      double tops = 2.0 * M * N * K / (ms / 1e3) / 1e12;                      \
      printf("  v13-pairs %3dx%-3d / %dx%d : %7.3f ms  %6.2f TOPS\n",         \
             BM, BN, TM, TN, ms, tops);                                       \
      if (ms < best) { best = ms; bestName = "v13 " #BM "x" #BN "/" #TM "x" #TN; } \
    }                                                                         \
  }
  PROBA13(128, 64, 8, 4)
  PROBA13(128, 64, 8, 8)
  PROBA13(64, 128, 8, 8)
  PROBA13(128, 64, 4, 8)
#define PROBAX(NAME, TAG, BM, BN, TM, TN)                                     \
  {                                                                           \
    dim3 blk(BM * BN / (TM * TN));                                            \
    dim3 grd((N + BN - 1) / BN, (M + BM - 1) / BM);                           \
    if (blk.x <= 256 && blk.x >= 64) {                                        \
      for (int i = 0; i < 5; ++i)                                             \
        NAME<BM, BN, TM, TN><<<grd, blk>>>(dA, dB, dAs, dBs, dC, M, N, K);    \
      hipDeviceSynchronize();                                                 \
      hipEvent_t e0, e1; hipEventCreate(&e0); hipEventCreate(&e1);            \
      const int rep = 20; hipEventRecord(e0);                                 \
      for (int r = 0; r < rep; ++r)                                           \
        NAME<BM, BN, TM, TN><<<grd, blk>>>(dA, dB, dAs, dBs, dC, M, N, K);    \
      hipEventRecord(e1); hipEventSynchronize(e1);                            \
      float ms = 0; hipEventElapsedTime(&ms, e0, e1); ms /= rep;              \
      double tops = 2.0 * M * N * K / (ms / 1e3) / 1e12;                      \
      printf("  %-22s %3dx%-3d / %dx%d : %7.3f ms  %6.2f TOPS\n", TAG,        \
             BM, BN, TM, TN, ms, tops);                                       \
      if (ms < best) { best = ms; bestName = TAG; }                           \
    }                                                                         \
  }
  PROBAX(gemm_i4_v16, "v16-setprio", 128, 64, 8, 4)
  PROBAX(gemm_i4_v17, "v17-reorder", 128, 64, 8, 4)
  {
    dim3 blk(128 * 64 / 32), grd((N + 63) / 64, (M + 127) / 128);
    for (int i = 0; i < 5; ++i)
      gemm_i4_diag3<128, 64, 8, 4><<<grd, blk>>>(dA, dB, dAs, dBs, dC, M, N, K);
    hipDeviceSynchronize();
    hipEvent_t e0, e1; hipEventCreate(&e0); hipEventCreate(&e1);
    hipEventRecord(e0);
    for (int r = 0; r < 20; ++r)
      gemm_i4_diag3<128, 64, 8, 4><<<grd, blk>>>(dA, dB, dAs, dBs, dC, M, N, K);
    hipEventRecord(e1); hipEventSynchronize(e1);
    float ms = 0; hipEventElapsedTime(&ms, e0, e1); ms /= 20;
    printf("  D3 without scale arithmetic (wrong result): %7.3f ms  %6.2f TOPS\n",
           ms, 2.0 * M * N * K / (ms / 1e3) / 1e12);
  }
  {
    dim3 blk(128 * 64 / 32), grd((N + 63) / 64, (M + 127) / 128);
    for (int i = 0; i < 5; ++i)
      gemm_i4_diag4<128, 64, 8, 4><<<grd, blk>>>(dA, dB, dAs, dBs, dC, M, N, K);
    hipDeviceSynchronize();
    hipEvent_t e0, e1; hipEventCreate(&e0); hipEventCreate(&e1);
    hipEventRecord(e0);
    for (int r = 0; r < 20; ++r)
      gemm_i4_diag4<128, 64, 8, 4><<<grd, blk>>>(dA, dB, dAs, dBs, dC, M, N, K);
    hipEventRecord(e1); hipEventSynchronize(e1);
    float ms = 0; hipEventElapsedTime(&ms, e0, e1); ms /= 20;
    printf("  D4 without LDS reads in the loop (wrong result): %7.3f ms  %6.2f TOPS\n",
           ms, 2.0 * M * N * K / (ms / 1e3) / 1e12);
  }
  {
    dim3 blk(128 * 64 / 32), grd((N + 63) / 64, (M + 127) / 128);
    for (int i = 0; i < 5; ++i)
      gemm_i4_diag5<128, 64, 8, 4><<<grd, blk>>>(dA, dB, dAs, dBs, dC, M, N, K);
    hipDeviceSynchronize();
    hipEvent_t e0, e1; hipEventCreate(&e0); hipEventCreate(&e1);
    hipEventRecord(e0);
    for (int r = 0; r < 20; ++r)
      gemm_i4_diag5<128, 64, 8, 4><<<grd, blk>>>(dA, dB, dAs, dBs, dC, M, N, K);
    hipEventRecord(e1); hipEventSynchronize(e1);
    float ms = 0; hipEventElapsedTime(&ms, e0, e1); ms /= 20;
    printf("  D5 neither LDS nor fetching (wrong result):   %7.3f ms  %6.2f TOPS\n",
           ms, 2.0 * M * N * K / (ms / 1e3) / 1e12);
  }
  {
    dim3 blk(64 * 64 / 16), grd((N + 63) / 64, (M + 63) / 64);
    for (int i = 0; i < 5; ++i)
      gemm_i4_diag<64, 64, 4, 4, 1><<<grd, blk>>>(dA, dB, dAs, dBs, dC, M, N, K);
    hipDeviceSynchronize();
    hipEvent_t e0, e1; hipEventCreate(&e0); hipEventCreate(&e1);
    hipEventRecord(e0);
    for (int r = 0; r < 20; ++r)
      gemm_i4_diag<64, 64, 4, 4, 1><<<grd, blk>>>(dA, dB, dAs, dBs, dC, M, N, K);
    hipEventRecord(e1); hipEventSynchronize(e1);
    float ms = 0; hipEventElapsedTime(&ms, e0, e1); ms /= 20;
    printf("  D1 without LDS AND without fetching (wrong result): %7.3f ms  %6.2f TOPS\n",
           ms, 2.0 * M * N * K / (ms / 1e3) / 1e12);
  }
  {
    dim3 blk(64 * 64 / 16), grd((N + 63) / 64, (M + 63) / 64);
    for (int i = 0; i < 5; ++i)
      gemm_i4_diag2<64, 64, 4, 4, 2><<<grd, blk>>>(dA, dB, dAs, dBs, dC, M, N, K);
    hipDeviceSynchronize();
    hipEvent_t e0, e1; hipEventCreate(&e0); hipEventCreate(&e1);
    hipEventRecord(e0);
    for (int r = 0; r < 20; ++r)
      gemm_i4_diag2<64, 64, 4, 4, 2><<<grd, blk>>>(dA, dB, dAs, dBs, dC, M, N, K);
    hipEventRecord(e1); hipEventSynchronize(e1);
    float ms = 0; hipEventElapsedTime(&ms, e0, e1); ms /= 20;
    printf("  D2 fetching present, no LDS reads (wrong result): %7.3f ms  %6.2f TOPS\n",
           ms, 2.0 * M * N * K / (ms / 1e3) / 1e12);
  }
  printf("  best: %s  (%.3f ms, %.2f TOPS)\n", bestName, best,
         2.0 * M * N * K / (best / 1e3) / 1e12);
  // The last run of the best shape leaves C for the check; take 128x128/8x8.
  {
    dim3 blk(128 * 64 / (8 * 4)), grd((N + 63) / 64, (M + 127) / 128);
    gemm_i4_v13<128, 64, 8, 4><<<grd, blk>>>(dA, dB, dAs, dBs, dC, M, N, K);
    hipDeviceSynchronize();
  }

  // ── Correctness: a few random elements against direct computation ──
  std::vector<float> hC((long)M * N);
  hipMemcpy(hC.data(), dC, (long)M * N * 4, hipMemcpyDeviceToHost);
  int bad = 0;
  for (int t = 0; t < 12; ++t) {
    int m = rand() % M, n = rand() % N;
    double ref = 0;
    for (int g = 0; g < NG; ++g) {
      long s = 0;
      for (int w = 0; w < WORDS; ++w) {
        int aw = hA[(long)m * K8 + g * WORDS + w];
        int bw = hB[(long)n * K8 + g * WORDS + w];
        for (int k = 0; k < 8; ++k) s += nibble(aw, k) * (long)nibble(bw, k);
      }
      ref += (double)s * hAs[(long)m * NG + g] * hBs[(long)n * NG + g];
    }
    double got = hC[(long)m * N + n];
    double vidn = fabs(got - ref) / (fabs(ref) + 1e-6);
    if (vidn > 1e-4) { ++bad; printf("  MISMATCH m=%d n=%d: %.4f vs %.4f\n", m, n, got, ref); }
  }
  printf("  correctness: %s (12 random elements)\n",
         bad ? "ERROR" : "matches direct computation");
  return bad ? 1 : 0;
}
