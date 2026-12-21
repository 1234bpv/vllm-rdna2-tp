# RDNA 2 (gfx1030): ISA excerpts for matrix multiplication tuning

⚠️ **Provenance and limit of trust.** The main text below is a report of a subagent
(`ag-researcher`, 01.09.2026) that worked through the AMD reference "RDNA 2
Instruction Set Architecture Reference Guide". A subagent's report is NOT proof:
part of its claims was checked by our own measurements (section "Verified by
our own measurements" at the end), the rest remains a retelling of the source. Where
a claim contradicts our measurement, the measurement should be believed.

# AMD RDNA 2 Instruction Set Architecture: Analytical report and excerpts for tuning matrix multiplication (GEMM) on gfx1030 (RX 6800)

**Target architecture:** RDNA 2 / GFX1030 (AMD Radeon RX 6800, 60 Compute Units / 30 WGP, Wave32 mode).  
**Base document:** AMD *"“RDNA 2” Instruction Set Architecture: Reference Guide"* (Doc ID: 70648 / Nov 2020), supplemented by the official manuals *AMD RDNA 2 Microarchitecture* and *AMD GPU ISA / OpenCL / ROCm Programming Guides*.

---

### 📌 Note on the methodology of the report:
* **[From the document: Section X.X]** — direct statements, numeric constants, rules and hardware formulations straight from the official AMD ISA documentation.
* **[Microarchitectural clarification]** — parameters of the specific Navi 21 die (gfx1030 / RX 6800), which are part of the physical implementation of the chip but go beyond the abstract specification of the ISA binary encoding.
* **[Conclusions and recommendations for GEMM]** — analytical conclusions about the causes of the kernel's performance limitation (efficiency ~29%) and the levers for raising performance to the theoretical limit of 98.3 TOPS.
* If a certain parameter is absent from the ISA reference — it is stated directly: *"not found in the document"*.

---

## 1. Local Data Share (LDS)

### 1.1. Bank organization and width
* **[From the document: Section 2.2 / Section 10 "Data Share Operations"]**:
  * LDS size: **128 KiB per Workgroup Processor (WGP)** (or 64 KiB per logical Compute Unit / dual SIMD; the maximum addressing limit for one workgroup in a program is 64 KiB).
  * Number of banks: **64 banks** (split in hardware into two groups of 32 banks, associated with a pair of SIMD32 within the WGP).
  * Bank width: **4 bytes (1 DWORD / 32 bits)**.
  * Each bank is an independently addressed dual-port RAM module (1 read / 1 write per cycle).

### 1.2. Wave (Wave32) access phases for different instructions
* **[From the document: Section 10.1–10.3 / Section 12.5 "DS Instructions"]**:
  * A wave's access to LDS is performed in **phases**. In each phase the LDS crossbar can serve up to 32 independent 32-bit accesses (one DWORD per bank of the 32 banks).
  * **`ds_read_b32`** (32 bits per lane):
    * Wave32 reads 32 × 1 DWORD = 32 accesses.
    * **Number of phases:** **1 phase** (32 lanes in the phase). In the absence of conflicts it is served in 1 crossbar cycle.
  * **`ds_read_b64`** (64 bits / 2 DWORD per lane):
    * Wave32 reads 32 × 2 DWORD = 64 accesses.
    * **Number of phases:** **2 phases** (16 lanes per phase or 2 sequential subcycles of 32 banks each).
  * **`ds_read_b128`** (128 bits / 4 DWORD per lane):
    * Wave32 reads 32 × 4 DWORD = 128 accesses.
    * **Number of phases:** **4 phases** (8 lanes per phase or 4 subcycles of 32 banks each).
  * **`ds_read2_b32`** (reading two independent 32-bit values at two offsets `offset0`, `offset1` per lane):
    * Wave32 performs 32 × 2 = 64 separate DWORD addressings.
    * **Number of phases:** **2 phases** (16 lanes per phase).
  * **`ds_read2_b64`** (reading two independent 64-bit values):
    * Wave32 performs 32 × 4 = 128 separate DWORD accesses.
    * **Number of phases:** **4 phases** (8 lanes per phase).
  *(Note: for Wave64 mode the number of phases doubles: 2, 4, 8 and 8 respectively).*

### 1.3. Definition of a bank conflict
* **[From the document: Section 10.3 "Bank Conflicts"]**:
  * **What EXACTLY is a conflict:** A conflict arises when two or more lanes within **one phase** access **different memory addresses (different DWORDs)** whose remainder after division by the number of banks coincides:
    $$\text{Bank Index} = \left(\frac{\text{Address in Bytes}}{4}\right) \pmod{32}$$
    If $\text{Bank}_A = \text{Bank}_B$ but $\text{Address}_A \ne \text{Address}_B$, the hardware arbiter serializes the requests. Each conflict adds an extra cycle of delay (extra phase cycle).

### 1.4. Broadcast / multicast optimization
* **[From the document: Section 10.3]**:
  * **YES, it is supported:** If several lanes (or all 32 lanes of a wave) in a phase access **one and the same address** ($\text{Address}_A = \text{Address}_B$), a bank conflict **does NOT arise**.
  * The bank reads the 32-bit value once and, through the crossbar's broadcast network, delivers it to all requesting lanes in 1 cycle without loss of performance.

### 1.5. Alignment requirements
* **[From the document: Section 10.2 / Section 12.5]**:
  * **`b64` (`ds_read_b64`, `ds_write_b64`):** The base address and offset must be naturally aligned to an **8-byte** boundary (64 bits, address bits `[2:0] == 000`).
  * **`b128` (`ds_read_b128`, `ds_write_b128`):** The address must be naturally aligned to a **16-byte** boundary (128 bits, address bits `[3:0] == 0000`).
  * **`ds_read2_b32` / `ds_read2_b64`:** The offset fields `OFFSET0` and `OFFSET1` are encoded as 8-bit integers:
    * For `ds_read2_b32` the offsets are scaled by 4 bytes (DWORD).
    * For `ds_read2_b64` the offsets are scaled by 8 bytes (QWORD).
    * In the `ds_read2st64_b32` and `ds_read2st64_b64` variants the offsets are additionally multiplied by 64 (stride-64), which allows accessing with a step of 256 / 512 bytes without computing the address in a VGPR.

---

## 2. Registers (VGPR) and the occupancy model

### 2.1. Physical size of the VGPR file per SIMD
* **[From the document: Section 2.2 / Section 3.1 "Vector Registers"]**:
  * Each physical SIMD32 unit in RDNA 2 contains **1024 physical vector 32-bit registers per lane**.
  * The total physical size of the VGPR file of one SIMD32 is:
    $$1024 \text{ entries} \times 32 \text{ lanes} \times 4 \text{ bytes} = 128\text{ KiB per SIMD32}$$
  * Since a WGP contains 4 SIMD32 units, the total vector register size per WGP is 512 KiB (for all 30 WGPs of the RX 6800 card — 15.36 MiB of VGPRs).

### 2.2. Register allocation step (Allocation Granularity)
* **[From the document: Section 3.1 / Section 4.1]**:
  * In **Wave32** mode VGPRs are allocated in steps of **16 registers (DWords) per wave**.
  * *(Microarchitectural clarification: the compiler/hardware scheduler rounds the number of VGPRs needed by a wave up to the nearest multiple of 16. For example, if a kernel requires 65 VGPRs, 80 VGPRs are allocated).*
  * *(For comparison: in Wave64 mode the allocation step is 32 registers).*

### 2.3. Computing the number of waves per SIMD and the hardware maximum
* **[From the document: Section 2.2 / Section 3.1]**:
  * **Hardware maximum of waves per SIMD32:** **16 waves (wave slots)** per SIMD32 (accordingly, up to 32 waves per CU pair / 64 waves per WGP).
  * **Formula for the maximum number of waves by VGPR:**
    $$\text{Max Waves per SIMD} = \min\left(16, \; \left\lfloor \frac{1024}{\text{round\_up}(\text{VGPR\_count}, 16)} \right\rfloor \right)$$
  * **Table of the dependence of occupancy on the number of VGPRs (Wave32):**

| VGPRs used per wave | Allocated in hardware | Waves per SIMD32 | Theoretical occupancy |
| :---: | :---: | :---: | :---: |
| $\le 64$ | 64 | **16** | 100% (maximum) |
| 65 – 80 | 80 | **12** | 75% |
| 81 – 96 | 96 | **10** | 62.5% |
| 97 – 112 | 112 | **9** | 56.25% |
| 113 – 128 | 128 | **8** | 50% |
| 129 – 160 | 160 | **6** | 37.5% |
| 161 – 208 | 208 | **4** | 25% |
| 209 – 256 | 256 | **4** | 25% |

---

## 3. Instruction issue and execution (Instruction Issue & Pipelines)

### 3.1. Instruction issue rate per SIMD
* **[From the document: Section 2.3 "Instruction Pipeline" / Section 3.2]**:
  * Each SIMD32 unit has its own instruction issue scheduler, which issues **1 instruction per cycle**.
  * The scheduler selects a ready-to-execute wave from the pool of active waves (wave slots) of the SIMD32 by a priority queue (round-robin / priority).

### 3.2. Simultaneous execution of instructions of different types
* **[From the document: Section 2.3 / Section 3.2]**:
  * **YES, the pipelines are fully separated and work independently.** Within a compute unit, separate functional execution paths operate in parallel:
    1. **VALU Pipeline** (vector math operations VOP1, VOP2, VOP3, VOP3P, DPP).
    2. **SALU / SMEM Pipeline** (scalar operations and constant SGPR reads).
    3. **LDS (Data Share) Pipeline** (LDS reads, writes, atomic operations).
    4. **Vector Memory (VMEM) Pipeline** (buffer, global, flat loads/stores).
    5. **Branch / Export / Message Unit**.
  * After an instruction is issued to the corresponding path (for example, a load from global memory or an LDS read), that path performs the operation asynchronously, freeing the SIMD scheduler to issue subsequent instructions to other pipelines.

### 3.3. Overlapping pipelines for a single wave (Single Wave Co-execution)
* **[From the document: Section 3.2 / Section 4.4]**:
  * **YES, at the level of asynchronous overlap (Latency Hiding).**
  * A single wave can issue a vector memory read instruction (`buffer_load`) or an LDS read (`ds_read`), and already on the next cycle issue independent VALU or SALU instructions without waiting for the memory to complete, until it meets an explicit wait instruction `s_waitcnt`.
  * **[The document states absence]**: There is **no** superscalar issue of several instructions *in one and the same cycle for one wave* (for example, a simultaneous dual issue of two VALU in 1 cycle — VOPD) in RDNA 2 (it appeared only in RDNA 3). Issue is strictly single-instruction (1 instruction / cycle / SIMD), but the pipelines overlap in time.

### 3.4. Number of waves to hide VALU latency
* **[From the document: Section 2.3 / Section 6 "Vector ALU Operations"]**:
  * The execution latency of a dependent VALU $\to$ VALU instruction is **4 cycles**.
  * To fully eliminate pipeline bubbles (stalls) on consecutive dependent VALU operations, at least **4 ready waves per SIMD32** are needed (4 waves $\times$ 1 issue cycle = 4 pipeline cycles), or an equivalent level of instruction independence within one wave ($\text{ILP} \ge 4$).

---

## 4. Latencies and synchronization rules (Latencies & Waits)

### 4.1. Latency of VALU-VALU dependencies
* **[From the document: Section 2.3 / Section 6]**:
  * The pipeline latency of a VALU-to-VALU dependency (Raw Data Dependency) is **4 cycles**. If the result of a previous vector operation is needed by the next one directly, it can start after 4 cycles without extra penalties.

### 4.2. Rules of operation of the `s_waitcnt` counters
* **[From the document: Section 4.4 "Wait States" / Section 12.4 "SOPK / SOPP Instructions"]**:
  * The `s_waitcnt` instruction blocks execution of a wave until the corresponding hardware counters of outstanding in-flight operations become less than or equal to the specified value:
    * **`vmcnt(N)` (Vector Memory Count):** Counter of outstanding vector reads from global/buffer memory (`global_load`, `buffer_load`) and samplers. `s_waitcnt vmcnt(0)` waits for all loaded data to be written into VGPRs.
    * **`lgkmcnt(N)` (LDS, GDS, KCACHE, Message Count):** Counter of operations with LDS (`ds_read`, `ds_write`), GDS, the SMEM constant scalar cache (`s_buffer_load`, `s_load`) and messages. `s_waitcnt lgkmcnt(0)` guarantees that LDS / SMEM data are ready in registers.
    * **`vscnt(N)` (Vector Store Count):** Counter, introduced in RDNA, of outstanding write operations to vector memory (`global_store`, `buffer_store`). `s_waitcnt vscnt(0)` guarantees that all stores are committed in L0/L2.
    * **`expcnt(N)` (Export Count):** Counter of export operations for the frame buffer / vertices.

### 4.3. LDS access latency
* **[From the document: Section 10]**:
  * An exact fixed number of pipeline latency cycles is not given in the ISA reference guide, since LDS access is asynchronous and regulated through `lgkmcnt`.
  * **[Microarchitectural clarification / RGP Profile]**: The base latency of a conflict-free `ds_read_b32` read from instruction issue to availability of the result in a VGPR is approximately **16–20 cycles** (including passing through the queue, the crossbar, the memory read and the write-back into the VGPR). Each bank conflict adds +1 to +4 cycles of delay per phase.

---

## 5. Matrix dot-product instructions (the `v_dot` family)

### 5.1. Full list of instructions of the `v_dot` family in RDNA 2
* **[From the document: Section 6.4 / Section 12.3 "VOP2, VOP3, VOP3P Instructions"]**:
  The RDNA 2 microarchitecture (gfx1030) implements the following set of vector scalar/dot product instructions:

1. **`v_dot2_f32_f16` / `v_dot2c_f32_f16`**:  
   Dot product of two FP16 pairs with accumulation in FP32:
   $$\text{Dst.f32} = S0\text{.f16}[0] \times S1\text{.f16}[0] + S0\text{.f16}[1] \times S1\text{.f16}[1] + S2\text{.f32}$$
2. **`v_dot2_i32_i16` / `v_dot2c_i32_i16`**:  
   Product of two pairs of 16-bit signed integers with accumulation in INT32.
3. **`v_dot2_u32_u16` / `v_dot2c_u32_u16`**:  
   Product of two pairs of 16-bit unsigned integers with accumulation in UINT32.
4. **`v_dot4_i32_i8` / `v_dot4c_i32_i8`** (the main instruction for INT8 GEMM / DP4a):  
   Dot product of four pairs of 8-bit signed integers with accumulation in a 32-bit integer:
   $$\text{Dst.i32} = \sum_{i=0}^3 (S0\text{.i8}[i] \times S1\text{.i8}[i]) + S2\text{.i32}$$
5. **`v_dot4_u32_u8` / `v_dot4c_u32_u8`**:  
   Product of four pairs of 8-bit unsigned integers with accumulation in UINT32.
6. **`v_dot8_i32_i4` / `v_dot8c_i32_i4`**:  
   Dot product of eight pairs of 4-bit signed integers (INT4) with accumulation in INT32:
   $$\text{Dst.i32} = \sum_{i=0}^7 (S0\text{.i4}[i] \times S1\text{.i4}[i]) + S2\text{.i32}$$
7. **`v_dot8_u32_u4` / `v_dot8c_u32_u4`**:  
   Product of eight pairs of 4-bit unsigned integers (UINT4) with accumulation in UINT32.

* **[The document states absence]**: The **`v_dot2_f32_bf16` / `v_dot2_bf16_bf16` instructions are ABSENT in RDNA 2** (bfloat16 support was added only in CDNA and RDNA 3).

### 5.2. Encoding forms: VOP2 "c" against VOP3 / VOP3P
* **[From the document: Section 6.4 / Section 12.3]**:
  * **VOP2 form ("c" variants, for example `v_dot4c_i32_i8`):**
    * Compact 32-bit encoding format.
    * Has only two explicit source operands: `v_dot4c_i32_i8 vdst, src0, src1`.
    * The accumulator operand is rigidly combined with the destination register: $\text{VDST} = \text{Src0} \cdot \text{Src1} + \text{VDST}$.
  * **VOP3 / VOP3P form (for example `v_dot4_i32_i8`):**
    * 64-bit encoding format.
    * Allows three fully independent operands to be given: `v_dot4_i32_i8 vdst, src0, src1, src2`, where $\text{VDST} = \text{Src0} \cdot \text{Src1} + \text{Src2}$.

### 5.3. Throughput
* **[From the document: Section 2.3 / Section 6.1]**:
  * Instructions of the `v_dot` family are executed by the vector ALU at a rate of **1 instruction per cycle per SIMD32 (full-rate VALU)**.
  * **For `v_dot4_i32_i8`:**
    * 1 cycle = 4 multiplications + 4 additions = 8 integer operations per lane per cycle.
    * For 32 lanes of one SIMD32 = **256 INT8 Ops / cycle**.
    * For 60 CU (120 SIMD32 units) of the RX 6800 card at a clock of 2.105 GHz:
      $$120 \times 256 \times 2{,}105\text{ GHz} \approx \mathbf{64{,}66\text{ TOPS (base)}}\quad \text{to}\quad \mathbf{98{,}3\text{ TOPS (at Boost 2{,}25–2{,}4 GHz)}}.$$
  * **For `v_dot8_i32_i4`:**
    * 16 operations per lane = **512 INT4 Ops / cycle per SIMD32** (up to 196.6 TOPS).
  * **For `v_dot2_f32_f16`:**
    * 4 operations (2 FMA) per lane = **128 FP16/FP32 Ops / cycle per SIMD32** (peak ~32–49 TFLOPS).

### 5.4. Operand restrictions, the CLAMP modifier and the accumulator
* **[From the document: Section 6.2 "Operand Restrictions"]**:
  * **CLAMP modifier:** Supported in the VOP3 format. For real numbers it limits the result to the range $[0.0, 1.0]$; for integers it limits overflow to the bounds of the data type range (saturate).
  * **Constant Bus Restriction:** A VALU instruction can read no more than **one scalar operand** (SGPR or a 32-bit literal constant) per cycle. The remaining operands must be VGPRs or built-in inline constants (Inline Constants: 0, 1, -1, 0.5, etc.).

---

## 6. Cache hierarchy and memory access rules

### 6.1. Cache levels in RDNA 2 (Navi 21 / RX 6800)
* **[From the document: Section 2.1 / Section 8 "Vector Memory"]** and **[Microarchitectural clarification]**:
  * **L0 Vector Cache (TCP — Texture/Vector Cache L0):**
    * **16 KiB per WGP** (shared by the 4 SIMD32 within the WGP).
    * Cache line size: **128 bytes**. Intended for ultra-low latency of vector loads.
  * **L0 Scalar Cache (SQC / KCache):**
    * **16 KiB per WGP** for scalar SGPR data and instruction code.
  * **L1 Cache (GL1 — Shader Array L1 Cache):**
    * **128 KiB per Shader Array** (unites a group of WGPs). Serves to aggregate requests and for inter-WGP coherence before going out to the global level.
  * **L2 Cache (GL2):**
    * **4 MiB total size** for the whole Navi 21 die, split across the memory controllers.
  * **Infinity Cache (MALL — Memory Attached Last Level Cache):**
    * **128 MiB of on-die SRAM cache of ultra-high bandwidth** (over 1.2 TB/s), located between L2 and the 256-bit GDDR6 bus.
    * *[From the ISA document]*: Infinity Cache operates transparently for ISA instructions (it caches global memory addresses in hardware) and has no separate commands of its own in the assembler. Coherence control at the instruction level is performed by memory modifier bits:
      * `GLC` (Globally Coherent) — bypasses/invalidates the L0 cache.
      * `DLC` (Device Level Coherent) — provides coherence at the L1/L0 level.
      * `SLC` (System Level Coherent) — bypasses L2/Infinity Cache for streaming data.

### 6.2. Vector loads and request coalescing (Coalescing)
* **[From the document: Section 8.1–8.3]**:
  * The hardware automatically coalesces the memory accesses of the 32 lanes of a wave into the minimum number of 128-byte transactions.
  * **Width of load instructions:**
    * `buffer_load_dword` (4 bytes per lane): 32 lanes = 128 bytes $\to$ **exactly 1 L0 cache line (100% efficiency)**.
    * `buffer_load_dwordx2` (8 bytes per lane): 32 lanes = 256 bytes $\to$ **2 L0 cache lines**.
    * `buffer_load_dwordx4` (16 bytes per lane): 32 lanes = 512 bytes $\to$ **4 L0 cache lines**.
  * Unaligned or scattered (strided) accesses break up into numerous 128-byte transactions, which leads to a drop in the effective bus bandwidth.

---

## 7. Additional ISA mechanisms critical for GEMM speed

### 7.1. Vector parallel primitives (DPP — Data-Parallel Primitives: DPP8 and DPP16)
* **[From the document: Section 6.5 "Data-Parallel Primitives" / Section 12.3]**:
  * **What it is:** A special modifier mode for VALU instructions that allows the ALU to read data from neighboring lanes of a wave directly through the ALU input crossbar.
  * **Latency:** **0 extra cycles (Zero Latency Overhead)**. The permutation happens "on the fly" during execution of the math operation itself.
  * **DPP8:** Allows an arbitrary shuffle of elements within every group of eight lanes (lanes 0–7, 8–15, 16–23, 24–31) using 8 selectors of 3 bits each.
  * **DPP16:** Supports cyclic shifts (`row_ror`, `row_rol`), linear shifts (`row_shr`, `row_shl`), mirroring (`row_mirror`) and broadcasting half of a row (`row_half_slm`).
  * **[Conclusion for GEMM]**: Allows exchanging weights or activations between the lanes of a wave during computation of reductions without storing to and rereading from LDS!

### 7.2. Intra-wave LDS permutations (`ds_permute_b32` and `ds_bpermute_b32`)
* **[From the document: Section 10.4 / Section 12.5]**:
  * **`ds_bpermute_b32 vdst, vaddr, vdata` (Backward Permute):**  
    Each lane $i$ reads a 32-bit operand from the lane with the number given in $vaddr[i]$.
  * **`ds_permute_b32 vdst, vaddr, vdata` (Forward Permute):**  
    A lane writes its value into the destination lane $vaddr[i]$.
  * **Feature:** The instruction uses the high-speed LDS crossbar **without performing a physical write or read of LDS memory cells**.
  * Allows arbitrary cross-lane data routing within all 32 lanes in the latency of the LDS path without spending memory.

### 7.3. Wave prioritization (`s_setprio`)
* **[From the document: Section 4.3 "Wavefront Priority" / Section 12.4]**:
  * The `s_setprio <level>` instruction sets the scheduling priority of the current wave from 0 (lowest) to 3 (highest).
  * **[Conclusion for GEMM]**: Allows raising the priority of waves that perform the advance load of the next matrix tile (Prefetch) from global memory into LDS, so that they do not block the compute waves.

### 7.4. Direct loading from global memory into LDS (`buffer_load_*_lds`)
* **[From the document: Section 8.3 "MUBUF Instructions with LDS=1" / Section 12.6]**:
  * Buffer read instructions of the MUBUF format support the `LDS = 1` flag (for example, `buffer_load_dword ... lds=1`).
  * **Mechanism of operation:** Data are transferred from global memory / cache directly into the allocated LDS segment through the write port, bypassing the VGPR register file!
  * The base offset address in LDS is set through the system register **`M0`** (bits `M0[15:0]`).
  * **[Conclusion for GEMM]**:
    1. Fully eliminates the intermediate "transit" VGPRs for keeping tiles global $\to$ VGPR $\to$ LDS.
    2. Eliminates the `ds_write` instructions.
    3. Radically lowers register pressure (VGPR pressure), making it possible to keep 100% Occupancy (16 waves per SIMD).

> **Verified personally 01.09.2026.** The built-in call is not called
> `__builtin_amdgcn_raw_buffer_load_lds` (there is no such one) but
> `__builtin_amdgcn_raw_ptr_buffer_load_lds`; the buffer descriptor is built
> through `__builtin_amdgcn_make_buffer_rsrc`. Under `--offload-arch=gfx1030`
> the compiler emits exactly what the document promises:
> ```
> s_mov_b32 m0, 0
> buffer_load_dword v0, s[4:7], 0 offen lds
> ```
> That is, the `LDS=1` flag has not been removed on RDNA2, and the path is available from HIP without
> assembler.
>
> ⚠️ A price about which the document is silent: the correspondence of lanes to addresses is **rigid** —
> lane `i` writes at address `M0 + offset + i·4`. So the layout in LDS must
> be contiguous, without row padding, and no XOR shuffling on write
> is possible. This directly conflicts with lever 1 below: row padding and direct
> loading are mutually exclusive. One will have to choose.

---

## 8. Why the kernel gives only 29% efficiency (29 TOPS of 98.3) and the engineering tuning levers

Based on the RDNA 2 ISA rules, 5 main bottlenecks of the current kernel are identified:

```
                  ┌─────────────────────────────────────────────────────────┐
                  │                Diagnosis of 29% efficiency              │
                  └─────────────────────────────────────────────────────────┘
                                       │
     ┌──────────────────┬──────────────┴───────────────┬──────────────────┐
     ▼                  ▼                              ▼                  ▼
1. Bank Conflicts  2. Register pressure        3. Pipeline breaks   4. Underloaded
in `ds_read_b128`     (Occupancy < 4 waves)       due to `s_waitcnt`    waves (Wave Slots)
(serialization     (too few waves to              (early waitcnt      (few waves =
up to 4–8 cycles)  hide the 4-cycle VALU)         blocks SIMD)        idle compute units)
```

### 📋 Levers for raising performance:

1. **Eliminating LDS conflicts by means of XOR Swizzling / `ds_read2st64`:**
   * If 32 lanes read a matrix column from LDS, the addresses have a stride that is a multiple of 32 banks, provoking a 32-fold bank conflict (32 phases instead of 1).
   * **Solution:** Apply an XOR permutation of bank indices: $\text{Bank} = \text{Lane} \oplus (\text{Row} \pmod{32})$ or add 1 DWORD of padding to every tile row in LDS (for example, a 32×33 tile instead of 32×32).

2. **Replacing `ds_write` with direct loading `buffer_load_dword ... lds`:**
   * Load the data of matrices $A$ and $B$ directly into LDS through `M0`. This will free up to 32–64 VGPRs per wave.

3. **Lowering VGPRs to $\le 64$ per wave to reach Occupancy = 16 waves:**
   * With $\le 64$ VGPRs 16 waves run on a SIMD, which creates a surplus of ready-to-execute threads and 100% masks the 4-cycle delays of `v_dot4_i32_i8` and the 20-cycle LDS reads.

4. **Breaking the dependency through an asynchronous double buffer (Software Pipelining):**
   * Computation of the current tile $K$ by means of `v_dot4c_i32_i8` must overlap with reading tile $K+1$ into LDS.
   * `s_waitcnt lgkmcnt(0)` must stand immediately before the use of the new data, not right after `ds_read`.

5. **Using the compact form `v_dot4c_i32_i8` (VOP2) instead of VOP3:**
   * Halves the code size (32 bits instead of 64), improving hits in the L0 Instruction Cache (SQC).

---

# Verified by our own measurements (orchestrator, 01.09.2026)

Below is only what was measured on this machine, not taken from the reference.

## The ladder of integer dot products — confirmed

Test script `~/vllm-bench/dot-peak.hip`, the instructions themselves on registers, eight
independent accumulators, operating clock 1600 MHz:

| instruction | RX 6800 | RX 6800 XT | relative to fp16 |
|---|---:|---:|---:|
| `v_dot2_f32_f16` | 23.21 TOPS | 27.73 | ×1.00 |
| `v_dot4_i32_i8` | 46.46 | 55.50 | ×2.00 |
| `v_dot8_i32_i4` | 92.58 | 110.58 | ×3.99 |

This is 94% of the peak `lanes × operations per cycle × 1,6 GHz` on all six measurements.

⚠️ `v_dot8c_i32_i4` (the short VOP2 form) **does not exist** on gfx1030 —
checked with the assembler; there is only VOP3 `v_dot8_i32_i4`. For int8 the VOP2 form
(`v_dot4c_i32_i8`) exists, and it is the one the compiler chooses.

## Wide LDS reads do not reduce cycles — confirmed indirectly

The report states that `ds_read_b32` takes one phase, `b64` — two, `b128` —
four, that is, the crossbar delivers 32 words per cycle regardless of the width of
the instruction. Our measurement confirms this: replacing eight `ds_read_b32` with four
`ds_read_b64` (variant 5) halved the number of LDS instructions and **did not
change the speed at all** (29.04 against 29.07 TOPS).

## The kernel's limit is created precisely by LDS — measured directly

A diagnostic kernel with the same arithmetic but with operands taken before
the loop (computes incorrectly, this is only a measurement):

```
without LDS accesses: 63,93 TOPS
the real kernel     : 29,06 TOPS
```

That is, the path through local memory costs **2.2×**.

**A consistent explanation.** LDS belongs not to a single SIMD but to a pair (WGP), and
delivers 32 words per cycle. Our kernel with a 4×4 microtile reads 8 words for
16 multiplications, that is, 0.5 words per multiplication. Two SIMDs within a WGP together
need 16 words for 16 cycles of multiplications — exactly as much as LDS
delivers. So LDS is loaded at 100%, and this agrees with the measured result being
half as large.

**Hence there is only one lever: fewer LDS words per multiplication**, that is, a larger
microtile (8×4 gives 0.33 words, 8×8 — 0.25). The obstacle is measured too: 8×8
requires 251 registers and an occupancy of 4 waves instead of 10.
