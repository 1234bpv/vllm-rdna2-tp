# Linear-layer kernels at one recorded clock, 30.12.2026

Answers the question: how do W4A16, W4A8, W4A4 and hipBLASLt fp16 compare when all of them run on the same card at the same
clock. The earlier W4A16 numbers (August 2026) had no recorded clock, while W4A8 and W4A4 were taken at 1600 MHz.

**Setup.** One RX 6800 (60 CU), no server running. *M* = 2048, *K* = 5120, group size 128; *N* = 17408, for `torch.mm` *N* = 5120 (see the excluded runs). ROCm 7.2.4, PyTorch 2.13.0,
Triton 3.7.1, Linux 6.8. The clock limit of the card was 1900 MHz that day. The actual clock was read from hwmon every 10 ms during
the run, and the table gives its median. "At 1600 MHz" is the measured value multiplied by 1600 / clock.

| Kernel | Runs | Measured, TOPS | Clock, MHz | At 1600 MHz, TOPS |
|---|---:|---:|---:|---:|
| W4A16, Triton, tile 32 × 128 × 32, 4 warps (in use) | 4 | 13.83-13.87 | 1840 | 12.0 |
| W4A8, `kernels/int8-prods.hip` | 4 | 32.2-32.7 | 1835 | 28.3 |
| W4A4, `kernels/int4-prodg1.hip` | 3 | 59.6 | 1840 | 51.8 |
| fp16, `torch.mm` through hipBLASLt | 3 | 23.4-23.5 | 1833 | 20.5 |

The article uses the measured column: 13.8, 32.6 (median), 59.6 and 23.5.

**Instruction ceilings** of the same day, `kernels/dot-peak.hip`, four runs: 26.8-27.4 TFLOPS for fp16, 54.8-54.9 TOPS for int8, 107.8-109.2 TOPS for
int4. The calculated ceilings at the limit of 1900 MHz are 29.2, 58.4 and 116.7, so the measured ones are 94 % of them, the same share as at 1600 MHz.

**Against the earlier numbers at a real 1600 MHz.** The converted fp16 value agrees with the earlier 20.2 to about 2 %. The converted W4A8 value is
12 % above the earlier 25.3 and the converted W4A4 value is 5 % above the earlier 49.3. The kernel files are the same; the cause of the difference has
not been established. Compare kernels within one series, and do not mix rows of the two.

W4A8 is 2.4 times faster than W4A16 and 1.4 times faster than hipBLASLt fp16.

**Tiles of W4A16**, *N* = 17408, three runs each, set through `VLLM_ROCM_W4A16_TILE`:

| Tile M × N × K, warps | Measured, TFLOPS | Clock, MHz | At 1600 MHz, TFLOPS |
|---|---:|---:|---:|
| **32 × 128 × 32, 4 (in use)** | 13.83-13.84 | 1839 | 12.0 |
| 128 × 128 × 32, 8 | 4.95-4.97 | 1878 | 4.2 |
| 32 × 128 × 32, 8 | 3.20 | 1891 | 2.7 |
| 128 × 32 × 64, 8 | 2.90-2.91 | 1896 | 2.5 |
| 128 × 128 × 32, 4 (used before the gfx10 branch) | 2.06-2.08 | 1890 | 1.8 |

**Excluded runs.** In the first series the clock of the card dropped to about 1000 MHz, the limit set by the thermal guard, inside five of the six
runs at *N* = 17408: two of W4A16 and all three of `torch.mm`. A run with a changing clock cannot be converted, so these five are left out.
The second series of W4A16, with the tile set explicitly, had no drops and is used above together with the clean run of the first series.
