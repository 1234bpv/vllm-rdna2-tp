# E6.1: baseline of linear kernels, 27.09.2026

The study is finished without changing the installed kernel: on the actual
qkv/gate_up the current choice remained the best of those checked. Ts10
(≥15%) is not reached; closed by the plan rule for a gain <5%.

`tests/tools/skinny-accept.py`, GPU2 RX6800, group_size=128, fp16,
graph of 32 calls, median of nine measurements. All 20 points
are completed, outputs finite, graph=eager bitwise. References are saved
for a future candidate; this is not yet a bitwise check of a candidate.

| Shape K×M | N=1, ms | N=2 | N=3 | N=4 | N=5 | N4/N1 |
|---|---:|---:|---:|---:|---:|---:|
| qkv_proj 5120×7168 | 0.045931 | 0.054421 | 0.054079 | 0.062864 | 0.080640 | 1.369 |
| gate_up 5120×17408 | 0.097074 | 0.116515 | 0.120391 | 0.140693 | 0.183600 | 1.449 |
| gdn_qkvz 5120×8192 | 0.050619 | 0.060229 | 0.064275 | 0.074511 | 0.097068 | 1.472 |
| legacy_qkv_no_gate 5120×4096 | 0.031702 | 0.037340 | 0.056753 | 0.069086 | 0.081569 | 2.179 |

The actual gated qkv TP2 has 7168 outputs, not 4096; the old shape
is kept as a control. The historical ×2.43 on a different device/shape cannot
be considered today's baseline. The repeated weight fits into
Infinity Cache; the results are not the end-to-end bandwidth of all model layers.

Kernel names from the profiler confirmed the parameter choice of the installed
library. Runtime multi_processor_count=30 (WGP, not 60 physical CU).
N1: YTILE2/UNRL4; N2: 2/2. N3-5: 4/1 for qkv7168, gate_up17408,
GDN8192; the old 4096 stay at 2/4. This is a concrete difference of paths,
but its contribution to time still has to be checked.

An isolated sweep `tests/tools/skinny-tile-study.py` was prepared:
2/1, 2/2, 2/4, 4/1, 4/2, each output is compared bitwise with
the installed operator, with random asymmetric zero points.
N1 keeps the baseline parameters. The GPU sweep is not started until
the PP queue stops the server. The experiment library is separate, the fork is not changed.

Baseline source: `logs/skinny-base-2026-09-27.json`, `.pt`, `.log`.
SHA256 of the installed library: `607c3e00f89aec7a5456f284ef756a66ea76ade84cb1ad5e675d4e09b130a770`.

## Isolated sweep: result

`logs/skinny-tile-2026-09-27-v2.json`: 120/120 combinations
(4 shapes × N1…5 × baseline and 5 variants) matched
the installed operator bitwise, including with random zero points 0…15.
Both eager and graph were checked; before replay the output is filled with NaN, so
an empty graph cannot pass. The installed library was not rebuilt.

Time N=4, ms; `YTILE/UNRL`:

| Shape | Baseline | 2/1 | 2/2 | 2/4 | 4/1 | 4/2 |
|---|---:|---:|---:|---:|---:|---:|
| qkv_proj | 0.063238 | 0.109042 | 0.103023 | 0.106061 | 0.063255 | 0.073732 |
| gate_up | 0.141511 | 0.253649 | 0.241703 | 0.246558 | 0.141521 | 0.166854 |
| gdn_qkvz | 0.075066 | 0.124956 | 0.118141 | 0.121515 | 0.075056 | 0.088558 |
| legacy_qkv_no_gate | 0.069327 | 0.071839 | 0.067253 | 0.069363 | 0.041288 | 0.051172 |

For the actual qkv7168 and gate_up17408 the choice 4/1 is already the best among
those checked. The duplicate 4/1 differs from the baseline by less than 0.1%;
no speed-up ≥5%, let alone ≥15%, was found. Reducing YTILE to 2
slows down these shapes, raising UNRL to 2 with YTILE4 is also worse.

On the historical shape 4096 the choice 4/1 reduces time 0.069327->0.041288 ms
(≈40.4%, speed ≈+67.9%). So the dispatcher choice 2/4 explains a considerable
part of the large N4/N1 specifically for the old shape. This is **not** fulfilment of Ts10
for the actual gated qkv and gate_up. The difference in shapes and kernel choice explains
why the old forecast ×2.43 does not carry over to the current model. There are no
grounds to change the dispatcher of the production model; a global sweep of all
possible implementations was not carried out.

An end-to-end TP repeat is not needed under item 6.1: there is no kernel change
to install. The N1 control in the isolated library kept the
current parameters, all outputs matched, but this is not a statement about a new
installed kernel or a proven optimality of the current one.

### Rejected instrument attempts

The first compilation failed because of an unsuitable HIP bfloat16 header;
fixed to `hip/hip_bf16.h`. The first GPU run
`logs/skinny-tile-2026-09-27.json` measured an empty graph: the C call
held a stream taken before `torch.cuda.graph`. Its times are **invalid**.
In v2 the stream is taken inside the call, and the NaN overwrite check
confirms actual execution. The conclusions above rest on v2 only.
