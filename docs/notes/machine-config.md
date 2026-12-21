# Configuration of the test-machine server after migration

Compiled 2026-08-17. Kubuntu 24.04.3, kernel 6.8.0-137, 2× E5-2699v3, 128 GB DDR4.

> ⚠️ **State as of 22.09.2026:** kernel 6.8.0-139; the display is connected to card
> `04:00.0` (`boot_vga=1`), that is, fix A from §2 has been done. The rest of the description
> is as of 17.08.

---

## 1. Fan control

### What was found

The board **has no BMC/IPMI** (DMI type 38 is empty), so `ipmitool` is not applicable.
The hardware monitor is a **Nuvoton NCT6779** on ISA 0xa20, driver `nct6775`
(loads without `acpi_enforce_resources=lax`).

| Channel | What it does |
|---|---|
| `pwm1` | affects nothing: nothing is connected to it (DC mode, 255) |
| **`pwm2`** | controls **both** fans at once, they cannot be driven separately |
| `pwm3/4/5` | no tachometers; whether there are fans there is to be checked by ear |

Measured characteristic of pwm2:

| PWM | RPM |
|---|---|
| 50 | ~770 |
| 60 | ~790 |
| 120 (BIOS factory) | ~1100 |
| 170 | ~1440 |
| 255 | ~1850 |

**Moving a fan to another port changed nothing**: there were two tach signals
and there are still two, and both react to pwm2 in the same way.

### The board sensors cannot be trusted

- `PECI Agent 0` reads ~13 °C low (24 °C versus 37 °C in `coretemp`);
- `AUXTIN1/2/3` - unconnected thermistors, show a constant 107-112 °C;
- `PCH_*` - a constant 0 °C;
- `Vcore` - 1.82 V, which is impossible for E5 v3 (non-standard divider).

All of this is hidden in `/etc/sensors.d/test-machine.conf`. Control is built on
`coretemp` (`Package id 0` / `Package id 1`, crit 86 °C).

### What is installed

| File | Purpose |
|---|---|
| `/usr/local/sbin/fanctl` | control daemon |
| `/etc/default/fanctl` | curve and parameters |
| `/etc/systemd/system/fanctl.service` | autostart |
| `/usr/local/sbin/fan-identify` | finding the noisy fan by ear |
| `/etc/sensors.d/test-machine.conf` | the false sensors, hidden |
| `/etc/modules-load.d/nct6775.conf` | driver autoload |

`fancontrol` is installed but **disabled** (`systemctl disable fancontrol`):
it binds exactly one temperature source to one PWM channel, whereas here one
channel cools both processors, so the maximum over the two packages is needed.
The unit has `Conflicts=fancontrol.service`, so that they do not fight over the channel.

### Curve (default)

```
CPU  <=40 °C -> pwm 60   (~790 RPM)
CPU   70 °C+ -> pwm 255  (~1850 RPM)
GPU  <=50 °C -> pwm 60
GPU   85 °C+ -> pwm 255
```
The maximum of the two is taken. The reaction upwards is instantaneous, downwards by 8 units per 5 s,
so that it does not hum in jerks. Verified under a load of 72 threads:
33 °C -> pwm 60; 49 °C -> 118; 57 °C -> 170; the descent is smooth.

Tuning is in `/etc/default/fanctl`, then `sudo systemctl restart fanctl`.
Quieter when idle: `PWM_MIN=50`. **Do not go below 40: the fans stall.**

Fail-safe: when the service stops, the channel returns to BIOS Smart Fan IV control
(`pwm2_enable=5`), that is, the fans do not stay at the minimum.

### If the noisy fan is not from this pair

```bash
sudo fan-identify        # all channels in turn
sudo fan-identify 3 4 5  # only those without a tachometer
```
Each channel is dropped to the minimum for 10 s; when the noise disappears, that is the one.
If no channel has any effect, the fan is not powered from the board (molex/PSU):
it is cured only by replacement or a reduced-voltage adapter.

---

## 2. Interface sluggishness after installing the second card

### Cause

Xorg made the primary screen the card to which **no monitor is connected**:

```
Provider 0: cap 0x9, Source Output, Sink Offload @ 04:00.0   ← renders
Provider 1: cap 0x6, Sink Output, Source Offload @ 07:00.0   ← the monitor is here
```

This is PRIME output offload: each frame is drawn on 04:00.0 and copied over
PCIe to 07:00.0 for output. On X11 this path is very slow.

Xorg chooses the primary by boot VGA, and VGA arbitration belongs to 04:00.0
(`vgaarb: ... owns=io+mem` in dmesg).

### Fix A - re-plug the cable (recommended)

Move the monitor to card **04:00.0**. Then the boot VGA and the output card coincide,
with no configs. **Bonus: you will see the POST screen and will be able to enter the BIOS**:
currently POST goes to 04:00.0, so with the monitor on 07:00.0 the BIOS is invisible to you.
And it is needed (see §3).

### Fix B - force the primary in Xorg

If the monitor must stay on 07:00.0, create
`/etc/X11/xorg.conf.d/10-primary-gpu.conf`:

```
Section "Device"
    Identifier "AMD-primary"
    Driver     "amdgpu"
    BusID      "PCI:7:0:0"
EndSection
```

Then restart the session. Downside: the BusID is hard-coded, so when the cards
are moved to other slots the file must be edited or removed, otherwise X will not come up.
Rollback from a TTY (Ctrl+Alt+F3): `sudo rm /etc/X11/xorg.conf.d/10-primary-gpu.conf`.

Check after the fix: in `xrandr --listproviders` the card with the monitor
must be `Source Output`:
```bash
xrandr --listproviders
```

---

## 3. What to change in the BIOS

### NUMA - enabled, works (2026-08-17)

```
available: 2 nodes (0-1)
node 0 cpus: 0-17,36-53    node 0 size: 64309 MB
node 1 cpus: 18-35,54-71   node 1 size: 64450 MB
node distances:  0:10  1:21          ← 21 = over QPI
SRAT: 4440 bytes, ACPI v03 ALASKA A M I
```

The slot with the graphics card is **on socket 0**: `numa_node=0`, `local_cpulist = 0-17,36-53`.
So for inference:
```bash
numactl --cpunodebind=0 --membind=0  llama-server ...
```
Check the binding after every change of slot:
```bash
cat /sys/bus/pci/devices/0000:04:00.0/numa_node
cat /sys/bus/pci/devices/0000:04:00.0/local_cpulist
```

### State as of 2026-08-17 after the BIOS changes

| Option | State | How verified |
|---|---|---|
| Above 4G Decoding | **Enabled** | MMIO at `0x380000000000`, BAR 16 GB |
| Resizable BAR in BIOS | disabled, **and not needed** | `amdgpu` resizes the BAR itself |
| Memory frequency | 2133 MT/s (platform ceiling) | all 8 modules |
| NUMA | **does not work: BIOS does not publish SRAT** | ACPI tables |

**ReBAR need not be enabled in the BIOS on Linux.** Above 4G Decoding is enough:
the `amdgpu` driver at load time itself releases the small BAR and assigns the full one:
```
amdgpu 0000:04:00.0: BAR 0 [mem 0x383fe0000000-0x383fefffffff]: releasing   ← 256 MB
amdgpu 0000:04:00.0: BAR 0 [mem 0x380000000000-0x3803ffffffff]: assigned    ← 16 GB
[drm] Detected VRAM RAM=16368M, BAR=16384M
```
The CPU-visible VRAM grew from 256 MB to 15 GiB on both cards.

### Node Interleaving -> Disabled (important)

Currently:
```
available: 1 nodes (0)
node 0 cpus: 0..71
node 0 size: 128663 MB
```

Both sockets are glued into one NUMA node, that is, memory is interleaved between
the processors and about half of the accesses go over QPI. Consequences:

- **CPU inference loses**: `llama.cpp --numa distribute` and `numactl` have
  nothing to latch onto;
- `numa_node` of both GPUs = **-1**, that is, it is impossible to determine which slot is connected
  to which processor;
- your research plan on TP (the cross-socket point of the sweep, `lstopo`,
  `numa_node` as an independent variable) is **infeasible** in this state.

**Clarification after checking ACPI: the matter is not interleaving.**
The list of ACPI tables **has no SRAT**, the very table by which the firmware
describes the binding of memory and devices to sockets:

```
$ ls /sys/firmware/acpi/tables/
APIC DMAR DSDT dynamic FACP FACS FIDT FPDT HPET MCFG NITR PRAD SSDT1 SSDT2 SSDT3 UEFI WDDT
$ dmesg | grep -i numa
[    0.000000] No NUMA configuration found
```

If Node Interleaving were enabled, the BIOS would usually still publish
an SRAT with one domain. Here there is no table at all: the firmware does not report
the topology in principle. So the menu may simply not have the corresponding option.

Where to look (names from Intel RC for Grantley/C612):
- `Advanced` -> `Chipset Configuration` -> `North Bridge` -> `Memory Configuration`
  -> **`NUMA`** / `NUMA Optimized`
- nearby: `Socket Interleave Below 4GB`, `Memory Interleave Mode`,
  `Channel Interleaving`, `Rank Interleaving`
- `North Bridge` -> `QPI Configuration` -> `QPI General Configuration`
  -> `Cluster On Die (COD)`

On these boards the `Chipset Configuration` submenu is usually **hidden**. Options:
key combinations on the main screen (`Ctrl+F1`, `Alt+F`, unreliable) or a modified
BIOS from the repositories in the migration notes, which unlocks the hidden options.
It is worth reading their changelog first: if this firmware cannot do SRAT at all,
no option will help.

**What works without SRAT:** the core topology is visible (`lscpu -p=CPU,SOCKET`,
36 threads per socket), so binding **threads** through `taskset` is possible.
Only the placement of **memory** remains uncontrolled.

#### Both GPUs are on socket 0

```
-+-[0000:00]-+-02.0-[02-04]--...--[04]--+-00.0     ← RX 6900 XT
 |           +-03.0-[05-07]--...--[07]--+-00.0     ← RX 6800 XT
 +-[0000:7f]  (uncore of socket 0)
   [0000:80]  only 4 service functions, no PCIe bridge
```

Consequences after enabling NUMA:

- both cards will get `numa_node=0`; the optimal binding for inference is
  `numactl --cpunodebind=0 --membind=0` (36 threads, **64 GB** of local memory);
- socket 1 (36 threads + 64 GB) becomes remote: useful for pure-CPU tasks,
  but not for feeding the graphics cards;
- **a process bound to node 0 will see 64 GB, not 128.** For inference on
  the GPU this is unimportant (the weights are in VRAM), but for a large CPU model one needs
  `numactl --interleave=all`, which reproduces the current behaviour on demand.

⚠️ **For §4 of the article:** the cross-socket point of the sweep is in question: on the bus of socket 1
there is currently not a single PCIe port. Possibly all slots are wired to CPU1, or possibly
the BIOS hides the empty ports. This is checked by moving a card to another slot
followed by `lspci -s 80:`.

### Above 4G Decoding -> Enabled, then Resizable BAR -> Enabled

**Measured 2026-08-17: Above 4G Decoding is currently DISABLED.** `/proc/iomem` has
not a single range above 4 GB. The cards came up only because their BARs are 256 MB each
and fit below 4 GB.

Both cards support ReBAR up to 16 GB:
```
BAR 0: current size: 256MB, supported: 256MB 512MB 1GB 2GB 4GB 8GB 16GB
```
but currently the CPU sees only 256 MB of 15 GiB (`mem_info_vis_vram_total`).

**The order of enabling is strictly this**: two BARs of 16 GB = 32 GB of MMIO,
which there is physically nowhere to put without Above 4G:

1. `Above 4G Decoding` -> Enabled -> boot -> check;
2. `Resizable BAR` -> Enabled -> boot -> check.

Before that, find the **Clear CMOS** jumper on the board: if the BIOS cannot hand out
the windows, there will be neither a picture nor POST, and the settings can be reset only with it.

Check after each step:
```bash
# MMIO above 4 GB must appear
sudo awk -F- '{ if (strtonum("0x"$1) >= 4294967296) print }' /proc/iomem | head
# BAR 0 must become 16GB, vis_vram must equal vram
sudo lspci -vv -s 04:00.0 | grep -A2 "Resizable BAR"
cat /sys/class/drm/card0/device/mem_info_vis_vram_total
```

---

## 3a. BIOS shows no picture (while Linux works)

It appeared right after enabling Above 4G Decoding.

**The card and the cable have nothing to do with it**: the firmware had working graphics output at
the moment of handing control to the kernel:
```
[drm] Initialized simpledrm 1.0.0 for simple-framebuffer.0
```
`simple-framebuffer` is created from the framebuffer that UEFI GOP provides. So GOP
was working. The monitor is connected to `04:00.0`, and `boot_vga=1` is exactly on it, that is,
POST goes to the correct card.

What to try, in decreasing order of chances:

1. **Move the monitor to DisplayPort.** On this card all three DPs are free, only
   HDMI is occupied. Firmware often initializes only one connector, and usually it is DP.
2. Press `Del`/`F2` from the moment power is applied: setup may be active
   even if it is not visible.
3. The monitor may not manage to synchronize: the prompt window is short,
   and Linux starts a few seconds later, which is why it is visible.

### Entering setup without guessing the moment

The firmware supports entering setup through an EFI variable; verified:
```
$ sudo od -An -tx1 /sys/firmware/efi/efivars/OsIndicationsSupported-*
 06 00 00 00 01 00 00 00 00 00 00 00
                ^^ bit0 = EFI_OS_INDICATIONS_BOOT_TO_FW_UI
```
So this works:
```bash
systemctl reboot --firmware-setup
```
This removes the problem of "did not manage to press Del". If after this the screen is still
black, the problem is precisely the picture output and not the entry. The flag is one-shot:
to get out, it is enough to power off with a long press and power on again.

### Console redirection over the serial port

The board has two real 16550As:
```
00:03: ttyS0 at I/O 0x3f8 (irq = 4)
serial8250: ttyS1 at I/O 0x2f8 (irq = 3)
```
If `Console Redirection` is enabled in the BIOS (often the default on server boards),
the setup menu is visible in a terminal from another machine: null-modem or USB-serial,
`screen /dev/ttyUSB0 115200` (8N1). For a board without built-in video this is the standard
way of administration.

### Resetting CMOS is not a dead end but a loop

The Clear CMOS jumper restores the factory values: Above 4G is disabled and
the BIOS picture appears. But as soon as you enable Above 4G again, the screen
will disappear again. So a reset makes sense only as **one pass with a ready list**:
enter, change everything needed (`NUMA`, `Above 4G Decoding`, and whatever else is needed),
save, and from then on live without a BIOS picture.

The list of changes should be written **before** the reset.

---

## 3b. Idle power draw and C6

### Breakdown of the draw (measured 2026-08-17)

One card, before and after enabling C6:

| Component | Watt | Source |
|---|---|---|
| Two CPU packages | 39.6 -> **28.0** with C6 | RAPL / turbostat |
| DRAM (8 modules) | 20.9 | RAPL |
| Graphics card | 12 | hwmon amdgpu |
| **Measured total** | **72.5 -> 60.9** | |
| PCH, two PCIe switches, NVMe, fans, VRM and PSU losses | ~57 | the difference up to 130 W |

Final configuration: two cards, C6 enabled:

| Component | Watt |
|---|---|
| package 0 (holds the root ports of both GPUs) | 21.4 |
| package 1 (no PCIe devices) | 14.3 |
| DRAM | 21.0 |
| GPUs together (RX 6800 + 6800 XT idle) | 18 |
| **Measured total** | **74.7** |

The second card costs ~8 W in package 0 (the root port and IIO belong to the same
power domain) plus its own ~9 W. The C6 residency at the same time is 94.5 %:
it did not degrade, the increase comes precisely from the card.

The processors with memory, by their own counters, give 61 W, so **40 W from
the wall socket for this configuration are unattainable**: that old figure referred to a different
build. In addition, a Chieftec 1450 W at 130 W works at 9 % of its power: 80 Plus
Gold is not certified below 10 %, 15-20 W are lost there, and this cannot be cured.

### Turbo boost is unlocked

```
MSR_TURBO_RATIO_LIMIT (0x1AD) = 0x2424242424242424
```
Each byte `0x24` = multiplier 36 -> **3.6 GHz on any number of cores**
(at stock the multipliers would drop to ~28 on all cores). The base is 2300 MHz.

**Disabling turbo to save power makes no sense:** when idle `Avg_MHz = 23` at
`Busy% = 1.35`, that is, it consumes nothing. It costs only under load.

### C6: why it works now although it hung when set in the BIOS

```
MSR_PKG_CST_CONFIG (0xE2) = 0x8401
  -> C-state limit = 1 (C2)
  -> CFG lock bit  = 1   (the register is locked, cannot be changed from Linux)
```

The BIOS limited the **package** C-state to C2 and locked the register. The conflict of
unlocked turbo with C6 lives precisely in the package states, where the PCU coordinates uncore
and turbo multipliers. That path is locked shut, so the only thing that gets enabled is C6 **at the level of
cores**, a different configuration from the one that hung:

| | Package state | Cores | Result |
|---|---|---|---|
| C6 through BIOS | PC6/PC7 | C6 | hang at boot |
| C6 through sysfs (now) | locked at PC2 | C6 | 28 W, stable |

In hardware C6 was not blocked: it was the `intel_idle` driver that kept it off.

### Stability check: passed

`sudo cstate-soak` (30 cycles idle↔all cores, 25 cycles of one core at 3.6 GHz,
60 s of all cores without a break):

```
C6 entries during the test: 699963
MCE lines: 0 -> 0
peak temperature: 60 C (crit 86)
RESULT: the system survived, no errors
```

Enabled permanently: `systemctl enable deep-cstates`.
Rollback: `sudo /usr/local/sbin/deep-cstates disable` (+ `systemctl disable`).

Files added: `/usr/local/sbin/deep-cstates`,
`/etc/systemd/system/deep-cstates.service`, `/usr/local/sbin/cstate-soak`.

### ⚠️ Disabled for the duration of an experiment (23.08)

`deep-cstates` is **stopped and removed from autostart**: this is NOT "forgot to enable".
The reason: since 18.08 the machine has repeatedly hung while IDLE, and C6 was enabled exactly on
17.08. The last three boots (`-1`, `-2`, `-3`) break off without a single
shutdown line, the MCA banks are clean, and the log has only the background chatter of
`warp-svc`. That is, this is a sudden loss of power/reset, not a kernel panic.
The `cstate-soak` soak did not catch it: it drove idle↔load transitions
in cycles, whereas the hang happens after a LONG uninterrupted idle.

This is the second suspect after the undervolt (`VOLT_OFFSET=0` since 21.08: the hangs
did not disappear, so the first suspicion weakens). We change one at a time: if several days
pass without hangs, C6 is to blame.

To restore:

```bash
sudo systemctl enable --now deep-cstates
```

To check the state without systemd:

```bash
cat /sys/devices/system/cpu/cpu0/cpuidle/state4/disable   # 1 = C6 disabled
```

Incidentally: the unit had both `After=multi-user.target` and
`WantedBy=multi-user.target`, exactly the pattern that on 19.08 produced an ordering
cycle and silently threw out `gpu-thermal-guard`. `After=` was **removed
right on 23.08**, so that it is not forgotten when C6 is restored; only
the implicit dependencies remain (`sysinit.target`, `basic.target`).

---

## 3c. Sleep prohibition (the board has no S3)

`ACPI: PM: (supports S0 S4 S5)` and `/sys/power/mem_sleep = [s2idle]`:
**S3 (suspend-to-RAM) is absent on this board**. So any "go to sleep" request
falls back to `s2idle`, which without firmware support hangs the machine.
This is the very cause of the hangs after about 15 minutes of idle.

Done:
```bash
systemctl mask sleep.target suspend.target hibernate.target \
                hybrid-sleep.target suspend-then-hibernate.target
```
`/etc/systemd/logind.conf.d/99-no-suspend.conf`: `IdleAction=ignore`,
`HandleSuspendKey=ignore`, `HandleHibernateKey=ignore`, `HandleLidSwitch=ignore`.

`~/.config/powermanagementprofilesrc` was rewritten: removed the groups
`DimDisplay`, `DPMSControl`, `SuspendSession` in all profiles;
in `SpecialBehavior` set `noSuspend=true`, `noScreenManagement=true`.
Backup: `powermanagementprofilesrc.bak-*`.

Check: `sudo systemctl suspend` -> `Call to Suspend failed: Access denied`.
Rollback: `systemctl unmask sleep.target suspend.target ...`

⚠️ `kwriteconfig5` **cannot delete groups** (`Internal KConfig error:
cannot mark groups as deleted`): the file must be edited directly.

*(Section 3d removed: mounting a private external disk, not related to the engine.)*

---

## 3e. llama.cpp with ROCm (built 2026-08-17)

### Build

```bash
git clone --depth 1 https://github.com/ggml-org/llama.cpp.git ~/llama.cpp
sudo apt-get install -y libcurl4-openssl-dev
cd ~/llama.cpp
HIPCXX=/opt/rocm/llvm/bin/clang++ HIP_PATH=/opt/rocm cmake -S . -B build \
    -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1030 -DCMAKE_BUILD_TYPE=Release \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_CURL=ON
cmake --build build --config Release -j 32
```

It builds **without patches** starting with ROCm 7.2.4 (see §3f).

On ROCm 6.2 the build failed at
`hip.h:249: error: unknown type name '__hip_fp8_e4m3'`: llama.cpp enables
the OCP type FP8 from `HIP_VERSION >= 60200000`, and in 6.2 there was only
`__hip_fp8_e4m3_fnuz`; the ordinary `e4m3` appeared in 6.3. The workaround (no longer
needed) was to raise the threshold in `ggml/src/ggml-cuda/vendors/hip.h` to `60300000`.

Check: `~/llama.cpp/build/bin/llama-cli --list-devices` must show
`ROCm0` and `ROCm1` with 16368 MiB each.

⚠️ The build prints `UI: download dist.tar.gz from b1 failed`: the web interface
of `llama-server` was not downloaded. It does not affect the API or inference, only the page
in the browser.

⚠️ In the fresh master `llama-cli` is **always** interactive; `-no-cnv` no longer
works. For a one-off prompt use `llama-completion`. Running `llama-cli` without a tty
on stdin gives an endless loop of `>` (in 10 min it generated a log of 2 GB).

### The model Qwen3.8-27B (arch `qwen35`)

`~/models/run-qwen3.8-27b.sh`: a server on `127.0.0.1:8090`
(8080 is taken by the LM Studio server), OpenAI-compatible API.

The standard mode is **context 131072, KV cache `q8_0`, MTP enabled**.
A real prompt of 9320 tokens + 325 generated, VRAM 30.6 GB of 34.3 GB:

| Metric      | without MTP | with MTP (standard) |
|-------------|------------|----------------|
| Prompt eval | 409.4 t/s  | 270.8 t/s      |
| Generation  | 16.6 t/s   | **27.3 t/s**   |
| Start-up time | ~10 s      | ~10 s          |

### MTP (speculative decoding)

The model has an MTP layer (`nextn_predict_layers = 1`). llama.cpp can
use it: `--spec-type draft-mtp`, no separate draft model is needed:
the context is built against the model itself, `load_mtp` is enabled automatically.
Draft acceptance is 60-70%, the mean length of the accepted run is 2.8-3.1 tokens.

**Quality does not suffer**: the drafts are verified by the target model, the output
distribution is identical to ordinary decoding. The price is VRAM (~1.4 GB) and the speed
of prompt processing.

⚠️ **MTP costs 34% of prompt eval**, because the draft context must run the same
prompt through its head. The break-even point:

```
MTP adds    +1.25 ms per prompt token
MTP saves 23.4 ms per generated token
-> worthwhile as long as prompt < ~19× the response length
```

For agentic work this is almost always worthwhile, because `llama-server` caches the prefix:
in a loop each turn processes only the new part of the context but generates the whole
response. For a one-off processing of a huge text with a short response it is
the other way round. It is switched off without a rebuild: `MTP=0 ~/models/run-qwen3.8-27b.sh`.

### Context and KV cache quantization

The KV cache is expensive: `16 full layers × (256+256) × 4 KV heads × 2 B = 64 KiB per
token` in f16. KV quantization requires flash attention (`-fa 1`).

| ctx  | KV f16   | KV q8_0  | KV q4_0 |
|------|----------|----------|---------|
| 32k  | 2.0 GiB  | 1.1 GiB  | 0.6 GiB |
| 128k | 8.0 GiB  | 4.3 GiB  | 2.3 GiB |
| 160k | 10.0 GiB | 5.3 GiB  | 2.8 GiB |
| 256k | 16.0 GiB | 8.5 GiB  | 4.5 GiB |

What really fits together with the weights (18.8 GiB) and mmproj (0.86 GiB):

| Configuration             | Generation | VRAM    | Status |
|---------------------------|-----------|---------|--------|
| **131072 + q8_0 + MTP**   | 27.1 t/s  | 29.4 GB | standard |
| 163840 + q4_0 + MTP       | 30.4 t/s  | 28.8 GB | works |
| 163840 + q8_0, without MTP | 19.0 t/s  | 30.6 GB | works |
| 163840 + q8_0 + MTP       | -         | -       | ❌ OOM |
| 262144 + q4_0 + MTP       | -         | -       | ❌ OOM |
| 262144 + q8_0             | -         | -       | ❌ OOM |

A context above 131072 with `q8_0` and MTP at once does not fit; 98304 and 114688
give the same speed, so 131072 is the maximum without losses.

### Why LM Studio did not load this model

```
failed to create MTP context: failed to allocate compute pp buffers
```

Two reasons, both about VRAM:

1. **The KV cache.** `context_length` in the metadata is 262144. The architecture is hybrid
   (`full_attention_interval = 4`), there are only 16 full-attention layers of 64, but they
   are heavy: `key_length = value_length = 256`, 4 KV heads.
   `16 × (256+256) × 4 × 2 B = 64 KiB per token` -> at 262k this is 16 GiB of
   cache alone. At 32k it is 2 GiB, at 128k 8 GiB.
2. **MTP.** `nextn_predict_layers = 1`; a separate context for speculative
   decoding is brought up for it: a second set of compute buffers,
   the largest of which is proportional to the vocabulary (248320 × n_ubatch × 4 B ≈ 0.5 GB).

⚠️ The line `failed to create MTP context` is a message of **llama.cpp itself**
(`common/speculative.cpp`), not of LM Studio. LM Studio has no MTP
implementation of its own, it merely called this code. It is cured by a smaller context (in llama.cpp it
is set explicitly rather than taken from the metadata) or `MTP=0`.

Without `--spec-type draft-mtp` llama.cpp simply ignores the MTP layer:
`model has unused tensor blk.64.nextn.*` in the log.

### KV cache quantization: measured quality and speed

Perplexity on wikitext-2, `-c 4096 --chunks 20`, the same corpus and seed.
Speed: `llama-bench -p 2048 -n 128`.

| KV            | PPL              | Δ to f16 | pp2048    | tg128 |
|---------------|------------------|----------|-----------|-------|
| f16 (baseline) | 5.9542 ± 0.0721  | -        | 402.7     | 18.99 |
| q8_0          | 5.9490           | −0.09%   | 401.9     | 18.61 |
| q8_0 K only   | 5.9577           | +0.06%   | -         | -     |
| q8_0 V only   | 5.9347           | −0.33%   | -         | -     |
| q5_1          | 5.9499           | −0.07%   | **88.2**  | 16.86 |
| q4_0          | 5.9987           | +0.75%   | 402.7     | 18.51 |

**The main point about speed:** ⚠️ `q5_1` collapses prompt processing **4.6 times**
(402 -> 88 t/s): there is no flash-attention kernel for it on ROCm, a slow
fallback path is taken. `q8_0` and `q4_0` have full kernels and cost ~2% of generation.
**Do not use `q5_1`.**

**The main point about quality:** all deviations are smaller than the measurement error (±0.072),
that is, on 20 chunks perplexity does not distinguish even `q4_0`. The only type that moved
it upwards consistently is `q4_0` (+0.75%).

⚠️ **Perplexity is a weak tool for this question.** It averages over
the whole text and does not catch precisely what is noticeable subjectively: following
instructions, reasoning, work with long context. Research confirms this
too: alignment degradation under KV quantization manifests itself at
low PPL. So "not visible in perplexity" ≠ "there is no difference".

Practical conclusion: take `q8_0` with confidence, `q4_0` only when it does not fit
otherwise, and preferably check on your own tasks.

Why K is more sensitive than V (according to the literature): an error in K passes through softmax
and affects the attention weights of all positions, whereas V is only mixed linearly.
In addition, K has outlier channels with a norm 10-100 times larger than the median, which
block-wise quantization by 32 values handles poorly. On this model the difference of
K-only versus V-only (+0.06% versus −0.33%) is in the same direction, but both are within the
noise.

### ⚠️ Keep the models on NVMe, not on an external HDD

The HDD is connected through `usb-storage` (BOT), not `uas`, and gives **32 MB/s** with
a link of 5 Gbit/s (`hdparm -t /dev/sdc` reads the raw device, that is, ntfs3
has nothing to do with it). Loading a 19-GB model from there takes over 10 minutes, and `mmap`
during inference through such a channel is unusable.

The active models are in `~/models` on NVMe (start-up from there is ~10 s), the HDD is a
cold archive.

---

## 3f. ROCm upgrade 6.2 -> 7.2.4 (2026-08-18)

Reason: llama.cpp master requires ROCm ≥ 6.3 (the type `__hip_fp8_e4m3`), otherwise
a patch has to be applied after every `git pull`.

### Check before the upgrade

gfx1030 (Navi21) is not in the official ROCm 7 support matrix, so before
installing it was checked whether the kernels remained in rocBLAS:

```bash
curl -sL https://repo.radeon.com/rocm/apt/7.2.4/pool/main/r/rocblas/\
rocblas_5.2.0.70204-93~24.04_amd64.deb -o rocblas.deb
dpkg-deb -c rocblas.deb | grep -c gfx1030      # -> 88 files, OK
```

### Installation

```bash
# backup copies of the repositories
sudo cp /etc/apt/sources.list.d/{rocm,amdgpu,amdgpu-proprietary}.list \
        /etc/apt/sources.list.d/…bak-2026-08-17-2357

curl -LO https://repo.radeon.com/amdgpu-install/7.2.4/ubuntu/noble/\
amdgpu-install_7.2.4.70204-1_all.deb
sudo apt-get install -y ./amdgpu-install_7.2.4.70204-1_all.deb  # will rewrite the repo lists
sudo apt-get update
sudo amdgpu-install --usecase=rocm --no-dkms -y
```

⚠️ **`--no-dkms` is mandatory.** Only
`amdgpu-dkms-firmware` is installed on the system, there is no DKMS module itself: the
amdgpu driver built into kernel 6.8 is used. Only userspace is updated, the kernel is not
touched.

After installation `/opt/rocm` -> `/opt/rocm-7.2.4`; the old `/opt/rocm-6.2.0`
stays in place. HIP 7.2.53211, clang 22.

### Result

- llama.cpp builds **without patches**;
- `rocminfo` sees both gfx1030;
- the generation speed did not change (18.3 t/s on 6.2 versus 17.8 t/s on 7.2.4:
  the difference is from `q8_0` and a five times larger context, not from ROCm).

### Rollback

```bash
sudo cp /etc/apt/sources.list.d/rocm.list.bak-2026-08-17-2357 \
        /etc/apt/sources.list.d/rocm.list      # likewise amdgpu.list
sudo apt-get update && sudo amdgpu-install --usecase=rocm --no-dkms -y
```

---

## 3g. GPU undervolt and clock limiting (2026-08-18)

The goal is to cut power consumption under inference. Everything was measured with `llama-bench` on
Qwen3.8-27B (`-p 2048 -n 128 -r 3`) with parallel `rocm-smi` sampling.

### Summary

**Standard: SCLK ≤ 1900 MHz, voltage offset −30 mV, MCLK stock.**
Consumption 491 -> 288 W (**−41%**) at a loss of 3% of generation.

Applied automatically: `/etc/systemd/system/gpu-tune.service` ->
`/usr/local/sbin/gpu-tune.sh`. OverDrive **does not survive a reboot**,
so without the service the settings are lost.

```bash
sudo systemctl disable --now gpu-tune.service   # rollback
sudo reboot                                     # or just reboot
```

### ⚠️ Main finding: MCLK must not be touched

An attempt to raise the memory to 1050 (= "2100" in the Adrenalin convention, where the number
is customarily twice as large) **collapsed generation by 26%**:

| MCLK (Linux / Windows) | tg128     | pp2048 |
|------------------------|-----------|--------|
| 1000 / 2000 (stock)    | **18.98** | 402    |
| 1025 / 2050            | 14.03     | 400    |
| 1050 / 2100            | 14.00     | 399    |

This is the change of memory timings known on the RX 6000: above a threshold the controller switches
to a weaker set, and the gain from frequency is eaten up with interest. Features:

- the degradation is **a jump**, not gradual: 1025 and 1050 give the same number;
- it does not affect `pp` at all (that is bound by the core), only `tg`;
- writing `m 1 1000`, that is, the stock value through the OD table, is harmless:
  the matter is precisely the magnitude;
- ⚠️ **on Windows the threshold is higher**: there the timings hold up to about 2098, which is why
  "2100" is considered a free overclock. In Linux it already breaks at 2050.
  The reason for the discrepancy is not established (a different table in the driver or SMU).

In addition, the system hang after which a reboot was needed
happened precisely on the configuration with the overclocked memory. Not proof, but consistent.

### The curve "core clock ↔ consumption" (−30 mV, MCLK stock)

| SCLK        | pp2048 | tg128 | W   | t/s per watt |
|-------------|--------|-------|-----|------------|
| stock ~2300 | 470.1  | 19.56 | 491 | 0.040      |
| 2200        | 458.2  | 15.31 | 412 | -          |
| 2100        | 438.2  | 15.01 | 358 | -          |
| **1900**    | 401.8  | 18.98 | 288 | 0.066      |
| 1700        | 361.5  | 18.56 | 258 | 0.072      |
| 1400        | 300.9  | 17.65 | 232 | 0.076      |

(Rows 2200 and 2100 were measured still with MCLK 1050, so their `tg` is understated: it was
this anomaly that led to the problem with the timings.)

Two different modes of operation:

- **`pp` (prompt processing)** scales with core clock almost linearly:
  it is dense matrix arithmetic, bound by computation;
- **`tg` (generation)** hardly depends on the clock: 1400 -> 1900 MHz give
  17.65 -> 18.98 t/s. It is bound by memory bandwidth.

So it is cheapest to save precisely on the core. If `pp` is not critical, **1700 MHz
gives −47% consumption at −5% generation**, the best point by efficiency.

### Technical details

- `pp_od_clk_voltage` is available because `ppfeaturemask = 0xfff7ffff` contains the bit
  `PP_OVERDRIVE_MASK` (0x4000). There is no need to add `amdgpu.ppfeaturemask` to GRUB.
- ⚠️ **The card numbering is inverted.** `rocm-smi` GPU0 (RX 6800, `0000:04:00.0`)
  = `card1`, and GPU1 (RX 6800 XT, `0000:07:00.0`) = `card0`. Check through
  `rocm-smi --showbus` and `readlink /sys/class/drm/cardN/device`.
- OD is written only in `manual` mode but **stays in effect after returning to `auto`**,
  and `auto` is needed so that the card holds the clock under load by itself.
- `-50 mV` instead of `-30 mV` gave nothing: 399.2 versus 399.4 `pp` and 293 versus
  295 W. Deeper was not tried.
- Idle: GPU0 31 W (drives the monitor), GPU1 6 W.

---

## 4. State of the hardware (measured 2026-08-17)

### Graphics cards

| Bus | Card | CU | Limit | VRAM | numa | Role |
|---|---|---|---|---|---|---|
| 04:00.0 | **RX 6800** (rev c3) | 60 | 203 W | 15 GiB | 0 | primary, render, monitor (DP-2) |
| 07:00.0 | **RX 6800 XT** NITRO+ (rev c1) | 72 | 289 W | 15 GiB | 0 | free for compute |

Both are `gfx1030`, driver `amdgpu`, SMU initializes without errors,
ReBAR 16 GB, visible VRAM 15 GiB, Gen4 x16 to the switch.

**How to identify a card correctly.** Neither `lspci` nor the subsystem ID is
reliable here: the subsystem ID at 04:00.0 shows "Radeon RX 6900 XT": the string in the VBIOS
was reflashed, a usual thing on used cards. An unambiguous sign is **the number of
Compute Units** (RX 6800 = 60, 6800 XT = 72, 6900 XT = 80):
```bash
rocminfo | grep -E "Marketing Name|Compute Unit:"
cat /sys/bus/pci/devices/0000:04:00.0/hwmon/hwmon*/power1_cap   # 203 W vs 289 W
```
The monitor is on the weaker card (RX 6800), which is right: the stronger one stays
entirely free for inference.

### PCIe

Both cards are behind switches, on **different** root ports:

```
00:02.0 -> 02:00.0 -> 03:00.0 -> 04:00.0
00:03.0 -> 05:00.0 -> 06:00.0 -> 07:00.0
```

| Segment | Speed |
|---|---|
| GPU ⟷ switch | 16 GT/s x16 (Gen4) |
| switch ⟷ CPU | 8 GT/s x16 (Gen3, Haswell-EP ceiling) ≈ 15.75 GB/s |

The cards do not share the uplink: each has the full Gen3 x16 bandwidth.
Do not confuse: `current_link_speed` in sysfs shows the card's **local** link
(Gen4 to the switch), not the end-to-end bandwidth to memory.

### Memory

8× 16 GB "atermiter", evenly laid out: C1/C2/D1/D2 on CPU1, G1/G2/H1/H2 on CPU2
(2 modules per channel, dual-rank).

| | |
|---|---|
| SPD of the modules | 3200 MT/s |
| Running at | **2133 MT/s** |

**2133 is the platform ceiling, not a BIOS shortfall.** The Haswell-EP memory controller
(E5-2699v3) officially supports at most DDR4-2133; XMP does not work on this
platform. The 3200 frequency from SPD is unattainable here in principle.

The real bottleneck is not the frequency but **2 channels per processor**:
```
2 channels × 2133 MT/s × 8 B = 34.1 GB/s per socket
                             68.3 GB/s in total (only with NUMA-aware placement)
```
An ordinary E5 v3 board would give 4 channels = 68 GB/s per socket.
Raising to 2400 (if the BIOS has such a strap) would give ~12 %: against the background of a twice
cut number of channels this is not worth the risk of instability at 2DPC.

### CPU

`intel_cpufreq` + governor `schedutil`, frequencies 1.2-3.4 GHz, scaling works.

---

## 5. Useful commands

```bash
sensors                                   # clean output after the filter
systemctl status fanctl                   # fan control state
journalctl -u fanctl -f                   # log in real time
sudo fan-identify                         # finding the noisy fan
xrandr --listproviders                    # who renders, who outputs
rocm-smi --showproductname --showbus      # card identification
numactl --hardware                        # NUMA check after BIOS
```
