# MetalSlice v2.0: Technical Monograph & Empirical Systems Analysis

**Author:** Fortune N. Onwe  
**Pre-Registered Protocol:** [HYPOTHESIS.md](HYPOTHESIS.md) | **Formal Claims & Retractions:** [DISCOVERY_CLAIM.md](DISCOVERY_CLAIM.md)

---

## 0. Experimental Testbed & Software Stack

| Component | Exact Measured Specification |
| --- | --- |
| **Host System** | Apple MacBook Pro (`Mac17,8`), Apple M5 Pro (`applegpu_g17s`) |
| **Compute Cores** | `18` CPU cores (`6` Super + `12` Performance), `20` GPU cores (`MTLGPUFamilyApple10`, `MTLGPUFamilyMetal4`) |
| **Unified Memory** | `48 GB` (`51,539,607,552` bytes) unified LPDDR5X (`307.2 GB/s` nominal bus ceiling) |
| **OS & Toolchain** | `macOS 27.2.1 (26B131)`, `MacOSX27.2.sdk` (Apple CommandLineTools) |
| **SOTA Baselines** | `MLX 0.32.5` (`mxfp4`, `nvfp4`, `affine`, `fp16`), `ggml 1.2.0` / `llama.cpp 1.1.1` (`libggml-metal.so`) |
| **Telemetry & Clocks** | `macmon 0.10.0`, PMGR `voltage-states14` (`13` active GPU OPPs: `338–1,620 MHz`, `610–1,050 mV`, `14.20x` $V^2 f$) |
| **Ground-Truth Verification** | `bin/bench_runner --mode verify` (CPU FP64 reference), `bin/metal4_tensor_probe --mode verify` (`MaxErr = 0.0`) |

---

## 1. Calibrated M5 Pro Memory Hierarchy (`src/stream_slc_probe.mm`)

Accurate DRAM-bound inference modeling requires isolating L2 cache, on-die GPU System-Level Cache (SLC), and off-package LPDDR5X DRAM without translation lookaside buffer (TLB) or row-buffer pathologies.

### 1.1 The Grid-Strided TLB Trap vs. Coalesced Chunk-per-TG Traversal
Early grid-strided Metal `STREAM` loops jumped by full grid strides (`+64 MB` per threadgroup pass), inducing row-buffer misses and TLB thrashing that collapsed measured L2/SLC bandwidth down toward DRAM speeds (`~230–241 GB/s`). Refactoring `src/stream_kernels.metal` (`stream_read_f4`, `stream_copy_f4`) so each threadgroup walks a contiguous slice in coalesced `float4` bursts cleanly resolved every cache tier across `0.25 MB–128 MB` (`results/stream_slc_curve.csv`):

| Working Set | Tier | STREAM Read (`GB/s`) | STREAM Copy (`GB/s`) | Notes |
| --- | --- | --- | --- | --- |
| `4 MB` | **GPU L2 Cache** | **956.3** (`4.39 us`) | **1,063.1** (`3.95 us`) | Peak on-core L2 bandwidth |
| `8 MB` | **System-Level Cache (SLC)** | **489.3** (`17.15 us`) | **482.9** (`17.37 us`) | SLC entry plateau |
| `20 MB` | **SLC Upper Edge** | **516.1** (`40.63 us`) | **505.7** (`41.47 us`) | Maximum SLC-resident working set |
| `22 MB` | **Transition** | **492.2** (`46.86 us`) | **454.1** (`50.80 us`) | Early capacity spill |
| `24 MB` | **SLC Eviction Cliff** | **430.1** (`58.51 us`) | **419.1** (`60.04 us`) | Sharp bandwidth collapse (`-16.7%` vs 20 MB) |
| `28 MB` | **Eviction Tail** | **345.8** (`84.89 us`) | **336.1** (`87.36 us`) | DRAM-dominated spilling |
| `32 MB` | **Post-Cliff** | **316.7** (`105.96 us`) | **296.3** (`113.23 us`) | Convergence toward DRAM ceiling |
| `96 MB` | **Cold LPDDR5X DRAM** | **281.9** (`357.14 us`) | **268.0** (`375.60 us`) | `91.7%` of `307.2 GB/s` theoretical bus |
| `128 MB` | **Cold LPDDR5X Floor** | **267.9** (`501.08 us`) | **269.0** (`498.96 us`) | Reference DRAM baseline (`87.2%` bus) |

![Apple M5 Pro Memory Hierarchy Calibration](results/m5_memory_hierarchy_stream.svg)

---

## 2. Four-Stack Cold-DRAM Roofline: Metal 4.1 Multi-Plane `MTLTensor` (`NAX`) vs. `MLX 0.32.5` vs. `ggml-metal 1.2.0`

We evaluate four distinct Metal compute stacks across decode-to-prefill batch sizes $M \in \{1, 2, 4, 8, 16, 32, 64, 128, 256\}$ on `4608x4608` (`ring_size = 32`, weight pool `>= 344 MB`) and `8192x8192` (`ring_size = 16`, weight pool `>= 544 MB`), forcing Cold-DRAM residency well beyond the `24 MB` SLC cliff:

1. **Native Metal 4.1 Multi-Plane `MTLTensor` (`src/metal4_kernels.metal`, `src/metal4_tensor_probe.mm`)**: Uses `MTLLanguageVersion4_1`, `MTL4CommandQueue`, `MTLTensorAuxiliaryPlaneDescriptor` (`MetalFloat4E2M1` + `MetalFloat8UE8M0` for `MXFP4`, `Int4` + `MetalFloat8UE8M0` for `INT4+UE8M0`, plus `FP16`), and `mpp::tensor_ops::matmul2d` (`execution_simdgroups<4>`, `staticTGMem = 0` bytes). All three paths pass ground-truth verification with **`MaxErr = 0.0, RMSE = 0.0`** (`results/metal4_sdk_audit.log`).
2. **`MLX 0.32.5` (`src/sota_mlx_bench.py`)**: Production Apple Silicon ML framework (`qmv` / `qmv_nax` / `steel/gemm/nax.h`) tested across `fp16`, `affine_G64`, `affine_G128`, `mxfp4_G32`, and `nvfp4_G16`.
3. **`ggml-metal 1.2.0` (`src/ggml_metal_bench.cpp`)**: `llama.cpp` GPU backend (`MTLGPUFamilyApple10` / `Metal4`) tested across `f16`, `q4_0`, `q4_K`, and `mxfp4`, both with default Metal 4 tensor ops enabled (`tensor_on`) and disabled (`GGML_METAL_TENSOR_DISABLE=1`, `tensor_off`).
4. **MetalSlice Coalesced SIMD (`src/kernels.metal`, `src/bench_runner.mm`)**: Baseline hand-tuned SIMDgroup kernels (`gemm_int4_affine_m_G128`, `gemm_fp16_m`) capped at scalar/SIMD ALU throughput (`~1.75 TFLOPS` for 4-bit).

### 2.1 Quantitative Crossover (`4608 x 4608` Cold DRAM, `results/metal4_tensor_msweep.csv`, `sota_mlx_msweep.csv`, `sota_ggml_msweep.csv`)

| $M$ | M4.1 `MXFP4` | M4.1 `INT4+UE8M0` | MLX `MXFP4-G32` | MLX `Aff-INT4-G128` | `ggml` `MXFP4` (`on`) | `ggml` `Q4_0` (`on`) | `ggml` `MXFP4` (`off`) | M4.1 `FP16` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1** | `50.82 us` (`222.3 GB/s`) | `50.42 us` (`224.1 GB/s`) | `46.93 us` (`240.8 GB/s`) | `48.04 us` (`235.2 GB/s`) | **`42.71 us`** (`265.0 GB/s`) | `45.19 us` (`265.1 GB/s`) | `43.13 us` (`262.4 GB/s`) | `197.19 us` (`0.22 TF`) |
| **2** | `50.92 us` (`1.67 TF`) | `52.13 us` (`1.63 TF`) | **`47.12 us`** (`1.80 TF`) | `47.96 us` (`1.77 TF`) | `51.98 us` (`1.63 TF`) | `62.51 us` (`1.36 TF`) | `52.58 us` (`1.62 TF`) | `197.09 us` (`0.43 TF`) |
| **4** | `51.50 us` (`3.30 TF`) | `50.92 us` (`3.34 TF`) | `55.16 us` (`3.08 TF`) | **`50.21 us`** (`3.38 TF`) | `70.83 us` (`2.40 TF`) | `54.49 us` (`3.12 TF`) | `70.79 us` (`2.40 TF`) | `195.26 us` (`0.87 TF`) |
| **8** | `54.43 us` (`6.24 TF`) | **`54.16 us`** (`6.27 TF`) | `64.22 us` (`5.29 TF`) | `57.30 us` (`5.93 TF`) | `60.40 us` (`5.63 TF`) | `60.62 us` (`5.60 TF`) | `60.06 us` (`5.66 TF`) | `199.20 us` (`1.71 TF`) |
| **16** | `56.76 us` (`11.97 TF`) | **`56.47 us`** (`12.03 TF`) | `64.69 us` (`10.50 TF`) | `59.76 us` (`11.37 TF`) | `124.77 us` (`5.45 TF`) | `119.07 us` (`5.71 TF`) | `125.58 us` (`5.41 TF`) | `196.37 us` (`3.46 TF`) |
| **32** | `91.58 us` (`14.84 TF`) | **`87.33 us`** (`15.56 TF`) | `118.42 us` (`11.48 TF`) | `115.80 us` (`11.74 TF`) | `202.03 us` (`6.73 TF`) | `197.17 us` (`6.89 TF`) | `194.29 us` (`6.99 TF`) | `217.12 us` (`6.26 TF`) |
| **64** | `127.27 us` (`21.36 TF`) | **`124.00 us`** (`21.92 TF`) | `173.17 us` (`15.69 TF`) | `158.51 us` (`17.15 TF`) | `211.13 us` (`12.87 TF`) | `207.18 us` (`13.12 TF`) | `384.15 us` (`7.08 TF`) | `208.70 us` (`13.02 TF`) |
| **128** | `234.01 us` (`23.23 TF`) | `229.03 us` (`23.73 TF`) | `207.19 us` (`26.24 TF`) | **`198.08 us`** (`27.44 TF`) | `233.07 us` (`23.32 TF`) | `227.06 us` (`23.94 TF`) | `759.02 us` (`7.16 TF`) | `248.01 us` (`21.92 TF`) |
| **256** | `460.53 us` (`23.61 TF`) | `450.44 us` (`24.14 TF`) | `382.01 us` (`28.46 TF`) | **`367.89 us`** (`29.55 TF`) | `460.66 us` (`23.60 TF`) | `441.87 us` (`24.60 TF`) | `1512.36 us` (`7.19 TF`) | **`367.41 us`** (`29.59 TF`) |

![Four-Stack Cold-DRAM Roofline Across Batch Size M](results/cross_stack_m_roofline.svg)

### 2.2 Three Systems Conclusions From the Cross-Stack Sweep
1. **Why Direct Metal 4.1 Multi-Plane `MTLTensor` Dominates `M = 8..64` (`H-M41`):** Hardware-tiled `MTLTensor` reads a native block-32 scale plane (`UE8M0`) paired with packed `E2M1` / `INT4` data directly inside Apple's Neural Accelerator matrix pipeline (`matmul2d`), keeping 4-bit execution nearly flat in latency from `M=1` (`50.4 us`) through `M=16` (`56.5 us`, `12.03 TFLOPS`) and scaling cleanly to `21.92 TFLOPS` at `M=64`—beating `MLX mxfp4` by **+14.0% to +39.7%** across `M=16..64`.
2. **Why `ggml-metal 1.2.0` Leaves a `2.20x–2.37x` Gap at `M = 16..32` (`H-SOTA-GAP`):** `ggml-metal` clearly supports Apple10/Metal 4 tensor ops (`GGML_METAL_TENSOR_DISABLE=1` proves a **3.02x–3.39x** NAX win at `M=256`: `23.60–24.60 TF` vs. `7.19–7.26 TF` legacy SIMD ceiling). However, `ggml`'s kernel selector keeps `M=16` and `M=32` on `kernel_mul_mv_mma_*_nt4_rt2` before transitioning to `mul_mm_tensor` at `M>=64`. Consequently, on `8192x8192`, `M4.1` (`16.13 TF` at `M=32`) beats `ggml` (`6.55–6.90 TF`) by **2.34x–2.46x**. Lowering the `mul_mv_mma -> mul_mm_tensor` threshold down to `M >= 16` in `ggml-metal` is an immediate actionable optimization target.
3. **Decode vs. Prefill Trade-Offs (`M=1` vs. `M=256`):** At `M=1`, `ggml` (`42.71 us`, `265 GB/s`) and `MLX` (`46.93 us` / `128.22 us` on `8192x8192`) avoid `16x64` NAX tile waste, whereas at `M=128..256` `MLX`'s `steel/gemm/nax.h` reaches `28.5–31.6 TFLOPS` on 4-bit while `Metal 4.1 FP16` leads all stacks in half precision (`29.59 TFLOPS` on `4608x4608`, `27.40 TFLOPS` on `8192x8192`).

---

## 3. Conservation-Gated Power Audit & CLPC DVFS Characterization (`src/power_audit.py`)

We audited `macmon 0.10.0` across 28 configurations (`N = 3` randomized trials × `3.5s` sustained async bursts on `4608x4608` Cold DRAM, with `2.0s` pre-idle and `1.5s` post-idle windows, `results/power_audit_stats.json`, `results/power_audit_reconciled.csv`).

### 3.1 Physical Conservation & Stability Gate Results (`HYPOTHESIS.md` §3)
1. **Verified Sensor Decomposition Bug in v1 (`all_power_excludes_ram_confirmed = true`):** Across all 84 trials, `max(|all_power - (cpu_power + gpu_power + ane_power)|) == 1e-6 W`. `macmon`'s `all_power` strictly omits DRAM power. Meanwhile, `ram_power` reported `0.0 W` on all active M5 Pro trials (plus an idle counter-wrap outlier of `3,151.18 W` / `1,050.39 W` in `MS-SIMD INT4-Sym` idle reads).
2. **Host Stability Gate Violation (`idle_all_sigma_w = 6.8675 W`, `idle_sys_sigma_w = 11.2602 W`):** Beginning around Trial 1 (`order_idx = 9`), concurrent background macOS host activity raised baseline `idle_all_w` from `0.72–1.89 W` up to `12.6–25.2 W` (reaching `38.64 W` peak) and `idle_sys_w` up to `53–85 W`. That contaminated `idle_avg` subtraction (`delta_gpu = max(0, act_gpu - idle_gpu)` collapsed to `0.0 W` on low-power `STREAM` and `FP16 M=1` runs).
3. **Hard-Kill Enforcement:** Per `HYPOTHESIS.md` §3 Gate 3, we **withhold** DRAM-inclusive / idle-subtracted total-system `J / 1k GEMV` claims and formally retract v1's "FP16 beats INT4 on total energy" claim.

### 3.2 Tightly Repeatable Active GPU Die Power (`act_gpu_w`) & CLPC P-State Scaling
In stark contrast to host/system background noise, the dedicated **GPU die power rail (`act_gpu_w`)** and **GPU clock frequency (`gpu_freq_mhz`)** measured during `3.5s` saturated GPU bursts remained tightly repeatable (`std < 0.7 W` across active INT4 and Metal 4.1 configurations), exposing a **12.2x** dynamic GPU die power swing across M5 Pro's 13 PMGR OPPs (`338–1,620 MHz`, `610–1,050 mV`):

| Workload (`4608x4608` Cold DRAM, `M`) | Throughput (`tok/s`) | Active GPU Power (`W`) | GPU Clock (`MHz`) | Est. OPP (`mV`) | Active GPU Energy (`J / 1k tok`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `MLX FP16 M=1` | `5,288` | **`4.50 ± 0.46 W`** | `1,186` | `811` | `0.851 J` |
| `STREAM-Read-128MB` | `186.0 GB/s` | `4.93 ± 1.07 W` | `1,102` | `789` | `3.558 J / 1k ops` |
| `MS-SIMD FP16 M=1` | `4,352` | `7.70 ± 0.58 W` | `1,437` | `919` | `1.769 J` |
| `M4.1-NAX FP16 M=1` | `4,575` | `9.69 ± 0.69 W` | `1,588` | `1,020` | `2.119 J` |
| `MS-SIMD INT8-G64 M=1` | `6,721` | `16.60 ± 0.44 W` | `1,612` | `1,043` | `2.470 J` |
| `MLX MXFP4-G32 M=1` | `18,106` | **`20.54 ± 0.29 W`** | `1,617` | `1,047` | `1.134 J` |
| `MS-SIMD INT4-Sym-G128 M=1` | `10,660` | `21.05 ± 0.32 W` | `1,618` | `1,048` | `1.974 J` |
| `MS-SIMD INT4-Aff-G128 M=1` | `10,887` | `24.60 ± 0.65 W` | `1,619` | `1,049` | `2.259 J` |
| `M4.1-NAX INT4+UE8M0 M=1` | `16,258` | `43.23 ± 0.20 W` | `1,619` | `1,049` | `2.659 J` |
| `M4.1-NAX MXFP4 M=1` | `15,991` | **`44.14 ± 0.17 W`** | `1,619` | `1,049` | **`2.761 J`** |
| `MLX MXFP4-G32 M=16` | `219,144` | `34.04 ± 0.56 W` | `1,619` | `1,049` | `0.155 J` |
| `M4.1-NAX MXFP4 M=16` | `251,444` | `44.54 ± 0.93 W` | `1,620` | `1,050` | `0.177 J` |
| `M4.1-NAX INT4+UE8M0 M=64` | `458,279` | `54.34 ± 0.65 W` | `1,619` | `1,049` | **`0.119 J`** |
| `M4.1-NAX MXFP4 M=64` | `449,178` | **`55.08 ± 0.51 W`** | `1,619` | `1,049` | `0.123 J` |
| `M4.1-NAX FP16 M=64` | `266,887` | `21.38 ± 0.62 W` | `1,602` | `1,033` | **`0.080 J`** |

![M5 Pro Gross Active GPU Power Escalation and Token Energy Amortization](results/dvfs_active_gpu_power.svg)

Two concrete findings emerge cleanly from `act_gpu_w`:
1. **The `M=1` Metal 4.1 Power Tax:** Dispatching 16×64 NAX tiles (`M4.1 MXFP4 M=1`) consumes **44.14 ± 0.17 W** on the GPU die (`1,619 MHz`), **2.15x higher** than `MLX MXFP4 M=1` (`20.54 ± 0.29 W`) at lower token throughput (`15,991` vs. `18,106 tok/s`). Using NAX matmul tiles for `M=1` decode wastes ~24 W on padded zero lanes.
2. **Batch Amortization:** Increasing batch size `M=1 -> M=64` raises GPU die power only `1.25x` (`44.14 W -> 55.08 W`) while multiplying token throughput by `28.1x`, collapsing active GPU energy by **22.5x** (`2.761 -> 0.123 J / 1k tok`).

---

## 4. Historical Foundation: Eliminating Legacy SIMD Starvation (`results/ablation_group_granularity.csv`)

Earlier Apple Silicon Metal GEMV implementations assigned 1 thread per quantization group (`gemv_int4_group_strided`). For `K = 4608`, `num_groups = 4608 / G` drops below a 128-thread threadgroup once $G \ge 48$ (`36` active threads at $G=128$, `18` at $G=256$—up to **86% SIMD lane starvation**), creating a false throughput cliff at $G \ge 128$ (`857 GFLOPS` -> `759 GFLOPS` in Cold DRAM). Refactoring into 128-byte coalesced SIMDgroup loads (`C1Tpl` / `C4Tpl`, `32 lanes × 8 nibbles = 1 cache line`) exposes two clean regimes (`results/ablation_warm_slc_repeats_summary.md`):
- **Warm SLC (`10.8 MB`):** `1-row C1Tpl` favors power-of-two `G` (`1,463.1` vs. `1,412.7 GFLOPS`, `+3.57%`, $N=20$, $p < 0.001$) due to `lsr` vs. `umulhi` index arithmetic; `4-row C4Tpl` hides that ALU difference (`-0.55%`, peaking at `1,533–1,550 GFLOPS`).
- **Cold DRAM (`344 MB`):** LPDDR5X latency absorbs integer division completely, leaving a flat memory plateau across $G \in [64, 256]$ (`987–1,015 GFLOPS` at `4608x4608`, `1,026–1,050 GFLOPS` at `8192x8192`).

![MetalSlice Historical SIMD Starvation Ablation](results/metalslice_4arch_legacy_ablation.svg)

---

## 5. Hardware Witness & Threats to Validity (`results/hardware_witness_audit.md`)

- **Pipeline Witness Audit:** All `23` compiled pipelines across `src/kernels.metal` and `src/metal4_kernels.metal` report `staticThreadgroupMemoryLength = 0` bytes (`MTLGPUFamilyApple10 = YES`, `MTLGPUFamilyMetal4 = YES`, `MTLTimestamp` counter set present).
- **Host vs. GPU Async Gap Resolution:** Upgrading `bench_runner.mm` sustained bursts to 3-deep `dispatch_semaphore_t` async command buffers reduced host dispatch dead-time to `0.14%` (`223.06 GB/s` sustained vs. `223.39 GB/s` GPU timestamp).
- **Primary Remaining Instrumentation Limit:** Because `macmon 0.10.0` exposes `ram_power = 0.0 W` on M5 Pro and host background tasks drifted mid-sweep, end-to-end wall-plug / DRAM energy accounting for `M=1` vs. `FP16` remains open and requires external USB-C PD telemetry.
