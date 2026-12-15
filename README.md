# MetalSlice v2.0: Empirical Systems Characterization of Apple M5 Pro Memory Hierarchy, Metal 4.1 Multi-Plane `MTLTensor` (NAX), and Conservation-Gated GPU Telemetry

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Metal 4.1](https://img.shields.io/badge/Metal-4.1%20MTLTensor-0072B2.svg)](analysis.md)
[![Interactive Report](https://img.shields.io/badge/Interactive-GitHub%20Pages-009E73.svg)](https://fortonwe.github.io/MetalSlice/)

**MetalSlice v2.0** is an empirical GPU systems study and reproducible hardware probe suite for **Apple Silicon M5 Pro**, comparing hand-tuned **Metal SIMDgroup kernels**, **WWDC26 Metal 4.1 Multi-Plane `MTLTensor` (`mpp::tensor_ops::matmul2d` Neural Accelerators)**, **`MLX 0.32.5`**, and **`ggml-metal 1.2.0` (`llama.cpp`)** under calibrated Cold-DRAM residency and conservation-gated power auditing ([HYPOTHESIS.md](HYPOTHESIS.md)).

---

## Testbed Specification

| Subsystem | Measured Hardware & Software Environment |
| --- | --- |
| **System / Silicon** | Apple MacBook Pro (`Mac17,8`), Apple M5 Pro (`18` CPU cores: `6S + 12P`, `20` GPU cores `applegpu_g17s`) |
| **Memory** | `48 GB` (`51,539,607,552 B`) Unified LPDDR5X (`307.2 GB/s` theoretical bus ceiling) |
| **OS / Metal SDK** | `macOS 27.2.1 (26B131)`, `MacOSX27.2.sdk` (`MTLGPUFamilyApple10 = YES`, `MTLGPUFamilyMetal4 = YES`) |
| **SOTA Baselines** | `MLX 0.32.5` (`mxfp4`, `nvfp4`, `affine`, `fp16`) & `ggml 1.2.0` / `llama.cpp 1.1.1` (`libggml-metal.so`) |
| **Telemetry / Clocks** | `macmon 0.10.0`, PMGR `voltage-states14` (`13` active GPU OPPs: `338–1,620 MHz`, `610–1,050 mV`, `14.20x` $V^2 f$) |

---

## Executive Summary of Verified Findings

### 1. Calibrated M5 Pro Cache & DRAM Boundaries (`src/stream_slc_probe.mm`)
Switching from grid-strided `STREAM` (which suffers TLB/row-buffer thrashing) to chunk-per-TG contiguous `float4` bursts (`results/stream_slc_curve.csv`) isolates all three memory tiers cleanly:
- **L2 Cache (`4 MB`):** **956.3 GB/s** Read (`4.39 us`), **1,063.1 GB/s** Copy (`3.95 us`).
- **System-Level Cache (`8–20 MB`):** **489.3–516.1 GB/s** Read plateau (`516.1 GB/s` at `20 MB`).
- **Eviction Cliff (`20 -> 32 MB`):** Sharp collapse at **`24 MB`** (`430.1 GB/s` -> `316.7 GB/s` at `32 MB`).
- **Cold LPDDR5X (`96–128 MB`):** **281.9 GB/s** (`96 MB`) / **267.9 GB/s** (`128 MB`) Read, **269.0 GB/s** Copy (`87.2%–91.7%` of `307.2 GB/s`).

![Apple M5 Pro Memory Hierarchy Calibration](results/m5_memory_hierarchy_stream.svg)

---

### 2. Three-Regime Crossover: Metal 4.1 Multi-Plane `MTLTensor` vs. `MLX` vs. `ggml-metal`
Direct Metal 4.1 `MTLTensorAuxiliaryPlaneDescriptor` (`MetalFloat4E2M1`/`INT4` + `MetalFloat8UE8M0`, `mpp::tensor_ops::matmul2d`, `staticTGMem = 0 B`) executes exact (`MaxErr = 0.0, RMSE = 0.0`) and reveals three sharp performance regimes across Cold-DRAM batch size $M \in [1, 256]$ (`4608x4608` & `8192x8192`):

| Regime | Best Stack (`4608x4608` 4-Bit) | Verified Empirical Numbers |
| --- | --- | --- |
| **$M=1\text{–}2$ (Single-Token Decode)** | `ggml` & `MLX` beat direct `M4.1` | `ggml mxfp4`: **`42.71 us` (`265.0 GB/s`)**; `MLX mxfp4`: `46.93 us` (`240.8 GB/s`); `M4.1 mxfp4`: `50.82 us` (`222.3 GB/s`, draws `2.15x` GPU power at `44.1 W`) |
| **$M=8\text{–}64$ (Batched Decode — `M4.1` Win Zone)** | **`Metal 4.1 Multi-Plane MTLTensor`** | At **`M=16`**: `M4.1 int4_ue8m0` **`12.03 TF` (`56.47 us`)** vs. `MLX mxfp4` `10.50 TF` (`+14.6%`) vs. `ggml mxfp4` `5.45 TF` (**`2.21x`**). At **`M=64`**: `M4.1` **`21.36–21.92 TF`** vs. `MLX mxfp4` `15.69 TF` (**`+36.1%–39.7%`**) vs. `ggml mxfp4` `12.87 TF` (**`+65.9%–70.3%`**). |
| **$M=128\text{–}256$ (Compute Prefill)** | `MLX` (`4-bit`) / `M4.1` (`FP16`) | 4-bit `M=256`: `MLX aff_G64` **`29.64 TF`** (`31.63 TF` on `8192`) > `ggml q4_0` `24.60 TF` ≈ `M4.1` `23.61–24.14 TF`. `FP16 M=256`: **`M4.1` `29.59 TF`** leads `MLX` (`24.79 TF`) & `ggml` (`23.00 TF`). |
| **`ggml-metal` NAX Ablation (`tensor_on` vs `GGML_METAL_TENSOR_DISABLE=1`)** | Hardware `Tensor` Dispatch | Disabling `MTLTensor` in `ggml 1.2.0` crashes `M=256` throughput **`3.02x–3.39x`** (`24.60 -> 7.26 TF` `q4_0`, `23.60 -> 7.19 TF` `mxfp4`), proving `ggml`'s `M=16..32` `mul_mv_mma` threshold leaves a **`2.2x–2.4x` optimization gap**. |

![Four-Stack Cold-DRAM Roofline](results/cross_stack_m_roofline.svg)

---

### 3. Active GPU Die Power Escalation (`act_gpu_w`) & Conservation Gate Enforcement
Using `macmon 0.10.0` (`N=3` randomized trials × `3.5s` sustained bursts, `results/power_audit_reconciled.csv`, `results/power_audit_stats.json`):
- **Metrology Gate Enforcement (`HYPOTHESIS.md` §3):** `macmon`'s `all_power` (`max_abs_diff = 1e-6 W`) strictly excludes DRAM (`ram_power = 0.0 W` on active M5 Pro), and host background load violated the `<1.0 W` idle drift gate (`idle_all_sigma = 6.87 W`). Consequently, **DRAM-inclusive `PSTR` total energy claims are withheld**, and the prior v1 energy parity claim is formally retracted ([DISCOVERY_CLAIM.md](DISCOVERY_CLAIM.md)).
- **Tight Active GPU Die Rail (`act_gpu_w`, `std < 0.7 W`):** Dedicated GPU die power escalates **12.2x** across CLPC OPPs (`1,102 -> 1,620 MHz`): `MLX FP16 M=1` draws **`4.50 ± 0.46 W`** (`1,186 MHz`), `MLX MXFP4 M=1` draws **`20.54 ± 0.29 W`** (`1,617 MHz`), `M4.1 MXFP4 M=1` incurs a **`2.15x` tile-padding power tax (`44.14 ± 0.17 W`)**, and `M4.1 MXFP4 M=64` reaches **`55.08 ± 0.51 W`** while amortizing active GPU energy by **`22.5x`** (`2.761 -> 0.123 J / 1k tok`).

![M5 Pro Gross Active GPU Power Escalation](results/dvfs_active_gpu_power.svg)

---

### 4. Historical Foundation: SIMD Starvation Elimination (`results/ablation_group_granularity.csv`)
In legacy 1-thread-per-group Metal kernels, `K/G < 128` caused up to **86% SIMD lane starvation** at $G=256$ (`759 GFLOPS`). Refactoring into 128-byte coalesced SIMDgroup kernels (`C1Tpl` / `C4Tpl`) restores 100% occupancy (`987–1,015 GFLOPS` flat plateau across $G \in [64, 256]$ in Cold DRAM, `1,533–1,550 GFLOPS` in Warm SLC). See [analysis.md](analysis.md#4-historical-foundation-eliminating-legacy-simd-starvation-resultsablation_group_granularitycsv) and `results/metalslice_4arch_legacy_ablation.svg`.

---

## One-Command Verification & Reproducibility

```bash
git clone https://github.com/FortOnwe/MetalSlice.git
cd MetalSlice

# 1. Build all Metal 3 & Metal 4.1 binaries and run ground-truth CPU FP64 + MTLTensor verification
make clean && make all && make verify

# 2. Run hardware witness audit, coalesced STREAM calibration, Metal 4.1 sweep, and MetalSlice M-sweep
make probe

# 3. Regenerate & XML-validate all four publication SVGs from results/*.csv
make plots
```

*Optional SOTA baselines:* `src/sota_mlx_bench.py` (`mlx >= 0.32.5`) and `make ggml` (`ggml >= 1.2.0` via Homebrew `llama.cpp`). Deep derivations and full tables live in [analysis.md](analysis.md); trial history lives in [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md).

## Citation

See [CITATION.cff](CITATION.cff).
