# MetalSlice: Formal Discovery Claims & Retractions (v2.0)

**Author:** Fortune N. Onwe  
**Repository:** [https://github.com/FortOnwe/MetalSlice](https://github.com/FortOnwe/MetalSlice)  
**Pre-Registered Gate Spec:** [HYPOTHESIS.md](HYPOTHESIS.md)

---

## Verified Empirical Findings (M5 Pro / Metal 4.1)

1. **Calibrated M5 Pro Memory Hierarchy (`src/stream_slc_probe.mm`, `results/stream_slc_curve.csv`)**
   - Chunk-per-threadgroup coalesced `float4` traversal cleanly separates all three cache/memory tiers across `0.25–128 MB`: **L2** peaks at **956.3 GB/s** Read and **1,063.1 GB/s** Copy (`4 MB`); **System-Level Cache (SLC)** forms a **489.3–516.1 GB/s** Read plateau (`8–20 MB`); eviction drops sharply at **24 MB** (`430.1 GB/s`) to **316.7 GB/s** (`32 MB`); and **Cold LPDDR5X DRAM** floors at **267.9–281.9 GB/s** Read (`96–128 MB`, 87.2%–91.7% of the `307.2 GB/s` bus ceiling).
   - Naive grid-strided `STREAM` (`+64 MB` jumps per iteration) suffers TLB/row-buffer thrashing that artificially caps SLC/L2 measurements.

2. **Three-Regime Crossover: Native Metal 4.1 Multi-Plane `MTLTensor` (`NAX`) vs. `MLX 0.32.5` vs. `ggml-metal 1.2.0`**
   - Native Metal 4.1 Multi-Plane `MTLTensor` (`MTL4CommandQueue`, `MTLTensorAuxiliaryPlaneDescriptor` for `MetalFloat4E2M1` / `INT4` + `MetalFloat8UE8M0`, `mpp::tensor_ops::matmul2d`) executes numerically exact (`MaxErr = 0.0, RMSE = 0.0`, `staticTGMem = 0` bytes) with a crisp three-regime split across batch size $M \in [1, 256]$ (`4608x4608` Cold DRAM):
     - **$M=1\text{–}2$ (Single-Token Decode):** `ggml mxfp4` (`42.71 us`, `265.0 GB/s`) and `MLX mxfp4` (`46.93 us`, `240.8 GB/s`) outperform direct Metal 4.1 Multi-Plane `MTLTensor` (`50.42–50.82 us`, `222–224 GB/s`) while Metal 4.1 draws **2.15x higher active GPU die power** (`44.14 W` vs `20.54 W`) due to `16x64` NAX tile padding at `M=1`.
     - **$M=8\text{–}64$ (Speculative / Batched Decode — Primary Hardware Win):** Metal 4.1 Multi-Plane `MTLTensor` outperforms BOTH `MLX` and `ggml-metal`: at `M=16`, **11.97–12.03 TFLOPS** (`56.47–56.76 us`) beats `MLX mxfp4` (**10.50 TF**, `+14.0%`) and `ggml mxfp4` (**5.45 TF**, **`2.20x`**); at `M=64`, **21.36–21.92 TFLOPS** (`124.0–127.3 us`) beats `MLX mxfp4` (**15.69 TF**, **`+36.1%–39.7%`**) and `ggml mxfp4` (**12.87 TF**, **`+65.9%–70.3%`**).
     - **$M=128\text{–}256$ (Compute Prefill):** `MLX` `steel/gemm/nax.h` leads 4-bit (**28.46–29.64 TF** on `4608x4608`, **30.01–31.63 TF** on `8192x8192`) while Metal 4.1 Multi-Plane (`23.61–24.31 TF`) ties `ggml tensor_on` (`23.32–24.78 TF`) and `M4.1 FP16` leads all stacks at **29.59 TFLOPS** (`4608x4608`).

3. **`ggml-metal 1.2.0` Dispatch Headroom (`H-SOTA-GAP`) & `3.3x` NAX Verification**
   - Running `ggml-metal 1.2.0` (`tensor_on` vs. `GGML_METAL_TENSOR_DISABLE=1`) proves Apple10/Metal 4 tensor ops unlock **3.02x–3.39x** prefill throughput (`23.00–24.78 TF` vs. `7.02–7.61 TF` legacy SIMD ceiling at `M=256`). However, `ggml`'s dispatch heuristic remains on `mul_mv_mma` through `M=32`, leaving a **`2.20x–2.37x` optimization gap** vs. Metal 4.1 Multi-Plane `MTLTensor` across `M=16..32`.

4. **CLPC DVFS Power Escalation & Conservation-Gated Metrology (`src/power_audit.py`)**
   - Verified 13 GPU OPPs on M5 Pro (`338–1620 MHz`, `610–1050 mV`, `14.20x` $V^2 f$ dynamic range). Under Cold-DRAM load, gross active GPU die power (`act_gpu_w`, $N=3$, `std < 0.7 W` on 4-bit/M4.1) scales **12.2x** from `4.50 ± 0.46 W` (`1,186 MHz`, `MLX FP16 M=1`) to `20.54 ± 0.29 W` (`1,617 MHz`, `MLX MXFP4 M=1`), `44.14 ± 0.17 W` (`1,619 MHz`, `M4.1 MXFP4 M=1`), and `55.08 ± 0.51 W` (`1,619 MHz`, `M4.1 MXFP4 M=64`)—while batching `M=1 -> M=64` amortizes active GPU energy by **22.5x** (`2.761 -> 0.123 J / 1k tok`).

5. **Historical SIMD Starvation Diagnosis (v1 Foundation)**
   - In legacy 1-thread-per-group SIMD kernels, the $G \ge 128$ drop was an occupancy bug (`4608/G < 128` active lanes), resolved by 128B coalesced SIMDgroup loads (`C1Tpl` / `C4Tpl`, `987–1,015 GFLOPS` flat Cold-DRAM plateau across $G \in [64, 256]$).

---

## Formal Retractions & Negative Results (Pre-Registered Enforcement)

1. **Retracted — "Non-Power-of-Two (`G=72/96`) Beats Power-of-Two for Peak Throughput":** Falsified in both Cold DRAM (flat plateau `G in [64, 256]`) and Warm SLC (`N=20` randomized `C1Tpl` favors PoT by `+3.57%` via `lsr` vs. `umulhi`; `C4Tpl` removes the gap at `-0.55%`).
2. **Retracted / Hard-Killed — "FP16 Beats INT4 on Total Package Energy (`macmon` v1 Parity Claim)":** Pre-execution inspection and `power_audit.py` proved `macmon 0.10.0` computes `all_power == cpu_power + gpu_power + ane_power` (exact within `1e-6 W`, strictly **excluding** LPDDR5X `ram_power`), and `ram_power` reads `0.0 W` across all active M5 Pro trials (plus an idle counter-wrap glitch in Trial 3). Combined with live host background drift violating the `1.0 W` stability gate (`idle_all_sigma = 6.87 W`, `idle_sys_sigma = 11.26 W`), fine-grained DRAM-inclusive total-system `J / 1k GEMV` claims are **formally killed** per `HYPOTHESIS.md` §3 Gate 3 and withheld pending an external power meter.
