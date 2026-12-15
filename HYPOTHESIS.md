# MetalSlice: Pre-Registered Scientific Hypotheses & Protocol (`E-MASTER`)

**Date Frozen:** 2026-12-05 (Before Execution)  
**Primary Objective (Single Committed Target):** Landmark Empirical Systems Monograph + Spotless 1-Command Reproducible M5 Pro / Metal 4.1 Hardware Probe (`E-MASTER` Barbell Architecture).  
**Testbed:** Apple MacBook Pro (`Mac17,8`, Apple M5 Pro, 18 CPU cores [6 Super + 12 Performance], 20 GPU cores `applegpu_g17s`, 48 GB unified LPDDR5X, macOS 27.2.1 `26B131`, `MacOSX27.2.sdk`).

---

## 1. Prior Retraction / Erratum Pre-Registered
1. **PoT vs. Non-PoT (`G=72/96`) Group-Size Narrative — KILLED:** Flat in Cold DRAM (`G ∈ [64, 256]`) and inverted under `C4Tpl` Warm-SLC (`-0.55%`).
2. **"FP16 Beats INT4 on Total Energy" — RETRACTED (Telemetry Bug Found Pre-Run):** Verified `macmon 0.10.0` `all_power = cpu_power + gpu_power + ane_power` (strictly *excluding* `ram_power`, ~10 W). With DRAM power included, INT4 beats FP16 in total Joules/GEMV (~35% reduction). Wait-to-verify across `Δgpu_power`, `reconciled Δ(cpu+gpu+ane+ram)`, and `SMC PSTR` (`sys_power`).

---

## 2. Pre-Registered Hypotheses (Before Benchmark Execution)

- **`H-NULL` (`H-PHYS-4` — Null Baseline):** M=1 quantized GEMV obeys textbook roofline (`Bytes / ~0.88 * 307.2 GB/s`), `MLX` (`qmv` / `qmv_nax` / `affine_qmm_t_nax`) already achieves ≥88% of raw Metal `STREAM` ceiling and optimal `sys_power` J/op across `M=1..256`, Metal 4.1 Multi-Plane `MTLTensor` matches `MLX` within ±5%, and GPU frequency/power scaling during INT4 decode is strictly necessary ALU throughput cost.
- **`H-DVFS` (`H-PHYS-1` Revised — Silicon-Path vs. CLPC P-State Escalation):** Offloading 4-bit dequantization/MAC from scalar/SIMD ALU (`C4Tpl`) to M5 GPU Neural Accelerators (`MLX qmv_nax` or Metal 4 `mpp::tensor_ops::matmul2d`) OR running quantized kernels under P-state constraints measurably reduces GPU-die power (`≥30%`) and/or total `sys_power` J/op (`≥15%`) at matched Cold-DRAM bandwidth (`≥88%` of `STREAM`), or exposes CLPC voltage/frequency overshoot across M5's 13 active GPU OPP states (`338–1620 MHz`, `610–1050 mV`).
- **`H-M41` (`H-LIT-1` — WWDC26 Metal 4.1 Multi-Plane `MTLTensor` vs. Manual NAX/SIMD):** Hardware-native `MTLTensorAuxiliaryPlaneDescriptor` (`MetalFloat4E2M1` + `MetalFloat8UE8M0` UE8M0 block-32 scale plane or `INT4` inside `mpp::tensor_ops::matmul2d`) exhibits either a **≥15% throughput/energy win** OR an **identifiable ≥15% early-driver abstraction/crossover cliff** against manual `MLX` NAX (`mxfp4` / `affine-INT4`) and `C4Tpl` across `M ∈ {1, 2, 4, 8, 16, 32, 64, 128, 256}` (Cold-DRAM vs. Warm-SLC).
- **`H-SOTA-GAP` (`H-ENG-3` Conditional):** `llama.cpp` (`ggml-metal` `Q4_0`/`Q4_K`) or `MLX` leaves **≥20% uncaptured roofline headroom** in `M ∈ [2, 32]` on M5 Pro, creating an immediate upstream kernel PR target.

---

## 3. Mandatory Conservation & Verification Gates (Exit Non-Zero on Failure)
1. **Zero Hardcoded Paths:** Clean clone build & verify passes in `/tmp` without machine-specific paths.
2. **Idle Stability Gate:** Pre/post idle `all_power` and `sys_power` drift `< 1.0 W` (target `σ_idle < 0.3 W`) before accepting per-rail energy comparisons.
3. **Power Conservation Gate:** Log `cpu_power`, `gpu_power`, `ane_power`, `ram_power`, `all_power`, `sys_power` (`SMC PSTR`), `gpu_freq_mhz`, and `gpu_active_ratio` simultaneously; assert `all_power <= sys_power` and cross-check `Δ(all + ram)` vs. `Δsys_power` (`|diff| ≤ 15%`). If `idle_drift >= 1.0 W` OR rail-vs-`PSTR` conservation error `> 15%`, **HARD KILL** fine-grained per-rail J/1k claims and report `PSTR` total-system energy (or flag need for external USB-C wattmeter).
4. **Harness Fidelity Gate:** Power-mode sustained throughput must match standalone GPU-timestamped Cold-DRAM latency within `±3%` (recovering from prior `226.4 GB/s` → `~260+ GB/s`), and Cold-DRAM BW must not exceed `1.02 × STREAM` ceiling.

---

## 4. Quantitative Go / Pivot / Kill Decision Matrix (Evaluated After Execution)
- **GO (`E-MASTER` Full Monograph + Hardware Probe):** Triggered if **ANY** of: `H-M41` ≥15% delta (win or verified abstraction cliff), `H-DVFS` ≥30% GPU power / ≥15% `PSTR` J/op reduction at ≥88% BW, or `H-SOTA-GAP` ≥20% headroom in `M ∈ [2, 32]`.
- **PIVOT (`H-RED-1` + `H-RED-3` Metrology Audit + Upstream PRs):** Triggered if Metal 4.1 Multi-Plane cannot run or ties `MLX` within `±5%` with zero DVFS effect, **but** live `macmon` telemetry/SOTA headroom reveals actionable findings.
- **KILL / ARCHIVE (`H-NULL` Wins):** Triggered if `MLX`/`llama.cpp` hit `≥88%` STREAM/NAX ceiling across `M=1..256`, Metal 4.1 Multi-Plane ties `MLX` within `±5%` on speed and power, Low Power Mode gives `<10%` `J/op` gain, and `macmon` omission was strictly an outdated `v0.10.0` binary.
