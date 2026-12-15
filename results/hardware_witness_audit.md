# Metal Runtime Hardware Witnesses & Device Capabilities (`Apple M5 Pro`)

## 1. MTLDevice Capabilities
- **Device Name:** `Apple M5 Pro`
- **Has Unified Memory:** `true`
- **Recommended Max Working Set:** `37.44 GB`
- **Max Buffer Length:** `28.08 GB`
- **Max Threadgroup Memory:** `32768 B`
- **Supports GPU Families:** Apple8=YES, Apple9=YES, Apple10=YES, Metal3=YES, Metal4=YES

## 2. Exposed Metal Counter Sets
- CounterSet: `timestamp` (1 counters): `GPUTimestamp`

## 3. Compute Pipeline Introspection (Occupancy Bounds & Static TG Memory)

| Kernel Name | Standard | `maxTotalThreadsPerTG` | `threadExecutionWidth` | `staticTGMem (B)` | Reflected Bindings |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `gemv_fp32` | `MTL3` | 1024 | 32 | 0 | 5 |
| `gemv_fp16` | `MTL3` | 1024 | 32 | 0 | 5 |
| `gemm_fp16_m` | `MTL3` | 1024 | 32 | 0 | 6 |
| `gemv_int8` | `MTL3` | 1024 | 32 | 0 | 7 |
| `gemv_int4` | `MTL3` | 1024 | 32 | 0 | 7 |
| `gemv_int4_1row_G64` | `MTL3` | 1024 | 32 | 0 | 6 |
| `gemv_int4_1row_G72` | `MTL3` | 1024 | 32 | 0 | 6 |
| `gemv_int4_1row_G96` | `MTL3` | 1024 | 32 | 0 | 6 |
| `gemv_int4_1row_G128` | `MTL3` | 1024 | 32 | 0 | 6 |
| `gemv_int4_1row_G256` | `MTL3` | 1024 | 32 | 0 | 6 |
| `gemv_int4_4row_G64` | `MTL3` | 1024 | 32 | 0 | 6 |
| `gemv_int4_4row_G72` | `MTL3` | 1024 | 32 | 0 | 6 |
| `gemv_int4_4row_G96` | `MTL3` | 1024 | 32 | 0 | 6 |
| `gemv_int4_4row_G128` | `MTL3` | 1024 | 32 | 0 | 6 |
| `gemv_int4_4row_G256` | `MTL3` | 1024 | 32 | 0 | 6 |
| `gemm_int4_affine_m_G64` | `MTL3` | 1024 | 32 | 0 | 8 |
| `gemm_int4_affine_m_G128` | `MTL3` | 1024 | 32 | 0 | 8 |
| `matmul_m4_fp16_16x64` | `MTL4.1` | 128 | 32 | 0 | N/A (MTL4) |
| `matmul_m4_fp16_64x64` | `MTL4.1` | 128 | 32 | 0 | N/A (MTL4) |
| `matmul_m41_mxfp4_16x64` | `MTL4.1` | 128 | 32 | 0 | N/A (MTL4) |
| `matmul_m41_mxfp4_64x64` | `MTL4.1` | 128 | 32 | 0 | N/A (MTL4) |
| `matmul_m41_int4_ue8m0_16x64` | `MTL4.1` | 128 | 32 | 0 | N/A (MTL4) |
| `matmul_m41_int4_ue8m0_64x64` | `MTL4.1` | 128 | 32 | 0 | N/A (MTL4) |

## 4. Apple M5 Pro GPU Operating Performance Points (`AppleARMIODevice/pmgr voltage-states14`)

From `macmon debug` hardware PMGR table (13 active P-states + idle state 0):

| P-State | Frequency (MHz) | Core Voltage (mV) | SRAM Voltage (mV) | Relative $V^2 f$ vs. 338 MHz |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 338 | 610 | 775 | 1x |
| 2 | 486 | 625 | 775 | 1.50945x |
| 3 | 636 | 660 | 775 | 2.20277x |
| 4 | 796 | 710 | 775 | 3.19046x |
| 5 | 888 | 720 | 775 | 3.66017x |
| 6 | 988 | 750 | 775 | 4.41879x |
| 7 | 1084 | 775 | 775 | 5.17674x |
| 8 | 1182 | 805 | 805 | 6.09022x |
| 9 | 1278 | 850 | 850 | 7.34163x |
| 10 | 1374 | 890 | 890 | 8.65347x |
| 11 | 1470 | 935 | 935 | 10.218x |
| 12 | 1578 | 1010 | 1010 | 12.7989x |
| 13 | 1620 | 1050 | 1050 | 14.2009x |
