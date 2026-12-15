#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

// Metal 4 NAX Matrix Multiplication: C[M, N] = A[M, K] * W[N, K]^T (NT layout)
// Note: In metal::tensor, dim 0 is innermost (contiguous).
// Row-major A[M, K] has extents (K, M), row-major W[N, K] has extents (K, N),
// and row-major C[M, N] has extents (N, M).

template <int TILE_M, int TILE_N>
inline void matmul_nt_fp16_impl(
    tensor<device half, dextents<int32_t, 2>, tensor_handle> A,
    tensor<device half, dextents<int32_t, 2>, tensor_handle> W,
    tensor<device half, dextents<int32_t, 2>, tensor_handle> C,
    uint2 tgid)
{
    constexpr auto desc = matmul2d_descriptor(
        TILE_M, TILE_N, static_cast<int>(dynamic_extent),
        false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto mA = A.slice(0, int(tgid.y) * TILE_M);
    auto mW = W.slice(0, int(tgid.x) * TILE_N);
    auto mC = C.slice(int(tgid.x) * TILE_N, int(tgid.y) * TILE_M);

    op.run(mA, mW, mC);
}

kernel void matmul_m4_fp16_16x64(
    tensor<device half, dextents<int32_t, 2>, tensor_handle> A [[buffer(0)]],
    tensor<device half, dextents<int32_t, 2>, tensor_handle> W [[buffer(1)]],
    tensor<device half, dextents<int32_t, 2>, tensor_handle> C [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    matmul_nt_fp16_impl<16, 64>(A, W, C, tgid);
}

kernel void matmul_m4_fp16_64x64(
    tensor<device half, dextents<int32_t, 2>, tensor_handle> A [[buffer(0)]],
    tensor<device half, dextents<int32_t, 2>, tensor_handle> W [[buffer(1)]],
    tensor<device half, dextents<int32_t, 2>, tensor_handle> C [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    matmul_nt_fp16_impl<64, 64>(A, W, C, tgid);
}

// ============================================================================
// WWDC26 Metal 4.1 Multi-Plane MTLTensor: MXFP4 (FP4 E2M1 + UE8M0 block-32 scales)
// ============================================================================
using mxfp4_weight_tensor_t = tensor<
    device metal_fp4_e2m1_format,
    dextents<int32_t, 2>,
    tensor_handle,
    tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>>;

template <int TILE_M, int TILE_N>
inline void matmul_nt_mxfp4_impl(
    tensor<device half, dextents<int32_t, 2>, tensor_handle> A,
    mxfp4_weight_tensor_t W,
    tensor<device half, dextents<int32_t, 2>, tensor_handle> C,
    uint2 tgid)
{
    constexpr auto desc = matmul2d_descriptor(
        TILE_M, TILE_N, static_cast<int>(dynamic_extent),
        false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto mA = A.slice(0, int(tgid.y) * TILE_M);
    auto mW = W.slice(0, int(tgid.x) * TILE_N);
    auto mC = C.slice(int(tgid.x) * TILE_N, int(tgid.y) * TILE_M);

    op.run(mA, mW, mC);
}

kernel void matmul_m41_mxfp4_16x64(
    tensor<device half, dextents<int32_t, 2>, tensor_handle> A [[buffer(0)]],
    mxfp4_weight_tensor_t                                   W [[buffer(1)]],
    tensor<device half, dextents<int32_t, 2>, tensor_handle> C [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    matmul_nt_mxfp4_impl<16, 64>(A, W, C, tgid);
}

kernel void matmul_m41_mxfp4_64x64(
    tensor<device half, dextents<int32_t, 2>, tensor_handle> A [[buffer(0)]],
    mxfp4_weight_tensor_t                                   W [[buffer(1)]],
    tensor<device half, dextents<int32_t, 2>, tensor_handle> C [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    matmul_nt_mxfp4_impl<64, 64>(A, W, C, tgid);
}

// ============================================================================
// WWDC26 Metal 4.1 Multi-Plane MTLTensor: INT4 + UE8M0 block-32 scales
// ============================================================================
using int4_ue8m0_weight_tensor_t = tensor<
    device int4b_format,
    dextents<int32_t, 2>,
    tensor_handle,
    tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>>;

template <int TILE_M, int TILE_N>
inline void matmul_nt_int4_ue8m0_impl(
    tensor<device half, dextents<int32_t, 2>, tensor_handle> A,
    int4_ue8m0_weight_tensor_t W,
    tensor<device half, dextents<int32_t, 2>, tensor_handle> C,
    uint2 tgid)
{
    constexpr auto desc = matmul2d_descriptor(
        TILE_M, TILE_N, static_cast<int>(dynamic_extent),
        false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto mA = A.slice(0, int(tgid.y) * TILE_M);
    auto mW = W.slice(0, int(tgid.x) * TILE_N);
    auto mC = C.slice(int(tgid.x) * TILE_N, int(tgid.y) * TILE_M);

    op.run(mA, mW, mC);
}

kernel void matmul_m41_int4_ue8m0_16x64(
    tensor<device half, dextents<int32_t, 2>, tensor_handle> A [[buffer(0)]],
    int4_ue8m0_weight_tensor_t                              W [[buffer(1)]],
    tensor<device half, dextents<int32_t, 2>, tensor_handle> C [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    matmul_nt_int4_ue8m0_impl<16, 64>(A, W, C, tgid);
}

kernel void matmul_m41_int4_ue8m0_64x64(
    tensor<device half, dextents<int32_t, 2>, tensor_handle> A [[buffer(0)]],
    int4_ue8m0_weight_tensor_t                              W [[buffer(1)]],
    tensor<device half, dextents<int32_t, 2>, tensor_handle> C [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    matmul_nt_int4_ue8m0_impl<64, 64>(A, W, C, tgid);
}
