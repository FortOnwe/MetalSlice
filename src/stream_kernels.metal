#include <metal_stdlib>
#include <metal_simdgroup>

using namespace metal;

// Pure 100%-coalesced chunk-per-TG float4 read-only STREAM bandwidth kernel.
// Each threadgroup streams a single contiguous memory chunk sequentially so
// DRAM row-buffers, prefetchers, and TLBs achieve maximum hardware throughput.
kernel void stream_read_f4(
    device const float4* src      [[buffer(0)]],
    device float*        sink     [[buffer(1)]],
    constant uint&       num_vec4 [[buffer(2)]],
    uint                 tg_id    [[threadgroup_position_in_grid]],
    uint                 num_tgs  [[threadgroups_per_grid]],
    uint                 tid      [[thread_index_in_threadgroup]],
    uint                 tg_sz    [[threads_per_threadgroup]],
    uint                 lane_id  [[thread_index_in_simdgroup]],
    uint                 simd_id  [[simdgroup_index_in_threadgroup]])
{
    uint chunk = (num_vec4 + num_tgs - 1) / num_tgs;
    uint start = tg_id * chunk;
    uint end = min(num_vec4, start + chunk);

    float4 acc0 = float4(0.0f);
    float4 acc1 = float4(0.0f);
    float4 acc2 = float4(0.0f);
    float4 acc3 = float4(0.0f);

    uint idx = start + tid;
    uint s1 = tg_sz;
    uint s2 = tg_sz * 2;
    uint s3 = tg_sz * 3;
    uint stride = tg_sz * 4;

    for (; idx + s3 < end; idx += stride) {
        acc0 += src[idx];
        acc1 += src[idx + s1];
        acc2 += src[idx + s2];
        acc3 += src[idx + s3];
    }
    for (; idx < end; idx += tg_sz) {
        acc0 += src[idx];
    }

    float4 sum4 = (acc0 + acc1) + (acc2 + acc3);
    float s = sum4.x + sum4.y + sum4.z + sum4.w;
    s = simd_sum(s);
    if (lane_id == 0 && simd_id == 0) {
        sink[tg_id] = s;
    }
}

// Pure 100%-coalesced chunk-per-TG float4 STREAM Copy kernel (Read + Write = 2x bytes)
kernel void stream_copy_f4(
    device const float4* src      [[buffer(0)]],
    device float4*       dst      [[buffer(1)]],
    constant uint&       num_vec4 [[buffer(2)]],
    uint                 tg_id    [[threadgroup_position_in_grid]],
    uint                 num_tgs  [[threadgroups_per_grid]],
    uint                 tid      [[thread_index_in_threadgroup]],
    uint                 tg_sz    [[threads_per_threadgroup]])
{
    uint chunk = (num_vec4 + num_tgs - 1) / num_tgs;
    uint start = tg_id * chunk;
    uint end = min(num_vec4, start + chunk);

    uint idx = start + tid;
    uint s1 = tg_sz;
    uint s2 = tg_sz * 2;
    uint s3 = tg_sz * 3;
    uint stride = tg_sz * 4;

    for (; idx + s3 < end; idx += stride) {
        dst[idx]      = src[idx];
        dst[idx + s1] = src[idx + s1];
        dst[idx + s2] = src[idx + s2];
        dst[idx + s3] = src[idx + s3];
    }
    for (; idx < end; idx += tg_sz) {
        dst[idx] = src[idx];
    }
}
