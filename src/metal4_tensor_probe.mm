#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <iostream>
#include <vector>
#include <string>
#include <cmath>
#include <iomanip>
#include <fstream>
#include <algorithm>
#include <chrono>
#include <atomic>
#include <cstring>

static inline uint16_t float_to_half_bits(float f) {
    uint32_t x;
    std::memcpy(&x, &f, sizeof(float));
    uint32_t sign = (x >> 16) & 0x8000;
    int32_t exp = ((x >> 23) & 0xFF) - 127 + 15;
    uint32_t mant = x & 0x7FFFFF;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00);
    return (uint16_t)(sign | (exp << 10) | (mant >> 13));
}

static inline float half_bits_to_float(uint16_t h) {
    uint32_t sign = (h & 0x8000) << 16;
    uint32_t exp = (h & 0x7C00) >> 10;
    uint32_t mant = (h & 0x03FF) << 13;
    if (exp == 0) return 0.0f;
    exp = exp - 15 + 127;
    uint32_t x = sign | (exp << 23) | mant;
    float f;
    std::memcpy(&f, &x, sizeof(float));
    return f;
}

static inline float decode_fp4_e2m1(uint8_t nib) {
    static const float mag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    float v = mag[nib & 0x7];
    return (nib & 0x8) ? -v : v;
}

static inline uint8_t encode_fp4_e2m1(float x) {
    static const float mag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    uint8_t sign = (x < 0.0f) ? 8 : 0;
    float ax = std::abs(x);
    uint8_t best = 0;
    float best_err = 1e9f;
    for (uint8_t i = 0; i < 8; ++i) {
        float err = std::abs(ax - mag[i]);
        if (err < best_err) { best_err = err; best = i; }
    }
    return sign | best;
}

static inline float decode_ue8m0(uint8_t e) {
    if (e == 255) return 0.0f;
    return std::ldexp(1.0f, (int)e - 127);
}

static inline void fill_buffer_deterministic(void* ptr, size_t bytes, uint64_t seed) {
    uint64_t* p64 = reinterpret_cast<uint64_t*>(ptr);
    size_t n64 = bytes / sizeof(uint64_t);
    uint64_t state = seed ^ 0x9E3779B97F4A7C15ULL;
    for (size_t i = 0; i < n64; ++i) {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        p64[i] = (state * 0x2545F4914F6CDD1DULL) & 0x3BFF3BFF3BFF3BFFULL;
    }
}

static MTLTensorExtents* makeExtents(NSInteger d0, NSInteger d1) {
    NSInteger vals[2] = {d0, d1};
    return [[MTLTensorExtents alloc] initWithRank:2 values:vals];
}

class Metal4TensorProbe {
private:
    id<MTLDevice> device;
    id<MTL4CommandQueue> q4;
    id<MTL4CommandAllocator> alloc;
    id<MTL4Compiler> compiler;
    id<MTL4ArgumentTable> argTable;
    id<MTLLibrary> lib;
    std::ofstream audit_log;

    id<MTLComputePipelineState> pso_fp16_16x64 = nil;
    id<MTLComputePipelineState> pso_fp16_64x64 = nil;
    id<MTLComputePipelineState> pso_mxfp4_16x64 = nil;
    id<MTLComputePipelineState> pso_mxfp4_64x64 = nil;
    id<MTLComputePipelineState> pso_int4_ue8m0_16x64 = nil;
    id<MTLComputePipelineState> pso_int4_ue8m0_64x64 = nil;

    id<MTLComputePipelineState> buildPipeline(NSString* name, std::string& log_buf) {
        NSError *err = nil;
        MTL4LibraryFunctionDescriptor *fn = [[MTL4LibraryFunctionDescriptor alloc] init];
        fn.library = lib;
        fn.name = name;
        MTL4ComputePipelineDescriptor *pd = [[MTL4ComputePipelineDescriptor alloc] init];
        pd.computeFunctionDescriptor = fn;
        pd.requiredThreadsPerThreadgroup = MTLSizeMake(128, 1, 1);
        id<MTLComputePipelineState> pso = [compiler newComputePipelineStateWithDescriptor:pd compilerTaskOptions:nil error:&err];
        if (!pso || err) {
            std::string msg = err ? [[err localizedDescription] UTF8String] : "unknown error";
            log_buf += "[FAIL pipeline " + std::string([name UTF8String]) + "]: " + msg + "\n";
            return nil;
        }
        log_buf += "[OK pipeline " + std::string([name UTF8String]) + "] maxThreads="
                + std::to_string((unsigned)[pso maxTotalThreadsPerThreadgroup])
                + " simdWidth=" + std::to_string((unsigned)[pso threadExecutionWidth])
                + " tgMemB=" + std::to_string((unsigned)[pso staticThreadgroupMemoryLength]) + "\n";
        return pso;
    }

public:
    bool mxfp4_available = false;
    bool int4_ue8m0_available = false;

    Metal4TensorProbe() {
        device = MTLCreateSystemDefaultDevice();
        if (!device) throw std::runtime_error("No Metal device found");
        q4 = [device newMTL4CommandQueue];
        alloc = [device newCommandAllocator];
        if (!q4 || !alloc) throw std::runtime_error("Metal 4 command queue/allocator unavailable");

        NSError *err = nil;
        MTL4CompilerDescriptor *cd = [[MTL4CompilerDescriptor alloc] init];
        compiler = [device newCompilerWithDescriptor:cd error:&err];
        if (!compiler || err) throw std::runtime_error("MTL4Compiler failed");

        MTL4ArgumentTableDescriptor *atd = [[MTL4ArgumentTableDescriptor alloc] init];
        atd.maxBufferBindCount = 4;
        argTable = [device newArgumentTableWithDescriptor:atd error:&err];
        if (!argTable || err) throw std::runtime_error("MTL4ArgumentTable failed");

        NSString *metalPath = @"src/metal4_kernels.metal";
        if (![[NSFileManager defaultManager] fileExistsAtPath:metalPath]) {
            NSString *execDir = [[[NSProcessInfo processInfo] arguments][0] stringByDeletingLastPathComponent];
            NSString *relPath = [execDir stringByAppendingPathComponent:@"../src/metal4_kernels.metal"];
            if ([[NSFileManager defaultManager] fileExistsAtPath:relPath]) metalPath = relPath;
        }
        NSString *src = [NSString stringWithContentsOfFile:metalPath encoding:NSUTF8StringEncoding error:&err];
        if (!src || err) throw std::runtime_error("Failed to read metal4_kernels.metal");

        MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
        opts.languageVersion = MTLLanguageVersion4_1;
        MTL4LibraryDescriptor *ld = [[MTL4LibraryDescriptor alloc] init];
        ld.source = src;
        ld.options = opts;

        std::string log_buf;
        lib = [compiler newLibraryWithDescriptor:ld error:&err];
        if (!lib || err) {
            log_buf += "[FAIL library MTLLanguageVersion4_1]: " + std::string(err ? [[err localizedDescription] UTF8String] : "unknown") + "\n";
            std::ofstream lf("results/metal4_sdk_audit.log");
            lf << log_buf;
            throw std::runtime_error("Metal 4.1 library compilation failed (see results/metal4_sdk_audit.log)");
        }
        log_buf += "[OK library compiled with MTLLanguageVersion4_1]\n";

        pso_fp16_16x64 = buildPipeline(@"matmul_m4_fp16_16x64", log_buf);
        pso_fp16_64x64 = buildPipeline(@"matmul_m4_fp16_64x64", log_buf);
        pso_mxfp4_16x64 = buildPipeline(@"matmul_m41_mxfp4_16x64", log_buf);
        pso_mxfp4_64x64 = buildPipeline(@"matmul_m41_mxfp4_64x64", log_buf);
        pso_int4_ue8m0_16x64 = buildPipeline(@"matmul_m41_int4_ue8m0_16x64", log_buf);
        pso_int4_ue8m0_64x64 = buildPipeline(@"matmul_m41_int4_ue8m0_64x64", log_buf);

        mxfp4_available = (pso_mxfp4_16x64 != nil && pso_mxfp4_64x64 != nil);
        int4_ue8m0_available = (pso_int4_ue8m0_16x64 != nil && pso_int4_ue8m0_64x64 != nil);

        std::ofstream lf("results/metal4_sdk_audit.log");
        lf << log_buf;
        std::cout << log_buf << std::flush;
    }

    id<MTLTensor> makeFP16Tensor(NSInteger dim0, NSInteger dim1, const void* initBytes = nullptr) {
        NSError *err = nil;
        MTLTensorDescriptor *td = [[MTLTensorDescriptor alloc] init];
        td.dimensions = makeExtents(dim0, dim1);
        td.dataType = MTLTensorDataTypeFloat16;
        td.usage = MTLTensorUsageCompute;
        td.storageMode = MTLStorageModeShared;
        id<MTLTensor> t = [device newTensorWithDescriptor:td error:&err];
        if (!t || err) {
            throw std::runtime_error("newTensorWithDescriptor FP16 failed: " + std::string(err ? [[err localizedDescription] UTF8String] : "nil"));
        }
        if (initBytes) {
            [t replaceSliceOrigin:makeExtents(0, 0)
                  sliceDimensions:makeExtents(dim0, dim1)
                        withBytes:initBytes
                          strides:makeExtents(1, dim0)];
        }
        return t;
    }

    id<MTLTensor> makeBlockwiseTensor(MTLTensorDataType dt, NSInteger K, NSInteger N, const void* dataBytes, const void* scaleBytes) {
        NSError *err = nil;
        MTLTensorAuxiliaryPlaneDescriptor *pd = [[MTLTensorAuxiliaryPlaneDescriptor alloc] init];
        pd.dataType = MTLTensorDataTypeMetalFloat8UE8M0;
        pd.blockFactors = makeExtents(32, 1);

        MTLTensorAuxiliaryPlaneDescriptorMap *am = [[MTLTensorAuxiliaryPlaneDescriptorMap alloc] init];
        [am setDescriptor:pd forPlane:MTLTensorPlaneTypeScales];

        MTLTensorDescriptor *td = [[MTLTensorDescriptor alloc] init];
        td.dimensions = makeExtents(K, N);
        td.dataType = dt;
        td.usage = MTLTensorUsageCompute;
        td.storageMode = MTLStorageModeShared;
        td.auxiliaryPlanes = am;

        id<MTLTensor> t = [device newTensorWithDescriptor:td error:&err];
        if (!t || err) {
            throw std::runtime_error("newTensorWithDescriptor MultiPlane failed: " + std::string(err ? [[err localizedDescription] UTF8String] : "nil"));
        }
        if (dataBytes) {
            [t replaceSliceOrigin:makeExtents(0, 0)
                  sliceDimensions:makeExtents(K, N)
                            plane:MTLTensorPlaneTypeData
                        withBytes:dataBytes
                          strides:makeExtents(1, K)];
        }
        if (scaleBytes) {
            [t replaceSliceOrigin:makeExtents(0, 0)
                  sliceDimensions:makeExtents(K / 32, N)
                            plane:MTLTensorPlaneTypeScales
                        withBytes:scaleBytes
                          strides:makeExtents(1, K / 32)];
        }
        return t;
    }

    double runSingleDispatch(
        id<MTLComputePipelineState> pso,
        id<MTLTensor> tA, id<MTLTensor> tW, id<MTLTensor> tC,
        MTLSize grid, MTLSize tg, id<MTLResidencySet> resSet)
    {
        id<MTL4CommandBuffer> cmd = [device newCommandBuffer];
        [cmd beginCommandBufferWithAllocator:alloc];
        [cmd useResidencySet:resSet];
        id<MTL4ComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [argTable setResource:tA.gpuResourceID atBufferIndex:0];
        [argTable setResource:tW.gpuResourceID atBufferIndex:1];
        [argTable setResource:tC.gpuResourceID atBufferIndex:2];
        [enc setArgumentTable:argTable];
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
        [enc endEncoding];
        [cmd endCommandBuffer];

        MTL4CommitOptions *opts = [[MTL4CommitOptions alloc] init];
        dispatch_semaphore_t done = dispatch_semaphore_create(0);
        __block double gpu_s = 0.0;
        __block NSError *fbErr = nil;
        [opts addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
            gpu_s = fb.GPUEndTime - fb.GPUStartTime;
            fbErr = fb.error;
            dispatch_semaphore_signal(done);
        }];
        [q4 commit:&cmd count:1 options:opts];
        dispatch_semaphore_wait(done, DISPATCH_TIME_FOREVER);
        [alloc reset];
        if (fbErr) throw std::runtime_error([[fbErr localizedDescription] UTF8String]);
        return gpu_s;
    }

    void runVerification() {
        const uint32_t M = 16, K = 512, N = 256;
        std::vector<float> ref_A(M * K), ref_W(N * K);
        for (uint32_t i = 0; i < M * K; ++i) ref_A[i] = ((int)(i % 13) - 6) * 0.125f;
        for (uint32_t i = 0; i < N * K; ++i) ref_W[i] = ((int)(i % 11) - 5) * 0.125f;

        std::vector<uint16_t> a_fp16(M * K), w_fp16(N * K), c_out(M * N, 0);
        for (uint32_t i = 0; i < M * K; ++i) a_fp16[i] = float_to_half_bits(ref_A[i]);
        for (uint32_t i = 0; i < N * K; ++i) w_fp16[i] = float_to_half_bits(ref_W[i]);

        std::cout << "\n========================================================\n";
        std::cout << " [METAL 4 / 4.1 VERIFICATION] M=" << M << " K=" << K << " N=" << N << "\n";
        std::cout << "========================================================\n";

        auto check_mat = [&](const std::string& label, const std::vector<double>& ref, const std::vector<uint16_t>& got) {
            double max_d = 0.0, sse = 0.0;
            for (size_t i = 0; i < ref.size(); ++i) {
                double d = std::abs((double)half_bits_to_float(got[i]) - ref[i]);
                if (d > max_d) max_d = d;
                sse += d * d;
            }
            double rmse = std::sqrt(sse / ref.size());
            std::cout << "  " << label << " -> MaxErr=" << max_d << ", RMSE=" << rmse << (rmse < 0.25 ? " (PASS)" : " (FAIL)") << std::endl;
            if (rmse >= 0.25) throw std::runtime_error(label + " failed numerical verification!");
        };

        // 1. FP16 NAX verification
        if (pso_fp16_16x64) {
            std::vector<double> ref_C(M * N, 0.0);
            for (uint32_t m = 0; m < M; ++m)
                for (uint32_t n = 0; n < N; ++n) {
                    double s = 0.0;
                    for (uint32_t k = 0; k < K; ++k) s += (double)half_bits_to_float(a_fp16[m*K+k]) * (double)half_bits_to_float(w_fp16[n*K+k]);
                    ref_C[m*N+n] = s;
                }
            id<MTLTensor> tA = makeFP16Tensor(K, M, a_fp16.data());
            id<MTLTensor> tW = makeFP16Tensor(K, N, w_fp16.data());
            id<MTLTensor> tC = makeFP16Tensor(N, M, nullptr);

            MTLResidencySetDescriptor *rsd = [[MTLResidencySetDescriptor alloc] init];
            rsd.initialCapacity = 4;
            NSError *err = nil;
            id<MTLResidencySet> rs = [device newResidencySetWithDescriptor:rsd error:&err];
            [rs addAllocation:tA]; [rs addAllocation:tW]; [rs addAllocation:tC]; [rs commit];

            runSingleDispatch(pso_fp16_16x64, tA, tW, tC, MTLSizeMake((N + 63)/64, (M + 15)/16, 1), MTLSizeMake(128, 1, 1), rs);
            [tC getBytes:c_out.data() strides:makeExtents(1, N) fromSliceOrigin:makeExtents(0, 0) sliceDimensions:makeExtents(N, M)];
            check_mat("Metal 4 FP16 matmul2d (16x64)", ref_C, c_out);
        }

        // 2. MXFP4 (FP4-E2M1 + UE8M0 block-32) verification
        if (mxfp4_available) {
            std::vector<uint8_t> w_packed(N * (K / 2), 0), w_scales(N * (K / 32), 127);
            std::vector<double> ref_C(M * N, 0.0);
            for (uint32_t n = 0; n < N; ++n) {
                for (uint32_t g = 0; g < K / 32; ++g) {
                    float mx = 1e-6f;
                    for (uint32_t i = 0; i < 32; ++i) mx = std::max(mx, std::abs(ref_W[n*K + g*32 + i]));
                    int exp_bits = (int)std::ceil(std::log2(mx / 6.0f)) + 127;
                    exp_bits = std::clamp(exp_bits, 1, 254);
                    w_scales[n * (K / 32) + g] = (uint8_t)exp_bits;
                    float sc = decode_ue8m0((uint8_t)exp_bits);
                    for (uint32_t i = 0; i < 32; i += 2) {
                        uint8_t q0 = encode_fp4_e2m1(ref_W[n*K + g*32 + i] / sc);
                        uint8_t q1 = encode_fp4_e2m1(ref_W[n*K + g*32 + i + 1] / sc);
                        w_packed[(n*K + g*32 + i) / 2] = q0 | (q1 << 4);
                    }
                }
            }
            for (uint32_t m = 0; m < M; ++m)
                for (uint32_t n = 0; n < N; ++n) {
                    double s = 0.0;
                    for (uint32_t k = 0; k < K; ++k) {
                        uint8_t b = w_packed[(n*K + k) / 2];
                        uint8_t nib = (k & 1) ? ((b >> 4) & 0xF) : (b & 0xF);
                        float w_deq = decode_fp4_e2m1(nib) * decode_ue8m0(w_scales[n*(K/32) + k/32]);
                        s += (double)half_bits_to_float(a_fp16[m*K+k]) * (double)w_deq;
                    }
                    ref_C[m*N+n] = s;
                }

            id<MTLTensor> tA = makeFP16Tensor(K, M, a_fp16.data());
            id<MTLTensor> tW = makeBlockwiseTensor(MTLTensorDataTypeMetalFloat4E2M1, K, N, w_packed.data(), w_scales.data());
            id<MTLTensor> tC = makeFP16Tensor(N, M, nullptr);

            MTLResidencySetDescriptor *rsd = [[MTLResidencySetDescriptor alloc] init];
            rsd.initialCapacity = 4;
            NSError *err = nil;
            id<MTLResidencySet> rs = [device newResidencySetWithDescriptor:rsd error:&err];
            [rs addAllocation:tA]; [rs addAllocation:tW]; [rs addAllocation:tC]; [rs commit];

            runSingleDispatch(pso_mxfp4_16x64, tA, tW, tC, MTLSizeMake((N + 63)/64, (M + 15)/16, 1), MTLSizeMake(128, 1, 1), rs);
            [tC getBytes:c_out.data() strides:makeExtents(1, N) fromSliceOrigin:makeExtents(0, 0) sliceDimensions:makeExtents(N, M)];
            check_mat("Metal 4.1 MultiPlane MXFP4 (FP4-E2M1 + UE8M0)", ref_C, c_out);
        }

        // 3. INT4 + UE8M0 verification
        if (int4_ue8m0_available) {
            std::vector<uint8_t> w_packed(N * (K / 2), 0), w_scales(N * (K / 32), 127);
            std::vector<double> ref_C(M * N, 0.0);
            for (uint32_t n = 0; n < N; ++n) {
                for (uint32_t g = 0; g < K / 32; ++g) {
                    float mx = 1e-6f;
                    for (uint32_t i = 0; i < 32; ++i) mx = std::max(mx, std::abs(ref_W[n*K + g*32 + i]));
                    int exp_bits = (int)std::ceil(std::log2(mx / 7.0f)) + 127;
                    exp_bits = std::clamp(exp_bits, 1, 254);
                    w_scales[n * (K / 32) + g] = (uint8_t)exp_bits;
                    float sc = decode_ue8m0((uint8_t)exp_bits);
                    for (uint32_t i = 0; i < 32; i += 2) {
                        int q0 = std::clamp((int)std::round(ref_W[n*K + g*32 + i] / sc), -8, 7);
                        int q1 = std::clamp((int)std::round(ref_W[n*K + g*32 + i + 1] / sc), -8, 7);
                        w_packed[(n*K + g*32 + i) / 2] = ((uint8_t)(q0 & 0xF)) | (((uint8_t)(q1 & 0xF)) << 4);
                    }
                }
            }
            for (uint32_t m = 0; m < M; ++m)
                for (uint32_t n = 0; n < N; ++n) {
                    double s = 0.0;
                    for (uint32_t k = 0; k < K; ++k) {
                        uint8_t b = w_packed[(n*K + k) / 2];
                        int8_t nib = (k & 1) ? ((b >> 4) & 0xF) : (b & 0xF);
                        if (nib >= 8) nib -= 16; // signed two's complement int4
                        float w_deq = (float)nib * decode_ue8m0(w_scales[n*(K/32) + k/32]);
                        s += (double)half_bits_to_float(a_fp16[m*K+k]) * (double)w_deq;
                    }
                    ref_C[m*N+n] = s;
                }

            id<MTLTensor> tA = makeFP16Tensor(K, M, a_fp16.data());
            id<MTLTensor> tW = makeBlockwiseTensor(MTLTensorDataTypeInt4, K, N, w_packed.data(), w_scales.data());
            id<MTLTensor> tC = makeFP16Tensor(N, M, nullptr);

            MTLResidencySetDescriptor *rsd = [[MTLResidencySetDescriptor alloc] init];
            rsd.initialCapacity = 4;
            NSError *err = nil;
            id<MTLResidencySet> rs = [device newResidencySetWithDescriptor:rsd error:&err];
            [rs addAllocation:tA]; [rs addAllocation:tW]; [rs addAllocation:tC]; [rs commit];

            runSingleDispatch(pso_int4_ue8m0_16x64, tA, tW, tC, MTLSizeMake((N + 63)/64, (M + 15)/16, 1), MTLSizeMake(128, 1, 1), rs);
            [tC getBytes:c_out.data() strides:makeExtents(1, N) fromSliceOrigin:makeExtents(0, 0) sliceDimensions:makeExtents(N, M)];
            check_mat("Metal 4.1 MultiPlane INT4+UE8M0", ref_C, c_out);
        }
    }

    struct BenchRow {
        std::string op;
        std::string cache_mode;
        uint32_t M, K, N;
        double median_us, stddev_us, bw_gb_s, gflops, tflops;
    };

    BenchRow benchmarkConfig(const std::string& op, uint32_t M, uint32_t K, uint32_t N, bool cold_dram) {
        uint32_t ring_size = cold_dram ? ((K == 8192) ? 8 : 16) : 1;
        uint32_t tile_m = (M >= 64) ? 64 : 16;
        id<MTLComputePipelineState> pso = nil;
        if (op == "fp16") pso = (tile_m == 64) ? pso_fp16_64x64 : pso_fp16_16x64;
        else if (op == "mxfp4") pso = (tile_m == 64) ? pso_mxfp4_64x64 : pso_mxfp4_16x64;
        else if (op == "int4_ue8m0") pso = (tile_m == 64) ? pso_int4_ue8m0_64x64 : pso_int4_ue8m0_16x64;

        std::vector<uint16_t> a_buf(M * K, float_to_half_bits(0.1f));
        id<MTLTensor> tA = makeFP16Tensor(K, M, a_buf.data());
        id<MTLTensor> tC = makeFP16Tensor(N, M, nullptr);

        size_t mat_bytes = 0;
        std::vector<id<MTLTensor>> w_ring(ring_size);
        if (op == "fp16") {
            mat_bytes = (size_t)N * K * 2;
            std::vector<uint8_t> tmp(mat_bytes);
            for (uint32_t b = 0; b < ring_size; ++b) {
                fill_buffer_deterministic(tmp.data(), tmp.size(), 101 + b);
                w_ring[b] = makeFP16Tensor(K, N, tmp.data());
            }
        } else {
            size_t data_bytes = (size_t)N * (K / 2);
            size_t sc_bytes = (size_t)N * (K / 32);
            mat_bytes = data_bytes + sc_bytes;
            std::vector<uint8_t> dtmp(data_bytes), stmp(sc_bytes, 125);
            MTLTensorDataType dt = (op == "mxfp4") ? MTLTensorDataTypeMetalFloat4E2M1 : MTLTensorDataTypeInt4;
            for (uint32_t b = 0; b < ring_size; ++b) {
                fill_buffer_deterministic(dtmp.data(), dtmp.size(), 505 + b);
                w_ring[b] = makeBlockwiseTensor(dt, K, N, dtmp.data(), stmp.data());
            }
        }

        MTLResidencySetDescriptor *rsd = [[MTLResidencySetDescriptor alloc] init];
        rsd.initialCapacity = ring_size + 4;
        NSError *err = nil;
        id<MTLResidencySet> rs = [device newResidencySetWithDescriptor:rsd error:&err];
        [rs addAllocation:tA]; [rs addAllocation:tC];
        for (auto t : w_ring) [rs addAllocation:t];
        [rs commit];

        MTLSize grid = MTLSizeMake((N + 63) / 64, (M + tile_m - 1) / tile_m, 1);
        MTLSize tg = MTLSizeMake(128, 1, 1);

        // Warmup 16 dispatches
        {
            id<MTL4CommandBuffer> cmd = [device newCommandBuffer];
            [cmd beginCommandBufferWithAllocator:alloc];
            [cmd useResidencySet:rs];
            id<MTL4ComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:pso];
            for (uint32_t d = 0; d < 16; ++d) {
                uint32_t bi = cold_dram ? (d % ring_size) : 0;
                [argTable setResource:tA.gpuResourceID atBufferIndex:0];
                [argTable setResource:w_ring[bi].gpuResourceID atBufferIndex:1];
                [argTable setResource:tC.gpuResourceID atBufferIndex:2];
                [enc setArgumentTable:argTable];
                [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
            }
            [enc endEncoding]; [cmd endCommandBuffer];
            MTL4CommitOptions *opts = [[MTL4CommitOptions alloc] init];
            dispatch_semaphore_t done = dispatch_semaphore_create(0);
            [opts addFeedbackHandler:^(id<MTL4CommitFeedback> fb) { dispatch_semaphore_signal(done); }];
            [q4 commit:&cmd count:1 options:opts];
            dispatch_semaphore_wait(done, DISPATCH_TIME_FOREVER);
            [alloc reset];
        }

        uint32_t batch = (M >= 64) ? 8 : ((M >= 8) ? 16 : 32);
        const uint32_t num_batches = 25;
        std::vector<double> samples_us;
        uint32_t cursor = 0;

        for (uint32_t b = 0; b < num_batches; ++b) {
            id<MTL4CommandBuffer> cmd = [device newCommandBuffer];
            [cmd beginCommandBufferWithAllocator:alloc];
            [cmd useResidencySet:rs];
            id<MTL4ComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:pso];
            for (uint32_t d = 0; d < batch; ++d) {
                uint32_t bi = cold_dram ? ((cursor + d) % ring_size) : 0;
                [argTable setResource:tA.gpuResourceID atBufferIndex:0];
                [argTable setResource:w_ring[bi].gpuResourceID atBufferIndex:1];
                [argTable setResource:tC.gpuResourceID atBufferIndex:2];
                [enc setArgumentTable:argTable];
                [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
            }
            [enc endEncoding]; [cmd endCommandBuffer];
            cursor = (cursor + batch) % ring_size;

            MTL4CommitOptions *opts = [[MTL4CommitOptions alloc] init];
            dispatch_semaphore_t done = dispatch_semaphore_create(0);
            __block double gpu_s = 0.0;
            [opts addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
                gpu_s = fb.GPUEndTime - fb.GPUStartTime;
                dispatch_semaphore_signal(done);
            }];
            [q4 commit:&cmd count:1 options:opts];
            dispatch_semaphore_wait(done, DISPATCH_TIME_FOREVER);
            [alloc reset];
            samples_us.push_back((gpu_s / (double)batch) * 1e6);
        }

        std::sort(samples_us.begin(), samples_us.end());
        double med = samples_us[samples_us.size() / 2];
        double mean = 0.0; for (double v : samples_us) mean += v; mean /= samples_us.size();
        double var = 0.0; for (double v : samples_us) var += (v - mean) * (v - mean);
        double std_us = std::sqrt(var / std::max<size_t>(1, samples_us.size() - 1));

        double total_bytes = (double)mat_bytes + (double)M * K * 2 + (double)M * N * 2;
        double bw = (total_bytes / (med * 1e-6)) / 1e9;
        double gflops = ((2.0 * M * N * K) / (med * 1e-6)) / 1e9;
        return {op, cold_dram ? "cold_dram" : "warm_slc", M, K, N, med, std_us, bw, gflops, gflops / 1000.0};
    }

    void runSweep(const std::string& csv_path) {
        std::vector<std::string> ops = {"fp16"};
        if (mxfp4_available) ops.push_back("mxfp4");
        if (int4_ue8m0_available) ops.push_back("int4_ue8m0");

        std::vector<uint32_t> m_vals = {1, 2, 4, 8, 16, 32, 64, 128, 256};
        std::vector<std::pair<uint32_t, uint32_t>> shapes = {{4608, 4608}, {8192, 8192}};

        std::ofstream f(csv_path);
        f << "op,cache_mode,M,K,N,median_us,stddev_us,effective_bw_gb_s,gflops,tflops\n";

        std::cout << "\n==========================================================================" << std::endl;
        std::cout << " [METAL 4.1 NAX M-SWEEP] matmul2d + Multi-Plane MTLTensor" << std::endl;
        std::cout << "==========================================================================" << std::endl;

        for (auto [k_dim, n_dim] : shapes) {
            for (const auto& op : ops) {
                for (uint32_t m : m_vals) {
                    auto r = benchmarkConfig(op, m, k_dim, n_dim, true);
                    f << r.op << "," << r.cache_mode << "," << r.M << "," << r.K << "," << r.N << ","
                      << std::fixed << std::setprecision(3) << r.median_us << "," << r.stddev_us << ","
                      << r.bw_gb_s << "," << r.gflops << "," << r.tflops << "\n";
                    std::cout << k_dim << "x" << n_dim << " " << std::setw(11) << op
                              << " M=" << std::setw(3) << m
                              << " | " << std::setw(7) << std::setprecision(2) << r.median_us << " us"
                              << " | BW=" << std::setw(6) << r.bw_gb_s << " GB/s"
                              << " | " << std::setw(7) << r.tflops << " TFLOPS" << std::endl;
                }
            }
        }
        std::cout << "\nSaved Metal 4.1 sweep to: " << csv_path << std::endl;
    }

    void runSustained(const std::string& op, uint32_t M, uint32_t K, uint32_t N, double duration_s) {
        uint32_t ring_size = (K == 8192) ? 8 : 32;
        uint32_t tile_m = (M >= 64) ? 64 : 16;
        id<MTLComputePipelineState> pso = nil;
        if (op == "fp16") pso = (tile_m == 64) ? pso_fp16_64x64 : pso_fp16_16x64;
        else if (op == "mxfp4") pso = (tile_m == 64) ? pso_mxfp4_64x64 : pso_mxfp4_16x64;
        else if (op == "int4_ue8m0") pso = (tile_m == 64) ? pso_int4_ue8m0_64x64 : pso_int4_ue8m0_16x64;

        std::vector<uint16_t> a_buf(M * K, float_to_half_bits(0.1f));
        id<MTLTensor> tA = makeFP16Tensor(K, M, a_buf.data());
        id<MTLTensor> tC = makeFP16Tensor(N, M, nullptr);

        size_t mat_bytes = 0;
        std::vector<id<MTLTensor>> w_ring(ring_size);
        if (op == "fp16") {
            mat_bytes = (size_t)N * K * 2;
            std::vector<uint8_t> tmp(mat_bytes);
            for (uint32_t b = 0; b < ring_size; ++b) {
                fill_buffer_deterministic(tmp.data(), tmp.size(), 101 + b);
                w_ring[b] = makeFP16Tensor(K, N, tmp.data());
            }
        } else {
            size_t data_bytes = (size_t)N * (K / 2);
            size_t sc_bytes = (size_t)N * (K / 32);
            mat_bytes = data_bytes + sc_bytes;
            std::vector<uint8_t> dtmp(data_bytes), stmp(sc_bytes, 125);
            MTLTensorDataType dt = (op == "mxfp4") ? MTLTensorDataTypeMetalFloat4E2M1 : MTLTensorDataTypeInt4;
            for (uint32_t b = 0; b < ring_size; ++b) {
                fill_buffer_deterministic(dtmp.data(), dtmp.size(), 505 + b);
                w_ring[b] = makeBlockwiseTensor(dt, K, N, dtmp.data(), stmp.data());
            }
        }

        MTLResidencySetDescriptor *rsd = [[MTLResidencySetDescriptor alloc] init];
        rsd.initialCapacity = ring_size + 4;
        NSError *err = nil;
        id<MTLResidencySet> rs = [device newResidencySetWithDescriptor:rsd error:&err];
        [rs addAllocation:tA]; [rs addAllocation:tC];
        for (auto t : w_ring) [rs addAllocation:t];
        [rs commit];

        MTLSize grid = MTLSizeMake((N + 63) / 64, (M + tile_m - 1) / tile_m, 1);
        MTLSize tg = MTLSizeMake(128, 1, 1);
        const uint32_t batch = (M >= 32) ? 16 : 64;

        // 2-deep allocators + async semaphore
        id<MTL4CommandAllocator> allocs[2] = {[device newCommandAllocator], [device newCommandAllocator]};
        dispatch_semaphore_t slot_sem[2] = {dispatch_semaphore_create(1), dispatch_semaphore_create(1)};
        std::atomic<uint64_t> sum_gpu_ns{0};
        std::atomic<uint64_t> done_batches{0};
        std::atomic<uint64_t>* p_ns = &sum_gpu_ns;
        std::atomic<uint64_t>* p_db = &done_batches;

        auto start = std::chrono::steady_clock::now();
        uint64_t total_dispatches = 0;
        uint32_t cursor = 0;
        uint32_t slot = 0;

        while (true) {
            dispatch_semaphore_wait(slot_sem[slot], DISPATCH_TIME_FOREVER);
            [allocs[slot] reset];

            id<MTL4CommandBuffer> cmd = [device newCommandBuffer];
            [cmd beginCommandBufferWithAllocator:allocs[slot]];
            [cmd useResidencySet:rs];
            id<MTL4ComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:pso];
            for (uint32_t d = 0; d < batch; ++d) {
                uint32_t bi = (cursor + d) % ring_size;
                [argTable setResource:tA.gpuResourceID atBufferIndex:0];
                [argTable setResource:w_ring[bi].gpuResourceID atBufferIndex:1];
                [argTable setResource:tC.gpuResourceID atBufferIndex:2];
                [enc setArgumentTable:argTable];
                [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
            }
            [enc endEncoding]; [cmd endCommandBuffer];

            dispatch_semaphore_t s_cur = slot_sem[slot];
            MTL4CommitOptions *opts = [[MTL4CommitOptions alloc] init];
            [opts addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
                uint64_t ns = (uint64_t)std::llround((fb.GPUEndTime - fb.GPUStartTime) * 1e9);
                p_ns->fetch_add(ns, std::memory_order_relaxed);
                p_db->fetch_add(1, std::memory_order_relaxed);
                dispatch_semaphore_signal(s_cur);
            }];
            [q4 commit:&cmd count:1 options:opts];

            cursor = (cursor + batch) % ring_size;
            total_dispatches += batch;
            slot ^= 1;

            double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            if (elapsed >= duration_s) break;
        }
        dispatch_semaphore_wait(slot_sem[0], DISPATCH_TIME_FOREVER);
        dispatch_semaphore_wait(slot_sem[1], DISPATCH_TIME_FOREVER);
        dispatch_semaphore_signal(slot_sem[0]);
        dispatch_semaphore_signal(slot_sem[1]);

        double actual_dur = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        double total_bytes = (double)mat_bytes + (double)M * K * 2 + (double)M * N * 2;
        double rate = (double)total_dispatches / actual_dur;
        double sust_bw = (rate * total_bytes) / 1e9;
        double gpu_us = ((double)sum_gpu_ns.load() / 1000.0) / (double)(done_batches.load() * batch);
        double gpu_bw = (total_bytes / (gpu_us * 1e-6)) / 1e9;

        std::cout << "SUSTAINED_M4_COMPLETE: op=" << op
                  << " M=" << M
                  << " dispatches=" << total_dispatches
                  << " duration=" << actual_dur
                  << " dispatches_per_sec=" << rate
                  << " sustained_bw_gb_s=" << sust_bw
                  << " gpu_bw_gb_s=" << gpu_bw
                  << " gpu_mean_us=" << gpu_us << std::endl;
    }
};

int main(int argc, const char* argv[]) {
    @autoreleasepool {
        try {
            Metal4TensorProbe probe;
            std::string mode = "verify";
            std::string op = "mxfp4";
            uint32_t M = 16, K = 4608, N = 4608;
            double duration = 4.0;
            std::string csv_path = "results/metal4_tensor_msweep.csv";

            for (int i = 1; i < argc; ++i) {
                std::string arg = argv[i];
                if (arg == "--mode" && i + 1 < argc) mode = argv[++i];
                else if (arg == "--op" && i + 1 < argc) op = argv[++i];
                else if (arg == "--m" && i + 1 < argc) M = std::stoi(argv[++i]);
                else if (arg == "--k" && i + 1 < argc) K = std::stoi(argv[++i]);
                else if (arg == "--n" && i + 1 < argc) N = std::stoi(argv[++i]);
                else if (arg == "--duration" && i + 1 < argc) duration = std::stod(argv[++i]);
                else if (arg == "--csv" && i + 1 < argc) csv_path = argv[++i];
            }

            if (mode == "verify") probe.runVerification();
            else if (mode == "sweep") { probe.runVerification(); probe.runSweep(csv_path); }
            else if (mode == "sustained") probe.runSustained(op, M, K, N, duration);
        } catch (const std::exception& e) {
            std::cerr << "Metal 4.1 Probe Error: " << e.what() << std::endl;
            return 1;
        }
    }
    return 0;
}
