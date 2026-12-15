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
#include <cstring>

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

class StreamProbe {
private:
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> pso_read;
    id<MTLComputePipelineState> pso_copy;

public:
    StreamProbe() {
        device = MTLCreateSystemDefaultDevice();
        if (!device) throw std::runtime_error("No Metal device found");
        queue = [device newCommandQueue];

        NSString *metalPath = @"src/stream_kernels.metal";
        if (![[NSFileManager defaultManager] fileExistsAtPath:metalPath]) {
            NSString *execDir = [[[NSProcessInfo processInfo] arguments][0] stringByDeletingLastPathComponent];
            NSString *relPath = [execDir stringByAppendingPathComponent:@"../src/stream_kernels.metal"];
            if ([[NSFileManager defaultManager] fileExistsAtPath:relPath]) metalPath = relPath;
        }
        NSError *error = nil;
        NSString *src = [NSString stringWithContentsOfFile:metalPath encoding:NSUTF8StringEncoding error:&error];
        if (error || !src) throw std::runtime_error("Failed to load stream_kernels.metal");

        MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
        id<MTLLibrary> lib = [device newLibraryWithSource:src options:opts error:&error];
        if (error || !lib) throw std::runtime_error("Failed to compile stream_kernels.metal");

        pso_read = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"stream_read_f4"] error:&error];
        pso_copy = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"stream_copy_f4"] error:&error];
        if (!pso_read || !pso_copy) throw std::runtime_error("Failed to create STREAM pipelines");
    }

    struct SweepRow {
        double size_mb;
        std::string mode;
        double median_us;
        double stddev_us;
        double bw_gb_s;
    };

    SweepRow measureBuffer(double size_mb, const std::string& mode, uint32_t batch_size = 32, uint32_t num_batches = 25) {
        size_t bytes = (size_t)std::llround(size_mb * 1024.0 * 1024.0);
        bytes = (bytes / 64) * 64;
        if (bytes < 64) bytes = 64;
        uint32_t num_vec4 = (uint32_t)(bytes / 16);

        id<MTLBuffer> buf_src = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        fill_buffer_deterministic([buf_src contents], bytes, 0xCAFEBABEULL + bytes);

        const uint32_t tg_threads = 256;
        uint32_t num_tgs = std::min<uint32_t>(4096, std::max<uint32_t>(64, (num_vec4 + tg_threads * 4 - 1) / (tg_threads * 4)));
        MTLSize grid = MTLSizeMake(num_tgs, 1, 1);
        MTLSize tg = MTLSizeMake(tg_threads, 1, 1);

        id<MTLBuffer> buf_dst = nil;
        if (mode == "read") {
            buf_dst = [device newBufferWithLength:num_tgs * sizeof(float) options:MTLResourceStorageModeShared];
        } else {
            buf_dst = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
            fill_buffer_deterministic([buf_dst contents], bytes, 0xDEADBEEFULL + bytes);
        }

        id<MTLComputePipelineState> pso = (mode == "read") ? pso_read : pso_copy;

        // Warmup (16 dispatches)
        {
            id<MTLCommandBuffer> cmd = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:pso];
            for (uint32_t d = 0; d < 16; ++d) {
                [enc setBuffer:buf_src offset:0 atIndex:0];
                [enc setBuffer:buf_dst offset:0 atIndex:1];
                [enc setBytes:&num_vec4 length:sizeof(uint32_t) atIndex:2];
                [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
            }
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
        }

        uint32_t eff_batch = (size_mb < 2.0) ? 256 : (size_mb < 8.0 ? 128 : batch_size);

        std::vector<double> samples_us;
        samples_us.reserve(num_batches);
        for (uint32_t b = 0; b < num_batches; ++b) {
            id<MTLCommandBuffer> cmd = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:pso];
            for (uint32_t d = 0; d < eff_batch; ++d) {
                [enc setBuffer:buf_src offset:0 atIndex:0];
                [enc setBuffer:buf_dst offset:0 atIndex:1];
                [enc setBytes:&num_vec4 length:sizeof(uint32_t) atIndex:2];
                [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
            }
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];

            double dur_s = [cmd GPUEndTime] - [cmd GPUStartTime];
            samples_us.push_back((dur_s / (double)eff_batch) * 1e6);
        }

        std::sort(samples_us.begin(), samples_us.end());
        double median_us = samples_us[samples_us.size() / 2];
        double mean_us = 0.0;
        for (double v : samples_us) mean_us += v;
        mean_us /= samples_us.size();
        double var = 0.0;
        for (double v : samples_us) var += (v - mean_us) * (v - mean_us);
        double std_us = std::sqrt(var / std::max<size_t>(1, samples_us.size() - 1));

        double total_bytes = (mode == "read") ? (double)bytes : (2.0 * (double)bytes);
        double bw = (total_bytes / (median_us * 1e-6)) / 1e9;
        return {size_mb, mode, median_us, std_us, bw};
    }

    void runSweep(const std::string& csv_path) {
        std::vector<double> sizes_mb = {
            0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 16.0, 20.0,
            22.0, 24.0, 26.0, 28.0, 32.0, 40.0, 48.0, 64.0, 96.0, 128.0
        };

        std::ofstream f(csv_path);
        f << "size_mb,working_set_mb,mode,median_us,stddev_us,bw_gb_s\n";

        std::cout << "\n==========================================================================" << std::endl;
        std::cout << " [STREAM & SLC PROBE] Pure Coalesced float4 Read & Copy (0.25 -> 128 MB)" << std::endl;
        std::cout << "==========================================================================" << std::endl;

        for (double sz : sizes_mb) {
            auto r_read = measureBuffer(sz, "read");
            auto r_copy = measureBuffer(sz / 2.0, "copy");

            f << std::fixed << std::setprecision(4)
              << sz << "," << sz << ",read," << r_read.median_us << "," << r_read.stddev_us << "," << r_read.bw_gb_s << "\n"
              << (sz / 2.0) << "," << sz << ",copy," << r_copy.median_us << "," << r_copy.stddev_us << "," << r_copy.bw_gb_s << "\n";

            std::cout << std::fixed
                      << "WorkingSet=" << std::setw(6) << std::setprecision(2) << sz << " MB | "
                      << "READ: " << std::setw(7) << std::setprecision(1) << r_read.bw_gb_s << " GB/s (" << std::setw(6) << r_read.median_us << " us) | "
                      << "COPY: " << std::setw(7) << r_copy.bw_gb_s << " GB/s (" << std::setw(6) << r_copy.median_us << " us)"
                      << std::endl;
        }
        std::cout << "\nSaved STREAM/SLC sweep to: " << csv_path << std::endl;
    }

    void runSustained(const std::string& mode, double size_mb, double duration_s) {
        size_t bytes = (size_t)std::llround(size_mb * 1024.0 * 1024.0);
        bytes = (bytes / 64) * 64;
        uint32_t num_vec4 = (uint32_t)(bytes / 16);

        id<MTLBuffer> buf_src = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        fill_buffer_deterministic([buf_src contents], bytes, 0x12345678ULL);

        const uint32_t tg_threads = 256;
        uint32_t num_tgs = std::min<uint32_t>(4096, (num_vec4 + tg_threads * 4 - 1) / (tg_threads * 4));
        MTLSize grid = MTLSizeMake(num_tgs, 1, 1);
        MTLSize tg = MTLSizeMake(tg_threads, 1, 1);

        id<MTLBuffer> buf_dst = (mode == "read")
            ? [device newBufferWithLength:num_tgs * sizeof(float) options:MTLResourceStorageModeShared]
            : [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (mode == "copy") fill_buffer_deterministic([buf_dst contents], bytes, 0x87654321ULL);

        id<MTLComputePipelineState> pso = (mode == "read") ? pso_read : pso_copy;
        const uint32_t batch_size = 16;

        dispatch_semaphore_t inflight = dispatch_semaphore_create(3);

        auto start = std::chrono::steady_clock::now();
        uint64_t total_dispatches = 0;
        id<MTLCommandBuffer> last_cmd = nil;

        while (true) {
            dispatch_semaphore_wait(inflight, DISPATCH_TIME_FOREVER);
            id<MTLCommandBuffer> cmd = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:pso];
            for (uint32_t d = 0; d < batch_size; ++d) {
                [enc setBuffer:buf_src offset:0 atIndex:0];
                [enc setBuffer:buf_dst offset:0 atIndex:1];
                [enc setBytes:&num_vec4 length:sizeof(uint32_t) atIndex:2];
                [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
            }
            [enc endEncoding];
            [cmd addCompletedHandler:^(id<MTLCommandBuffer> cb) {
                dispatch_semaphore_signal(inflight);
            }];
            [cmd commit];
            last_cmd = cmd;
            total_dispatches += batch_size;

            double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            if (elapsed >= duration_s) break;
        }
        if (last_cmd) [last_cmd waitUntilCompleted];
        // Drain remaining in-flight slots cleanly
        for (int s = 0; s < 3; ++s) dispatch_semaphore_wait(inflight, DISPATCH_TIME_FOREVER);
        for (int s = 0; s < 3; ++s) dispatch_semaphore_signal(inflight);

        double actual_dur = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        double bytes_per_dispatch = (mode == "read") ? (double)bytes : (2.0 * (double)bytes);
        double eff_bw = ((double)total_dispatches * bytes_per_dispatch / actual_dur) / 1e9;
        std::cout << "SUSTAINED_STREAM_COMPLETE: mode=" << mode
                  << " size_mb=" << size_mb
                  << " dispatches=" << total_dispatches
                  << " duration=" << actual_dur
                  << " dispatches_per_sec=" << ((double)total_dispatches / actual_dur)
                  << " sustained_bw_gb_s=" << eff_bw << std::endl;
    }
};

int main(int argc, const char* argv[]) {
    @autoreleasepool {
        try {
            StreamProbe probe;
            std::string mode = "sweep";
            std::string stream_op = "read";
            double size_mb = 128.0;
            double duration = 4.0;
            std::string csv_path = "results/stream_slc_curve.csv";

            for (int i = 1; i < argc; ++i) {
                std::string arg = argv[i];
                if (arg == "--mode" && i + 1 < argc) mode = argv[++i];
                else if (arg == "--op" && i + 1 < argc) stream_op = argv[++i];
                else if (arg == "--size-mb" && i + 1 < argc) size_mb = std::stod(argv[++i]);
                else if (arg == "--duration" && i + 1 < argc) duration = std::stod(argv[++i]);
                else if (arg == "--csv" && i + 1 < argc) csv_path = argv[++i];
            }

            if (mode == "sweep") probe.runSweep(csv_path);
            else if (mode == "sustained") probe.runSustained(stream_op, size_mb, duration);
        } catch (const std::exception& e) {
            std::cerr << "STREAM Probe Error: " << e.what() << std::endl;
            return 1;
        }
    }
    return 0;
}
