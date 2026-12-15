#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <iostream>
#include <fstream>
#include <vector>
#include <string>

static void dumpPipeline(
    id<MTLDevice> device,
    id<MTLLibrary> lib,
    NSString* name,
    bool is_m4,
    id<MTL4Compiler> compiler,
    std::ostream& os)
{
    NSError *err = nil;
    id<MTLComputePipelineState> pso = nil;
    MTLComputePipelineReflection *refl = nil;

    if (is_m4) {
        MTL4LibraryFunctionDescriptor *fn = [[MTL4LibraryFunctionDescriptor alloc] init];
        fn.library = lib;
        fn.name = name;
        MTL4ComputePipelineDescriptor *pd = [[MTL4ComputePipelineDescriptor alloc] init];
        pd.computeFunctionDescriptor = fn;
        pd.requiredThreadsPerThreadgroup = MTLSizeMake(128, 1, 1);
        pso = [compiler newComputePipelineStateWithDescriptor:pd compilerTaskOptions:nil error:&err];
    } else {
        id<MTLFunction> fn = [lib newFunctionWithName:name];
        if (!fn) {
            os << "| `" << [name UTF8String] << "` | MISSING | - | - | - | - |\n";
            return;
        }
        MTLComputePipelineDescriptor *pd = [[MTLComputePipelineDescriptor alloc] init];
        pd.computeFunction = fn;
        pso = [device newComputePipelineStateWithDescriptor:pd
                                                    options:MTLPipelineOptionBindingInfo | MTLPipelineOptionBufferTypeInfo
                                                 reflection:&refl
                                                      error:&err];
    }

    if (!pso || err) {
        os << "| `" << [name UTF8String] << "` | ERROR | - | - | - | "
           << (err ? [[err localizedDescription] UTF8String] : "nil") << " |\n";
        return;
    }

    NSUInteger arg_cnt = refl ? refl.bindings.count : 0;
    os << "| `" << [name UTF8String] << "` | `" << (is_m4 ? "MTL4.1" : "MTL3") << "` | "
       << [pso maxTotalThreadsPerThreadgroup] << " | "
       << [pso threadExecutionWidth] << " | "
       << [pso staticThreadgroupMemoryLength] << " | "
       << (is_m4 ? "N/A (MTL4)" : std::to_string(arg_cnt)) << " |\n";
}

int main() {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            std::cerr << "No Metal device found\n";
            return 1;
        }

        std::ofstream os("results/hardware_witness_audit.md");
        os << "# Metal Runtime Hardware Witnesses & Device Capabilities (`Apple M5 Pro`)\n\n";
        os << "## 1. MTLDevice Capabilities\n";
        os << "- **Device Name:** `" << [[device name] UTF8String] << "`\n";
        os << "- **Has Unified Memory:** `" << ([device hasUnifiedMemory] ? "true" : "false") << "`\n";
        os << "- **Recommended Max Working Set:** `" << ([device recommendedMaxWorkingSetSize] / (1024.0 * 1024.0 * 1024.0)) << " GB`\n";
        os << "- **Max Buffer Length:** `" << ([device maxBufferLength] / (1024.0 * 1024.0 * 1024.0)) << " GB`\n";
        os << "- **Max Threadgroup Memory:** `" << [device maxThreadgroupMemoryLength] << " B`\n";
        os << "- **Supports GPU Families:** "
           << "Apple8=" << ([device supportsFamily:MTLGPUFamilyApple8] ? "YES" : "NO")
           << ", Apple9=" << ([device supportsFamily:MTLGPUFamilyApple9] ? "YES" : "NO")
           << ", Apple10=" << ([device supportsFamily:MTLGPUFamilyApple10] ? "YES" : "NO")
           << ", Metal3=" << ([device supportsFamily:MTLGPUFamilyMetal3] ? "YES" : "NO")
           << ", Metal4=" << ([device supportsFamily:MTLGPUFamilyMetal4] ? "YES" : "NO") << "\n\n";

        os << "## 2. Exposed Metal Counter Sets\n";
        NSArray<id<MTLCounterSet>> *csets = [device counterSets];
        if (!csets || csets.count == 0) {
            os << "- None exposed in unprivileged device query.\n\n";
        } else {
            for (id<MTLCounterSet> cs in csets) {
                os << "- CounterSet: `" << [[cs name] UTF8String] << "` (" << cs.counters.count << " counters): ";
                for (NSUInteger i = 0; i < cs.counters.count; ++i) {
                    if (i > 0) os << ", ";
                    os << "`" << [[cs.counters[i] name] UTF8String] << "`";
                }
                os << "\n";
            }
            os << "\n";
        }

        NSError *err = nil;
        NSString *src3 = [NSString stringWithContentsOfFile:@"src/kernels.metal" encoding:NSUTF8StringEncoding error:&err];
        id<MTLLibrary> lib3 = [device newLibraryWithSource:src3 options:[[MTLCompileOptions alloc] init] error:&err];

        MTL4CompilerDescriptor *cd = [[MTL4CompilerDescriptor alloc] init];
        id<MTL4Compiler> compiler = [device newCompilerWithDescriptor:cd error:&err];
        MTL4LibraryDescriptor *ld4 = [[MTL4LibraryDescriptor alloc] init];
        ld4.source = [NSString stringWithContentsOfFile:@"src/metal4_kernels.metal" encoding:NSUTF8StringEncoding error:&err];
        MTLCompileOptions *opt4 = [[MTLCompileOptions alloc] init];
        opt4.languageVersion = MTLLanguageVersion4_1;
        ld4.options = opt4;
        id<MTLLibrary> lib4 = [compiler newLibraryWithDescriptor:ld4 error:&err];

        os << "## 3. Compute Pipeline Introspection (Occupancy Bounds & Static TG Memory)\n\n";
        os << "| Kernel Name | Standard | `maxTotalThreadsPerTG` | `threadExecutionWidth` | `staticTGMem (B)` | Reflected Bindings |\n";
        os << "| :--- | :--- | ---: | ---: | ---: | ---: |\n";

        NSArray<NSString*> *k3 = @[
            @"gemv_fp32", @"gemv_fp16", @"gemm_fp16_m", @"gemv_int8", @"gemv_int4",
            @"gemv_int4_1row_G64", @"gemv_int4_1row_G72", @"gemv_int4_1row_G96", @"gemv_int4_1row_G128", @"gemv_int4_1row_G256",
            @"gemv_int4_4row_G64", @"gemv_int4_4row_G72", @"gemv_int4_4row_G96", @"gemv_int4_4row_G128", @"gemv_int4_4row_G256",
            @"gemm_int4_affine_m_G64", @"gemm_int4_affine_m_G128"
        ];
        for (NSString* name in k3) dumpPipeline(device, lib3, name, false, compiler, os);

        NSArray<NSString*> *k4 = @[
            @"matmul_m4_fp16_16x64", @"matmul_m4_fp16_64x64",
            @"matmul_m41_mxfp4_16x64", @"matmul_m41_mxfp4_64x64",
            @"matmul_m41_int4_ue8m0_16x64", @"matmul_m41_int4_ue8m0_64x64"
        ];
        for (NSString* name in k4) dumpPipeline(device, lib4, name, true, compiler, os);

        os << "\n## 4. Apple M5 Pro GPU Operating Performance Points (`AppleARMIODevice/pmgr voltage-states14`)\n\n";
        os << "From `macmon debug` hardware PMGR table (13 active P-states + idle state 0):\n\n";
        os << "| P-State | Frequency (MHz) | Core Voltage (mV) | SRAM Voltage (mV) | Relative $V^2 f$ vs. 338 MHz |\n";
        os << "| ---: | ---: | ---: | ---: | ---: |\n";
        const int freqs[] = {338, 486, 636, 796, 888, 988, 1084, 1182, 1278, 1374, 1470, 1578, 1620};
        const int volts[] = {610, 625, 660, 710, 720, 750, 775, 805, 850, 890, 935, 1010, 1050};
        const int sram_v[] = {775, 775, 775, 775, 775, 775, 775, 805, 850, 890, 935, 1010, 1050};
        double base_v2f = 610.0 * 610.0 * 338.0;
        for (int i = 0; i < 13; ++i) {
            double v2f = (double)volts[i] * (double)volts[i] * (double)freqs[i] / base_v2f;
            os << "| " << (i + 1) << " | " << freqs[i] << " | " << volts[i] << " | " << sram_v[i] << " | " << v2f << "x |\n";
        }

        std::cout << "Saved hardware witness audit to results/hardware_witness_audit.md" << std::endl;
    }
    return 0;
}
