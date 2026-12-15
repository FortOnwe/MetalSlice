#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

struct VariantSpec {
    std::string name;
    ggml_type wtype;
    double bytes_per_weight;
};

static double get_bytes_per_weight(ggml_type t) {
    return (double)ggml_type_size(t) / (double)ggml_blck_size(t);
}

static bool init_tensor_weights(ggml_type t, int64_t K, int64_t N, std::vector<uint8_t>& out_bytes) {
    const size_t row_bytes = ggml_row_size(t, K);
    out_bytes.assign((size_t)N * row_bytes, 0);

    if (t == GGML_TYPE_F16) {
        // Fill with deterministic 1.0 in IEEE fp16 (0x3C00) alternating sign/small magnitude
        uint16_t* p = reinterpret_cast<uint16_t*>(out_bytes.data());
        for (int64_t i = 0; i < K * N; ++i) {
            p[i] = (i & 1) ? 0x3800 : 0x3400; // 0.5 and 0.25
        }
        return true;
    }

    // Prepare one row of deterministic float32 data and quantize row-by-row for speed & validity
    std::vector<float> row_f32((size_t)K);
    for (int64_t j = 0; j < K; ++j) {
        row_f32[j] = 0.05f * std::sin(0.013f * (float)j + 0.1f);
    }
    ggml_quantize_init(t);
    std::vector<uint8_t> one_row(row_bytes);
    size_t qbytes = ggml_quantize_chunk(t, row_f32.data(), one_row.data(), 0, 1, K, nullptr);
    if (qbytes != row_bytes) {
        return false;
    }
    for (int64_t r = 0; r < N; ++r) {
        std::memcpy(out_bytes.data() + (size_t)r * row_bytes, one_row.data(), row_bytes);
    }
    return true;
}

static void run_case(
    ggml_backend_t backend,
    const VariantSpec& spec,
    int64_t K,
    int64_t N,
    int M,
    int ring_size,
    int ops_per_batch,
    const std::string& mode_tag,
    std::ofstream* csv_out
) {
    struct ggml_init_params params = {
        /*.mem_size   =*/ 8 * 1024 * 1024,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    struct ggml_context* ctx = ggml_init(params);
    if (!ctx) {
        std::fprintf(stderr, "ggml_init failed\n");
        return;
    }

    std::vector<struct ggml_tensor*> W(ring_size);
    for (int r = 0; r < ring_size; ++r) {
        W[r] = ggml_new_tensor_2d(ctx, spec.wtype, K, N);
    }
    struct ggml_tensor* X = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);

    struct ggml_cgraph* gf = ggml_new_graph_custom(ctx, ops_per_batch * 4 + 16, false);
    for (int op = 0; op < ops_per_batch; ++op) {
        struct ggml_tensor* Y = ggml_mul_mat(ctx, W[op % ring_size], X);
        if (!ggml_backend_supports_op(backend, Y)) {
            std::printf("[SKIP] %-8s (%s) unsupported by Metal backend\n", spec.name.c_str(), mode_tag.c_str());
            ggml_free(ctx);
            return;
        }
        ggml_build_forward_expand(gf, Y);
    }

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) {
        std::fprintf(stderr, "[ERR] alloc_ctx_tensors failed for %s (%lldx%lld ring=%d)\n",
                     spec.name.c_str(), (long long)K, (long long)N, ring_size);
        ggml_free(ctx);
        return;
    }

    std::vector<uint8_t> w_host;
    if (!init_tensor_weights(spec.wtype, K, N, w_host)) {
        std::fprintf(stderr, "[ERR] quantize failed for %s\n", spec.name.c_str());
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return;
    }
    for (int r = 0; r < ring_size; ++r) {
        ggml_backend_tensor_set(W[r], w_host.data(), 0, w_host.size());
    }

    std::vector<float> x_host((size_t)K * M, 0.01f);
    ggml_backend_tensor_set(X, x_host.data(), 0, x_host.size() * sizeof(float));

    // Warmup 1 full batch (ops_per_batch >= ring_size ensures resident/clocked)
    if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
        std::fprintf(stderr, "[ERR] graph_compute failed during warmup\n");
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return;
    }
    ggml_backend_synchronize(backend);

    // 5 timed batches -> take median & min
    std::vector<double> us_per_op;
    us_per_op.reserve(5);
    for (int t = 0; t < 5; ++t) {
        auto t0 = std::chrono::steady_clock::now();
        enum ggml_status st = ggml_backend_graph_compute(backend, gf);
        ggml_backend_synchronize(backend);
        auto t1 = std::chrono::steady_clock::now();
        if (st != GGML_STATUS_SUCCESS) {
            std::fprintf(stderr, "[ERR] graph_compute failed\n");
            break;
        }
        double elapsed_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        us_per_op.push_back(elapsed_us / (double)ops_per_batch);
    }

    if (!us_per_op.empty()) {
        std::sort(us_per_op.begin(), us_per_op.end());
        double med_us = us_per_op[us_per_op.size() / 2];
        double min_us = us_per_op.front();
        double bytes_moved = (double)K * (double)N * spec.bytes_per_weight
                           + (double)M * (double)K * 4.0
                           + (double)M * (double)N * 4.0;
        double bw_gb_s = (bytes_moved / 1e9) / (med_us / 1e6);
        double flops = 2.0 * (double)M * (double)N * (double)K;
        double tflops = (flops / 1e12) / (med_us / 1e6);
        double pool_mb = ((double)ring_size * (double)K * (double)N * spec.bytes_per_weight) / (1024.0 * 1024.0);

        std::printf("%-10s %-7s K=%-4lld N=%-4lld M=%-3d ring=%-2d pool=%.1fMB med=%.2fus min=%.2fus BW=%.2fGB/s TFLOPS=%.3f\n",
                    mode_tag.c_str(), spec.name.c_str(), (long long)K, (long long)N, M, ring_size, pool_mb,
                    med_us, min_us, bw_gb_s, tflops);
        if (csv_out && csv_out->is_open()) {
            *csv_out << mode_tag << "," << spec.name << "," << K << "," << N << "," << M << ","
                     << ring_size << "," << pool_mb << "," << med_us << "," << min_us << ","
                     << bw_gb_s << "," << tflops << "\n";
        }
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

} // namespace

int main(int argc, char** argv) {
    std::string mode_tag = "tensor_on";
    std::string csv_path = "results/sota_ggml_msweep.csv";
    bool append = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--tag" && i + 1 < argc) mode_tag = argv[++i];
        else if (a == "--csv" && i + 1 < argc) csv_path = argv[++i];
        else if (a == "--append") append = true;
    }

    ggml_backend_load_all_from_path("/opt/homebrew/Cellar/ggml/1.2.0/libexec");
    ggml_backend_t backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
    if (!backend) {
        ggml_backend_load_all();
        backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
    }
    if (!backend) {
        std::fprintf(stderr, "ERROR: Could not initialize ggml GPU Metal backend\n");
        return 1;
    }
    std::printf("ggml backend initialized: %s (%s)\n", ggml_backend_name(backend), mode_tag.c_str());

    std::ofstream csv;
    if (!csv_path.empty()) {
        csv.open(csv_path, append ? std::ios::app : std::ios::trunc);
        if (!append && csv.is_open()) {
            csv << "tag,variant,K,N,M,ring_size,pool_mb,med_us,min_us,bw_gb_s,tflops\n";
        }
    }

    std::vector<VariantSpec> variants = {
        {"f16",   GGML_TYPE_F16,   get_bytes_per_weight(GGML_TYPE_F16)},
        {"q4_0",  GGML_TYPE_Q4_0,  get_bytes_per_weight(GGML_TYPE_Q4_0)},
        {"q4_K",  GGML_TYPE_Q4_K,  get_bytes_per_weight(GGML_TYPE_Q4_K)},
        {"mxfp4", GGML_TYPE_MXFP4, get_bytes_per_weight(GGML_TYPE_MXFP4)},
    };
    const std::vector<int> m_list = {1, 2, 4, 8, 16, 32, 64, 128, 256};

    struct ShapeCfg { int64_t K; int64_t N; int ring; int ops; };
    std::vector<ShapeCfg> shapes = {
        {4608, 4608, 32, 64},
        {8192, 8192, 16, 32},
    };

    for (const auto& s : shapes) {
        for (const auto& v : variants) {
            for (int m : m_list) {
                run_case(backend, v, s.K, s.N, m, s.ring, s.ops, mode_tag, &csv);
            }
        }
    }

    ggml_backend_free(backend);
    return 0;
}
