#!/usr/bin/env python3
"""Cold-DRAM & Warm-SLC SOTA baseline harness for Apple MLX (0.32.x) on M5 Pro."""
import argparse
import csv
import os
import statistics as st
import time
import mlx.core as mx


def make_weight_ring(mode, gs, K, N, ring_size):
    ring = []
    # Deterministic bit-entropy non-zero weights generated via pseudo-random integer seed
    mx.random.seed(20261205)
    for _ in range(ring_size):
        if mode == "fp16":
            w = mx.random.normal((N, K), dtype=mx.float16) * mx.array(0.1, dtype=mx.float16)
            ring.append(w)
        elif mode == "affine":
            w = mx.random.normal((N, K), dtype=mx.float16) * mx.array(0.1, dtype=mx.float16)
            wq, scales, biases = mx.quantize(w, group_size=gs, bits=4, mode="affine")
            ring.append((wq, scales, biases))
        else:  # mxfp4 or nvfp4
            w = mx.random.normal((N, K), dtype=mx.float16) * mx.array(0.1, dtype=mx.float16)
            wq, scales = mx.quantize(w, group_size=gs, bits=4, mode=mode)
            ring.append((wq, scales))
    # Materialize every matrix on GPU before timing
    flat = []
    for item in ring:
        if isinstance(item, tuple):
            flat.extend(item)
        else:
            flat.append(item)
    mx.eval(*flat)
    return ring


def op_bytes(mode, gs, M, K, N):
    if mode == "fp16":
        mat = N * K * 2
    elif mode == "affine":
        mat = N * (K // 2) + N * (K // gs) * 4
    else:  # mxfp4 / nvfp4: 1-byte scales
        mat = N * (K // 2) + N * (K // gs) * 1
    return mat + M * K * 2 + M * N * 2


def dispatch_one(mode, gs, x, item):
    if mode == "fp16":
        return mx.matmul(x, item.T)
    elif mode == "affine":
        wq, scales, biases = item
        return mx.quantized_matmul(x, wq, scales, biases, transpose=True, group_size=gs, bits=4, mode="affine")
    else:
        wq, scales = item
        return mx.quantized_matmul(x, wq, scales, None, transpose=True, group_size=gs, bits=4, mode=mode)


def benchmark_config(mode, gs, M, K, N, ring_size, cold_dram, batch_size=32, num_batches=25):
    ring = make_weight_ring(mode, gs, K, N, ring_size if cold_dram else 1)
    x = mx.random.normal((M, K), dtype=mx.float16) * mx.array(0.1, dtype=mx.float16)
    mx.eval(x)

    rlen = len(ring)
    # Warmup 16 ops
    wouts = [dispatch_one(mode, gs, x, ring[i % rlen]) for i in range(16)]
    mx.eval(*wouts)

    eff_batch = 8 if M >= 64 else (16 if M >= 8 else batch_size)
    samples_us = []
    cursor = 0
    for _ in range(num_batches):
        t0 = time.perf_counter()
        outs = [dispatch_one(mode, gs, x, ring[(cursor + i) % rlen]) for i in range(eff_batch)]
        mx.eval(*outs)
        t1 = time.perf_counter()
        cursor = (cursor + eff_batch) % rlen
        samples_us.append(((t1 - t0) / eff_batch) * 1e6)

    med = st.median(samples_us)
    sd = st.stdev(samples_us) if len(samples_us) > 1 else 0.0
    total_b = op_bytes(mode, gs, M, K, N)
    bw = (total_b / (med * 1e-6)) / 1e9
    gflops = ((2.0 * M * N * K) / (med * 1e-6)) / 1e9
    return {
        "backend": "mlx",
        "mlx_version": mx.__version__,
        "format": f"{mode}_G{gs}" if gs > 0 else mode,
        "mode": mode,
        "group_size": gs,
        "cache_mode": "cold_dram" if cold_dram else "warm_slc",
        "M": M,
        "K": K,
        "N": N,
        "batch_size": eff_batch,
        "median_us": round(med, 3),
        "stddev_us": round(sd, 3),
        "effective_bw_gb_s": round(bw, 3),
        "gflops": round(gflops, 3),
        "tflops": round(gflops / 1000.0, 4),
    }


def run_sustained(fmt, M, K, N, duration_s):
    if fmt == "fp16":
        mode, gs = "fp16", 0
    elif fmt == "affine_g64":
        mode, gs = "affine", 64
    elif fmt == "affine_g128":
        mode, gs = "affine", 128
    elif fmt == "mxfp4":
        mode, gs = "mxfp4", 32
    elif fmt == "nvfp4":
        mode, gs = "nvfp4", 16
    else:
        raise ValueError(f"Unknown format: {fmt}")

    ring_size = 8 if K >= 8192 else 32
    ring = make_weight_ring(mode, gs, K, N, ring_size)
    x = mx.random.normal((M, K), dtype=mx.float16) * mx.array(0.1, dtype=mx.float16)
    mx.eval(x)

    # Warmup
    wouts = [dispatch_one(mode, gs, x, ring[i % ring_size]) for i in range(16)]
    mx.eval(*wouts)

    batch = 48 if M >= 32 else 192
    # Async pipeline: queue next batch while current batch evaluates via async_eval
    total_dispatches = 0
    cursor = 0
    start = time.perf_counter()
    prev_outs = None

    while True:
        outs = [dispatch_one(mode, gs, x, ring[(cursor + i) % ring_size]) for i in range(batch)]
        mx.async_eval(*outs)
        if prev_outs is not None:
            mx.eval(*prev_outs)
        prev_outs = outs
        cursor = (cursor + batch) % ring_size
        total_dispatches += batch
        if (time.perf_counter() - start) >= duration_s:
            break

    if prev_outs is not None:
        mx.eval(*prev_outs)
    actual_dur = time.perf_counter() - start
    rate = total_dispatches / actual_dur
    total_b = op_bytes(mode, gs, M, K, N)
    sust_bw = (rate * total_b) / 1e9
    print(
        f"SUSTAINED_MLX_COMPLETE: format={fmt} M={M} dispatches={total_dispatches} "
        f"duration={actual_dur:.4f} dispatches_per_sec={rate:.2f} sustained_bw_gb_s={sust_bw:.2f}"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["sweep", "sustained"], default="sweep")
    parser.add_argument("--format", default="affine_g128")
    parser.add_argument("--m", type=int, default=1)
    parser.add_argument("--k", type=int, default=4608)
    parser.add_argument("--n", type=int, default=4608)
    parser.add_argument("--duration", type=float, default=4.0)
    parser.add_argument("--csv", default="results/sota_mlx_msweep.csv")
    args = parser.parse_args()

    if args.mode == "sustained":
        run_sustained(args.format, args.m, args.k, args.n, args.duration)
        return

    configs = [
        ("fp16", 0),
        ("affine", 64),
        ("affine", 128),
        ("mxfp4", 32),
        ("nvfp4", 16),
    ]
    m_vals = [1, 2, 4, 8, 16, 32, 64, 128, 256]
    shapes = [(4608, 4608), (8192, 8192)]
    rows = []

    print("=" * 80)
    print(f" [SOTA MLX {mx.__version__}] Cold-DRAM Rotating Ring Pool M-Sweep")
    print("=" * 80)
    for k_dim, n_dim in shapes:
        rs = 8 if k_dim == 8192 else 16
        for mode, gs in configs:
            for m in m_vals:
                r = benchmark_config(mode, gs, m, k_dim, n_dim, rs, True)
                rows.append(r)
                print(
                    f"{k_dim}x{n_dim} {r['format']:<12} M={m:3d} | "
                    f"{r['median_us']:7.2f} us | BW={r['effective_bw_gb_s']:6.2f} GB/s | {r['tflops']:6.2f} TFLOPS"
                )

    with open(args.csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved MLX SOTA sweep to: {args.csv}")


if __name__ == "__main__":
    main()
