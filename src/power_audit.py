#!/usr/bin/env python3
"""
Conservation-gated multi-rail energy & GPU DVFS audit for Apple Silicon (M5 Pro).
Simultaneously logs macmon (cpu, gpu, ane, ram, all, sys_power/SMC PSTR, gpu_freq_mhz,
gpu_active_ratio, gpu_temp_avg) with pre/post per-rail idle baselines and enforces
physical conservation & harness fidelity gates.
"""
import csv
import json
import math
import os
import random
import statistics as st
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "results")
MACMON_BIN = os.environ.get("MACMON_BIN", "/opt/homebrew/bin/macmon")
BENCH_BIN = os.path.join(ROOT, "bin", "bench_runner")
STREAM_BIN = os.path.join(ROOT, "bin", "stream_slc_probe")
METAL4_BIN = os.path.join(ROOT, "bin", "metal4_tensor_probe")
MLX_PY = os.path.join(ROOT, ".venv", "bin", "python")
MLX_SCRIPT = os.path.join(ROOT, "src", "sota_mlx_bench.py")

# Apple M5 Pro PMGR GPU voltage-states14 (from `macmon debug`)
M5P_OPP_TABLE = [
    (338, 610), (486, 625), (636, 660), (796, 710), (888, 720),
    (988, 750), (1084, 775), (1182, 805), (1278, 850), (1374, 890),
    (1470, 935), (1578, 1010), (1620, 1050),
]


def interp_gpu_mv(freq_mhz):
    if freq_mhz <= M5P_OPP_TABLE[0][0]:
        return float(M5P_OPP_TABLE[0][1])
    if freq_mhz >= M5P_OPP_TABLE[-1][0]:
        return float(M5P_OPP_TABLE[-1][1])
    for (f0, v0), (f1, v1) in zip(M5P_OPP_TABLE, M5P_OPP_TABLE[1:]):
        if f0 <= freq_mhz <= f1:
            t = (freq_mhz - f0) / float(f1 - f0)
            return v0 + t * (v1 - v0)
    return 0.0


def extract_rails(sample):
    gpu_usage = sample.get("gpu_usage", [0, 0.0])
    gpu_freq = float(sample.get("gpu_freq_mhz") or (gpu_usage[0] if gpu_usage else 0.0))
    return {
        "cpu": float(sample.get("cpu_power", 0.0)),
        "gpu": float(sample.get("gpu_power", 0.0)),
        "ane": float(sample.get("ane_power", 0.0)),
        "ram": float(sample.get("ram_power", 0.0)),
        "all": float(sample.get("all_power", 0.0)),
        "sys": float(sample.get("sys_power", 0.0)),
        "gpu_freq_mhz": gpu_freq,
        "gpu_active_ratio": float(sample.get("gpu_active_ratio", 0.0)),
        "gpu_temp_c": float(sample.get("temp", {}).get("gpu_temp_avg", 0.0)),
    }


def sample_idle(seconds=2.0, interval_ms=250):
    proc = subprocess.Popen(
        [MACMON_BIN, "pipe", "-i", str(interval_ms)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )
    rows = []
    t0 = time.time()
    while time.time() - t0 < seconds:
        line = proc.stdout.readline()
        if line:
            try:
                rows.append(extract_rails(json.loads(line.strip())))
            except Exception:
                pass
    proc.terminate()
    proc.wait()
    valid = rows[1:] if len(rows) > 2 else rows
    if not valid:
        raise RuntimeError("No valid macmon samples during idle window")
    out = {k: st.mean(r[k] for r in valid) for k in valid[0].keys()}
    return out


def load_standalone_bw_lookup():
    lookup = {}
    # 1. STREAM
    sp = os.path.join(RESULTS_DIR, "stream_slc_curve.csv")
    if os.path.exists(sp):
        for r in csv.DictReader(open(sp)):
            if float(r["working_set_mb"]) == 128.0 and r["mode"] == "read":
                lookup[("stream", "read", 0, 1)] = float(r["bw_gb_s"])
    # 2. MetalSlice M=1 sweep (symmetric fp32, fp16, int8, int4)
    p4608 = os.path.join(RESULTS_DIR, "sweep_gpu_timestamps_4608x4608.csv")
    if os.path.exists(p4608):
        for r in csv.DictReader(open(p4608)):
            if r["cache_mode"] == "cold_dram":
                lookup[("metalslice", r["precision"], int(r["group_size"]), 1)] = float(r["effective_bw_gb_s"])
    # 3. MetalSlice affine M-sweep
    paff = os.path.join(RESULTS_DIR, "metalslice_affine_msweep.csv")
    if os.path.exists(paff):
        for r in csv.DictReader(open(paff)):
            if int(r["K"]) == 4608:
                lookup[("metalslice", r["precision"], int(r["group_size"]), int(r["M"]))] = float(r["effective_bw_gb_s"])
    # 4. Metal 4.1 tensor M-sweep
    pm4 = os.path.join(RESULTS_DIR, "metal4_tensor_msweep.csv")
    if os.path.exists(pm4):
        for r in csv.DictReader(open(pm4)):
            if int(r["K"]) == 4608:
                lookup[("metal4", r["op"], 32 if r["op"] != "fp16" else 0, int(r["M"]))] = float(r["effective_bw_gb_s"])
    # 5. MLX SOTA M-sweep
    pmlx = os.path.join(RESULTS_DIR, "sota_mlx_msweep.csv")
    if os.path.exists(pmlx):
        for r in csv.DictReader(open(pmlx)):
            if int(r["K"]) == 4608:
                lookup[("mlx", r["mode"], int(r["group_size"]), int(r["M"]))] = float(r["effective_bw_gb_s"])
    return lookup


def parse_sustained_output(stdout):
    rate = 0.0
    bw = 0.0
    dur = 0.0
    dispatches = 0
    for line in stdout.splitlines():
        if "_COMPLETE:" in line:
            for tok in line.strip().split():
                if tok.startswith("dispatches_per_sec="):
                    rate = float(tok.split("=")[1])
                elif tok.startswith("sustained_bw_gb_s="):
                    bw = float(tok.split("=")[1])
                elif tok.startswith("duration="):
                    dur = float(tok.split("=")[1])
                elif tok.startswith("dispatches="):
                    dispatches = int(tok.split("=")[1])
    return rate, bw, dur, dispatches


def run_trial(cfg, trial_id, order_idx, duration_s=3.5):
    idle_pre = sample_idle(seconds=2.0)

    proc_mon = subprocess.Popen(
        [MACMON_BIN, "pipe", "-i", "250"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )
    t_proc = subprocess.Popen(cfg["cmd"] + [str(duration_s)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    out, err = t_proc.communicate()
    time.sleep(0.25)
    proc_mon.terminate()
    mon_out, _ = proc_mon.communicate()

    if t_proc.returncode != 0:
        raise RuntimeError(f"Benchmark failed for {cfg['label']}: {err}")

    rate, sust_bw, actual_dur, dispatches = parse_sustained_output(out)
    if rate <= 0.0 or dispatches <= 0:
        raise RuntimeError(f"Zero throughput for {cfg['label']}: {out}")

    samples = []
    for line in mon_out.splitlines():
        if line.strip():
            try:
                samples.append(extract_rails(json.loads(line.strip())))
            except Exception:
                pass
    # Discard first 1.0s (4 samples at 250ms) ramp-up
    valid = samples[4:] if len(samples) > 6 else (samples[2:] if len(samples) > 3 else samples)
    if not valid:
        raise RuntimeError(f"No valid macmon active samples for {cfg['label']}")

    act = {k: st.mean(r[k] for r in valid) for k in valid[0].keys()}

    idle_post = sample_idle(seconds=1.5)
    idle_avg = {k: 0.5 * (idle_pre[k] + idle_post[k]) for k in idle_pre.keys()}
    idle_drift_all = abs(idle_post["all"] - idle_pre["all"])
    idle_drift_sys = abs(idle_post["sys"] - idle_pre["sys"])

    d_cpu = max(0.0, act["cpu"] - idle_avg["cpu"])
    d_gpu = max(0.0, act["gpu"] - idle_avg["gpu"])
    d_ane = max(0.0, act["ane"] - idle_avg["ane"])
    d_ram = max(0.0, act["ram"] - idle_avg["ram"])
    d_all = max(0.0, act["all"] - idle_avg["all"])
    d_sys = max(0.0, act["sys"] - idle_avg["sys"])
    reconciled_chip_dram_net = d_cpu + d_gpu + d_ane + d_ram

    # Conservation diagnostics
    all_minus_sum_cga = act["all"] - (act["cpu"] + act["gpu"] + act["ane"])
    reconciled_active = act["cpu"] + act["gpu"] + act["ane"] + act["ram"]
    sys_minus_reconciled = act["sys"] - reconciled_active
    rail_vs_sys_rel_err = ((reconciled_chip_dram_net - d_sys) / d_sys) if d_sys > 0.5 else 0.0

    ops_s = rate
    M = cfg["M"]
    tok_s = ops_s * M

    return {
        "trial": trial_id,
        "order_idx": order_idx,
        "label": cfg["label"],
        "backend": cfg["backend"],
        "format": cfg["format"],
        "group_size": cfg["group_size"],
        "M": M,
        "ops_per_sec": ops_s,
        "tok_per_sec": tok_s,
        "sustained_bw_gb_s": sust_bw,
        "standalone_bw_gb_s": cfg["standalone_bw"],
        "bw_fidelity_pct": ((sust_bw - cfg["standalone_bw"]) / cfg["standalone_bw"] * 100.0) if cfg["standalone_bw"] > 0 else 0.0,
        "idle_all_w": idle_avg["all"],
        "idle_ram_w": idle_avg["ram"],
        "idle_sys_w": idle_avg["sys"],
        "idle_drift_all_w": idle_drift_all,
        "idle_drift_sys_w": idle_drift_sys,
        "act_cpu_w": act["cpu"],
        "act_gpu_w": act["gpu"],
        "act_ane_w": act["ane"],
        "act_ram_w": act["ram"],
        "act_all_w": act["all"],
        "act_sys_w": act["sys"],
        "delta_gpu_w": d_gpu,
        "delta_ram_w": d_ram,
        "delta_chip_dram_w": reconciled_chip_dram_net,
        "delta_sys_w": d_sys,
        "gpu_freq_mhz": act["gpu_freq_mhz"],
        "gpu_mv_est": interp_gpu_mv(act["gpu_freq_mhz"]),
        "gpu_active_ratio": act["gpu_active_ratio"],
        "gpu_temp_c": act["gpu_temp_c"],
        "gpu_only_j_1k_ops": (d_gpu / ops_s) * 1000.0,
        "chip_dram_j_1k_ops": (reconciled_chip_dram_net / ops_s) * 1000.0,
        "sys_net_j_1k_ops": (d_sys / ops_s) * 1000.0,
        "sys_total_j_1k_ops": (act["sys"] / ops_s) * 1000.0,
        "gpu_only_j_1k_tok": (d_gpu / tok_s) * 1000.0,
        "chip_dram_j_1k_tok": (reconciled_chip_dram_net / tok_s) * 1000.0,
        "sys_net_j_1k_tok": (d_sys / tok_s) * 1000.0,
        "sys_total_j_1k_tok": (act["sys"] / tok_s) * 1000.0,
        "all_minus_cga_w": all_minus_sum_cga,
        "sys_minus_reconciled_w": sys_minus_reconciled,
        "rail_vs_sys_rel_err": rail_vs_sys_rel_err,
    }


def main():
    ver = subprocess.check_output([MACMON_BIN, "--version"], text=True).strip()
    print(f"[*] Telemetry binary: {ver}")
    bw_lookup = load_standalone_bw_lookup()

    def sbw(backend, fmt, gs, m):
        return bw_lookup.get((backend, fmt, gs, m), 0.0)

    configs = [
        # Zero-ALU DRAM Floor
        {"label": "STREAM-Read-128MB", "backend": "stream", "format": "read", "group_size": 0, "M": 1,
         "standalone_bw": sbw("stream", "read", 0, 1),
         "cmd": [STREAM_BIN, "--mode", "sustained", "--op", "read", "--size-mb", "128", "--duration"]},
        # MetalSlice SIMD (4608x4608)
        {"label": "MS-SIMD FP32 M=1", "backend": "metalslice", "format": "fp32", "group_size": 0, "M": 1,
         "standalone_bw": sbw("metalslice", "fp32", 0, 1),
         "cmd": [BENCH_BIN, "--mode", "sustained", "--precision", "fp32", "--group-size", "0", "--m", "1", "--k", "4608", "--n", "4608", "--ring-size", "32", "--duration"]},
        {"label": "MS-SIMD FP16 M=1", "backend": "metalslice", "format": "fp16", "group_size": 0, "M": 1,
         "standalone_bw": sbw("metalslice", "fp16", 0, 1),
         "cmd": [BENCH_BIN, "--mode", "sustained", "--precision", "fp16", "--group-size", "0", "--m", "1", "--k", "4608", "--n", "4608", "--ring-size", "32", "--duration"]},
        {"label": "MS-SIMD INT8-G64 M=1", "backend": "metalslice", "format": "int8", "group_size": 64, "M": 1,
         "standalone_bw": sbw("metalslice", "int8", 64, 1),
         "cmd": [BENCH_BIN, "--mode", "sustained", "--precision", "int8", "--group-size", "64", "--m", "1", "--k", "4608", "--n", "4608", "--ring-size", "32", "--duration"]},
        {"label": "MS-SIMD INT4-Sym-G128 M=1", "backend": "metalslice", "format": "int4", "group_size": 128, "M": 1,
         "standalone_bw": sbw("metalslice", "int4", 128, 1),
         "cmd": [BENCH_BIN, "--mode", "sustained", "--precision", "int4", "--group-size", "128", "--m", "1", "--k", "4608", "--n", "4608", "--ring-size", "32", "--duration"]},
        {"label": "MS-SIMD INT4-Aff-G128 M=1", "backend": "metalslice", "format": "int4_affine", "group_size": 128, "M": 1,
         "standalone_bw": sbw("metalslice", "int4_affine", 128, 1),
         "cmd": [BENCH_BIN, "--mode", "sustained", "--precision", "int4_affine", "--group-size", "128", "--m", "1", "--k", "4608", "--n", "4608", "--ring-size", "32", "--duration"]},
        {"label": "MS-SIMD INT4-Aff-G128 M=8", "backend": "metalslice", "format": "int4_affine", "group_size": 128, "M": 8,
         "standalone_bw": sbw("metalslice", "int4_affine", 128, 8),
         "cmd": [BENCH_BIN, "--mode", "sustained", "--precision", "int4_affine", "--group-size", "128", "--m", "8", "--k", "4608", "--n", "4608", "--ring-size", "16", "--duration"]},
        {"label": "MS-SIMD INT4-Aff-G128 M=32", "backend": "metalslice", "format": "int4_affine", "group_size": 128, "M": 32,
         "standalone_bw": sbw("metalslice", "int4_affine", 128, 32),
         "cmd": [BENCH_BIN, "--mode", "sustained", "--precision", "int4_affine", "--group-size", "128", "--m", "32", "--k", "4608", "--n", "4608", "--ring-size", "16", "--duration"]},
        # MLX 0.32.5 SOTA
        {"label": "MLX FP16 M=1", "backend": "mlx", "format": "fp16", "group_size": 0, "M": 1,
         "standalone_bw": sbw("mlx", "fp16", 0, 1),
         "cmd": [MLX_PY, MLX_SCRIPT, "--mode", "sustained", "--format", "fp16", "--m", "1", "--k", "4608", "--n", "4608", "--duration"]},
        {"label": "MLX FP16 M=16", "backend": "mlx", "format": "fp16", "group_size": 0, "M": 16,
         "standalone_bw": sbw("mlx", "fp16", 0, 16),
         "cmd": [MLX_PY, MLX_SCRIPT, "--mode", "sustained", "--format", "fp16", "--m", "16", "--k", "4608", "--n", "4608", "--duration"]},
        {"label": "MLX Aff-INT4-G128 M=1", "backend": "mlx", "format": "affine", "group_size": 128, "M": 1,
         "standalone_bw": sbw("mlx", "affine", 128, 1),
         "cmd": [MLX_PY, MLX_SCRIPT, "--mode", "sustained", "--format", "affine_g128", "--m", "1", "--k", "4608", "--n", "4608", "--duration"]},
        {"label": "MLX Aff-INT4-G128 M=8", "backend": "mlx", "format": "affine", "group_size": 128, "M": 8,
         "standalone_bw": sbw("mlx", "affine", 128, 8),
         "cmd": [MLX_PY, MLX_SCRIPT, "--mode", "sustained", "--format", "affine_g128", "--m", "8", "--k", "4608", "--n", "4608", "--duration"]},
        {"label": "MLX Aff-INT4-G128 M=16", "backend": "mlx", "format": "affine", "group_size": 128, "M": 16,
         "standalone_bw": sbw("mlx", "affine", 128, 16),
         "cmd": [MLX_PY, MLX_SCRIPT, "--mode", "sustained", "--format", "affine_g128", "--m", "16", "--k", "4608", "--n", "4608", "--duration"]},
        {"label": "MLX Aff-INT4-G128 M=32", "backend": "mlx", "format": "affine", "group_size": 128, "M": 32,
         "standalone_bw": sbw("mlx", "affine", 128, 32),
         "cmd": [MLX_PY, MLX_SCRIPT, "--mode", "sustained", "--format", "affine_g128", "--m", "32", "--k", "4608", "--n", "4608", "--duration"]},
        {"label": "MLX MXFP4-G32 M=1", "backend": "mlx", "format": "mxfp4", "group_size": 32, "M": 1,
         "standalone_bw": sbw("mlx", "mxfp4", 32, 1),
         "cmd": [MLX_PY, MLX_SCRIPT, "--mode", "sustained", "--format", "mxfp4", "--m", "1", "--k", "4608", "--n", "4608", "--duration"]},
        {"label": "MLX MXFP4-G32 M=16", "backend": "mlx", "format": "mxfp4", "group_size": 32, "M": 16,
         "standalone_bw": sbw("mlx", "mxfp4", 32, 16),
         "cmd": [MLX_PY, MLX_SCRIPT, "--mode", "sustained", "--format", "mxfp4", "--m", "16", "--k", "4608", "--n", "4608", "--duration"]},
        {"label": "MLX MXFP4-G32 M=32", "backend": "mlx", "format": "mxfp4", "group_size": 32, "M": 32,
         "standalone_bw": sbw("mlx", "mxfp4", 32, 32),
         "cmd": [MLX_PY, MLX_SCRIPT, "--mode", "sustained", "--format", "mxfp4", "--m", "32", "--k", "4608", "--n", "4608", "--duration"]},
        # Metal 4.1 Multi-Plane MTLTensor NAX
        {"label": "M4.1-NAX FP16 M=1", "backend": "metal4", "format": "fp16", "group_size": 0, "M": 1,
         "standalone_bw": sbw("metal4", "fp16", 0, 1),
         "cmd": [METAL4_BIN, "--mode", "sustained", "--op", "fp16", "--m", "1", "--k", "4608", "--n", "4608", "--duration"]},
        {"label": "M4.1-NAX FP16 M=16", "backend": "metal4", "format": "fp16", "group_size": 0, "M": 16,
         "standalone_bw": sbw("metal4", "fp16", 0, 16),
         "cmd": [METAL4_BIN, "--mode", "sustained", "--op", "fp16", "--m", "16", "--k", "4608", "--n", "4608", "--duration"]},
        {"label": "M4.1-NAX FP16 M=64", "backend": "metal4", "format": "fp16", "group_size": 0, "M": 64,
         "standalone_bw": sbw("metal4", "fp16", 0, 64),
         "cmd": [METAL4_BIN, "--mode", "sustained", "--op", "fp16", "--m", "64", "--k", "4608", "--n", "4608", "--duration"]},
        {"label": "M4.1-NAX MXFP4 M=1", "backend": "metal4", "format": "mxfp4", "group_size": 32, "M": 1,
         "standalone_bw": sbw("metal4", "mxfp4", 32, 1),
         "cmd": [METAL4_BIN, "--mode", "sustained", "--op", "mxfp4", "--m", "1", "--k", "4608", "--n", "4608", "--duration"]},
        {"label": "M4.1-NAX MXFP4 M=8", "backend": "metal4", "format": "mxfp4", "group_size": 32, "M": 8,
         "standalone_bw": sbw("metal4", "mxfp4", 32, 8),
         "cmd": [METAL4_BIN, "--mode", "sustained", "--op", "mxfp4", "--m", "8", "--k", "4608", "--n", "4608", "--duration"]},
        {"label": "M4.1-NAX MXFP4 M=16", "backend": "metal4", "format": "mxfp4", "group_size": 32, "M": 16,
         "standalone_bw": sbw("metal4", "mxfp4", 32, 16),
         "cmd": [METAL4_BIN, "--mode", "sustained", "--op", "mxfp4", "--m", "16", "--k", "4608", "--n", "4608", "--duration"]},
        {"label": "M4.1-NAX MXFP4 M=32", "backend": "metal4", "format": "mxfp4", "group_size": 32, "M": 32,
         "standalone_bw": sbw("metal4", "mxfp4", 32, 32),
         "cmd": [METAL4_BIN, "--mode", "sustained", "--op", "mxfp4", "--m", "32", "--k", "4608", "--n", "4608", "--duration"]},
        {"label": "M4.1-NAX MXFP4 M=64", "backend": "metal4", "format": "mxfp4", "group_size": 32, "M": 64,
         "standalone_bw": sbw("metal4", "mxfp4", 32, 64),
         "cmd": [METAL4_BIN, "--mode", "sustained", "--op", "mxfp4", "--m", "64", "--k", "4608", "--n", "4608", "--duration"]},
        {"label": "M4.1-NAX INT4+UE8M0 M=1", "backend": "metal4", "format": "int4_ue8m0", "group_size": 32, "M": 1,
         "standalone_bw": sbw("metal4", "int4_ue8m0", 32, 1),
         "cmd": [METAL4_BIN, "--mode", "sustained", "--op", "int4_ue8m0", "--m", "1", "--k", "4608", "--n", "4608", "--duration"]},
        {"label": "M4.1-NAX INT4+UE8M0 M=16", "backend": "metal4", "format": "int4_ue8m0", "group_size": 32, "M": 16,
         "standalone_bw": sbw("metal4", "int4_ue8m0", 32, 16),
         "cmd": [METAL4_BIN, "--mode", "sustained", "--op", "int4_ue8m0", "--m", "16", "--k", "4608", "--n", "4608", "--duration"]},
        {"label": "M4.1-NAX INT4+UE8M0 M=64", "backend": "metal4", "format": "int4_ue8m0", "group_size": 32, "M": 64,
         "standalone_bw": sbw("metal4", "int4_ue8m0", 32, 64),
         "cmd": [METAL4_BIN, "--mode", "sustained", "--op", "int4_ue8m0", "--m", "64", "--k", "4608", "--n", "4608", "--duration"]},
    ]

    num_trials = 3
    random.seed(20261205)
    trials = []

    print(f"[*] Starting N={num_trials} randomized-order multi-rail energy & DVFS audit ({len(configs)} configs)...")
    for t in range(1, num_trials + 1):
        print(f"\n--- TRIAL {t}/{num_trials} ---")
        order = configs[:]
        random.shuffle(order)
        for idx, cfg in enumerate(order):
            row = run_trial(cfg, t, idx, duration_s=3.5)
            trials.append(row)
            print(
                f"  [{idx+1:2d}/{len(order)}] {row['label']:<26} | {row['ops_per_sec']:8.1f} ops/s | "
                f"GPU={row['act_gpu_w']:5.2f}W ({row['gpu_freq_mhz']:4.0f}MHz) RAM={row['act_ram_w']:5.2f}W "
                f"SYS={row['act_sys_w']:5.2f}W | J/1k_tok: GPU={row['gpu_only_j_1k_tok']:.3f} Chip+RAM={row['chip_dram_j_1k_tok']:.3f} SYS={row['sys_net_j_1k_tok']:.3f}"
            )
            time.sleep(2.5)

    trials_csv = os.path.join(RESULTS_DIR, "power_audit_trials.csv")
    with open(trials_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(trials[0].keys()))
        w.writeheader()
        w.writerows(trials)

    # Aggregate means/SDs and run conservation gates
    summary = []
    num_fields = [
        "ops_per_sec", "tok_per_sec", "sustained_bw_gb_s", "standalone_bw_gb_s", "bw_fidelity_pct",
        "idle_all_w", "idle_ram_w", "idle_sys_w", "idle_drift_all_w", "idle_drift_sys_w",
        "act_cpu_w", "act_gpu_w", "act_ane_w", "act_ram_w", "act_all_w", "act_sys_w",
        "delta_gpu_w", "delta_ram_w", "delta_chip_dram_w", "delta_sys_w",
        "gpu_freq_mhz", "gpu_mv_est", "gpu_active_ratio", "gpu_temp_c",
        "gpu_only_j_1k_ops", "chip_dram_j_1k_ops", "sys_net_j_1k_ops", "sys_total_j_1k_ops",
        "gpu_only_j_1k_tok", "chip_dram_j_1k_tok", "sys_net_j_1k_tok", "sys_total_j_1k_tok",
        "all_minus_cga_w", "sys_minus_reconciled_w", "rail_vs_sys_rel_err"
    ]
    for cfg in configs:
        sub = [r for r in trials if r["label"] == cfg["label"]]
        rec = {
            "label": cfg["label"],
            "backend": cfg["backend"],
            "format": cfg["format"],
            "group_size": cfg["group_size"],
            "M": cfg["M"],
            "trials": num_trials,
        }
        for k in num_fields:
            vals = [r[k] for r in sub]
            rec[f"{k}_mean"] = round(st.mean(vals), 4)
            rec[f"{k}_std"] = round(st.stdev(vals) if len(vals) > 1 else 0.0, 4)
        summary.append(rec)

    rec_csv = os.path.join(RESULTS_DIR, "power_audit_reconciled.csv")
    with open(rec_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)

    # Conservation gate evaluation
    idle_alls = [r["idle_all_w"] for r in trials]
    idle_syss = [r["idle_sys_w"] for r in trials]
    max_all_cga_diff = max(abs(r["all_minus_cga_w"]) for r in trials)
    all_le_sys_violations = sum(1 for r in trials if r["act_all_w"] > r["act_sys_w"] + 0.05)
    max_drift_all = max(r["idle_drift_all_w"] for r in trials)
    max_drift_sys = max(r["idle_drift_sys_w"] for r in trials)
    med_rail_err_pct = st.median(abs(r["rail_vs_sys_rel_err"]) * 100.0 for r in trials)

    stats = {
        "macmon_version": ver,
        "num_trials": num_trials,
        "num_configs": len(configs),
        "gates": {
            "idle_all_sigma_w": round(st.stdev(idle_alls), 4),
            "idle_all_range_w": [round(min(idle_alls), 3), round(max(idle_alls), 3)],
            "idle_sys_sigma_w": round(st.stdev(idle_syss), 4),
            "idle_sys_range_w": [round(min(idle_syss), 3), round(max(idle_syss), 3)],
            "max_per_run_idle_drift_all_w": round(max_drift_all, 4),
            "max_per_run_idle_drift_sys_w": round(max_drift_sys, 4),
            "max_abs_all_minus_cpu_gpu_ane_w": round(max_all_cga_diff, 6),
            "all_power_excludes_ram_confirmed": max_all_cga_diff < 1e-3,
            "all_le_sys_violations": all_le_sys_violations,
            "median_abs_rail_vs_sys_rel_err_pct": round(med_rail_err_pct, 2),
        },
        "summary": summary,
    }
    stats_json = os.path.join(RESULTS_DIR, "power_audit_stats.json")
    with open(stats_json, "w") as f:
        json.dump(stats, f, indent=2)

    print("\n" + "=" * 95)
    print(" CONSERVATION & STABILITY GATE REPORT")
    print("=" * 95)
    print(json.dumps(stats["gates"], indent=2))
    print(f"\nSaved: {trials_csv}\nSaved: {rec_csv}\nSaved: {stats_json}")


if __name__ == "__main__":
    main()
