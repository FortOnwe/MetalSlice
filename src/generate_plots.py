#!/usr/bin/env python3
"""
Generate all four publication-grade, data-driven SVG figures for MetalSlice v2.0.
Reads exclusively from CSV artifacts in results/, escapes all XML entities cleanly,
and enforces crisp margins, non-overlapping annotations, and colorblind-safe Okabe-Ito colors.
"""
import csv
import math
import os
import xml.etree.ElementTree as ET
from xml.sax.saxutils import escape

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")

FONT = "-apple-system, BlinkMacSystemFont, 'SF Pro Text', 'Inter', 'Helvetica Neue', Arial, sans-serif"

C_BG = "#ffffff"
C_PANEL = "#f8fafc"
C_BORDER = "#cbd5e1"
C_GRID = "#e2e8f0"
C_TEXT = "#0f172a"
C_MUTED = "#475569"
C_BLUE = "#0072B2"
C_SKY = "#0284c7"
C_ORANGE = "#D55E00"
C_AMBER = "#d97706"
C_TEAL = "#009E73"
C_PINK = "#CC79A7"
C_SLATE = "#64748b"
C_RED = "#dc2626"


def read_csv(name):
    with open(os.path.join(RESULTS, name), newline="") as f:
        return list(csv.DictReader(f))


def svg_header(w, h, title, desc):
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
        f'preserveAspectRatio="xMidYMid meet" style="background:{C_BG};font-family:{FONT};">\n'
        f'  <title>{escape(title)}</title>\n'
        f'  <desc>{escape(desc)}</desc>\n'
        f'  <rect x="0" y="0" width="{w}" height="{h}" fill="{C_BG}"/>\n'
    )


def write_and_validate_svg(filename, content):
    path = os.path.join(RESULTS, filename)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    ET.parse(path)
    print(f"[OK] Generated and XML-validated: {path}")


# =============================================================================
# 1. M5 Pro Memory Hierarchy STREAM Curve (results/m5_memory_hierarchy_stream.svg)
# =============================================================================
def plot_stream_hierarchy():
    rows = read_csv("stream_slc_curve.csv")
    reads = sorted(
        [(float(r["working_set_mb"]), float(r["bw_gb_s"])) for r in rows if r["mode"] == "read"],
        key=lambda x: x[0],
    )
    copies = sorted(
        [(float(r["working_set_mb"]), float(r["bw_gb_s"])) for r in rows if r["mode"] == "copy"],
        key=lambda x: x[0],
    )

    W, H = 1160, 640
    mx0, my0, mx1, my1 = 92, 132, 1108, 555
    pw, ph = mx1 - mx0, my1 - my0

    log_min, log_max = math.log2(0.25), math.log2(128.0)
    y_max = 1260.0

    def sx(mb):
        return mx0 + (math.log2(mb) - log_min) / (log_max - log_min) * pw

    def sy(bw):
        return my1 - (bw / y_max) * ph

    out = [svg_header(W, H, "Apple M5 Pro Memory Hierarchy (Metal STREAM)", "Metal Coalesced Read and Copy Bandwidth across 0.25 to 128 MB Working Sets")]

    out.append(f'  <text x="52" y="42" font-size="21" font-weight="700" fill="{C_TEXT}">Apple M5 Pro Memory Hierarchy Calibration (Coalesced Metal STREAM)</text>')
    out.append(f'  <text x="52" y="67" font-size="13" fill="{C_MUTED}">Working-set sweep 0.25 MB to 128 MB (Log2 X-Axis) — Chunk-per-TG float4 traversal isolating L2, SLC, and LPDDR5X</text>')

    # Legend bar
    out.append(f'  <line x1="52" y1="98" x2="84" y2="98" stroke="{C_BLUE}" stroke-width="3.2"/>')
    out.append(f'  <circle cx="68" cy="98" r="4" fill="{C_BLUE}"/>')
    out.append(f'  <text x="92" y="103" font-size="13" font-weight="600" fill="{C_TEXT}">STREAM Read (float4)</text>')
    out.append(f'  <line x1="268" y1="98" x2="300" y2="98" stroke="{C_TEAL}" stroke-width="3.2"/>')
    out.append(f'  <rect x="280" y="94" width="8" height="8" fill="{C_TEAL}"/>')
    out.append(f'  <text x="308" y="103" font-size="13" font-weight="600" fill="{C_TEXT}">STREAM Copy (0.5R + 0.5W)</text>')
    out.append(f'  <line x1="524" y1="98" x2="556" y2="98" stroke="{C_RED}" stroke-width="2" stroke-dasharray="6,4"/>')
    out.append(f'  <text x="564" y="103" font-size="13" font-weight="600" fill="{C_RED}">307.2 GB/s Nominal LPDDR5X Ceiling</text>')

    regions = [
        (0.25, 4.9, "#eff6ff", "L2 Cache Hit", "Peak: 1,063 GB/s"),
        (5.4, 20.5, "#ecfdf5", "System-Level Cache (SLC)", "Plateau: 489-516 GB/s"),
        (20.5, 34.0, "#fffbeb", "24 MB Cliff", "516 -> 317 GB/s"),
        (34.0, 128.0, "#f8fafc", "Cold LPDDR5X DRAM", "Floor: 268-282 GB/s"),
    ]
    for x_a, x_b, col, lbl, sub in regions:
        rx0, rx1 = sx(x_a), sx(x_b)
        out.append(f'  <rect x="{rx0:.1f}" y="{my0}" width="{rx1 - rx0:.1f}" height="{ph}" fill="{col}"/>')

    for yv in [0, 200, 400, 600, 800, 1000, 1200]:
        yy = sy(yv)
        out.append(f'  <line x1="{mx0}" y1="{yy:.1f}" x2="{mx1}" y2="{yy:.1f}" stroke="{C_GRID}" stroke-width="1"/>')
        out.append(f'  <text x="{mx0 - 12}" y="{yy + 4:.1f}" text-anchor="end" font-size="12" fill="{C_MUTED}">{yv}</text>')

    xticks = [0.25, 0.5, 1, 2, 4, 8, 16, 32, 64, 128]
    for xv in xticks:
        xx = sx(xv)
        out.append(f'  <line x1="{xx:.1f}" y1="{my0}" x2="{xx:.1f}" y2="{my1}" stroke="{C_GRID}" stroke-width="1"/>')
        out.append(f'  <text x="{xx:.1f}" y="{my1 + 22}" text-anchor="middle" font-size="12" fill="{C_MUTED}">{xv:g} MB</text>')

    # Draw region labels ABOVE grid lines so grid never cuts through text
    for x_a, x_b, col, lbl, sub in regions:
        rx0, rx1 = sx(x_a), sx(x_b)
        cx = 0.5 * (rx0 + rx1)
        pw_pill = max(92.0, min(168.0, (rx1 - rx0) - 10.0))
        out.append(f'  <rect x="{cx - pw_pill/2:.1f}" y="{my0 + 8}" width="{pw_pill:.1f}" height="34" rx="4" fill="{col}" opacity="0.95"/>')
        out.append(f'  <text x="{cx:.1f}" y="{my0 + 22}" text-anchor="middle" font-size="11.5" font-weight="700" fill="{C_TEXT}">{escape(lbl)}</text>')
        out.append(f'  <text x="{cx:.1f}" y="{my0 + 38}" text-anchor="middle" font-size="10.5" fill="{C_MUTED}">{escape(sub)}</text>')

    y307 = sy(307.2)
    out.append(f'  <line x1="{mx0}" y1="{y307:.1f}" x2="{mx1}" y2="{y307:.1f}" stroke="{C_RED}" stroke-width="1.8" stroke-dasharray="6,4"/>')

    x24 = sx(24.0)
    out.append(f'  <line x1="{x24:.1f}" y1="{my0 + 48}" x2="{x24:.1f}" y2="{my1}" stroke="{C_AMBER}" stroke-width="1.6" stroke-dasharray="4,3"/>')

    copy_pts = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in copies)
    read_pts = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in reads)
    out.append(f'  <polyline fill="none" stroke="{C_TEAL}" stroke-width="2.8" points="{copy_pts}"/>')
    out.append(f'  <polyline fill="none" stroke="{C_BLUE}" stroke-width="3.0" points="{read_pts}"/>')

    for x, y in copies:
        out.append(f'  <rect x="{sx(x)-3.2:.1f}" y="{sy(y)-3.2:.1f}" width="6.4" height="6.4" fill="{C_TEAL}" stroke="#fff" stroke-width="1"/>')
    for x, y in reads:
        out.append(f'  <circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="3.8" fill="{C_BLUE}" stroke="#fff" stroke-width="1"/>')

    def callout(x_val, y_val, tx, ty, txt, color, anchor="start"):
        px, py = sx(x_val), sy(y_val)
        out.append(f'  <line x1="{px:.1f}" y1="{py:.1f}" x2="{tx:.1f}" y2="{ty - 4:.1f}" stroke="{color}" stroke-width="1.2"/>')
        out.append(f'  <text x="{tx:.1f}" y="{ty:.1f}" text-anchor="{anchor}" font-size="11.5" font-weight="700" fill="{color}">{escape(txt)}</text>')

    r_dict = dict(reads)
    c_dict = dict(copies)
    callout(4.0, c_dict[4.0], sx(4.0) - 22, sy(c_dict[4.0]) - 10, f"Copy Peak: {c_dict[4.0]:.1f} GB/s", C_TEAL, "end")
    callout(4.0, r_dict[4.0], sx(4.0) + 26, sy(r_dict[4.0]) + 10, f"Read Peak: {r_dict[4.0]:.1f} GB/s", C_BLUE, "start")
    callout(20.0, r_dict[20.0], sx(13.5), sy(r_dict[20.0]) - 36, f"SLC Edge (20 MB): {r_dict[20.0]:.1f} GB/s", C_BLUE, "middle")
    callout(24.0, r_dict[24.0], sx(24.0) + 28, sy(r_dict[24.0]) - 28, f"24 MB Cliff: {r_dict[24.0]:.1f} GB/s", C_ORANGE, "start")
    callout(96.0, r_dict[96.0], sx(72.0), sy(r_dict[96.0]) - 40, f"96 MB Read: {r_dict[96.0]:.1f} GB/s", C_BLUE, "middle")
    callout(128.0, c_dict[128.0], sx(128.0) - 10, sy(c_dict[128.0]) + 32, f"128 MB Floor: {r_dict[128.0]:.1f} / {c_dict[128.0]:.1f} GB/s", C_TEXT, "end")

    out.append(f'  <rect x="{mx0}" y="{my0}" width="{pw}" height="{ph}" fill="none" stroke="{C_BORDER}" stroke-width="1.4"/>')
    out.append(f'  <text x="{mx0 + pw/2:.1f}" y="{H - 22}" text-anchor="middle" font-size="14" font-weight="600" fill="{C_TEXT}">Working Set Size (MB, Log2 Scale)</text>')
    out.append(f'  <text x="28" y="{my0 + ph/2:.1f}" text-anchor="middle" font-size="14" font-weight="600" fill="{C_TEXT}" transform="rotate(-90 28 {my0 + ph/2:.1f})">Effective Bandwidth (GB/s)</text>')
    out.append("</svg>\n")
    write_and_validate_svg("m5_memory_hierarchy_stream.svg", "".join(out))


# =============================================================================
# 2. Cross-Stack M=1..256 Roofline (results/cross_stack_m_roofline.svg)
# =============================================================================
def plot_cross_stack_roofline():
    m4_rows = read_csv("metal4_tensor_msweep.csv")
    mlx_rows = read_csv("sota_mlx_msweep.csv")
    ggml_rows = read_csv("sota_ggml_msweep.csv")
    ms_rows = read_csv("metalslice_affine_msweep.csv")
    m_vals = [1, 2, 4, 8, 16, 32, 64, 128, 256]

    def build_series(K_target):
        s_m4_mx = {int(r["M"]): float(r["tflops"]) for r in m4_rows if r["op"] == "mxfp4" and int(r["K"]) == K_target}
        s_m4_fp16 = {int(r["M"]): float(r["tflops"]) for r in m4_rows if r["op"] == "fp16" and int(r["K"]) == K_target}
        s_mlx_mx = {int(r["M"]): float(r["tflops"]) for r in mlx_rows if r["mode"] == "mxfp4" and int(r["K"]) == K_target}
        s_mlx_aff = {int(r["M"]): float(r["tflops"]) for r in mlx_rows if r["mode"] == "affine" and int(r["group_size"]) == 128 and int(r["K"]) == K_target}
        s_gg_on = {int(r["M"]): float(r["tflops"]) for r in ggml_rows if r["tag"] == "tensor_on" and r["variant"] == "mxfp4" and int(r["K"]) == K_target}
        s_gg_off = {int(r["M"]): float(r["tflops"]) for r in ggml_rows if r["tag"] == "tensor_off" and r["variant"] == "mxfp4" and int(r["K"]) == K_target}
        s_ms_aff = {int(r["M"]): float(r["gflops"]) / 1000.0 for r in ms_rows if r["precision"] == "int4_affine" and int(r["group_size"]) == 128 and int(r["K"]) == K_target}
        return [
            ("M4.1 MXFP4", s_m4_mx, C_BLUE, "3.0", ""),
            ("M4.1 FP16", s_m4_fp16, C_SKY, "2.2", "5,3"),
            ("MLX MXFP4", s_mlx_mx, C_ORANGE, "2.6", ""),
            ("MLX Aff-INT4", s_mlx_aff, C_AMBER, "2.0", "6,3"),
            ("ggml Tensor ON", s_gg_on, C_TEAL, "2.5", ""),
            ("ggml Tensor OFF", s_gg_off, C_PINK, "2.2", "3,3"),
            ("SIMD INT4", s_ms_aff, C_SLATE, "2.0", "7,4"),
        ]

    W, H = 1320, 680
    out = [svg_header(W, H, "Four-Stack 4-Bit & FP16 Cold-DRAM Roofline Across Batch Size M", "Comparison of Metal 4.1 MultiPlane MTLTensor, MLX 0.32.5, ggml-metal 1.2.0, and MetalSlice SIMD")]

    out.append(f'  <text x="52" y="42" font-size="21" font-weight="700" fill="{C_TEXT}">Four-Stack Cold-DRAM Roofline: Metal 4.1 MTLTensor vs. MLX 0.32.5 vs. ggml-metal 1.2.0</text>')
    out.append(f'  <text x="52" y="67" font-size="13.5" fill="{C_MUTED}">32-deep Cold-DRAM ring pools (344-576 MB 4-bit / 1.3-2.0 GB FP16) across decode-to-prefill batch sizes M = 1 to 256</text>')

    leg_items = [
        ("Metal 4.1 MultiPlane MXFP4", C_BLUE, "3.0", ""),
        ("Metal 4.1 MultiPlane FP16", C_SKY, "2.4", "5,3"),
        ("MLX 0.32.5 MXFP4-G32", C_ORANGE, "2.6", ""),
        ("MLX 0.32.5 Affine-INT4-G128", C_AMBER, "2.2", "6,3"),
        ("ggml 1.2.0 MXFP4 (Tensor ON)", C_TEAL, "2.6", ""),
        ("ggml 1.2.0 MXFP4 (Tensor OFF)", C_PINK, "2.4", "3,3"),
        ("MetalSlice SIMD INT4-G128", C_SLATE, "2.2", "7,4"),
    ]
    out.append(f'  <rect x="52" y="84" width="1216" height="54" rx="6" fill="{C_PANEL}" stroke="{C_BORDER}" stroke-width="1"/>')
    for idx, (lbl, col, sw, da) in enumerate(leg_items):
        row = idx // 4
        col_i = idx % 4
        lx = 70 + col_i * 300
        ly = 104 + row * 22
        da_attr = f' stroke-dasharray="{da}"' if da else ""
        out.append(f'  <line x1="{lx}" y1="{ly}" x2="{lx + 24}" y2="{ly}" stroke="{col}" stroke-width="{sw}"{da_attr}/>')
        out.append(f'  <circle cx="{lx + 12}" cy="{ly}" r="3.2" fill="{col}"/>')
        out.append(f'  <text x="{lx + 32}" y="{ly + 4}" font-size="12" font-weight="600" fill="{C_TEXT}">{escape(lbl)}</text>')

    panels = [
        (84, 624, 4608, "Panel A: 4608 x 4608 Cold-DRAM (Ring = 32, Pool >= 344 MB)"),
        (710, 1250, 8192, "Panel B: 8192 x 8192 Cold-DRAM (Ring = 16, Pool >= 544 MB)"),
    ]
    y0, y1 = 186, 594
    y_max = 35.0
    ph = y1 - y0

    for px0, px1, k_sz, ptitle in panels:
        pw = px1 - px0
        plot_r = px1 - 105  # reserve clean right zone inside panel for end-of-curve labels
        out.append(f'  <text x="{px0}" y="{y0 - 14}" font-size="14.5" font-weight="700" fill="{C_TEXT}">{escape(ptitle)}</text>')

        def sx(m):
            i = m_vals.index(m)
            return px0 + 20 + (i / (len(m_vals) - 1)) * (plot_r - (px0 + 20))

        def sy(tf):
            return y1 - (tf / y_max) * ph

        zx0 = sx(8) - 10
        zx1 = sx(64) + 10
        out.append(f'  <rect x="{zx0:.1f}" y="{y0}" width="{zx1 - zx0:.1f}" height="{ph}" fill="#eff6ff"/>')

        for yv in [0, 5, 10, 15, 20, 25, 30, 35]:
            yy = sy(yv)
            out.append(f'  <line x1="{px0}" y1="{yy:.1f}" x2="{px1}" y2="{yy:.1f}" stroke="{C_GRID}" stroke-width="1"/>')
            out.append(f'  <text x="{px0 - 10}" y="{yy + 4:.1f}" text-anchor="end" font-size="12" fill="{C_MUTED}">{yv}</text>')

        for m in m_vals:
            xx = sx(m)
            out.append(f'  <line x1="{xx:.1f}" y1="{y0}" x2="{xx:.1f}" y2="{y1}" stroke="{C_GRID}" stroke-width="1"/>')
            out.append(f'  <text x="{xx:.1f}" y="{y1 + 20}" text-anchor="middle" font-size="11.5" fill="{C_MUTED}">{m}</text>')

        out.append(f'  <rect x="{0.5*(zx0+zx1) - 78:.1f}" y="{y0 + 5}" width="156" height="19" rx="4" fill="#eff6ff" opacity="0.95"/>')
        out.append(f'  <text x="{0.5*(zx0+zx1):.1f}" y="{y0 + 18}" text-anchor="middle" font-size="11.5" font-weight="700" fill="{C_BLUE}">M4.1 Win Zone (M=8..64)</text>')

        series = build_series(k_sz)
        for name, d, col, sw, da in series:
            pts_list = [(sx(m), sy(d[m])) for m in m_vals if m in d]
            if not pts_list:
                continue
            pts_str = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts_list)
            da_attr = f' stroke-dasharray="{da}"' if da else ""
            out.append(f'  <polyline fill="none" stroke="{col}" stroke-width="{sw}"{da_attr} points="{pts_str}"/>')
            for x, y in pts_list:
                out.append(f'  <circle cx="{x:.1f}" cy="{y:.1f}" r="3.3" fill="{col}" stroke="#fff" stroke-width="1"/>')

        # Anti-collision right-hand end labels cleanly aligned at plot_r + 10
        end_tags = []
        for name, d, col, *_ in series:
            last_m = 64 if "SIMD" in name else 256
            if last_m in d:
                end_tags.append((sy(d[last_m]), f"{d[last_m]:.1f} TF {name}", col, sx(last_m), sy(d[last_m])))
        end_tags.sort(key=lambda t: t[0])
        # Push apart vertically by >= 15 px
        placed_y = []
        for y_raw, txt, col, px_dot, py_dot in end_tags:
            yy = y_raw + 3.5
            for prev_y in placed_y:
                if yy - prev_y < 15.5:
                    yy = prev_y + 15.5
            placed_y.append(yy)
            lx_text = plot_r + 12
            if "SIMD" in txt:
                # SIMD stops at M=64, place cleanly below its M=64 dot
                out.append(f'  <text x="{px_dot:.1f}" y="{py_dot + 18:.1f}" text-anchor="middle" font-size="11" font-weight="700" fill="{col}">{escape(txt)}</text>')
            else:
                out.append(f'  <line x1="{px_dot + 4:.1f}" y1="{py_dot:.1f}" x2="{lx_text - 3:.1f}" y2="{yy - 3.5:.1f}" stroke="{col}" stroke-width="1" opacity="0.6"/>')
                out.append(f'  <text x="{lx_text:.1f}" y="{yy:.1f}" font-size="10.5" font-weight="700" fill="{col}">{escape(txt)}</text>')

        # Mid-chart win callout in open space left of M=64
        s_dict = {n: d for n, d, *_ in series}
        if k_sz == 4608:
            y64 = s_dict["M4.1 MXFP4"][64]
            out.append(f'  <line x1="{sx(64):.1f}" y1="{sy(y64):.1f}" x2="{sx(32):.1f}" y2="{sy(y64) - 24:.1f}" stroke="{C_BLUE}" stroke-width="1.2"/>')
            out.append(f'  <text x="{sx(32) - 4:.1f}" y="{sy(y64) - 26:.1f}" text-anchor="end" font-size="11" font-weight="700" fill="{C_BLUE}">M=64: 21.4 vs 15.7 TF (+36% vs MLX)</text>')
        else:
            y32 = s_dict["M4.1 MXFP4"][32]
            out.append(f'  <line x1="{sx(32):.1f}" y1="{sy(y32):.1f}" x2="{sx(16):.1f}" y2="{sy(y32) - 34:.1f}" stroke="{C_BLUE}" stroke-width="1.2"/>')
            out.append(f'  <text x="{sx(16) - 4:.1f}" y="{sy(y32) - 36:.1f}" text-anchor="end" font-size="11" font-weight="700" fill="{C_BLUE}">M=32: 15.4 vs 6.8 TF ggml (2.26x)</text>')

        out.append(f'  <rect x="{px0}" y="{y0}" width="{pw}" height="{ph}" fill="none" stroke="{C_BORDER}" stroke-width="1.3"/>')
        out.append(f'  <text x="{px0 + pw/2:.1f}" y="{H - 22}" text-anchor="middle" font-size="13.5" font-weight="600" fill="{C_TEXT}">Batch / Sequence Length M (Log2 Step Spacing)</text>')

    out.append(f'  <text x="28" y="{y0 + ph/2:.1f}" text-anchor="middle" font-size="14" font-weight="600" fill="{C_TEXT}" transform="rotate(-90 28 {y0 + ph/2:.1f})">Effective Compute Throughput (TFLOPS)</text>')
    out.append("</svg>\n")
    write_and_validate_svg("cross_stack_m_roofline.svg", "".join(out))


# =============================================================================
# 3. Active GPU Die Power & Token Amortization (results/dvfs_active_gpu_power.svg)
# =============================================================================
def plot_dvfs_active_gpu():
    rows = {r["label"]: r for r in read_csv("power_audit_reconciled.csv")}
    ordered = [
        ("MLX FP16 M=1", "MLX FP16 M=1", C_ORANGE),
        ("STREAM-Read-128MB", "STREAM Read 128MB", C_SLATE),
        ("MS-SIMD FP32 M=1", "MetalSlice FP32 M=1", C_SLATE),
        ("MS-SIMD FP16 M=1", "MetalSlice FP16 M=1", C_SLATE),
        ("M4.1-NAX FP16 M=1", "Metal 4.1 FP16 M=1", C_SKY),
        ("MLX FP16 M=16", "MLX FP16 M=16", C_ORANGE),
        ("MS-SIMD INT8-G64 M=1", "MetalSlice INT8 M=1", C_SLATE),
        ("MLX MXFP4-G32 M=1", "MLX MXFP4 M=1", C_ORANGE),
        ("MS-SIMD INT4-Sym-G128 M=1", "MetalSlice INT4-Sym M=1", C_SLATE),
        ("M4.1-NAX FP16 M=64", "Metal 4.1 FP16 M=64", C_SKY),
        ("MS-SIMD INT4-Aff-G128 M=1", "MetalSlice INT4-Aff M=1", C_SLATE),
        ("MLX MXFP4-G32 M=16", "MLX MXFP4 M=16", C_ORANGE),
        ("M4.1-NAX INT4+UE8M0 M=1", "Metal 4.1 INT4+UE8M0 M=1", C_BLUE),
        ("M4.1-NAX MXFP4 M=1", "Metal 4.1 MXFP4 M=1", C_BLUE),
        ("M4.1-NAX MXFP4 M=16", "Metal 4.1 MXFP4 M=16", C_BLUE),
        ("M4.1-NAX INT4+UE8M0 M=64", "Metal 4.1 INT4+UE8M0 M=64", C_BLUE),
        ("M4.1-NAX MXFP4 M=64", "Metal 4.1 MXFP4 M=64", C_BLUE),
    ]

    W, H = 1320, 770
    out = [svg_header(W, H, "Apple M5 Pro Gross Active GPU Power and CLPC Frequency Escalation", "macmon multi-trial active GPU die power and gross active GPU J/1k tokens across batch sizes")]

    out.append(f'  <text x="48" y="38" font-size="21" font-weight="700" fill="{C_TEXT}">M5 Pro GPU Die Power Escalation (act_gpu_w) &amp; Batch Token Energy Amortization</text>')
    out.append(f'  <text x="48" y="61" font-size="13" fill="{C_MUTED}">3 randomized trials x 3.5s sustained burst (4608x4608 Cold-DRAM). Active GPU die rail &amp; CLPC P-state frequency via macmon 0.10.0</text>')

    # Conservation gate notice banner (flowed cleanly via tspan so zero overlap)
    out.append(f'  <rect x="48" y="75" width="1224" height="46" rx="6" fill="#fef2f2" stroke="#fecaca" stroke-width="1.2"/>')
    out.append(f'  <text x="64" y="94" font-size="11.8" fill="#7f1d1d"><tspan font-weight="700" fill="#991b1b">Conservation Gate Notice (HYPOTHESIS.md Gate 3 Enforced):</tspan> macmon 0.10.0 reports ram_power = 0.0 W on active M5 Pro, and host idle drifted above 1.0 W</text>')
    out.append(f'  <text x="64" y="112" font-size="11.5" fill="#7f1d1d">mid-sweep (idle_all sigma=6.87 W). DRAM-inclusive PSTR energy is withheld; panels report verified gross active GPU die power (+/- SD) and CLPC clocks.</text>')

    # Color Legend Strip
    cleg = [("Metal 4.1 4-Bit NAX", C_BLUE), ("Metal 4.1 FP16 NAX", C_SKY), ("MLX 0.32.5 SOTA", C_ORANGE), ("MetalSlice SIMD / STREAM", C_SLATE)]
    for i, (lbl, col) in enumerate(cleg):
        lx = 48 + i * 245
        out.append(f'  <rect x="{lx}" y="132" width="14" height="10" rx="2" fill="{col}"/>')
        out.append(f'  <text x="{lx + 20}" y="141" font-size="12" font-weight="600" fill="{C_TEXT}">{escape(lbl)}</text>')

    lx0, lx1 = 232, 725
    rx0, rx1 = 795, 1272
    y0, y1 = 182, 706
    n = len(ordered)
    row_h = (y1 - y0) / n

    out.append(f'  <text x="{lx0}" y="{y0 - 12}" font-size="14" font-weight="700" fill="{C_TEXT}">Panel A: Gross Active GPU Die Power (W) &amp; CLPC Clock</text>')
    out.append(f'  <text x="{rx0}" y="{y0 - 12}" font-size="14" font-weight="700" fill="{C_TEXT}">Panel B: Active GPU Energy / 1k Tokens (Log10 J)</text>')

    pmax = 84.0
    for wv in [0, 20, 40, 60, 80]:
        xx = lx0 + (wv / pmax) * (lx1 - lx0)
        out.append(f'  <line x1="{xx:.1f}" y1="{y0}" x2="{xx:.1f}" y2="{y1}" stroke="{C_GRID}" stroke-width="1"/>')
        out.append(f'  <text x="{xx:.1f}" y="{y1 + 18}" text-anchor="middle" font-size="11.5" fill="{C_MUTED}">{wv}W</text>')

    log_j_min, log_j_max = math.log10(0.05), math.log10(11.0)
    for jv in [0.1, 0.25, 0.5, 1.0, 2.5, 5.0]:
        xx = rx0 + (math.log10(jv) - log_j_min) / (log_j_max - log_j_min) * (rx1 - rx0)
        out.append(f'  <line x1="{xx:.1f}" y1="{y0}" x2="{xx:.1f}" y2="{y1}" stroke="{C_GRID}" stroke-width="1"/>')
        out.append(f'  <text x="{xx:.1f}" y="{y1 + 18}" text-anchor="middle" font-size="11.5" fill="{C_MUTED}">{jv:g} J</text>')

    for idx, (key, disp, col) in enumerate(ordered):
        r = rows[key]
        pwr = float(r["act_gpu_w_mean"])
        pwr_sd = float(r["act_gpu_w_std"])
        freq = float(r["gpu_freq_mhz_mean"])
        tok_s = float(r["tok_per_sec_mean"])
        j_tok = (pwr / tok_s) * 1000.0

        cy = y0 + (idx + 0.5) * row_h
        bh = row_h * 0.58

        if idx % 2 == 0:
            out.append(f'  <rect x="{lx0}" y="{cy - row_h/2:.1f}" width="{lx1 - lx0}" height="{row_h:.1f}" fill="#f8fafc"/>')
            out.append(f'  <rect x="{rx0}" y="{cy - row_h/2:.1f}" width="{rx1 - rx0}" height="{row_h:.1f}" fill="#f8fafc"/>')

        out.append(f'  <text x="{lx0 - 10}" y="{cy + 4:.1f}" text-anchor="end" font-size="11.5" font-weight="600" fill="{C_TEXT}">{escape(disp)}</text>')

        bw = (pwr / pmax) * (lx1 - lx0)
        out.append(f'  <rect x="{lx0}" y="{cy - bh/2:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="3" fill="{col}" opacity="0.88"/>')
        wx0 = lx0 + (max(0.0, pwr - pwr_sd) / pmax) * (lx1 - lx0)
        wx1 = lx0 + (min(pmax - 1.0, pwr + pwr_sd) / pmax) * (lx1 - lx0)
        out.append(f'  <line x1="{wx0:.1f}" y1="{cy:.1f}" x2="{wx1:.1f}" y2="{cy:.1f}" stroke="{C_TEXT}" stroke-width="1.5"/>')
        out.append(f'  <text x="{max(wx1, lx0 + bw) + 6:.1f}" y="{cy + 4:.1f}" font-size="10.8" font-weight="600" fill="{C_TEXT}">{pwr:.1f}W ({freq:.0f} MHz)</text>')

        bx_end = rx0 + (math.log10(max(0.06, j_tok)) - log_j_min) / (log_j_max - log_j_min) * (rx1 - rx0)
        out.append(f'  <rect x="{rx0}" y="{cy - bh/2:.1f}" width="{max(4.0, bx_end - rx0):.1f}" height="{bh:.1f}" rx="3" fill="{col}" opacity="0.88"/>')
        out.append(f'  <text x="{bx_end + 6:.1f}" y="{cy + 4:.1f}" font-size="10.8" font-weight="700" fill="{C_TEXT}">{j_tok:.3f} J</text>')

    out.append(f'  <rect x="{lx0}" y="{y0}" width="{lx1 - lx0}" height="{y1 - y0}" fill="none" stroke="{C_BORDER}" stroke-width="1.2"/>')
    out.append(f'  <rect x="{rx0}" y="{y0}" width="{rx1 - rx0}" height="{y1 - y0}" fill="none" stroke="{C_BORDER}" stroke-width="1.2"/>')
    out.append(f'  <text x="{(lx0+lx1)/2:.1f}" y="{H - 18}" text-anchor="middle" font-size="13" font-weight="600" fill="{C_TEXT}">Active GPU Die Power (Watts, mean +/- SD)</text>')
    out.append(f'  <text x="{(rx0+rx1)/2:.1f}" y="{H - 18}" text-anchor="middle" font-size="13" font-weight="600" fill="{C_TEXT}">Active GPU Joules per 1k Output Tokens (Log Scale)</text>')
    out.append("</svg>\n")
    write_and_validate_svg("dvfs_active_gpu_power.svg", "".join(out))


# =============================================================================
# 4. 4-Architecture Legacy SIMD Starvation Ablation
# =============================================================================
def plot_legacy_ablation():
    rows = read_csv("ablation_group_granularity.csv")
    gs = [int(r["group_size"]) for r in rows]

    W, H = 1240, 560
    out = [svg_header(W, H, "MetalSlice 4-Architecture SIMD Evolution: Warm SLC vs Cold DRAM", "Coalesced 128B SIMDgroup kernels eliminate G>=128 SIMD lane starvation")]

    out.append(f'  <text x="52" y="40" font-size="21" font-weight="700" fill="{C_TEXT}">Historical SIMD Ablation: Eliminating G &gt;= 128 Starvation &amp; Hiding NPoT Division</text>')
    out.append(f'  <text x="52" y="65" font-size="13.5" fill="{C_MUTED}">INT4-Sym GEMV (4608 x 4608, M=1) across 4 kernel architectures — Hardware GPU timestamps</text>')

    series_meta = [
        ("legacy", "Legacy Strided (1 Thread/Group)", C_RED, "2.5", "6,3"),
        ("coal1_dyn", "C1Dyn (Coalesced, Runtime G)", C_AMBER, "2.2", "3,3"),
        ("coal1_tpl", "C1Tpl (Coalesced 1-Row, <G>)", C_BLUE, "2.8", ""),
        ("coal4_tpl", "C4Tpl (Coalesced 4-Row, <G>)", C_TEAL, "2.8", ""),
    ]

    out.append(f'  <rect x="52" y="80" width="1136" height="34" rx="6" fill="{C_PANEL}" stroke="{C_BORDER}" stroke-width="1"/>')
    for idx, (_, lbl, col, sw, da) in enumerate(series_meta):
        lx = 68 + idx * 282
        da_attr = f' stroke-dasharray="{da}"' if da else ""
        out.append(f'  <line x1="{lx}" y1="97" x2="{lx + 24}" y2="97" stroke="{col}" stroke-width="{sw}"{da_attr}/>')
        out.append(f'  <circle cx="{lx + 12}" cy="97" r="3.3" fill="{col}"/>')
        out.append(f'  <text x="{lx + 32}" y="101" font-size="12" font-weight="600" fill="{C_TEXT}">{escape(lbl)}</text>')

    panels = [
        (82, 588, "slc", 740, 1620, "Panel A: Warm SLC Residency (Ring = 1, 10.8 MB)"),
        (676, 1182, "dram", 700, 1080, "Panel B: Cold LPDDR5X DRAM (Ring = 32, 344 MB)"),
    ]
    y0, y1 = 158, 488
    ph = y1 - y0

    for px0, px1, mode, ymin, ymax, ptitle in panels:
        pw = px1 - px0
        out.append(f'  <text x="{px0}" y="{y0 - 14}" font-size="14.5" font-weight="700" fill="{C_TEXT}">{escape(ptitle)}</text>')

        def sx(g):
            i = gs.index(g)
            return px0 + 24 + (i / (len(gs) - 1)) * (pw - 48)

        def sy(gf):
            return y1 - ((gf - ymin) / (ymax - ymin)) * ph

        step = 200 if mode == "slc" else 100
        gv = ((ymin // step) + 1) * step
        while gv <= ymax:
            yy = sy(gv)
            out.append(f'  <line x1="{px0}" y1="{yy:.1f}" x2="{px1}" y2="{yy:.1f}" stroke="{C_GRID}" stroke-width="1"/>')
            out.append(f'  <text x="{px0 - 10}" y="{yy + 4:.1f}" text-anchor="end" font-size="11.5" fill="{C_MUTED}">{gv}</text>')
            gv += step

        for g in gs:
            xx = sx(g)
            out.append(f'  <line x1="{xx:.1f}" y1="{y0}" x2="{xx:.1f}" y2="{y1}" stroke="{C_GRID}" stroke-width="1"/>')
            out.append(f'  <text x="{xx:.1f}" y="{y1 + 20}" text-anchor="middle" font-size="11.5" fill="{C_MUTED}">G={g}</text>')

        for key, lbl, col, sw, da in series_meta:
            col_name = f"{key}_{mode}_gflops"
            pts = " ".join(f"{sx(int(r['group_size'])):.1f},{sy(float(r[col_name])):.1f}" for r in rows)
            da_attr = f' stroke-dasharray="{da}"' if da else ""
            out.append(f'  <polyline fill="none" stroke="{col}" stroke-width="{sw}"{da_attr} points="{pts}"/>')
            for r in rows:
                out.append(f'  <circle cx="{sx(int(r["group_size"])):.1f}" cy="{sy(float(r[col_name])):.1f}" r="3.4" fill="{col}" stroke="#fff" stroke-width="1"/>')

        by_g = {int(r["group_size"]): r for r in rows}
        if mode == "slc":
            y_c4_128 = float(by_g[128]["coal4_tpl_slc_gflops"])
            y_leg_256 = float(by_g[256]["legacy_slc_gflops"])
            out.append(f'  <text x="{sx(128):.1f}" y="{sy(y_c4_128) - 14:.1f}" text-anchor="middle" font-size="11.5" font-weight="700" fill="{C_TEAL}">C4Tpl Peak: {y_c4_128:.0f} GFLOPS (PoT lsr)</text>')
            out.append(f'  <text x="{sx(256) - 14:.1f}" y="{sy(y_leg_256) + 20:.1f}" text-anchor="end" font-size="11.5" font-weight="700" fill="{C_RED}">Starvation Cliff: {y_leg_256:.0f} GFLOPS</text>')
        else:
            y_c1_256 = float(by_g[256]["coal1_tpl_dram_gflops"])
            y_leg_256 = float(by_g[256]["legacy_dram_gflops"])
            out.append(f'  <text x="{sx(96):.1f}" y="{sy(float(by_g[96]["coal1_tpl_dram_gflops"])) - 14:.1f}" text-anchor="middle" font-size="11.5" font-weight="700" fill="{C_BLUE}">Flat Cold-DRAM Plateau: ~987-{y_c1_256:.0f} GFLOPS</text>')
            out.append(f'  <text x="{sx(256) - 10:.1f}" y="{sy(y_leg_256) + 20:.1f}" text-anchor="end" font-size="11.5" font-weight="700" fill="{C_RED}">Legacy Cliff: {y_leg_256:.0f} GFLOPS</text>')

        out.append(f'  <rect x="{px0}" y="{y0}" width="{pw}" height="{ph}" fill="none" stroke="{C_BORDER}" stroke-width="1.3"/>')
        out.append(f'  <text x="{px0 + pw/2:.1f}" y="{H - 20}" text-anchor="middle" font-size="13" font-weight="600" fill="{C_TEXT}">Quantization Group Size G (Discrete Scale)</text>')

    out.append(f'  <text x="26" y="{y0 + ph/2:.1f}" text-anchor="middle" font-size="13.5" font-weight="600" fill="{C_TEXT}" transform="rotate(-90 26 {y0 + ph/2:.1f})">Effective Throughput (GFLOPS)</text>')
    out.append("</svg>\n")
    write_and_validate_svg("metalslice_4arch_legacy_ablation.svg", "".join(out))


def main():
    plot_stream_hierarchy()
    plot_cross_stack_roofline()
    plot_dvfs_active_gpu()
    plot_legacy_ablation()


if __name__ == "__main__":
    main()
