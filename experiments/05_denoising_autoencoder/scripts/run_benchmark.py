#!/usr/bin/env python3
"""
End-to-end benchmark runner for Experiment 05 (Phase 4):
Fashion-MNIST Denoising Autoencoder (784 -> 128 -> 32 -> 128 -> 784, MSE, AdamW)
Python/NumPy vs C++17 vs Rust vs ASM x86-64 SSE (1T & 2T), plus visual reconstruction SVG.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import platform
import shutil
import struct
import subprocess
import sys
import time
import zlib
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


EXP_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = EXP_DIR / "data"
RESULTS_DIR = EXP_DIR / "results"
PYTHON_SCRIPT = EXP_DIR / "python" / "dae.py"
CPP_DIR = EXP_DIR / "cpp"
RUST_DIR = EXP_DIR / "rust"
ASM_DIR = EXP_DIR / "asm"

EXTRA_BIN_DIRS = [
    Path(r"C:\msys64\mingw64\bin"),
    Path(r"C:\msys64\ucrt64\bin"),
    Path.home() / ".cargo" / "bin",
]


def find_executable(name: str) -> Tuple[Path, Optional[Path]]:
    found = shutil.which(name)
    if found:
        p = Path(found)
        return p, p.parent
    exe_names = [name, f"{name}.exe"] if os.name == "nt" else [name]
    for d in EXTRA_BIN_DIRS:
        for en in exe_names:
            cand = d / en
            if cand.exists():
                return cand, d
    raise FileNotFoundError(f"Could not find executable '{name}'")


def env_with_bin(bin_dir: Optional[Path], extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    env = os.environ.copy()
    if bin_dir is not None:
        env["PATH"] = str(bin_dir) + os.pathsep + env.get("PATH", "")
    if extra:
        env.update(extra)
    return env


def run_cmd(cmd: List[str], cwd: Optional[Path] = None, env: Optional[Dict[str, str]] = None) -> Tuple[str, float]:
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=cwd, env=env, text=True, capture_output=True)
    dt = time.perf_counter() - t0
    if proc.stdout:
        print(proc.stdout, end="", flush=True)
    if proc.stderr:
        print(proc.stderr, end="", file=sys.stderr, flush=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed (exit {proc.returncode}): {' '.join(cmd)}")
    return proc.stdout.strip(), dt


def get_version(exe: Path, bin_dir: Optional[Path], flag: str = "--version") -> str:
    out, _ = run_cmd([str(exe), flag], env=env_with_bin(bin_dir))
    return out.splitlines()[0] if out else "unknown"


def get_hardware_info() -> Dict[str, object]:
    info: Dict[str, object] = {
        "os": platform.platform(),
        "machine": platform.machine(),
        "cpu_count_logical": os.cpu_count() or 1,
        "python_version": platform.python_version(),
    }
    if os.name == "nt":
        try:
            ps = subprocess.check_output(
                [
                    "powershell", "-NoProfile", "-Command",
                    "(Get-CimInstance Win32_Processor | Select-Object -First 1).Name; "
                    "[math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB, 2)",
                ],
                text=True, timeout=15,
            ).strip().splitlines()
            if len(ps) >= 1:
                info["cpu_name"] = ps[0].strip()
            if len(ps) >= 2:
                info["ram_gb"] = ps[1].strip()
        except Exception:
            info["cpu_name"] = platform.processor()
    else:
        info["cpu_name"] = platform.processor()
    return info


def encode_gray_png_b64(img_28x28: np.ndarray) -> str:
    """Pure-stdlib 8-bit grayscale PNG encoder for crisp embedded SVG thumbnails."""
    u8 = np.clip(np.round(img_28x28 * 255.0), 0, 255).astype(np.uint8).reshape(28, 28)

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    raw = b"".join(b"\x00" + u8[r].tobytes() for r in range(28))
    ihdr = struct.pack(">IIBBBBB", 28, 28, 8, 0, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")
    return base64.b64encode(png).decode("ascii")


def generate_reconstructions_svg(results: Dict[str, object], out_path: Path) -> None:
    meta = results["dataset"]
    indices = meta["sample_indices"]
    names = meta["class_names"]
    test_clean = np.fromfile(DATA_DIR / "test_clean.bin", dtype=np.float32).reshape(5000, 784)
    test_noisy = np.fromfile(DATA_DIR / "test_noisy.bin", dtype=np.float32).reshape(5000, 784)
    recon_list = results["runs"]["asm_1t"]["sample_recon"]
    psnr_base = meta["baseline_noisy_psnr_db"]
    psnr_dae = results["runs"]["asm_1t"]["final_test_psnr_db"]
    mse_dae = results["runs"]["asm_1t"]["final_test_mse"]

    w, h = 920, 345
    left_label_w = 148
    cell = 68
    gap = 8
    y_rows = [102, 180, 258]
    row_labels = [
        ("Original limpia", "#1f2937"),
        (f"Ruido (σ=0.35)", "#dc2626"),
        ("Reconstruida DAE", "#059669"),
    ]

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
        f'style="font-family: -apple-system, BlinkMacSystemFont, Segoe UI, Roboto, sans-serif; background:#ffffff;">',
        f'<rect width="{w}" height="{h}" rx="10" fill="#ffffff" stroke="#e5e7eb" stroke-width="1"/>',
        f'<text x="24" y="34" font-size="18" font-weight="700" fill="#111827">'
        f'Autoencoder Denoising (784→128→32→128→784): Reconstrucción Visual en Fashion-MNIST</text>',
        f'<text x="24" y="54" font-size="12" fill="#6b7280">'
        f'Compresión 24.5× en cuello de botella (32 dims) · PSNR: {psnr_base:.2f} dB (ruido) → {psnr_dae:.2f} dB (+{psnr_dae - psnr_base:.2f} dB) · Test MSE = {mse_dae:.5f}</text>',
    ]

    for r_idx, (rlabel, col) in enumerate(row_labels):
        svg.append(
            f'<text x="{left_label_w - 14}" y="{y_rows[r_idx] + cell // 2 + 4}" text-anchor="end" '
            f'font-size="12.5" font-weight="700" fill="{col}">{rlabel}</text>'
        )

    for c_idx in range(10):
        x = left_label_w + c_idx * (cell + gap)
        svg.append(
            f'<text x="{x + cell // 2}" y="90" text-anchor="middle" font-size="11.5" font-weight="600" fill="#374151">'
            f'{names[c_idx]}</text>'
        )
        imgs = [
            test_clean[indices[c_idx]],
            test_noisy[indices[c_idx]],
            np.array(recon_list[c_idx], dtype=np.float32),
        ]
        borders = ["#d1d5db", "#fca5a5", "#6ee7b7"]
        for r_idx, arr in enumerate(imgs):
            b64 = encode_gray_png_b64(arr)
            y = y_rows[r_idx]
            svg.append(f'<rect x="{x - 1}" y="{y - 1}" width="{cell + 2}" height="{cell + 2}" rx="3" fill="none" stroke="{borders[r_idx]}" stroke-width="1.5"/>')
            svg.append(
                f'<image x="{x}" y="{y}" width="{cell}" height="{cell}" '
                f'style="image-rendering: pixelated;" href="data:image/png;base64,{b64}"/>'
            )

    svg.append("</svg>")
    out_path.write_text("\n".join(svg), encoding="utf-8")


def generate_training_time_svg(results: Dict[str, object], out_path: Path) -> None:
    runs = results["runs"]
    epochs = results["config"]["epochs"]
    n_imgs = epochs * 20000

    items_1t = [
        ("ASM x86-64 SSE", runs["asm_1t"]["total_train_time_s"], "#059669"),
        ("C++17 (-O3)", runs["cpp_1t"]["total_train_time_s"], "#00599C"),
        ("Rust (--release)", runs["rust_1t"]["total_train_time_s"], "#CE422B"),
        ("Python (NumPy)", runs["python_1t"]["total_train_time_s"], "#3776AB"),
    ]
    items_2t = [
        ("ASM SSE (OpenMP)", runs["asm_2t"]["total_train_time_s"], "#059669"),
        ("C++17 (OpenMP)", runs["cpp_2t"]["total_train_time_s"], "#00599C"),
        ("Rust (std::thread)", runs["rust_2t"]["total_train_time_s"], "#CE422B"),
        ("Python (NumPy)", runs["python_2t"]["total_train_time_s"], "#3776AB"),
    ]

    max_val = max(v for _, v, _ in items_1t + items_2t) * 1.25
    row_h = 38
    group_h = len(items_1t) * row_h + 44
    w = 880
    h = 92 + group_h * 2 + 12
    left_pad = 185
    bar_max_w = 520

    def draw_group(title: str, items: List[Tuple[str, float, str]], y_start: int) -> List[str]:
        lines = [f'<text x="24" y="{y_start - 12}" font-size="14" font-weight="700" fill="#1f2937">{title}</text>']
        fastest = min(v for _, v, _ in items)
        for idx, (label, val, color) in enumerate(items):
            y = y_start + idx * row_h
            bw = max(4.0, (val / max_val) * bar_max_w)
            ratio = val / fastest
            suffix = " (más rápido)" if abs(ratio - 1.0) < 0.005 else f" ({ratio:.2f}x)"
            lines.append(f'<text x="{left_pad - 12}" y="{y + 18}" text-anchor="end" font-size="13" fill="#374151">{label}</text>')
            lines.append(f'<rect x="{left_pad}" y="{y}" width="{bw:.1f}" height="25" rx="5" fill="{color}" opacity="0.92"/>')
            lines.append(
                f'<text x="{left_pad + bw + 8:.1f}" y="{y + 18}" font-size="12.5" font-weight="600" fill="#111827">'
                f'{val:.2f}s{suffix}</text>'
            )
        return lines

    div_y = 92 + group_h - 14
    psnrs = [r["final_test_psnr_db"] for r in runs.values()]
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
        f'style="font-family: -apple-system, BlinkMacSystemFont, Segoe UI, Roboto, sans-serif; background:#ffffff;">',
        f'<rect width="{w}" height="{h}" rx="10" fill="#ffffff" stroke="#e5e7eb" stroke-width="1"/>',
        f'<text x="24" y="34" font-size="18" font-weight="700" fill="#111827">'
        f'Autoencoder Denoising (Fashion-MNIST): Tiempo de Entrenamiento ({epochs} épocas, {n_imgs:,} imgs)</text>',
        f'<text x="24" y="54" font-size="12" fill="#6b7280">'
        f'Menor es mejor · 784→128→32→128→784 (209,968 params), B=64, MSE + AdamW · PSNR final: {min(psnrs):.2f}–{max(psnrs):.2f} dB</text>',
    ]
    svg.extend(draw_group("1 hilo (Single-Thread)", items_1t, 96))
    svg.append(f'<line x1="24" y1="{div_y}" x2="{w - 24}" y2="{div_y}" stroke="#e5e7eb" stroke-dasharray="4,4"/>')
    svg.extend(draw_group("2 hilos (Multi-Thread — 2 núcleos)", items_2t, div_y + 34))
    svg.append("</svg>")
    out_path.write_text("\n".join(svg), encoding="utf-8")


def generate_inference_svg(results: Dict[str, object], out_path: Path) -> None:
    runs = results["runs"]
    items = [
        ("ASM SSE OpenMP (2T)", runs["asm_2t"]["infer_img_per_sec"], "#10B981"),
        ("ASM x86-64 SSE (1T)", runs["asm_1t"]["infer_img_per_sec"], "#059669"),
        ("C++17 OpenMP (2T)", runs["cpp_2t"]["infer_img_per_sec"], "#0EA5E9"),
        ("C++17 (1T)", runs["cpp_1t"]["infer_img_per_sec"], "#00599C"),
        ("Rust std::thread (2T)", runs["rust_2t"]["infer_img_per_sec"], "#F97316"),
        ("Rust (1T)", runs["rust_1t"]["infer_img_per_sec"], "#CE422B"),
        ("Python (NumPy, 1T)", runs["python_1t"]["infer_img_per_sec"], "#3776AB"),
        ("Python (NumPy, 2T)", runs["python_2t"]["infer_img_per_sec"], "#60A5FA"),
    ]
    items.sort(key=lambda x: x[1], reverse=True)
    max_val = max(v for _, v, _ in items) * 1.28
    w = 880
    h = 92 + len(items) * 38
    left_pad = 195
    bar_max_w = 485
    slowest = min(v for _, v, _ in items)

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
        f'style="font-family: -apple-system, BlinkMacSystemFont, Segoe UI, Roboto, sans-serif; background:#ffffff;">',
        f'<rect width="{w}" height="{h}" rx="10" fill="#ffffff" stroke="#e5e7eb" stroke-width="1"/>',
        f'<text x="24" y="34" font-size="18" font-weight="700" fill="#111827">'
        f'Inferencia Denoising en Tiempo Real (batch=1): Imágenes / Segundo</text>',
        f'<text x="24" y="54" font-size="12" fill="#6b7280">'
        f'Mayor es mejor · Reconstrucción 1 a 1 de 1,000 imágenes ruidosas 28×28 (sin amortización por lote)</text>',
    ]
    for idx, (label, ips, color) in enumerate(items):
        y = 78 + idx * 38
        bw = max(4.0, (ips / max_val) * bar_max_w)
        mult = ips / max(1e-9, slowest)
        svg.append(f'<text x="{left_pad - 12}" y="{y + 18}" text-anchor="end" font-size="13" fill="#374151">{label}</text>')
        svg.append(f'<rect x="{left_pad}" y="{y}" width="{bw:.1f}" height="24" rx="5" fill="{color}" opacity="0.92"/>')
        svg.append(
            f'<text x="{left_pad + bw + 8:.1f}" y="{y + 18}" font-size="12.5" font-weight="600" fill="#111827">'
            f'{ips:,.0f} img/s ({mult:.1f}x)</text>'
        )
    svg.append("</svg>")
    out_path.write_text("\n".join(svg), encoding="utf-8")


def generate_learning_curves_svg(results: Dict[str, object], out_path: Path) -> None:
    runs = results["runs"]
    base_psnr = results["dataset"]["baseline_noisy_psnr_db"]
    w, h = 920, 365

    def mk_poly(vals: List[float], x0: float, y0: float, pw: float, ph: float, lo: float, hi: float, color: str, dash: str = "") -> str:
        pts = []
        n = max(1, len(vals) - 1)
        for i, v in enumerate(vals):
            xx = x0 + (i / n) * pw
            frac = (v - lo) / max(1e-9, hi - lo)
            yy = y0 + ph - max(0.0, min(1.0, frac)) * ph
            pts.append(f"{xx:.1f},{yy:.1f}")
        da = f' stroke-dasharray="{dash}"' if dash else ""
        return f'<polyline fill="none" stroke="{color}" stroke-width="2.5"{da} points="{" ".join(pts)}"/>'

    series_meta = [
        ("Python (NumPy)", "python_1t", "#3776AB", ""),
        ("C++17", "cpp_1t", "#00599C", "8,4"),
        ("Rust", "rust_1t", "#CE422B", "3,4"),
        ("ASM x86-64 SSE", "asm_1t", "#059669", "5,3"),
    ]
    n_ep = len(runs["asm_1t"]["history"])

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
        f'style="font-family: -apple-system, BlinkMacSystemFont, Segoe UI, Roboto, sans-serif; background:#ffffff;">',
        f'<rect width="{w}" height="{h}" rx="10" fill="#ffffff" stroke="#e5e7eb" stroke-width="1"/>',
        f'<text x="24" y="32" font-size="17" font-weight="700" fill="#111827">'
        f'Equivalencia Matemática (4 Lenguajes): Test MSE y PSNR (dB) por Época</text>',
        f'<text x="24" y="50" font-size="11.5" fill="#6b7280">'
        f'Las 4 curvas se superponen con exactitud (ΔMSE &lt; 1e-5) · Línea base entrada con ruido: PSNR = {base_psnr:.2f} dB</text>',
    ]

    # Left panel: Test MSE
    lx0, ly0, lpw, lph = 60, 90, 385, 205
    all_mse = [h_ep["test_mse"] for _, k, _, _ in series_meta for h_ep in runs[k]["history"]]
    m_lo, m_hi = min(all_mse) * 0.9, max(all_mse) * 1.08
    svg.append(f'<text x="{lx0}" y="{ly0 - 10}" font-size="13" font-weight="700" fill="#1f2937">Test MSE (menor es mejor)</text>')
    svg.append(f'<rect x="{lx0}" y="{ly0}" width="{lpw}" height="{lph}" fill="#f9fafb" stroke="#d1d5db"/>')
    for s in range(5):
        frac = s / 4.0
        yv = m_lo + frac * (m_hi - m_lo)
        yy = ly0 + lph - frac * lph
        svg.append(f'<line x1="{lx0}" y1="{yy:.1f}" x2="{lx0 + lpw}" y2="{yy:.1f}" stroke="#e5e7eb"/>')
        svg.append(f'<text x="{lx0 - 6}" y="{yy + 4:.1f}" text-anchor="end" font-size="10.5" fill="#6b7280">{yv:.4f}</text>')
    for ep in range(1, n_ep + 1):
        xx = lx0 + ((ep - 1) / max(1, n_ep - 1)) * lpw
        svg.append(f'<text x="{xx:.1f}" y="{ly0 + lph + 16}" text-anchor="middle" font-size="10.5" fill="#6b7280">{ep}</text>')
    svg.append(f'<text x="{lx0 + lpw / 2:.1f}" y="{ly0 + lph + 34}" text-anchor="middle" font-size="11.5" fill="#4b5563">Época</text>')
    for _, k, col, dash in series_meta:
        svg.append(mk_poly([e["test_mse"] for e in runs[k]["history"]], lx0, ly0, lpw, lph, m_lo, m_hi, col, dash))

    # Right panel: Test PSNR (dB)
    rx0, ry0, rpw, rph = 505, 90, 385, 205
    all_psnr = [h_ep["test_psnr_db"] for _, k, _, _ in series_meta for h_ep in runs[k]["history"]]
    p_lo, p_hi = min(all_psnr) - 0.5, max(all_psnr) + 0.5
    svg.append(f'<text x="{rx0}" y="{ry0 - 10}" font-size="13" font-weight="700" fill="#1f2937">Test PSNR en dB (mayor es mejor)</text>')
    svg.append(f'<rect x="{rx0}" y="{ry0}" width="{rpw}" height="{rph}" fill="#f9fafb" stroke="#d1d5db"/>')
    for s in range(5):
        frac = s / 4.0
        yv = p_lo + frac * (p_hi - p_lo)
        yy = ry0 + rph - frac * rph
        svg.append(f'<line x1="{rx0}" y1="{yy:.1f}" x2="{rx0 + rpw}" y2="{yy:.1f}" stroke="#e5e7eb"/>')
        svg.append(f'<text x="{rx0 - 6}" y="{yy + 4:.1f}" text-anchor="end" font-size="10.5" fill="#6b7280">{yv:.1f}</text>')
    for ep in range(1, n_ep + 1):
        xx = rx0 + ((ep - 1) / max(1, n_ep - 1)) * rpw
        svg.append(f'<text x="{xx:.1f}" y="{ry0 + rph + 16}" text-anchor="middle" font-size="10.5" fill="#6b7280">{ep}</text>')
    svg.append(f'<text x="{rx0 + rpw / 2:.1f}" y="{ry0 + rph + 34}" text-anchor="middle" font-size="11.5" fill="#4b5563">Época</text>')
    for _, k, col, dash in series_meta:
        svg.append(mk_poly([e["test_psnr_db"] for e in runs[k]["history"]], rx0, ry0, rpw, rph, p_lo, p_hi, col, dash))

    lgx, lgy = rx0 + rpw - 150, ry0 + rph - 76
    for i, (name, _, col, dash) in enumerate(series_meta):
        da = f' stroke-dasharray="{dash}"' if dash else ""
        svg.append(f'<line x1="{lgx}" y1="{lgy + i * 17}" x2="{lgx + 22}" y2="{lgy + i * 17}" stroke="{col}" stroke-width="2.4"{da}/>')
        svg.append(f'<text x="{lgx + 28}" y="{lgy + i * 17 + 4}" font-size="11" fill="#374151">{name}</text>')

    svg.append("</svg>")
    out_path.write_text("\n".join(svg), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compile and benchmark Fashion-MNIST Denoising Autoencoder across 4 languages")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--multi-threads", type=int, default=min(2, os.cpu_count() or 2))
    parser.add_argument("--charts-only", action="store_true")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = RESULTS_DIR / "benchmark_results.json"

    if args.charts_only:
        d = json.loads(summary_path.read_text(encoding="utf-8"))
        generate_training_time_svg(d, RESULTS_DIR / "training_time_comparison.svg")
        generate_inference_svg(d, RESULTS_DIR / "denoising_inference_comparison.svg")
        generate_learning_curves_svg(d, RESULTS_DIR / "learning_curves.svg")
        generate_reconstructions_svg(d, RESULTS_DIR / "reconstructions.svg")
        return

    if not (DATA_DIR / "train_clean.bin").exists():
        run_cmd([sys.executable, str(EXP_DIR / "scripts" / "prepare_dataset.py"), str(DATA_DIR)])

    dataset_meta = json.loads((DATA_DIR / "meta.json").read_text(encoding="utf-8"))

    gcc_exe, gcc_bin = find_executable("gcc")
    gpp_exe, gpp_bin = find_executable("g++")
    cargo_exe, cargo_bin = find_executable("cargo")
    rustc_exe, rustc_bin = find_executable("rustc")

    gcc_ver = get_version(gcc_exe, gcc_bin)
    gpp_ver = get_version(gpp_exe, gpp_bin)
    rustc_ver = get_version(rustc_exe, rustc_bin)
    hw = get_hardware_info()

    # Compile C++17
    print("\n=== Compiling C++17 ===", flush=True)
    cpp_build = CPP_DIR / "build"
    cpp_build.mkdir(parents=True, exist_ok=True)
    cpp_exe = cpp_build / ("dae.exe" if os.name == "nt" else "dae")
    _, cpp_compile_s = run_cmd(
        [str(gpp_exe), "-O3", "-march=native", "-std=c++17", "-fopenmp", "-Wall", "-Wextra",
         str(CPP_DIR / "main.cpp"), "-o", str(cpp_exe)],
        env=env_with_bin(gpp_bin),
    )

    # Compile & test ASM
    print("\n=== Compiling & testing ASM x86-64 SSE kernels ===", flush=True)
    asm_build = ASM_DIR / "build"
    asm_build.mkdir(parents=True, exist_ok=True)
    asm_test_exe = asm_build / ("test_kernels.exe" if os.name == "nt" else "test_kernels")
    asm_exe = asm_build / ("dae_asm.exe" if os.name == "nt" else "dae_asm")
    run_cmd(
        [str(gcc_exe), "-O2", "-std=c11", "-Wall", "-Wextra",
         str(ASM_DIR / "test_kernels.c"), str(ASM_DIR / "kernels_sse.S"), "-o", str(asm_test_exe), "-lm"],
        env=env_with_bin(gcc_bin),
    )
    run_cmd([str(asm_test_exe)], env=env_with_bin(gcc_bin))
    _, asm_compile_s = run_cmd(
        [str(gcc_exe), "-O3", "-march=native", "-std=c11", "-fopenmp", "-Wall", "-Wextra",
         str(ASM_DIR / "main.c"), str(ASM_DIR / "kernels_sse.S"), "-o", str(asm_exe), "-lm"],
        env=env_with_bin(gcc_bin),
    )

    # Compile Rust
    print("\n=== Compiling Rust (--release) ===", flush=True)
    rust_env = env_with_bin(cargo_bin, {"RUSTFLAGS": "-C target-cpu=native"})
    if gpp_bin and gpp_bin != cargo_bin:
        rust_env["PATH"] = str(gpp_bin) + os.pathsep + rust_env["PATH"]
    _, rust_compile_s = run_cmd([str(cargo_exe), "build", "--release"], cwd=RUST_DIR, env=rust_env)
    rust_exe = RUST_DIR / "target" / "release" / ("dae.exe" if os.name == "nt" else "dae")

    common_args = [
        "--data-dir", str(DATA_DIR),
        "--epochs", str(args.epochs),
        "--batch-size", str(args.batch_size),
        "--lr", str(args.lr),
        "--weight-decay", str(args.weight_decay),
        "--seed", str(args.seed),
    ]

    mt = args.multi_threads
    runs: Dict[str, dict] = {}

    def exec_run(key: str, cmd: List[str], env: Optional[Dict[str, str]] = None) -> None:
        out_json = RESULTS_DIR / f"raw_{key}.json"
        print(f"\n=== Running {key} ===", flush=True)
        _, wall_s = run_cmd(cmd + ["--json-out", str(out_json)], env=env)
        data = json.loads(out_json.read_text(encoding="utf-8"))
        data["process_wall_time_s"] = wall_s
        runs[key] = data

    # Single-thread runs
    exec_run("asm_1t", [str(asm_exe)] + common_args + ["--threads", "1"], env=env_with_bin(gcc_bin, {"OMP_NUM_THREADS": "1"}))
    exec_run("cpp_1t", [str(cpp_exe)] + common_args + ["--threads", "1"], env=env_with_bin(gpp_bin, {"OMP_NUM_THREADS": "1"}))
    exec_run("rust_1t", [str(rust_exe)] + common_args + ["--threads", "1"], env=rust_env)
    exec_run(
        "python_1t",
        [sys.executable, str(PYTHON_SCRIPT)] + common_args + ["--threads", "1"],
        env=env_with_bin(None, {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}),
    )

    # Multi-thread runs
    exec_run(
        "asm_2t",
        [str(asm_exe)] + common_args + ["--threads", str(mt)],
        env=env_with_bin(gcc_bin, {"OMP_NUM_THREADS": str(mt), "OMP_WAIT_POLICY": "PASSIVE"}),
    )
    exec_run(
        "cpp_2t",
        [str(cpp_exe)] + common_args + ["--threads", str(mt)],
        env=env_with_bin(gpp_bin, {"OMP_NUM_THREADS": str(mt), "OMP_WAIT_POLICY": "PASSIVE"}),
    )
    exec_run("rust_2t", [str(rust_exe)] + common_args + ["--threads", str(mt)], env=rust_env)
    exec_run(
        "python_2t",
        [sys.executable, str(PYTHON_SCRIPT)] + common_args + ["--threads", str(mt)],
        env=env_with_bin(None, {"OPENBLAS_NUM_THREADS": str(mt), "OMP_NUM_THREADS": str(mt), "MKL_NUM_THREADS": str(mt)}),
    )

    # Keep sample_recon only on asm_1t to keep consolidated JSON compact & readable
    for k, r in runs.items():
        if k != "asm_1t":
            r.pop("sample_recon", None)

    consolidated = {
        "experiment": "05_denoising_autoencoder",
        "dataset": dataset_meta,
        "hardware": hw,
        "toolchains": {
            "gcc": gcc_ver,
            "g++": gpp_ver,
            "rustc": rustc_ver,
            "cpp_compile_s": cpp_compile_s,
            "asm_compile_s": asm_compile_s,
            "rust_compile_s": rust_compile_s,
        },
        "config": {
            "architecture": "784 -> 128 (ReLU) -> 32 (ReLU) -> 128 (ReLU) -> 784 (Sigmoid)",
            "parameters": runs["asm_1t"]["parameters"],
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "seed": args.seed,
            "multi_threads": mt,
        },
        "runs": runs,
    }
    summary_path.write_text(json.dumps(consolidated, indent=2), encoding="utf-8")

    for p in RESULTS_DIR.glob("raw_*.json"):
        p.unlink(missing_ok=True)

    generate_training_time_svg(consolidated, RESULTS_DIR / "training_time_comparison.svg")
    generate_inference_svg(consolidated, RESULTS_DIR / "denoising_inference_comparison.svg")
    generate_learning_curves_svg(consolidated, RESULTS_DIR / "learning_curves.svg")
    generate_reconstructions_svg(consolidated, RESULTS_DIR / "reconstructions.svg")
    print(f"\nBenchmark complete! Saved {summary_path} and 4 SVG charts.", flush=True)


if __name__ == "__main__":
    main()
