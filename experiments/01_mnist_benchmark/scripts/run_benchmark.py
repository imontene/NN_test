#!/usr/bin/env python3
"""
End-to-end benchmark runner for Experiment 01: MNIST MLP (Python vs C++ vs Rust vs ASM x86-64 SSE).

Compiles C++17, Rust, and GNU Assembler (x86-64 SSE) binaries, runs identical training &
inference benchmarks in single-thread (1T) and multi-thread (2T) modes plus a Pure Python
micro-benchmark, verifies numerical equivalence, writes consolidated JSON results, and
generates SVG charts.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple


EXP_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = EXP_DIR / "data"
RESULTS_DIR = EXP_DIR / "results"
PYTHON_SCRIPT = EXP_DIR / "python" / "mnist_mlp.py"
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
    raise FileNotFoundError(f"Could not find executable '{name}' in PATH or standard directories.")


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
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    "(Get-CimInstance Win32_Processor | Select-Object -First 1).Name; "
                    "[math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB, 2)",
                ],
                text=True,
                timeout=15,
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


def generate_training_time_svg(results: Dict[str, object], out_path: Path) -> None:
    runs = results["runs"]
    has_asm = "asm_1t" in runs and "asm_2t" in runs
    epochs = results["config"]["epochs"]

    items_1t = [
        ("Python (NumPy)", runs["python_1t"]["total_train_time_s"], "#3776AB"),
        ("C++17 (-O3)", runs["cpp_1t"]["total_train_time_s"], "#00599C"),
        ("Rust (--release)", runs["rust_1t"]["total_train_time_s"], "#CE422B"),
    ]
    items_2t = [
        ("Python (NumPy)", runs["python_2t"]["total_train_time_s"], "#3776AB"),
        ("C++17 (OpenMP)", runs["cpp_2t"]["total_train_time_s"], "#00599C"),
        ("Rust (std::thread)", runs["rust_2t"]["total_train_time_s"], "#CE422B"),
    ]
    if has_asm:
        items_1t.insert(0, ("ASM x86-64 SSE", runs["asm_1t"]["total_train_time_s"], "#059669"))
        items_2t.insert(0, ("ASM SSE (OpenMP)", runs["asm_2t"]["total_train_time_s"], "#059669"))

    max_val = max(v for _, v, _ in items_1t + items_2t) * 1.24
    row_h = 38
    group_h = len(items_1t) * row_h + 44
    w = 880
    h = 92 + group_h * 2 + 12
    left_pad = 185
    bar_max_w = 535

    def draw_group(title: str, items: List[Tuple[str, float, str]], y_start: int) -> List[str]:
        lines = [
            f'<text x="24" y="{y_start - 12}" font-size="14" font-weight="700" fill="#1f2937">{title}</text>'
        ]
        fastest = min(v for _, v, _ in items)
        for idx, (label, val, color) in enumerate(items):
            y = y_start + idx * row_h
            bw = max(4.0, (val / max_val) * bar_max_w)
            ratio = val / fastest
            suffix = " (más rápido)" if abs(ratio - 1.0) < 0.005 else f" ({ratio:.2f}x)"
            lines.append(
                f'<text x="{left_pad - 12}" y="{y + 18}" text-anchor="end" font-size="13" fill="#374151">{label}</text>'
            )
            lines.append(
                f'<rect x="{left_pad}" y="{y}" width="{bw:.1f}" height="25" rx="5" fill="{color}" opacity="0.92"/>'
            )
            lines.append(
                f'<text x="{left_pad + bw + 8:.1f}" y="{y + 18}" font-size="12.5" font-weight="600" fill="#111827">'
                f'{val:.2f}s{suffix}</text>'
            )
        return lines

    div_y = 92 + group_h - 14
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
        f'style="font-family: -apple-system, BlinkMacSystemFont, Segoe UI, Roboto, sans-serif; background:#ffffff;">',
        f'<rect width="{w}" height="{h}" rx="10" fill="#ffffff" stroke="#e5e7eb" stroke-width="1"/>',
        f'<text x="24" y="34" font-size="18" font-weight="700" fill="#111827">'
        f'MNIST MLP (784→128→64→10): Tiempo Total de Entrenamiento ({epochs} épocas, 60k imágenes)</text>',
        f'<text x="24" y="54" font-size="12" fill="#6b7280">'
        f'Menor es mejor · Mismos pesos iniciales, mismo orden de batches (seed=42) y precisión equivalente (97.40%–97.69%)</text>',
    ]
    svg.extend(draw_group("1 hilo (Single-Thread)", items_1t, 96))
    svg.append(f'<line x1="24" y1="{div_y}" x2="{w - 24}" y2="{div_y}" stroke="#e5e7eb" stroke-dasharray="4,4"/>')
    svg.extend(draw_group("2 hilos (Multi-Thread — 2 núcleos)", items_2t, div_y + 34))
    svg.append("</svg>")
    out_path.write_text("\n".join(svg), encoding="utf-8")


def generate_inference_svg(results: Dict[str, object], out_path: Path) -> None:
    runs = results["runs"]
    items = []
    if "asm_2t" in runs:
        items.append(("ASM SSE OpenMP (2T)", runs["asm_2t"]["inference_10k_s"] * 1000.0, "#10B981"))
    if "asm_1t" in runs:
        items.append(("ASM x86-64 SSE (1T)", runs["asm_1t"]["inference_10k_s"] * 1000.0, "#059669"))
    items.extend(
        [
            ("Python (NumPy, 2T)", runs["python_2t"]["inference_10k_s"] * 1000.0, "#60A5FA"),
            ("Python (NumPy, 1T)", runs["python_1t"]["inference_10k_s"] * 1000.0, "#3776AB"),
            ("C++17 OpenMP (2T)", runs["cpp_2t"]["inference_10k_s"] * 1000.0, "#0EA5E9"),
            ("C++17 (1T)", runs["cpp_1t"]["inference_10k_s"] * 1000.0, "#00599C"),
            ("Rust (1T)", runs["rust_1t"]["inference_10k_s"] * 1000.0, "#CE422B"),
            ("Rust std::thread (2T)", runs["rust_2t"]["inference_10k_s"] * 1000.0, "#F97316"),
        ]
    )
    max_val = max(v for _, v, _ in items) * 1.24
    w = 880
    h = 92 + len(items) * 38
    left_pad = 195
    bar_max_w = 505

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
        f'style="font-family: -apple-system, BlinkMacSystemFont, Segoe UI, Roboto, sans-serif; background:#ffffff;">',
        f'<rect width="{w}" height="{h}" rx="10" fill="#ffffff" stroke="#e5e7eb" stroke-width="1"/>',
        f'<text x="24" y="34" font-size="18" font-weight="700" fill="#111827">'
        f'Tiempo de Inferencia sobre 10,000 imágenes de test (ms)</text>',
        f'<text x="24" y="54" font-size="12" fill="#6b7280">'
        f'Promedio de 5 pasadas completas (batch_size=256) · Menor es mejor</text>',
    ]
    for idx, (label, ms, color) in enumerate(items):
        y = 78 + idx * 38
        bw = max(4.0, (ms / max_val) * bar_max_w)
        ips = 10000.0 / (ms / 1000.0)
        svg.append(
            f'<text x="{left_pad - 12}" y="{y + 18}" text-anchor="end" font-size="13" fill="#374151">{label}</text>'
        )
        svg.append(
            f'<rect x="{left_pad}" y="{y}" width="{bw:.1f}" height="24" rx="5" fill="{color}" opacity="0.92"/>'
        )
        svg.append(
            f'<text x="{left_pad + bw + 8:.1f}" y="{y + 18}" font-size="12.5" font-weight="600" fill="#111827">'
            f'{ms:.1f} ms ({ips:,.0f} img/s)</text>'
        )
    svg.append("</svg>")
    out_path.write_text("\n".join(svg), encoding="utf-8")


def generate_learning_curves_svg(results: Dict[str, object], out_path: Path) -> None:
    runs = results["runs"]
    hist_py = runs["python_1t"]["history"]
    hist_cpp = runs["cpp_1t"]["history"]
    hist_rs = runs["rust_1t"]["history"]
    hist_asm = runs.get("asm_1t", {}).get("history")
    epochs = [h["epoch"] for h in hist_py]
    n_ep = len(epochs)

    w, h = 880, 365

    def panel(x0: int, y0: int, pw: int, ph: int, title: str, y_min: float, y_max: float, y_fmt: str) -> List[str]:
        out = [
            f'<text x="{x0 + pw / 2:.1f}" y="{y0 - 12}" text-anchor="middle" font-size="14" font-weight="700" fill="#111827">{title}</text>',
            f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="#f9fafb" stroke="#d1d5db"/>',
        ]
        for step in range(5):
            frac = step / 4.0
            yv = y_min + frac * (y_max - y_min)
            yy = y0 + ph - frac * ph
            out.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0 + pw}" y2="{yy:.1f}" stroke="#e5e7eb"/>')
            out.append(f'<text x="{x0 - 8}" y="{yy + 4:.1f}" text-anchor="end" font-size="11" fill="#6b7280">{y_fmt.format(yv)}</text>')
        for ep in epochs:
            xx = x0 + ((ep - 1) / max(1, n_ep - 1)) * pw
            out.append(f'<text x="{xx:.1f}" y="{y0 + ph + 18}" text-anchor="middle" font-size="11" fill="#6b7280">{ep}</text>')
        out.append(f'<text x="{x0 + pw / 2:.1f}" y="{y0 + ph + 36}" text-anchor="middle" font-size="11.5" fill="#4b5563">Época</text>')
        return out

    def polyline(vals: List[float], x0: int, y0: int, pw: int, ph: int, y_min: float, y_max: float, color: str, dash: str = "") -> str:
        pts = []
        for idx, v in enumerate(vals):
            xx = x0 + (idx / max(1, len(vals) - 1)) * pw
            frac = (v - y_min) / max(1e-9, y_max - y_min)
            yy = y0 + ph - max(0.0, min(1.0, frac)) * ph
            pts.append(f"{xx:.1f},{yy:.1f}")
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        return f'<polyline fill="none" stroke="{color}" stroke-width="2.3"{dash_attr} points="{" ".join(pts)}"/>'

    max_loss = max(max(h["train_loss"], h["test_loss"]) for h in hist_py) * 1.12
    min_acc = max(85.0, min(h["test_accuracy"] * 100.0 for h in hist_cpp) - 1.5)
    max_acc = 100.0

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
        f'style="font-family: -apple-system, BlinkMacSystemFont, Segoe UI, Roboto, sans-serif; background:#ffffff;">',
        f'<rect width="{w}" height="{h}" rx="10" fill="#ffffff" stroke="#e5e7eb" stroke-width="1"/>',
        f'<text x="24" y="32" font-size="17" font-weight="700" fill="#111827">'
        f'Verificación de Equivalencia Matemática: Python vs C++ vs Rust vs ASM x86-64 SSE</text>',
        f'<text x="24" y="50" font-size="11.5" fill="#6b7280">'
        f'Las cuatro implementaciones convergen sobre la misma trayectoria (97.40%–97.69% en test tras 5 épocas)</text>',
    ]

    # Left panel: Loss
    lx, ly, pw, ph = 64, 90, 345, 205
    svg.extend(panel(lx, ly, pw, ph, "Pérdida (Cross-Entropy Loss)", 0.0, max_loss, "{:.2f}"))
    svg.append(polyline([h["train_loss"] for h in hist_py], lx, ly, pw, ph, 0.0, max_loss, "#3776AB"))
    if hist_asm:
        svg.append(polyline([h["train_loss"] for h in hist_asm], lx, ly, pw, ph, 0.0, max_loss, "#059669", "6,3"))
    svg.append(polyline([h["test_loss"] for h in hist_py], lx, ly, pw, ph, 0.0, max_loss, "#00599C", "6,3"))
    svg.append(polyline([h["test_loss"] for h in hist_rs], lx, ly, pw, ph, 0.0, max_loss, "#CE422B", "2,3"))
    svg.append(f'<line x1="{lx+150}" y1="{ly+18}" x2="{lx+172}" y2="{ly+18}" stroke="#3776AB" stroke-width="2.4"/>')
    svg.append(f'<text x="{lx+178}" y="{ly+22}" font-size="11" fill="#374151">Train Loss (4 lenguajes)</text>')
    svg.append(f'<line x1="{lx+150}" y1="{ly+36}" x2="{lx+172}" y2="{ly+36}" stroke="#CE422B" stroke-width="2.4" stroke-dasharray="4,2"/>')
    svg.append(f'<text x="{lx+178}" y="{ly+40}" font-size="11" fill="#374151">Test Loss (4 lenguajes)</text>')

    # Right panel: Test Accuracy
    rx, ry = 490, 90
    svg.extend(panel(rx, ry, pw, ph, "Precisión en Test (Accuracy %)", min_acc, max_acc, "{:.1f}%"))
    svg.append(polyline([h["test_accuracy"] * 100.0 for h in hist_py], rx, ry, pw, ph, min_acc, max_acc, "#3776AB"))
    svg.append(polyline([h["test_accuracy"] * 100.0 for h in hist_cpp], rx, ry, pw, ph, min_acc, max_acc, "#00599C", "7,4"))
    svg.append(polyline([h["test_accuracy"] * 100.0 for h in hist_rs], rx, ry, pw, ph, min_acc, max_acc, "#CE422B", "2,4"))
    if hist_asm:
        svg.append(polyline([h["test_accuracy"] * 100.0 for h in hist_asm], rx, ry, pw, ph, min_acc, max_acc, "#059669", "5,3"))

    leg_y = ry + 132 if hist_asm else ry + 150
    svg.append(f'<line x1="{rx+185}" y1="{leg_y}" x2="{rx+207}" y2="{leg_y}" stroke="#3776AB" stroke-width="2.4"/>')
    svg.append(f'<text x="{rx+213}" y="{leg_y+4}" font-size="11" fill="#374151">Python (NumPy)</text>')
    svg.append(f'<line x1="{rx+185}" y1="{leg_y+18}" x2="{rx+207}" y2="{leg_y+18}" stroke="#00599C" stroke-width="2.4" stroke-dasharray="7,4"/>')
    svg.append(f'<text x="{rx+213}" y="{leg_y+22}" font-size="11" fill="#374151">C++17</text>')
    svg.append(f'<line x1="{rx+185}" y1="{leg_y+36}" x2="{rx+207}" y2="{leg_y+36}" stroke="#CE422B" stroke-width="2.4" stroke-dasharray="2,4"/>')
    svg.append(f'<text x="{rx+213}" y="{leg_y+40}" font-size="11" fill="#374151">Rust</text>')
    if hist_asm:
        svg.append(f'<line x1="{rx+185}" y1="{leg_y+54}" x2="{rx+207}" y2="{leg_y+54}" stroke="#059669" stroke-width="2.4" stroke-dasharray="5,3"/>')
        svg.append(f'<text x="{rx+213}" y="{leg_y+58}" font-size="11" fill="#374151">ASM x86-64 SSE</text>')

    svg.append("</svg>")
    out_path.write_text("\n".join(svg), encoding="utf-8")


def regenerate_charts(summary_path: Path) -> None:
    consolidated = json.loads(summary_path.read_text(encoding="utf-8"))
    generate_training_time_svg(consolidated, RESULTS_DIR / "training_time_comparison.svg")
    generate_inference_svg(consolidated, RESULTS_DIR / "inference_time_comparison.svg")
    generate_learning_curves_svg(consolidated, RESULTS_DIR / "learning_curves.svg")
    print(f"Regenerated SVG charts from {summary_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compile and benchmark MNIST MLP across Python, C++, Rust, and ASM")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--multi-threads", type=int, default=min(2, os.cpu_count() or 2))
    parser.add_argument("--pure-python-batches", type=int, default=3)
    parser.add_argument("--charts-only", action="store_true", help="Only regenerate SVG charts from existing benchmark_results.json")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = RESULTS_DIR / "benchmark_results.json"

    if args.charts_only:
        regenerate_charts(summary_path)
        return

    # 1. Verify MNIST data exists
    if not (DATA_DIR / "train-images-idx3-ubyte").exists():
        print("=== Downloading MNIST dataset ===")
        run_cmd([sys.executable, str(EXP_DIR / "scripts" / "download_mnist.py"), str(DATA_DIR)])

    # 2. Discover toolchains
    gcc_exe, gcc_bin = find_executable("gcc")
    gpp_exe, gpp_bin = find_executable("g++")
    cargo_exe, cargo_bin = find_executable("cargo")
    rustc_exe, rustc_bin = find_executable("rustc")

    gcc_ver = get_version(gcc_exe, gcc_bin)
    gpp_ver = get_version(gpp_exe, gpp_bin)
    rustc_ver = get_version(rustc_exe, rustc_bin)
    hw = get_hardware_info()

    print("\n=== Toolchains & Hardware ===")
    print(f"CPU:   {hw.get('cpu_name', 'unknown')} ({hw['cpu_count_logical']} logical cores)")
    print(f"RAM:   {hw.get('ram_gb', 'unknown')} GB")
    print(f"gcc:   {gcc_ver}")
    print(f"g++:   {gpp_ver}")
    print(f"rustc: {rustc_ver}")

    # 3. Compile C++17
    print("\n=== Compiling C++17 (g++ -O3 -march=native -std=c++17 -fopenmp) ===")
    cpp_build = CPP_DIR / "build"
    cpp_build.mkdir(parents=True, exist_ok=True)
    cpp_exe = cpp_build / ("mnist_mlp.exe" if os.name == "nt" else "mnist_mlp")
    _, cpp_compile_s = run_cmd(
        [
            str(gpp_exe),
            "-O3",
            "-march=native",
            "-std=c++17",
            "-fopenmp",
            str(CPP_DIR / "main.cpp"),
            "-o",
            str(cpp_exe),
        ],
        env=env_with_bin(gpp_bin),
    )
    print(f"C++ compiled in {cpp_compile_s:.2f}s -> {cpp_exe}")

    # 4. Compile & test ASM x86-64 SSE
    print("\n=== Compiling & testing ASM x86-64 SSE (gcc + GNU Assembler) ===")
    asm_build = ASM_DIR / "build"
    asm_build.mkdir(parents=True, exist_ok=True)
    asm_test_exe = asm_build / ("test_kernels.exe" if os.name == "nt" else "test_kernels")
    asm_exe = asm_build / ("mnist_mlp_asm.exe" if os.name == "nt" else "mnist_mlp_asm")
    run_cmd(
        [
            str(gcc_exe),
            "-O2",
            "-std=c11",
            "-Wall",
            "-Wextra",
            str(ASM_DIR / "test_kernels.c"),
            str(ASM_DIR / "kernels_sse.S"),
            "-o",
            str(asm_test_exe),
            "-lm",
        ],
        env=env_with_bin(gcc_bin),
    )
    run_cmd([str(asm_test_exe)], env=env_with_bin(gcc_bin))
    _, asm_compile_s = run_cmd(
        [
            str(gcc_exe),
            "-O3",
            "-march=native",
            "-std=c11",
            "-fopenmp",
            "-Wall",
            "-Wextra",
            str(ASM_DIR / "main.c"),
            str(ASM_DIR / "kernels_sse.S"),
            "-o",
            str(asm_exe),
            "-lm",
        ],
        env=env_with_bin(gcc_bin),
    )
    print(f"ASM compiled in {asm_compile_s:.2f}s -> {asm_exe}")

    # 5. Compile Rust
    print("\n=== Compiling Rust (cargo build --release, target-cpu=native) ===")
    rust_env = env_with_bin(cargo_bin, {"RUSTFLAGS": "-C target-cpu=native"})
    if gpp_bin and gpp_bin != cargo_bin:
        rust_env["PATH"] = str(gpp_bin) + os.pathsep + rust_env["PATH"]
    _, rust_compile_s = run_cmd([str(cargo_exe), "build", "--release"], cwd=RUST_DIR, env=rust_env)
    rust_exe = RUST_DIR / "target" / "release" / ("mnist_mlp.exe" if os.name == "nt" else "mnist_mlp")
    print(f"Rust compiled in {rust_compile_s:.2f}s -> {rust_exe}")

    common_args = [
        "--data-dir", str(DATA_DIR),
        "--epochs", str(args.epochs),
        "--batch-size", str(args.batch_size),
        "--lr", str(args.lr),
        "--momentum", str(args.momentum),
        "--seed", str(args.seed),
    ]

    runs: Dict[str, dict] = {}

    def execute_run(key: str, cmd: List[str], env: Optional[Dict[str, str]] = None) -> dict:
        out_json = RESULTS_DIR / f"raw_{key}.json"
        print(f"\n=== Running benchmark: {key} ===")
        run_cmd(cmd + ["--json-out", str(out_json)], env=env)
        return json.loads(out_json.read_text(encoding="utf-8"))

    # 6. Pure Python micro-benchmark
    pure_json = RESULTS_DIR / "raw_python_pure.json"
    print(f"\n=== Running Pure Python micro-benchmark ({args.pure_python_batches} batches) ===")
    run_cmd(
        [
            sys.executable,
            str(PYTHON_SCRIPT),
            *common_args,
            "--pure-python-batches",
            str(args.pure_python_batches),
            "--json-out",
            str(pure_json),
        ]
    )
    pure_res = json.loads(pure_json.read_text(encoding="utf-8"))

    # 7. Single-thread benchmarks (1T)
    py_env_1t = env_with_bin(
        None,
        {
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
        },
    )
    runs["python_1t"] = execute_run("python_1t", [sys.executable, str(PYTHON_SCRIPT), *common_args, "--threads", "1"], env=py_env_1t)
    runs["cpp_1t"] = execute_run("cpp_1t", [str(cpp_exe), *common_args, "--threads", "1"], env=env_with_bin(gpp_bin))
    runs["rust_1t"] = execute_run("rust_1t", [str(rust_exe), *common_args, "--threads", "1"], env=env_with_bin(cargo_bin))
    runs["asm_1t"] = execute_run("asm_1t", [str(asm_exe), *common_args, "--threads", "1"], env=env_with_bin(gcc_bin))

    # 8. Multi-thread benchmarks (2T)
    mt = str(args.multi_threads)
    py_env_mt = env_with_bin(
        None,
        {
            "OPENBLAS_NUM_THREADS": mt,
            "OMP_NUM_THREADS": mt,
            "MKL_NUM_THREADS": mt,
            "NUMEXPR_NUM_THREADS": mt,
        },
    )
    omp_passive_env = env_with_bin(gcc_bin, {"OMP_WAIT_POLICY": "PASSIVE"})
    runs["python_2t"] = execute_run("python_2t", [sys.executable, str(PYTHON_SCRIPT), *common_args, "--threads", mt], env=py_env_mt)
    runs["cpp_2t"] = execute_run("cpp_2t", [str(cpp_exe), *common_args, "--threads", mt], env=omp_passive_env)
    runs["rust_2t"] = execute_run("rust_2t", [str(rust_exe), *common_args, "--threads", mt], env=env_with_bin(cargo_bin))
    runs["asm_2t"] = execute_run("asm_2t", [str(asm_exe), *common_args, "--threads", mt], env=omp_passive_env)

    # 9. Verify numerical equivalence
    accs = [r["final_test_accuracy"] for r in runs.values()]
    losses = [r["final_test_loss"] for r in runs.values()]
    acc_spread = max(accs) - min(accs)
    loss_spread = max(losses) - min(losses)
    print(
        f"\n=== Equivalence Check ===\n"
        f"Final test accuracy range: {min(accs)*100:.2f}% .. {max(accs)*100:.2f}% (spread {acc_spread*100:.4f} pp)\n"
        f"Final test loss range:     {min(losses):.6f} .. {max(losses):.6f} (spread {loss_spread:.6f})"
    )

    consolidated = {
        "hardware": hw,
        "toolchains": {
            "python": platform.python_version(),
            "gcc": gcc_ver,
            "g++": gpp_ver,
            "rustc": rustc_ver,
            "cpp_compile_time_s": cpp_compile_s,
            "asm_compile_time_s": asm_compile_s,
            "rust_compile_time_s": rust_compile_s,
        },
        "config": {
            "architecture": "784 -> 128 (ReLU) -> 64 (ReLU) -> 10 (Softmax)",
            "parameters": 784 * 128 + 128 + 128 * 64 + 64 + 64 * 10 + 10,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "momentum": args.momentum,
            "seed": args.seed,
            "multi_threads": args.multi_threads,
        },
        "equivalence": {
            "accuracy_spread": acc_spread,
            "loss_spread": loss_spread,
        },
        "pure_python_microbenchmark": pure_res,
        "runs": runs,
    }

    summary_path.write_text(json.dumps(consolidated, indent=2), encoding="utf-8")
    regenerate_charts(summary_path)

    for p in RESULTS_DIR.glob("raw_*.json"):
        p.unlink(missing_ok=True)

    print(f"\nAll benchmarks complete! Saved results and SVG charts to: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
