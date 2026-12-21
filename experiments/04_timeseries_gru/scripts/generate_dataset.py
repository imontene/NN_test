#!/usr/bin/env python3
"""
Generate the chaotic Mackey-Glass delay differential equation time series
(tau=17, beta=0.2, gamma=0.1, n=10) via RK4 integration and export binary
float32 train/test window tensors for identical loading across Python, C++, Rust, and ASM.

Forecasting task:
  Given a window of T=48 consecutive samples x[t .. t+47],
  predict the future value x[t + 47 + horizon] with horizon=6 steps ahead.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

TAU = 17
BETA = 0.2
GAMMA = 0.1
N_EXP = 10
WARMUP = 1000
SEQ_LEN = 48
HORIZON = 6
N_TRAIN = 6400
N_TEST = 1600


def generate_mackey_glass(total_len: int) -> np.ndarray:
    """Integrate Mackey-Glass DDE with RK4 (step dt=1.0, discrete delay tau=17)."""
    full_len = WARMUP + total_len + TAU + 10
    x = np.zeros(full_len, dtype=np.float64)
    # Classic initial history
    for i in range(TAU + 1):
        x[i] = 1.2 + 0.05 * np.sin(0.2 * i)

    def rhs(cur: float, delayed: float) -> float:
        return BETA * delayed / (1.0 + delayed ** N_EXP) - GAMMA * cur

    for t in range(TAU, full_len - 1):
        xd = x[t - TAU]
        xd_next = x[t - TAU + 1]
        xd_mid = 0.5 * (xd + xd_next)
        xt = x[t]
        k1 = rhs(xt, xd)
        k2 = rhs(xt + 0.5 * k1, xd_mid)
        k3 = rhs(xt + 0.5 * k2, xd_mid)
        k4 = rhs(xt + k3, xd_next)
        x[t + 1] = xt + (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0

    series = x[WARMUP + TAU : WARMUP + TAU + total_len]
    # Standardize to zero mean, unit variance
    mean = float(np.mean(series))
    std = float(np.std(series))
    return ((series - mean) / std).astype(np.float32)


def main() -> None:
    default_dir = Path(__file__).resolve().parent.parent / "data"
    data_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else default_dir
    data_dir.mkdir(parents=True, exist_ok=True)

    meta_path = data_dir / "meta.json"
    if (data_dir / "train_x.bin").exists() and (data_dir / "test_y.bin").exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        print(f"[OK] Mackey-Glass dataset already ready (train={meta['n_train']}, test={meta['n_test']}, T={meta['seq_len']}).")
        return

    needed = N_TRAIN + N_TEST + SEQ_LEN + HORIZON + 5
    series = generate_mackey_glass(needed)

    total_windows = N_TRAIN + N_TEST
    X = np.empty((total_windows, SEQ_LEN), dtype=np.float32)
    Y = np.empty((total_windows,), dtype=np.float32)
    for i in range(total_windows):
        X[i] = series[i : i + SEQ_LEN]
        Y[i] = series[i + SEQ_LEN - 1 + HORIZON]

    train_x, train_y = X[:N_TRAIN], Y[:N_TRAIN]
    test_x, test_y = X[N_TRAIN:], Y[N_TRAIN:]

    # Baseline persistence RMSE (predicting y_hat = x[t + SEQ_LEN - 1])
    baseline_mse = float(np.mean((test_x[:, -1] - test_y) ** 2))
    baseline_rmse = float(np.sqrt(baseline_mse))

    train_x.tofile(data_dir / "train_x.bin")
    train_y.tofile(data_dir / "train_y.bin")
    test_x.tofile(data_dir / "test_x.bin")
    test_y.tofile(data_dir / "test_y.bin")

    meta = {
        "name": "Mackey-Glass Chaotic Time Series (tau=17, RK4)",
        "seq_len": SEQ_LEN,
        "horizon": HORIZON,
        "n_train": N_TRAIN,
        "n_test": N_TEST,
        "baseline_persistence_mse": baseline_mse,
        "baseline_persistence_rmse": baseline_rmse,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"[OK] Generated Mackey-Glass dataset in {data_dir}\n"
        f"     train={N_TRAIN} x {SEQ_LEN}, test={N_TEST} x {SEQ_LEN}, horizon=+{HORIZON}\n"
        f"     persistence baseline: MSE={baseline_mse:.4f}, RMSE={baseline_rmse:.4f}"
    )


if __name__ == "__main__":
    main()
