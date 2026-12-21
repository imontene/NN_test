#!/usr/bin/env python3
"""
Prepare Fashion-MNIST Denoising Autoencoder dataset (clean + noisy float32 binaries).
Reuses local Fashion-MNIST IDX files from Experiment 02 if present, otherwise downloads them.
"""

from __future__ import annotations

import gzip
import json
import math
import struct
import sys
from pathlib import Path

import numpy as np
import requests


CLASS_NAMES = [
    "Camiseta",
    "Pantalón",
    "Suéter",
    "Vestido",
    "Abrigo",
    "Sandalia",
    "Camisa",
    "Zapatilla",
    "Bolso",
    "Botín",
]

URLS = {
    "train-images-idx3-ubyte": "https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion/train-images-idx3-ubyte.gz",
    "train-labels-idx1-ubyte": "https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion/train-labels-idx1-ubyte.gz",
    "t10k-images-idx3-ubyte": "https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion/t10k-images-idx3-ubyte.gz",
    "t10k-labels-idx1-ubyte": "https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion/t10k-labels-idx1-ubyte.gz",
}


def ensure_raw_idx(raw_dir: Path, filename: str) -> Path:
    exp02_candidate = Path(__file__).resolve().parents[2] / "02_fashion_mnist_cnn" / "data" / filename
    if exp02_candidate.exists():
        return exp02_candidate
    local = raw_dir / filename
    if local.exists():
        return local
    raw_dir.mkdir(parents=True, exist_ok=True)
    url = URLS[filename]
    print(f"Downloading {url} ...", flush=True)
    resp = requests.get(url, timeout=60)
    resp.raise_for_status()
    local.write_bytes(gzip.decompress(resp.content))
    return local


def read_idx_images(path: Path) -> np.ndarray:
    data = path.read_bytes()
    magic, n, rows, cols = struct.unpack(">IIII", data[:16])
    assert magic == 2051 and rows == 28 and cols == 28
    arr = np.frombuffer(data, dtype=np.uint8, offset=16).reshape(n, rows * cols)
    return arr.astype(np.float32) / np.float32(255.0)


def read_idx_labels(path: Path) -> np.ndarray:
    data = path.read_bytes()
    magic, n = struct.unpack(">II", data[:8])
    assert magic == 2049
    return np.frombuffer(data, dtype=np.uint8, offset=8).copy()


def main() -> None:
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "data"
    out_dir.mkdir(parents=True, exist_ok=True)

    train_img_p = ensure_raw_idx(out_dir, "train-images-idx3-ubyte")
    test_img_p = ensure_raw_idx(out_dir, "t10k-images-idx3-ubyte")
    test_lbl_p = ensure_raw_idx(out_dir, "t10k-labels-idx1-ubyte")

    n_train = 20000
    n_test = 5000
    sigma = 0.35

    train_clean = read_idx_images(train_img_p)[:n_train].copy()
    test_clean = read_idx_images(test_img_p)[:n_test].copy()
    test_labels = read_idx_labels(test_lbl_p)[:n_test]

    rng = np.random.default_rng(42)
    train_noise = rng.normal(0.0, sigma, size=train_clean.shape).astype(np.float32)
    test_noise = rng.normal(0.0, sigma, size=test_clean.shape).astype(np.float32)

    train_noisy = np.clip(train_clean + train_noise, 0.0, 1.0).astype(np.float32)
    test_noisy = np.clip(test_clean + test_noise, 0.0, 1.0).astype(np.float32)

    train_clean.tofile(out_dir / "train_clean.bin")
    train_noisy.tofile(out_dir / "train_noisy.bin")
    test_clean.tofile(out_dir / "test_clean.bin")
    test_noisy.tofile(out_dir / "test_noisy.bin")

    noisy_mse = float(np.mean((test_noisy - test_clean) ** 2))
    noisy_psnr = 10.0 * math.log10(1.0 / noisy_mse)

    # Pick first occurrence of each class 0..9 in test set for visual reconstruction grid
    sample_indices = []
    for c in range(10):
        idx = int(np.where(test_labels == c)[0][0])
        sample_indices.append(idx)

    meta = {
        "name": "Fashion-MNIST Denoising Autoencoder (Gaussian sigma=0.35)",
        "input_dim": 784,
        "height": 28,
        "width": 28,
        "n_train": n_train,
        "n_test": n_test,
        "noise_sigma": sigma,
        "baseline_noisy_mse": noisy_mse,
        "baseline_noisy_psnr_db": noisy_psnr,
        "sample_indices": sample_indices,
        "class_names": CLASS_NAMES,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"Prepared Fashion-MNIST Denoising dataset in {out_dir}\n"
        f"  train: {n_train}x784 | test: {n_test}x784 | noise sigma={sigma}\n"
        f"  Noisy baseline: MSE={noisy_mse:.5f} | PSNR={noisy_psnr:.2f} dB\n"
        f"  Sample indices (classes 0..9): {sample_indices}",
        flush=True,
    )


if __name__ == "__main__":
    main()
