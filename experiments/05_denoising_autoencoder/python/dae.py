#!/usr/bin/env python3
"""
Fashion-MNIST Denoising Autoencoder (784 -> 128 -> 32 -> 128 -> 784, MSE, AdamW)
Implemented from scratch in Python + NumPy (no PyTorch/TensorFlow).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np


IN_DIM = 784
H1_DIM = 128
LATENT_DIM = 32
H2_DIM = 128
OUT_DIM = 784
N_TRAIN = 20000
N_TEST = 5000
N_STREAM = 1000
SAMPLE_INDICES = [19, 2, 1, 13, 6, 8, 4, 9, 18, 0]


class SplitMix64:
    """Deterministic PRNG matching C++, Rust, and ASM implementations."""

    MASK = (1 << 64) - 1

    def __init__(self, seed: int) -> None:
        self.state = seed & self.MASK

    def next_u64(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & self.MASK
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & self.MASK
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & self.MASK
        return (z ^ (z >> 31)) & self.MASK

    def next_f64_open01(self) -> float:
        return ((self.next_u64() >> 11) + 0.5) * (1.0 / 9007199254740992.0)

    def normal_f32(self, shape: tuple[int, ...], std: float) -> np.ndarray:
        n = 1
        for d in shape:
            n *= d
        out = np.empty(n, dtype=np.float32)
        i = 0
        two_pi = 2.0 * math.pi
        while i < n:
            u1 = self.next_f64_open01()
            u2 = self.next_f64_open01()
            r = math.sqrt(-2.0 * math.log(u1)) * std
            theta = two_pi * u2
            out[i] = np.float32(r * math.cos(theta))
            if i + 1 < n:
                out[i + 1] = np.float32(r * math.sin(theta))
            i += 2
        return out.reshape(shape)

    def shuffle_indices(self, n: int) -> np.ndarray:
        idx = list(range(n))
        for i in range(n - 1, 0, -1):
            j = self.next_u64() % (i + 1)
            idx[i], idx[j] = idx[j], idx[i]
        return np.array(idx, dtype=np.int32)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return np.float32(1.0) / (np.float32(1.0) + np.exp(-x))


class DenoisingAutoencoder:
    def __init__(self, rng: SplitMix64) -> None:
        self.W1 = rng.normal_f32((IN_DIM, H1_DIM), math.sqrt(2.0 / IN_DIM))
        self.b1 = np.zeros(H1_DIM, dtype=np.float32)
        self.W2 = rng.normal_f32((H1_DIM, LATENT_DIM), math.sqrt(2.0 / H1_DIM))
        self.b2 = np.zeros(LATENT_DIM, dtype=np.float32)
        self.W3 = rng.normal_f32((LATENT_DIM, H2_DIM), math.sqrt(2.0 / LATENT_DIM))
        self.b3 = np.zeros(H2_DIM, dtype=np.float32)
        self.W4 = rng.normal_f32((H2_DIM, OUT_DIM), math.sqrt(1.0 / H2_DIM))
        self.b4 = np.zeros(OUT_DIM, dtype=np.float32)

        self.params = [
            (self.W1, True),
            (self.b1, False),
            (self.W2, True),
            (self.b2, False),
            (self.W3, True),
            (self.b3, False),
            (self.W4, True),
            (self.b4, False),
        ]
        self.m = [np.zeros_like(p) for p, _ in self.params]
        self.v = [np.zeros_like(p) for p, _ in self.params]
        self.step_num = 0

    def train_batch(self, x_noisy: np.ndarray, x_clean: np.ndarray, lr: float, wd: float) -> float:
        b = x_noisy.shape[0]
        # Forward
        h1 = np.maximum(x_noisy @ self.W1 + self.b1, np.float32(0.0))
        z = np.maximum(h1 @ self.W2 + self.b2, np.float32(0.0))
        h2 = np.maximum(z @ self.W3 + self.b3, np.float32(0.0))
        y_hat = sigmoid(h2 @ self.W4 + self.b4)

        diff = y_hat - x_clean
        mse = float(np.mean(diff * diff, dtype=np.float64))

        # Backward
        scale = np.float32(2.0 / (b * OUT_DIM))
        dz4 = scale * diff * y_hat * (np.float32(1.0) - y_hat)
        dW4 = h2.T @ dz4
        db4 = np.sum(dz4, axis=0)

        dh2 = dz4 @ self.W4.T
        dz3 = dh2 * (h2 > np.float32(0.0))
        dW3 = z.T @ dz3
        db3 = np.sum(dz3, axis=0)

        dz = dz3 @ self.W3.T
        dz2 = dz * (z > np.float32(0.0))
        dW2 = h1.T @ dz2
        db2 = np.sum(dz2, axis=0)

        dh1 = dz2 @ self.W2.T
        dz1 = dh1 * (h1 > np.float32(0.0))
        dW1 = x_noisy.T @ dz1
        db1 = np.sum(dz1, axis=0)

        grads = [dW1, db1, dW2, db2, dW3, db3, dW4, db4]

        # AdamW
        self.step_num += 1
        b1_c = np.float32(0.9)
        b2_c = np.float32(0.999)
        one_m_b1 = np.float32(0.1)
        one_m_b2 = np.float32(0.001)
        bc1 = np.float32(1.0 / (1.0 - 0.9 ** self.step_num))
        bc2 = np.float32(1.0 / (1.0 - 0.999 ** self.step_num))
        lr_f = np.float32(lr)
        wd_f = np.float32(wd)
        eps_f = np.float32(1e-8)

        for i, ((p, use_wd), g) in enumerate(zip(self.params, grads)):
            mi = self.m[i]
            vi = self.v[i]
            mi *= b1_c
            mi += one_m_b1 * g
            vi *= b2_c
            vi += one_m_b2 * (g * g)
            m_hat = mi * bc1
            v_hat = vi * bc2
            if use_wd and wd > 0.0:
                p -= lr_f * (m_hat / (np.sqrt(v_hat) + eps_f) + wd_f * p)
            else:
                p -= lr_f * (m_hat / (np.sqrt(v_hat) + eps_f))

        return mse

    def reconstruct_batch(self, x_noisy: np.ndarray, eval_b: int = 128) -> np.ndarray:
        n = x_noisy.shape[0]
        out = np.empty((n, OUT_DIM), dtype=np.float32)
        for s in range(0, n, eval_b):
            e = min(s + eval_b, n)
            h1 = np.maximum(x_noisy[s:e] @ self.W1 + self.b1, np.float32(0.0))
            z = np.maximum(h1 @ self.W2 + self.b2, np.float32(0.0))
            h2 = np.maximum(z @ self.W3 + self.b3, np.float32(0.0))
            out[s:e] = sigmoid(h2 @ self.W4 + self.b4)
        return out

    def denoise_1by1(self, x_noisy: np.ndarray, n: int) -> np.ndarray:
        out = np.empty((n, OUT_DIM), dtype=np.float32)
        zero = np.float32(0.0)
        for i in range(n):
            h1 = np.maximum(x_noisy[i] @ self.W1 + self.b1, zero)
            z = np.maximum(h1 @ self.W2 + self.b2, zero)
            h2 = np.maximum(z @ self.W3 + self.b3, zero)
            out[i] = sigmoid(h2 @ self.W4 + self.b4)
        return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Fashion-MNIST Denoising Autoencoder in Python (NumPy)")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    t_load0 = time.perf_counter()
    train_clean = np.fromfile(args.data_dir / "train_clean.bin", dtype=np.float32).reshape(N_TRAIN, IN_DIM)
    train_noisy = np.fromfile(args.data_dir / "train_noisy.bin", dtype=np.float32).reshape(N_TRAIN, IN_DIM)
    test_clean = np.fromfile(args.data_dir / "test_clean.bin", dtype=np.float32).reshape(N_TEST, IN_DIM)
    test_noisy = np.fromfile(args.data_dir / "test_noisy.bin", dtype=np.float32).reshape(N_TEST, IN_DIM)
    load_time_s = time.perf_counter() - t_load0

    rng = SplitMix64(args.seed)
    t_init0 = time.perf_counter()
    ae = DenoisingAutoencoder(rng)
    init_time_s = time.perf_counter() - t_init0

    total_params = sum(p.size for p, _ in ae.params)
    openblas_t = os.environ.get("OPENBLAS_NUM_THREADS", "default")
    print(
        f"[Python/NumPy {np.__version__}] DAE(784->128->32->128->784) | params={total_params:,} | "
        f"threads={args.threads} (OPENBLAS={openblas_t}) | epochs={args.epochs} | B={args.batch_size}",
        flush=True,
    )

    total_train_s = 0.0
    total_eval_s = 0.0
    history = []

    for ep in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        indices = rng.shuffle_indices(N_TRAIN)
        mse_sum = 0.0
        n_batches = 0
        for s in range(0, N_TRAIN, args.batch_size):
            e = min(s + args.batch_size, N_TRAIN)
            idx = indices[s:e]
            mse_sum += ae.train_batch(train_noisy[idx], train_clean[idx], args.lr, args.weight_decay)
            n_batches += 1
        ep_train_s = time.perf_counter() - t0
        total_train_s += ep_train_s

        te0 = time.perf_counter()
        recon = ae.reconstruct_batch(test_noisy, 128)
        ep_eval_s = time.perf_counter() - te0
        total_eval_s += ep_eval_s

        train_mse = mse_sum / n_batches
        test_mse = float(np.mean((recon - test_clean) ** 2, dtype=np.float64))
        test_psnr = 10.0 * math.log10(1.0 / test_mse)
        history.append(
            {
                "epoch": ep,
                "train_mse": train_mse,
                "test_mse": test_mse,
                "test_psnr_db": test_psnr,
                "train_time_s": ep_train_s,
                "eval_time_s": ep_eval_s,
            }
        )
        print(
            f"  Epoch {ep:2d}/{args.epochs} | train_mse={train_mse:.5f} | test_mse={test_mse:.5f} | "
            f"PSNR={test_psnr:.2f} dB | train={ep_train_s:.3f}s",
            flush=True,
        )

    # Single-image real-time denoising benchmark (batch=1 over 1,000 test images)
    t_str0 = time.perf_counter()
    stream_out = ae.denoise_1by1(test_noisy, N_STREAM)
    infer_1000_s = time.perf_counter() - t_str0
    infer_ips = N_STREAM / infer_1000_s

    final_recon = ae.reconstruct_batch(test_noisy, 128)
    final_test_mse = float(np.mean((final_recon - test_clean) ** 2, dtype=np.float64))
    final_test_psnr = 10.0 * math.log10(1.0 / final_test_mse)
    train_ips = (N_TRAIN * args.epochs) / total_train_s

    sample_recon = [[round(float(v), 4) for v in final_recon[idx]] for idx in SAMPLE_INDICES]

    print(
        f"[Python/NumPy] Done | train={total_train_s:.3f}s ({train_ips:,.0f} img/s) | "
        f"infer_1000(B=1)={infer_1000_s:.3f}s ({infer_ips:,.0f} img/s) | "
        f"test_mse={final_test_mse:.5f} | PSNR={final_test_psnr:.2f} dB",
        flush=True,
    )

    result = {
        "language": "Python (NumPy)",
        "runtime": f"CPython {os.sys.version.split()[0]} + NumPy {np.__version__}",
        "threads": args.threads,
        "parameters": total_params,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "seed": args.seed,
        "load_time_s": load_time_s,
        "init_time_s": init_time_s,
        "total_train_time_s": total_train_s,
        "total_eval_time_s": total_eval_s,
        "train_img_per_sec": train_ips,
        "infer_1000_s": infer_1000_s,
        "infer_img_per_sec": infer_ips,
        "final_train_mse": history[-1]["train_mse"],
        "final_test_mse": final_test_mse,
        "final_test_psnr_db": final_test_psnr,
        "sample_indices": SAMPLE_INDICES,
        "sample_recon": sample_recon,
        "history": history,
    }
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
