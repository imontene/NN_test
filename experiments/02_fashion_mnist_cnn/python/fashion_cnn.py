#!/usr/bin/env python3
"""
Fashion-MNIST Convolutional Neural Network (CNN) in Python + NumPy.

Architecture (NHWC, zero-padding valid convolutions):
  Input (28x28x1)
  -> Conv1 (1->8, 5x5, valid) -> (24x24x8) -> ReLU -> MaxPool (2x2) -> (12x12x8)
  -> Conv2 (8->16, 3x3, valid) -> (10x10x16) -> ReLU -> MaxPool (2x2) -> (5x5x16 = 400)
  -> FC1 (400->64) -> ReLU
  -> FC2 (64->10) -> Softmax + Cross-Entropy

Total trainable parameters: 27,690.
Uses identical SplitMix64 PRNG, initialization, shuffle, and SGD+Momentum math
as the C++17, Rust, and ASM x86-64 SSE implementations.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import time
from pathlib import Path
from typing import Tuple

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

MASK64 = (1 << 64) - 1

C1_OUT = 8
C1_K = 5
C2_OUT = 16
C2_K = 3
FC1_IN = 5 * 5 * C2_OUT  # 400
FC1_OUT = 64
NUM_CLASSES = 10


class SplitMix64:
    """Deterministic 64-bit PRNG identical across Python, C++, Rust, and ASM."""

    def __init__(self, seed: int) -> None:
        self.state = seed & MASK64

    def next_u64(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & MASK64
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
        return (z ^ (z >> 31)) & MASK64

    def next_f64_open01(self) -> float:
        return ((self.next_u64() >> 11) + 1) * (1.0 / 9007199254740992.0)

    def fill_normal_f32(self, count: int, std_dev: float) -> np.ndarray:
        out = np.empty(count, dtype=np.float32)
        i = 0
        two_pi = 2.0 * math.pi
        while i < count:
            u1 = self.next_f64_open01()
            u2 = self.next_f64_open01()
            r = math.sqrt(-2.0 * math.log(u1)) * std_dev
            theta = two_pi * u2
            out[i] = np.float32(r * math.cos(theta))
            if i + 1 < count:
                out[i + 1] = np.float32(r * math.sin(theta))
            i += 2
        return out

    def shuffle_indices(self, n: int) -> np.ndarray:
        indices = list(range(n))
        for i in range(n - 1, 0, -1):
            j = self.next_u64() % (i + 1)
            indices[i], indices[j] = indices[j], indices[i]
        return np.array(indices, dtype=np.int32)


def load_idx_images_nhwc(path: Path) -> np.ndarray:
    with path.open("rb") as f:
        magic, count, rows, cols = struct.unpack(">IIII", f.read(16))
        if magic != 2051:
            raise ValueError(f"Invalid IDX image magic {magic} in {path}")
        raw = np.frombuffer(f.read(count * rows * cols), dtype=np.uint8)
    return raw.reshape(count, rows, cols, 1).astype(np.float32) * np.float32(1.0 / 255.0)


def load_idx_labels(path: Path) -> np.ndarray:
    with path.open("rb") as f:
        magic, count = struct.unpack(">II", f.read(8))
        if magic != 2049:
            raise ValueError(f"Invalid IDX label magic {magic} in {path}")
        return np.frombuffer(f.read(count), dtype=np.uint8).copy()


def im2col_nhwc(x: np.ndarray, k: int) -> np.ndarray:
    """Extract (B*H_out*W_out, k*k*C) patch matrix from NHWC input x."""
    b, h, w, c = x.shape
    ho = h - k + 1
    wo = w - k + 1
    # sliding_window_view on axes (1, 2) -> shape (B, Ho, Wo, C, k, k)
    win = sliding_window_view(x, (k, k), axis=(1, 2))
    # Transpose to (B, Ho, Wo, k, k, C) so layout matches ((ky*k + kx)*C + c)
    return np.ascontiguousarray(win.transpose(0, 1, 2, 4, 5, 3)).reshape(b * ho * wo, k * k * c)


def col2im_nhwc(dcol: np.ndarray, b: int, h: int, w: int, c: int, k: int) -> np.ndarray:
    """Accumulate (B*Ho*Wo, k*k*C) patch gradients back into NHWC (B, H, W, C)."""
    ho = h - k + 1
    wo = w - k + 1
    dcol_6d = dcol.reshape(b, ho, wo, k, k, c)
    dx = np.zeros((b, h, w, c), dtype=np.float32)
    for ky in range(k):
        for kx in range(k):
            dx[:, ky : ky + ho, kx : kx + wo, :] += dcol_6d[:, :, :, ky, kx, :]
    return dx


def maxpool2x2_forward(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """2x2 stride-2 MaxPool on NHWC (B, 2*Ho, 2*Wo, C) returning (out, argmax_idx)."""
    b, h, w, c = x.shape
    ho = h // 2
    wo = w // 2
    view = x.reshape(b, ho, 2, wo, 2, c).transpose(0, 1, 3, 2, 4, 5).reshape(b, ho, wo, 4, c)
    idx = np.argmax(view, axis=3).astype(np.uint8)
    out = np.take_along_axis(view, idx[:, :, :, None, :], axis=3)[:, :, :, 0, :]
    return np.ascontiguousarray(out), idx


def maxpool2x2_backward(dout: np.ndarray, idx: np.ndarray) -> np.ndarray:
    b, ho, wo, c = dout.shape
    dview = np.zeros((b, ho, wo, 4, c), dtype=np.float32)
    np.put_along_axis(dview, idx[:, :, :, None, :], dout[:, :, :, None, :], axis=3)
    return np.ascontiguousarray(
        dview.reshape(b, ho, wo, 2, 2, c).transpose(0, 1, 3, 2, 4, 5).reshape(b, ho * 2, wo * 2, c)
    )


class FashionCNN:
    """Conv1(1->8,5x5) -> Pool -> Conv2(8->16,3x3) -> Pool -> FC1(400->64) -> FC2(64->10)."""

    def __init__(self, rng: SplitMix64) -> None:
        self.W1 = rng.fill_normal_f32(25 * C1_OUT, math.sqrt(2.0 / 25.0)).reshape(25, C1_OUT)
        self.b1 = np.zeros(C1_OUT, dtype=np.float32)

        self.W2 = rng.fill_normal_f32((9 * C1_OUT) * C2_OUT, math.sqrt(2.0 / (9 * C1_OUT))).reshape(
            9 * C1_OUT, C2_OUT
        )
        self.b2 = np.zeros(C2_OUT, dtype=np.float32)

        self.W3 = rng.fill_normal_f32(FC1_IN * FC1_OUT, math.sqrt(2.0 / FC1_IN)).reshape(FC1_IN, FC1_OUT)
        self.b3 = np.zeros(FC1_OUT, dtype=np.float32)

        self.W4 = rng.fill_normal_f32(FC1_OUT * NUM_CLASSES, math.sqrt(1.0 / FC1_OUT)).reshape(
            FC1_OUT, NUM_CLASSES
        )
        self.b4 = np.zeros(NUM_CLASSES, dtype=np.float32)

        # Momentum velocities
        self.vW1 = np.zeros_like(self.W1)
        self.vb1 = np.zeros_like(self.b1)
        self.vW2 = np.zeros_like(self.W2)
        self.vb2 = np.zeros_like(self.b2)
        self.vW3 = np.zeros_like(self.W3)
        self.vb3 = np.zeros_like(self.b3)
        self.vW4 = np.zeros_like(self.W4)
        self.vb4 = np.zeros_like(self.b4)

    def train_batch(self, X: np.ndarray, y: np.ndarray, lr: float, momentum: float) -> float:
        b = X.shape[0]
        inv_b = np.float32(1.0 / b)
        lr_f = np.float32(lr)
        mom_f = np.float32(momentum)

        # Forward Conv1 + ReLU + MaxPool1
        col1 = im2col_nhwc(X, C1_K)  # (B*576, 25)
        Z1 = col1 @ self.W1 + self.b1  # (B*576, 8)
        A1 = np.maximum(Z1, np.float32(0.0)).reshape(b, 24, 24, C1_OUT)
        P1, idx1 = maxpool2x2_forward(A1)  # (B, 12, 12, 8)

        # Forward Conv2 + ReLU + MaxPool2
        col2 = im2col_nhwc(P1, C2_K)  # (B*100, 72)
        Z2 = col2 @ self.W2 + self.b2  # (B*100, 16)
        A2 = np.maximum(Z2, np.float32(0.0)).reshape(b, 10, 10, C2_OUT)
        P2, idx2 = maxpool2x2_forward(A2)  # (B, 5, 5, 16)
        flat = P2.reshape(b, FC1_IN)

        # Forward FC1 + ReLU
        Z3 = flat @ self.W3 + self.b3  # (B, 64)
        A3 = np.maximum(Z3, np.float32(0.0))

        # Forward FC2 + Softmax + Cross-Entropy
        Z4 = A3 @ self.W4 + self.b4  # (B, 10)
        Z4_s = Z4 - np.max(Z4, axis=1, keepdims=True)
        exp_Z4 = np.exp(Z4_s)
        Probs = exp_Z4 / np.sum(exp_Z4, axis=1, keepdims=True)

        rows = np.arange(b)
        py = np.maximum(Probs[rows, y], np.float32(1e-12))
        loss_sum = float(-np.sum(np.log(py)))

        # Backward FC2
        dZ4 = Probs.copy()
        dZ4[rows, y] -= np.float32(1.0)
        dZ4 *= inv_b

        dW4 = A3.T @ dZ4
        db4 = np.sum(dZ4, axis=0)

        # Backward FC1
        dA3 = dZ4 @ self.W4.T
        dZ3 = dA3 * (Z3 > 0.0)

        dW3 = flat.T @ dZ3
        db3 = np.sum(dZ3, axis=0)

        # Backward MaxPool2 + ReLU2 + Conv2
        dP2 = (dZ3 @ self.W3.T).reshape(b, 5, 5, C2_OUT)
        dA2 = maxpool2x2_backward(dP2, idx2).reshape(b * 100, C2_OUT)
        dZ2 = dA2 * (Z2 > 0.0)

        dW2 = col2.T @ dZ2
        db2 = np.sum(dZ2, axis=0)
        dCol2 = dZ2 @ self.W2.T
        dP1 = col2im_nhwc(dCol2, b, 12, 12, C1_OUT, C2_K)

        # Backward MaxPool1 + ReLU1 + Conv1
        dA1 = maxpool2x2_backward(dP1, idx1).reshape(b * 576, C1_OUT)
        dZ1 = dA1 * (Z1 > 0.0)

        dW1 = col1.T @ dZ1
        db1 = np.sum(dZ1, axis=0)

        # SGD with momentum
        for param, vel, grad in (
            (self.W4, self.vW4, dW4),
            (self.b4, self.vb4, db4),
            (self.W3, self.vW3, dW3),
            (self.b3, self.vb3, db3),
            (self.W2, self.vW2, dW2),
            (self.b2, self.vb2, db2),
            (self.W1, self.vW1, dW1),
            (self.b1, self.vb1, db1),
        ):
            vel *= mom_f
            vel += grad
            param -= lr_f * vel

        return loss_sum

    def evaluate(self, X: np.ndarray, y: np.ndarray, batch_size: int = 32) -> Tuple[float, float]:
        n = X.shape[0]
        loss_sum = 0.0
        correct = 0
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            xb = X[start:end]
            yb = y[start:end]
            b = end - start

            col1 = im2col_nhwc(xb, C1_K)
            A1 = np.maximum(col1 @ self.W1 + self.b1, np.float32(0.0)).reshape(b, 24, 24, C1_OUT)
            P1, _ = maxpool2x2_forward(A1)

            col2 = im2col_nhwc(P1, C2_K)
            A2 = np.maximum(col2 @ self.W2 + self.b2, np.float32(0.0)).reshape(b, 10, 10, C2_OUT)
            P2, _ = maxpool2x2_forward(A2)

            A3 = np.maximum(P2.reshape(b, FC1_IN) @ self.W3 + self.b3, np.float32(0.0))
            Z4 = A3 @ self.W4 + self.b4

            Z4_s = Z4 - np.max(Z4, axis=1, keepdims=True)
            exp_Z4 = np.exp(Z4_s)
            Probs = exp_Z4 / np.sum(exp_Z4, axis=1, keepdims=True)

            rows = np.arange(b)
            py = np.maximum(Probs[rows, yb], np.float32(1e-12))
            loss_sum += float(-np.sum(np.log(py)))
            correct += int(np.sum(np.argmax(Z4, axis=1) == yb))

        return loss_sum / n, correct / n


def main() -> None:
    parser = argparse.ArgumentParser(description="Fashion-MNIST CNN benchmark in Python (NumPy)")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--train-samples", type=int, default=20000, help="Number of training samples (0 = all 60000)")
    parser.add_argument("--lr", type=float, default=0.02)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    t_load0 = time.perf_counter()
    train_x = load_idx_images_nhwc(args.data_dir / "train-images-idx3-ubyte")
    train_y = load_idx_labels(args.data_dir / "train-labels-idx1-ubyte")
    test_x = load_idx_images_nhwc(args.data_dir / "t10k-images-idx3-ubyte")
    test_y = load_idx_labels(args.data_dir / "t10k-labels-idx1-ubyte")
    load_time_s = time.perf_counter() - t_load0

    if args.train_samples > 0 and args.train_samples < train_x.shape[0]:
        train_x = train_x[: args.train_samples]
        train_y = train_y[: args.train_samples]

    rng = SplitMix64(args.seed)
    t_init0 = time.perf_counter()
    cnn = FashionCNN(rng)
    init_time_s = time.perf_counter() - t_init0

    n_train = train_x.shape[0]
    epoch_records = []
    total_train_s = 0.0
    total_eval_s = 0.0
    openblas_t = os.environ.get("OPENBLAS_NUM_THREADS", "default")
    print(
        f"[Python/NumPy {np.__version__}] CNN | threads={args.threads} (OPENBLAS={openblas_t}) "
        f"| epochs={args.epochs} | batch_size={args.batch_size} | lr={args.lr} | momentum={args.momentum}",
        flush=True,
    )

    for ep in range(1, args.epochs + 1):
        t_ep0 = time.perf_counter()
        indices = rng.shuffle_indices(n_train)
        loss_sum = 0.0
        for start in range(0, n_train, args.batch_size):
            end = min(start + args.batch_size, n_train)
            idx = indices[start:end]
            loss_sum += cnn.train_batch(train_x[idx], train_y[idx], args.lr, args.momentum)
        ep_train_s = time.perf_counter() - t_ep0
        total_train_s += ep_train_s

        t_ev0 = time.perf_counter()
        test_loss, test_acc = cnn.evaluate(test_x, test_y)
        ep_eval_s = time.perf_counter() - t_ev0
        total_eval_s += ep_eval_s

        train_loss = loss_sum / n_train
        epoch_records.append(
            {
                "epoch": ep,
                "train_loss": train_loss,
                "test_loss": test_loss,
                "test_accuracy": test_acc,
                "train_time_s": ep_train_s,
                "eval_time_s": ep_eval_s,
            }
        )
        print(
            f"  Epoch {ep:2d}/{args.epochs} | train_loss={train_loss:.4f} | "
            f"test_loss={test_loss:.4f} | test_acc={test_acc * 100:.2f}% | "
            f"train={ep_train_s:.3f}s | eval={ep_eval_s:.3f}s",
            flush=True,
        )

    # Dedicated inference timing (average of 3 passes over 10k test images)
    t_inf0 = time.perf_counter()
    for _ in range(3):
        final_test_loss, final_test_acc = cnn.evaluate(test_x, test_y)
    inference_10k_s = (time.perf_counter() - t_inf0) / 3.0

    result = {
        "language": "Python (NumPy)",
        "runtime": f"CPython {os.sys.version.split()[0]} + NumPy {np.__version__}",
        "threads": args.threads,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "momentum": args.momentum,
        "seed": args.seed,
        "load_time_s": load_time_s,
        "init_time_s": init_time_s,
        "total_train_time_s": total_train_s,
        "total_eval_time_s": total_eval_s,
        "avg_epoch_train_s": total_train_s / args.epochs,
        "train_samples_per_sec": (n_train * args.epochs) / total_train_s,
        "inference_10k_s": inference_10k_s,
        "inference_samples_per_sec": test_x.shape[0] / inference_10k_s,
        "final_train_loss": epoch_records[-1]["train_loss"],
        "final_test_loss": final_test_loss,
        "final_test_accuracy": final_test_acc,
        "history": epoch_records,
    }

    print(
        f"[Python/NumPy] Done | total_train={total_train_s:.3f}s "
        f"({result['train_samples_per_sec']:.0f} img/s) | "
        f"infer_10k={inference_10k_s * 1000:.1f}ms | final_acc={final_test_acc * 100:.2f}%",
        flush=True,
    )

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
