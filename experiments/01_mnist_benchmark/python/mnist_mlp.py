#!/usr/bin/env python3
"""
MNIST Multi-Layer Perceptron (784 -> 128 -> 64 -> 10) in Python + NumPy.

Implements forward pass, backpropagation, and mini-batch SGD with momentum
from scratch using NumPy float32 operations, plus an optional pure-Python
micro-benchmark mode (--pure-python-batches N) to measure interpreted loop
overhead without NumPy vectorization.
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

INPUT_DIM = 784
HIDDEN1_DIM = 128
HIDDEN2_DIM = 64
OUTPUT_DIM = 10
MASK64 = (1 << 64) - 1


class SplitMix64:
    """Deterministic 64-bit PRNG identical across Python, C++, and Rust."""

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


def load_idx_images(path: Path) -> np.ndarray:
    with path.open("rb") as f:
        magic, count, rows, cols = struct.unpack(">IIII", f.read(16))
        if magic != 2051:
            raise ValueError(f"Invalid MNIST image magic {magic} in {path}")
        raw = np.frombuffer(f.read(count * rows * cols), dtype=np.uint8)
    return raw.reshape(count, rows * cols).astype(np.float32) * np.float32(1.0 / 255.0)


def load_idx_labels(path: Path) -> np.ndarray:
    with path.open("rb") as f:
        magic, count = struct.unpack(">II", f.read(8))
        if magic != 2049:
            raise ValueError(f"Invalid MNIST label magic {magic} in {path}")
        raw = np.frombuffer(f.read(count), dtype=np.uint8)
    return raw.copy()


class MnistMLP:
    """3-layer MLP: 784 -> 128 (ReLU) -> 64 (ReLU) -> 10 (Softmax)."""

    def __init__(self, rng: SplitMix64) -> None:
        self.W1 = rng.fill_normal_f32(INPUT_DIM * HIDDEN1_DIM, math.sqrt(2.0 / INPUT_DIM)).reshape(
            INPUT_DIM, HIDDEN1_DIM
        )
        self.b1 = np.zeros(HIDDEN1_DIM, dtype=np.float32)

        self.W2 = rng.fill_normal_f32(HIDDEN1_DIM * HIDDEN2_DIM, math.sqrt(2.0 / HIDDEN1_DIM)).reshape(
            HIDDEN1_DIM, HIDDEN2_DIM
        )
        self.b2 = np.zeros(HIDDEN2_DIM, dtype=np.float32)

        self.W3 = rng.fill_normal_f32(HIDDEN2_DIM * OUTPUT_DIM, math.sqrt(1.0 / HIDDEN2_DIM)).reshape(
            HIDDEN2_DIM, OUTPUT_DIM
        )
        self.b3 = np.zeros(OUTPUT_DIM, dtype=np.float32)

        # Momentum velocities
        self.vW1 = np.zeros_like(self.W1)
        self.vb1 = np.zeros_like(self.b1)
        self.vW2 = np.zeros_like(self.W2)
        self.vb2 = np.zeros_like(self.b2)
        self.vW3 = np.zeros_like(self.W3)
        self.vb3 = np.zeros_like(self.b3)

    def train_batch(
        self,
        X: np.ndarray,
        y: np.ndarray,
        lr: float,
        momentum: float,
    ) -> float:
        b = X.shape[0]
        inv_b = np.float32(1.0 / b)
        lr_f = np.float32(lr)
        mom_f = np.float32(momentum)

        # Forward pass
        Z1 = X @ self.W1 + self.b1
        A1 = np.maximum(Z1, np.float32(0.0))

        Z2 = A1 @ self.W2 + self.b2
        A2 = np.maximum(Z2, np.float32(0.0))

        Z3 = A2 @ self.W3 + self.b3
        Z3_shifted = Z3 - np.max(Z3, axis=1, keepdims=True)
        exp_Z3 = np.exp(Z3_shifted)
        P = exp_Z3 / np.sum(exp_Z3, axis=1, keepdims=True)

        # Cross-entropy loss sum
        rows = np.arange(b)
        correct_probs = np.maximum(P[rows, y], np.float32(1e-12))
        loss_sum = float(-np.sum(np.log(correct_probs)))

        # Backward pass
        dZ3 = P.copy()
        dZ3[rows, y] -= np.float32(1.0)
        dZ3 *= inv_b

        dW3 = A2.T @ dZ3
        db3 = np.sum(dZ3, axis=0)

        dA2 = dZ3 @ self.W3.T
        dZ2 = dA2 * (Z2 > 0.0)

        dW2 = A1.T @ dZ2
        db2 = np.sum(dZ2, axis=0)

        dA1 = dZ2 @ self.W2.T
        dZ1 = dA1 * (Z1 > 0.0)

        dW1 = X.T @ dZ1
        db1 = np.sum(dZ1, axis=0)

        # SGD with momentum
        self.vW3 = mom_f * self.vW3 + dW3
        self.W3 -= lr_f * self.vW3
        self.vb3 = mom_f * self.vb3 + db3
        self.b3 -= lr_f * self.vb3

        self.vW2 = mom_f * self.vW2 + dW2
        self.W2 -= lr_f * self.vW2
        self.vb2 = mom_f * self.vb2 + db2
        self.b2 -= lr_f * self.vb2

        self.vW1 = mom_f * self.vW1 + dW1
        self.W1 -= lr_f * self.vW1
        self.vb1 = mom_f * self.vb1 + db1
        self.b1 -= lr_f * self.vb1

        return loss_sum

    def evaluate(self, X: np.ndarray, y: np.ndarray, batch_size: int = 256) -> Tuple[float, float]:
        n = X.shape[0]
        loss_sum = 0.0
        correct = 0
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            xb = X[start:end]
            yb = y[start:end]
            b = end - start

            Z1 = xb @ self.W1 + self.b1
            A1 = np.maximum(Z1, np.float32(0.0))
            Z2 = A1 @ self.W2 + self.b2
            A2 = np.maximum(Z2, np.float32(0.0))
            Z3 = A2 @ self.W3 + self.b3

            Z3_shifted = Z3 - np.max(Z3, axis=1, keepdims=True)
            exp_Z3 = np.exp(Z3_shifted)
            P = exp_Z3 / np.sum(exp_Z3, axis=1, keepdims=True)

            rows = np.arange(b)
            correct_probs = np.maximum(P[rows, yb], np.float32(1e-12))
            loss_sum += float(-np.sum(np.log(correct_probs)))
            preds = np.argmax(Z3, axis=1)
            correct += int(np.sum(preds == yb))

        return loss_sum / n, correct / n


def run_pure_python_microbenchmark(
    train_x: np.ndarray,
    train_y: np.ndarray,
    mlp: MnistMLP,
    batch_size: int,
    num_batches: int,
    lr: float,
    momentum: float,
) -> dict:
    """Measure pure CPython nested-loop matmul/backprop speed (no NumPy in compute)."""
    W1 = mlp.W1.tolist()
    b1 = mlp.b1.tolist()
    W2 = mlp.W2.tolist()
    b2 = mlp.b2.tolist()
    W3 = mlp.W3.tolist()
    b3 = mlp.b3.tolist()

    vW1 = [[0.0] * HIDDEN1_DIM for _ in range(INPUT_DIM)]
    vb1 = [0.0] * HIDDEN1_DIM
    vW2 = [[0.0] * HIDDEN2_DIM for _ in range(HIDDEN1_DIM)]
    vb2 = [0.0] * HIDDEN2_DIM
    vW3 = [[0.0] * OUTPUT_DIM for _ in range(HIDDEN2_DIM)]
    vb3 = [0.0] * OUTPUT_DIM

    batches_x = [train_x[i * batch_size : (i + 1) * batch_size].tolist() for i in range(num_batches)]
    batches_y = [train_y[i * batch_size : (i + 1) * batch_size].tolist() for i in range(num_batches)]

    t0 = time.perf_counter()
    total_loss = 0.0
    total_samples = 0

    for xb, yb in zip(batches_x, batches_y):
        b = len(xb)
        inv_b = 1.0 / b
        total_samples += b

        # Forward Layer 1
        Z1 = [[0.0] * HIDDEN1_DIM for _ in range(b)]
        A1 = [[0.0] * HIDDEN1_DIM for _ in range(b)]
        for i in range(b):
            xi = xb[i]
            z1i = b1[:]
            for k in range(INPUT_DIM):
                xik = xi[k]
                w1k = W1[k]
                for j in range(HIDDEN1_DIM):
                    z1i[j] += xik * w1k[j]
            Z1[i] = z1i
            A1[i] = [v if v > 0.0 else 0.0 for v in z1i]

        # Forward Layer 2
        Z2 = [[0.0] * HIDDEN2_DIM for _ in range(b)]
        A2 = [[0.0] * HIDDEN2_DIM for _ in range(b)]
        for i in range(b):
            a1i = A1[i]
            z2i = b2[:]
            for k in range(HIDDEN1_DIM):
                a1ik = a1i[k]
                w2k = W2[k]
                for j in range(HIDDEN2_DIM):
                    z2i[j] += a1ik * w2k[j]
            Z2[i] = z2i
            A2[i] = [v if v > 0.0 else 0.0 for v in z2i]

        # Forward Layer 3 + Softmax
        dZ3 = [[0.0] * OUTPUT_DIM for _ in range(b)]
        for i in range(b):
            a2i = A2[i]
            z3i = b3[:]
            for k in range(HIDDEN2_DIM):
                a2ik = a2i[k]
                w3k = W3[k]
                for j in range(OUTPUT_DIM):
                    z3i[j] += a2ik * w3k[j]
            m = max(z3i)
            exps = [math.exp(v - m) for v in z3i]
            s = sum(exps)
            probs = [v / s for v in exps]
            yi = yb[i]
            total_loss += -math.log(max(probs[yi], 1e-12))
            probs[yi] -= 1.0
            dZ3[i] = [v * inv_b for v in probs]

        # Backward Layer 3
        dW3 = [[0.0] * OUTPUT_DIM for _ in range(HIDDEN2_DIM)]
        db3 = [0.0] * OUTPUT_DIM
        for i in range(b):
            dz3i = dZ3[i]
            a2i = A2[i]
            for j in range(OUTPUT_DIM):
                db3[j] += dz3i[j]
            for k in range(HIDDEN2_DIM):
                a2ik = a2i[k]
                dw3k = dW3[k]
                for j in range(OUTPUT_DIM):
                    dw3k[j] += a2ik * dz3i[j]

        dZ2 = [[0.0] * HIDDEN2_DIM for _ in range(b)]
        for i in range(b):
            dz3i = dZ3[i]
            z2i = Z2[i]
            dz2i = dZ2[i]
            for k in range(HIDDEN2_DIM):
                if z2i[k] > 0.0:
                    w3k = W3[k]
                    acc = 0.0
                    for j in range(OUTPUT_DIM):
                        acc += dz3i[j] * w3k[j]
                    dz2i[k] = acc

        # Backward Layer 2
        dW2 = [[0.0] * HIDDEN2_DIM for _ in range(HIDDEN1_DIM)]
        db2 = [0.0] * HIDDEN2_DIM
        for i in range(b):
            dz2i = dZ2[i]
            a1i = A1[i]
            for j in range(HIDDEN2_DIM):
                db2[j] += dz2i[j]
            for k in range(HIDDEN1_DIM):
                a1ik = a1i[k]
                dw2k = dW2[k]
                for j in range(HIDDEN2_DIM):
                    dw2k[j] += a1ik * dz2i[j]

        dZ1 = [[0.0] * HIDDEN1_DIM for _ in range(b)]
        for i in range(b):
            dz2i = dZ2[i]
            z1i = Z1[i]
            dz1i = dZ1[i]
            for k in range(HIDDEN1_DIM):
                if z1i[k] > 0.0:
                    w2k = W2[k]
                    acc = 0.0
                    for j in range(HIDDEN2_DIM):
                        acc += dz2i[j] * w2k[j]
                    dz1i[k] = acc

        # Backward Layer 1
        dW1 = [[0.0] * HIDDEN1_DIM for _ in range(INPUT_DIM)]
        db1 = [0.0] * HIDDEN1_DIM
        for i in range(b):
            dz1i = dZ1[i]
            xi = xb[i]
            for j in range(HIDDEN1_DIM):
                db1[j] += dz1i[j]
            for k in range(INPUT_DIM):
                xik = xi[k]
                dw1k = dW1[k]
                for j in range(HIDDEN1_DIM):
                    dw1k[j] += xik * dz1i[j]

        # SGD Momentum update
        for W, vW, dW in ((W3, vW3, dW3), (W2, vW2, dW2), (W1, vW1, dW1)):
            for row_w, row_v, row_d in zip(W, vW, dW):
                for j in range(len(row_w)):
                    vj = momentum * row_v[j] + row_d[j]
                    row_v[j] = vj
                    row_w[j] -= lr * vj
        for bv, vbv, dbv in ((b3, vb3, db3), (b2, vb2, db2), (b1, vb1, db1)):
            for j in range(len(bv)):
                vj = momentum * vbv[j] + dbv[j]
                vbv[j] = vj
                bv[j] -= lr * vj

    elapsed = time.perf_counter() - t0
    samples_per_sec = total_samples / elapsed
    est_epoch_s = 60000.0 / samples_per_sec
    return {
        "batches_measured": num_batches,
        "samples_measured": total_samples,
        "elapsed_s": elapsed,
        "samples_per_sec": samples_per_sec,
        "estimated_epoch_s": est_epoch_s,
        "estimated_10_epochs_s": est_epoch_s * 10.0,
        "avg_loss": total_loss / total_samples,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="MNIST MLP benchmark in Python (NumPy)")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=1, help="Informational (set OPENBLAS_NUM_THREADS before launch)")
    parser.add_argument("--pure-python-batches", type=int, default=0, help="Run pure-Python micro-benchmark for N batches")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    t_load_start = time.perf_counter()
    train_x = load_idx_images(args.data_dir / "train-images-idx3-ubyte")
    train_y = load_idx_labels(args.data_dir / "train-labels-idx1-ubyte")
    test_x = load_idx_images(args.data_dir / "t10k-images-idx3-ubyte")
    test_y = load_idx_labels(args.data_dir / "t10k-labels-idx1-ubyte")
    load_time_s = time.perf_counter() - t_load_start

    rng = SplitMix64(args.seed)
    t_init_start = time.perf_counter()
    mlp = MnistMLP(rng)
    init_time_s = time.perf_counter() - t_init_start

    if args.pure_python_batches > 0:
        print(f"[Python Pure] Running micro-benchmark for {args.pure_python_batches} batches (batch_size={args.batch_size})...")
        res = run_pure_python_microbenchmark(
            train_x, train_y, mlp, args.batch_size, args.pure_python_batches, args.lr, args.momentum
        )
        print(
            f"[Python Pure] {res['samples_measured']} samples in {res['elapsed_s']:.3f}s "
            f"({res['samples_per_sec']:.1f} samples/s) -> est. 10 epochs: {res['estimated_10_epochs_s']:.1f}s"
        )
        if args.json_out:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(json.dumps(res, indent=2), encoding="utf-8")
        return

    n_train = train_x.shape[0]
    epoch_records = []
    total_train_time_s = 0.0
    total_eval_time_s = 0.0

    openblas_threads = os.environ.get("OPENBLAS_NUM_THREADS", "default")
    print(
        f"[Python/NumPy {np.__version__}] threads={args.threads} (OPENBLAS_NUM_THREADS={openblas_threads}) "
        f"| epochs={args.epochs} | batch_size={args.batch_size} | lr={args.lr} | momentum={args.momentum}"
    )

    for epoch in range(1, args.epochs + 1):
        t_ep_start = time.perf_counter()
        indices = rng.shuffle_indices(n_train)
        loss_sum = 0.0
        for start in range(0, n_train, args.batch_size):
            end = min(start + args.batch_size, n_train)
            idx = indices[start:end]
            loss_sum += mlp.train_batch(train_x[idx], train_y[idx], args.lr, args.momentum)
        ep_train_s = time.perf_counter() - t_ep_start
        total_train_time_s += ep_train_s

        t_ev_start = time.perf_counter()
        test_loss, test_acc = mlp.evaluate(test_x, test_y)
        ep_eval_s = time.perf_counter() - t_ev_start
        total_eval_time_s += ep_eval_s

        train_loss = loss_sum / n_train
        epoch_records.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "test_loss": test_loss,
                "test_accuracy": test_acc,
                "train_time_s": ep_train_s,
                "eval_time_s": ep_eval_s,
            }
        )
        print(
            f"  Epoch {epoch:2d}/{args.epochs} | train_loss={train_loss:.4f} | "
            f"test_loss={test_loss:.4f} | test_acc={test_acc * 100:.2f}% | "
            f"train={ep_train_s:.3f}s | eval={ep_eval_s:.3f}s"
        )

    # Dedicated final inference timing on 10,000 test images (average of 5 passes)
    t_inf_start = time.perf_counter()
    for _ in range(5):
        final_test_loss, final_test_acc = mlp.evaluate(test_x, test_y)
    inference_10k_s = (time.perf_counter() - t_inf_start) / 5.0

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
        "total_train_time_s": total_train_time_s,
        "total_eval_time_s": total_eval_time_s,
        "avg_epoch_train_s": total_train_time_s / args.epochs,
        "train_samples_per_sec": (n_train * args.epochs) / total_train_time_s,
        "inference_10k_s": inference_10k_s,
        "inference_samples_per_sec": test_x.shape[0] / inference_10k_s,
        "final_train_loss": epoch_records[-1]["train_loss"],
        "final_test_loss": final_test_loss,
        "final_test_accuracy": final_test_acc,
        "history": epoch_records,
    }

    print(
        f"[Python/NumPy] Done | total_train={total_train_time_s:.3f}s "
        f"({result['train_samples_per_sec']:.0f} img/s) | "
        f"infer_10k={inference_10k_s * 1000:.1f}ms | final_acc={final_test_acc * 100:.2f}%"
    )

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
