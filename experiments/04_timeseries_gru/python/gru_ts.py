#!/usr/bin/env python3
"""
Gated Recurrent Unit (GRU) with Backpropagation Through Time (BPTT) from scratch
in Python + NumPy for chaotic time-series forecasting (Mackey-Glass, tau=17, horizon=+6).

Architecture:
  Input x_t (scalar) over T=48 sequential steps
  -> GRU(1 -> 64) [update gate z_t, reset gate r_t, candidate n_t]
  -> Dense(64 -> 1) -> MSE Loss
  Optimizer: AdamW (lr=3e-3, beta1=0.9, beta2=0.999, eps=1e-8, wd=1e-4)

Total trainable parameters: 12,737.
Mathematically equivalent to the C++17, Rust, and ASM x86-64 SSE implementations.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np

HIDDEN_DIM = 64
SEQ_LEN = 48
N_TRAIN = 6400
N_TEST = 1600
MASK64 = (1 << 64) - 1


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
        idx = list(range(n))
        for i in range(n - 1, 0, -1):
            j = self.next_u64() % (i + 1)
            idx[i], idx[j] = idx[j], idx[i]
        return np.array(idx, dtype=np.int32)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return np.float32(1.0) / (np.float32(1.0) + np.exp(-x))


class GruForecaster:
    def __init__(self, rng: SplitMix64) -> None:
        u_std = math.sqrt(1.0 / HIDDEN_DIM)
        self.W_zr = rng.fill_normal_f32(2 * HIDDEN_DIM, 0.2)
        self.U_zr = rng.fill_normal_f32(HIDDEN_DIM * 2 * HIDDEN_DIM, u_std).reshape(HIDDEN_DIM, 2 * HIDDEN_DIM)
        self.b_zr = np.zeros(2 * HIDDEN_DIM, dtype=np.float32)

        self.W_n = rng.fill_normal_f32(HIDDEN_DIM, 0.2)
        self.U_n = rng.fill_normal_f32(HIDDEN_DIM * HIDDEN_DIM, u_std).reshape(HIDDEN_DIM, HIDDEN_DIM)
        self.b_n = np.zeros(HIDDEN_DIM, dtype=np.float32)

        self.W_out = rng.fill_normal_f32(HIDDEN_DIM, u_std)
        self.b_out = np.zeros(1, dtype=np.float32)

        self.params: List[Tuple[np.ndarray, bool]] = [
            (self.W_zr, False),
            (self.U_zr, True),
            (self.b_zr, False),
            (self.W_n, False),
            (self.U_n, True),
            (self.b_n, False),
            (self.W_out, True),
            (self.b_out, False),
        ]
        self.m = [np.zeros_like(p) for p, _ in self.params]
        self.v = [np.zeros_like(p) for p, _ in self.params]
        self.step_num = 0

    def train_batch(self, X: np.ndarray, y: np.ndarray, lr: float, wd: float) -> float:
        b = X.shape[0]
        h_prev = np.zeros((b, HIDDEN_DIM), dtype=np.float32)

        h_hist = np.empty((SEQ_LEN + 1, b, HIDDEN_DIM), dtype=np.float32)
        h_hist[0] = h_prev
        z_hist = np.empty((SEQ_LEN, b, HIDDEN_DIM), dtype=np.float32)
        r_hist = np.empty((SEQ_LEN, b, HIDDEN_DIM), dtype=np.float32)
        rh_hist = np.empty((SEQ_LEN, b, HIDDEN_DIM), dtype=np.float32)
        n_hist = np.empty((SEQ_LEN, b, HIDDEN_DIM), dtype=np.float32)

        # Forward unrolled over T=48 sequential timesteps
        for t in range(SEQ_LEN):
            xt = X[:, t : t + 1]  # (B, 1)
            pre_zr = h_prev @ self.U_zr + xt * self.W_zr + self.b_zr
            zr = sigmoid(pre_zr)
            zt = zr[:, :HIDDEN_DIM]
            rt = zr[:, HIDDEN_DIM:]
            rht = rt * h_prev
            pre_n = rht @ self.U_n + xt * self.W_n + self.b_n
            nt = np.tanh(pre_n)
            ht = (np.float32(1.0) - zt) * nt + zt * h_prev

            z_hist[t] = zt
            r_hist[t] = rt
            rh_hist[t] = rht
            n_hist[t] = nt
            h_hist[t + 1] = ht
            h_prev = ht

        # Readout + MSE loss
        h_last = h_hist[SEQ_LEN]
        yhat = h_last @ self.W_out + self.b_out[0]
        diff = yhat - y
        mse = float(np.mean(diff * diff))

        dyhat = diff * np.float32(2.0 / b)
        dW_out = h_last.T @ dyhat
        db_out = np.array([np.sum(dyhat)], dtype=np.float32)
        dh_next = np.outer(dyhat, self.W_out)

        dW_zr = np.zeros_like(self.W_zr)
        dU_zr = np.zeros_like(self.U_zr)
        db_zr = np.zeros_like(self.b_zr)
        dW_n = np.zeros_like(self.W_n)
        dU_n = np.zeros_like(self.U_n)
        db_n = np.zeros_like(self.b_n)

        one = np.float32(1.0)
        dpre_zr = np.empty((b, 2 * HIDDEN_DIM), dtype=np.float32)

        # Backpropagation Through Time (BPTT) from t=T-1 down to 0
        for t in range(SEQ_LEN - 1, -1, -1):
            xt = X[:, t]
            hp = h_hist[t]
            zt = z_hist[t]
            rt = r_hist[t]
            rht = rh_hist[t]
            nt = n_hist[t]

            dn = dh_next * (one - zt)
            dz = dh_next * (hp - nt)
            dh_prev = dh_next * zt

            dpre_n = dn * (one - nt * nt)
            dU_n += rht.T @ dpre_n
            dW_n += xt @ dpre_n
            db_n += np.sum(dpre_n, axis=0)

            drh = dpre_n @ self.U_n.T
            dr = drh * hp
            dh_prev += drh * rt

            dpre_zr[:, :HIDDEN_DIM] = dz * zt * (one - zt)
            dpre_zr[:, HIDDEN_DIM:] = dr * rt * (one - rt)

            dU_zr += hp.T @ dpre_zr
            dW_zr += xt @ dpre_zr
            db_zr += np.sum(dpre_zr, axis=0)

            dh_prev += dpre_zr @ self.U_zr.T
            dh_next = dh_prev

        grads = [dW_zr, dU_zr, db_zr, dW_n, dU_n, db_n, dW_out, db_out]

        # AdamW update
        self.step_num += 1
        b1 = np.float32(0.9)
        b2 = np.float32(0.999)
        eps = np.float32(1e-8)
        lr_f = np.float32(lr)
        wd_f = np.float32(wd)
        bc1_inv = np.float32(1.0 / (1.0 - 0.9 ** self.step_num))
        bc2_inv = np.float32(1.0 / (1.0 - 0.999 ** self.step_num))

        for (param, use_wd), m_buf, v_buf, grad in zip(self.params, self.m, self.v, grads):
            m_buf *= b1
            m_buf += (one - b1) * grad
            v_buf *= b2
            v_buf += (one - b2) * (grad * grad)
            upd = (m_buf * bc1_inv) / (np.sqrt(v_buf * bc2_inv) + eps)
            if use_wd:
                upd += wd_f * param
            param -= lr_f * upd

        return mse

    def predict_batch(self, X: np.ndarray, batch_size: int = 64) -> np.ndarray:
        n = X.shape[0]
        preds = np.empty(n, dtype=np.float32)
        one = np.float32(1.0)
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            xb = X[start:end]
            h = np.zeros((end - start, HIDDEN_DIM), dtype=np.float32)
            for t in range(SEQ_LEN):
                xt = xb[:, t : t + 1]
                zr = sigmoid(h @ self.U_zr + xt * self.W_zr + self.b_zr)
                zt = zr[:, :HIDDEN_DIM]
                rt = zr[:, HIDDEN_DIM:]
                nt = np.tanh((rt * h) @ self.U_n + xt * self.W_n + self.b_n)
                h = (one - zt) * nt + zt * h
            preds[start:end] = h @ self.W_out + self.b_out[0]
        return preds

    def predict_streaming_1by1(self, X: np.ndarray) -> np.ndarray:
        """Real-time single-sample streaming inference (batch=1) over all N sequences."""
        n = X.shape[0]
        preds = np.empty(n, dtype=np.float32)
        one = np.float32(1.0)
        for i in range(n):
            seq = X[i]
            h = np.zeros(HIDDEN_DIM, dtype=np.float32)
            for t in range(SEQ_LEN):
                xt = seq[t]
                zr = sigmoid(h @ self.U_zr + xt * self.W_zr + self.b_zr)
                zt = zr[:HIDDEN_DIM]
                rt = zr[HIDDEN_DIM:]
                nt = np.tanh((rt * h) @ self.U_n + xt * self.W_n + self.b_n)
                h = (one - zt) * nt + zt * h
            preds[i] = np.float32(h @ self.W_out + self.b_out[0])
        return preds


def main() -> None:
    parser = argparse.ArgumentParser(description="Mackey-Glass GRU + BPTT benchmark in Python (NumPy)")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    t_load0 = time.perf_counter()
    train_x = np.fromfile(args.data_dir / "train_x.bin", dtype=np.float32).reshape(N_TRAIN, SEQ_LEN)
    train_y = np.fromfile(args.data_dir / "train_y.bin", dtype=np.float32)
    test_x = np.fromfile(args.data_dir / "test_x.bin", dtype=np.float32).reshape(N_TEST, SEQ_LEN)
    test_y = np.fromfile(args.data_dir / "test_y.bin", dtype=np.float32)
    load_time_s = time.perf_counter() - t_load0

    rng = SplitMix64(args.seed)
    t_init0 = time.perf_counter()
    gru = GruForecaster(rng)
    init_time_s = time.perf_counter() - t_init0

    total_params = sum(p.size for p, _ in gru.params)
    openblas_t = os.environ.get("OPENBLAS_NUM_THREADS", "default")
    print(
        f"[Python/NumPy {np.__version__}] GRU({HIDDEN_DIM}) | params={total_params:,} | "
        f"threads={args.threads} (OPENBLAS={openblas_t}) | epochs={args.epochs} | B={args.batch_size} | T={SEQ_LEN}",
        flush=True,
    )

    test_var = float(np.mean((test_y - np.mean(test_y)) ** 2))
    total_train_s = 0.0
    total_eval_s = 0.0
    history = []

    for ep in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        indices = rng.shuffle_indices(N_TRAIN)
        mse_sum = 0.0
        n_batches = 0
        for start in range(0, N_TRAIN, args.batch_size):
            end = min(start + args.batch_size, N_TRAIN)
            idx = indices[start:end]
            mse_sum += gru.train_batch(train_x[idx], train_y[idx], args.lr, args.weight_decay)
            n_batches += 1
        ep_train_s = time.perf_counter() - t0
        total_train_s += ep_train_s

        te0 = time.perf_counter()
        preds = gru.predict_batch(test_x, 64)
        ep_eval_s = time.perf_counter() - te0
        total_eval_s += ep_eval_s

        train_mse = mse_sum / n_batches
        test_mse = float(np.mean((preds - test_y) ** 2))
        test_rmse = math.sqrt(test_mse)
        test_r2 = 1.0 - test_mse / test_var
        history.append(
            {
                "epoch": ep,
                "train_mse": train_mse,
                "test_mse": test_mse,
                "test_rmse": test_rmse,
                "test_r2": test_r2,
                "train_time_s": ep_train_s,
                "eval_time_s": ep_eval_s,
            }
        )
        print(
            f"  Epoch {ep:2d}/{args.epochs} | train_mse={train_mse:.5f} | test_rmse={test_rmse:.4f} | "
            f"R2={test_r2:.5f} | train={ep_train_s:.3f}s",
            flush=True,
        )

    # Streaming batch=1 inference benchmark over all 1,600 test windows (76,800 GRU steps)
    t_str0 = time.perf_counter()
    stream_preds = gru.predict_streaming_1by1(test_x)
    stream_time_s = time.perf_counter() - t_str0
    final_mse = float(np.mean((stream_preds - test_y) ** 2))
    final_rmse = math.sqrt(final_mse)
    final_r2 = 1.0 - final_mse / test_var

    train_seq_ps = (N_TRAIN * args.epochs) / total_train_s
    stream_steps_ps = (N_TEST * SEQ_LEN) / stream_time_s

    print(
        f"[Python/NumPy] Done | train={total_train_s:.3f}s ({train_seq_ps:,.0f} seq/s) | "
        f"stream_1600={stream_time_s:.3f}s ({stream_steps_ps:,.0f} steps/s) | "
        f"RMSE={final_rmse:.4f} | R2={final_r2:.5f}",
        flush=True,
    )

    result = {
        "language": "Python (NumPy)",
        "runtime": f"CPython {os.sys.version.split()[0]} + NumPy {np.__version__}",
        "threads": args.threads,
        "parameters": total_params,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "seq_len": SEQ_LEN,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "seed": args.seed,
        "load_time_s": load_time_s,
        "init_time_s": init_time_s,
        "total_train_time_s": total_train_s,
        "total_eval_time_s": total_eval_s,
        "train_seq_per_sec": train_seq_ps,
        "stream_infer_1600_s": stream_time_s,
        "stream_steps_per_sec": stream_steps_ps,
        "final_train_mse": history[-1]["train_mse"],
        "final_test_mse": final_mse,
        "final_test_rmse": final_rmse,
        "final_test_r2": final_r2,
        "sample_truth": [float(v) for v in test_y[:200]],
        "sample_pred": [float(v) for v in stream_preds[:200]],
        "history": history,
    }

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
