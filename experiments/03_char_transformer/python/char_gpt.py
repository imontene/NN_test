#!/usr/bin/env python3
"""
Character-level Mini-Transformer (Decoder-only GPT) from scratch in Python + NumPy.

Architecture (Pre-LN GPT-2 style):
  Token+Pos Embedding (D=64, T=64)
  -> 2x Transformer Block:
       LayerNorm -> Multi-Head Causal Self-Attention (H=4, d_head=16) -> Residual
       LayerNorm -> FFN (64 -> 256 GELU -> 64) -> Residual
  -> Final LayerNorm -> LM Head (64 -> V) -> Cross-Entropy Loss
  Optimizer: AdamW (lr=3e-3, beta1=0.9, beta2=0.999, eps=1e-8, wd=0.01)

Mathematically equivalent to the C++17, Rust, and ASM x86-64 SSE implementations.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

D_MODEL = 64
N_HEADS = 4
D_HEAD = D_MODEL // N_HEADS  # 16
N_LAYERS = 2
D_FF = 4 * D_MODEL  # 256
CTX_LEN = 64
MASK64 = (1 << 64) - 1
GELU_C = math.sqrt(2.0 / math.pi)
GELU_K = 0.044715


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


def load_dataset(data_dir: Path) -> Tuple[np.ndarray, np.ndarray, List[str], List[int]]:
    train_ids = np.frombuffer((data_dir / "train.bin").read_bytes(), dtype=np.uint8).copy()
    val_ids = np.frombuffer((data_dir / "val.bin").read_bytes(), dtype=np.uint8).copy()
    lines = (data_dir / "vocab_chars.txt").read_text(encoding="utf-8").splitlines()
    vocab_size = int(lines[0])
    prompt_ids = [int(x) for x in lines[1].split()]
    chars = [bytes.fromhex(h).decode("utf-8") for h in lines[2 : 2 + vocab_size]]
    return train_ids, val_ids, chars, prompt_ids


def layernorm_forward(
    x: np.ndarray, gamma: np.ndarray, beta: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = np.mean(x, axis=-1, keepdims=True)
    diff = x - mean
    var = np.mean(diff * diff, axis=-1, keepdims=True)
    rstd = np.float32(1.0) / np.sqrt(var + np.float32(1e-5))
    xhat = diff * rstd
    y = xhat * gamma + beta
    return y, xhat, rstd


def layernorm_backward(
    dy: np.ndarray, xhat: np.ndarray, rstd: np.ndarray, gamma: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    dgamma = np.sum(dy * xhat, axis=0)
    dbeta = np.sum(dy, axis=0)
    dxhat = dy * gamma
    mean_dxhat = np.mean(dxhat, axis=-1, keepdims=True)
    mean_dxhat_xhat = np.mean(dxhat * xhat, axis=-1, keepdims=True)
    dx = rstd * (dxhat - mean_dxhat - xhat * mean_dxhat_xhat)
    return dx, dgamma, dbeta


def gelu_forward(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    c = np.float32(GELU_C)
    k = np.float32(GELU_K)
    t = np.tanh(c * (x + k * x * x * x))
    y = np.float32(0.5) * x * (np.float32(1.0) + t)
    return y, t


def gelu_backward(dy: np.ndarray, x: np.ndarray, t: np.ndarray) -> np.ndarray:
    c = np.float32(GELU_C)
    k = np.float32(GELU_K)
    one = np.float32(1.0)
    half = np.float32(0.5)
    sech2 = one - t * t
    du_dx = c * (one + np.float32(3.0) * k * x * x)
    dgelu = half * (one + t) + half * x * sech2 * du_dx
    return dy * dgelu


class TransformerBlock:
    def __init__(self, rng: SplitMix64) -> None:
        proj_std = 0.02 / math.sqrt(2.0 * N_LAYERS)
        self.ln1_g = np.ones(D_MODEL, dtype=np.float32)
        self.ln1_b = np.zeros(D_MODEL, dtype=np.float32)
        self.W_qkv = rng.fill_normal_f32(D_MODEL * 3 * D_MODEL, 0.02).reshape(D_MODEL, 3 * D_MODEL)
        self.b_qkv = np.zeros(3 * D_MODEL, dtype=np.float32)
        self.W_o = rng.fill_normal_f32(D_MODEL * D_MODEL, proj_std).reshape(D_MODEL, D_MODEL)
        self.b_o = np.zeros(D_MODEL, dtype=np.float32)

        self.ln2_g = np.ones(D_MODEL, dtype=np.float32)
        self.ln2_b = np.zeros(D_MODEL, dtype=np.float32)
        self.W_fc1 = rng.fill_normal_f32(D_MODEL * D_FF, 0.02).reshape(D_MODEL, D_FF)
        self.b_fc1 = np.zeros(D_FF, dtype=np.float32)
        self.W_fc2 = rng.fill_normal_f32(D_FF * D_MODEL, proj_std).reshape(D_FF, D_MODEL)
        self.b_fc2 = np.zeros(D_MODEL, dtype=np.float32)


class CharGPT:
    def __init__(self, vocab_size: int, rng: SplitMix64) -> None:
        self.V = vocab_size
        self.wte = rng.fill_normal_f32(vocab_size * D_MODEL, 0.02).reshape(vocab_size, D_MODEL)
        self.wpe = rng.fill_normal_f32(CTX_LEN * D_MODEL, 0.02).reshape(CTX_LEN, D_MODEL)
        self.blocks = [TransformerBlock(rng) for _ in range(N_LAYERS)]
        self.lnf_g = np.ones(D_MODEL, dtype=np.float32)
        self.lnf_b = np.zeros(D_MODEL, dtype=np.float32)
        self.W_lm = rng.fill_normal_f32(D_MODEL * vocab_size, 0.02).reshape(D_MODEL, vocab_size)
        self.b_lm = np.zeros(vocab_size, dtype=np.float32)

        # Register parameters as (param, weight_decay_flag) for AdamW
        self.params: List[Tuple[np.ndarray, bool]] = [
            (self.wte, False),
            (self.wpe, False),
        ]
        for blk in self.blocks:
            self.params.extend(
                [
                    (blk.ln1_g, False),
                    (blk.ln1_b, False),
                    (blk.W_qkv, True),
                    (blk.b_qkv, False),
                    (blk.W_o, True),
                    (blk.b_o, False),
                    (blk.ln2_g, False),
                    (blk.ln2_b, False),
                    (blk.W_fc1, True),
                    (blk.b_fc1, False),
                    (blk.W_fc2, True),
                    (blk.b_fc2, False),
                ]
            )
        self.params.extend(
            [
                (self.lnf_g, False),
                (self.lnf_b, False),
                (self.W_lm, True),
                (self.b_lm, False),
            ]
        )

        self.m = [np.zeros_like(p) for p, _ in self.params]
        self.v = [np.zeros_like(p) for p, _ in self.params]
        self.step_num = 0

        # Precompute causal mask cache up to CTX_LEN
        self._causal_masks: Dict[int, np.ndarray] = {}

    def _get_causal_mask(self, t: int) -> np.ndarray:
        mask = self._causal_masks.get(t)
        if mask is None:
            mask = np.triu(np.full((t, t), np.float32(-1e9), dtype=np.float32), k=1)
            self._causal_masks[t] = mask
        return mask

    def forward_logits(self, x_ids: np.ndarray) -> np.ndarray:
        """Inference-only forward pass for x_ids of shape (B, T_cur) -> logits (B, T_cur, V)."""
        b, t = x_ids.shape
        x = (self.wte[x_ids] + self.wpe[:t]).reshape(b * t, D_MODEL)
        scale = np.float32(1.0 / math.sqrt(D_HEAD))
        mask = self._get_causal_mask(t)

        for blk in self.blocks:
            ln1, _, _ = layernorm_forward(x, blk.ln1_g, blk.ln1_b)
            qkv = (ln1 @ blk.W_qkv + blk.b_qkv).reshape(b, t, 3, N_HEADS, D_HEAD)
            q = qkv[:, :, 0].transpose(0, 2, 1, 3)  # (B, H, T, Dh)
            k = qkv[:, :, 1].transpose(0, 2, 1, 3)
            v = qkv[:, :, 2].transpose(0, 2, 1, 3)

            scores = (q @ k.transpose(0, 1, 3, 2)) * scale + mask
            scores -= np.max(scores, axis=-1, keepdims=True)
            exp_s = np.exp(scores)
            probs = exp_s / np.sum(exp_s, axis=-1, keepdims=True)
            attn_out = (probs @ v).transpose(0, 2, 1, 3).reshape(b * t, D_MODEL)

            x = x + (attn_out @ blk.W_o + blk.b_o)

            ln2, _, _ = layernorm_forward(x, blk.ln2_g, blk.ln2_b)
            h_ff1 = ln2 @ blk.W_fc1 + blk.b_fc1
            g_ff1, _ = gelu_forward(h_ff1)
            x = x + (g_ff1 @ blk.W_fc2 + blk.b_fc2)

        lnf, _, _ = layernorm_forward(x, self.lnf_g, self.lnf_b)
        logits = (lnf @ self.W_lm + self.b_lm).reshape(b, t, self.V)
        return logits

    def train_step(
        self,
        x_ids: np.ndarray,
        y_ids: np.ndarray,
        lr: float,
        weight_decay: float,
    ) -> float:
        b, t = x_ids.shape
        bt = b * t
        scale = np.float32(1.0 / math.sqrt(D_HEAD))
        mask = self._get_causal_mask(t)

        # Forward with activation cache
        x = (self.wte[x_ids] + self.wpe[:t]).reshape(bt, D_MODEL)
        caches = []

        for blk in self.blocks:
            ln1, xhat1, rstd1 = layernorm_forward(x, blk.ln1_g, blk.ln1_b)
            qkv = (ln1 @ blk.W_qkv + blk.b_qkv).reshape(b, t, 3, N_HEADS, D_HEAD)
            q = np.ascontiguousarray(qkv[:, :, 0].transpose(0, 2, 1, 3))
            k = np.ascontiguousarray(qkv[:, :, 1].transpose(0, 2, 1, 3))
            v = np.ascontiguousarray(qkv[:, :, 2].transpose(0, 2, 1, 3))

            scores = (q @ k.transpose(0, 1, 3, 2)) * scale + mask
            scores -= np.max(scores, axis=-1, keepdims=True)
            exp_s = np.exp(scores)
            probs = exp_s / np.sum(exp_s, axis=-1, keepdims=True)
            attn_out = np.ascontiguousarray((probs @ v).transpose(0, 2, 1, 3)).reshape(bt, D_MODEL)

            x_mid = x + (attn_out @ blk.W_o + blk.b_o)

            ln2, xhat2, rstd2 = layernorm_forward(x_mid, blk.ln2_g, blk.ln2_b)
            h_ff1 = ln2 @ blk.W_fc1 + blk.b_fc1
            g_ff1, gelu_t = gelu_forward(h_ff1)
            x = x_mid + (g_ff1 @ blk.W_fc2 + blk.b_fc2)

            caches.append((ln1, xhat1, rstd1, q, k, v, probs, attn_out, ln2, xhat2, rstd2, h_ff1, g_ff1, gelu_t))

        lnf, xhat_f, rstd_f = layernorm_forward(x, self.lnf_g, self.lnf_b)
        logits = lnf @ self.W_lm + self.b_lm  # (BT, V)

        # Cross-entropy loss + dLogits
        logits_s = logits - np.max(logits, axis=-1, keepdims=True)
        exp_l = np.exp(logits_s)
        probs_lm = exp_l / np.sum(exp_l, axis=-1, keepdims=True)

        y_flat = y_ids.reshape(bt)
        rows = np.arange(bt)
        py = np.maximum(probs_lm[rows, y_flat], np.float32(1e-12))
        loss = float(-np.mean(np.log(py)))

        dlogits = probs_lm
        dlogits[rows, y_flat] -= np.float32(1.0)
        dlogits *= np.float32(1.0 / bt)

        # Backward LM Head + Final LN
        dW_lm = lnf.T @ dlogits
        db_lm = np.sum(dlogits, axis=0)
        dlnf = dlogits @ self.W_lm.T
        dx, dlnf_g, dlnf_b = layernorm_backward(dlnf, xhat_f, rstd_f, self.lnf_g)

        block_grads: List[List[np.ndarray]] = []
        for l_idx in range(N_LAYERS - 1, -1, -1):
            blk = self.blocks[l_idx]
            (ln1, xhat1, rstd1, q, k, v, probs, attn_out, ln2, xhat2, rstd2, h_ff1, g_ff1, gelu_t) = caches[l_idx]

            # Backward FFN + Residual
            dW_fc2 = g_ff1.T @ dx
            db_fc2 = np.sum(dx, axis=0)
            dg_ff1 = dx @ blk.W_fc2.T
            dh_ff1 = gelu_backward(dg_ff1, h_ff1, gelu_t)
            dW_fc1 = ln2.T @ dh_ff1
            db_fc1 = np.sum(dh_ff1, axis=0)
            dln2 = dh_ff1 @ blk.W_fc1.T
            dx_ln2, dln2_g, dln2_b = layernorm_backward(dln2, xhat2, rstd2, blk.ln2_g)
            dx_mid = dx + dx_ln2

            # Backward Attention + Residual
            dW_o = attn_out.T @ dx_mid
            db_o = np.sum(dx_mid, axis=0)
            dattn_out = (dx_mid @ blk.W_o.T).reshape(b, t, N_HEADS, D_HEAD).transpose(0, 2, 1, 3)

            dv = probs.transpose(0, 1, 3, 2) @ dattn_out
            dp = dattn_out @ v.transpose(0, 1, 3, 2)
            dot_p_dp = np.sum(probs * dp, axis=-1, keepdims=True)
            ds = probs * (dp - dot_p_dp) * scale
            dq = ds @ k
            dk = ds.transpose(0, 1, 3, 2) @ q

            dqkv = np.empty((b, t, 3, N_HEADS, D_HEAD), dtype=np.float32)
            dqkv[:, :, 0] = dq.transpose(0, 2, 1, 3)
            dqkv[:, :, 1] = dk.transpose(0, 2, 1, 3)
            dqkv[:, :, 2] = dv.transpose(0, 2, 1, 3)
            dqkv_2d = dqkv.reshape(bt, 3 * D_MODEL)

            dW_qkv = ln1.T @ dqkv_2d
            db_qkv = np.sum(dqkv_2d, axis=0)
            dln1 = dqkv_2d @ blk.W_qkv.T
            dx_ln1, dln1_g, dln1_b = layernorm_backward(dln1, xhat1, rstd1, blk.ln1_g)
            dx = dx_mid + dx_ln1

            block_grads.append(
                [dln1_g, dln1_b, dW_qkv, db_qkv, dW_o, db_o, dln2_g, dln2_b, dW_fc1, db_fc1, dW_fc2, db_fc2]
            )

        block_grads.reverse()

        # Backward Embeddings
        dx_3d = dx.reshape(b, t, D_MODEL)
        dwpe = np.sum(dx_3d, axis=0)
        dwte = np.zeros_like(self.wte)
        np.add.at(dwte, x_ids.reshape(bt), dx)

        grads: List[np.ndarray] = [dwte, dwpe]
        for bg in block_grads:
            grads.extend(bg)
        grads.extend([dlnf_g, dlnf_b, dW_lm, db_lm])

        # AdamW update
        self.step_num += 1
        beta1 = np.float32(0.9)
        beta2 = np.float32(0.999)
        eps = np.float32(1e-8)
        lr_f = np.float32(lr)
        wd_f = np.float32(weight_decay)
        bc1_inv = np.float32(1.0 / (1.0 - 0.9 ** self.step_num))
        bc2_inv = np.float32(1.0 / (1.0 - 0.999 ** self.step_num))

        for (param, use_wd), m_buf, v_buf, grad in zip(self.params, self.m, self.v, grads):
            m_buf *= beta1
            m_buf += (np.float32(1.0) - beta1) * grad
            v_buf *= beta2
            v_buf += (np.float32(1.0) - beta2) * (grad * grad)
            m_hat = m_buf * bc1_inv
            v_hat = v_buf * bc2_inv
            update = m_hat / (np.sqrt(v_hat) + eps)
            if use_wd:
                update += wd_f * param
            param -= lr_f * update

        return loss

    def evaluate_val(self, val_ids: np.ndarray, batch_size: int, eval_batches: int) -> float:
        loss_sum = 0.0
        stride = batch_size * CTX_LEN
        for bi in range(eval_batches):
            base = bi * stride
            x = np.empty((batch_size, CTX_LEN), dtype=np.uint8)
            y = np.empty((batch_size, CTX_LEN), dtype=np.uint8)
            for r in range(batch_size):
                s = base + r * CTX_LEN
                x[r] = val_ids[s : s + CTX_LEN]
                y[r] = val_ids[s + 1 : s + 1 + CTX_LEN]
            logits = self.forward_logits(x).reshape(batch_size * CTX_LEN, self.V)
            logits -= np.max(logits, axis=-1, keepdims=True)
            exp_l = np.exp(logits)
            probs = exp_l / np.sum(exp_l, axis=-1, keepdims=True)
            y_flat = y.reshape(batch_size * CTX_LEN)
            py = np.maximum(probs[np.arange(batch_size * CTX_LEN), y_flat], np.float32(1e-12))
            loss_sum += float(-np.mean(np.log(py)))
        return loss_sum / eval_batches

    def generate(self, prompt_ids: List[int], gen_tokens: int, temperature: float, seed: int) -> List[int]:
        gen_rng = SplitMix64(seed)
        seq = list(prompt_ids)
        inv_temp = np.float32(1.0 / temperature)
        for _ in range(gen_tokens):
            ctx = np.array([seq[-CTX_LEN:]], dtype=np.uint8)
            logits = self.forward_logits(ctx)[0, -1] * inv_temp
            logits -= np.max(logits)
            exp_l = np.exp(logits)
            probs = exp_l / np.sum(exp_l)
            u = gen_rng.next_f64_open01()
            cdf = 0.0
            nxt = self.V - 1
            for k in range(self.V):
                cdf += float(probs[k])
                if u <= cdf:
                    nxt = k
                    break
            seq.append(nxt)
        return seq


def main() -> None:
    parser = argparse.ArgumentParser(description="Don Quijote Mini-Transformer benchmark in Python (NumPy)")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-batches", type=int, default=16)
    parser.add_argument("--gen-tokens", type=int, default=256)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    t_load0 = time.perf_counter()
    train_ids, val_ids, chars, prompt_ids = load_dataset(args.data_dir)
    load_time_s = time.perf_counter() - t_load0

    rng = SplitMix64(args.seed)
    t_init0 = time.perf_counter()
    gpt = CharGPT(len(chars), rng)
    init_time_s = time.perf_counter() - t_init0

    total_params = sum(p.size for p, _ in gpt.params)
    openblas_t = os.environ.get("OPENBLAS_NUM_THREADS", "default")
    print(
        f"[Python/NumPy {np.__version__}] CharGPT | params={total_params:,} | V={len(chars)} "
        f"| threads={args.threads} (OPENBLAS={openblas_t}) | steps={args.steps} | B={args.batch_size} | T={CTX_LEN}",
        flush=True,
    )

    max_start = len(train_ids) - CTX_LEN - 1
    eval_every = max(1, args.steps // 5)
    history = []

    val0 = gpt.evaluate_val(val_ids, args.batch_size, args.eval_batches)
    print(f"  Step   0/{args.steps} | val_loss={val0:.4f}", flush=True)

    total_train_s = 0.0
    total_eval_s = 0.0
    x_batch = np.empty((args.batch_size, CTX_LEN), dtype=np.uint8)
    y_batch = np.empty((args.batch_size, CTX_LEN), dtype=np.uint8)
    last_train_loss = val0

    for step in range(1, args.steps + 1):
        t0 = time.perf_counter()
        for r in range(args.batch_size):
            pos = rng.next_u64() % max_start
            x_batch[r] = train_ids[pos : pos + CTX_LEN]
            y_batch[r] = train_ids[pos + 1 : pos + 1 + CTX_LEN]
        last_train_loss = gpt.train_step(x_batch, y_batch, args.lr, args.weight_decay)
        total_train_s += time.perf_counter() - t0

        if step % eval_every == 0 or step == args.steps:
            te0 = time.perf_counter()
            vloss = gpt.evaluate_val(val_ids, args.batch_size, args.eval_batches)
            total_eval_s += time.perf_counter() - te0
            history.append(
                {
                    "step": step,
                    "train_loss": last_train_loss,
                    "val_loss": vloss,
                    "elapsed_train_s": total_train_s,
                }
            )
            print(
                f"  Step {step:3d}/{args.steps} | train_loss={last_train_loss:.4f} | "
                f"val_loss={vloss:.4f} | train_elapsed={total_train_s:.2f}s",
                flush=True,
            )

    # Autoregressive generation benchmark
    t_gen0 = time.perf_counter()
    gen_ids = gpt.generate(prompt_ids, args.gen_tokens, 0.75, args.seed + 1000)
    gen_time_s = time.perf_counter() - t_gen0
    gen_text = "".join(chars[i] for i in gen_ids)

    tokens_trained = args.steps * args.batch_size * CTX_LEN
    train_tps = tokens_trained / total_train_s
    gen_tps = args.gen_tokens / gen_time_s

    print(
        f"[Python/NumPy] Done | train={total_train_s:.3f}s ({train_tps:,.0f} tok/s) | "
        f"gen_{args.gen_tokens}tok={gen_time_s:.3f}s ({gen_tps:.1f} tok/s) | val_loss={history[-1]['val_loss']:.4f}",
        flush=True,
    )

    result = {
        "language": "Python (NumPy)",
        "runtime": f"CPython {os.sys.version.split()[0]} + NumPy {np.__version__}",
        "threads": args.threads,
        "vocab_size": len(chars),
        "parameters": total_params,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "context_len": CTX_LEN,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "seed": args.seed,
        "load_time_s": load_time_s,
        "init_time_s": init_time_s,
        "total_train_time_s": total_train_s,
        "total_eval_time_s": total_eval_s,
        "train_tokens_per_sec": train_tps,
        "gen_tokens": args.gen_tokens,
        "gen_time_s": gen_time_s,
        "gen_tokens_per_sec": gen_tps,
        "initial_val_loss": val0,
        "final_train_loss": history[-1]["train_loss"],
        "final_val_loss": history[-1]["val_loss"],
        "generated_sample": gen_text,
        "history": history,
    }

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
