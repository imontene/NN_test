//! Character-level Mini-Transformer (Decoder-only GPT) from scratch in pure Rust.
//!
//! Zero external dependencies, `#![forbid(unsafe_code)]`.
//! Architecture (Pre-LN GPT-2 style):
//!   Token+Pos Embedding (D=64, T=64) -> 2x Transformer Block (LN + 4-head Causal Attn + GELU FFN)
//!   -> Final LN -> LM Head (64 -> V) + AdamW optimizer.

#![forbid(unsafe_code)]

use std::env;
use std::f64::consts::PI;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::thread;
use std::time::Instant;

const D_MODEL: usize = 64;
const N_HEADS: usize = 4;
const D_HEAD: usize = D_MODEL / N_HEADS; // 16
const N_LAYERS: usize = 2;
const D_FF: usize = 4 * D_MODEL; // 256
const CTX_LEN: usize = 64;
const GELU_C: f32 = 0.797_884_56; // sqrt(2 / pi)
const GELU_K: f32 = 0.044_715;

struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }
    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    #[inline]
    fn next_f64_open01(&mut self) -> f64 {
        ((self.next_u64() >> 11) + 1) as f64 * (1.0 / 9_007_199_254_740_992.0)
    }
    fn fill_normal_f32(&mut self, out: &mut [f32], std_dev: f64) {
        let two_pi = 2.0 * PI;
        let mut i = 0;
        while i < out.len() {
            let u1 = self.next_f64_open01();
            let u2 = self.next_f64_open01();
            let r = (-2.0 * u1.ln()).sqrt() * std_dev;
            let theta = two_pi * u2;
            out[i] = (r * theta.cos()) as f32;
            if i + 1 < out.len() {
                out[i + 1] = (r * theta.sin()) as f32;
            }
            i += 2;
        }
    }
}

struct Corpus {
    vocab_size: usize,
    train_ids: Vec<u8>,
    val_ids: Vec<u8>,
    chars: Vec<String>,
    prompt_ids: Vec<usize>,
}

fn decode_hex(hex: &str) -> String {
    let bytes: Vec<u8> = (0..hex.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
        .collect();
    String::from_utf8(bytes).unwrap()
}

fn load_corpus(dir: &Path) -> Corpus {
    let train_ids = fs::read(dir.join("train.bin")).expect("Cannot read train.bin");
    let val_ids = fs::read(dir.join("val.bin")).expect("Cannot read val.bin");
    let vocab_raw = fs::read_to_string(dir.join("vocab_chars.txt")).expect("Cannot read vocab_chars.txt");
    let mut lines = vocab_raw.lines();
    let vocab_size: usize = lines.next().unwrap().trim().parse().unwrap();
    let prompt_ids: Vec<usize> = lines
        .next()
        .unwrap()
        .split_whitespace()
        .map(|s| s.parse().unwrap())
        .collect();
    let chars: Vec<String> = lines.take(vocab_size).map(|l| decode_hex(l.trim())).collect();
    Corpus { vocab_size, train_ids, val_ids, chars, prompt_ids }
}

// Cache-friendly dense matrix kernels (main-thread + (threads-1) helpers)
#[inline]
fn matmul_add_bias_serial(a: &[f32], b: &[f32], bias: &[f32], c: &mut [f32], k: usize, n: usize) {
    for (c_row, a_row) in c.chunks_exact_mut(n).zip(a.chunks_exact(k)) {
        c_row.copy_from_slice(bias);
        for (k_idx, &a_ik) in a_row.iter().enumerate() {
            let b_row = &b[k_idx * n..(k_idx + 1) * n];
            for (cj, &bj) in c_row.iter_mut().zip(b_row.iter()) {
                *cj += a_ik * bj;
            }
        }
    }
}

fn matmul_add_bias(a: &[f32], b: &[f32], bias: &[f32], c: &mut [f32], m: usize, k: usize, n: usize, threads: usize) {
    let a_u = &a[..m * k];
    let c_u = &mut c[..m * n];
    if threads <= 1 || m * k * n < 65_536 {
        matmul_add_bias_serial(a_u, b, bias, c_u, k, n);
        return;
    }
    let chunk_rows = (m + threads - 1) / threads;
    let (a0, ar) = a_u.split_at((chunk_rows * k).min(a_u.len()));
    let (c0, cr) = c_u.split_at_mut((chunk_rows * n).min(c_u.len()));
    thread::scope(|s| {
        for (ac, cc) in ar.chunks(chunk_rows * k).zip(cr.chunks_mut(chunk_rows * n)) {
            s.spawn(move || matmul_add_bias_serial(ac, b, bias, cc, k, n));
        }
        matmul_add_bias_serial(a0, b, bias, c0, k, n);
    });
}

#[inline]
fn matmul_at_b_serial(a: &[f32], b: &[f32], c: &mut [f32], row_start: usize, m_total: usize, k: usize, n: usize) {
    for (i_off, c_row) in c.chunks_exact_mut(n).enumerate() {
        let i = row_start + i_off;
        c_row.fill(0.0);
        for k_idx in 0..k {
            let a_ki = a[k_idx * m_total + i];
            let b_row = &b[k_idx * n..(k_idx + 1) * n];
            for (cj, &bj) in c_row.iter_mut().zip(b_row.iter()) {
                *cj += a_ki * bj;
            }
        }
    }
}

fn matmul_at_b(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize, threads: usize) {
    let a_u = &a[..k * m];
    let b_u = &b[..k * n];
    let c_u = &mut c[..m * n];
    if threads <= 1 || m * k * n < 65_536 {
        matmul_at_b_serial(a_u, b_u, c_u, 0, m, k, n);
        return;
    }
    let chunk_rows = (m + threads - 1) / threads;
    let first_rows = chunk_rows.min(m);
    let (c0, cr) = c_u.split_at_mut(first_rows * n);
    thread::scope(|s| {
        for (idx, cc) in cr.chunks_mut(chunk_rows * n).enumerate() {
            let rs = first_rows + idx * chunk_rows;
            s.spawn(move || matmul_at_b_serial(a_u, b_u, cc, rs, m, k, n));
        }
        matmul_at_b_serial(a_u, b_u, c0, 0, m, k, n);
    });
}

#[inline]
fn matmul_a_bt_serial(a: &[f32], b: &[f32], c: &mut [f32], k: usize, n: usize) {
    for (c_row, a_row) in c.chunks_exact_mut(n).zip(a.chunks_exact(k)) {
        for (cj, b_row) in c_row.iter_mut().zip(b.chunks_exact(k)) {
            let mut acc = 0.0f32;
            for (&ak, &bk) in a_row.iter().zip(b_row.iter()) {
                acc += ak * bk;
            }
            *cj = acc;
        }
    }
}

fn matmul_a_bt(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize, threads: usize) {
    let a_u = &a[..m * k];
    let c_u = &mut c[..m * n];
    if threads <= 1 || m * k * n < 65_536 {
        matmul_a_bt_serial(a_u, b, c_u, k, n);
        return;
    }
    let chunk_rows = (m + threads - 1) / threads;
    let (a0, ar) = a_u.split_at((chunk_rows * k).min(a_u.len()));
    let (c0, cr) = c_u.split_at_mut((chunk_rows * n).min(c_u.len()));
    thread::scope(|s| {
        for (ac, cc) in ar.chunks(chunk_rows * k).zip(cr.chunks_mut(chunk_rows * n)) {
            s.spawn(move || matmul_a_bt_serial(ac, b, cc, k, n));
        }
        matmul_a_bt_serial(a0, b, c0, k, n);
    });
}

fn layernorm_forward(
    x: &[f32], gamma: &[f32], beta: &[f32],
    y: &mut [f32], mut xhat: Option<&mut [f32]>, mut rstd_out: Option<&mut [f32]>, rows: usize
) {
    let inv_d = 1.0f32 / D_MODEL as f32;
    for r in 0..rows {
        let xr = &x[r * D_MODEL..(r + 1) * D_MODEL];
        let yr = &mut y[r * D_MODEL..(r + 1) * D_MODEL];
        let mut mean = 0.0f32;
        for &v in xr { mean += v; }
        mean *= inv_d;
        let mut var = 0.0f32;
        for &v in xr { let df = v - mean; var += df * df; }
        var *= inv_d;
        let rs = 1.0f32 / (var + 1e-5f32).sqrt();
        if let Some(ref mut ro) = rstd_out { ro[r] = rs; }
        if let Some(ref mut xh_all) = xhat {
            let xhr = &mut xh_all[r * D_MODEL..(r + 1) * D_MODEL];
            for d in 0..D_MODEL {
                let xh = (xr[d] - mean) * rs;
                xhr[d] = xh;
                yr[d] = xh * gamma[d] + beta[d];
            }
        } else {
            for d in 0..D_MODEL {
                yr[d] = ((xr[d] - mean) * rs) * gamma[d] + beta[d];
            }
        }
    }
}

fn layernorm_backward(
    dy: &[f32], xhat: &[f32], rstd: &[f32], gamma: &[f32],
    dx: &mut [f32], dgamma: &mut [f32], dbeta: &mut [f32], rows: usize
) {
    dgamma.fill(0.0);
    dbeta.fill(0.0);
    let inv_d = 1.0f32 / D_MODEL as f32;
    let mut dxhat = [0.0f32; D_MODEL];
    for r in 0..rows {
        let dyr = &dy[r * D_MODEL..(r + 1) * D_MODEL];
        let xhr = &xhat[r * D_MODEL..(r + 1) * D_MODEL];
        let dxr = &mut dx[r * D_MODEL..(r + 1) * D_MODEL];
        let mut m1 = 0.0f32;
        let mut m2 = 0.0f32;
        for d in 0..D_MODEL {
            dgamma[d] += dyr[d] * xhr[d];
            dbeta[d] += dyr[d];
            let dh = dyr[d] * gamma[d];
            dxhat[d] = dh;
            m1 += dh;
            m2 += dh * xhr[d];
        }
        m1 *= inv_d;
        m2 *= inv_d;
        let rs = rstd[r];
        for d in 0..D_MODEL {
            dxr[d] = rs * (dxhat[d] - m1 - xhr[d] * m2);
        }
    }
}

fn attention_forward_batch_slice(
    qkv_slice: &[f32], mut probs_slice: Option<&mut [f32]>, out_slice: &mut [f32], b_count: usize, t_len: usize
) {
    let scale = 1.0f32 / (D_HEAD as f32).sqrt();
    let mut scores = [0.0f32; CTX_LEN];
    let mut p_row = [0.0f32; CTX_LEN];
    for b in 0..b_count {
        for h in 0..N_HEADS {
            let h_off = h * D_HEAD;
            let bh = b * N_HEADS + h;
            for i in 0..t_len {
                let q_off = (b * t_len + i) * (3 * D_MODEL) + h_off;
                let q_i = &qkv_slice[q_off..q_off + D_HEAD];
                let mut mx = -1e30f32;
                for j in 0..=i {
                    let k_off = (b * t_len + j) * (3 * D_MODEL) + D_MODEL + h_off;
                    let k_j = &qkv_slice[k_off..k_off + D_HEAD];
                    let mut acc = 0.0f32;
                    for (&qv, &kv) in q_i.iter().zip(k_j.iter()) { acc += qv * kv; }
                    let s = acc * scale;
                    scores[j] = s;
                    if s > mx { mx = s; }
                }
                let mut se = 0.0f32;
                for j in 0..=i {
                    let e = (scores[j] - mx).exp();
                    p_row[j] = e;
                    se += e;
                }
                let inv_se = 1.0f32 / se;
                for j in 0..=i { p_row[j] *= inv_se; }
                if let Some(ref mut ps) = probs_slice {
                    let p_base = bh * t_len * t_len + i * t_len;
                    ps[p_base..p_base + i + 1].copy_from_slice(&p_row[..i + 1]);
                    ps[p_base + i + 1..p_base + t_len].fill(0.0);
                }
                let out_off = (b * t_len + i) * D_MODEL + h_off;
                let out_i = &mut out_slice[out_off..out_off + D_HEAD];
                out_i.fill(0.0);
                for j in 0..=i {
                    let pv = p_row[j];
                    let v_off = (b * t_len + j) * (3 * D_MODEL) + 2 * D_MODEL + h_off;
                    let v_j = &qkv_slice[v_off..v_off + D_HEAD];
                    for (o, &vv) in out_i.iter_mut().zip(v_j.iter()) { *o += pv * vv; }
                }
            }
        }
    }
}

fn attention_forward(qkv: &[f32], probs: Option<&mut [f32]>, attn_out: &mut [f32], b: usize, t: usize, threads: usize) {
    let qkv_u = &qkv[..b * t * 3 * D_MODEL];
    let out_u = &mut attn_out[..b * t * D_MODEL];
    if threads <= 1 || b < 2 || t < 16 {
        let p_u = probs.map(|p| &mut p[..b * N_HEADS * t * t]);
        attention_forward_batch_slice(qkv_u, p_u, out_u, b, t);
        return;
    }
    let chunk_b = (b + threads - 1) / threads;
    let b0 = chunk_b.min(b);
    let (q0, qr) = qkv_u.split_at(b0 * t * 3 * D_MODEL);
    let (o0, or) = out_u.split_at_mut(b0 * t * D_MODEL);
    if let Some(p_all) = probs {
        let p_u = &mut p_all[..b * N_HEADS * t * t];
        let (p0, pr) = p_u.split_at_mut(b0 * N_HEADS * t * t);
        thread::scope(|s| {
            for ((qc, pc), oc) in qr.chunks(chunk_b * t * 3 * D_MODEL)
                .zip(pr.chunks_mut(chunk_b * N_HEADS * t * t))
                .zip(or.chunks_mut(chunk_b * t * D_MODEL))
            {
                let bc = oc.len() / (t * D_MODEL);
                s.spawn(move || attention_forward_batch_slice(qc, Some(pc), oc, bc, t));
            }
            attention_forward_batch_slice(q0, Some(p0), o0, b0, t);
        });
    } else {
        thread::scope(|s| {
            for (qc, oc) in qr.chunks(chunk_b * t * 3 * D_MODEL).zip(or.chunks_mut(chunk_b * t * D_MODEL)) {
                let bc = oc.len() / (t * D_MODEL);
                s.spawn(move || attention_forward_batch_slice(qc, None, oc, bc, t));
            }
            attention_forward_batch_slice(q0, None, o0, b0, t);
        });
    }
}

fn attention_backward_batch_slice(
    qkv_slice: &[f32], probs_slice: &[f32], do_slice: &[f32], dqkv_slice: &mut [f32], b_count: usize, t_len: usize
) {
    dqkv_slice.fill(0.0);
    let scale = 1.0f32 / (D_HEAD as f32).sqrt();
    let mut dp_row = [0.0f32; CTX_LEN];
    for b in 0..b_count {
        for h in 0..N_HEADS {
            let h_off = h * D_HEAD;
            let bh = b * N_HEADS + h;
            for i in 0..t_len {
                let p_base = bh * t_len * t_len + i * t_len;
                let p_row = &probs_slice[p_base..p_base + i + 1];
                let do_off = (b * t_len + i) * D_MODEL + h_off;
                let do_i = &do_slice[do_off..do_off + D_HEAD];
                let q_off = (b * t_len + i) * (3 * D_MODEL) + h_off;
                let q_i = &qkv_slice[q_off..q_off + D_HEAD];

                let mut dot_p_dp = 0.0f32;
                for j in 0..=i {
                    let pv = p_row[j];
                    let v_off = (b * t_len + j) * (3 * D_MODEL) + 2 * D_MODEL + h_off;
                    let v_j = &qkv_slice[v_off..v_off + D_HEAD];
                    let dv_j = &mut dqkv_slice[v_off..v_off + D_HEAD];
                    let mut dp = 0.0f32;
                    for ((dv, &doi), &vj) in dv_j.iter_mut().zip(do_i.iter()).zip(v_j.iter()) {
                        *dv += pv * doi;
                        dp += doi * vj;
                    }
                    dp_row[j] = dp;
                    dot_p_dp += pv * dp;
                }
                let mut dq_acc = [0.0f32; D_HEAD];
                for j in 0..=i {
                    let ds = p_row[j] * (dp_row[j] - dot_p_dp) * scale;
                    let k_off = (b * t_len + j) * (3 * D_MODEL) + D_MODEL + h_off;
                    let k_j = &qkv_slice[k_off..k_off + D_HEAD];
                    for (dq, &kj) in dq_acc.iter_mut().zip(k_j.iter()) { *dq += ds * kj; }
                    let dk_j = &mut dqkv_slice[k_off..k_off + D_HEAD];
                    for (dk, &qi) in dk_j.iter_mut().zip(q_i.iter()) { *dk += ds * qi; }
                }
                let dq_i = &mut dqkv_slice[q_off..q_off + D_HEAD];
                for (dst, &v) in dq_i.iter_mut().zip(dq_acc.iter()) { *dst += v; }
            }
        }
    }
}

fn attention_backward(qkv: &[f32], probs: &[f32], d_attn: &[f32], dqkv: &mut [f32], b: usize, t: usize, threads: usize) {
    let qkv_u = &qkv[..b * t * 3 * D_MODEL];
    let p_u = &probs[..b * N_HEADS * t * t];
    let do_u = &d_attn[..b * t * D_MODEL];
    let dq_u = &mut dqkv[..b * t * 3 * D_MODEL];
    if threads <= 1 || b < 2 {
        attention_backward_batch_slice(qkv_u, p_u, do_u, dq_u, b, t);
        return;
    }
    let chunk_b = (b + threads - 1) / threads;
    let b0 = chunk_b.min(b);
    let (q0, qr) = qkv_u.split_at(b0 * t * 3 * D_MODEL);
    let (p0, pr) = p_u.split_at(b0 * N_HEADS * t * t);
    let (do0, dor) = do_u.split_at(b0 * t * D_MODEL);
    let (dq0, dqr) = dq_u.split_at_mut(b0 * t * 3 * D_MODEL);
    thread::scope(|s| {
        for (((qc, pc), doc), dqc) in qr.chunks(chunk_b * t * 3 * D_MODEL)
            .zip(pr.chunks(chunk_b * N_HEADS * t * t))
            .zip(dor.chunks(chunk_b * t * D_MODEL))
            .zip(dqr.chunks_mut(chunk_b * t * 3 * D_MODEL))
        {
            let bc = doc.len() / (t * D_MODEL);
            s.spawn(move || attention_backward_batch_slice(qc, pc, doc, dqc, bc, t));
        }
        attention_backward_batch_slice(q0, p0, do0, dq0, b0, t);
    });
}

struct Param {
    data: Vec<f32>,
    grad: Vec<f32>,
    m: Vec<f32>,
    v: Vec<f32>,
    use_wd: bool,
}

impl Param {
    fn new(n: usize, use_wd: bool) -> Self {
        Self { data: vec![0.0; n], grad: vec![0.0; n], m: vec![0.0; n], v: vec![0.0; n], use_wd }
    }
    fn adamw_step(&mut self, lr: f32, wd: f32, bc1_inv: f32, bc2_inv: f32) {
        let b1 = 0.9f32;
        let b2 = 0.999f32;
        let eps = 1e-8f32;
        let p_wd = if self.use_wd { wd } else { 0.0 };
        for (((p, m), v), &g) in self.data.iter_mut().zip(self.m.iter_mut()).zip(self.v.iter_mut()).zip(self.grad.iter()) {
            let mi = b1 * *m + (1.0 - b1) * g;
            let vi = b2 * *v + (1.0 - b2) * g * g;
            *m = mi;
            *v = vi;
            let mhat = mi * bc1_inv;
            let vhat = vi * bc2_inv;
            *p -= lr * (mhat / (vhat.sqrt() + eps) + p_wd * *p);
        }
    }
}

struct Block {
    ln1_g: Param, ln1_b: Param, w_qkv: Param, b_qkv: Param, w_o: Param, b_o: Param,
    ln2_g: Param, ln2_b: Param, w_fc1: Param, b_fc1: Param, w_fc2: Param, b_fc2: Param,
    ln1: Vec<f32>, xhat1: Vec<f32>, rstd1: Vec<f32>, qkv: Vec<f32>, probs: Vec<f32>, attn_out: Vec<f32>, proj: Vec<f32>,
    ln2: Vec<f32>, xhat2: Vec<f32>, rstd2: Vec<f32>, h_ff1: Vec<f32>, g_ff1: Vec<f32>, gelu_t: Vec<f32>, h_ff2: Vec<f32>,
}

impl Block {
    fn new(rng: &mut SplitMix64, max_bt: usize, max_b: usize) -> Self {
        let proj_std = 0.02 / (2.0 * N_LAYERS as f64).sqrt();
        let mut ln1_g = Param::new(D_MODEL, false);
        ln1_g.data.fill(1.0);
        let mut w_qkv = Param::new(D_MODEL * 3 * D_MODEL, true);
        rng.fill_normal_f32(&mut w_qkv.data, 0.02);
        let mut w_o = Param::new(D_MODEL * D_MODEL, true);
        rng.fill_normal_f32(&mut w_o.data, proj_std);
        let mut ln2_g = Param::new(D_MODEL, false);
        ln2_g.data.fill(1.0);
        let mut w_fc1 = Param::new(D_MODEL * D_FF, true);
        rng.fill_normal_f32(&mut w_fc1.data, 0.02);
        let mut w_fc2 = Param::new(D_FF * D_MODEL, true);
        rng.fill_normal_f32(&mut w_fc2.data, proj_std);

        Self {
            ln1_g, ln1_b: Param::new(D_MODEL, false), w_qkv, b_qkv: Param::new(3 * D_MODEL, false),
            w_o, b_o: Param::new(D_MODEL, false),
            ln2_g, ln2_b: Param::new(D_MODEL, false), w_fc1, b_fc1: Param::new(D_FF, false),
            w_fc2, b_fc2: Param::new(D_MODEL, false),
            ln1: vec![0.0; max_bt * D_MODEL], xhat1: vec![0.0; max_bt * D_MODEL], rstd1: vec![0.0; max_bt],
            qkv: vec![0.0; max_bt * 3 * D_MODEL], probs: vec![0.0; max_b * N_HEADS * CTX_LEN * CTX_LEN],
            attn_out: vec![0.0; max_bt * D_MODEL], proj: vec![0.0; max_bt * D_MODEL],
            ln2: vec![0.0; max_bt * D_MODEL], xhat2: vec![0.0; max_bt * D_MODEL], rstd2: vec![0.0; max_bt],
            h_ff1: vec![0.0; max_bt * D_FF], g_ff1: vec![0.0; max_bt * D_FF], gelu_t: vec![0.0; max_bt * D_FF],
            h_ff2: vec![0.0; max_bt * D_MODEL],
        }
    }
    fn param_count(&self) -> usize {
        self.ln1_g.data.len() + self.ln1_b.data.len() + self.w_qkv.data.len() + self.b_qkv.data.len()
            + self.w_o.data.len() + self.b_o.data.len() + self.ln2_g.data.len() + self.ln2_b.data.len()
            + self.w_fc1.data.len() + self.b_fc1.data.len() + self.w_fc2.data.len() + self.b_fc2.data.len()
    }
    fn adamw_step(&mut self, lr: f32, wd: f32, bc1: f32, bc2: f32) {
        self.ln1_g.adamw_step(lr, wd, bc1, bc2); self.ln1_b.adamw_step(lr, wd, bc1, bc2);
        self.w_qkv.adamw_step(lr, wd, bc1, bc2); self.b_qkv.adamw_step(lr, wd, bc1, bc2);
        self.w_o.adamw_step(lr, wd, bc1, bc2); self.b_o.adamw_step(lr, wd, bc1, bc2);
        self.ln2_g.adamw_step(lr, wd, bc1, bc2); self.ln2_b.adamw_step(lr, wd, bc1, bc2);
        self.w_fc1.adamw_step(lr, wd, bc1, bc2); self.b_fc1.adamw_step(lr, wd, bc1, bc2);
        self.w_fc2.adamw_step(lr, wd, bc1, bc2); self.b_fc2.adamw_step(lr, wd, bc1, bc2);
    }
}

struct CharGPT {
    v: usize,
    step_num: i32,
    wte: Param, wpe: Param, lnf_g: Param, lnf_b: Param, w_lm: Param, b_lm: Param,
    blocks: Vec<Block>,
    x_cur: Vec<f32>, lnf: Vec<f32>, xhat_f: Vec<f32>, rstd_f: Vec<f32>,
    logits: Vec<f32>, dlogits: Vec<f32>,
    dx: Vec<f32>, dx_tmp: Vec<f32>, dln: Vec<f32>, dg_ff1: Vec<f32>, dh_ff1: Vec<f32>,
    dattn: Vec<f32>, dqkv: Vec<f32>,
}

impl CharGPT {
    fn new(v: usize, rng: &mut SplitMix64, max_b: usize) -> Self {
        let max_bt = max_b * CTX_LEN;
        let mut wte = Param::new(v * D_MODEL, false);
        rng.fill_normal_f32(&mut wte.data, 0.02);
        let mut wpe = Param::new(CTX_LEN * D_MODEL, false);
        rng.fill_normal_f32(&mut wpe.data, 0.02);
        let mut blocks = Vec::with_capacity(N_LAYERS);
        for _ in 0..N_LAYERS { blocks.push(Block::new(rng, max_bt, max_b)); }
        let mut lnf_g = Param::new(D_MODEL, false);
        lnf_g.data.fill(1.0);
        let mut w_lm = Param::new(D_MODEL * v, true);
        rng.fill_normal_f32(&mut w_lm.data, 0.02);

        Self {
            v, step_num: 0,
            wte, wpe, lnf_g, lnf_b: Param::new(D_MODEL, false), w_lm, b_lm: Param::new(v, false), blocks,
            x_cur: vec![0.0; max_bt * D_MODEL], lnf: vec![0.0; max_bt * D_MODEL],
            xhat_f: vec![0.0; max_bt * D_MODEL], rstd_f: vec![0.0; max_bt],
            logits: vec![0.0; max_bt * v], dlogits: vec![0.0; max_bt * v],
            dx: vec![0.0; max_bt * D_MODEL], dx_tmp: vec![0.0; max_bt * D_MODEL],
            dln: vec![0.0; max_bt * D_MODEL], dg_ff1: vec![0.0; max_bt * D_FF],
            dh_ff1: vec![0.0; max_bt * D_FF], dattn: vec![0.0; max_bt * D_MODEL],
            dqkv: vec![0.0; max_bt * 3 * D_MODEL],
        }
    }

    fn total_params(&self) -> usize {
        self.wte.data.len() + self.wpe.data.len() + self.lnf_g.data.len() + self.lnf_b.data.len()
            + self.w_lm.data.len() + self.b_lm.data.len()
            + self.blocks.iter().map(|b| b.param_count()).sum::<usize>()
    }

    fn forward_logits(&mut self, x_ids: &[u8], b: usize, t: usize, threads: usize) {
        let bt = b * t;
        for bi in 0..b {
            for ti in 0..t {
                let tok = x_ids[bi * t + ti] as usize;
                let te = &self.wte.data[tok * D_MODEL..(tok + 1) * D_MODEL];
                let pe = &self.wpe.data[ti * D_MODEL..(ti + 1) * D_MODEL];
                let dst = &mut self.x_cur[(bi * t + ti) * D_MODEL..(bi * t + ti + 1) * D_MODEL];
                for d in 0..D_MODEL { dst[d] = te[d] + pe[d]; }
            }
        }
        for blk in &mut self.blocks {
            layernorm_forward(&self.x_cur, &blk.ln1_g.data, &blk.ln1_b.data, &mut blk.ln1, None, None, bt);
            matmul_add_bias(&blk.ln1, &blk.w_qkv.data, &blk.b_qkv.data, &mut blk.qkv, bt, D_MODEL, 3 * D_MODEL, threads);
            attention_forward(&blk.qkv, None, &mut blk.attn_out, b, t, threads);
            matmul_add_bias(&blk.attn_out, &blk.w_o.data, &blk.b_o.data, &mut blk.proj, bt, D_MODEL, D_MODEL, threads);
            for (x, &p) in self.x_cur[..bt * D_MODEL].iter_mut().zip(blk.proj[..bt * D_MODEL].iter()) { *x += p; }

            layernorm_forward(&self.x_cur, &blk.ln2_g.data, &blk.ln2_b.data, &mut blk.ln2, None, None, bt);
            matmul_add_bias(&blk.ln2, &blk.w_fc1.data, &blk.b_fc1.data, &mut blk.h_ff1, bt, D_MODEL, D_FF, threads);
            for (g, &h) in blk.g_ff1[..bt * D_FF].iter_mut().zip(blk.h_ff1[..bt * D_FF].iter()) {
                let th = (GELU_C * (h + GELU_K * h * h * h)).tanh();
                *g = 0.5 * h * (1.0 + th);
            }
            matmul_add_bias(&blk.g_ff1, &blk.w_fc2.data, &blk.b_fc2.data, &mut blk.h_ff2, bt, D_FF, D_MODEL, threads);
            for (x, &p) in self.x_cur[..bt * D_MODEL].iter_mut().zip(blk.h_ff2[..bt * D_MODEL].iter()) { *x += p; }
        }
        layernorm_forward(&self.x_cur, &self.lnf_g.data, &self.lnf_b.data, &mut self.lnf, None, None, bt);
        matmul_add_bias(&self.lnf, &self.w_lm.data, &self.b_lm.data, &mut self.logits, bt, D_MODEL, self.v, threads);
    }

    fn train_step(&mut self, x_ids: &[u8], y_ids: &[u8], b: usize, t: usize, lr: f32, wd: f32, threads: usize) -> f64 {
        let bt = b * t;
        for bi in 0..b {
            for ti in 0..t {
                let tok = x_ids[bi * t + ti] as usize;
                let te = &self.wte.data[tok * D_MODEL..(tok + 1) * D_MODEL];
                let pe = &self.wpe.data[ti * D_MODEL..(ti + 1) * D_MODEL];
                let dst = &mut self.x_cur[(bi * t + ti) * D_MODEL..(bi * t + ti + 1) * D_MODEL];
                for d in 0..D_MODEL { dst[d] = te[d] + pe[d]; }
            }
        }

        for blk in &mut self.blocks {
            layernorm_forward(&self.x_cur, &blk.ln1_g.data, &blk.ln1_b.data, &mut blk.ln1, Some(&mut blk.xhat1), Some(&mut blk.rstd1), bt);
            matmul_add_bias(&blk.ln1, &blk.w_qkv.data, &blk.b_qkv.data, &mut blk.qkv, bt, D_MODEL, 3 * D_MODEL, threads);
            attention_forward(&blk.qkv, Some(&mut blk.probs), &mut blk.attn_out, b, t, threads);
            matmul_add_bias(&blk.attn_out, &blk.w_o.data, &blk.b_o.data, &mut blk.proj, bt, D_MODEL, D_MODEL, threads);
            for (x, &p) in self.x_cur[..bt * D_MODEL].iter_mut().zip(blk.proj[..bt * D_MODEL].iter()) { *x += p; }

            layernorm_forward(&self.x_cur, &blk.ln2_g.data, &blk.ln2_b.data, &mut blk.ln2, Some(&mut blk.xhat2), Some(&mut blk.rstd2), bt);
            matmul_add_bias(&blk.ln2, &blk.w_fc1.data, &blk.b_fc1.data, &mut blk.h_ff1, bt, D_MODEL, D_FF, threads);
            for ((g, gt), &h) in blk.g_ff1[..bt * D_FF].iter_mut().zip(blk.gelu_t[..bt * D_FF].iter_mut()).zip(blk.h_ff1[..bt * D_FF].iter()) {
                let th = (GELU_C * (h + GELU_K * h * h * h)).tanh();
                *gt = th;
                *g = 0.5 * h * (1.0 + th);
            }
            matmul_add_bias(&blk.g_ff1, &blk.w_fc2.data, &blk.b_fc2.data, &mut blk.h_ff2, bt, D_FF, D_MODEL, threads);
            for (x, &p) in self.x_cur[..bt * D_MODEL].iter_mut().zip(blk.h_ff2[..bt * D_MODEL].iter()) { *x += p; }
        }

        layernorm_forward(&self.x_cur, &self.lnf_g.data, &self.lnf_b.data, &mut self.lnf, Some(&mut self.xhat_f), Some(&mut self.rstd_f), bt);
        matmul_add_bias(&self.lnf, &self.w_lm.data, &self.b_lm.data, &mut self.logits, bt, D_MODEL, self.v, threads);

        let mut loss_sum = 0.0f64;
        let inv_bt = 1.0f32 / bt as f32;
        for r in 0..bt {
            let lr_row = &self.logits[r * self.v..(r + 1) * self.v];
            let dl = &mut self.dlogits[r * self.v..(r + 1) * self.v];
            let mut mx = lr_row[0];
            for &val in &lr_row[1..] { if val > mx { mx = val; } }
            let mut se = 0.0f32;
            for (d, &val) in dl.iter_mut().zip(lr_row.iter()) {
                let e = (val - mx).exp();
                *d = e;
                se += e;
            }
            let inv_se = 1.0f32 / se;
            for d in dl.iter_mut() { *d *= inv_se; }
            let y = y_ids[r] as usize;
            loss_sum += -(dl[y].max(1e-12f32).ln() as f64);
            dl[y] -= 1.0;
            for d in dl.iter_mut() { *d *= inv_bt; }
        }

        // Backward LM Head + Final LN
        matmul_at_b(&self.lnf, &self.dlogits, &mut self.w_lm.grad, D_MODEL, bt, self.v, threads);
        self.b_lm.grad.fill(0.0);
        for row in self.dlogits[..bt * self.v].chunks_exact(self.v) {
            for (db, &d) in self.b_lm.grad.iter_mut().zip(row.iter()) { *db += d; }
        }
        matmul_a_bt(&self.dlogits, &self.w_lm.data, &mut self.dln, bt, self.v, D_MODEL, threads);
        layernorm_backward(&self.dln, &self.xhat_f, &self.rstd_f, &self.lnf_g.data, &mut self.dx, &mut self.lnf_g.grad, &mut self.lnf_b.grad, bt);

        for blk in self.blocks.iter_mut().rev() {
            // Backward FFN
            matmul_at_b(&blk.g_ff1, &self.dx, &mut blk.w_fc2.grad, D_FF, bt, D_MODEL, threads);
            blk.b_fc2.grad.fill(0.0);
            for row in self.dx[..bt * D_MODEL].chunks_exact(D_MODEL) {
                for (db, &d) in blk.b_fc2.grad.iter_mut().zip(row.iter()) { *db += d; }
            }
            matmul_a_bt(&self.dx, &blk.w_fc2.data, &mut self.dg_ff1, bt, D_MODEL, D_FF, threads);
            for (((dh, &dg), &h), &th) in self.dh_ff1[..bt * D_FF].iter_mut()
                .zip(self.dg_ff1[..bt * D_FF].iter())
                .zip(blk.h_ff1[..bt * D_FF].iter())
                .zip(blk.gelu_t[..bt * D_FF].iter())
            {
                let dgelu = 0.5 * (1.0 + th) + 0.5 * h * (1.0 - th * th) * GELU_C * (1.0 + 3.0 * GELU_K * h * h);
                *dh = dg * dgelu;
            }
            matmul_at_b(&blk.ln2, &self.dh_ff1, &mut blk.w_fc1.grad, D_MODEL, bt, D_FF, threads);
            blk.b_fc1.grad.fill(0.0);
            for row in self.dh_ff1[..bt * D_FF].chunks_exact(D_FF) {
                for (db, &d) in blk.b_fc1.grad.iter_mut().zip(row.iter()) { *db += d; }
            }
            matmul_a_bt(&self.dh_ff1, &blk.w_fc1.data, &mut self.dln, bt, D_FF, D_MODEL, threads);
            layernorm_backward(&self.dln, &blk.xhat2, &blk.rstd2, &blk.ln2_g.data, &mut self.dx_tmp, &mut blk.ln2_g.grad, &mut blk.ln2_b.grad, bt);
            for (x, &tval) in self.dx[..bt * D_MODEL].iter_mut().zip(self.dx_tmp[..bt * D_MODEL].iter()) { *x += tval; }

            // Backward Attention
            matmul_at_b(&blk.attn_out, &self.dx, &mut blk.w_o.grad, D_MODEL, bt, D_MODEL, threads);
            blk.b_o.grad.fill(0.0);
            for row in self.dx[..bt * D_MODEL].chunks_exact(D_MODEL) {
                for (db, &d) in blk.b_o.grad.iter_mut().zip(row.iter()) { *db += d; }
            }
            matmul_a_bt(&self.dx, &blk.w_o.data, &mut self.dattn, bt, D_MODEL, D_MODEL, threads);
            attention_backward(&blk.qkv, &blk.probs, &self.dattn, &mut self.dqkv, b, t, threads);

            matmul_at_b(&blk.ln1, &self.dqkv, &mut blk.w_qkv.grad, D_MODEL, bt, 3 * D_MODEL, threads);
            blk.b_qkv.grad.fill(0.0);
            for row in self.dqkv[..bt * 3 * D_MODEL].chunks_exact(3 * D_MODEL) {
                for (db, &d) in blk.b_qkv.grad.iter_mut().zip(row.iter()) { *db += d; }
            }
            matmul_a_bt(&self.dqkv, &blk.w_qkv.data, &mut self.dln, bt, 3 * D_MODEL, D_MODEL, threads);
            layernorm_backward(&self.dln, &blk.xhat1, &blk.rstd1, &blk.ln1_g.data, &mut self.dx_tmp, &mut blk.ln1_g.grad, &mut blk.ln1_b.grad, bt);
            for (x, &tval) in self.dx[..bt * D_MODEL].iter_mut().zip(self.dx_tmp[..bt * D_MODEL].iter()) { *x += tval; }
        }

        // Backward Embeddings
        self.wte.grad.fill(0.0);
        self.wpe.grad.fill(0.0);
        for bi in 0..b {
            for ti in 0..t {
                let tok = x_ids[bi * t + ti] as usize;
                let dxr = &self.dx[(bi * t + ti) * D_MODEL..(bi * t + ti + 1) * D_MODEL];
                let gwte = &mut self.wte.grad[tok * D_MODEL..(tok + 1) * D_MODEL];
                let gwpe = &mut self.wpe.grad[ti * D_MODEL..(ti + 1) * D_MODEL];
                for d in 0..D_MODEL { gwte[d] += dxr[d]; gwpe[d] += dxr[d]; }
            }
        }

        // AdamW step
        self.step_num += 1;
        let bc1_inv = (1.0 / (1.0 - 0.9f64.powi(self.step_num))) as f32;
        let bc2_inv = (1.0 / (1.0 - 0.999f64.powi(self.step_num))) as f32;
        self.wte.adamw_step(lr, wd, bc1_inv, bc2_inv);
        self.wpe.adamw_step(lr, wd, bc1_inv, bc2_inv);
        for blk in &mut self.blocks { blk.adamw_step(lr, wd, bc1_inv, bc2_inv); }
        self.lnf_g.adamw_step(lr, wd, bc1_inv, bc2_inv);
        self.lnf_b.adamw_step(lr, wd, bc1_inv, bc2_inv);
        self.w_lm.adamw_step(lr, wd, bc1_inv, bc2_inv);
        self.b_lm.adamw_step(lr, wd, bc1_inv, bc2_inv);

        loss_sum / bt as f64
    }

    fn evaluate_val(&mut self, val_ids: &[u8], b: usize, eval_batches: usize, threads: usize) -> f64 {
        let bt = b * CTX_LEN;
        let mut xb = vec![0u8; bt];
        let mut yb = vec![0u8; bt];
        let mut loss_sum = 0.0f64;
        for bi in 0..eval_batches {
            let base = bi * bt;
            for r in 0..b {
                let s = base + r * CTX_LEN;
                xb[r * CTX_LEN..(r + 1) * CTX_LEN].copy_from_slice(&val_ids[s..s + CTX_LEN]);
                yb[r * CTX_LEN..(r + 1) * CTX_LEN].copy_from_slice(&val_ids[s + 1..s + 1 + CTX_LEN]);
            }
            self.forward_logits(&xb, b, CTX_LEN, threads);
            let mut bl = 0.0f64;
            for r in 0..bt {
                let lr_row = &self.logits[r * self.v..(r + 1) * self.v];
                let mut mx = lr_row[0];
                for &val in &lr_row[1..] { if val > mx { mx = val; } }
                let mut se = 0.0f32;
                for &val in lr_row { se += (val - mx).exp(); }
                let py = ((lr_row[yb[r] as usize] - mx).exp() / se).max(1e-12f32);
                bl += -(py.ln() as f64);
            }
            loss_sum += bl / bt as f64;
        }
        loss_sum / eval_batches as f64
    }

    fn generate(&mut self, prompt: &[usize], gen_tokens: usize, temp: f32, seed: u64, threads: usize) -> Vec<usize> {
        let mut grng = SplitMix64::new(seed);
        let mut seq = prompt.to_vec();
        let mut ctx = vec![0u8; CTX_LEN];
        let mut probs = vec![0.0f32; self.v];
        let inv_t = 1.0f32 / temp;
        for _ in 0..gen_tokens {
            let cur_t = seq.len().min(CTX_LEN);
            let start = seq.len() - cur_t;
            for i in 0..cur_t { ctx[i] = seq[start + i] as u8; }
            self.forward_logits(&ctx[..cur_t], 1, cur_t, threads);
            let last = &self.logits[(cur_t - 1) * self.v..cur_t * self.v];
            let mut mx = last[0] * inv_t;
            for &val in &last[1..] { let vv = val * inv_t; if vv > mx { mx = vv; } }
            let mut se = 0.0f32;
            for (p, &val) in probs.iter_mut().zip(last.iter()) {
                let e = (val * inv_t - mx).exp();
                *p = e;
                se += e;
            }
            let u = grng.next_f64_open01();
            let mut cdf = 0.0f64;
            let mut nxt = self.v - 1;
            for (k, &p) in probs.iter().enumerate() {
                cdf += (p / se) as f64;
                if u <= cdf { nxt = k; break; }
            }
            seq.push(nxt);
        }
        seq
    }
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            other => out.push(other),
        }
    }
    out
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut data_dir = PathBuf::new();
    let mut json_out: Option<PathBuf> = None;
    let mut steps: usize = 200;
    let mut batch_size: usize = 16;
    let mut lr: f32 = 3e-3;
    let mut wd: f32 = 0.01;
    let mut seed: u64 = 42;
    let mut eval_batches: usize = 16;
    let mut gen_tokens: usize = 256;
    let mut threads: usize = 1;

    let mut i = 1;
    while i < args.len() {
        let a = args[i].as_str();
        let nv = |idx: &mut usize| -> String { *idx += 1; args[*idx].clone() };
        match a {
            "--data-dir" => data_dir = PathBuf::from(nv(&mut i)),
            "--steps" => steps = nv(&mut i).parse().unwrap(),
            "--batch-size" => batch_size = nv(&mut i).parse().unwrap(),
            "--lr" => lr = nv(&mut i).parse().unwrap(),
            "--weight-decay" => wd = nv(&mut i).parse().unwrap(),
            "--seed" => seed = nv(&mut i).parse().unwrap(),
            "--eval-batches" => eval_batches = nv(&mut i).parse().unwrap(),
            "--gen-tokens" => gen_tokens = nv(&mut i).parse().unwrap(),
            "--threads" => threads = nv(&mut i).parse::<usize>().unwrap().max(1),
            "--json-out" => json_out = Some(PathBuf::from(nv(&mut i))),
            other => panic!("Unknown arg: {}", other),
        }
        i += 1;
    }

    let t_load0 = Instant::now();
    let corpus = load_corpus(&data_dir);
    let load_time_s = t_load0.elapsed().as_secs_f64();

    let mut rng = SplitMix64::new(seed);
    let t_init0 = Instant::now();
    let mut gpt = CharGPT::new(corpus.vocab_size, &mut rng, batch_size);
    let init_time_s = t_init0.elapsed().as_secs_f64();

    let runtime_str = if threads > 1 { "Rust 2021 (std::thread::scope)" } else { "Rust 2021 (single-thread)" };
    println!(
        "[Rust] CharGPT | params={} | V={} | {} | threads={} | steps={} | B={} | T={}",
        gpt.total_params(), corpus.vocab_size, runtime_str, threads, steps, batch_size, CTX_LEN
    );

    let val0 = gpt.evaluate_val(&corpus.val_ids, batch_size, eval_batches, threads);
    println!("  Step   0/{} | val_loss={:.4}", steps, val0);

    let max_start = (corpus.train_ids.len() - CTX_LEN - 1) as u64;
    let eval_every = (steps / 5).max(1);
    let mut xb = vec![0u8; batch_size * CTX_LEN];
    let mut yb = vec![0u8; batch_size * CTX_LEN];
    struct Rec { step: usize, train_loss: f64, val_loss: f64, elapsed_s: f64 }
    let mut history = Vec::new();
    let mut total_train_s = 0.0f64;
    let mut total_eval_s = 0.0f64;

    for st in 1..=steps {
        let t0 = Instant::now();
        for r in 0..batch_size {
            let pos = (rng.next_u64() % max_start) as usize;
            xb[r * CTX_LEN..(r + 1) * CTX_LEN].copy_from_slice(&corpus.train_ids[pos..pos + CTX_LEN]);
            yb[r * CTX_LEN..(r + 1) * CTX_LEN].copy_from_slice(&corpus.train_ids[pos + 1..pos + 1 + CTX_LEN]);
        }
        let loss = gpt.train_step(&xb, &yb, batch_size, CTX_LEN, lr, wd, threads);
        total_train_s += t0.elapsed().as_secs_f64();

        if st % eval_every == 0 || st == steps {
            let te0 = Instant::now();
            let vl = gpt.evaluate_val(&corpus.val_ids, batch_size, eval_batches, threads);
            total_eval_s += te0.elapsed().as_secs_f64();
            history.push(Rec { step: st, train_loss: loss, val_loss: vl, elapsed_s: total_train_s });
            println!("  Step {:3}/{} | train_loss={:.4} | val_loss={:.4} | train_elapsed={:.2}s", st, steps, loss, vl, total_train_s);
        }
    }

    let tg0 = Instant::now();
    let gen_ids = gpt.generate(&corpus.prompt_ids, gen_tokens, 0.75, seed + 1000, threads);
    let gen_time_s = tg0.elapsed().as_secs_f64();
    let mut gen_text = String::new();
    for &id in &gen_ids { gen_text.push_str(&corpus.chars[id]); }

    let train_tps = (steps * batch_size * CTX_LEN) as f64 / total_train_s;
    let gen_tps = gen_tokens as f64 / gen_time_s;
    println!(
        "[Rust] Done | train={:.3}s ({:.0} tok/s) | gen_{}tok={:.3}s ({:.1} tok/s) | val_loss={:.4}",
        total_train_s, train_tps, gen_tokens, gen_time_s, gen_tps, history.last().unwrap().val_loss
    );

    if let Some(path) = json_out {
        if let Some(p) = path.parent() {
            if !p.as_os_str().is_empty() { fs::create_dir_all(p).unwrap(); }
        }
        let mut w = BufWriter::new(File::create(&path).unwrap());
        writeln!(w, "{{").unwrap();
        writeln!(w, "  \"language\": \"Rust\",").unwrap();
        writeln!(w, "  \"runtime\": \"{}\",", runtime_str).unwrap();
        writeln!(w, "  \"threads\": {},", threads).unwrap();
        writeln!(w, "  \"vocab_size\": {},", corpus.vocab_size).unwrap();
        writeln!(w, "  \"parameters\": {},", gpt.total_params()).unwrap();
        writeln!(w, "  \"steps\": {},", steps).unwrap();
        writeln!(w, "  \"batch_size\": {},", batch_size).unwrap();
        writeln!(w, "  \"context_len\": {},", CTX_LEN).unwrap();
        writeln!(w, "  \"lr\": {:.8},", lr).unwrap();
        writeln!(w, "  \"weight_decay\": {:.8},", wd).unwrap();
        writeln!(w, "  \"seed\": {},", seed).unwrap();
        writeln!(w, "  \"load_time_s\": {:.8},", load_time_s).unwrap();
        writeln!(w, "  \"init_time_s\": {:.8},", init_time_s).unwrap();
        writeln!(w, "  \"total_train_time_s\": {:.8},", total_train_s).unwrap();
        writeln!(w, "  \"total_eval_time_s\": {:.8},", total_eval_s).unwrap();
        writeln!(w, "  \"train_tokens_per_sec\": {:.8},", train_tps).unwrap();
        writeln!(w, "  \"gen_tokens\": {},", gen_tokens).unwrap();
        writeln!(w, "  \"gen_time_s\": {:.8},", gen_time_s).unwrap();
        writeln!(w, "  \"gen_tokens_per_sec\": {:.8},", gen_tps).unwrap();
        writeln!(w, "  \"initial_val_loss\": {:.8},", val0).unwrap();
        writeln!(w, "  \"final_train_loss\": {:.8},", history.last().unwrap().train_loss).unwrap();
        writeln!(w, "  \"final_val_loss\": {:.8},", history.last().unwrap().val_loss).unwrap();
        writeln!(w, "  \"generated_sample\": \"{}\",", json_escape(&gen_text)).unwrap();
        writeln!(w, "  \"history\": [").unwrap();
        for (idx, h) in history.iter().enumerate() {
            let comma = if idx + 1 < history.len() { "," } else { "" };
            writeln!(
                w,
                "    {{\"step\": {}, \"train_loss\": {:.8}, \"val_loss\": {:.8}, \"elapsed_train_s\": {:.8}}}{}",
                h.step, h.train_loss, h.val_loss, h.elapsed_s, comma
            ).unwrap();
        }
        writeln!(w, "  ]\n}}").unwrap();
    }
}
