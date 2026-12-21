//! Gated Recurrent Unit (GRU) with Backpropagation Through Time (BPTT) in pure Rust.
//!
//! Zero external dependencies, `#![forbid(unsafe_code)]`.
//! Exact mathematical match to Python (NumPy), C++17, and ASM x86-64 SSE implementations.

#![forbid(unsafe_code)]

use std::env;
use std::f64::consts::PI;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::thread;
use std::time::Instant;

const HIDDEN_DIM: usize = 64;
const SEQ_LEN: usize = 48;
const N_TRAIN: usize = 6400;
const N_TEST: usize = 1600;

struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self { Self { state: seed } }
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
            if i + 1 < out.len() { out[i + 1] = (r * theta.sin()) as f32; }
            i += 2;
        }
    }
    fn shuffle_indices(&mut self, idx: &mut [usize]) {
        for (i, s) in idx.iter_mut().enumerate() { *s = i; }
        for i in (1..idx.len()).rev() {
            let j = (self.next_u64() % (i as u64 + 1)) as usize;
            idx.swap(i, j);
        }
    }
}

fn read_f32_bin(path: &Path, count: usize) -> Vec<f32> {
    let raw = fs::read(path).unwrap_or_else(|e| panic!("Cannot read {}: {}", path.display(), e));
    assert_eq!(raw.len(), count * 4);
    raw.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()
}

#[inline]
fn gru_linear_fwd_serial(a: &[f32], b: &[f32], x_col: &[f32], w_in: &[f32], bias: &[f32], c: &mut [f32], k: usize, n: usize) {
    for ((c_row, a_row), &xi) in c.chunks_exact_mut(n).zip(a.chunks_exact(k)).zip(x_col.iter()) {
        for ((cj, &bj), &wj) in c_row.iter_mut().zip(bias.iter()).zip(w_in.iter()) {
            *cj = bj + xi * wj;
        }
        for (k_idx, &a_ik) in a_row.iter().enumerate() {
            let b_row = &b[k_idx * n..(k_idx + 1) * n];
            for (cj, &bv) in c_row.iter_mut().zip(b_row.iter()) {
                *cj += a_ik * bv;
            }
        }
    }
}

fn gru_linear_fwd(a: &[f32], b: &[f32], x_col: &[f32], w_in: &[f32], bias: &[f32], c: &mut [f32], m: usize, k: usize, n: usize, threads: usize) {
    let a_u = &a[..m * k];
    let x_u = &x_col[..m];
    let c_u = &mut c[..m * n];
    if threads <= 1 || m * k * n < 65_536 {
        gru_linear_fwd_serial(a_u, b, x_u, w_in, bias, c_u, k, n);
        return;
    }
    let chunk_rows = (m + threads - 1) / threads;
    let r0 = chunk_rows.min(m);
    let (a0, ar) = a_u.split_at(r0 * k);
    let (x0, xr) = x_u.split_at(r0);
    let (c0, cr) = c_u.split_at_mut(r0 * n);
    thread::scope(|s| {
        for ((ac, xc), cc) in ar.chunks(chunk_rows * k).zip(xr.chunks(chunk_rows)).zip(cr.chunks_mut(chunk_rows * n)) {
            s.spawn(move || gru_linear_fwd_serial(ac, b, xc, w_in, bias, cc, k, n));
        }
        gru_linear_fwd_serial(a0, b, x0, w_in, bias, c0, k, n);
    });
}

#[inline]
fn matmul_at_b_accum_serial(a: &[f32], b: &[f32], c: &mut [f32], row_start: usize, m_total: usize, k: usize, n: usize) {
    for (i_off, c_row) in c.chunks_exact_mut(n).enumerate() {
        let i = row_start + i_off;
        for k_idx in 0..k {
            let a_ki = a[k_idx * m_total + i];
            let b_row = &b[k_idx * n..(k_idx + 1) * n];
            for (cj, &bv) in c_row.iter_mut().zip(b_row.iter()) {
                *cj += a_ki * bv;
            }
        }
    }
}

fn matmul_at_b_accum(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize, threads: usize) {
    let a_u = &a[..k * m];
    let b_u = &b[..k * n];
    let c_u = &mut c[..m * n];
    if threads <= 1 || m * k * n < 65_536 {
        matmul_at_b_accum_serial(a_u, b_u, c_u, 0, m, k, n);
        return;
    }
    let chunk_rows = (m + threads - 1) / threads;
    let r0 = chunk_rows.min(m);
    let (c0, cr) = c_u.split_at_mut(r0 * n);
    thread::scope(|s| {
        for (idx, cc) in cr.chunks_mut(chunk_rows * n).enumerate() {
            let rs = r0 + idx * chunk_rows;
            s.spawn(move || matmul_at_b_accum_serial(a_u, b_u, cc, rs, m, k, n));
        }
        matmul_at_b_accum_serial(a_u, b_u, c0, 0, m, k, n);
    });
}

#[inline]
fn matmul_a_bt_serial(a: &[f32], b: &[f32], c: &mut [f32], k: usize, n: usize) {
    for (c_row, a_row) in c.chunks_exact_mut(n).zip(a.chunks_exact(k)) {
        for (cj, b_row) in c_row.iter_mut().zip(b.chunks_exact(k)) {
            let mut acc = 0.0f32;
            for (&ak, &bk) in a_row.iter().zip(b_row.iter()) { acc += ak * bk; }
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
    let r0 = chunk_rows.min(m);
    let (a0, ar) = a_u.split_at(r0 * k);
    let (c0, cr) = c_u.split_at_mut(r0 * n);
    thread::scope(|s| {
        for (ac, cc) in ar.chunks(chunk_rows * k).zip(cr.chunks_mut(chunk_rows * n)) {
            s.spawn(move || matmul_a_bt_serial(ac, b, cc, k, n));
        }
        matmul_a_bt_serial(a0, b, c0, k, n);
    });
}

struct Param {
    data: Vec<f32>, grad: Vec<f32>, m: Vec<f32>, v: Vec<f32>, use_wd: bool,
}

impl Param {
    fn new(n: usize, use_wd: bool) -> Self {
        Self { data: vec![0.0; n], grad: vec![0.0; n], m: vec![0.0; n], v: vec![0.0; n], use_wd }
    }
    fn adamw_step(&mut self, lr: f32, wd: f32, bc1: f32, bc2: f32) {
        let b1 = 0.9f32; let b2 = 0.999f32; let eps = 1e-8f32;
        let pwd = if self.use_wd { wd } else { 0.0 };
        for (((p, m), v), &g) in self.data.iter_mut().zip(self.m.iter_mut()).zip(self.v.iter_mut()).zip(self.grad.iter()) {
            let mi = b1 * *m + (1.0 - b1) * g;
            let vi = b2 * *v + (1.0 - b2) * g * g;
            *m = mi; *v = vi;
            *p -= lr * ((mi * bc1) / ((vi * bc2).sqrt() + eps) + pwd * *p);
        }
    }
}

struct GruForecaster {
    w_zr: Param, u_zr: Param, b_zr: Param,
    w_n: Param, u_n: Param, b_n: Param,
    w_out: Param, b_out: Param,
    step_num: i32,

    x_t: Vec<f32>,
    h_hist: Vec<f32>, z_hist: Vec<f32>, r_hist: Vec<f32>, rh_hist: Vec<f32>, n_hist: Vec<f32>,
    pre_zr: Vec<f32>, pre_n: Vec<f32>,
    dh_next: Vec<f32>, dh_prev: Vec<f32>, dz: Vec<f32>, dpre_n: Vec<f32>,
    drh: Vec<f32>, dpre_zr: Vec<f32>, dh_from_zr: Vec<f32>,
}

impl GruForecaster {
    fn new(rng: &mut SplitMix64, max_b: usize) -> Self {
        let u_std = (1.0 / HIDDEN_DIM as f64).sqrt();
        let mut w_zr = Param::new(2 * HIDDEN_DIM, false); rng.fill_normal_f32(&mut w_zr.data, 0.2);
        let mut u_zr = Param::new(HIDDEN_DIM * 2 * HIDDEN_DIM, true); rng.fill_normal_f32(&mut u_zr.data, u_std);
        let mut w_n = Param::new(HIDDEN_DIM, false); rng.fill_normal_f32(&mut w_n.data, 0.2);
        let mut u_n = Param::new(HIDDEN_DIM * HIDDEN_DIM, true); rng.fill_normal_f32(&mut u_n.data, u_std);
        let mut w_out = Param::new(HIDDEN_DIM, true); rng.fill_normal_f32(&mut w_out.data, u_std);

        Self {
            w_zr, u_zr, b_zr: Param::new(2 * HIDDEN_DIM, false),
            w_n, u_n, b_n: Param::new(HIDDEN_DIM, false),
            w_out, b_out: Param::new(1, false),
            step_num: 0,
            x_t: vec![0.0; max_b],
            h_hist: vec![0.0; (SEQ_LEN + 1) * max_b * HIDDEN_DIM],
            z_hist: vec![0.0; SEQ_LEN * max_b * HIDDEN_DIM],
            r_hist: vec![0.0; SEQ_LEN * max_b * HIDDEN_DIM],
            rh_hist: vec![0.0; SEQ_LEN * max_b * HIDDEN_DIM],
            n_hist: vec![0.0; SEQ_LEN * max_b * HIDDEN_DIM],
            pre_zr: vec![0.0; max_b * 2 * HIDDEN_DIM],
            pre_n: vec![0.0; max_b * HIDDEN_DIM],
            dh_next: vec![0.0; max_b * HIDDEN_DIM],
            dh_prev: vec![0.0; max_b * HIDDEN_DIM],
            dz: vec![0.0; max_b * HIDDEN_DIM],
            dpre_n: vec![0.0; max_b * HIDDEN_DIM],
            drh: vec![0.0; max_b * HIDDEN_DIM],
            dpre_zr: vec![0.0; max_b * 2 * HIDDEN_DIM],
            dh_from_zr: vec![0.0; max_b * HIDDEN_DIM],
        }
    }

    fn total_params(&self) -> usize {
        self.w_zr.data.len() + self.u_zr.data.len() + self.b_zr.data.len()
            + self.w_n.data.len() + self.u_n.data.len() + self.b_n.data.len()
            + self.w_out.data.len() + self.b_out.data.len()
    }

    fn train_batch(&mut self, x_all: &[f32], y_all: &[f32], bidx: &[usize], lr: f32, wd: f32, threads: usize) -> f64 {
        let b = bidx.len();
        let bh = b * HIDDEN_DIM;
        self.h_hist[..bh].fill(0.0);

        for t in 0..SEQ_LEN {
            for (i, &id) in bidx.iter().enumerate() { self.x_t[i] = x_all[id * SEQ_LEN + t]; }
            let (h_before, h_after) = self.h_hist.split_at_mut((t + 1) * bh);
            let hp = &h_before[t * bh..(t + 1) * bh];
            let ht = &mut h_after[..bh];
            let zt = &mut self.z_hist[t * bh..(t + 1) * bh];
            let rt = &mut self.r_hist[t * bh..(t + 1) * bh];
            let rht = &mut self.rh_hist[t * bh..(t + 1) * bh];
            let nt = &mut self.n_hist[t * bh..(t + 1) * bh];

            gru_linear_fwd(hp, &self.u_zr.data, &self.x_t, &self.w_zr.data, &self.b_zr.data, &mut self.pre_zr, b, HIDDEN_DIM, 2 * HIDDEN_DIM, threads);
            for i in 0..b {
                let pzr = &self.pre_zr[i * 2 * HIDDEN_DIM..(i + 1) * 2 * HIDDEN_DIM];
                let hpi = &hp[i * HIDDEN_DIM..(i + 1) * HIDDEN_DIM];
                let zti = &mut zt[i * HIDDEN_DIM..(i + 1) * HIDDEN_DIM];
                let rti = &mut rt[i * HIDDEN_DIM..(i + 1) * HIDDEN_DIM];
                let rhti = &mut rht[i * HIDDEN_DIM..(i + 1) * HIDDEN_DIM];
                for d in 0..HIDDEN_DIM {
                    zti[d] = 1.0 / (1.0 + (-pzr[d]).exp());
                    let rv = 1.0 / (1.0 + (-pzr[HIDDEN_DIM + d]).exp());
                    rti[d] = rv;
                    rhti[d] = rv * hpi[d];
                }
            }
            gru_linear_fwd(rht, &self.u_n.data, &self.x_t, &self.w_n.data, &self.b_n.data, &mut self.pre_n, b, HIDDEN_DIM, HIDDEN_DIM, threads);
            for idx in 0..bh {
                let nv = self.pre_n[idx].tanh();
                nt[idx] = nv;
                ht[idx] = (1.0 - zt[idx]) * nv + zt[idx] * hp[idx];
            }
        }

        // Zero grads
        self.w_zr.grad.fill(0.0); self.u_zr.grad.fill(0.0); self.b_zr.grad.fill(0.0);
        self.w_n.grad.fill(0.0);  self.u_n.grad.fill(0.0);  self.b_n.grad.fill(0.0);
        self.w_out.grad.fill(0.0); self.b_out.grad.fill(0.0);

        let h_last = &self.h_hist[SEQ_LEN * bh..(SEQ_LEN + 1) * bh];
        let mut mse_sum = 0.0f64;
        let scale_d = 2.0f32 / b as f32;
        for (i, &id) in bidx.iter().enumerate() {
            let hi = &h_last[i * HIDDEN_DIM..(i + 1) * HIDDEN_DIM];
            let mut yh = self.b_out.data[0];
            for (&hv, &wv) in hi.iter().zip(self.w_out.data.iter()) { yh += hv * wv; }
            let df = yh - y_all[id];
            mse_sum += (df as f64) * (df as f64);
            let dy = df * scale_d;
            self.b_out.grad[0] += dy;
            for (gw, &hv) in self.w_out.grad.iter_mut().zip(hi.iter()) { *gw += dy * hv; }
            let dh0 = &mut self.dh_next[i * HIDDEN_DIM..(i + 1) * HIDDEN_DIM];
            for (dslot, &wv) in dh0.iter_mut().zip(self.w_out.data.iter()) { *dslot = dy * wv; }
        }

        // BPTT
        for t in (0..SEQ_LEN).rev() {
            for (i, &id) in bidx.iter().enumerate() { self.x_t[i] = x_all[id * SEQ_LEN + t]; }
            let hp = &self.h_hist[t * bh..(t + 1) * bh];
            let zt = &self.z_hist[t * bh..(t + 1) * bh];
            let rt = &self.r_hist[t * bh..(t + 1) * bh];
            let rht = &self.rh_hist[t * bh..(t + 1) * bh];
            let nt = &self.n_hist[t * bh..(t + 1) * bh];

            for idx in 0..bh {
                let dh = self.dh_next[idx];
                let zv = zt[idx];
                let nv = nt[idx];
                let dnv = dh * (1.0 - zv);
                self.dz[idx] = dh * (hp[idx] - nv);
                self.dh_prev[idx] = dh * zv;
                self.dpre_n[idx] = dnv * (1.0 - nv * nv);
            }

            matmul_at_b_accum(rht, &self.dpre_n, &mut self.u_n.grad, HIDDEN_DIM, b, HIDDEN_DIM, threads);
            for i in 0..b {
                let xi = self.x_t[i];
                let dpn = &self.dpre_n[i * HIDDEN_DIM..(i + 1) * HIDDEN_DIM];
                for ((gw, gb), &d) in self.w_n.grad.iter_mut().zip(self.b_n.grad.iter_mut()).zip(dpn.iter()) {
                    *gw += xi * d;
                    *gb += d;
                }
            }

            matmul_a_bt(&self.dpre_n, &self.u_n.data, &mut self.drh, b, HIDDEN_DIM, HIDDEN_DIM, threads);

            for i in 0..b {
                let off = i * HIDDEN_DIM;
                let dpzr = &mut self.dpre_zr[i * 2 * HIDDEN_DIM..(i + 1) * 2 * HIDDEN_DIM];
                for d in 0..HIDDEN_DIM {
                    let dr = self.drh[off + d] * hp[off + d];
                    self.dh_prev[off + d] += self.drh[off + d] * rt[off + d];
                    let zv = zt[off + d];
                    let rv = rt[off + d];
                    dpzr[d] = self.dz[off + d] * zv * (1.0 - zv);
                    dpzr[HIDDEN_DIM + d] = dr * rv * (1.0 - rv);
                }
            }

            matmul_at_b_accum(hp, &self.dpre_zr, &mut self.u_zr.grad, HIDDEN_DIM, b, 2 * HIDDEN_DIM, threads);
            for i in 0..b {
                let xi = self.x_t[i];
                let dpzr = &self.dpre_zr[i * 2 * HIDDEN_DIM..(i + 1) * 2 * HIDDEN_DIM];
                for ((gw, gb), &d) in self.w_zr.grad.iter_mut().zip(self.b_zr.grad.iter_mut()).zip(dpzr.iter()) {
                    *gw += xi * d;
                    *gb += d;
                }
            }

            matmul_a_bt(&self.dpre_zr, &self.u_zr.data, &mut self.dh_from_zr, b, 2 * HIDDEN_DIM, HIDDEN_DIM, threads);
            for idx in 0..bh { self.dh_next[idx] = self.dh_prev[idx] + self.dh_from_zr[idx]; }
        }

        // AdamW
        self.step_num += 1;
        let bc1 = (1.0 / (1.0 - 0.9f64.powi(self.step_num))) as f32;
        let bc2 = (1.0 / (1.0 - 0.999f64.powi(self.step_num))) as f32;
        self.w_zr.adamw_step(lr, wd, bc1, bc2);
        self.u_zr.adamw_step(lr, wd, bc1, bc2);
        self.b_zr.adamw_step(lr, wd, bc1, bc2);
        self.w_n.adamw_step(lr, wd, bc1, bc2);
        self.u_n.adamw_step(lr, wd, bc1, bc2);
        self.b_n.adamw_step(lr, wd, bc1, bc2);
        self.w_out.adamw_step(lr, wd, bc1, bc2);
        self.b_out.adamw_step(lr, wd, bc1, bc2);

        mse_sum / b as f64
    }

    fn predict_batch(&self, x_all: &[f32], n: usize, eval_b: usize, threads: usize) -> Vec<f32> {
        let mut preds = vec![0.0f32; n];
        let mut h = vec![0.0f32; eval_b * HIDDEN_DIM];
        let mut pz = vec![0.0f32; eval_b * 2 * HIDDEN_DIM];
        let mut rh = vec![0.0f32; eval_b * HIDDEN_DIM];
        let mut pn = vec![0.0f32; eval_b * HIDDEN_DIM];
        let mut xt = vec![0.0f32; eval_b];
        let mut zbuf = vec![0.0f32; eval_b * HIDDEN_DIM];

        let mut start = 0;
        while start < n {
            let b = eval_b.min(n - start);
            h[..b * HIDDEN_DIM].fill(0.0);
            for t in 0..SEQ_LEN {
                for i in 0..b { xt[i] = x_all[(start + i) * SEQ_LEN + t]; }
                gru_linear_fwd(&h, &self.u_zr.data, &xt, &self.w_zr.data, &self.b_zr.data, &mut pz, b, HIDDEN_DIM, 2 * HIDDEN_DIM, threads);
                for i in 0..b {
                    let pzi = &pz[i * 2 * HIDDEN_DIM..(i + 1) * 2 * HIDDEN_DIM];
                    let off = i * HIDDEN_DIM;
                    for d in 0..HIDDEN_DIM {
                        zbuf[off + d] = 1.0 / (1.0 + (-pzi[d]).exp());
                        rh[off + d] = (1.0 / (1.0 + (-pzi[HIDDEN_DIM + d]).exp())) * h[off + d];
                    }
                }
                gru_linear_fwd(&rh, &self.u_n.data, &xt, &self.w_n.data, &self.b_n.data, &mut pn, b, HIDDEN_DIM, HIDDEN_DIM, threads);
                for idx in 0..b * HIDDEN_DIM {
                    let nv = pn[idx].tanh();
                    h[idx] = (1.0 - zbuf[idx]) * nv + zbuf[idx] * h[idx];
                }
            }
            for i in 0..b {
                let mut acc = self.b_out.data[0];
                for (&hv, &wv) in h[i * HIDDEN_DIM..(i + 1) * HIDDEN_DIM].iter().zip(self.w_out.data.iter()) { acc += hv * wv; }
                preds[start + i] = acc;
            }
            start += eval_b;
        }
        preds
    }

    fn predict_streaming_1by1(&self, x_all: &[f32], n: usize) -> Vec<f32> {
        let mut preds = vec![0.0f32; n];
        let mut h = [0.0f32; HIDDEN_DIM];
        let mut pz = [0.0f32; 2 * HIDDEN_DIM];
        let mut z = [0.0f32; HIDDEN_DIM];
        let mut rh = [0.0f32; HIDDEN_DIM];
        let mut pn = [0.0f32; HIDDEN_DIM];

        for i in 0..n {
            h.fill(0.0);
            let seq = &x_all[i * SEQ_LEN..(i + 1) * SEQ_LEN];
            for &xt in seq {
                for j in 0..2 * HIDDEN_DIM { pz[j] = self.b_zr.data[j] + xt * self.w_zr.data[j]; }
                for (k, &hk) in h.iter().enumerate() {
                    let row = &self.u_zr.data[k * 2 * HIDDEN_DIM..(k + 1) * 2 * HIDDEN_DIM];
                    for (p, &u) in pz.iter_mut().zip(row.iter()) { *p += hk * u; }
                }
                for d in 0..HIDDEN_DIM {
                    z[d] = 1.0 / (1.0 + (-pz[d]).exp());
                    rh[d] = (1.0 / (1.0 + (-pz[HIDDEN_DIM + d]).exp())) * h[d];
                }
                for j in 0..HIDDEN_DIM { pn[j] = self.b_n.data[j] + xt * self.w_n.data[j]; }
                for (k, &rhk) in rh.iter().enumerate() {
                    let row = &self.u_n.data[k * HIDDEN_DIM..(k + 1) * HIDDEN_DIM];
                    for (p, &u) in pn.iter_mut().zip(row.iter()) { *p += rhk * u; }
                }
                for d in 0..HIDDEN_DIM {
                    let nv = pn[d].tanh();
                    h[d] = (1.0 - z[d]) * nv + z[d] * h[d];
                }
            }
            let mut acc = self.b_out.data[0];
            for (&hv, &wv) in h.iter().zip(self.w_out.data.iter()) { acc += hv * wv; }
            preds[i] = acc;
        }
        preds
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut data_dir = PathBuf::new();
    let mut json_out: Option<PathBuf> = None;
    let mut epochs: usize = 8;
    let mut batch_size: usize = 32;
    let mut lr: f32 = 3e-3;
    let mut wd: f32 = 1e-4;
    let mut seed: u64 = 42;
    let mut threads: usize = 1;

    let mut i = 1;
    while i < args.len() {
        let a = args[i].as_str();
        let nv = |idx: &mut usize| -> String { *idx += 1; args[*idx].clone() };
        match a {
            "--data-dir" => data_dir = PathBuf::from(nv(&mut i)),
            "--epochs" => epochs = nv(&mut i).parse().unwrap(),
            "--batch-size" => batch_size = nv(&mut i).parse().unwrap(),
            "--lr" => lr = nv(&mut i).parse().unwrap(),
            "--weight-decay" => wd = nv(&mut i).parse().unwrap(),
            "--seed" => seed = nv(&mut i).parse().unwrap(),
            "--threads" => threads = nv(&mut i).parse::<usize>().unwrap().max(1),
            "--json-out" => json_out = Some(PathBuf::from(nv(&mut i))),
            other => panic!("Unknown arg: {}", other),
        }
        i += 1;
    }

    let t_load0 = Instant::now();
    let train_x = read_f32_bin(&data_dir.join("train_x.bin"), N_TRAIN * SEQ_LEN);
    let train_y = read_f32_bin(&data_dir.join("train_y.bin"), N_TRAIN);
    let test_x = read_f32_bin(&data_dir.join("test_x.bin"), N_TEST * SEQ_LEN);
    let test_y = read_f32_bin(&data_dir.join("test_y.bin"), N_TEST);
    let load_time_s = t_load0.elapsed().as_secs_f64();

    let mut rng = SplitMix64::new(seed);
    let t_init0 = Instant::now();
    let mut gru = GruForecaster::new(&mut rng, batch_size);
    let init_time_s = t_init0.elapsed().as_secs_f64();

    let y_mean: f64 = test_y.iter().map(|&v| v as f64).sum::<f64>() / N_TEST as f64;
    let test_var: f64 = test_y.iter().map(|&v| { let d = v as f64 - y_mean; d * d }).sum::<f64>() / N_TEST as f64;

    let runtime_str = if threads > 1 { "Rust 2021 (std::thread::scope)" } else { "Rust 2021 (single-thread)" };
    println!(
        "[Rust] GRU({}) | params={} | {} | threads={} | epochs={} | B={} | T={}",
        HIDDEN_DIM, gru.total_params(), runtime_str, threads, epochs, batch_size, SEQ_LEN
    );

    let mut indices = vec![0usize; N_TRAIN];
    struct Rec { epoch: usize, train_mse: f64, test_mse: f64, test_rmse: f64, test_r2: f64, train_s: f64, eval_s: f64 }
    let mut history = Vec::with_capacity(epochs);
    let mut total_train_s = 0.0f64;
    let mut total_eval_s = 0.0f64;

    for ep in 1..=epochs {
        let t0 = Instant::now();
        rng.shuffle_indices(&mut indices);
        let mut mse_sum = 0.0f64;
        let mut nb = 0usize;
        let mut start = 0;
        while start < N_TRAIN {
            let end = (start + batch_size).min(N_TRAIN);
            mse_sum += gru.train_batch(&train_x, &train_y, &indices[start..end], lr, wd, threads);
            nb += 1;
            start = end;
        }
        let ep_train_s = t0.elapsed().as_secs_f64();
        total_train_s += ep_train_s;

        let te0 = Instant::now();
        let preds = gru.predict_batch(&test_x, N_TEST, 64, threads);
        let ep_eval_s = te0.elapsed().as_secs_f64();
        total_eval_s += ep_eval_s;

        let tmse: f64 = preds.iter().zip(test_y.iter()).map(|(&p, &y)| { let d = (p - y) as f64; d * d }).sum::<f64>() / N_TEST as f64;
        let trmse = tmse.sqrt();
        let tr2 = 1.0 - tmse / test_var;
        history.push(Rec { epoch: ep, train_mse: mse_sum / nb as f64, test_mse: tmse, test_rmse: trmse, test_r2: tr2, train_s: ep_train_s, eval_s: ep_eval_s });
        println!("  Epoch {:2}/{} | train_mse={:.5} | test_rmse={:.4} | R2={:.5} | train={:.3}s", ep, epochs, mse_sum / nb as f64, trmse, tr2, ep_train_s);
    }

    let ts0 = Instant::now();
    let stream_preds = gru.predict_streaming_1by1(&test_x, N_TEST);
    let stream_s = ts0.elapsed().as_secs_f64();
    let final_mse: f64 = stream_preds.iter().zip(test_y.iter()).map(|(&p, &y)| { let d = (p - y) as f64; d * d }).sum::<f64>() / N_TEST as f64;
    let final_rmse = final_mse.sqrt();
    let final_r2 = 1.0 - final_mse / test_var;
    let train_sps = (N_TRAIN * epochs) as f64 / total_train_s;
    let stream_steps_ps = (N_TEST * SEQ_LEN) as f64 / stream_s;

    println!(
        "[Rust] Done | train={:.3}s ({:.0} seq/s) | stream_1600={:.3}s ({:.0} steps/s) | RMSE={:.4} | R2={:.5}",
        total_train_s, train_sps, stream_s, stream_steps_ps, final_rmse, final_r2
    );

    if let Some(path) = json_out {
        if let Some(p) = path.parent() { if !p.as_os_str().is_empty() { fs::create_dir_all(p).unwrap(); } }
        let mut w = BufWriter::new(File::create(&path).unwrap());
        writeln!(w, "{{").unwrap();
        writeln!(w, "  \"language\": \"Rust\",").unwrap();
        writeln!(w, "  \"runtime\": \"{}\",", runtime_str).unwrap();
        writeln!(w, "  \"threads\": {},", threads).unwrap();
        writeln!(w, "  \"parameters\": {},", gru.total_params()).unwrap();
        writeln!(w, "  \"epochs\": {},", epochs).unwrap();
        writeln!(w, "  \"batch_size\": {},", batch_size).unwrap();
        writeln!(w, "  \"seq_len\": {},", SEQ_LEN).unwrap();
        writeln!(w, "  \"lr\": {:.8},", lr).unwrap();
        writeln!(w, "  \"weight_decay\": {:.8},", wd).unwrap();
        writeln!(w, "  \"seed\": {},", seed).unwrap();
        writeln!(w, "  \"load_time_s\": {:.8},", load_time_s).unwrap();
        writeln!(w, "  \"init_time_s\": {:.8},", init_time_s).unwrap();
        writeln!(w, "  \"total_train_time_s\": {:.8},", total_train_s).unwrap();
        writeln!(w, "  \"total_eval_time_s\": {:.8},", total_eval_s).unwrap();
        writeln!(w, "  \"train_seq_per_sec\": {:.8},", train_sps).unwrap();
        writeln!(w, "  \"stream_infer_1600_s\": {:.8},", stream_s).unwrap();
        writeln!(w, "  \"stream_steps_per_sec\": {:.8},", stream_steps_ps).unwrap();
        writeln!(w, "  \"final_train_mse\": {:.8},", history.last().unwrap().train_mse).unwrap();
        writeln!(w, "  \"final_test_mse\": {:.8},", final_mse).unwrap();
        writeln!(w, "  \"final_test_rmse\": {:.8},", final_rmse).unwrap();
        writeln!(w, "  \"final_test_r2\": {:.8},", final_r2).unwrap();
        write!(w, "  \"sample_truth\": [").unwrap();
        for (i, &v) in test_y[..200].iter().enumerate() { write!(w, "{:.8}{}", v, if i + 1 < 200 { ", " } else { "" }).unwrap(); }
        write!(w, "],\n  \"sample_pred\": [").unwrap();
        for (i, &v) in stream_preds[..200].iter().enumerate() { write!(w, "{:.8}{}", v, if i + 1 < 200 { ", " } else { "" }).unwrap(); }
        writeln!(w, "],\n  \"history\": [").unwrap();
        for (i, h) in history.iter().enumerate() {
            writeln!(
                w,
                "    {{\"epoch\": {}, \"train_mse\": {:.8}, \"test_mse\": {:.8}, \"test_rmse\": {:.8}, \"test_r2\": {:.8}, \"train_time_s\": {:.8}, \"eval_time_s\": {:.8}}}{}",
                h.epoch, h.train_mse, h.test_mse, h.test_rmse, h.test_r2, h.train_s, h.eval_s,
                if i + 1 < history.len() { "," } else { "" }
            ).unwrap();
        }
        writeln!(w, "  ]\n}}").unwrap();
    }
}
