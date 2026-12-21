#![forbid(unsafe_code)]
//! Fashion-MNIST Denoising Autoencoder (784 -> 128 -> 32 -> 128 -> 784, MSE, AdamW)
//! Implemented from scratch in safe Rust (zero external crates).

use std::env;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::thread;
use std::time::Instant;

const IN_DIM: usize = 784;
const H1_DIM: usize = 128;
const LATENT_DIM: usize = 32;
const H2_DIM: usize = 128;
const OUT_DIM: usize = 784;
const N_TRAIN: usize = 20000;
const N_TEST: usize = 5000;
const N_STREAM: usize = 1000;
const SAMPLE_INDICES: [usize; 10] = [19, 2, 1, 13, 6, 8, 4, 9, 18, 0];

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
        ((self.next_u64() >> 11) as f64 + 0.5) * (1.0 / 9_007_199_254_740_992.0)
    }

    fn fill_normal_f32(&mut self, out: &mut [f32], std_dev: f64) {
        let two_pi = 2.0 * std::f64::consts::PI;
        let mut i = 0;
        while i < out.len() {
            let u1 = self.next_f64_open01();
            let u2 = self.next_f64_open01();
            let r = (-2.0 * u1.ln()).sqrt() * std_dev;
            let th = two_pi * u2;
            out[i] = (r * th.cos()) as f32;
            if i + 1 < out.len() {
                out[i + 1] = (r * th.sin()) as f32;
            }
            i += 2;
        }
    }

    fn shuffle_indices(&mut self, idx: &mut [usize]) {
        for (i, v) in idx.iter_mut().enumerate() {
            *v = i;
        }
        for i in (1..idx.len()).rev() {
            let j = (self.next_u64() % (i as u64 + 1)) as usize;
            idx.swap(i, j);
        }
    }
}

fn read_f32_bin(path: &Path, count: usize) -> Vec<f32> {
    let bytes = fs::read(path).unwrap_or_else(|e| panic!("Failed to read {:?}: {}", path, e));
    assert_eq!(bytes.len(), count * 4);
    let mut out = Vec::with_capacity(count);
    for ch in bytes.chunks_exact(4) {
        out.push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
    }
    out
}

#[inline]
fn axpy_slice(dst: &mut [f32], src: &[f32], a: f32) {
    for (y, &x) in dst.iter_mut().zip(src.iter()) {
        *y += a * x;
    }
}

#[inline]
fn dot_slice(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        acc += x * y;
    }
    acc
}

fn matmul_add_bias_rows(a: &[f32], b: &[f32], bias: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
    for i in 0..m {
        let c_row = &mut c[i * n..(i + 1) * n];
        c_row.copy_from_slice(bias);
        let a_row = &a[i * k..(i + 1) * k];
        for kk in 0..k {
            let av = a_row[kk];
            let b_row = &b[kk * n..(kk + 1) * n];
            axpy_slice(c_row, b_row, av);
        }
    }
}

fn matmul_add_bias(a: &[f32], b: &[f32], bias: &[f32], c: &mut [f32], m: usize, k: usize, n: usize, threads: usize) {
    if threads > 1 && m >= 16 && (m * k * n) >= 500_000 {
        let mid = m / 2;
        let (a0, a1) = a.split_at(mid * k);
        let (c0, c1) = c.split_at_mut(mid * n);
        thread::scope(|s| {
            let h = s.spawn(move || matmul_add_bias_rows(a1, b, bias, c1, m - mid, k, n));
            matmul_add_bias_rows(a0, b, bias, c0, mid, k, n);
            h.join().unwrap();
        });
    } else {
        matmul_add_bias_rows(a, b, bias, c, m, k, n);
    }
}

fn matmul_a_bt_rows(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
    for i in 0..m {
        let a_row = &a[i * k..(i + 1) * k];
        let c_row = &mut c[i * n..(i + 1) * n];
        for j in 0..n {
            c_row[j] = dot_slice(a_row, &b[j * k..(j + 1) * k]);
        }
    }
}

fn matmul_a_bt(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize, threads: usize) {
    if threads > 1 && m >= 16 && (m * k * n) >= 500_000 {
        let mid = m / 2;
        let (a0, a1) = a.split_at(mid * k);
        let (c0, c1) = c.split_at_mut(mid * n);
        thread::scope(|s| {
            let h = s.spawn(move || matmul_a_bt_rows(a1, b, c1, m - mid, k, n));
            matmul_a_bt_rows(a0, b, c0, mid, k, n);
            h.join().unwrap();
        });
    } else {
        matmul_a_bt_rows(a, b, c, m, k, n);
    }
}

fn matmul_at_b_range(a: &[f32], b: &[f32], c_slice: &mut [f32], m_start: usize, m_count: usize, m_total: usize, k: usize, n: usize) {
    c_slice.fill(0.0);
    for kk in 0..k {
        let b_row = &b[kk * n..(kk + 1) * n];
        let a_row = &a[kk * m_total..(kk + 1) * m_total];
        for dm in 0..m_count {
            let av = a_row[m_start + dm];
            let c_row = &mut c_slice[dm * n..(dm + 1) * n];
            axpy_slice(c_row, b_row, av);
        }
    }
}

fn matmul_at_b(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize, threads: usize) {
    if threads > 1 && m >= 16 && (m * k * n) >= 500_000 {
        let mid = m / 2;
        let (c0, c1) = c.split_at_mut(mid * n);
        thread::scope(|s| {
            let h = s.spawn(move || matmul_at_b_range(a, b, c1, mid, m - mid, m, k, n));
            matmul_at_b_range(a, b, c0, 0, mid, m, k, n);
            h.join().unwrap();
        });
    } else {
        matmul_at_b_range(a, b, c, 0, m, m, k, n);
    }
}

fn bias_grad_sum(dz: &[f32], db: &mut [f32], m: usize, n: usize) {
    db.fill(0.0);
    for i in 0..m {
        let row = &dz[i * n..(i + 1) * n];
        for (d, &v) in db.iter_mut().zip(row.iter()) {
            *d += v;
        }
    }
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
        Self {
            data: vec![0.0; n],
            grad: vec![0.0; n],
            m: vec![0.0; n],
            v: vec![0.0; n],
            use_wd,
        }
    }

    fn adamw_step(&mut self, lr: f32, wd: f32, bc1: f32, bc2: f32) {
        let wdp = if self.use_wd { wd } else { 0.0 };
        let eps = 1e-8f32;
        for i in 0..self.data.len() {
            let g = self.grad[i];
            self.m[i] = 0.9 * self.m[i] + 0.1 * g;
            self.v[i] = 0.999 * self.v[i] + 0.001 * g * g;
            let mh = self.m[i] * bc1;
            let vh = self.v[i] * bc2;
            self.data[i] -= lr * (mh / (vh.sqrt() + eps) + wdp * self.data[i]);
        }
    }
}

struct DenoisingAE {
    w1: Param, b1: Param,
    w2: Param, b2: Param,
    w3: Param, b3: Param,
    w4: Param, b4: Param,
    step_num: i32,

    x_noisy_b: Vec<f32>, x_clean_b: Vec<f32>,
    h1: Vec<f32>, z: Vec<f32>, h2: Vec<f32>, y_hat: Vec<f32>,
    dz4: Vec<f32>, dh2: Vec<f32>, dz3: Vec<f32>, dz: Vec<f32>,
    dz2: Vec<f32>, dh1: Vec<f32>, dz1: Vec<f32>,
}

impl DenoisingAE {
    fn new(rng: &mut SplitMix64, max_b: usize) -> Self {
        let mut w1 = Param::new(IN_DIM * H1_DIM, true);
        let b1 = Param::new(H1_DIM, false);
        let mut w2 = Param::new(H1_DIM * LATENT_DIM, true);
        let b2 = Param::new(LATENT_DIM, false);
        let mut w3 = Param::new(LATENT_DIM * H2_DIM, true);
        let b3 = Param::new(H2_DIM, false);
        let mut w4 = Param::new(H2_DIM * OUT_DIM, true);
        let b4 = Param::new(OUT_DIM, false);

        rng.fill_normal_f32(&mut w1.data, (2.0 / IN_DIM as f64).sqrt());
        rng.fill_normal_f32(&mut w2.data, (2.0 / H1_DIM as f64).sqrt());
        rng.fill_normal_f32(&mut w3.data, (2.0 / LATENT_DIM as f64).sqrt());
        rng.fill_normal_f32(&mut w4.data, (1.0 / H2_DIM as f64).sqrt());

        Self {
            w1, b1, w2, b2, w3, b3, w4, b4,
            step_num: 0,
            x_noisy_b: vec![0.0; max_b * IN_DIM],
            x_clean_b: vec![0.0; max_b * OUT_DIM],
            h1: vec![0.0; max_b * H1_DIM],
            z: vec![0.0; max_b * LATENT_DIM],
            h2: vec![0.0; max_b * H2_DIM],
            y_hat: vec![0.0; max_b * OUT_DIM],
            dz4: vec![0.0; max_b * OUT_DIM],
            dh2: vec![0.0; max_b * H2_DIM],
            dz3: vec![0.0; max_b * H2_DIM],
            dz: vec![0.0; max_b * LATENT_DIM],
            dz2: vec![0.0; max_b * LATENT_DIM],
            dh1: vec![0.0; max_b * H1_DIM],
            dz1: vec![0.0; max_b * H1_DIM],
        }
    }

    fn total_params(&self) -> usize {
        self.w1.data.len() + self.b1.data.len()
            + self.w2.data.len() + self.b2.data.len()
            + self.w3.data.len() + self.b3.data.len()
            + self.w4.data.len() + self.b4.data.len()
    }

    fn train_batch(&mut self, x_noisy: &[f32], x_clean: &[f32], bidx: &[usize], lr: f32, wd: f32, threads: usize) -> f64 {
        let b = bidx.len();
        for (i, &idx) in bidx.iter().enumerate() {
            let src = idx * IN_DIM;
            let dst = i * IN_DIM;
            self.x_noisy_b[dst..dst + IN_DIM].copy_from_slice(&x_noisy[src..src + IN_DIM]);
            self.x_clean_b[dst..dst + OUT_DIM].copy_from_slice(&x_clean[src..src + OUT_DIM]);
        }

        // Forward
        matmul_add_bias(&self.x_noisy_b[..b * IN_DIM], &self.w1.data, &self.b1.data, &mut self.h1[..b * H1_DIM], b, IN_DIM, H1_DIM, threads);
        for v in &mut self.h1[..b * H1_DIM] { if *v < 0.0 { *v = 0.0; } }

        matmul_add_bias(&self.h1[..b * H1_DIM], &self.w2.data, &self.b2.data, &mut self.z[..b * LATENT_DIM], b, H1_DIM, LATENT_DIM, threads);
        for v in &mut self.z[..b * LATENT_DIM] { if *v < 0.0 { *v = 0.0; } }

        matmul_add_bias(&self.z[..b * LATENT_DIM], &self.w3.data, &self.b3.data, &mut self.h2[..b * H2_DIM], b, LATENT_DIM, H2_DIM, threads);
        for v in &mut self.h2[..b * H2_DIM] { if *v < 0.0 { *v = 0.0; } }

        let n_out = b * OUT_DIM;
        matmul_add_bias(&self.h2[..b * H2_DIM], &self.w4.data, &self.b4.data, &mut self.y_hat[..n_out], b, H2_DIM, OUT_DIM, threads);
        let scale = 2.0f32 / n_out as f32;
        let mut sq_sum = 0.0f64;
        for i in 0..n_out {
            let yh = 1.0f32 / (1.0f32 + (-self.y_hat[i]).exp());
            self.y_hat[i] = yh;
            let diff = yh - self.x_clean_b[i];
            sq_sum += (diff as f64) * (diff as f64);
            self.dz4[i] = scale * diff * yh * (1.0f32 - yh);
        }

        // Backward
        matmul_at_b(&self.h2[..b * H2_DIM], &self.dz4[..n_out], &mut self.w4.grad, H2_DIM, b, OUT_DIM, threads);
        bias_grad_sum(&self.dz4[..n_out], &mut self.b4.grad, b, OUT_DIM);

        matmul_a_bt(&self.dz4[..n_out], &self.w4.data, &mut self.dh2[..b * H2_DIM], b, OUT_DIM, H2_DIM, threads);
        for i in 0..b * H2_DIM { self.dz3[i] = if self.h2[i] > 0.0 { self.dh2[i] } else { 0.0 }; }

        matmul_at_b(&self.z[..b * LATENT_DIM], &self.dz3[..b * H2_DIM], &mut self.w3.grad, LATENT_DIM, b, H2_DIM, threads);
        bias_grad_sum(&self.dz3[..b * H2_DIM], &mut self.b3.grad, b, H2_DIM);

        matmul_a_bt(&self.dz3[..b * H2_DIM], &self.w3.data, &mut self.dz[..b * LATENT_DIM], b, H2_DIM, LATENT_DIM, threads);
        for i in 0..b * LATENT_DIM { self.dz2[i] = if self.z[i] > 0.0 { self.dz[i] } else { 0.0 }; }

        matmul_at_b(&self.h1[..b * H1_DIM], &self.dz2[..b * LATENT_DIM], &mut self.w2.grad, H1_DIM, b, LATENT_DIM, threads);
        bias_grad_sum(&self.dz2[..b * LATENT_DIM], &mut self.b2.grad, b, LATENT_DIM);

        matmul_a_bt(&self.dz2[..b * LATENT_DIM], &self.w2.data, &mut self.dh1[..b * H1_DIM], b, LATENT_DIM, H1_DIM, threads);
        for i in 0..b * H1_DIM { self.dz1[i] = if self.h1[i] > 0.0 { self.dh1[i] } else { 0.0 }; }

        matmul_at_b(&self.x_noisy_b[..b * IN_DIM], &self.dz1[..b * H1_DIM], &mut self.w1.grad, IN_DIM, b, H1_DIM, threads);
        bias_grad_sum(&self.dz1[..b * H1_DIM], &mut self.b1.grad, b, H1_DIM);

        // AdamW
        self.step_num += 1;
        let bc1 = (1.0 / (1.0 - 0.9f64.powi(self.step_num))) as f32;
        let bc2 = (1.0 / (1.0 - 0.999f64.powi(self.step_num))) as f32;
        self.w1.adamw_step(lr, wd, bc1, bc2);
        self.b1.adamw_step(lr, wd, bc1, bc2);
        self.w2.adamw_step(lr, wd, bc1, bc2);
        self.b2.adamw_step(lr, wd, bc1, bc2);
        self.w3.adamw_step(lr, wd, bc1, bc2);
        self.b3.adamw_step(lr, wd, bc1, bc2);
        self.w4.adamw_step(lr, wd, bc1, bc2);
        self.b4.adamw_step(lr, wd, bc1, bc2);

        sq_sum / n_out as f64
    }

    fn reconstruct_batch(&self, x_noisy: &[f32], n: usize, eval_b: usize, threads: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; n * OUT_DIM];
        let mut eh1 = vec![0.0f32; eval_b * H1_DIM];
        let mut ez = vec![0.0f32; eval_b * LATENT_DIM];
        let mut eh2 = vec![0.0f32; eval_b * H2_DIM];
        let mut s = 0;
        while s < n {
            let b = eval_b.min(n - s);
            let xslice = &x_noisy[s * IN_DIM..(s + b) * IN_DIM];
            let oslice = &mut out[s * OUT_DIM..(s + b) * OUT_DIM];
            matmul_add_bias(xslice, &self.w1.data, &self.b1.data, &mut eh1[..b * H1_DIM], b, IN_DIM, H1_DIM, threads);
            for v in &mut eh1[..b * H1_DIM] { if *v < 0.0 { *v = 0.0; } }
            matmul_add_bias(&eh1[..b * H1_DIM], &self.w2.data, &self.b2.data, &mut ez[..b * LATENT_DIM], b, H1_DIM, LATENT_DIM, threads);
            for v in &mut ez[..b * LATENT_DIM] { if *v < 0.0 { *v = 0.0; } }
            matmul_add_bias(&ez[..b * LATENT_DIM], &self.w3.data, &self.b3.data, &mut eh2[..b * H2_DIM], b, LATENT_DIM, H2_DIM, threads);
            for v in &mut eh2[..b * H2_DIM] { if *v < 0.0 { *v = 0.0; } }
            matmul_add_bias(&eh2[..b * H2_DIM], &self.w4.data, &self.b4.data, oslice, b, H2_DIM, OUT_DIM, threads);
            for v in oslice.iter_mut() { *v = 1.0f32 / (1.0f32 + (-*v).exp()); }
            s += b;
        }
        out
    }

    fn denoise_1by1(&self, x_noisy: &[f32], n: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; n * OUT_DIM];
        let mut sh1 = [0.0f32; H1_DIM];
        let mut sz = [0.0f32; LATENT_DIM];
        let mut sh2 = [0.0f32; H2_DIM];

        for i in 0..n {
            let x = &x_noisy[i * IN_DIM..(i + 1) * IN_DIM];
            let y = &mut out[i * OUT_DIM..(i + 1) * OUT_DIM];

            sh1.copy_from_slice(&self.b1.data);
            for (k, &xk) in x.iter().enumerate() {
                axpy_slice(&mut sh1, &self.w1.data[k * H1_DIM..(k + 1) * H1_DIM], xk);
            }
            for v in &mut sh1 { if *v < 0.0 { *v = 0.0; } }

            sz.copy_from_slice(&self.b2.data);
            for (k, &hk) in sh1.iter().enumerate() {
                axpy_slice(&mut sz, &self.w2.data[k * LATENT_DIM..(k + 1) * LATENT_DIM], hk);
            }
            for v in &mut sz { if *v < 0.0 { *v = 0.0; } }

            sh2.copy_from_slice(&self.b3.data);
            for (k, &zk) in sz.iter().enumerate() {
                axpy_slice(&mut sh2, &self.w3.data[k * H2_DIM..(k + 1) * H2_DIM], zk);
            }
            for v in &mut sh2 { if *v < 0.0 { *v = 0.0; } }

            y.copy_from_slice(&self.b4.data);
            for (k, &hk) in sh2.iter().enumerate() {
                axpy_slice(y, &self.w4.data[k * OUT_DIM..(k + 1) * OUT_DIM], hk);
            }
            for v in y.iter_mut() { *v = 1.0f32 / (1.0f32 + (-*v).exp()); }
        }
        out
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut data_dir = PathBuf::new();
    let mut json_out: Option<PathBuf> = None;
    let mut epochs: usize = 10;
    let mut batch_size: usize = 64;
    let mut lr: f32 = 2e-3;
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
    let train_clean = read_f32_bin(&data_dir.join("train_clean.bin"), N_TRAIN * IN_DIM);
    let train_noisy = read_f32_bin(&data_dir.join("train_noisy.bin"), N_TRAIN * IN_DIM);
    let test_clean = read_f32_bin(&data_dir.join("test_clean.bin"), N_TEST * IN_DIM);
    let test_noisy = read_f32_bin(&data_dir.join("test_noisy.bin"), N_TEST * IN_DIM);
    let load_time_s = t_load0.elapsed().as_secs_f64();

    let mut rng = SplitMix64::new(seed);
    let t_init0 = Instant::now();
    let mut ae = DenoisingAE::new(&mut rng, batch_size);
    let init_time_s = t_init0.elapsed().as_secs_f64();

    let runtime_str = if threads > 1 { "Rust 2021 (std::thread::scope)" } else { "Rust 2021 (single-thread)" };
    println!(
        "[Rust] DAE(784->128->32->128->784) | params={} | {} | threads={} | epochs={} | B={}",
        ae.total_params(), runtime_str, threads, epochs, batch_size
    );

    let mut indices = vec![0usize; N_TRAIN];
    struct Rec { epoch: usize, train_mse: f64, test_mse: f64, test_psnr: f64, train_s: f64, eval_s: f64 }
    let mut history = Vec::with_capacity(epochs);
    let mut total_train_s = 0.0f64;
    let mut total_eval_s = 0.0f64;

    for ep in 1..=epochs {
        let t0 = Instant::now();
        rng.shuffle_indices(&mut indices);
        let mut mse_sum = 0.0f64;
        let mut nb = 0usize;
        let mut s = 0;
        while s < N_TRAIN {
            let e = (s + batch_size).min(N_TRAIN);
            mse_sum += ae.train_batch(&train_noisy, &train_clean, &indices[s..e], lr, wd, threads);
            nb += 1;
            s = e;
        }
        let ep_train_s = t0.elapsed().as_secs_f64();
        total_train_s += ep_train_s;

        let te0 = Instant::now();
        let recon = ae.reconstruct_batch(&test_noisy, N_TEST, 128, threads);
        let ep_eval_s = te0.elapsed().as_secs_f64();
        total_eval_s += ep_eval_s;

        let tmse: f64 = recon.iter().zip(test_clean.iter()).map(|(&a, &b)| {
            let d = a as f64 - b as f64;
            d * d
        }).sum::<f64>() / recon.len() as f64;
        let tpsnr = 10.0 * (1.0 / tmse).log10();
        history.push(Rec { epoch: ep, train_mse: mse_sum / nb as f64, test_mse: tmse, test_psnr: tpsnr, train_s: ep_train_s, eval_s: ep_eval_s });
        println!(
            "  Epoch {:2}/{} | train_mse={:.5} | test_mse={:.5} | PSNR={:.2} dB | train={:.3}s",
            ep, epochs, mse_sum / nb as f64, tmse, tpsnr, ep_train_s
        );
    }

    let ts0 = Instant::now();
    let _stream_out = ae.denoise_1by1(&test_noisy, N_STREAM);
    let infer_1000_s = ts0.elapsed().as_secs_f64();
    let infer_ips = N_STREAM as f64 / infer_1000_s;

    let final_recon = ae.reconstruct_batch(&test_noisy, N_TEST, 128, threads);
    let final_mse: f64 = final_recon.iter().zip(test_clean.iter()).map(|(&a, &b)| {
        let d = a as f64 - b as f64;
        d * d
    }).sum::<f64>() / final_recon.len() as f64;
    let final_psnr = 10.0 * (1.0 / final_mse).log10();
    let train_ips = (N_TRAIN * epochs) as f64 / total_train_s;

    println!(
        "[Rust] Done | train={:.3}s ({:.0} img/s) | infer_1000(B=1)={:.3}s ({:.0} img/s) | test_mse={:.5} | PSNR={:.2} dB",
        total_train_s, train_ips, infer_1000_s, infer_ips, final_mse, final_psnr
    );

    if let Some(path) = json_out {
        if let Some(parent) = path.parent() { fs::create_dir_all(parent).unwrap(); }
        let mut out = BufWriter::new(File::create(path).unwrap());
        writeln!(out, "{{").unwrap();
        writeln!(out, "  \"language\": \"Rust\",").unwrap();
        writeln!(out, "  \"runtime\": \"{}\",", runtime_str).unwrap();
        writeln!(out, "  \"threads\": {},", threads).unwrap();
        writeln!(out, "  \"parameters\": {},", ae.total_params()).unwrap();
        writeln!(out, "  \"epochs\": {},", epochs).unwrap();
        writeln!(out, "  \"batch_size\": {},", batch_size).unwrap();
        writeln!(out, "  \"lr\": {:.8},", lr).unwrap();
        writeln!(out, "  \"weight_decay\": {:.8},", wd).unwrap();
        writeln!(out, "  \"seed\": {},", seed).unwrap();
        writeln!(out, "  \"load_time_s\": {:.8},", load_time_s).unwrap();
        writeln!(out, "  \"init_time_s\": {:.8},", init_time_s).unwrap();
        writeln!(out, "  \"total_train_time_s\": {:.8},", total_train_s).unwrap();
        writeln!(out, "  \"total_eval_time_s\": {:.8},", total_eval_s).unwrap();
        writeln!(out, "  \"train_img_per_sec\": {:.8},", train_ips).unwrap();
        writeln!(out, "  \"infer_1000_s\": {:.8},", infer_1000_s).unwrap();
        writeln!(out, "  \"infer_img_per_sec\": {:.8},", infer_ips).unwrap();
        writeln!(out, "  \"final_train_mse\": {:.8},", history.last().unwrap().train_mse).unwrap();
        writeln!(out, "  \"final_test_mse\": {:.8},", final_mse).unwrap();
        writeln!(out, "  \"final_test_psnr_db\": {:.8},", final_psnr).unwrap();
        writeln!(out, "  \"sample_indices\": [19, 2, 1, 13, 6, 8, 4, 9, 18, 0],").unwrap();
        writeln!(out, "  \"sample_recon\": [").unwrap();
        for (si, &idx) in SAMPLE_INDICES.iter().enumerate() {
            let img = &final_recon[idx * OUT_DIM..(idx + 1) * OUT_DIM];
            write!(out, "    [").unwrap();
            for (p, &v) in img.iter().enumerate() {
                write!(out, "{:.4}{}", v, if p + 1 < OUT_DIM { "," } else { "" }).unwrap();
            }
            writeln!(out, "]{}", if si + 1 < 10 { "," } else { "" }).unwrap();
        }
        writeln!(out, "  ],").unwrap();
        writeln!(out, "  \"history\": [").unwrap();
        for (idx, h) in history.iter().enumerate() {
            writeln!(
                out,
                "    {{\"epoch\": {}, \"train_mse\": {:.8}, \"test_mse\": {:.8}, \"test_psnr_db\": {:.8}, \"train_time_s\": {:.8}, \"eval_time_s\": {:.8}}}{}",
                h.epoch, h.train_mse, h.test_mse, h.test_psnr, h.train_s, h.eval_s,
                if idx + 1 < history.len() { "," } else { "" }
            ).unwrap();
        }
        writeln!(out, "  ]\n}}").unwrap();
    }
}
