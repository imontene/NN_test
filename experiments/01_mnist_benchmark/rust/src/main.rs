//! MNIST Multi-Layer Perceptron (784 -> 128 -> 64 -> 10) in pure Rust.
//!
//! Zero external dependencies, `#![forbid(unsafe_code)]`.
//! Exact same architecture, PRNG, initialization, shuffle, and SGD+Momentum math
//! as the Python and C++ implementations.

#![forbid(unsafe_code)]

use std::env;
use std::f64::consts::PI;
use std::fs::{self, File};
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::thread;
use std::time::Instant;

const INPUT_DIM: usize = 784;
const HIDDEN1_DIM: usize = 128;
const HIDDEN2_DIM: usize = 64;
const OUTPUT_DIM: usize = 10;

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

    fn shuffle_indices(&mut self, indices: &mut [usize]) {
        for (i, slot) in indices.iter_mut().enumerate() {
            *slot = i;
        }
        for i in (1..indices.len()).rev() {
            let j = (self.next_u64() % (i as u64 + 1)) as usize;
            indices.swap(i, j);
        }
    }
}

fn read_be_u32(r: &mut impl Read) -> u32 {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf).expect("Unexpected EOF in IDX header");
    u32::from_be_bytes(buf)
}

struct Dataset {
    count: usize,
    images: Vec<f32>,
    labels: Vec<u8>,
}

fn load_mnist_split(img_path: &Path, lbl_path: &Path) -> Dataset {
    let mut f_img = File::open(img_path)
        .unwrap_or_else(|e| panic!("Cannot open {}: {}", img_path.display(), e));
    let magic = read_be_u32(&mut f_img);
    assert_eq!(magic, 2051, "Invalid image magic in {}", img_path.display());
    let count = read_be_u32(&mut f_img) as usize;
    let rows = read_be_u32(&mut f_img) as usize;
    let cols = read_be_u32(&mut f_img) as usize;
    let total = count * rows * cols;
    let mut raw = vec![0u8; total];
    f_img.read_exact(&mut raw).expect("Truncated image file");
    let scale = 1.0f32 / 255.0f32;
    let images: Vec<f32> = raw.iter().map(|&px| px as f32 * scale).collect();

    let mut f_lbl = File::open(lbl_path)
        .unwrap_or_else(|e| panic!("Cannot open {}: {}", lbl_path.display(), e));
    let lmagic = read_be_u32(&mut f_lbl);
    assert_eq!(lmagic, 2049, "Invalid label magic in {}", lbl_path.display());
    let lcount = read_be_u32(&mut f_lbl) as usize;
    assert_eq!(lcount, count, "Image/label count mismatch");
    let mut labels = vec![0u8; lcount];
    f_lbl.read_exact(&mut labels).expect("Truncated label file");

    Dataset {
        count,
        images,
        labels,
    }
}

// Cache-friendly, auto-vectorizable dense kernels:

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

fn matmul_add_bias(
    a: &[f32],
    b: &[f32],
    bias: &[f32],
    c: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    threads: usize,
) {
    let a_used = &a[..m * k];
    let c_used = &mut c[..m * n];
    if threads <= 1 || m * k * n < 65_536 {
        matmul_add_bias_serial(a_used, b, bias, c_used, k, n);
        return;
    }
    let chunk_rows = (m + threads - 1) / threads;
    thread::scope(|s| {
        for (a_ch, c_ch) in a_used
            .chunks(chunk_rows * k)
            .zip(c_used.chunks_mut(chunk_rows * n))
        {
            s.spawn(move || {
                matmul_add_bias_serial(a_ch, b, bias, c_ch, k, n);
            });
        }
    });
}

#[inline]
fn matmul_at_b_serial(
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    row_start: usize,
    m_total: usize,
    k: usize,
    n: usize,
) {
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

fn matmul_at_b(
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    threads: usize,
) {
    let a_used = &a[..k * m];
    let b_used = &b[..k * n];
    let c_used = &mut c[..m * n];
    if threads <= 1 || m * k * n < 65_536 {
        matmul_at_b_serial(a_used, b_used, c_used, 0, m, k, n);
        return;
    }
    let chunk_rows = (m + threads - 1) / threads;
    thread::scope(|s| {
        for (idx, c_ch) in c_used.chunks_mut(chunk_rows * n).enumerate() {
            let row_start = idx * chunk_rows;
            s.spawn(move || {
                matmul_at_b_serial(a_used, b_used, c_ch, row_start, m, k, n);
            });
        }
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

fn matmul_a_bt(
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    threads: usize,
) {
    let a_used = &a[..m * k];
    let c_used = &mut c[..m * n];
    if threads <= 1 || m * k * n < 65_536 {
        matmul_a_bt_serial(a_used, b, c_used, k, n);
        return;
    }
    let chunk_rows = (m + threads - 1) / threads;
    thread::scope(|s| {
        for (a_ch, c_ch) in a_used
            .chunks(chunk_rows * k)
            .zip(c_used.chunks_mut(chunk_rows * n))
        {
            s.spawn(move || {
                matmul_a_bt_serial(a_ch, b, c_ch, k, n);
            });
        }
    });
}

#[inline]
fn sgd_momentum_update(param: &mut [f32], vel: &mut [f32], grad: &[f32], lr: f32, momentum: f32) {
    for ((p, v), &g) in param.iter_mut().zip(vel.iter_mut()).zip(grad.iter()) {
        let vi = momentum * *v + g;
        *v = vi;
        *p -= lr * vi;
    }
}

struct MnistMLP {
    w1: Vec<f32>,
    b1: Vec<f32>,
    w2: Vec<f32>,
    b2: Vec<f32>,
    w3: Vec<f32>,
    b3: Vec<f32>,

    vw1: Vec<f32>,
    vb1: Vec<f32>,
    vw2: Vec<f32>,
    vb2: Vec<f32>,
    vw3: Vec<f32>,
    vb3: Vec<f32>,

    // Reusable scratch buffers
    xb: Vec<f32>,
    z1: Vec<f32>,
    a1: Vec<f32>,
    z2: Vec<f32>,
    a2: Vec<f32>,
    z3: Vec<f32>,
    p: Vec<f32>,
    dz3: Vec<f32>,
    da2: Vec<f32>,
    dz2: Vec<f32>,
    da1: Vec<f32>,
    dz1: Vec<f32>,
    dw1: Vec<f32>,
    db1: Vec<f32>,
    dw2: Vec<f32>,
    db2: Vec<f32>,
    dw3: Vec<f32>,
    db3: Vec<f32>,
}

impl MnistMLP {
    fn new(rng: &mut SplitMix64, max_batch: usize) -> Self {
        let mut w1 = vec![0.0f32; INPUT_DIM * HIDDEN1_DIM];
        let mut w2 = vec![0.0f32; HIDDEN1_DIM * HIDDEN2_DIM];
        let mut w3 = vec![0.0f32; HIDDEN2_DIM * OUTPUT_DIM];
        rng.fill_normal_f32(&mut w1, (2.0 / INPUT_DIM as f64).sqrt());
        rng.fill_normal_f32(&mut w2, (2.0 / HIDDEN1_DIM as f64).sqrt());
        rng.fill_normal_f32(&mut w3, (1.0 / HIDDEN2_DIM as f64).sqrt());

        Self {
            w1,
            b1: vec![0.0; HIDDEN1_DIM],
            w2,
            b2: vec![0.0; HIDDEN2_DIM],
            w3,
            b3: vec![0.0; OUTPUT_DIM],

            vw1: vec![0.0; INPUT_DIM * HIDDEN1_DIM],
            vb1: vec![0.0; HIDDEN1_DIM],
            vw2: vec![0.0; HIDDEN1_DIM * HIDDEN2_DIM],
            vb2: vec![0.0; HIDDEN2_DIM],
            vw3: vec![0.0; HIDDEN2_DIM * OUTPUT_DIM],
            vb3: vec![0.0; OUTPUT_DIM],

            xb: vec![0.0; max_batch * INPUT_DIM],
            z1: vec![0.0; max_batch * HIDDEN1_DIM],
            a1: vec![0.0; max_batch * HIDDEN1_DIM],
            z2: vec![0.0; max_batch * HIDDEN2_DIM],
            a2: vec![0.0; max_batch * HIDDEN2_DIM],
            z3: vec![0.0; max_batch * OUTPUT_DIM],
            p: vec![0.0; max_batch * OUTPUT_DIM],
            dz3: vec![0.0; max_batch * OUTPUT_DIM],
            da2: vec![0.0; max_batch * HIDDEN2_DIM],
            dz2: vec![0.0; max_batch * HIDDEN2_DIM],
            da1: vec![0.0; max_batch * HIDDEN1_DIM],
            dz1: vec![0.0; max_batch * HIDDEN1_DIM],
            dw1: vec![0.0; INPUT_DIM * HIDDEN1_DIM],
            db1: vec![0.0; HIDDEN1_DIM],
            dw2: vec![0.0; HIDDEN1_DIM * HIDDEN2_DIM],
            db2: vec![0.0; HIDDEN2_DIM],
            dw3: vec![0.0; HIDDEN2_DIM * OUTPUT_DIM],
            db3: vec![0.0; OUTPUT_DIM],
        }
    }

    fn train_batch(
        &mut self,
        train: &Dataset,
        batch_indices: &[usize],
        lr: f32,
        momentum: f32,
        threads: usize,
    ) -> f64 {
        let b = batch_indices.len();

        // Gather mini-batch into contiguous buffer
        for (i, &idx) in batch_indices.iter().enumerate() {
            let src = &train.images[idx * INPUT_DIM..(idx + 1) * INPUT_DIM];
            let dst = &mut self.xb[i * INPUT_DIM..(i + 1) * INPUT_DIM];
            dst.copy_from_slice(src);
        }

        // Forward Layer 1
        matmul_add_bias(
            &self.xb,
            &self.w1,
            &self.b1,
            &mut self.z1,
            b,
            INPUT_DIM,
            HIDDEN1_DIM,
            threads,
        );
        let n1 = b * HIDDEN1_DIM;
        for (a, &z) in self.a1[..n1].iter_mut().zip(self.z1[..n1].iter()) {
            *a = if z > 0.0 { z } else { 0.0 };
        }

        // Forward Layer 2
        matmul_add_bias(
            &self.a1,
            &self.w2,
            &self.b2,
            &mut self.z2,
            b,
            HIDDEN1_DIM,
            HIDDEN2_DIM,
            threads,
        );
        let n2 = b * HIDDEN2_DIM;
        for (a, &z) in self.a2[..n2].iter_mut().zip(self.z2[..n2].iter()) {
            *a = if z > 0.0 { z } else { 0.0 };
        }

        // Forward Layer 3 + Softmax + Cross-Entropy
        matmul_add_bias(
            &self.a2,
            &self.w3,
            &self.b3,
            &mut self.z3,
            b,
            HIDDEN2_DIM,
            OUTPUT_DIM,
            threads,
        );

        let mut loss_sum = 0.0f64;
        let inv_b = 1.0f32 / b as f32;

        for (i, &idx) in batch_indices.iter().enumerate() {
            let z_row = &self.z3[i * OUTPUT_DIM..(i + 1) * OUTPUT_DIM];
            let p_row = &mut self.p[i * OUTPUT_DIM..(i + 1) * OUTPUT_DIM];
            let dz_row = &mut self.dz3[i * OUTPUT_DIM..(i + 1) * OUTPUT_DIM];

            let mut max_z = z_row[0];
            for &v in &z_row[1..] {
                if v > max_z {
                    max_z = v;
                }
            }
            let mut sum_exp = 0.0f32;
            for (pj, &zj) in p_row.iter_mut().zip(z_row.iter()) {
                let e = (zj - max_z).exp();
                *pj = e;
                sum_exp += e;
            }
            let inv_sum = 1.0f32 / sum_exp;
            for pj in p_row.iter_mut() {
                *pj *= inv_sum;
            }

            let y = train.labels[idx] as usize;
            let py = p_row[y].max(1e-12f32);
            loss_sum += -(py.ln() as f64);

            dz_row.copy_from_slice(p_row);
            dz_row[y] -= 1.0;
            for dzj in dz_row.iter_mut() {
                *dzj *= inv_b;
            }
        }

        // Backward Layer 3
        matmul_at_b(
            &self.a2,
            &self.dz3,
            &mut self.dw3,
            HIDDEN2_DIM,
            b,
            OUTPUT_DIM,
            threads,
        );
        self.db3.fill(0.0);
        for dz_row in self.dz3[..b * OUTPUT_DIM].chunks_exact(OUTPUT_DIM) {
            for (db, &dz) in self.db3.iter_mut().zip(dz_row.iter()) {
                *db += dz;
            }
        }

        matmul_a_bt(
            &self.dz3,
            &self.w3,
            &mut self.da2,
            b,
            OUTPUT_DIM,
            HIDDEN2_DIM,
            threads,
        );
        for ((dz, &da), &z) in self.dz2[..n2]
            .iter_mut()
            .zip(self.da2[..n2].iter())
            .zip(self.z2[..n2].iter())
        {
            *dz = if z > 0.0 { da } else { 0.0 };
        }

        // Backward Layer 2
        matmul_at_b(
            &self.a1,
            &self.dz2,
            &mut self.dw2,
            HIDDEN1_DIM,
            b,
            HIDDEN2_DIM,
            threads,
        );
        self.db2.fill(0.0);
        for dz_row in self.dz2[..n2].chunks_exact(HIDDEN2_DIM) {
            for (db, &dz) in self.db2.iter_mut().zip(dz_row.iter()) {
                *db += dz;
            }
        }

        matmul_a_bt(
            &self.dz2,
            &self.w2,
            &mut self.da1,
            b,
            HIDDEN2_DIM,
            HIDDEN1_DIM,
            threads,
        );
        for ((dz, &da), &z) in self.dz1[..n1]
            .iter_mut()
            .zip(self.da1[..n1].iter())
            .zip(self.z1[..n1].iter())
        {
            *dz = if z > 0.0 { da } else { 0.0 };
        }

        // Backward Layer 1
        matmul_at_b(
            &self.xb,
            &self.dz1,
            &mut self.dw1,
            INPUT_DIM,
            b,
            HIDDEN1_DIM,
            threads,
        );
        self.db1.fill(0.0);
        for dz_row in self.dz1[..n1].chunks_exact(HIDDEN1_DIM) {
            for (db, &dz) in self.db1.iter_mut().zip(dz_row.iter()) {
                *db += dz;
            }
        }

        // SGD with momentum
        sgd_momentum_update(&mut self.w3, &mut self.vw3, &self.dw3, lr, momentum);
        sgd_momentum_update(&mut self.b3, &mut self.vb3, &self.db3, lr, momentum);
        sgd_momentum_update(&mut self.w2, &mut self.vw2, &self.dw2, lr, momentum);
        sgd_momentum_update(&mut self.b2, &mut self.vb2, &self.db2, lr, momentum);
        sgd_momentum_update(&mut self.w1, &mut self.vw1, &self.dw1, lr, momentum);
        sgd_momentum_update(&mut self.b1, &mut self.vb1, &self.db1, lr, momentum);

        loss_sum
    }

    fn evaluate(&self, ds: &Dataset, eval_batch: usize, threads: usize) -> (f64, f64) {
        let mut loss_sum = 0.0f64;
        let mut correct = 0usize;

        let mut z1 = vec![0.0f32; eval_batch * HIDDEN1_DIM];
        let mut a1 = vec![0.0f32; eval_batch * HIDDEN1_DIM];
        let mut z2 = vec![0.0f32; eval_batch * HIDDEN2_DIM];
        let mut a2 = vec![0.0f32; eval_batch * HIDDEN2_DIM];
        let mut z3 = vec![0.0f32; eval_batch * OUTPUT_DIM];

        let mut start = 0;
        while start < ds.count {
            let b = eval_batch.min(ds.count - start);
            let x_slice = &ds.images[start * INPUT_DIM..(start + b) * INPUT_DIM];

            matmul_add_bias(
                x_slice,
                &self.w1,
                &self.b1,
                &mut z1,
                b,
                INPUT_DIM,
                HIDDEN1_DIM,
                threads,
            );
            let n1 = b * HIDDEN1_DIM;
            for (a, &z) in a1[..n1].iter_mut().zip(z1[..n1].iter()) {
                *a = if z > 0.0 { z } else { 0.0 };
            }

            matmul_add_bias(
                &a1,
                &self.w2,
                &self.b2,
                &mut z2,
                b,
                HIDDEN1_DIM,
                HIDDEN2_DIM,
                threads,
            );
            let n2 = b * HIDDEN2_DIM;
            for (a, &z) in a2[..n2].iter_mut().zip(z2[..n2].iter()) {
                *a = if z > 0.0 { z } else { 0.0 };
            }

            matmul_add_bias(
                &a2,
                &self.w3,
                &self.b3,
                &mut z3,
                b,
                HIDDEN2_DIM,
                OUTPUT_DIM,
                threads,
            );

            for i in 0..b {
                let zr = &z3[i * OUTPUT_DIM..(i + 1) * OUTPUT_DIM];
                let mut max_z = zr[0];
                let mut pred = 0usize;
                for (j, &v) in zr.iter().enumerate().skip(1) {
                    if v > max_z {
                        max_z = v;
                        pred = j;
                    }
                }
                let mut probs = [0.0f32; OUTPUT_DIM];
                let mut sum_exp = 0.0f32;
                for (pj, &zj) in probs.iter_mut().zip(zr.iter()) {
                    let e = (zj - max_z).exp();
                    *pj = e;
                    sum_exp += e;
                }
                let y = ds.labels[start + i] as usize;
                if pred == y {
                    correct += 1;
                }
                let py = (probs[y] / sum_exp).max(1e-12f32);
                loss_sum += -(py.ln() as f64);
            }

            start += eval_batch;
        }

        (loss_sum / ds.count as f64, correct as f64 / ds.count as f64)
    }
}

struct EpochRecord {
    epoch: usize,
    train_loss: f64,
    test_loss: f64,
    test_acc: f64,
    train_s: f64,
    eval_s: f64,
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut data_dir = PathBuf::new();
    let mut json_out: Option<PathBuf> = None;
    let mut epochs: usize = 10;
    let mut batch_size: usize = 64;
    let mut lr: f32 = 0.05;
    let mut momentum: f32 = 0.9;
    let mut seed: u64 = 42;
    let mut threads: usize = 1;

    let mut i = 1;
    while i < args.len() {
        let arg = &args[i];
        let next_val = |idx: &mut usize, name: &str| -> String {
            *idx += 1;
            args.get(*idx)
                .unwrap_or_else(|| panic!("Missing value for {}", name))
                .clone()
        };
        match arg.as_str() {
            "--data-dir" => data_dir = PathBuf::from(next_val(&mut i, arg)),
            "--epochs" => epochs = next_val(&mut i, arg).parse().unwrap(),
            "--batch-size" => batch_size = next_val(&mut i, arg).parse().unwrap(),
            "--lr" => lr = next_val(&mut i, arg).parse().unwrap(),
            "--momentum" => momentum = next_val(&mut i, arg).parse().unwrap(),
            "--seed" => seed = next_val(&mut i, arg).parse().unwrap(),
            "--threads" => threads = next_val(&mut i, arg).parse::<usize>().unwrap().max(1),
            "--json-out" => json_out = Some(PathBuf::from(next_val(&mut i, arg))),
            other => panic!("Unknown argument: {}", other),
        }
        i += 1;
    }

    if data_dir.as_os_str().is_empty() {
        eprintln!("Usage: mnist_mlp --data-dir <path> [--epochs 10] [--batch-size 64] [--threads 1] [--json-out file.json]");
        std::process::exit(1);
    }

    let t_load0 = Instant::now();
    let train = load_mnist_split(
        &data_dir.join("train-images-idx3-ubyte"),
        &data_dir.join("train-labels-idx1-ubyte"),
    );
    let test = load_mnist_split(
        &data_dir.join("t10k-images-idx3-ubyte"),
        &data_dir.join("t10k-labels-idx1-ubyte"),
    );
    let load_time_s = t_load0.elapsed().as_secs_f64();

    let mut rng = SplitMix64::new(seed);
    let t_init0 = Instant::now();
    let mut mlp = MnistMLP::new(&mut rng, batch_size);
    let init_time_s = t_init0.elapsed().as_secs_f64();

    let runtime_str = if threads > 1 {
        "Rust 2021 (std::thread::scope)"
    } else {
        "Rust 2021 (single-thread)"
    };
    println!(
        "[Rust] {} | threads={} | epochs={} | batch_size={} | lr={} | momentum={}",
        runtime_str, threads, epochs, batch_size, lr, momentum
    );

    let mut indices = vec![0usize; train.count];
    let mut history = Vec::with_capacity(epochs);
    let mut total_train_s = 0.0f64;
    let mut total_eval_s = 0.0f64;

    for ep in 1..=epochs {
        let t_ep0 = Instant::now();
        rng.shuffle_indices(&mut indices);
        let mut loss_sum = 0.0f64;
        let mut start = 0;
        while start < train.count {
            let end = (start + batch_size).min(train.count);
            loss_sum += mlp.train_batch(&train, &indices[start..end], lr, momentum, threads);
            start = end;
        }
        let ep_train_s = t_ep0.elapsed().as_secs_f64();
        total_train_s += ep_train_s;

        let t_ev0 = Instant::now();
        let (test_loss, test_acc) = mlp.evaluate(&test, 256, threads);
        let ep_eval_s = t_ev0.elapsed().as_secs_f64();
        total_eval_s += ep_eval_s;

        let train_loss = loss_sum / train.count as f64;
        history.push(EpochRecord {
            epoch: ep,
            train_loss,
            test_loss,
            test_acc,
            train_s: ep_train_s,
            eval_s: ep_eval_s,
        });

        println!(
            "  Epoch {:2}/{} | train_loss={:.4} | test_loss={:.4} | test_acc={:.2}% | train={:.3}s | eval={:.3}s",
            ep,
            epochs,
            train_loss,
            test_loss,
            test_acc * 100.0,
            ep_train_s,
            ep_eval_s
        );
    }

    // Dedicated inference benchmark (average of 5 passes over 10k test images)
    let t_inf0 = Instant::now();
    let mut final_test_loss = 0.0f64;
    let mut final_test_acc = 0.0f64;
    for _ in 0..5 {
        let (l, a) = mlp.evaluate(&test, 256, threads);
        final_test_loss = l;
        final_test_acc = a;
    }
    let inference_10k_s = t_inf0.elapsed().as_secs_f64() / 5.0;
    let train_ips = (train.count * epochs) as f64 / total_train_s;
    let infer_ips = test.count as f64 / inference_10k_s;

    println!(
        "[Rust] Done | total_train={:.3}s ({:.0} img/s) | infer_10k={:.1}ms | final_acc={:.2}%",
        total_train_s,
        train_ips,
        inference_10k_s * 1000.0,
        final_test_acc * 100.0
    );

    if let Some(path) = json_out {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).expect("Cannot create output directory");
            }
        }
        let file = File::create(&path).expect("Cannot create JSON file");
        let mut w = BufWriter::new(file);
        writeln!(w, "{{").unwrap();
        writeln!(w, "  \"language\": \"Rust\",").unwrap();
        writeln!(w, "  \"runtime\": \"{}\",", runtime_str).unwrap();
        writeln!(w, "  \"threads\": {},", threads).unwrap();
        writeln!(w, "  \"epochs\": {},", epochs).unwrap();
        writeln!(w, "  \"batch_size\": {},", batch_size).unwrap();
        writeln!(w, "  \"lr\": {:.8},", lr).unwrap();
        writeln!(w, "  \"momentum\": {:.8},", momentum).unwrap();
        writeln!(w, "  \"seed\": {},", seed).unwrap();
        writeln!(w, "  \"load_time_s\": {:.8},", load_time_s).unwrap();
        writeln!(w, "  \"init_time_s\": {:.8},", init_time_s).unwrap();
        writeln!(w, "  \"total_train_time_s\": {:.8},", total_train_s).unwrap();
        writeln!(w, "  \"total_eval_time_s\": {:.8},", total_eval_s).unwrap();
        writeln!(w, "  \"avg_epoch_train_s\": {:.8},", total_train_s / epochs as f64).unwrap();
        writeln!(w, "  \"train_samples_per_sec\": {:.8},", train_ips).unwrap();
        writeln!(w, "  \"inference_10k_s\": {:.8},", inference_10k_s).unwrap();
        writeln!(w, "  \"inference_samples_per_sec\": {:.8},", infer_ips).unwrap();
        writeln!(
            w,
            "  \"final_train_loss\": {:.8},",
            history.last().unwrap().train_loss
        )
        .unwrap();
        writeln!(w, "  \"final_test_loss\": {:.8},", final_test_loss).unwrap();
        writeln!(w, "  \"final_test_accuracy\": {:.8},", final_test_acc).unwrap();
        writeln!(w, "  \"history\": [").unwrap();
        for (idx, h) in history.iter().enumerate() {
            let comma = if idx + 1 < history.len() { "," } else { "" };
            writeln!(
                w,
                "    {{\"epoch\": {}, \"train_loss\": {:.8}, \"test_loss\": {:.8}, \"test_accuracy\": {:.8}, \"train_time_s\": {:.8}, \"eval_time_s\": {:.8}}}{}",
                h.epoch, h.train_loss, h.test_loss, h.test_acc, h.train_s, h.eval_s, comma
            )
            .unwrap();
        }
        writeln!(w, "  ]").unwrap();
        writeln!(w, "}}").unwrap();
    }
}
