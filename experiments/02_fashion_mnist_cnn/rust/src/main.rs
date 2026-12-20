//! Fashion-MNIST Convolutional Neural Network (CNN) in pure Rust.
//!
//! Zero external dependencies, `#![forbid(unsafe_code)]`.
//! Architecture (NHWC, valid convolutions):
//!   Input (28x28x1) -> Conv1(1->8, 5x5) -> ReLU -> MaxPool(2x2) -> (12x12x8)
//!   -> Conv2(8->16, 3x3) -> ReLU -> MaxPool(2x2) -> (5x5x16 = 400)
//!   -> FC1(400->64) -> ReLU -> FC2(64->10) -> Softmax + Cross-Entropy

#![forbid(unsafe_code)]

use std::env;
use std::f64::consts::PI;
use std::fs::{self, File};
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::thread;
use std::time::Instant;

const IMG_H: usize = 28;
const IMG_W: usize = 28;
const C1_K: usize = 5;
const C1_H: usize = 24;
const C1_W: usize = 24;
const C1_OUT: usize = 8;
const P1_H: usize = 12;
const P1_W: usize = 12;

const C2_K: usize = 3;
const C2_H: usize = 10;
const C2_W: usize = 10;
const C2_OUT: usize = 16;
const P2_H: usize = 5;
const P2_W: usize = 5;

const FC1_IN: usize = P2_H * P2_W * C2_OUT; // 400
const FC1_OUT: usize = 64;
const NUM_CLASSES: usize = 10;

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
    r.read_exact(&mut buf).expect("EOF reading IDX header");
    u32::from_be_bytes(buf)
}

struct Dataset {
    count: usize,
    images: Vec<f32>,
    labels: Vec<u8>,
}

fn load_idx_split(img_path: &Path, lbl_path: &Path) -> Dataset {
    let mut fi = File::open(img_path).unwrap_or_else(|e| panic!("Cannot open {}: {}", img_path.display(), e));
    assert_eq!(read_be_u32(&mut fi), 2051);
    let count = read_be_u32(&mut fi) as usize;
    let rows = read_be_u32(&mut fi) as usize;
    let cols = read_be_u32(&mut fi) as usize;
    let total = count * rows * cols;
    let mut raw = vec![0u8; total];
    fi.read_exact(&mut raw).expect("Truncated images");
    let scale = 1.0f32 / 255.0f32;
    let images: Vec<f32> = raw.iter().map(|&px| px as f32 * scale).collect();

    let mut fl = File::open(lbl_path).unwrap_or_else(|e| panic!("Cannot open {}: {}", lbl_path.display(), e));
    assert_eq!(read_be_u32(&mut fl), 2049);
    let lcount = read_be_u32(&mut fl) as usize;
    assert_eq!(lcount, count);
    let mut labels = vec![0u8; lcount];
    fl.read_exact(&mut labels).expect("Truncated labels");

    Dataset { count, images, labels }
}

// Helper: execute chunk 0 on the calling thread and spawn only (threads - 1) helper threads.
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
    let a_used = &a[..m * k];
    let c_used = &mut c[..m * n];
    if threads <= 1 || m * k * n < 65_536 {
        matmul_add_bias_serial(a_used, b, bias, c_used, k, n);
        return;
    }
    let chunk_rows = (m + threads - 1) / threads;
    let (a0, a_rest) = a_used.split_at((chunk_rows * k).min(a_used.len()));
    let (c0, c_rest) = c_used.split_at_mut((chunk_rows * n).min(c_used.len()));
    thread::scope(|s| {
        for (a_ch, c_ch) in a_rest.chunks(chunk_rows * k).zip(c_rest.chunks_mut(chunk_rows * n)) {
            s.spawn(move || matmul_add_bias_serial(a_ch, b, bias, c_ch, k, n));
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
    let a_used = &a[..k * m];
    let b_used = &b[..k * n];
    let c_used = &mut c[..m * n];
    if threads <= 1 || m * k * n < 65_536 {
        matmul_at_b_serial(a_used, b_used, c_used, 0, m, k, n);
        return;
    }
    let chunk_rows = (m + threads - 1) / threads;
    let first_rows = chunk_rows.min(m);
    let (c0, c_rest) = c_used.split_at_mut(first_rows * n);
    thread::scope(|s| {
        for (idx, c_ch) in c_rest.chunks_mut(chunk_rows * n).enumerate() {
            let row_start = first_rows + idx * chunk_rows;
            s.spawn(move || matmul_at_b_serial(a_used, b_used, c_ch, row_start, m, k, n));
        }
        matmul_at_b_serial(a_used, b_used, c0, 0, m, k, n);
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
    let a_used = &a[..m * k];
    let c_used = &mut c[..m * n];
    if threads <= 1 || m * k * n < 65_536 {
        matmul_a_bt_serial(a_used, b, c_used, k, n);
        return;
    }
    let chunk_rows = (m + threads - 1) / threads;
    let (a0, a_rest) = a_used.split_at((chunk_rows * k).min(a_used.len()));
    let (c0, c_rest) = c_used.split_at_mut((chunk_rows * n).min(c_used.len()));
    thread::scope(|s| {
        for (a_ch, c_ch) in a_rest.chunks(chunk_rows * k).zip(c_rest.chunks_mut(chunk_rows * n)) {
            s.spawn(move || matmul_a_bt_serial(a_ch, b, c_ch, k, n));
        }
        matmul_a_bt_serial(a0, b, c0, k, n);
    });
}

fn im2col_nhwc_img(x_img: &[f32], col_img: &mut [f32], h: usize, w: usize, c: usize, k: usize) {
    let ho = h - k + 1;
    let wo = w - k + 1;
    let col_w = k * k * c;
    let row_copy = k * c;
    for y in 0..ho {
        for x in 0..wo {
            let dst = &mut col_img[(y * wo + x) * col_w..(y * wo + x + 1) * col_w];
            for ky in 0..k {
                let src_off = ((y + ky) * w + x) * c;
                dst[ky * row_copy..(ky + 1) * row_copy].copy_from_slice(&x_img[src_off..src_off + row_copy]);
            }
        }
    }
}

fn im2col_nhwc(x: &[f32], col: &mut [f32], b: usize, h: usize, w: usize, c: usize, k: usize, threads: usize) {
    let ho = h - k + 1;
    let wo = w - k + 1;
    let img_sz = h * w * c;
    let col_sz = ho * wo * k * k * c;
    let x_used = &x[..b * img_sz];
    let col_used = &mut col[..b * col_sz];
    if threads <= 1 || b < 8 {
        for (xi, ci) in x_used.chunks_exact(img_sz).zip(col_used.chunks_exact_mut(col_sz)) {
            im2col_nhwc_img(xi, ci, h, w, c, k);
        }
        return;
    }
    let chunk_b = (b + threads - 1) / threads;
    let (x0, xr) = x_used.split_at((chunk_b * img_sz).min(x_used.len()));
    let (c0, cr) = col_used.split_at_mut((chunk_b * col_sz).min(col_used.len()));
    thread::scope(|s| {
        for (xc, cc) in xr.chunks(chunk_b * img_sz).zip(cr.chunks_mut(chunk_b * col_sz)) {
            s.spawn(move || {
                for (xi, ci) in xc.chunks_exact(img_sz).zip(cc.chunks_exact_mut(col_sz)) {
                    im2col_nhwc_img(xi, ci, h, w, c, k);
                }
            });
        }
        for (xi, ci) in x0.chunks_exact(img_sz).zip(c0.chunks_exact_mut(col_sz)) {
            im2col_nhwc_img(xi, ci, h, w, c, k);
        }
    });
}

fn col2im_nhwc_img(dcol_img: &[f32], dx_img: &mut [f32], h: usize, w: usize, c: usize, k: usize) {
    dx_img.fill(0.0);
    let ho = h - k + 1;
    let wo = w - k + 1;
    let col_w = k * k * c;
    let row_len = k * c;
    for y in 0..ho {
        for x in 0..wo {
            let src = &dcol_img[(y * wo + x) * col_w..(y * wo + x + 1) * col_w];
            for ky in 0..k {
                let dst_off = ((y + ky) * w + x) * c;
                let dst_slice = &mut dx_img[dst_off..dst_off + row_len];
                let src_slice = &src[ky * row_len..(ky + 1) * row_len];
                for (d, &s) in dst_slice.iter_mut().zip(src_slice.iter()) {
                    *d += s;
                }
            }
        }
    }
}

fn col2im_nhwc(dcol: &[f32], dx: &mut [f32], b: usize, h: usize, w: usize, c: usize, k: usize, threads: usize) {
    let ho = h - k + 1;
    let wo = w - k + 1;
    let img_sz = h * w * c;
    let col_sz = ho * wo * k * k * c;
    let dc_used = &dcol[..b * col_sz];
    let dx_used = &mut dx[..b * img_sz];
    if threads <= 1 || b < 8 {
        for (dc, dxi) in dc_used.chunks_exact(col_sz).zip(dx_used.chunks_exact_mut(img_sz)) {
            col2im_nhwc_img(dc, dxi, h, w, c, k);
        }
        return;
    }
    let chunk_b = (b + threads - 1) / threads;
    let (dc0, dcr) = dc_used.split_at((chunk_b * col_sz).min(dc_used.len()));
    let (dx0, dxr) = dx_used.split_at_mut((chunk_b * img_sz).min(dx_used.len()));
    thread::scope(|s| {
        for (dcc, dxc) in dcr.chunks(chunk_b * col_sz).zip(dxr.chunks_mut(chunk_b * img_sz)) {
            s.spawn(move || {
                for (dc, dxi) in dcc.chunks_exact(col_sz).zip(dxc.chunks_exact_mut(img_sz)) {
                    col2im_nhwc_img(dc, dxi, h, w, c, k);
                }
            });
        }
        for (dc, dxi) in dc0.chunks_exact(col_sz).zip(dx0.chunks_exact_mut(img_sz)) {
            col2im_nhwc_img(dc, dxi, h, w, c, k);
        }
    });
}

fn maxpool2x2_forward_img(x_img: &[f32], y_img: &mut [f32], idx_img: &mut [u8], h: usize, w: usize, c: usize) {
    let ho = h / 2;
    let wo = w / 2;
    for y in 0..ho {
        for x in 0..wo {
            let base = (2 * y * w + 2 * x) * c;
            let p0 = &x_img[base..base + c];
            let p1 = &x_img[base + c..base + 2 * c];
            let p2 = &x_img[base + w * c..base + w * c + c];
            let p3 = &x_img[base + (w + 1) * c..base + (w + 1) * c + c];
            let out_off = (y * wo + x) * c;
            let yo = &mut y_img[out_off..out_off + c];
            let io = &mut idx_img[out_off..out_off + c];
            for ch in 0..c {
                let mut mv = p0[ch];
                let mut mi = 0u8;
                if p1[ch] > mv { mv = p1[ch]; mi = 1; }
                if p2[ch] > mv { mv = p2[ch]; mi = 2; }
                if p3[ch] > mv { mv = p3[ch]; mi = 3; }
                yo[ch] = mv;
                io[ch] = mi;
            }
        }
    }
}

fn maxpool2x2_forward(x: &[f32], y: &mut [f32], idx: &mut [u8], b: usize, h: usize, w: usize, c: usize, threads: usize) {
    let in_sz = h * w * c;
    let out_sz = (h / 2) * (w / 2) * c;
    let x_u = &x[..b * in_sz];
    let y_u = &mut y[..b * out_sz];
    let i_u = &mut idx[..b * out_sz];
    if threads <= 1 || b < 8 {
        for ((xi, yi), ii) in x_u.chunks_exact(in_sz).zip(y_u.chunks_exact_mut(out_sz)).zip(i_u.chunks_exact_mut(out_sz)) {
            maxpool2x2_forward_img(xi, yi, ii, h, w, c);
        }
        return;
    }
    let chunk_b = (b + threads - 1) / threads;
    let (x0, xr) = x_u.split_at((chunk_b * in_sz).min(x_u.len()));
    let (y0, yr) = y_u.split_at_mut((chunk_b * out_sz).min(y_u.len()));
    let (i0, ir) = i_u.split_at_mut((chunk_b * out_sz).min(i_u.len()));
    thread::scope(|s| {
        for ((xc, yc), ic) in xr.chunks(chunk_b * in_sz).zip(yr.chunks_mut(chunk_b * out_sz)).zip(ir.chunks_mut(chunk_b * out_sz)) {
            s.spawn(move || {
                for ((xi, yi), ii) in xc.chunks_exact(in_sz).zip(yc.chunks_exact_mut(out_sz)).zip(ic.chunks_exact_mut(out_sz)) {
                    maxpool2x2_forward_img(xi, yi, ii, h, w, c);
                }
            });
        }
        for ((xi, yi), ii) in x0.chunks_exact(in_sz).zip(y0.chunks_exact_mut(out_sz)).zip(i0.chunks_exact_mut(out_sz)) {
            maxpool2x2_forward_img(xi, yi, ii, h, w, c);
        }
    });
}

fn maxpool2x2_backward_img(dy_img: &[f32], idx_img: &[u8], dx_img: &mut [f32], h: usize, w: usize, c: usize) {
    dx_img.fill(0.0);
    let ho = h / 2;
    let wo = w / 2;
    for y in 0..ho {
        for x in 0..wo {
            let base = (2 * y * w + 2 * x) * c;
            let out_off = (y * wo + x) * c;
            let dy = &dy_img[out_off..out_off + c];
            let io = &idx_img[out_off..out_off + c];
            for ch in 0..c {
                let target = match io[ch] {
                    0 => base + ch,
                    1 => base + c + ch,
                    2 => base + w * c + ch,
                    _ => base + (w + 1) * c + ch,
                };
                dx_img[target] = dy[ch];
            }
        }
    }
}

fn maxpool2x2_backward(dy: &[f32], idx: &[u8], dx: &mut [f32], b: usize, h: usize, w: usize, c: usize, threads: usize) {
    let in_sz = h * w * c;
    let out_sz = (h / 2) * (w / 2) * c;
    let dy_u = &dy[..b * out_sz];
    let i_u = &idx[..b * out_sz];
    let dx_u = &mut dx[..b * in_sz];
    if threads <= 1 || b < 8 {
        for ((dyi, ii), dxi) in dy_u.chunks_exact(out_sz).zip(i_u.chunks_exact(out_sz)).zip(dx_u.chunks_exact_mut(in_sz)) {
            maxpool2x2_backward_img(dyi, ii, dxi, h, w, c);
        }
        return;
    }
    let chunk_b = (b + threads - 1) / threads;
    let (dy0, dyr) = dy_u.split_at((chunk_b * out_sz).min(dy_u.len()));
    let (i0, ir) = i_u.split_at((chunk_b * out_sz).min(i_u.len()));
    let (dx0, dxr) = dx_u.split_at_mut((chunk_b * in_sz).min(dx_u.len()));
    thread::scope(|s| {
        for ((dyc, ic), dxc) in dyr.chunks(chunk_b * out_sz).zip(ir.chunks(chunk_b * out_sz)).zip(dxr.chunks_mut(chunk_b * in_sz)) {
            s.spawn(move || {
                for ((dyi, ii), dxi) in dyc.chunks_exact(out_sz).zip(ic.chunks_exact(out_sz)).zip(dxc.chunks_exact_mut(in_sz)) {
                    maxpool2x2_backward_img(dyi, ii, dxi, h, w, c);
                }
            });
        }
        for ((dyi, ii), dxi) in dy0.chunks_exact(out_sz).zip(i0.chunks_exact(out_sz)).zip(dx0.chunks_exact_mut(in_sz)) {
            maxpool2x2_backward_img(dyi, ii, dxi, h, w, c);
        }
    });
}

#[inline]
fn sgd_momentum(param: &mut [f32], vel: &mut [f32], grad: &[f32], lr: f32, momentum: f32) {
    for ((p, v), &g) in param.iter_mut().zip(vel.iter_mut()).zip(grad.iter()) {
        let vi = momentum * *v + g;
        *v = vi;
        *p -= lr * vi;
    }
}

struct FashionCNN {
    w1: Vec<f32>, b1: Vec<f32>,
    w2: Vec<f32>, b2: Vec<f32>,
    w3: Vec<f32>, b3: Vec<f32>,
    w4: Vec<f32>, b4: Vec<f32>,
    vw1: Vec<f32>, vb1: Vec<f32>,
    vw2: Vec<f32>, vb2: Vec<f32>,
    vw3: Vec<f32>, vb3: Vec<f32>,
    vw4: Vec<f32>, vb4: Vec<f32>,
    dw1: Vec<f32>, db1: Vec<f32>,
    dw2: Vec<f32>, db2: Vec<f32>,
    dw3: Vec<f32>, db3: Vec<f32>,
    dw4: Vec<f32>, db4: Vec<f32>,

    xb: Vec<f32>, col1: Vec<f32>, z1: Vec<f32>, a1: Vec<f32>, p1: Vec<f32>, idx1: Vec<u8>,
    col2: Vec<f32>, z2: Vec<f32>, a2: Vec<f32>, p2: Vec<f32>, idx2: Vec<u8>,
    z3: Vec<f32>, a3: Vec<f32>, z4: Vec<f32>, probs: Vec<f32>,
    dz4: Vec<f32>, da3: Vec<f32>, dz3: Vec<f32>, dp2: Vec<f32>, da2: Vec<f32>, dz2: Vec<f32>,
    dcol2: Vec<f32>, dp1: Vec<f32>, da1: Vec<f32>, dz1: Vec<f32>,
}

impl FashionCNN {
    fn new(rng: &mut SplitMix64, max_b: usize) -> Self {
        let mut w1 = vec![0.0f32; 25 * C1_OUT];
        let mut w2 = vec![0.0f32; 72 * C2_OUT];
        let mut w3 = vec![0.0f32; FC1_IN * FC1_OUT];
        let mut w4 = vec![0.0f32; FC1_OUT * NUM_CLASSES];
        rng.fill_normal_f32(&mut w1, (2.0 / 25.0f64).sqrt());
        rng.fill_normal_f32(&mut w2, (2.0 / 72.0f64).sqrt());
        rng.fill_normal_f32(&mut w3, (2.0 / FC1_IN as f64).sqrt());
        rng.fill_normal_f32(&mut w4, (1.0 / FC1_OUT as f64).sqrt());

        let z1_len = max_b * C1_H * C1_W * C1_OUT;
        let p1_len = max_b * P1_H * P1_W * C1_OUT;
        let z2_len = max_b * C2_H * C2_W * C2_OUT;
        let p2_len = max_b * FC1_IN;
        let z3_len = max_b * FC1_OUT;
        let z4_len = max_b * NUM_CLASSES;

        Self {
            w1, b1: vec![0.0; C1_OUT],
            w2, b2: vec![0.0; C2_OUT],
            w3, b3: vec![0.0; FC1_OUT],
            w4, b4: vec![0.0; NUM_CLASSES],
            vw1: vec![0.0; 25 * C1_OUT], vb1: vec![0.0; C1_OUT],
            vw2: vec![0.0; 72 * C2_OUT], vb2: vec![0.0; C2_OUT],
            vw3: vec![0.0; FC1_IN * FC1_OUT], vb3: vec![0.0; FC1_OUT],
            vw4: vec![0.0; FC1_OUT * NUM_CLASSES], vb4: vec![0.0; NUM_CLASSES],
            dw1: vec![0.0; 25 * C1_OUT], db1: vec![0.0; C1_OUT],
            dw2: vec![0.0; 72 * C2_OUT], db2: vec![0.0; C2_OUT],
            dw3: vec![0.0; FC1_IN * FC1_OUT], db3: vec![0.0; FC1_OUT],
            dw4: vec![0.0; FC1_OUT * NUM_CLASSES], db4: vec![0.0; NUM_CLASSES],

            xb: vec![0.0; max_b * 784],
            col1: vec![0.0; max_b * C1_H * C1_W * 25],
            z1: vec![0.0; z1_len], a1: vec![0.0; z1_len],
            p1: vec![0.0; p1_len], idx1: vec![0; p1_len],
            col2: vec![0.0; max_b * C2_H * C2_W * 72],
            z2: vec![0.0; z2_len], a2: vec![0.0; z2_len],
            p2: vec![0.0; p2_len], idx2: vec![0; p2_len],
            z3: vec![0.0; z3_len], a3: vec![0.0; z3_len],
            z4: vec![0.0; z4_len], probs: vec![0.0; z4_len],
            dz4: vec![0.0; z4_len], da3: vec![0.0; z3_len], dz3: vec![0.0; z3_len],
            dp2: vec![0.0; p2_len], da2: vec![0.0; z2_len], dz2: vec![0.0; z2_len],
            dcol2: vec![0.0; max_b * C2_H * C2_W * 72],
            dp1: vec![0.0; p1_len], da1: vec![0.0; z1_len], dz1: vec![0.0; z1_len],
        }
    }

    fn train_batch(&mut self, tr: &Dataset, bidx: &[usize], lr: f32, momentum: f32, threads: usize) -> f64 {
        let b = bidx.len();
        for (i, &idx) in bidx.iter().enumerate() {
            self.xb[i * 784..(i + 1) * 784].copy_from_slice(&tr.images[idx * 784..(idx + 1) * 784]);
        }

        let m1 = b * C1_H * C1_W;
        let n1 = m1 * C1_OUT;
        let m2 = b * C2_H * C2_W;
        let n2 = m2 * C2_OUT;
        let n3 = b * FC1_OUT;

        // Forward Conv1 -> ReLU -> MaxPool1
        im2col_nhwc(&self.xb, &mut self.col1, b, IMG_H, IMG_W, 1, C1_K, threads);
        matmul_add_bias(&self.col1, &self.w1, &self.b1, &mut self.z1, m1, 25, C1_OUT, threads);
        for (a, &z) in self.a1[..n1].iter_mut().zip(self.z1[..n1].iter()) {
            *a = if z > 0.0 { z } else { 0.0 };
        }
        maxpool2x2_forward(&self.a1, &mut self.p1, &mut self.idx1, b, C1_H, C1_W, C1_OUT, threads);

        // Forward Conv2 -> ReLU -> MaxPool2
        im2col_nhwc(&self.p1, &mut self.col2, b, P1_H, P1_W, C1_OUT, C2_K, threads);
        matmul_add_bias(&self.col2, &self.w2, &self.b2, &mut self.z2, m2, 72, C2_OUT, threads);
        for (a, &z) in self.a2[..n2].iter_mut().zip(self.z2[..n2].iter()) {
            *a = if z > 0.0 { z } else { 0.0 };
        }
        maxpool2x2_forward(&self.a2, &mut self.p2, &mut self.idx2, b, C2_H, C2_W, C2_OUT, threads);

        // Forward FC1 -> ReLU -> FC2 -> Softmax
        matmul_add_bias(&self.p2, &self.w3, &self.b3, &mut self.z3, b, FC1_IN, FC1_OUT, threads);
        for (a, &z) in self.a3[..n3].iter_mut().zip(self.z3[..n3].iter()) {
            *a = if z > 0.0 { z } else { 0.0 };
        }
        matmul_add_bias(&self.a3, &self.w4, &self.b4, &mut self.z4, b, FC1_OUT, NUM_CLASSES, threads);

        let mut loss_sum = 0.0f64;
        let inv_b = 1.0f32 / b as f32;
        for (i, &idx) in bidx.iter().enumerate() {
            let zr = &self.z4[i * NUM_CLASSES..(i + 1) * NUM_CLASSES];
            let pr = &mut self.probs[i * NUM_CLASSES..(i + 1) * NUM_CLASSES];
            let dz = &mut self.dz4[i * NUM_CLASSES..(i + 1) * NUM_CLASSES];
            let mut mx = zr[0];
            for &v in &zr[1..] { if v > mx { mx = v; } }
            let mut se = 0.0f32;
            for (p, &z) in pr.iter_mut().zip(zr.iter()) {
                let e = (z - mx).exp();
                *p = e;
                se += e;
            }
            let inv_s = 1.0f32 / se;
            for p in pr.iter_mut() { *p *= inv_s; }
            let y = tr.labels[idx] as usize;
            loss_sum += -(pr[y].max(1e-12f32).ln() as f64);
            dz.copy_from_slice(pr);
            dz[y] -= 1.0;
            for d in dz.iter_mut() { *d *= inv_b; }
        }

        // Backward FC2
        matmul_at_b(&self.a3, &self.dz4, &mut self.dw4, FC1_OUT, b, NUM_CLASSES, threads);
        self.db4.fill(0.0);
        for row in self.dz4[..b * NUM_CLASSES].chunks_exact(NUM_CLASSES) {
            for (db, &d) in self.db4.iter_mut().zip(row.iter()) { *db += d; }
        }

        // Backward FC1
        matmul_a_bt(&self.dz4, &self.w4, &mut self.da3, b, NUM_CLASSES, FC1_OUT, threads);
        for ((dz, &da), &z) in self.dz3[..n3].iter_mut().zip(self.da3[..n3].iter()).zip(self.z3[..n3].iter()) {
            *dz = if z > 0.0 { da } else { 0.0 };
        }
        matmul_at_b(&self.p2, &self.dz3, &mut self.dw3, FC1_IN, b, FC1_OUT, threads);
        self.db3.fill(0.0);
        for row in self.dz3[..n3].chunks_exact(FC1_OUT) {
            for (db, &d) in self.db3.iter_mut().zip(row.iter()) { *db += d; }
        }

        // Backward MaxPool2 + ReLU2 + Conv2
        matmul_a_bt(&self.dz3, &self.w3, &mut self.dp2, b, FC1_OUT, FC1_IN, threads);
        maxpool2x2_backward(&self.dp2, &self.idx2, &mut self.da2, b, C2_H, C2_W, C2_OUT, threads);
        for ((dz, &da), &z) in self.dz2[..n2].iter_mut().zip(self.da2[..n2].iter()).zip(self.z2[..n2].iter()) {
            *dz = if z > 0.0 { da } else { 0.0 };
        }
        matmul_at_b(&self.col2, &self.dz2, &mut self.dw2, 72, m2, C2_OUT, threads);
        self.db2.fill(0.0);
        for row in self.dz2[..n2].chunks_exact(C2_OUT) {
            for (db, &d) in self.db2.iter_mut().zip(row.iter()) { *db += d; }
        }
        matmul_a_bt(&self.dz2, &self.w2, &mut self.dcol2, m2, C2_OUT, 72, threads);
        col2im_nhwc(&self.dcol2, &mut self.dp1, b, P1_H, P1_W, C1_OUT, C2_K, threads);

        // Backward MaxPool1 + ReLU1 + Conv1
        maxpool2x2_backward(&self.dp1, &self.idx1, &mut self.da1, b, C1_H, C1_W, C1_OUT, threads);
        for ((dz, &da), &z) in self.dz1[..n1].iter_mut().zip(self.da1[..n1].iter()).zip(self.z1[..n1].iter()) {
            *dz = if z > 0.0 { da } else { 0.0 };
        }
        matmul_at_b(&self.col1, &self.dz1, &mut self.dw1, 25, m1, C1_OUT, threads);
        self.db1.fill(0.0);
        for row in self.dz1[..n1].chunks_exact(C1_OUT) {
            for (db, &d) in self.db1.iter_mut().zip(row.iter()) { *db += d; }
        }

        // SGD Momentum update
        sgd_momentum(&mut self.w4, &mut self.vw4, &self.dw4, lr, momentum);
        sgd_momentum(&mut self.b4, &mut self.vb4, &self.db4, lr, momentum);
        sgd_momentum(&mut self.w3, &mut self.vw3, &self.dw3, lr, momentum);
        sgd_momentum(&mut self.b3, &mut self.vb3, &self.db3, lr, momentum);
        sgd_momentum(&mut self.w2, &mut self.vw2, &self.dw2, lr, momentum);
        sgd_momentum(&mut self.b2, &mut self.vb2, &self.db2, lr, momentum);
        sgd_momentum(&mut self.w1, &mut self.vw1, &self.dw1, lr, momentum);
        sgd_momentum(&mut self.b1, &mut self.vb1, &self.db1, lr, momentum);

        loss_sum
    }

    fn evaluate(&self, ds: &Dataset, eval_b: usize, threads: usize) -> (f64, f64) {
        let mut col1 = vec![0.0f32; eval_b * C1_H * C1_W * 25];
        let mut z1 = vec![0.0f32; eval_b * C1_H * C1_W * C1_OUT];
        let mut p1 = vec![0.0f32; eval_b * P1_H * P1_W * C1_OUT];
        let mut i1 = vec![0u8; p1.len()];
        let mut col2 = vec![0.0f32; eval_b * C2_H * C2_W * 72];
        let mut z2 = vec![0.0f32; eval_b * C2_H * C2_W * C2_OUT];
        let mut p2 = vec![0.0f32; eval_b * FC1_IN];
        let mut i2 = vec![0u8; p2.len()];
        let mut z3 = vec![0.0f32; eval_b * FC1_OUT];
        let mut z4 = vec![0.0f32; eval_b * NUM_CLASSES];

        let mut loss_sum = 0.0f64;
        let mut correct = 0usize;
        let mut start = 0;
        while start < ds.count {
            let b = eval_b.min(ds.count - start);
            let xp = &ds.images[start * 784..(start + b) * 784];

            let m1 = b * C1_H * C1_W;
            im2col_nhwc(xp, &mut col1, b, IMG_H, IMG_W, 1, C1_K, threads);
            matmul_add_bias(&col1, &self.w1, &self.b1, &mut z1, m1, 25, C1_OUT, threads);
            for v in &mut z1[..m1 * C1_OUT] { if *v < 0.0 { *v = 0.0; } }
            maxpool2x2_forward(&z1, &mut p1, &mut i1, b, C1_H, C1_W, C1_OUT, threads);

            let m2 = b * C2_H * C2_W;
            im2col_nhwc(&p1, &mut col2, b, P1_H, P1_W, C1_OUT, C2_K, threads);
            matmul_add_bias(&col2, &self.w2, &self.b2, &mut z2, m2, 72, C2_OUT, threads);
            for v in &mut z2[..m2 * C2_OUT] { if *v < 0.0 { *v = 0.0; } }
            maxpool2x2_forward(&z2, &mut p2, &mut i2, b, C2_H, C2_W, C2_OUT, threads);

            matmul_add_bias(&p2, &self.w3, &self.b3, &mut z3, b, FC1_IN, FC1_OUT, threads);
            for v in &mut z3[..b * FC1_OUT] { if *v < 0.0 { *v = 0.0; } }
            matmul_add_bias(&z3, &self.w4, &self.b4, &mut z4, b, FC1_OUT, NUM_CLASSES, threads);

            for i in 0..b {
                let zr = &z4[i * NUM_CLASSES..(i + 1) * NUM_CLASSES];
                let mut mx = zr[0];
                let mut pred = 0usize;
                for (j, &v) in zr.iter().enumerate().skip(1) { if v > mx { mx = v; pred = j; } }
                let mut probs = [0.0f32; NUM_CLASSES];
                let mut se = 0.0f32;
                for (p, &z) in probs.iter_mut().zip(zr.iter()) {
                    let e = (z - mx).exp();
                    *p = e;
                    se += e;
                }
                let y = ds.labels[start + i] as usize;
                if pred == y { correct += 1; }
                loss_sum += -((probs[y] / se).max(1e-12f32).ln() as f64);
            }
            start += eval_b;
        }
        (loss_sum / ds.count as f64, correct as f64 / ds.count as f64)
    }
}

struct EpochRecord { epoch: usize, train_loss: f64, test_loss: f64, test_acc: f64, train_s: f64, eval_s: f64 }

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut data_dir = PathBuf::new();
    let mut json_out: Option<PathBuf> = None;
    let mut epochs: usize = 3;
    let mut batch_size: usize = 32;
    let mut train_samples: usize = 20000;
    let mut lr: f32 = 0.02;
    let mut momentum: f32 = 0.9;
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
            "--train-samples" => train_samples = nv(&mut i).parse().unwrap(),
            "--lr" => lr = nv(&mut i).parse().unwrap(),
            "--momentum" => momentum = nv(&mut i).parse().unwrap(),
            "--seed" => seed = nv(&mut i).parse().unwrap(),
            "--threads" => threads = nv(&mut i).parse::<usize>().unwrap().max(1),
            "--json-out" => json_out = Some(PathBuf::from(nv(&mut i))),
            other => panic!("Unknown arg: {}", other),
        }
        i += 1;
    }

    let t_load0 = Instant::now();
    let mut train = load_idx_split(&data_dir.join("train-images-idx3-ubyte"), &data_dir.join("train-labels-idx1-ubyte"));
    let test = load_idx_split(&data_dir.join("t10k-images-idx3-ubyte"), &data_dir.join("t10k-labels-idx1-ubyte"));
    let load_time_s = t_load0.elapsed().as_secs_f64();
    if train_samples > 0 && train_samples < train.count { train.count = train_samples; }

    let mut rng = SplitMix64::new(seed);
    let t_init0 = Instant::now();
    let mut cnn = FashionCNN::new(&mut rng, batch_size);
    let init_time_s = t_init0.elapsed().as_secs_f64();

    let runtime_str = if threads > 1 { "Rust 2021 (std::thread::scope)" } else { "Rust 2021 (single-thread)" };
    println!(
        "[Rust] CNN | {} | threads={} | epochs={} | batch_size={} | lr={} | momentum={}",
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
            loss_sum += cnn.train_batch(&train, &indices[start..end], lr, momentum, threads);
            start = end;
        }
        let ep_train_s = t_ep0.elapsed().as_secs_f64();
        total_train_s += ep_train_s;

        let t_ev0 = Instant::now();
        let (test_loss, test_acc) = cnn.evaluate(&test, 32, threads);
        let ep_eval_s = t_ev0.elapsed().as_secs_f64();
        total_eval_s += ep_eval_s;

        let train_loss = loss_sum / train.count as f64;
        history.push(EpochRecord { epoch: ep, train_loss, test_loss, test_acc, train_s: ep_train_s, eval_s: ep_eval_s });
        println!(
            "  Epoch {:2}/{} | train_loss={:.4} | test_loss={:.4} | test_acc={:.2}% | train={:.3}s | eval={:.3}s",
            ep, epochs, train_loss, test_loss, test_acc * 100.0, ep_train_s, ep_eval_s
        );
    }

    let t_inf0 = Instant::now();
    let mut final_test_loss = 0.0f64;
    let mut final_test_acc = 0.0f64;
    for _ in 0..3 {
        let (l, a) = cnn.evaluate(&test, 32, threads);
        final_test_loss = l;
        final_test_acc = a;
    }
    let inference_10k_s = t_inf0.elapsed().as_secs_f64() / 3.0;
    let train_ips = (train.count * epochs) as f64 / total_train_s;
    let infer_ips = test.count as f64 / inference_10k_s;

    println!(
        "[Rust] Done | total_train={:.3}s ({:.0} img/s) | infer_10k={:.1}ms | final_acc={:.2}%",
        total_train_s, train_ips, inference_10k_s * 1000.0, final_test_acc * 100.0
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
        writeln!(w, "  \"final_train_loss\": {:.8},", history.last().unwrap().train_loss).unwrap();
        writeln!(w, "  \"final_test_loss\": {:.8},", final_test_loss).unwrap();
        writeln!(w, "  \"final_test_accuracy\": {:.8},", final_test_acc).unwrap();
        writeln!(w, "  \"history\": [").unwrap();
        for (idx, h) in history.iter().enumerate() {
            let comma = if idx + 1 < history.len() { "," } else { "" };
            writeln!(
                w,
                "    {{\"epoch\": {}, \"train_loss\": {:.8}, \"test_loss\": {:.8}, \"test_accuracy\": {:.8}, \"train_time_s\": {:.8}, \"eval_time_s\": {:.8}}}{}",
                h.epoch, h.train_loss, h.test_loss, h.test_acc, h.train_s, h.eval_s, comma
            ).unwrap();
        }
        writeln!(w, "  ]").unwrap();
        writeln!(w, "}}").unwrap();
    }
}
