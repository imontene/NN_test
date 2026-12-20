// Fashion-MNIST Convolutional Neural Network (CNN) in C++17 (NHWC, zero external deps).
//
// Architecture:
//   Input (28x28x1)
//   -> Conv1 (1->8, 5x5, valid) -> (24x24x8) -> ReLU -> MaxPool(2x2) -> (12x12x8)
//   -> Conv2 (8->16, 3x3, valid) -> (10x10x16) -> ReLU -> MaxPool(2x2) -> (5x5x16 = 400)
//   -> FC1 (400->64) -> ReLU -> FC2 (64->10) -> Softmax + Cross-Entropy
//
// Total trainable parameters: 27,690.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

constexpr int IMG_H = 28;
constexpr int IMG_W = 28;
constexpr int C1_K = 5;
constexpr int C1_H = 24;
constexpr int C1_W = 24;
constexpr int C1_OUT = 8;
constexpr int P1_H = 12;
constexpr int P1_W = 12;

constexpr int C2_K = 3;
constexpr int C2_H = 10;
constexpr int C2_W = 10;
constexpr int C2_OUT = 16;
constexpr int P2_H = 5;
constexpr int P2_W = 5;

constexpr int FC1_IN = P2_H * P2_W * C2_OUT; // 400
constexpr int FC1_OUT = 64;
constexpr int NUM_CLASSES = 10;
constexpr double PI = 3.14159265358979323846;

struct SplitMix64 {
    uint64_t state;
    explicit SplitMix64(uint64_t seed) : state(seed) {}

    uint64_t next_u64() {
        state += 0x9E3779B97F4A7C15ULL;
        uint64_t z = state;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

    double next_f64_open01() {
        return static_cast<double>((next_u64() >> 11) + 1ULL) * (1.0 / 9007199254740992.0);
    }

    void fill_normal_f32(std::vector<float>& out, double std_dev) {
        const size_t n = out.size();
        const double two_pi = 2.0 * PI;
        for (size_t i = 0; i < n; i += 2) {
            const double u1 = next_f64_open01();
            const double u2 = next_f64_open01();
            const double r = std::sqrt(-2.0 * std::log(u1)) * std_dev;
            const double theta = two_pi * u2;
            out[i] = static_cast<float>(r * std::cos(theta));
            if (i + 1 < n) out[i + 1] = static_cast<float>(r * std::sin(theta));
        }
    }

    void shuffle_indices(std::vector<int>& indices) {
        std::iota(indices.begin(), indices.end(), 0);
        for (size_t i = indices.size() - 1; i > 0; --i) {
            const size_t j = static_cast<size_t>(next_u64() % (i + 1));
            std::swap(indices[i], indices[j]);
        }
    }
};

uint32_t read_be_u32(std::ifstream& in) {
    uint8_t buf[4];
    in.read(reinterpret_cast<char*>(buf), 4);
    if (!in) throw std::runtime_error("Unexpected EOF in IDX header");
    return (static_cast<uint32_t>(buf[0]) << 24) |
           (static_cast<uint32_t>(buf[1]) << 16) |
           (static_cast<uint32_t>(buf[2]) << 8) |
           static_cast<uint32_t>(buf[3]);
}

struct Dataset {
    int count = 0;
    std::vector<float> images; // count * 784
    std::vector<uint8_t> labels;
};

Dataset load_idx_split(const std::string& img_path, const std::string& lbl_path) {
    Dataset ds;
    {
        std::ifstream f(img_path, std::ios::binary);
        if (!f) throw std::runtime_error("Cannot open " + img_path);
        if (read_be_u32(f) != 2051) throw std::runtime_error("Bad image magic");
        const uint32_t count = read_be_u32(f);
        const uint32_t rows = read_be_u32(f);
        const uint32_t cols = read_be_u32(f);
        const size_t total = static_cast<size_t>(count) * rows * cols;
        std::vector<uint8_t> raw(total);
        f.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(total));
        ds.count = static_cast<int>(count);
        ds.images.resize(total);
        const float scale = 1.0f / 255.0f;
        for (size_t i = 0; i < total; ++i) ds.images[i] = static_cast<float>(raw[i]) * scale;
    }
    {
        std::ifstream f(lbl_path, std::ios::binary);
        if (!f) throw std::runtime_error("Cannot open " + lbl_path);
        if (read_be_u32(f) != 2049) throw std::runtime_error("Bad label magic");
        const uint32_t count = read_be_u32(f);
        ds.labels.resize(count);
        f.read(reinterpret_cast<char*>(ds.labels.data()), static_cast<std::streamsize>(count));
    }
    return ds;
}

// SIMD-friendly dense matrix kernels (identical pattern to Experiment 01)
static inline void axpy_row(float* __restrict dst, const float* __restrict src, float alpha, int n) {
#ifdef _OPENMP
#pragma omp simd
#endif
    for (int j = 0; j < n; ++j) {
        dst[j] += alpha * src[j];
    }
}

static inline float dot_row(const float* __restrict a, const float* __restrict b, int k) {
    float acc = 0.0f;
    for (int p = 0; p < k; ++p) acc += a[p] * b[p];
    return acc;
}

void matmul_add_bias(
    const float* __restrict A, const float* __restrict B, const float* __restrict bias,
    float* __restrict C, int M, int K, int N, int threads
) {
    auto run_row = [&](int i) {
        float* __restrict cr = C + static_cast<size_t>(i) * N;
        std::memcpy(cr, bias, static_cast<size_t>(N) * sizeof(float));
        const float* __restrict ar = A + static_cast<size_t>(i) * K;
        for (int k = 0; k < K; ++k) {
            axpy_row(cr, B + static_cast<size_t>(k) * N, ar[k], N);
        }
    };
#ifdef _OPENMP
    if (threads > 1 && static_cast<long long>(M) * K * N >= 65536LL) {
#pragma omp parallel for schedule(static)
        for (int i = 0; i < M; ++i) run_row(i);
        return;
    }
#else
    (void)threads;
#endif
    for (int i = 0; i < M; ++i) run_row(i);
}

void matmul_at_b(
    const float* __restrict A, const float* __restrict B, float* __restrict C,
    int M, int K, int N, int threads
) {
    auto run_row = [&](int i) {
        float* __restrict cr = C + static_cast<size_t>(i) * N;
        std::memset(cr, 0, static_cast<size_t>(N) * sizeof(float));
        for (int k = 0; k < K; ++k) {
            axpy_row(cr, B + static_cast<size_t>(k) * N, A[static_cast<size_t>(k) * M + i], N);
        }
    };
#ifdef _OPENMP
    if (threads > 1 && static_cast<long long>(M) * K * N >= 65536LL) {
#pragma omp parallel for schedule(static)
        for (int i = 0; i < M; ++i) run_row(i);
        return;
    }
#else
    (void)threads;
#endif
    for (int i = 0; i < M; ++i) run_row(i);
}

void matmul_a_bt(
    const float* __restrict A, const float* __restrict B, float* __restrict C,
    int M, int K, int N, int threads
) {
    auto run_row = [&](int i) {
        const float* __restrict ar = A + static_cast<size_t>(i) * K;
        float* __restrict cr = C + static_cast<size_t>(i) * N;
        for (int j = 0; j < N; ++j) cr[j] = dot_row(ar, B + static_cast<size_t>(j) * K, K);
    };
#ifdef _OPENMP
    if (threads > 1 && static_cast<long long>(M) * K * N >= 65536LL) {
#pragma omp parallel for schedule(static)
        for (int i = 0; i < M; ++i) run_row(i);
        return;
    }
#else
    (void)threads;
#endif
    for (int i = 0; i < M; ++i) run_row(i);
}

// NHWC im2col: X(B, H, W, C) -> Col(B * Ho * Wo, K * K * C)
void im2col_nhwc(
    const float* __restrict X, float* __restrict Col,
    int B, int H, int W, int C, int K, int threads
) {
    const int Ho = H - K + 1;
    const int Wo = W - K + 1;
    const int col_w = K * K * C;
    auto run_img = [&](int n) {
        const float* x_img = X + static_cast<size_t>(n) * H * W * C;
        float* col_img = Col + static_cast<size_t>(n) * Ho * Wo * col_w;
        for (int y = 0; y < Ho; ++y) {
            for (int x = 0; x < Wo; ++x) {
                float* dst = col_img + static_cast<size_t>(y * Wo + x) * col_w;
                for (int ky = 0; ky < K; ++ky) {
                    const float* src = x_img + (static_cast<size_t>(y + ky) * W + x) * C;
                    std::memcpy(dst + static_cast<size_t>(ky) * K * C, src, static_cast<size_t>(K * C) * sizeof(float));
                }
            }
        }
    };
#ifdef _OPENMP
    if (threads > 1 && B >= 8) {
#pragma omp parallel for schedule(static)
        for (int n = 0; n < B; ++n) run_img(n);
        return;
    }
#else
    (void)threads;
#endif
    for (int n = 0; n < B; ++n) run_img(n);
}

// NHWC col2im: dCol(B * Ho * Wo, K * K * C) -> dX(B, H, W, C)
void col2im_nhwc(
    const float* __restrict dCol, float* __restrict dX,
    int B, int H, int W, int C, int K, int threads
) {
    const int Ho = H - K + 1;
    const int Wo = W - K + 1;
    const int col_w = K * K * C;
    auto run_img = [&](int n) {
        float* dx_img = dX + static_cast<size_t>(n) * H * W * C;
        std::memset(dx_img, 0, static_cast<size_t>(H) * W * C * sizeof(float));
        const float* col_img = dCol + static_cast<size_t>(n) * Ho * Wo * col_w;
        for (int y = 0; y < Ho; ++y) {
            for (int x = 0; x < Wo; ++x) {
                const float* src = col_img + static_cast<size_t>(y * Wo + x) * col_w;
                for (int ky = 0; ky < K; ++ky) {
                    float* dst = dx_img + (static_cast<size_t>(y + ky) * W + x) * C;
                    const float* s_row = src + static_cast<size_t>(ky) * K * C;
                    const int row_len = K * C;
                    for (int t = 0; t < row_len; ++t) dst[t] += s_row[t];
                }
            }
        }
    };
#ifdef _OPENMP
    if (threads > 1 && B >= 8) {
#pragma omp parallel for schedule(static)
        for (int n = 0; n < B; ++n) run_img(n);
        return;
    }
#else
    (void)threads;
#endif
    for (int n = 0; n < B; ++n) run_img(n);
}

void maxpool2x2_forward(
    const float* __restrict X, float* __restrict Y, uint8_t* __restrict idx,
    int B, int H, int W, int C, int threads
) {
    const int Ho = H / 2;
    const int Wo = W / 2;
    auto run_img = [&](int n) {
        const float* x_img = X + static_cast<size_t>(n) * H * W * C;
        float* y_img = Y + static_cast<size_t>(n) * Ho * Wo * C;
        uint8_t* i_img = idx + static_cast<size_t>(n) * Ho * Wo * C;
        for (int y = 0; y < Ho; ++y) {
            for (int x = 0; x < Wo; ++x) {
                const float* p0 = x_img + (static_cast<size_t>(2 * y) * W + (2 * x)) * C;
                const float* p1 = p0 + C;
                const float* p2 = p0 + static_cast<size_t>(W) * C;
                const float* p3 = p2 + C;
                float* yo = y_img + static_cast<size_t>(y * Wo + x) * C;
                uint8_t* io = i_img + static_cast<size_t>(y * Wo + x) * C;
                for (int c = 0; c < C; ++c) {
                    float mv = p0[c];
                    uint8_t mi = 0;
                    if (p1[c] > mv) { mv = p1[c]; mi = 1; }
                    if (p2[c] > mv) { mv = p2[c]; mi = 2; }
                    if (p3[c] > mv) { mv = p3[c]; mi = 3; }
                    yo[c] = mv;
                    io[c] = mi;
                }
            }
        }
    };
#ifdef _OPENMP
    if (threads > 1 && B >= 8) {
#pragma omp parallel for schedule(static)
        for (int n = 0; n < B; ++n) run_img(n);
        return;
    }
#else
    (void)threads;
#endif
    for (int n = 0; n < B; ++n) run_img(n);
}

void maxpool2x2_backward(
    const float* __restrict dY, const uint8_t* __restrict idx, float* __restrict dX,
    int B, int H, int W, int C, int threads
) {
    const int Ho = H / 2;
    const int Wo = W / 2;
    auto run_img = [&](int n) {
        float* dx_img = dX + static_cast<size_t>(n) * H * W * C;
        std::memset(dx_img, 0, static_cast<size_t>(H) * W * C * sizeof(float));
        const float* dy_img = dY + static_cast<size_t>(n) * Ho * Wo * C;
        const uint8_t* i_img = idx + static_cast<size_t>(n) * Ho * Wo * C;
        for (int y = 0; y < Ho; ++y) {
            for (int x = 0; x < Wo; ++x) {
                float* p0 = dx_img + (static_cast<size_t>(2 * y) * W + (2 * x)) * C;
                float* p1 = p0 + C;
                float* p2 = p0 + static_cast<size_t>(W) * C;
                float* p3 = p2 + C;
                const float* dy = dy_img + static_cast<size_t>(y * Wo + x) * C;
                const uint8_t* io = i_img + static_cast<size_t>(y * Wo + x) * C;
                for (int c = 0; c < C; ++c) {
                    const uint8_t k = io[c];
                    if (k == 0) p0[c] = dy[c];
                    else if (k == 1) p1[c] = dy[c];
                    else if (k == 2) p2[c] = dy[c];
                    else p3[c] = dy[c];
                }
            }
        }
    };
#ifdef _OPENMP
    if (threads > 1 && B >= 8) {
#pragma omp parallel for schedule(static)
        for (int n = 0; n < B; ++n) run_img(n);
        return;
    }
#else
    (void)threads;
#endif
    for (int n = 0; n < B; ++n) run_img(n);
}

void sgd_momentum(
    std::vector<float>& p, std::vector<float>& v, const std::vector<float>& g,
    float lr, float momentum
) {
    const size_t n = p.size();
    float* __restrict pp = p.data();
    float* __restrict vv = v.data();
    const float* __restrict gg = g.data();
    for (size_t i = 0; i < n; ++i) {
        const float vi = momentum * vv[i] + gg[i];
        vv[i] = vi;
        pp[i] -= lr * vi;
    }
}

struct FashionCNN {
    std::vector<float> W1, b1, W2, b2, W3, b3, W4, b4;
    std::vector<float> vW1, vb1, vW2, vb2, vW3, vb3, vW4, vb4;
    std::vector<float> dW1, db1, dW2, db2, dW3, db3, dW4, db4;

    // Reusable training batch buffers
    std::vector<float> Xb, Col1, Z1, A1, P1, Col2, Z2, A2, P2, Z3, A3, Z4, Probs;
    std::vector<uint8_t> Idx1, Idx2;
    std::vector<float> dZ4, dA3, dZ3, dP2, dA2, dZ2, dCol2, dP1, dA1, dZ1;

    FashionCNN(SplitMix64& rng, int max_b)
        : W1(25 * C1_OUT), b1(C1_OUT, 0.0f),
          W2(9 * C1_OUT * C2_OUT), b2(C2_OUT, 0.0f),
          W3(FC1_IN * FC1_OUT), b3(FC1_OUT, 0.0f),
          W4(FC1_OUT * NUM_CLASSES), b4(NUM_CLASSES, 0.0f),
          vW1(W1.size(), 0.0f), vb1(b1.size(), 0.0f),
          vW2(W2.size(), 0.0f), vb2(b2.size(), 0.0f),
          vW3(W3.size(), 0.0f), vb3(b3.size(), 0.0f),
          vW4(W4.size(), 0.0f), vb4(b4.size(), 0.0f),
          dW1(W1.size()), db1(b1.size()),
          dW2(W2.size()), db2(b2.size()),
          dW3(W3.size()), db3(b3.size()),
          dW4(W4.size()), db4(b4.size()),
          Xb(static_cast<size_t>(max_b) * IMG_H * IMG_W),
          Col1(static_cast<size_t>(max_b) * C1_H * C1_W * 25),
          Z1(static_cast<size_t>(max_b) * C1_H * C1_W * C1_OUT),
          A1(Z1.size()),
          P1(static_cast<size_t>(max_b) * P1_H * P1_W * C1_OUT),
          Col2(static_cast<size_t>(max_b) * C2_H * C2_W * 72),
          Z2(static_cast<size_t>(max_b) * C2_H * C2_W * C2_OUT),
          A2(Z2.size()),
          P2(static_cast<size_t>(max_b) * FC1_IN),
          Z3(static_cast<size_t>(max_b) * FC1_OUT),
          A3(Z3.size()),
          Z4(static_cast<size_t>(max_b) * NUM_CLASSES),
          Probs(Z4.size()),
          Idx1(P1.size()),
          Idx2(P2.size()),
          dZ4(Z4.size()), dA3(Z3.size()), dZ3(Z3.size()),
          dP2(P2.size()), dA2(Z2.size()), dZ2(Z2.size()),
          dCol2(Col2.size()), dP1(P1.size()), dA1(Z1.size()), dZ1(Z1.size()) {
        rng.fill_normal_f32(W1, std::sqrt(2.0 / 25.0));
        rng.fill_normal_f32(W2, std::sqrt(2.0 / 72.0));
        rng.fill_normal_f32(W3, std::sqrt(2.0 / FC1_IN));
        rng.fill_normal_f32(W4, std::sqrt(1.0 / FC1_OUT));
    }

    double train_batch(const Dataset& tr, const int* bidx, int b, float lr, float momentum, int threads) {
        for (int i = 0; i < b; ++i) {
            std::memcpy(Xb.data() + static_cast<size_t>(i) * 784,
                        tr.images.data() + static_cast<size_t>(bidx[i]) * 784,
                        784 * sizeof(float));
        }

        const int m1 = b * C1_H * C1_W;
        const size_t n1 = static_cast<size_t>(m1) * C1_OUT;
        const int m2 = b * C2_H * C2_W;
        const size_t n2 = static_cast<size_t>(m2) * C2_OUT;
        const size_t n3 = static_cast<size_t>(b) * FC1_OUT;

        // Forward Conv1 -> ReLU -> MaxPool1
        im2col_nhwc(Xb.data(), Col1.data(), b, IMG_H, IMG_W, 1, C1_K, threads);
        matmul_add_bias(Col1.data(), W1.data(), b1.data(), Z1.data(), m1, 25, C1_OUT, threads);
        for (size_t i = 0; i < n1; ++i) A1[i] = Z1[i] > 0.0f ? Z1[i] : 0.0f;
        maxpool2x2_forward(A1.data(), P1.data(), Idx1.data(), b, C1_H, C1_W, C1_OUT, threads);

        // Forward Conv2 -> ReLU -> MaxPool2
        im2col_nhwc(P1.data(), Col2.data(), b, P1_H, P1_W, C1_OUT, C2_K, threads);
        matmul_add_bias(Col2.data(), W2.data(), b2.data(), Z2.data(), m2, 72, C2_OUT, threads);
        for (size_t i = 0; i < n2; ++i) A2[i] = Z2[i] > 0.0f ? Z2[i] : 0.0f;
        maxpool2x2_forward(A2.data(), P2.data(), Idx2.data(), b, C2_H, C2_W, C2_OUT, threads);

        // Forward FC1 -> ReLU -> FC2 -> Softmax
        matmul_add_bias(P2.data(), W3.data(), b3.data(), Z3.data(), b, FC1_IN, FC1_OUT, threads);
        for (size_t i = 0; i < n3; ++i) A3[i] = Z3[i] > 0.0f ? Z3[i] : 0.0f;
        matmul_add_bias(A3.data(), W4.data(), b4.data(), Z4.data(), b, FC1_OUT, NUM_CLASSES, threads);

        double loss_sum = 0.0;
        const float inv_b = 1.0f / static_cast<float>(b);
        for (int i = 0; i < b; ++i) {
            const float* zr = Z4.data() + static_cast<size_t>(i) * NUM_CLASSES;
            float* pr = Probs.data() + static_cast<size_t>(i) * NUM_CLASSES;
            float* dz = dZ4.data() + static_cast<size_t>(i) * NUM_CLASSES;
            float mx = zr[0];
            for (int j = 1; j < NUM_CLASSES; ++j) if (zr[j] > mx) mx = zr[j];
            float se = 0.0f;
            for (int j = 0; j < NUM_CLASSES; ++j) { pr[j] = std::exp(zr[j] - mx); se += pr[j]; }
            const float inv_s = 1.0f / se;
            for (int j = 0; j < NUM_CLASSES; ++j) pr[j] *= inv_s;

            const uint8_t y = tr.labels[static_cast<size_t>(bidx[i])];
            loss_sum += -static_cast<double>(std::log(std::max(pr[y], 1e-12f)));
            for (int j = 0; j < NUM_CLASSES; ++j) dz[j] = pr[j];
            dz[y] -= 1.0f;
            for (int j = 0; j < NUM_CLASSES; ++j) dz[j] *= inv_b;
        }

        // Backward FC2
        matmul_at_b(A3.data(), dZ4.data(), dW4.data(), FC1_OUT, b, NUM_CLASSES, threads);
        std::fill(db4.begin(), db4.end(), 0.0f);
        for (int i = 0; i < b; ++i)
            for (int j = 0; j < NUM_CLASSES; ++j) db4[j] += dZ4[static_cast<size_t>(i) * NUM_CLASSES + j];

        // Backward FC1
        matmul_a_bt(dZ4.data(), W4.data(), dA3.data(), b, NUM_CLASSES, FC1_OUT, threads);
        for (size_t i = 0; i < n3; ++i) dZ3[i] = Z3[i] > 0.0f ? dA3[i] : 0.0f;

        matmul_at_b(P2.data(), dZ3.data(), dW3.data(), FC1_IN, b, FC1_OUT, threads);
        std::fill(db3.begin(), db3.end(), 0.0f);
        for (int i = 0; i < b; ++i)
            for (int j = 0; j < FC1_OUT; ++j) db3[j] += dZ3[static_cast<size_t>(i) * FC1_OUT + j];

        // Backward MaxPool2 + ReLU2 + Conv2
        matmul_a_bt(dZ3.data(), W3.data(), dP2.data(), b, FC1_OUT, FC1_IN, threads);
        maxpool2x2_backward(dP2.data(), Idx2.data(), dA2.data(), b, C2_H, C2_W, C2_OUT, threads);
        for (size_t i = 0; i < n2; ++i) dZ2[i] = Z2[i] > 0.0f ? dA2[i] : 0.0f;

        matmul_at_b(Col2.data(), dZ2.data(), dW2.data(), 72, m2, C2_OUT, threads);
        std::fill(db2.begin(), db2.end(), 0.0f);
        for (int i = 0; i < m2; ++i)
            for (int j = 0; j < C2_OUT; ++j) db2[j] += dZ2[static_cast<size_t>(i) * C2_OUT + j];

        matmul_a_bt(dZ2.data(), W2.data(), dCol2.data(), m2, C2_OUT, 72, threads);
        col2im_nhwc(dCol2.data(), dP1.data(), b, P1_H, P1_W, C1_OUT, C2_K, threads);

        // Backward MaxPool1 + ReLU1 + Conv1
        maxpool2x2_backward(dP1.data(), Idx1.data(), dA1.data(), b, C1_H, C1_W, C1_OUT, threads);
        for (size_t i = 0; i < n1; ++i) dZ1[i] = Z1[i] > 0.0f ? dA1[i] : 0.0f;

        matmul_at_b(Col1.data(), dZ1.data(), dW1.data(), 25, m1, C1_OUT, threads);
        std::fill(db1.begin(), db1.end(), 0.0f);
        for (int i = 0; i < m1; ++i)
            for (int j = 0; j < C1_OUT; ++j) db1[j] += dZ1[static_cast<size_t>(i) * C1_OUT + j];

        // SGD Momentum update
        sgd_momentum(W4, vW4, dW4, lr, momentum); sgd_momentum(b4, vb4, db4, lr, momentum);
        sgd_momentum(W3, vW3, dW3, lr, momentum); sgd_momentum(b3, vb3, db3, lr, momentum);
        sgd_momentum(W2, vW2, dW2, lr, momentum); sgd_momentum(b2, vb2, db2, lr, momentum);
        sgd_momentum(W1, vW1, dW1, lr, momentum); sgd_momentum(b1, vb1, db1, lr, momentum);

        return loss_sum;
    }

    std::pair<double, double> evaluate(const Dataset& ds, int eval_b, int threads) {
        std::vector<float> col1(static_cast<size_t>(eval_b) * C1_H * C1_W * 25);
        std::vector<float> z1(static_cast<size_t>(eval_b) * C1_H * C1_W * C1_OUT);
        std::vector<float> p1(static_cast<size_t>(eval_b) * P1_H * P1_W * C1_OUT);
        std::vector<uint8_t> i1(p1.size());
        std::vector<float> col2(static_cast<size_t>(eval_b) * C2_H * C2_W * 72);
        std::vector<float> z2(static_cast<size_t>(eval_b) * C2_H * C2_W * C2_OUT);
        std::vector<float> p2(static_cast<size_t>(eval_b) * FC1_IN);
        std::vector<uint8_t> i2(p2.size());
        std::vector<float> z3(static_cast<size_t>(eval_b) * FC1_OUT);
        std::vector<float> z4(static_cast<size_t>(eval_b) * NUM_CLASSES);

        double loss_sum = 0.0;
        int correct = 0;

        for (int start = 0; start < ds.count; start += eval_b) {
            const int b = std::min(eval_b, ds.count - start);
            const float* xp = ds.images.data() + static_cast<size_t>(start) * 784;

            const int m1 = b * C1_H * C1_W;
            im2col_nhwc(xp, col1.data(), b, IMG_H, IMG_W, 1, C1_K, threads);
            matmul_add_bias(col1.data(), W1.data(), b1.data(), z1.data(), m1, 25, C1_OUT, threads);
            for (size_t i = 0; i < static_cast<size_t>(m1) * C1_OUT; ++i) if (z1[i] < 0.0f) z1[i] = 0.0f;
            maxpool2x2_forward(z1.data(), p1.data(), i1.data(), b, C1_H, C1_W, C1_OUT, threads);

            const int m2 = b * C2_H * C2_W;
            im2col_nhwc(p1.data(), col2.data(), b, P1_H, P1_W, C1_OUT, C2_K, threads);
            matmul_add_bias(col2.data(), W2.data(), b2.data(), z2.data(), m2, 72, C2_OUT, threads);
            for (size_t i = 0; i < static_cast<size_t>(m2) * C2_OUT; ++i) if (z2[i] < 0.0f) z2[i] = 0.0f;
            maxpool2x2_forward(z2.data(), p2.data(), i2.data(), b, C2_H, C2_W, C2_OUT, threads);

            matmul_add_bias(p2.data(), W3.data(), b3.data(), z3.data(), b, FC1_IN, FC1_OUT, threads);
            for (size_t i = 0; i < static_cast<size_t>(b) * FC1_OUT; ++i) if (z3[i] < 0.0f) z3[i] = 0.0f;
            matmul_add_bias(z3.data(), W4.data(), b4.data(), z4.data(), b, FC1_OUT, NUM_CLASSES, threads);

            for (int i = 0; i < b; ++i) {
                const float* zr = z4.data() + static_cast<size_t>(i) * NUM_CLASSES;
                float mx = zr[0];
                int pred = 0;
                for (int j = 1; j < NUM_CLASSES; ++j) if (zr[j] > mx) { mx = zr[j]; pred = j; }
                float probs[NUM_CLASSES], se = 0.0f;
                for (int j = 0; j < NUM_CLASSES; ++j) { probs[j] = std::exp(zr[j] - mx); se += probs[j]; }
                const uint8_t y = ds.labels[static_cast<size_t>(start + i)];
                if (pred == static_cast<int>(y)) ++correct;
                loss_sum += -static_cast<double>(std::log(std::max(probs[y] / se, 1e-12f)));
            }
        }
        return {loss_sum / ds.count, static_cast<double>(correct) / ds.count};
    }
};

struct EpochRecord { int epoch; double train_loss, test_loss, test_acc, train_s, eval_s; };
double sec_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

} // namespace

int main(int argc, char** argv) {
    std::string data_dir, json_out;
    int epochs = 3, batch_size = 32, train_samples = 20000, threads = 1;
    float lr = 0.02f, momentum = 0.9f;
    uint64_t seed = 42;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto nv = [&]() -> std::string { return argv[++i]; };
        if (a == "--data-dir") data_dir = nv();
        else if (a == "--epochs") epochs = std::stoi(nv());
        else if (a == "--batch-size") batch_size = std::stoi(nv());
        else if (a == "--train-samples") train_samples = std::stoi(nv());
        else if (a == "--lr") lr = std::stof(nv());
        else if (a == "--momentum") momentum = std::stof(nv());
        else if (a == "--seed") seed = std::stoull(nv());
        else if (a == "--threads") threads = std::stoi(nv());
        else if (a == "--json-out") json_out = nv();
        else { std::cerr << "Unknown arg: " << a << "\n"; return 1; }
    }
    if (data_dir.empty()) { std::cerr << "Missing --data-dir\n"; return 1; }

#ifdef _OPENMP
    omp_set_num_threads(std::max(1, threads));
    const std::string runtime_str = threads > 1 ? "GCC C++17 (OpenMP)" : "GCC C++17 (single-thread)";
#else
    threads = 1;
    const std::string runtime_str = "GCC C++17 (single-thread)";
#endif

    const auto t_load0 = std::chrono::steady_clock::now();
    Dataset train = load_idx_split(data_dir + "/train-images-idx3-ubyte", data_dir + "/train-labels-idx1-ubyte");
    const Dataset test = load_idx_split(data_dir + "/t10k-images-idx3-ubyte", data_dir + "/t10k-labels-idx1-ubyte");
    const double load_time_s = sec_since(t_load0);
    if (train_samples > 0 && train_samples < train.count) train.count = train_samples;

    SplitMix64 rng(seed);
    const auto t_init0 = std::chrono::steady_clock::now();
    FashionCNN cnn(rng, batch_size);
    const double init_time_s = sec_since(t_init0);

    std::cout << "[C++17] CNN | " << runtime_str << " | threads=" << threads
              << " | epochs=" << epochs << " | batch_size=" << batch_size
              << " | lr=" << lr << " | momentum=" << momentum << "\n" << std::flush;

    std::vector<int> indices(static_cast<size_t>(train.count));
    std::vector<EpochRecord> history;
    double total_train_s = 0.0, total_eval_s = 0.0;

    for (int ep = 1; ep <= epochs; ++ep) {
        const auto t_ep0 = std::chrono::steady_clock::now();
        rng.shuffle_indices(indices);
        double loss_sum = 0.0;
        for (int start = 0; start < train.count; start += batch_size) {
            const int b = std::min(batch_size, train.count - start);
            loss_sum += cnn.train_batch(train, indices.data() + start, b, lr, momentum, threads);
        }
        const double ep_train_s = sec_since(t_ep0);
        total_train_s += ep_train_s;

        const auto t_ev0 = std::chrono::steady_clock::now();
        const auto [test_loss, test_acc] = cnn.evaluate(test, 32, threads);
        const double ep_eval_s = sec_since(t_ev0);
        total_eval_s += ep_eval_s;

        const double train_loss = loss_sum / train.count;
        history.push_back({ep, train_loss, test_loss, test_acc, ep_train_s, ep_eval_s});
        std::cout << "  Epoch " << std::setw(2) << ep << "/" << epochs
                  << " | train_loss=" << std::fixed << std::setprecision(4) << train_loss
                  << " | test_loss=" << test_loss
                  << " | test_acc=" << std::setprecision(2) << (test_acc * 100.0) << "%"
                  << " | train=" << std::setprecision(3) << ep_train_s << "s"
                  << " | eval=" << ep_eval_s << "s\n" << std::flush;
    }

    const auto t_inf0 = std::chrono::steady_clock::now();
    double final_test_loss = 0.0, final_test_acc = 0.0;
    for (int pass = 0; pass < 3; ++pass) {
        auto [l, a] = cnn.evaluate(test, 32, threads);
        final_test_loss = l; final_test_acc = a;
    }
    const double inference_10k_s = sec_since(t_inf0) / 3.0;
    const double train_ips = (static_cast<double>(train.count) * epochs) / total_train_s;
    const double infer_ips = static_cast<double>(test.count) / inference_10k_s;

    std::cout << "[C++17] Done | total_train=" << std::fixed << std::setprecision(3) << total_train_s << "s"
              << " (" << std::setprecision(0) << train_ips << " img/s)"
              << " | infer_10k=" << std::setprecision(1) << (inference_10k_s * 1000.0) << "ms"
              << " | final_acc=" << std::setprecision(2) << (final_test_acc * 100.0) << "%\n" << std::flush;

    if (!json_out.empty()) {
        std::ofstream out(json_out);
        out << std::fixed << std::setprecision(8);
        out << "{\n"
            << "  \"language\": \"C++17\",\n"
            << "  \"runtime\": \"" << runtime_str << "\",\n"
            << "  \"threads\": " << threads << ",\n"
            << "  \"epochs\": " << epochs << ",\n"
            << "  \"batch_size\": " << batch_size << ",\n"
            << "  \"lr\": " << lr << ",\n"
            << "  \"momentum\": " << momentum << ",\n"
            << "  \"seed\": " << seed << ",\n"
            << "  \"load_time_s\": " << load_time_s << ",\n"
            << "  \"init_time_s\": " << init_time_s << ",\n"
            << "  \"total_train_time_s\": " << total_train_s << ",\n"
            << "  \"total_eval_time_s\": " << total_eval_s << ",\n"
            << "  \"avg_epoch_train_s\": " << (total_train_s / epochs) << ",\n"
            << "  \"train_samples_per_sec\": " << train_ips << ",\n"
            << "  \"inference_10k_s\": " << inference_10k_s << ",\n"
            << "  \"inference_samples_per_sec\": " << infer_ips << ",\n"
            << "  \"final_train_loss\": " << history.back().train_loss << ",\n"
            << "  \"final_test_loss\": " << final_test_loss << ",\n"
            << "  \"final_test_accuracy\": " << final_test_acc << ",\n"
            << "  \"history\": [\n";
        for (size_t i = 0; i < history.size(); ++i) {
            const auto& h = history[i];
            out << "    {\"epoch\": " << h.epoch << ", \"train_loss\": " << h.train_loss
                << ", \"test_loss\": " << h.test_loss << ", \"test_accuracy\": " << h.test_acc
                << ", \"train_time_s\": " << h.train_s << ", \"eval_time_s\": " << h.eval_s << "}"
                << (i + 1 < history.size() ? "," : "") << "\n";
        }
        out << "  ]\n}\n";
    }
    return 0;
}
