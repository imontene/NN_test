/*
 * Minimal C11 harness for the x86-64 SSE Assembly Fashion-MNIST CNN.
 *
 * All compute kernels (4x8 SSE GEMMs, ReLU fwd/bwd, SGD+Momentum, branchless SSE
 * MaxPool2D forward, and vectorized SSE col2im for Conv2) execute in GNU Assembler
 * (kernels_sse.S). Supports 1-thread and 2-thread OpenMP execution.
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

#include "kernels.h"

#define IMG_H 28
#define IMG_W 28
#define C1_K 5
#define C1_H 24
#define C1_W 24
#define C1_OUT 8
#define P1_H 12
#define P1_W 12

#define C2_K 3
#define C2_H 10
#define C2_W 10
#define C2_OUT 16
#define P2_H 5
#define P2_W 5

#define FC1_IN 400
#define FC1_OUT 64
#define NUM_CLASSES 10
#define PI_VAL 3.14159265358979323846

static double now_seconds(void) {
#ifdef _WIN32
    static LARGE_INTEGER freq = {0};
    LARGE_INTEGER cnt;
    if (freq.QuadPart == 0) QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&cnt);
    return (double)cnt.QuadPart / (double)freq.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
#endif
}

static float* alloc_f32(size_t count) {
    size_t bytes = count * sizeof(float);
#ifdef _WIN32
    float* p = (float*)_aligned_malloc(bytes, 32);
#else
    float* p = NULL;
    if (posix_memalign((void**)&p, 32, bytes) != 0) p = NULL;
#endif
    if (!p) { fprintf(stderr, "Allocation failed (%zu bytes)\n", bytes); exit(1); }
    memset(p, 0, bytes);
    return p;
}

static void free_f32(float* p) {
#ifdef _WIN32
    _aligned_free(p);
#else
    free(p);
#endif
}

typedef struct { uint64_t state; } SplitMix64;

static inline uint64_t sm64_next(SplitMix64* rng) {
    rng->state += 0x9E3779B97F4A7C15ULL;
    uint64_t z = rng->state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static inline double sm64_open01(SplitMix64* rng) {
    return (double)((sm64_next(rng) >> 11) + 1ULL) * (1.0 / 9007199254740992.0);
}

static void sm64_fill_normal_f32(SplitMix64* rng, float* out, size_t n, double std_dev) {
    const double two_pi = 2.0 * PI_VAL;
    for (size_t i = 0; i < n; i += 2) {
        double u1 = sm64_open01(rng);
        double u2 = sm64_open01(rng);
        double r = sqrt(-2.0 * log(u1)) * std_dev;
        double theta = two_pi * u2;
        out[i] = (float)(r * cos(theta));
        if (i + 1 < n) out[i + 1] = (float)(r * sin(theta));
    }
}

static void sm64_shuffle(SplitMix64* rng, int* indices, int n) {
    for (int i = 0; i < n; ++i) indices[i] = i;
    for (int i = n - 1; i > 0; --i) {
        int j = (int)(sm64_next(rng) % (uint64_t)(i + 1));
        int tmp = indices[i]; indices[i] = indices[j]; indices[j] = tmp;
    }
}

static uint32_t read_be_u32(FILE* f) {
    uint8_t b[4];
    if (fread(b, 1, 4, f) != 4) { fprintf(stderr, "IDX EOF\n"); exit(1); }
    return ((uint32_t)b[0] << 24) | ((uint32_t)b[1] << 16) | ((uint32_t)b[2] << 8) | (uint32_t)b[3];
}

typedef struct { int count; float* images; uint8_t* labels; } Dataset;

static Dataset load_idx_split(const char* img_path, const char* lbl_path) {
    Dataset ds = {0, NULL, NULL};
    FILE* fi = fopen(img_path, "rb");
    if (!fi || read_be_u32(fi) != 2051) { fprintf(stderr, "Bad image file %s\n", img_path); exit(1); }
    uint32_t count = read_be_u32(fi), rows = read_be_u32(fi), cols = read_be_u32(fi);
    size_t total = (size_t)count * rows * cols;
    uint8_t* raw = (uint8_t*)malloc(total);
    if (!raw || fread(raw, 1, total, fi) != total) exit(1);
    fclose(fi);
    ds.count = (int)count;
    ds.images = alloc_f32(total);
    const float scale = 1.0f / 255.0f;
    for (size_t i = 0; i < total; ++i) ds.images[i] = (float)raw[i] * scale;
    free(raw);

    FILE* fl = fopen(lbl_path, "rb");
    if (!fl || read_be_u32(fl) != 2049) { fprintf(stderr, "Bad label file %s\n", lbl_path); exit(1); }
    uint32_t lcount = read_be_u32(fl);
    ds.labels = (uint8_t*)malloc(lcount);
    if (!ds.labels || fread(ds.labels, 1, lcount, fl) != lcount) exit(1);
    fclose(fl);
    return ds;
}

/* OpenMP block dispatchers over the ASM SSE kernels */
static void dispatch_matmul_add_bias(
    const float* A, const float* B, const float* bias, float* C, int M, int K, int N, int threads
) {
#ifdef _OPENMP
    if (threads > 1 && (long long)M * K * N >= 65536LL) {
#pragma omp parallel num_threads(threads)
        {
            int tid = omp_get_thread_num(), nt = omp_get_num_threads();
            int blocks4 = (M + 3) / 4;
            int r_start = ((blocks4 * tid) / nt) * 4;
            int r_end = ((blocks4 * (tid + 1)) / nt) * 4;
            if (r_end > M) r_end = M;
            if (r_start < r_end) {
                matmul_add_bias_asm(A + (size_t)r_start * K, B, bias, C + (size_t)r_start * N,
                                    r_end - r_start, K, N);
            }
        }
        return;
    }
#else
    (void)threads;
#endif
    matmul_add_bias_asm(A, B, bias, C, M, K, N);
}

static void dispatch_matmul_at_b(
    const float* A, const float* B, float* C, int M, int K, int N, int threads
) {
#ifdef _OPENMP
    if (threads > 1 && (long long)M * K * N >= 65536LL) {
#pragma omp parallel num_threads(threads)
        {
            int tid = omp_get_thread_num(), nt = omp_get_num_threads();
            int blocks4 = (M + 3) / 4;
            int r_start = ((blocks4 * tid) / nt) * 4;
            int r_end = ((blocks4 * (tid + 1)) / nt) * 4;
            if (r_end > M) r_end = M;
            if (r_start < r_end) {
                matmul_at_b_asm(A + r_start, B, C + (size_t)r_start * N, r_end - r_start, K, N, M);
            }
        }
        return;
    }
#else
    (void)threads;
#endif
    matmul_at_b_asm(A, B, C, M, K, N, M);
}

static void dispatch_matmul_a_bt(
    const float* A, const float* B, float* C, int M, int K, int N, int threads
) {
#ifdef _OPENMP
    if (threads > 1 && (long long)M * K * N >= 65536LL) {
#pragma omp parallel num_threads(threads)
        {
            int tid = omp_get_thread_num(), nt = omp_get_num_threads();
            int r_start = (M * tid) / nt, r_end = (M * (tid + 1)) / nt;
            if (r_start < r_end) {
                matmul_a_bt_asm(A + (size_t)r_start * K, B, C + (size_t)r_start * N, r_end - r_start, K, N);
            }
        }
        return;
    }
#else
    (void)threads;
#endif
    matmul_a_bt_asm(A, B, C, M, K, N);
}

static void im2col_nhwc(
    const float* X, float* Col, int B, int H, int W, int C, int K, int threads
) {
    const int Ho = H - K + 1, Wo = W - K + 1, col_w = K * K * C, row_bytes = K * C * (int)sizeof(float);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (threads > 1 && B >= 8)
#endif
    for (int n = 0; n < B; ++n) {
        const float* xi = X + (size_t)n * H * W * C;
        float* ci = Col + (size_t)n * Ho * Wo * col_w;
        for (int y = 0; y < Ho; ++y) {
            for (int x = 0; x < Wo; ++x) {
                float* dst = ci + (size_t)(y * Wo + x) * col_w;
                for (int ky = 0; ky < K; ++ky) {
                    const float* src = xi + ((size_t)(y + ky) * W + x) * C;
                    memcpy(dst + (size_t)ky * K * C, src, (size_t)row_bytes);
                }
            }
        }
    }
}

static void dispatch_maxpool_fwd(
    const float* X, float* Y, uint8_t* idx, int B, int H, int W, int C, int threads
) {
    const size_t in_sz = (size_t)H * W * C;
    const size_t out_sz = (size_t)(H / 2) * (W / 2) * C;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (threads > 1 && B >= 8)
#endif
    for (int n = 0; n < B; ++n) {
        maxpool2x2_forward_c4_asm(X + (size_t)n * in_sz, Y + (size_t)n * out_sz,
                                  idx + (size_t)n * out_sz, H, W, C);
    }
}

static void dispatch_maxpool_bwd(
    const float* dY, const uint8_t* idx, float* dX, int B, int H, int W, int C, int threads
) {
    const int Ho = H / 2, Wo = W / 2;
    const size_t in_sz = (size_t)H * W * C;
    const size_t out_sz = (size_t)Ho * Wo * C;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (threads > 1 && B >= 8)
#endif
    for (int n = 0; n < B; ++n) {
        float* dxi = dX + (size_t)n * in_sz;
        memset(dxi, 0, in_sz * sizeof(float));
        const float* dyi = dY + (size_t)n * out_sz;
        const uint8_t* ii = idx + (size_t)n * out_sz;
        for (int y = 0; y < Ho; ++y) {
            for (int x = 0; x < Wo; ++x) {
                float* p0 = dxi + ((size_t)(2 * y) * W + 2 * x) * C;
                float* p1 = p0 + C;
                float* p2 = p0 + (size_t)W * C;
                float* p3 = p2 + C;
                const float* dy = dyi + ((size_t)y * Wo + x) * C;
                const uint8_t* io = ii + ((size_t)y * Wo + x) * C;
                for (int c = 0; c < C; ++c) {
                    uint8_t k = io[c];
                    if (k == 0) p0[c] = dy[c];
                    else if (k == 1) p1[c] = dy[c];
                    else if (k == 2) p2[c] = dy[c];
                    else p3[c] = dy[c];
                }
            }
        }
    }
}

static void dispatch_col2im_conv2(const float* dCol, float* dX, int B, int threads) {
    const size_t col_sz = (size_t)C2_H * C2_W * 72;
    const size_t img_sz = (size_t)P1_H * P1_W * C1_OUT;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (threads > 1 && B >= 8)
#endif
    for (int n = 0; n < B; ++n) {
        float* dxi = dX + (size_t)n * img_sz;
        memset(dxi, 0, img_sz * sizeof(float));
        col2im_3x3_c8_accum_asm(dCol + (size_t)n * col_sz, dxi, C2_H, C2_W);
    }
}

typedef struct {
    float *W1, *b1, *W2, *b2, *W3, *b3, *W4, *b4;
    float *vW1, *vb1, *vW2, *vb2, *vW3, *vb3, *vW4, *vb4;
    float *dW1, *db1, *dW2, *db2, *dW3, *db3, *dW4, *db4;
    float *Xb, *Col1, *Z1, *A1, *P1, *Col2, *Z2, *A2, *P2, *Z3, *A3, *Z4, *Probs;
    uint8_t *Idx1, *Idx2;
    float *dZ4, *dA3, *dZ3, *dP2, *dA2, *dZ2, *dCol2, *dP1, *dA1, *dZ1;
} FashionCNN;

static FashionCNN cnn_create(SplitMix64* rng, int max_b) {
    FashionCNN m;
    m.W1 = alloc_f32(25 * C1_OUT); m.b1 = alloc_f32(C1_OUT);
    m.W2 = alloc_f32(72 * C2_OUT); m.b2 = alloc_f32(C2_OUT);
    m.W3 = alloc_f32(FC1_IN * FC1_OUT); m.b3 = alloc_f32(FC1_OUT);
    m.W4 = alloc_f32(FC1_OUT * NUM_CLASSES); m.b4 = alloc_f32(NUM_CLASSES);
    sm64_fill_normal_f32(rng, m.W1, 25 * C1_OUT, sqrt(2.0 / 25.0));
    sm64_fill_normal_f32(rng, m.W2, 72 * C2_OUT, sqrt(2.0 / 72.0));
    sm64_fill_normal_f32(rng, m.W3, FC1_IN * FC1_OUT, sqrt(2.0 / FC1_IN));
    sm64_fill_normal_f32(rng, m.W4, FC1_OUT * NUM_CLASSES, sqrt(1.0 / FC1_OUT));

    m.vW1 = alloc_f32(25 * C1_OUT); m.vb1 = alloc_f32(C1_OUT);
    m.vW2 = alloc_f32(72 * C2_OUT); m.vb2 = alloc_f32(C2_OUT);
    m.vW3 = alloc_f32(FC1_IN * FC1_OUT); m.vb3 = alloc_f32(FC1_OUT);
    m.vW4 = alloc_f32(FC1_OUT * NUM_CLASSES); m.vb4 = alloc_f32(NUM_CLASSES);

    m.dW1 = alloc_f32(25 * C1_OUT); m.db1 = alloc_f32(C1_OUT);
    m.dW2 = alloc_f32(72 * C2_OUT); m.db2 = alloc_f32(C2_OUT);
    m.dW3 = alloc_f32(FC1_IN * FC1_OUT); m.db3 = alloc_f32(FC1_OUT);
    m.dW4 = alloc_f32(FC1_OUT * NUM_CLASSES); m.db4 = alloc_f32(NUM_CLASSES);

    size_t z1_n = (size_t)max_b * C1_H * C1_W * C1_OUT;
    size_t p1_n = (size_t)max_b * P1_H * P1_W * C1_OUT;
    size_t z2_n = (size_t)max_b * C2_H * C2_W * C2_OUT;
    size_t p2_n = (size_t)max_b * FC1_IN;
    size_t z3_n = (size_t)max_b * FC1_OUT;
    size_t z4_n = (size_t)max_b * NUM_CLASSES;

    m.Xb = alloc_f32((size_t)max_b * 784);
    m.Col1 = alloc_f32((size_t)max_b * C1_H * C1_W * 25);
    m.Z1 = alloc_f32(z1_n); m.A1 = alloc_f32(z1_n); m.P1 = alloc_f32(p1_n);
    m.Col2 = alloc_f32((size_t)max_b * C2_H * C2_W * 72);
    m.Z2 = alloc_f32(z2_n); m.A2 = alloc_f32(z2_n); m.P2 = alloc_f32(p2_n);
    m.Z3 = alloc_f32(z3_n); m.A3 = alloc_f32(z3_n);
    m.Z4 = alloc_f32(z4_n); m.Probs = alloc_f32(z4_n);
    m.Idx1 = (uint8_t*)malloc(p1_n);
    m.Idx2 = (uint8_t*)malloc(p2_n);

    m.dZ4 = alloc_f32(z4_n); m.dA3 = alloc_f32(z3_n); m.dZ3 = alloc_f32(z3_n);
    m.dP2 = alloc_f32(p2_n); m.dA2 = alloc_f32(z2_n); m.dZ2 = alloc_f32(z2_n);
    m.dCol2 = alloc_f32((size_t)max_b * C2_H * C2_W * 72);
    m.dP1 = alloc_f32(p1_n); m.dA1 = alloc_f32(z1_n); m.dZ1 = alloc_f32(z1_n);
    return m;
}

static void cnn_destroy(FashionCNN* m) {
    free_f32(m->W1); free_f32(m->b1); free_f32(m->W2); free_f32(m->b2);
    free_f32(m->W3); free_f32(m->b3); free_f32(m->W4); free_f32(m->b4);
    free_f32(m->vW1); free_f32(m->vb1); free_f32(m->vW2); free_f32(m->vb2);
    free_f32(m->vW3); free_f32(m->vb3); free_f32(m->vW4); free_f32(m->vb4);
    free_f32(m->dW1); free_f32(m->db1); free_f32(m->dW2); free_f32(m->db2);
    free_f32(m->dW3); free_f32(m->db3); free_f32(m->dW4); free_f32(m->db4);
    free_f32(m->Xb); free_f32(m->Col1); free_f32(m->Z1); free_f32(m->A1); free_f32(m->P1);
    free_f32(m->Col2); free_f32(m->Z2); free_f32(m->A2); free_f32(m->P2);
    free_f32(m->Z3); free_f32(m->A3); free_f32(m->Z4); free_f32(m->Probs);
    free(m->Idx1); free(m->Idx2);
    free_f32(m->dZ4); free_f32(m->dA3); free_f32(m->dZ3); free_f32(m->dP2);
    free_f32(m->dA2); free_f32(m->dZ2); free_f32(m->dCol2); free_f32(m->dP1);
    free_f32(m->dA1); free_f32(m->dZ1);
}

static double cnn_train_batch(
    FashionCNN* m, const Dataset* tr, const int* bidx, int b, float lr, float momentum, int threads
) {
    for (int i = 0; i < b; ++i) {
        memcpy(m->Xb + (size_t)i * 784, tr->images + (size_t)bidx[i] * 784, 784 * sizeof(float));
    }

    const int m1 = b * C1_H * C1_W;
    const size_t n1 = (size_t)m1 * C1_OUT;
    const int m2 = b * C2_H * C2_W;
    const size_t n2 = (size_t)m2 * C2_OUT;
    const size_t n3 = (size_t)b * FC1_OUT;

    /* Forward Conv1 -> ReLU -> MaxPool1 */
    im2col_nhwc(m->Xb, m->Col1, b, IMG_H, IMG_W, 1, C1_K, threads);
    dispatch_matmul_add_bias(m->Col1, m->W1, m->b1, m->Z1, m1, 25, C1_OUT, threads);
    relu_forward_asm(m->Z1, m->A1, n1);
    dispatch_maxpool_fwd(m->A1, m->P1, m->Idx1, b, C1_H, C1_W, C1_OUT, threads);

    /* Forward Conv2 -> ReLU -> MaxPool2 */
    im2col_nhwc(m->P1, m->Col2, b, P1_H, P1_W, C1_OUT, C2_K, threads);
    dispatch_matmul_add_bias(m->Col2, m->W2, m->b2, m->Z2, m2, 72, C2_OUT, threads);
    relu_forward_asm(m->Z2, m->A2, n2);
    dispatch_maxpool_fwd(m->A2, m->P2, m->Idx2, b, C2_H, C2_W, C2_OUT, threads);

    /* Forward FC1 -> ReLU -> FC2 -> Softmax */
    dispatch_matmul_add_bias(m->P2, m->W3, m->b3, m->Z3, b, FC1_IN, FC1_OUT, threads);
    relu_forward_asm(m->Z3, m->A3, n3);
    dispatch_matmul_add_bias(m->A3, m->W4, m->b4, m->Z4, b, FC1_OUT, NUM_CLASSES, threads);

    double loss_sum = 0.0;
    const float inv_b = 1.0f / (float)b;
    for (int i = 0; i < b; ++i) {
        const float* zr = m->Z4 + (size_t)i * NUM_CLASSES;
        float* pr = m->Probs + (size_t)i * NUM_CLASSES;
        float* dz = m->dZ4 + (size_t)i * NUM_CLASSES;
        float mx = zr[0];
        for (int j = 1; j < NUM_CLASSES; ++j) if (zr[j] > mx) mx = zr[j];
        float se = 0.0f;
        for (int j = 0; j < NUM_CLASSES; ++j) { pr[j] = expf(zr[j] - mx); se += pr[j]; }
        float inv_s = 1.0f / se;
        for (int j = 0; j < NUM_CLASSES; ++j) pr[j] *= inv_s;

        uint8_t y = tr->labels[bidx[i]];
        float py = pr[y] > 1e-12f ? pr[y] : 1e-12f;
        loss_sum += -(double)logf(py);
        for (int j = 0; j < NUM_CLASSES; ++j) dz[j] = pr[j];
        dz[y] -= 1.0f;
        for (int j = 0; j < NUM_CLASSES; ++j) dz[j] *= inv_b;
    }

    /* Backward FC2 */
    dispatch_matmul_at_b(m->A3, m->dZ4, m->dW4, FC1_OUT, b, NUM_CLASSES, threads);
    memset(m->db4, 0, NUM_CLASSES * sizeof(float));
    for (int i = 0; i < b; ++i)
        for (int j = 0; j < NUM_CLASSES; ++j) m->db4[j] += m->dZ4[(size_t)i * NUM_CLASSES + j];

    /* Backward FC1 */
    dispatch_matmul_a_bt(m->dZ4, m->W4, m->dA3, b, NUM_CLASSES, FC1_OUT, threads);
    relu_backward_asm(m->dA3, m->Z3, m->dZ3, n3);
    dispatch_matmul_at_b(m->P2, m->dZ3, m->dW3, FC1_IN, b, FC1_OUT, threads);
    memset(m->db3, 0, FC1_OUT * sizeof(float));
    for (int i = 0; i < b; ++i)
        for (int j = 0; j < FC1_OUT; ++j) m->db3[j] += m->dZ3[(size_t)i * FC1_OUT + j];

    /* Backward MaxPool2 + ReLU2 + Conv2 */
    dispatch_matmul_a_bt(m->dZ3, m->W3, m->dP2, b, FC1_OUT, FC1_IN, threads);
    dispatch_maxpool_bwd(m->dP2, m->Idx2, m->dA2, b, C2_H, C2_W, C2_OUT, threads);
    relu_backward_asm(m->dA2, m->Z2, m->dZ2, n2);

    dispatch_matmul_at_b(m->Col2, m->dZ2, m->dW2, 72, m2, C2_OUT, threads);
    memset(m->db2, 0, C2_OUT * sizeof(float));
    for (int i = 0; i < m2; ++i)
        for (int j = 0; j < C2_OUT; ++j) m->db2[j] += m->dZ2[(size_t)i * C2_OUT + j];

    dispatch_matmul_a_bt(m->dZ2, m->W2, m->dCol2, m2, C2_OUT, 72, threads);
    dispatch_col2im_conv2(m->dCol2, m->dP1, b, threads);

    /* Backward MaxPool1 + ReLU1 + Conv1 */
    dispatch_maxpool_bwd(m->dP1, m->Idx1, m->dA1, b, C1_H, C1_W, C1_OUT, threads);
    relu_backward_asm(m->dA1, m->Z1, m->dZ1, n1);

    dispatch_matmul_at_b(m->Col1, m->dZ1, m->dW1, 25, m1, C1_OUT, threads);
    memset(m->db1, 0, C1_OUT * sizeof(float));
    for (int i = 0; i < m1; ++i)
        for (int j = 0; j < C1_OUT; ++j) m->db1[j] += m->dZ1[(size_t)i * C1_OUT + j];

    /* SGD Momentum (ASM SSE) */
    sgd_momentum_asm(m->W4, m->vW4, m->dW4, FC1_OUT * NUM_CLASSES, lr, momentum);
    sgd_momentum_asm(m->b4, m->vb4, m->db4, NUM_CLASSES, lr, momentum);
    sgd_momentum_asm(m->W3, m->vW3, m->dW3, FC1_IN * FC1_OUT, lr, momentum);
    sgd_momentum_asm(m->b3, m->vb3, m->db3, FC1_OUT, lr, momentum);
    sgd_momentum_asm(m->W2, m->vW2, m->dW2, 72 * C2_OUT, lr, momentum);
    sgd_momentum_asm(m->b2, m->vb2, m->db2, C2_OUT, lr, momentum);
    sgd_momentum_asm(m->W1, m->vW1, m->dW1, 25 * C1_OUT, lr, momentum);
    sgd_momentum_asm(m->b1, m->vb1, m->db1, C1_OUT, lr, momentum);

    return loss_sum;
}

static void cnn_evaluate(
    const FashionCNN* m, const Dataset* ds, int eval_b, int threads, double* out_loss, double* out_acc
) {
    float* col1 = alloc_f32((size_t)eval_b * C1_H * C1_W * 25);
    float* z1 = alloc_f32((size_t)eval_b * C1_H * C1_W * C1_OUT);
    float* p1 = alloc_f32((size_t)eval_b * P1_H * P1_W * C1_OUT);
    uint8_t* i1 = (uint8_t*)malloc((size_t)eval_b * P1_H * P1_W * C1_OUT);
    float* col2 = alloc_f32((size_t)eval_b * C2_H * C2_W * 72);
    float* z2 = alloc_f32((size_t)eval_b * C2_H * C2_W * C2_OUT);
    float* p2 = alloc_f32((size_t)eval_b * FC1_IN);
    uint8_t* i2 = (uint8_t*)malloc((size_t)eval_b * FC1_IN);
    float* z3 = alloc_f32((size_t)eval_b * FC1_OUT);
    float* z4 = alloc_f32((size_t)eval_b * NUM_CLASSES);

    double loss_sum = 0.0;
    int correct = 0;
    for (int start = 0; start < ds->count; start += eval_b) {
        int b = ds->count - start;
        if (b > eval_b) b = eval_b;
        const float* xp = ds->images + (size_t)start * 784;

        int m1 = b * C1_H * C1_W;
        im2col_nhwc(xp, col1, b, IMG_H, IMG_W, 1, C1_K, threads);
        dispatch_matmul_add_bias(col1, m->W1, m->b1, z1, m1, 25, C1_OUT, threads);
        relu_forward_asm(z1, z1, (size_t)m1 * C1_OUT);
        dispatch_maxpool_fwd(z1, p1, i1, b, C1_H, C1_W, C1_OUT, threads);

        int m2 = b * C2_H * C2_W;
        im2col_nhwc(p1, col2, b, P1_H, P1_W, C1_OUT, C2_K, threads);
        dispatch_matmul_add_bias(col2, m->W2, m->b2, z2, m2, 72, C2_OUT, threads);
        relu_forward_asm(z2, z2, (size_t)m2 * C2_OUT);
        dispatch_maxpool_fwd(z2, p2, i2, b, C2_H, C2_W, C2_OUT, threads);

        dispatch_matmul_add_bias(p2, m->W3, m->b3, z3, b, FC1_IN, FC1_OUT, threads);
        relu_forward_asm(z3, z3, (size_t)b * FC1_OUT);
        dispatch_matmul_add_bias(z3, m->W4, m->b4, z4, b, FC1_OUT, NUM_CLASSES, threads);

        for (int i = 0; i < b; ++i) {
            const float* zr = z4 + (size_t)i * NUM_CLASSES;
            float mx = zr[0]; int pred = 0;
            for (int j = 1; j < NUM_CLASSES; ++j) if (zr[j] > mx) { mx = zr[j]; pred = j; }
            float probs[NUM_CLASSES], se = 0.0f;
            for (int j = 0; j < NUM_CLASSES; ++j) { probs[j] = expf(zr[j] - mx); se += probs[j]; }
            uint8_t y = ds->labels[start + i];
            if (pred == (int)y) ++correct;
            float py = probs[y] / se;
            if (py < 1e-12f) py = 1e-12f;
            loss_sum += -(double)logf(py);
        }
    }

    free_f32(col1); free_f32(z1); free_f32(p1); free(i1);
    free_f32(col2); free_f32(z2); free_f32(p2); free(i2);
    free_f32(z3); free_f32(z4);
    *out_loss = loss_sum / (double)ds->count;
    *out_acc = (double)correct / (double)ds->count;
}

typedef struct { int epoch; double train_loss, test_loss, test_acc, train_s, eval_s; } EpochRecord;

int main(int argc, char** argv) {
    const char* data_dir = NULL;
    const char* json_out = NULL;
    int epochs = 3, batch_size = 32, train_samples = 20000, threads = 1;
    float lr = 0.02f, momentum = 0.9f;
    uint64_t seed = 42;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--data-dir") == 0 && i + 1 < argc) data_dir = argv[++i];
        else if (strcmp(argv[i], "--epochs") == 0 && i + 1 < argc) epochs = atoi(argv[++i]);
        else if (strcmp(argv[i], "--batch-size") == 0 && i + 1 < argc) batch_size = atoi(argv[++i]);
        else if (strcmp(argv[i], "--train-samples") == 0 && i + 1 < argc) train_samples = atoi(argv[++i]);
        else if (strcmp(argv[i], "--lr") == 0 && i + 1 < argc) lr = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--momentum") == 0 && i + 1 < argc) momentum = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) seed = strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) threads = atoi(argv[++i]);
        else if (strcmp(argv[i], "--json-out") == 0 && i + 1 < argc) json_out = argv[++i];
        else { fprintf(stderr, "Unknown arg: %s\n", argv[i]); return 1; }
    }
    if (!data_dir) { fprintf(stderr, "Missing --data-dir\n"); return 1; }
    if (threads < 1) threads = 1;

#ifdef _OPENMP
    omp_set_num_threads(threads);
    const char* runtime_str = threads > 1
        ? "x86-64 SSE ASM (GAS) + C11 harness (OpenMP 2T)"
        : "x86-64 SSE ASM (GAS) + C11 harness (1T)";
#else
    threads = 1;
    const char* runtime_str = "x86-64 SSE ASM (GAS) + C11 harness (1T)";
#endif

    char p_tr_img[512], p_tr_lbl[512], p_te_img[512], p_te_lbl[512];
    snprintf(p_tr_img, sizeof(p_tr_img), "%s/train-images-idx3-ubyte", data_dir);
    snprintf(p_tr_lbl, sizeof(p_tr_lbl), "%s/train-labels-idx1-ubyte", data_dir);
    snprintf(p_te_img, sizeof(p_te_img), "%s/t10k-images-idx3-ubyte", data_dir);
    snprintf(p_te_lbl, sizeof(p_te_lbl), "%s/t10k-labels-idx1-ubyte", data_dir);

    double t_load0 = now_seconds();
    Dataset train = load_idx_split(p_tr_img, p_tr_lbl);
    Dataset test = load_idx_split(p_te_img, p_te_lbl);
    double load_time_s = now_seconds() - t_load0;
    if (train_samples > 0 && train_samples < train.count) train.count = train_samples;

    SplitMix64 rng = { seed };
    double t_init0 = now_seconds();
    FashionCNN cnn = cnn_create(&rng, batch_size);
    double init_time_s = now_seconds() - t_init0;

    printf("[ASM x86-64 SSE] CNN | %s | threads=%d | epochs=%d | batch_size=%d | lr=%.4g | momentum=%.4g\n",
           runtime_str, threads, epochs, batch_size, lr, momentum);
    fflush(stdout);

    int* indices = (int*)malloc((size_t)train.count * sizeof(int));
    EpochRecord* history = (EpochRecord*)malloc((size_t)epochs * sizeof(EpochRecord));
    double total_train_s = 0.0, total_eval_s = 0.0;

    for (int ep = 1; ep <= epochs; ++ep) {
        double t_ep0 = now_seconds();
        sm64_shuffle(&rng, indices, train.count);
        double loss_sum = 0.0;
        for (int start = 0; start < train.count; start += batch_size) {
            int b = train.count - start;
            if (b > batch_size) b = batch_size;
            loss_sum += cnn_train_batch(&cnn, &train, indices + start, b, lr, momentum, threads);
        }
        double ep_train_s = now_seconds() - t_ep0;
        total_train_s += ep_train_s;

        double t_ev0 = now_seconds();
        double test_loss = 0.0, test_acc = 0.0;
        cnn_evaluate(&cnn, &test, 32, threads, &test_loss, &test_acc);
        double ep_eval_s = now_seconds() - t_ev0;
        total_eval_s += ep_eval_s;

        double train_loss = loss_sum / (double)train.count;
        history[ep - 1] = (EpochRecord){ ep, train_loss, test_loss, test_acc, ep_train_s, ep_eval_s };
        printf("  Epoch %2d/%d | train_loss=%.4f | test_loss=%.4f | test_acc=%.2f%% | train=%.3fs | eval=%.3fs\n",
               ep, epochs, train_loss, test_loss, test_acc * 100.0, ep_train_s, ep_eval_s);
        fflush(stdout);
    }

    double t_inf0 = now_seconds();
    double final_test_loss = 0.0, final_test_acc = 0.0;
    for (int pass = 0; pass < 3; ++pass) cnn_evaluate(&cnn, &test, 32, threads, &final_test_loss, &final_test_acc);
    double inference_10k_s = (now_seconds() - t_inf0) / 3.0;
    double train_ips = ((double)train.count * epochs) / total_train_s;
    double infer_ips = (double)test.count / inference_10k_s;

    printf("[ASM x86-64 SSE] Done | total_train=%.3fs (%.0f img/s) | infer_10k=%.1fms | final_acc=%.2f%%\n",
           total_train_s, train_ips, inference_10k_s * 1000.0, final_test_acc * 100.0);

    if (json_out) {
        FILE* out = fopen(json_out, "w");
        if (!out) return 1;
        fprintf(out, "{\n");
        fprintf(out, "  \"language\": \"ASM (x86-64 SSE)\",\n");
        fprintf(out, "  \"runtime\": \"%s\",\n", runtime_str);
        fprintf(out, "  \"threads\": %d,\n", threads);
        fprintf(out, "  \"epochs\": %d,\n", epochs);
        fprintf(out, "  \"batch_size\": %d,\n", batch_size);
        fprintf(out, "  \"lr\": %.8f,\n", lr);
        fprintf(out, "  \"momentum\": %.8f,\n", momentum);
        fprintf(out, "  \"seed\": %llu,\n", (unsigned long long)seed);
        fprintf(out, "  \"load_time_s\": %.8f,\n", load_time_s);
        fprintf(out, "  \"init_time_s\": %.8f,\n", init_time_s);
        fprintf(out, "  \"total_train_time_s\": %.8f,\n", total_train_s);
        fprintf(out, "  \"total_eval_time_s\": %.8f,\n", total_eval_s);
        fprintf(out, "  \"avg_epoch_train_s\": %.8f,\n", total_train_s / (double)epochs);
        fprintf(out, "  \"train_samples_per_sec\": %.8f,\n", train_ips);
        fprintf(out, "  \"inference_10k_s\": %.8f,\n", inference_10k_s);
        fprintf(out, "  \"inference_samples_per_sec\": %.8f,\n", infer_ips);
        fprintf(out, "  \"final_train_loss\": %.8f,\n", history[epochs - 1].train_loss);
        fprintf(out, "  \"final_test_loss\": %.8f,\n", final_test_loss);
        fprintf(out, "  \"final_test_accuracy\": %.8f,\n", final_test_acc);
        fprintf(out, "  \"history\": [\n");
        for (int i = 0; i < epochs; ++i) {
            EpochRecord* h = &history[i];
            fprintf(out,
                    "    {\"epoch\": %d, \"train_loss\": %.8f, \"test_loss\": %.8f, "
                    "\"test_accuracy\": %.8f, \"train_time_s\": %.8f, \"eval_time_s\": %.8f}%s\n",
                    h->epoch, h->train_loss, h->test_loss, h->test_acc, h->train_s, h->eval_s,
                    (i + 1 < epochs) ? "," : "");
        }
        fprintf(out, "  ]\n}\n");
        fclose(out);
    }

    free(indices); free(history);
    cnn_destroy(&cnn);
    free_f32(train.images); free(train.labels);
    free_f32(test.images); free(test.labels);
    return 0;
}
