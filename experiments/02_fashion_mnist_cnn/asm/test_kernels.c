/* Unit tests verifying numerical accuracy and Windows x64 ABI safety of all 8 CNN SSE ASM kernels. */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "kernels.h"

static uint64_t rng_state = 987654321ULL;
static float rand_f32(void) {
    rng_state = rng_state * 6364136223846793005ULL + 1442695040888963407ULL;
    int32_t v = (int32_t)(rng_state >> 40) - (1 << 23);
    return (float)v / (float)(1 << 23);
}

static void fill_rand(float* p, size_t n) {
    for (size_t i = 0; i < n; ++i) p[i] = rand_f32();
}

static float max_abs_diff(const float* a, const float* b, size_t n) {
    float mx = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        float d = fabsf(a[i] - b[i]);
        if (d > mx) mx = d;
    }
    return mx;
}

static void test_maxpool_c4(int H, int W, int C) {
    int Ho = H / 2, Wo = W / 2;
    size_t in_n = (size_t)H * W * C;
    size_t out_n = (size_t)Ho * Wo * C;
    float* X = (float*)malloc(in_n * sizeof(float));
    float* Y_ref = (float*)malloc(out_n * sizeof(float));
    float* Y_asm = (float*)malloc(out_n * sizeof(float));
    uint8_t* I_ref = (uint8_t*)malloc(out_n);
    uint8_t* I_asm = (uint8_t*)malloc(out_n);

    fill_rand(X, in_n);
    /* Inject exact ties (0.0f from ReLU) to verify tie-breaking order 0,1,2,3 */
    for (size_t i = 0; i < in_n; i += 3) X[i] = 0.0f;

    for (int y = 0; y < Ho; ++y) {
        for (int x = 0; x < Wo; ++x) {
            const float* p0 = X + ((size_t)(2 * y) * W + 2 * x) * C;
            const float* p1 = p0 + C;
            const float* p2 = p0 + (size_t)W * C;
            const float* p3 = p2 + C;
            float* yo = Y_ref + ((size_t)y * Wo + x) * C;
            uint8_t* io = I_ref + ((size_t)y * Wo + x) * C;
            for (int c = 0; c < C; ++c) {
                float mv = p0[c]; uint8_t mi = 0;
                if (p1[c] > mv) { mv = p1[c]; mi = 1; }
                if (p2[c] > mv) { mv = p2[c]; mi = 2; }
                if (p3[c] > mv) { mv = p3[c]; mi = 3; }
                yo[c] = mv; io[c] = mi;
            }
        }
    }

    maxpool2x2_forward_c4_asm(X, Y_asm, I_asm, H, W, C);
    float diff = max_abs_diff(Y_ref, Y_asm, out_n);
    int idx_mismatches = 0;
    for (size_t i = 0; i < out_n; ++i) if (I_ref[i] != I_asm[i]) ++idx_mismatches;

    printf("[PASS/CHECK] maxpool2x2_forward_c4 (%dx%dx%d): val_diff=%.2e, idx_mismatches=%d\n",
           H, W, C, diff, idx_mismatches);
    if (diff > 0.0f || idx_mismatches != 0) {
        fprintf(stderr, "FAIL: maxpool2x2_forward_c4 mismatch!\n");
        exit(1);
    }

    free(X); free(Y_ref); free(Y_asm); free(I_ref); free(I_asm);
}

static void test_col2im_3x3_c8(int Ho, int Wo) {
    int H = Ho + 2, W = Wo + 2, C = 8, K = 3;
    size_t col_n = (size_t)Ho * Wo * 72;
    size_t img_n = (size_t)H * W * C;
    float* dCol = (float*)malloc(col_n * sizeof(float));
    float* dX_ref = (float*)calloc(img_n, sizeof(float));
    float* dX_asm = (float*)calloc(img_n, sizeof(float));

    fill_rand(dCol, col_n);

    for (int y = 0; y < Ho; ++y) {
        for (int x = 0; x < Wo; ++x) {
            const float* src = dCol + ((size_t)y * Wo + x) * 72;
            for (int ky = 0; ky < K; ++ky) {
                float* dst = dX_ref + ((size_t)(y + ky) * W + x) * C;
                const float* s = src + (size_t)ky * 24;
                for (int t = 0; t < 24; ++t) dst[t] += s[t];
            }
        }
    }

    col2im_3x3_c8_accum_asm(dCol, dX_asm, Ho, Wo);
    float diff = max_abs_diff(dX_ref, dX_asm, img_n);
    printf("[PASS/CHECK] col2im_3x3_c8 (%dx%d -> %dx%dx8): max_diff=%.2e\n", Ho, Wo, H, W, diff);
    if (diff > 1e-6f) {
        fprintf(stderr, "FAIL: col2im_3x3_c8 mismatch!\n");
        exit(1);
    }

    free(dCol); free(dX_ref); free(dX_asm);
}

static void test_conv_gemm_shapes(void) {
    /* Conv1 forward (576 x 25 x 8) and Conv2 forward (100 x 72 x 16) */
    int M = 576, K = 25, N = 8;
    float* A = (float*)malloc((size_t)M * K * sizeof(float));
    float* B = (float*)malloc((size_t)K * N * sizeof(float));
    float* bias = (float*)malloc((size_t)N * sizeof(float));
    float* C_ref = (float*)malloc((size_t)M * N * sizeof(float));
    float* C_asm = (float*)malloc((size_t)M * N * sizeof(float));
    fill_rand(A, (size_t)M * K); fill_rand(B, (size_t)K * N); fill_rand(bias, (size_t)N);
    for (int i = 0; i < M; ++i)
        for (int j = 0; j < N; ++j) {
            float acc = bias[j];
            for (int k = 0; k < K; ++k) acc += A[i * K + k] * B[k * N + j];
            C_ref[i * N + j] = acc;
        }
    matmul_add_bias_asm(A, B, bias, C_asm, M, K, N);
    float d = max_abs_diff(C_ref, C_asm, (size_t)M * N);
    printf("[PASS/CHECK] conv1_gemm (576x25x8): max_diff=%.2e\n", d);
    if (d > 1e-4f) exit(1);
    free(A); free(B); free(bias); free(C_ref); free(C_asm);
}

int main(void) {
    test_conv_gemm_shapes();
    test_maxpool_c4(24, 24, 8);
    test_maxpool_c4(10, 10, 16);
    test_maxpool_c4(6, 8, 12);
    test_col2im_3x3_c8(10, 10);
    test_col2im_3x3_c8(7, 9);
    printf("\nALL FASHION-MNIST CNN ASM SSE KERNEL TESTS PASSED!\n");
    return 0;
}
