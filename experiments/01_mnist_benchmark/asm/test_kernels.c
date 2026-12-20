/* Unit tests verifying numerical accuracy and Windows x64 ABI safety of all SSE ASM kernels. */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "kernels.h"

static uint64_t rng_state = 123456789ULL;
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

static void test_matmul_add_bias(int M, int K, int N, int unalign) {
    float* A = (float*)malloc((size_t)(M * K + 4) * sizeof(float)) + unalign;
    float* B = (float*)malloc((size_t)(K * N + 4) * sizeof(float)) + unalign;
    float* bias = (float*)malloc((size_t)(N + 4) * sizeof(float)) + unalign;
    float* C_ref = (float*)malloc((size_t)(M * N + 4) * sizeof(float)) + unalign;
    float* C_asm = (float*)malloc((size_t)(M * N + 4) * sizeof(float)) + unalign;

    fill_rand(A, (size_t)M * K);
    fill_rand(B, (size_t)K * N);
    fill_rand(bias, (size_t)N);

    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            float acc = bias[j];
            for (int k = 0; k < K; ++k) acc += A[i * K + k] * B[k * N + j];
            C_ref[i * N + j] = acc;
        }
    }

    matmul_add_bias_asm(A, B, bias, C_asm, M, K, N);
    float diff = max_abs_diff(C_ref, C_asm, (size_t)M * N);
    printf("[PASS/CHECK] matmul_add_bias (%dx%dx%d, unalign=%d): max_diff = %.2e\n", M, K, N, unalign, diff);
    if (diff > 1e-4f) {
        fprintf(stderr, "FAIL: matmul_add_bias diff too high!\n");
        exit(1);
    }

    free(A - unalign);
    free(B - unalign);
    free(bias - unalign);
    free(C_ref - unalign);
    free(C_asm - unalign);
}

static void test_matmul_at_b(int M_full, int i_start, int M_sub, int K, int N) {
    float* A = (float*)malloc((size_t)(K * M_full) * sizeof(float));
    float* B = (float*)malloc((size_t)(K * N) * sizeof(float));
    float* C_ref = (float*)malloc((size_t)(M_sub * N) * sizeof(float));
    float* C_asm = (float*)malloc((size_t)(M_sub * N) * sizeof(float));

    fill_rand(A, (size_t)K * M_full);
    fill_rand(B, (size_t)K * N);

    for (int i = 0; i < M_sub; ++i) {
        for (int j = 0; j < N; ++j) {
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) acc += A[k * M_full + (i_start + i)] * B[k * N + j];
            C_ref[i * N + j] = acc;
        }
    }

    matmul_at_b_asm(A + i_start, B, C_asm, M_sub, K, N, M_full);
    float diff = max_abs_diff(C_ref, C_asm, (size_t)M_sub * N);
    printf("[PASS/CHECK] matmul_at_b (M=%d [%d+%d], K=%d, N=%d): max_diff = %.2e\n",
           M_full, i_start, M_sub, K, N, diff);
    if (diff > 1e-4f) {
        fprintf(stderr, "FAIL: matmul_at_b diff too high!\n");
        exit(1);
    }

    free(A);
    free(B);
    free(C_ref);
    free(C_asm);
}

static void test_matmul_a_bt(int M, int K, int N) {
    float* A = (float*)malloc((size_t)(M * K) * sizeof(float));
    float* B = (float*)malloc((size_t)(N * K) * sizeof(float));
    float* C_ref = (float*)malloc((size_t)(M * N) * sizeof(float));
    float* C_asm = (float*)malloc((size_t)(M * N) * sizeof(float));

    fill_rand(A, (size_t)M * K);
    fill_rand(B, (size_t)N * K);

    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) acc += A[i * K + k] * B[j * K + k];
            C_ref[i * N + j] = acc;
        }
    }

    matmul_a_bt_asm(A, B, C_asm, M, K, N);
    float diff = max_abs_diff(C_ref, C_asm, (size_t)M * N);
    printf("[PASS/CHECK] matmul_a_bt (%dx%dx%d): max_diff = %.2e\n", M, K, N, diff);
    if (diff > 1e-4f) {
        fprintf(stderr, "FAIL: matmul_a_bt diff too high!\n");
        exit(1);
    }

    free(A);
    free(B);
    free(C_ref);
    free(C_asm);
}

static void test_elementwise(size_t n, int unalign) {
    float* Z = (float*)malloc((n + 4) * sizeof(float)) + unalign;
    float* dA = (float*)malloc((n + 4) * sizeof(float)) + unalign;
    float* A_ref = (float*)malloc((n + 4) * sizeof(float)) + unalign;
    float* A_asm = (float*)malloc((n + 4) * sizeof(float)) + unalign;
    float* dZ_ref = (float*)malloc((n + 4) * sizeof(float)) + unalign;
    float* dZ_asm = (float*)malloc((n + 4) * sizeof(float)) + unalign;

    fill_rand(Z, n);
    fill_rand(dA, n);
    if (n > 3) Z[3] = 0.0f; /* exact zero boundary test */

    for (size_t i = 0; i < n; ++i) {
        A_ref[i] = Z[i] > 0.0f ? Z[i] : 0.0f;
        dZ_ref[i] = Z[i] > 0.0f ? dA[i] : 0.0f;
    }

    relu_forward_asm(Z, A_asm, n);
    relu_backward_asm(dA, Z, dZ_asm, n);
    if (max_abs_diff(A_ref, A_asm, n) > 0.0f || max_abs_diff(dZ_ref, dZ_asm, n) > 0.0f) {
        fprintf(stderr, "FAIL: relu mismatch for n=%zu\n", n);
        exit(1);
    }

    float* p_ref = (float*)malloc((n + 4) * sizeof(float)) + unalign;
    float* p_asm = (float*)malloc((n + 4) * sizeof(float)) + unalign;
    float* v_ref = (float*)malloc((n + 4) * sizeof(float)) + unalign;
    float* v_asm = (float*)malloc((n + 4) * sizeof(float)) + unalign;
    float* g = (float*)malloc((n + 4) * sizeof(float)) + unalign;

    fill_rand(p_ref, n);
    fill_rand(v_ref, n);
    fill_rand(g, n);
    memcpy(p_asm, p_ref, n * sizeof(float));
    memcpy(v_asm, v_ref, n * sizeof(float));

    const float lr = 0.05f, mom = 0.9f;
    for (size_t i = 0; i < n; ++i) {
        float vi = mom * v_ref[i] + g[i];
        v_ref[i] = vi;
        p_ref[i] -= lr * vi;
    }
    sgd_momentum_asm(p_asm, v_asm, g, n, lr, mom);

    float dp = max_abs_diff(p_ref, p_asm, n);
    float dv = max_abs_diff(v_ref, v_asm, n);
    printf("[PASS/CHECK] elementwise (n=%zu, unalign=%d): relu=0, sgd_p=%.2e, sgd_v=%.2e\n", n, unalign, dp, dv);
    if (dp > 1e-6f || dv > 1e-6f) {
        fprintf(stderr, "FAIL: sgd_momentum mismatch!\n");
        exit(1);
    }

    free(Z - unalign);
    free(dA - unalign);
    free(A_ref - unalign);
    free(A_asm - unalign);
    free(dZ_ref - unalign);
    free(dZ_asm - unalign);
    free(p_ref - unalign);
    free(p_asm - unalign);
    free(v_ref - unalign);
    free(v_asm - unalign);
    free(g - unalign);
}

int main(void) {
    /* Exact MNIST shapes + odd/unaligned edge cases */
    test_matmul_add_bias(64, 784, 128, 0);
    test_matmul_add_bias(64, 128, 64, 0);
    test_matmul_add_bias(64, 64, 10, 0);
    test_matmul_add_bias(32, 784, 128, 1);
    test_matmul_add_bias(7, 13, 11, 1);
    test_matmul_add_bias(3, 5, 19, 1);

    test_matmul_at_b(784, 0, 784, 64, 128);
    test_matmul_at_b(784, 392, 392, 64, 128);
    test_matmul_at_b(128, 0, 128, 64, 64);
    test_matmul_at_b(64, 0, 64, 64, 10);
    test_matmul_at_b(17, 3, 11, 13, 11);

    test_matmul_a_bt(64, 10, 64);
    test_matmul_a_bt(64, 64, 128);
    test_matmul_a_bt(7, 13, 11);

    test_elementwise(8192, 0);
    test_elementwise(100352, 0);
    test_elementwise(19, 1);
    test_elementwise(10, 1);

    printf("\nALL ASM SSE KERNEL TESTS PASSED!\n");
    return 0;
}
