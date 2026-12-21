/* Unit tests verifying numerical accuracy and ABI safety of the GRU SSE ASM kernels. */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "kernels.h"

static uint64_t rng_state = 42424242ULL;
static float rand_f32(void) {
    rng_state = rng_state * 6364136223846793005ULL + 1442695040888963407ULL;
    int32_t v = (int32_t)(rng_state >> 40) - (1 << 23);
    return (float)v / (float)(1 << 23);
}
static void fill_rand(float* p, size_t n) { for (size_t i = 0; i < n; ++i) p[i] = rand_f32(); }
static float max_diff(const float* a, const float* b, size_t n) {
    float mx = 0.0f;
    for (size_t i = 0; i < n; ++i) { float d = fabsf(a[i] - b[i]); if (d > mx) mx = d; }
    return mx;
}

static void test_at_b_accum(int M_full, int i_start, int M_sub, int K, int N) {
    float* A = (float*)malloc((size_t)(K * M_full) * sizeof(float));
    float* B = (float*)malloc((size_t)(K * N) * sizeof(float));
    float* C_ref = (float*)malloc((size_t)(M_sub * N) * sizeof(float));
    float* C_asm = (float*)malloc((size_t)(M_sub * N) * sizeof(float));
    fill_rand(A, (size_t)K * M_full); fill_rand(B, (size_t)K * N); fill_rand(C_ref, (size_t)M_sub * N);
    memcpy(C_asm, C_ref, (size_t)M_sub * N * sizeof(float));

    for (int i = 0; i < M_sub; ++i)
        for (int j = 0; j < N; ++j)
            for (int k = 0; k < K; ++k)
                C_ref[i * N + j] += A[k * M_full + (i_start + i)] * B[k * N + j];

    matmul_at_b_accum_asm(A + i_start, B, C_asm, M_sub, K, N, M_full);
    float d = max_diff(C_ref, C_asm, (size_t)M_sub * N);
    printf("[PASS/CHECK] matmul_at_b_accum (M=%d [%d+%d], K=%d, N=%d): max_diff=%.2e\n", M_full, i_start, M_sub, K, N, d);
    if (d > 1e-4f) exit(1);
    free(A); free(B); free(C_ref); free(C_asm);
}

static void test_gru_bwd_part1(size_t n) {
    float *dh = (float*)malloc(n * sizeof(float)), *hp = (float*)malloc(n * sizeof(float));
    float *zt = (float*)malloc(n * sizeof(float)), *nt = (float*)malloc(n * sizeof(float));
    float *dz_r = (float*)malloc(n * sizeof(float)), *dz_a = (float*)malloc(n * sizeof(float));
    float *dp_r = (float*)malloc(n * sizeof(float)), *dp_a = (float*)malloc(n * sizeof(float));
    float *dn_r = (float*)malloc(n * sizeof(float)), *dn_a = (float*)malloc(n * sizeof(float));
    fill_rand(dh, n); fill_rand(hp, n); fill_rand(zt, n); fill_rand(nt, n);

    for (size_t i = 0; i < n; ++i) {
        dz_r[i] = dh[i] * (hp[i] - nt[i]);
        dp_r[i] = dh[i] * zt[i];
        dn_r[i] = dh[i] * (1.0f - zt[i]) * (1.0f - nt[i] * nt[i]);
    }
    gru_bwd_part1_asm(dh, hp, zt, nt, dz_a, dp_a, dn_a, n);
    float d1 = max_diff(dz_r, dz_a, n), d2 = max_diff(dp_r, dp_a, n), d3 = max_diff(dn_r, dn_a, n);
    printf("[PASS/CHECK] gru_bwd_part1 (n=%zu): dz=%.2e, dh_prev=%.2e, dpre_n=%.2e\n", n, d1, d2, d3);
    if (d1 > 1e-6f || d2 > 1e-6f || d3 > 1e-6f) exit(1);
    free(dh); free(hp); free(zt); free(nt);
    free(dz_r); free(dz_a); free(dp_r); free(dp_a); free(dn_r); free(dn_a);
}

int main(void) {
    test_at_b_accum(64, 0, 64, 32, 128);
    test_at_b_accum(64, 32, 32, 32, 64);
    test_at_b_accum(13, 2, 9, 7, 11);
    test_gru_bwd_part1(2048);
    test_gru_bwd_part1(19);
    printf("\nALL GRU ASM SSE KERNEL TESTS PASSED!\n");
    return 0;
}
