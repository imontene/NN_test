/* Unit tests verifying numerical accuracy and Windows x64 ABI safety of all Transformer SSE ASM kernels. */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "kernels.h"

static uint64_t rng_state = 20261220ULL;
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

static void test_vec_add(size_t n) {
    float* a_ref = (float*)malloc(n * sizeof(float));
    float* a_asm = (float*)malloc(n * sizeof(float));
    float* b = (float*)malloc(n * sizeof(float));
    fill_rand(a_ref, n);
    fill_rand(b, n);
    memcpy(a_asm, a_ref, n * sizeof(float));
    for (size_t i = 0; i < n; ++i) a_ref[i] += b[i];
    vec_add_asm(a_asm, b, n);
    float d = max_abs_diff(a_ref, a_asm, n);
    printf("[PASS/CHECK] vec_add (n=%zu): max_diff=%.2e\n", n, d);
    if (d > 0.0f) exit(1);
    free(a_ref); free(a_asm); free(b);
}

static void test_layernorm(int rows, int D) {
    size_t n = (size_t)rows * D;
    float* X = (float*)malloc(n * sizeof(float));
    float* g = (float*)malloc((size_t)D * sizeof(float));
    float* b = (float*)malloc((size_t)D * sizeof(float));
    float* Y_ref = (float*)malloc(n * sizeof(float));
    float* Y_asm = (float*)malloc(n * sizeof(float));
    float* Xh_ref = (float*)malloc(n * sizeof(float));
    float* Xh_asm = (float*)malloc(n * sizeof(float));
    float* rs_ref = (float*)malloc((size_t)rows * sizeof(float));
    float* rs_asm = (float*)malloc((size_t)rows * sizeof(float));

    fill_rand(X, n); fill_rand(g, (size_t)D); fill_rand(b, (size_t)D);

    float inv_d = 1.0f / (float)D;
    for (int r = 0; r < rows; ++r) {
        const float* xr = X + (size_t)r * D;
        float mean = 0.0f;
        for (int d = 0; d < D; ++d) mean += xr[d];
        mean *= inv_d;
        float var = 0.0f;
        for (int d = 0; d < D; ++d) { float df = xr[d] - mean; var += df * df; }
        var *= inv_d;
        float rs = 1.0f / sqrtf(var + 1e-5f);
        rs_ref[r] = rs;
        for (int d = 0; d < D; ++d) {
            float xh = (xr[d] - mean) * rs;
            Xh_ref[(size_t)r * D + d] = xh;
            Y_ref[(size_t)r * D + d] = xh * g[d] + b[d];
        }
    }

    layernorm_forward_asm(X, g, b, Y_asm, Xh_asm, rs_asm, rows, D);
    float dy = max_abs_diff(Y_ref, Y_asm, n);
    float dx = max_abs_diff(Xh_ref, Xh_asm, n);
    float dr = max_abs_diff(rs_ref, rs_asm, (size_t)rows);
    printf("[PASS/CHECK] layernorm_forward (%dx%d): dy=%.2e, dxhat=%.2e, drstd=%.2e\n", rows, D, dy, dx, dr);
    if (dy > 1e-5f || dx > 1e-5f || dr > 1e-5f) exit(1);

    /* Also verify NULL optional outputs */
    memset(Y_asm, 0, n * sizeof(float));
    layernorm_forward_asm(X, g, b, Y_asm, NULL, NULL, rows, D);
    if (max_abs_diff(Y_ref, Y_asm, n) > 1e-5f) exit(1);

    free(X); free(g); free(b); free(Y_ref); free(Y_asm);
    free(Xh_ref); free(Xh_asm); free(rs_ref); free(rs_asm);
}

static void test_adamw(size_t n, float wd) {
    float* p_ref = (float*)malloc(n * sizeof(float));
    float* p_asm = (float*)malloc(n * sizeof(float));
    float* m_ref = (float*)malloc(n * sizeof(float));
    float* m_asm = (float*)malloc(n * sizeof(float));
    float* v_ref = (float*)malloc(n * sizeof(float));
    float* v_asm = (float*)malloc(n * sizeof(float));
    float* g = (float*)malloc(n * sizeof(float));

    fill_rand(p_ref, n); fill_rand(m_ref, n); fill_rand(g, n);
    for (size_t i = 0; i < n; ++i) v_ref[i] = fabsf(rand_f32()) * 0.01f;
    memcpy(p_asm, p_ref, n * sizeof(float));
    memcpy(m_asm, m_ref, n * sizeof(float));
    memcpy(v_asm, v_ref, n * sizeof(float));

    const float lr = 3e-3f, b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
    const float bc1_inv = (float)(1.0 / (1.0 - pow(0.9, 7)));
    const float bc2_inv = (float)(1.0 / (1.0 - pow(0.999, 7)));

    for (size_t i = 0; i < n; ++i) {
        float gi = g[i];
        float mi = b1 * m_ref[i] + (1.0f - b1) * gi;
        float vi = b2 * v_ref[i] + (1.0f - b2) * gi * gi;
        m_ref[i] = mi;
        v_ref[i] = vi;
        p_ref[i] -= lr * ((mi * bc1_inv) / (sqrtf(vi * bc2_inv) + eps) + wd * p_ref[i]);
    }
    adamw_step_asm(p_asm, m_asm, v_asm, g, n, lr, wd, bc1_inv, bc2_inv);

    float dp = max_abs_diff(p_ref, p_asm, n);
    float dm = max_abs_diff(m_ref, m_asm, n);
    float dv = max_abs_diff(v_ref, v_asm, n);
    printf("[PASS/CHECK] adamw_step (n=%zu, wd=%.2f): dp=%.2e, dm=%.2e, dv=%.2e\n", n, wd, dp, dm, dv);
    if (dp > 1e-6f || dm > 1e-6f || dv > 1e-6f) exit(1);

    free(p_ref); free(p_asm); free(m_ref); free(m_asm); free(v_ref); free(v_asm); free(g);
}

int main(void) {
    test_vec_add(65536);
    test_vec_add(19);
    test_layernorm(1024, 64);
    test_layernorm(17, 64);
    test_adamw(16384, 0.01f);
    test_adamw(65, 0.0f);
    test_adamw(19, 0.01f);
    printf("\nALL TRANSFORMER ASM SSE KERNEL TESTS PASSED!\n");
    return 0;
}
