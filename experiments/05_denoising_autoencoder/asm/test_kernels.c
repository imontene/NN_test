#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "kernels.h"

static int fail_count = 0;

static void check_tol(const char* name, double diff, double tol) {
    printf("[%s] %s: max_diff=%.2e\n", diff <= tol ? "PASS" : "FAIL", name, diff);
    if (diff > tol) ++fail_count;
}

static void test_relu(size_t n) {
    float* x_asm = (float*)malloc(n * sizeof(float));
    float* x_ref = (float*)malloc(n * sizeof(float));
    float* g_in = (float*)malloc(n * sizeof(float));
    float* g_asm = (float*)malloc(n * sizeof(float));
    float* g_ref = (float*)malloc(n * sizeof(float));
    for (size_t i = 0; i < n; ++i) {
        float v = ((float)((int)(i % 13) - 6)) * 0.25f;
        x_asm[i] = x_ref[i] = v;
        g_in[i] = ((float)((int)(i % 7) - 3)) * 0.3f;
    }
    dae_relu_forward_asm(x_asm, n);
    double d_fwd = 0.0;
    for (size_t i = 0; i < n; ++i) {
        x_ref[i] = x_ref[i] > 0.0f ? x_ref[i] : 0.0f;
        double d = fabs((double)x_asm[i] - (double)x_ref[i]);
        if (d > d_fwd) d_fwd = d;
    }
    dae_relu_backward_asm(x_asm, g_in, g_asm, n);
    double d_bwd = 0.0;
    for (size_t i = 0; i < n; ++i) {
        g_ref[i] = x_ref[i] > 0.0f ? g_in[i] : 0.0f;
        double d = fabs((double)g_asm[i] - (double)g_ref[i]);
        if (d > d_bwd) d_bwd = d;
    }
    char label[96];
    snprintf(label, sizeof(label), "relu_forward_asm (n=%zu)", n);
    check_tol(label, d_fwd, 1e-7);
    snprintf(label, sizeof(label), "relu_backward_asm (n=%zu)", n);
    check_tol(label, d_bwd, 1e-7);
    free(x_asm); free(x_ref); free(g_in); free(g_asm); free(g_ref);
}

static void test_mse_sigmoid_grad(size_t n) {
    float* pred = (float*)malloc(n * sizeof(float));
    float* target = (float*)malloc(n * sizeof(float));
    float* dz_asm = (float*)malloc(n * sizeof(float));
    float* dz_ref = (float*)malloc(n * sizeof(float));
    for (size_t i = 0; i < n; ++i) {
        pred[i] = 0.05f + 0.9f * (float)(i % 19) / 18.0f;
        target[i] = (float)(i % 11) / 10.0f;
    }
    float scale = 2.0f / (float)n;
    double sq_asm = mse_sigmoid_grad_asm(pred, target, dz_asm, n, scale);
    double sq_ref = 0.0, max_dz = 0.0;
    for (size_t i = 0; i < n; ++i) {
        float diff = pred[i] - target[i];
        sq_ref += (double)diff * (double)diff;
        dz_ref[i] = scale * diff * pred[i] * (1.0f - pred[i]);
        double d = fabs((double)dz_asm[i] - (double)dz_ref[i]);
        if (d > max_dz) max_dz = d;
    }
    char label[96];
    snprintf(label, sizeof(label), "mse_sigmoid_grad_asm sq_sum (n=%zu)", n);
    check_tol(label, fabs(sq_asm - sq_ref), 1e-8);
    snprintf(label, sizeof(label), "mse_sigmoid_grad_asm dz (n=%zu)", n);
    check_tol(label, max_dz, 1e-7);
    free(pred); free(target); free(dz_asm); free(dz_ref);
}

static void test_bias_grad_sum(int M, int N) {
    float* dZ = (float*)malloc((size_t)M * N * sizeof(float));
    float* db_asm = (float*)malloc((size_t)N * sizeof(float));
    float* db_ref = (float*)calloc((size_t)N, sizeof(float));
    for (int i = 0; i < M * N; ++i) dZ[i] = ((float)((i % 23) - 11)) * 0.07f;
    bias_grad_sum_asm(dZ, db_asm, M, N);
    for (int i = 0; i < M; ++i)
        for (int j = 0; j < N; ++j)
            db_ref[j] += dZ[i * N + j];
    double max_d = 0.0;
    for (int j = 0; j < N; ++j) {
        double d = fabs((double)db_asm[j] - (double)db_ref[j]);
        if (d > max_d) max_d = d;
    }
    char label[96];
    snprintf(label, sizeof(label), "bias_grad_sum_asm (M=%d, N=%d)", M, N);
    check_tol(label, max_d, 1e-5);
    free(dZ); free(db_asm); free(db_ref);
}

int main(void) {
    test_relu(8192);
    test_relu(23);
    test_mse_sigmoid_grad(64 * 784);
    test_mse_sigmoid_grad(19);
    test_bias_grad_sum(64, 784);
    test_bias_grad_sum(17, 19);
    if (fail_count == 0) {
        printf("\nALL DENOISING AUTOENCODER ASM SSE KERNEL TESTS PASSED!\n");
        return 0;
    }
    printf("\nFAILED %d tests!\n", fail_count);
    return 1;
}
