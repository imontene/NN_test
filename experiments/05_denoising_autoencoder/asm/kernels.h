#ifndef DAE_ASM_KERNELS_H
#define DAE_ASM_KERNELS_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* 4x8 SSE2 GEMM kernels */
void matmul_add_bias_asm(const float* A, const float* B, const float* bias, float* C, int M, int K, int N);
void matmul_a_bt_asm(const float* A, const float* B, float* C, int M, int K, int N);
void matmul_at_b_accum_asm(
    const float* A_sub,
    const float* B,
    float* C_sub,
    int M_sub,
    int K,
    int N,
    int A_stride
);

/* Phase 4 Denoising Autoencoder SSE2 kernels */
void dae_relu_forward_asm(float* x, size_t n);
void dae_relu_backward_asm(const float* act, const float* grad_in, float* grad_out, size_t n);
double mse_sigmoid_grad_asm(const float* pred, const float* target, float* dz4, size_t n, float scale);
void bias_grad_sum_asm(const float* dZ, float* db, int M, int N);

/* Vectorized AdamW in SSE2 */
void adamw_step_asm(
    float* param, float* m, float* v, const float* grad,
    size_t n, float lr, float wd, float bc1_inv, float bc2_inv
);

#ifdef __cplusplus
}
#endif

#endif /* DAE_ASM_KERNELS_H */
