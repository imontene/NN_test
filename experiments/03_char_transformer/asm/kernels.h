#ifndef CHAR_GPT_ASM_KERNELS_H
#define CHAR_GPT_ASM_KERNELS_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* 4x8 SSE register-blocked GEMM kernels */
void matmul_add_bias_asm(const float* A, const float* B, const float* bias, float* C, int M, int K, int N);
void matmul_at_b_asm(const float* A_sub, const float* B, float* C_sub, int M_sub, int K, int N, int A_stride);
void matmul_a_bt_asm(const float* A, const float* B, float* C, int M, int K, int N);

/* Transformer-specific SSE2 kernels */
/* Vector residual add: dst[i] += src[i] */
void vec_add_asm(float* dst, const float* src, size_t n);

/* LayerNorm forward for D multiple of 4 (D=64): writes Y, optional xhat_out, optional rstd_out */
void layernorm_forward_asm(
    const float* X,
    const float* gamma,
    const float* beta,
    float* Y,
    float* xhat_out,
    float* rstd_out,
    int rows,
    int D
);

/* Vectorized AdamW parameter update in SSE2 (sqrtps / divps):
 * m = b1*m + (1-b1)*g; v = b2*v + (1-b2)*g^2;
 * p -= lr * ((m * bc1_inv) / (sqrt(v * bc2_inv) + eps) + wd * p)
 */
void adamw_step_asm(
    float* param,
    float* m,
    float* v,
    const float* grad,
    size_t n,
    float lr,
    float wd,
    float bc1_inv,
    float bc2_inv
);

#ifdef __cplusplus
}
#endif

#endif /* CHAR_GPT_ASM_KERNELS_H */
