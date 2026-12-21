#ifndef GRU_TS_ASM_KERNELS_H
#define GRU_TS_ASM_KERNELS_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* 4x8 SSE GEMM kernels */
void matmul_add_bias_asm(const float* A, const float* B, const float* bias, float* C, int M, int K, int N);
void matmul_a_bt_asm(const float* A, const float* B, float* C, int M, int K, int N);

/* Accumulating 4x8 SSE GEMM for BPTT weight gradients: C_sub += A_sub^T * B */
void matmul_at_b_accum_asm(
    const float* A_sub,
    const float* B,
    float* C_sub,
    int M_sub,
    int K,
    int N,
    int A_stride
);

/* Fused SSE2 GRU BPTT backward step 1:
 *   dz[i]     = dh_next[i] * (hp[i] - nt[i])
 *   dh_prev[i]= dh_next[i] * zt[i]
 *   dpre_n[i] = dh_next[i] * (1 - zt[i]) * (1 - nt[i]^2)
 */
void gru_bwd_part1_asm(
    const float* dh_next,
    const float* hp,
    const float* zt,
    const float* nt,
    float* dz,
    float* dh_prev,
    float* dpre_n,
    size_t n
);

/* Vectorized residual add and AdamW in SSE2 */
void vec_add_asm(float* dst, const float* src, size_t n);
void adamw_step_asm(
    float* param, float* m, float* v, const float* grad,
    size_t n, float lr, float wd, float bc1_inv, float bc2_inv
);

#ifdef __cplusplus
}
#endif

#endif /* GRU_TS_ASM_KERNELS_H */
