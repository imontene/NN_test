#ifndef FASHION_CNN_ASM_KERNELS_H
#define FASHION_CNN_ASM_KERNELS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Dense GEMM micro-kernels (4x8 SSE register-blocked) */
void matmul_add_bias_asm(const float* A, const float* B, const float* bias, float* C, int M, int K, int N);
void matmul_at_b_asm(const float* A_sub, const float* B, float* C_sub, int M_sub, int K, int N, int A_stride);
void matmul_a_bt_asm(const float* A, const float* B, float* C, int M, int K, int N);

/* Elementwise SSE kernels */
void relu_forward_asm(const float* Z, float* A, size_t n);
void relu_backward_asm(const float* dA, const float* Z, float* dZ, size_t n);
void sgd_momentum_asm(float* param, float* vel, const float* grad, size_t n, float lr, float momentum);

/* CNN-specific SSE kernels (per-image, NHWC) */
/* Branchless 2x2 MaxPool forward for C multiple of 4 (C=8, C=16): exact '>' tie-breaking 0,1,2,3 */
void maxpool2x2_forward_c4_asm(const float* x_img, float* y_img, uint8_t* idx_img, int H, int W, int C);

/* Vectorized col2im for 3x3 valid conv with C_in = 8 (2 xmm vectors per tap); expects dX_img pre-zeroed */
void col2im_3x3_c8_accum_asm(const float* dcol_img, float* dx_img, int Ho, int Wo);

#ifdef __cplusplus
}
#endif

#endif /* FASHION_CNN_ASM_KERNELS_H */
