#ifndef MNIST_ASM_KERNELS_H
#define MNIST_ASM_KERNELS_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* C(M, N) = A(M, K) * B(K, N) + bias(N) */
void matmul_add_bias_asm(
    const float* A,
    const float* B,
    const float* bias,
    float* C,
    int M,
    int K,
    int N
);

/* C(M_sub, N) = A_sub(K, M_sub)^T * B(K, N), where A has row stride A_stride (in floats) */
void matmul_at_b_asm(
    const float* A_sub,
    const float* B,
    float* C_sub,
    int M_sub,
    int K,
    int N,
    int A_stride
);

/* C(M, N) = A(M, K) * B(N, K)^T */
void matmul_a_bt_asm(
    const float* A,
    const float* B,
    float* C,
    int M,
    int K,
    int N
);

/* A[i] = max(Z[i], 0.0f) */
void relu_forward_asm(const float* Z, float* A, size_t n);

/* dZ[i] = (Z[i] > 0.0f) ? dA[i] : 0.0f */
void relu_backward_asm(const float* dA, const float* Z, float* dZ, size_t n);

/* v[i] = momentum * v[i] + grad[i]; param[i] -= lr * v[i] */
void sgd_momentum_asm(
    float* param,
    float* vel,
    const float* grad,
    size_t n,
    float lr,
    float momentum
);

#ifdef __cplusplus
}
#endif

#endif /* MNIST_ASM_KERNELS_H */
