/*
 * Hand-written x86-64 SSE/SSE2/SSE3 assembly kernels for MNIST MLP
 * Target: Windows x64 ABI (Microsoft x64 calling convention), Intel Core 2 Duo (SSE4.1 max, NO AVX)
 * Assembler: GNU Assembler (GAS) with Intel syntax
 *
 * Register-blocked 4x8 SSE micro-kernels keep 32 C accumulators in xmm8..xmm15
 * across the entire K reduction, reducing B memory traffic by 4x and eliminating
 * intermediate C loads/stores.
 */

.intel_syntax noprefix
.text

/* ============================================================================
 * 1. matmul_add_bias_asm(A, B, bias, C, M, K, N)
 *    Windows x64 args:
 *      rcx = const float* A
 *      rdx = const float* B
 *      r8  = const float* bias
 *      r9  = float* C
 *      [rbp + 48] = int M
 *      [rbp + 56] = int K
 *      [rbp + 64] = int N
 * ============================================================================ */
.globl matmul_add_bias_asm
.def matmul_add_bias_asm; .scl 2; .type 32; .endef
.p2align 4
matmul_add_bias_asm:
    push rbp
    mov  rbp, rsp
    push rbx
    push rdi
    push rsi
    push r12
    push r13
    push r14
    push r15
    sub  rsp, 200                  /* 7*8 + 200 = 256 (16-byte aligned!) */
                                   /* [rsp + 0..159]  = xmm6..xmm15      */
                                   /* [rsp + 160]     = B base           */
                                   /* [rsp + 168]     = bias base        */
                                   /* [rsp + 176]     = K (int64)        */
                                   /* [rsp + 184]     = N (int64)        */
                                   /* [rsp + 192]     = K*4 (A stride)   */
    movaps [rsp +   0], xmm6
    movaps [rsp +  16], xmm7
    movaps [rsp +  32], xmm8
    movaps [rsp +  48], xmm9
    movaps [rsp +  64], xmm10
    movaps [rsp +  80], xmm11
    movaps [rsp +  96], xmm12
    movaps [rsp + 112], xmm13
    movaps [rsp + 128], xmm14
    movaps [rsp + 144], xmm15

    mov  [rsp + 160], rdx          /* B */
    mov  [rsp + 168], r8           /* bias */
    movsxd r10, dword ptr [rbp + 48] /* M */
    movsxd r11, dword ptr [rbp + 56] /* K */
    movsxd r12, dword ptr [rbp + 64] /* N */
    mov  [rsp + 176], r11          /* K */
    mov  [rsp + 184], r12          /* N */
    lea  rax, [r11 * 4]
    mov  [rsp + 192], rax          /* A row stride in bytes = K*4 */

    /* r13 = A row ptr (advances by 4*K*4 per 4-row block, or K*4 in tail)
     * r14 = C row ptr (advances by 4*N*4 per 4-row block, or N*4 in tail)
     * r15 = N*4 (B and C row stride in bytes)
     * r10 = remaining M rows
     */
    mov  r13, rcx                  /* A */
    mov  r14, r9                   /* C */
    lea  r15, [r12 * 4]            /* N*4 */

    test r10, r10
    jle  .Lmm_done

/* ---- Outer loop: 4 rows of A/C at a time ---- */
.Lmm_i4_loop:
    cmp  r10, 4
    jl   .Lmm_i1_loop

    /* Precompute row pointers for A[i+1..i+3] into rbx, rdi, rsi?
     * Even simpler: we advance j across 0..N; inside j-loop we reload A/C row offsets.
     * rcx = j (in elements) */
    xor  rcx, rcx

.Lmm_i4_j8_loop:
    mov  rax, [rsp + 184]          /* N */
    sub  rax, rcx
    cmp  rax, 8
    jl   .Lmm_i4_j4_check

    /* Load bias[j..j+7] into xmm8..xmm15 (all 4 rows start with bias) */
    mov  r8, [rsp + 168]
    movups xmm8,  [r8 + rcx*4]
    movups xmm9,  [r8 + rcx*4 + 16]
    movaps xmm10, xmm8
    movaps xmm11, xmm9
    movaps xmm12, xmm8
    movaps xmm13, xmm9
    movaps xmm14, xmm8
    movaps xmm15, xmm9

    /* Setup pointers for K-loop:
     * rdx = &B[0, j]
     * rax = A row stride (K*4)
     * rbx = &A[i+0, 0]
     * rdi = &A[i+1, 0]
     * rsi = &A[i+2, 0]
     * r8  = &A[i+3, 0]
     * r9  = K counter
     */
    mov  rdx, [rsp + 160]
    lea  rdx, [rdx + rcx*4]
    mov  rax, [rsp + 192]
    mov  rbx, r13
    lea  rdi, [rbx + rax]
    lea  rsi, [rdi + rax]
    lea  r8,  [rsi + rax]
    mov  r9,  [rsp + 176]

    /* Unroll K by 2 when possible to hide load latency on Core 2 Duo */
    mov  r11, r9
    shr  r11, 1
    test r11, r11
    jz   .Lmm_i4_j8_k1

.p2align 4
.Lmm_i4_j8_k2:
    /* --- k step 0 --- */
    movups xmm0, [rdx]
    movups xmm1, [rdx + 16]

    movss  xmm2, [rbx]
    shufps xmm2, xmm2, 0
    movaps xmm3, xmm2
    mulps  xmm2, xmm0
    mulps  xmm3, xmm1
    addps  xmm8, xmm2
    addps  xmm9, xmm3

    movss  xmm4, [rdi]
    shufps xmm4, xmm4, 0
    movaps xmm5, xmm4
    mulps  xmm4, xmm0
    mulps  xmm5, xmm1
    addps  xmm10, xmm4
    addps  xmm11, xmm5

    movss  xmm6, [rsi]
    shufps xmm6, xmm6, 0
    movaps xmm7, xmm6
    mulps  xmm6, xmm0
    mulps  xmm7, xmm1
    addps  xmm12, xmm6
    addps  xmm13, xmm7

    movss  xmm2, [r8]
    shufps xmm2, xmm2, 0
    movaps xmm3, xmm2
    mulps  xmm2, xmm0
    mulps  xmm3, xmm1
    addps  xmm14, xmm2
    addps  xmm15, xmm3

    add  rdx, r15

    /* --- k step 1 --- */
    movups xmm0, [rdx]
    movups xmm1, [rdx + 16]

    movss  xmm2, [rbx + 4]
    shufps xmm2, xmm2, 0
    movaps xmm3, xmm2
    mulps  xmm2, xmm0
    mulps  xmm3, xmm1
    addps  xmm8, xmm2
    addps  xmm9, xmm3

    movss  xmm4, [rdi + 4]
    shufps xmm4, xmm4, 0
    movaps xmm5, xmm4
    mulps  xmm4, xmm0
    mulps  xmm5, xmm1
    addps  xmm10, xmm4
    addps  xmm11, xmm5

    movss  xmm6, [rsi + 4]
    shufps xmm6, xmm6, 0
    movaps xmm7, xmm6
    mulps  xmm6, xmm0
    mulps  xmm7, xmm1
    addps  xmm12, xmm6
    addps  xmm13, xmm7

    movss  xmm2, [r8 + 4]
    shufps xmm2, xmm2, 0
    movaps xmm3, xmm2
    mulps  xmm2, xmm0
    mulps  xmm3, xmm1
    addps  xmm14, xmm2
    addps  xmm15, xmm3

    add  rdx, r15
    add  rbx, 8
    add  rdi, 8
    add  rsi, 8
    add  r8,  8
    dec  r11
    jnz  .Lmm_i4_j8_k2

.Lmm_i4_j8_k1:
    test r9, 1
    jz   .Lmm_i4_j8_store

    movups xmm0, [rdx]
    movups xmm1, [rdx + 16]

    movss  xmm2, [rbx]
    shufps xmm2, xmm2, 0
    movaps xmm3, xmm2
    mulps  xmm2, xmm0
    mulps  xmm3, xmm1
    addps  xmm8, xmm2
    addps  xmm9, xmm3

    movss  xmm4, [rdi]
    shufps xmm4, xmm4, 0
    movaps xmm5, xmm4
    mulps  xmm4, xmm0
    mulps  xmm5, xmm1
    addps  xmm10, xmm4
    addps  xmm11, xmm5

    movss  xmm6, [rsi]
    shufps xmm6, xmm6, 0
    movaps xmm7, xmm6
    mulps  xmm6, xmm0
    mulps  xmm7, xmm1
    addps  xmm12, xmm6
    addps  xmm13, xmm7

    movss  xmm2, [r8]
    shufps xmm2, xmm2, 0
    movaps xmm3, xmm2
    mulps  xmm2, xmm0
    mulps  xmm3, xmm1
    addps  xmm14, xmm2
    addps  xmm15, xmm3

.Lmm_i4_j8_store:
    lea  rax, [r14 + rcx*4]
    movups [rax], xmm8
    movups [rax + 16], xmm9
    add  rax, r15
    movups [rax], xmm10
    movups [rax + 16], xmm11
    add  rax, r15
    movups [rax], xmm12
    movups [rax + 16], xmm13
    add  rax, r15
    movups [rax], xmm14
    movups [rax + 16], xmm15

    add  rcx, 8
    jmp  .Lmm_i4_j8_loop

/* ---- 4 rows x 4 cols tail ---- */
.Lmm_i4_j4_check:
    cmp  rax, 4
    jl   .Lmm_i4_j1_loop

    mov  r8, [rsp + 168]
    movups xmm8, [r8 + rcx*4]
    movaps xmm10, xmm8
    movaps xmm12, xmm8
    movaps xmm14, xmm8

    mov  rdx, [rsp + 160]
    lea  rdx, [rdx + rcx*4]
    mov  rax, [rsp + 192]
    mov  rbx, r13
    lea  rdi, [rbx + rax]
    lea  rsi, [rdi + rax]
    lea  r8,  [rsi + rax]
    mov  r9,  [rsp + 176]
    test r9, r9
    jz   .Lmm_i4_j4_store

.p2align 4
.Lmm_i4_j4_k:
    movups xmm0, [rdx]
    movss  xmm2, [rbx]
    shufps xmm2, xmm2, 0
    mulps  xmm2, xmm0
    addps  xmm8, xmm2

    movss  xmm4, [rdi]
    shufps xmm4, xmm4, 0
    mulps  xmm4, xmm0
    addps  xmm10, xmm4

    movss  xmm6, [rsi]
    shufps xmm6, xmm6, 0
    mulps  xmm6, xmm0
    addps  xmm12, xmm6

    movss  xmm2, [r8]
    shufps xmm2, xmm2, 0
    mulps  xmm2, xmm0
    addps  xmm14, xmm2

    add  rdx, r15
    add  rbx, 4
    add  rdi, 4
    add  rsi, 4
    add  r8,  4
    dec  r9
    jnz  .Lmm_i4_j4_k

.Lmm_i4_j4_store:
    lea  rax, [r14 + rcx*4]
    movups [rax], xmm8
    add  rax, r15
    movups [rax], xmm10
    add  rax, r15
    movups [rax], xmm12
    add  rax, r15
    movups [rax], xmm14
    add  rcx, 4

/* ---- 4 rows x 1 col scalar tail (e.g. cols 8, 9 of N=10) ---- */
.Lmm_i4_j1_loop:
    cmp  rcx, [rsp + 184]
    jge  .Lmm_i4_next

    mov  r8, [rsp + 168]
    movss xmm8, [r8 + rcx*4]
    movss xmm10, xmm8
    movss xmm12, xmm8
    movss xmm14, xmm8

    mov  rdx, [rsp + 160]
    lea  rdx, [rdx + rcx*4]
    mov  rax, [rsp + 192]
    mov  rbx, r13
    lea  rdi, [rbx + rax]
    lea  rsi, [rdi + rax]
    lea  r8,  [rsi + rax]
    mov  r9,  [rsp + 176]
    test r9, r9
    jz   .Lmm_i4_j1_store

.p2align 4
.Lmm_i4_j1_k:
    movss xmm0, [rdx]
    movss xmm2, [rbx]
    mulss xmm2, xmm0
    addss xmm8, xmm2

    movss xmm4, [rdi]
    mulss xmm4, xmm0
    addss xmm10, xmm4

    movss xmm6, [rsi]
    mulss xmm6, xmm0
    addss xmm12, xmm6

    movss xmm2, [r8]
    mulss xmm2, xmm0
    addss xmm14, xmm2

    add  rdx, r15
    add  rbx, 4
    add  rdi, 4
    add  rsi, 4
    add  r8,  4
    dec  r9
    jnz  .Lmm_i4_j1_k

.Lmm_i4_j1_store:
    lea  rax, [r14 + rcx*4]
    movss [rax], xmm8
    add  rax, r15
    movss [rax], xmm10
    add  rax, r15
    movss [rax], xmm12
    add  rax, r15
    movss [rax], xmm14

    inc  rcx
    jmp  .Lmm_i4_j1_loop

.Lmm_i4_next:
    mov  rax, [rsp + 192]
    lea  r13, [r13 + rax*4]        /* A += 4 * K * 4 */
    lea  r14, [r14 + r15*4]        /* C += 4 * N * 4 */
    sub  r10, 4
    jmp  .Lmm_i4_loop

/* ---- Remaining 1..3 rows of M ---- */
.Lmm_i1_loop:
    test r10, r10
    jle  .Lmm_done

    xor  rcx, rcx
.Lmm_i1_j8_loop:
    mov  rax, [rsp + 184]
    sub  rax, rcx
    cmp  rax, 8
    jl   .Lmm_i1_j4_check

    mov  r8, [rsp + 168]
    movups xmm8, [r8 + rcx*4]
    movups xmm9, [r8 + rcx*4 + 16]
    mov  rdx, [rsp + 160]
    lea  rdx, [rdx + rcx*4]
    mov  rbx, r13
    mov  r9,  [rsp + 176]
    test r9, r9
    jz   .Lmm_i1_j8_store
.p2align 4
.Lmm_i1_j8_k:
    movups xmm0, [rdx]
    movups xmm1, [rdx + 16]
    movss  xmm2, [rbx]
    shufps xmm2, xmm2, 0
    movaps xmm3, xmm2
    mulps  xmm2, xmm0
    mulps  xmm3, xmm1
    addps  xmm8, xmm2
    addps  xmm9, xmm3
    add  rdx, r15
    add  rbx, 4
    dec  r9
    jnz  .Lmm_i1_j8_k
.Lmm_i1_j8_store:
    movups [r14 + rcx*4], xmm8
    movups [r14 + rcx*4 + 16], xmm9
    add  rcx, 8
    jmp  .Lmm_i1_j8_loop

.Lmm_i1_j4_check:
    cmp  rax, 4
    jl   .Lmm_i1_j1_loop
    mov  r8, [rsp + 168]
    movups xmm8, [r8 + rcx*4]
    mov  rdx, [rsp + 160]
    lea  rdx, [rdx + rcx*4]
    mov  rbx, r13
    mov  r9,  [rsp + 176]
    test r9, r9
    jz   .Lmm_i1_j4_store
.Lmm_i1_j4_k:
    movups xmm0, [rdx]
    movss  xmm2, [rbx]
    shufps xmm2, xmm2, 0
    mulps  xmm2, xmm0
    addps  xmm8, xmm2
    add  rdx, r15
    add  rbx, 4
    dec  r9
    jnz  .Lmm_i1_j4_k
.Lmm_i1_j4_store:
    movups [r14 + rcx*4], xmm8
    add  rcx, 4

.Lmm_i1_j1_loop:
    cmp  rcx, [rsp + 184]
    jge  .Lmm_i1_next
    mov  r8, [rsp + 168]
    movss xmm8, [r8 + rcx*4]
    mov  rdx, [rsp + 160]
    lea  rdx, [rdx + rcx*4]
    mov  rbx, r13
    mov  r9,  [rsp + 176]
    test r9, r9
    jz   .Lmm_i1_j1_store
.Lmm_i1_j1_k:
    movss xmm0, [rdx]
    mulss xmm0, [rbx]
    addss xmm8, xmm0
    add  rdx, r15
    add  rbx, 4
    dec  r9
    jnz  .Lmm_i1_j1_k
.Lmm_i1_j1_store:
    movss [r14 + rcx*4], xmm8
    inc  rcx
    jmp  .Lmm_i1_j1_loop

.Lmm_i1_next:
    add  r13, [rsp + 192]
    add  r14, r15
    dec  r10
    jmp  .Lmm_i1_loop

.Lmm_done:
    movaps xmm6,  [rsp +   0]
    movaps xmm7,  [rsp +  16]
    movaps xmm8,  [rsp +  32]
    movaps xmm9,  [rsp +  48]
    movaps xmm10, [rsp +  64]
    movaps xmm11, [rsp +  80]
    movaps xmm12, [rsp +  96]
    movaps xmm13, [rsp + 112]
    movaps xmm14, [rsp + 128]
    movaps xmm15, [rsp + 144]
    add  rsp, 200
    pop  r15
    pop  r14
    pop  r13
    pop  r12
    pop  rsi
    pop  rdi
    pop  rbx
    pop  rbp
    ret


/* ============================================================================
 * 2. matmul_at_b_asm(A_sub, B, C_sub, M_sub, K, N, A_stride)
 *    Computes C_sub(M_sub, N) = A_sub(K, M_sub)^T * B(K, N)
 *    Windows x64 args:
 *      rcx = const float* A_sub (starts at A[0, i_start])
 *      rdx = const float* B     (shape K x N)
 *      r8  = float* C_sub       (starts at C[i_start, 0])
 *      r9d = int M_sub          (number of rows i to compute)
 *      [rbp + 48] = int K
 *      [rbp + 56] = int N
 *      [rbp + 64] = int A_stride (full M of A, in floats)
 *
 *    In the 4x8 micro-kernel, A[k, i..i+3] are 4 CONTIGUOUS floats loaded
 *    in a single `movups` and unpacked via `shufps`!
 * ============================================================================ */
.globl matmul_at_b_asm
.def matmul_at_b_asm; .scl 2; .type 32; .endef
.p2align 4
matmul_at_b_asm:
    push rbp
    mov  rbp, rsp
    push rbx
    push rdi
    push rsi
    push r12
    push r13
    push r14
    push r15
    sub  rsp, 200
    movaps [rsp +   0], xmm6
    movaps [rsp +  16], xmm7
    movaps [rsp +  32], xmm8
    movaps [rsp +  48], xmm9
    movaps [rsp +  64], xmm10
    movaps [rsp +  80], xmm11
    movaps [rsp +  96], xmm12
    movaps [rsp + 112], xmm13
    movaps [rsp + 128], xmm14
    movaps [rsp + 144], xmm15

    mov  [rsp + 160], rdx          /* B base */
    movsxd r10, r9d                /* remaining M_sub */
    movsxd r11, dword ptr [rbp + 48] /* K */
    movsxd r12, dword ptr [rbp + 56] /* N */
    movsxd rax, dword ptr [rbp + 64] /* A_stride */
    mov  [rsp + 176], r11          /* K */
    mov  [rsp + 184], r12          /* N */
    shl  rax, 2                    /* A_stride * 4 (bytes per k-step in A) */
    mov  [rsp + 192], rax

    mov  r13, rcx                  /* current A_col_ptr (&A[0, i]) */
    mov  r14, r8                   /* current C_row_ptr (&C[i, 0]) */
    lea  r15, [r12 * 4]            /* N*4 (bytes per k-step in B and row in C) */
    mov  rsi, rax                  /* rsi = A_stride * 4 */

    test r10, r10
    jle  .Latb_done

.Latb_i4_loop:
    cmp  r10, 4
    jl   .Latb_i1_loop

    xor  rcx, rcx                  /* j = 0 */

.Latb_i4_j8_loop:
    mov  rax, [rsp + 184]          /* N */
    sub  rax, rcx
    cmp  rax, 8
    jl   .Latb_i4_j4_check

    xorps xmm8,  xmm8
    xorps xmm9,  xmm9
    xorps xmm10, xmm10
    xorps xmm11, xmm11
    xorps xmm12, xmm12
    xorps xmm13, xmm13
    xorps xmm14, xmm14
    xorps xmm15, xmm15

    mov  rbx, r13                  /* &A[0, i] */
    mov  rdx, [rsp + 160]
    lea  rdx, [rdx + rcx*4]        /* &B[0, j] */
    mov  r9,  [rsp + 176]          /* K */

    mov  r11, r9
    shr  r11, 1
    test r11, r11
    jz   .Latb_i4_j8_k1

.p2align 4
.Latb_i4_j8_k2:
    /* --- k step 0 --- */
    movups xmm0, [rdx]             /* B[k, j..j+3] */
    movups xmm1, [rdx + 16]        /* B[k, j+4..j+7] */
    movups xmm2, [rbx]             /* A[k, i..i+3] in ONE vector load! */

    movaps xmm3, xmm2
    shufps xmm3, xmm3, 0x00        /* A[k, i+0] */
    movaps xmm4, xmm3
    mulps  xmm3, xmm0
    mulps  xmm4, xmm1
    addps  xmm8, xmm3
    addps  xmm9, xmm4

    movaps xmm5, xmm2
    shufps xmm5, xmm5, 0x55        /* A[k, i+1] */
    movaps xmm6, xmm5
    mulps  xmm5, xmm0
    mulps  xmm6, xmm1
    addps  xmm10, xmm5
    addps  xmm11, xmm6

    movaps xmm3, xmm2
    shufps xmm3, xmm3, 0xAA        /* A[k, i+2] */
    movaps xmm4, xmm3
    mulps  xmm3, xmm0
    mulps  xmm4, xmm1
    addps  xmm12, xmm3
    addps  xmm13, xmm4

    shufps xmm2, xmm2, 0xFF        /* A[k, i+3] */
    movaps xmm4, xmm2
    mulps  xmm2, xmm0
    mulps  xmm4, xmm1
    addps  xmm14, xmm2
    addps  xmm15, xmm4

    add  rbx, rsi
    add  rdx, r15

    /* --- k step 1 --- */
    movups xmm0, [rdx]
    movups xmm1, [rdx + 16]
    movups xmm2, [rbx]

    movaps xmm3, xmm2
    shufps xmm3, xmm3, 0x00
    movaps xmm4, xmm3
    mulps  xmm3, xmm0
    mulps  xmm4, xmm1
    addps  xmm8, xmm3
    addps  xmm9, xmm4

    movaps xmm5, xmm2
    shufps xmm5, xmm5, 0x55
    movaps xmm6, xmm5
    mulps  xmm5, xmm0
    mulps  xmm6, xmm1
    addps  xmm10, xmm5
    addps  xmm11, xmm6

    movaps xmm3, xmm2
    shufps xmm3, xmm3, 0xAA
    movaps xmm4, xmm3
    mulps  xmm3, xmm0
    mulps  xmm4, xmm1
    addps  xmm12, xmm3
    addps  xmm13, xmm4

    shufps xmm2, xmm2, 0xFF
    movaps xmm4, xmm2
    mulps  xmm2, xmm0
    mulps  xmm4, xmm1
    addps  xmm14, xmm2
    addps  xmm15, xmm4

    add  rbx, rsi
    add  rdx, r15
    dec  r11
    jnz  .Latb_i4_j8_k2

.Latb_i4_j8_k1:
    test r9, 1
    jz   .Latb_i4_j8_store

    movups xmm0, [rdx]
    movups xmm1, [rdx + 16]
    movups xmm2, [rbx]

    movaps xmm3, xmm2
    shufps xmm3, xmm3, 0x00
    movaps xmm4, xmm3
    mulps  xmm3, xmm0
    mulps  xmm4, xmm1
    addps  xmm8, xmm3
    addps  xmm9, xmm4

    movaps xmm5, xmm2
    shufps xmm5, xmm5, 0x55
    movaps xmm6, xmm5
    mulps  xmm5, xmm0
    mulps  xmm6, xmm1
    addps  xmm10, xmm5
    addps  xmm11, xmm6

    movaps xmm3, xmm2
    shufps xmm3, xmm3, 0xAA
    movaps xmm4, xmm3
    mulps  xmm3, xmm0
    mulps  xmm4, xmm1
    addps  xmm12, xmm3
    addps  xmm13, xmm4

    shufps xmm2, xmm2, 0xFF
    movaps xmm4, xmm2
    mulps  xmm2, xmm0
    mulps  xmm4, xmm1
    addps  xmm14, xmm2
    addps  xmm15, xmm4

.Latb_i4_j8_store:
    lea  rax, [r14 + rcx*4]
    movups [rax], xmm8
    movups [rax + 16], xmm9
    add  rax, r15
    movups [rax], xmm10
    movups [rax + 16], xmm11
    add  rax, r15
    movups [rax], xmm12
    movups [rax + 16], xmm13
    add  rax, r15
    movups [rax], xmm14
    movups [rax + 16], xmm15

    add  rcx, 8
    jmp  .Latb_i4_j8_loop

/* ---- 4 rows x 4 cols tail ---- */
.Latb_i4_j4_check:
    cmp  rax, 4
    jl   .Latb_i4_j1_loop

    xorps xmm8,  xmm8
    xorps xmm10, xmm10
    xorps xmm12, xmm12
    xorps xmm14, xmm14

    mov  rbx, r13
    mov  rdx, [rsp + 160]
    lea  rdx, [rdx + rcx*4]
    mov  r9,  [rsp + 176]
    test r9, r9
    jz   .Latb_i4_j4_store

.p2align 4
.Latb_i4_j4_k:
    movups xmm0, [rdx]
    movups xmm2, [rbx]

    movaps xmm3, xmm2
    shufps xmm3, xmm3, 0x00
    mulps  xmm3, xmm0
    addps  xmm8, xmm3

    movaps xmm4, xmm2
    shufps xmm4, xmm4, 0x55
    mulps  xmm4, xmm0
    addps  xmm10, xmm4

    movaps xmm5, xmm2
    shufps xmm5, xmm5, 0xAA
    mulps  xmm5, xmm0
    addps  xmm12, xmm5

    shufps xmm2, xmm2, 0xFF
    mulps  xmm2, xmm0
    addps  xmm14, xmm2

    add  rbx, rsi
    add  rdx, r15
    dec  r9
    jnz  .Latb_i4_j4_k

.Latb_i4_j4_store:
    lea  rax, [r14 + rcx*4]
    movups [rax], xmm8
    add  rax, r15
    movups [rax], xmm10
    add  rax, r15
    movups [rax], xmm12
    add  rax, r15
    movups [rax], xmm14
    add  rcx, 4

/* ---- 4 rows x 1 col scalar tail ---- */
.Latb_i4_j1_loop:
    cmp  rcx, [rsp + 184]
    jge  .Latb_i4_next

    xorps xmm8, xmm8
    mov  rbx, r13
    mov  rdx, [rsp + 160]
    lea  rdx, [rdx + rcx*4]
    mov  r9,  [rsp + 176]
    test r9, r9
    jz   .Latb_i4_j1_store

.p2align 4
.Latb_i4_j1_k:
    /* Accumulate all 4 rows in xmm8 at once! */
    movss  xmm0, [rdx]
    shufps xmm0, xmm0, 0
    movups xmm2, [rbx]
    mulps  xmm2, xmm0
    addps  xmm8, xmm2
    add  rbx, rsi
    add  rdx, r15
    dec  r9
    jnz  .Latb_i4_j1_k

.Latb_i4_j1_store:
    lea  rax, [r14 + rcx*4]
    movss [rax], xmm8
    shufps xmm8, xmm8, 0x39        /* rotate right by 1 float */
    add  rax, r15
    movss [rax], xmm8
    shufps xmm8, xmm8, 0x39
    add  rax, r15
    movss [rax], xmm8
    shufps xmm8, xmm8, 0x39
    add  rax, r15
    movss [rax], xmm8

    inc  rcx
    jmp  .Latb_i4_j1_loop

.Latb_i4_next:
    add  r13, 16                   /* i += 4 floats in A[0, i] */
    lea  r14, [r14 + r15*4]        /* C += 4 * N * 4 */
    sub  r10, 4
    jmp  .Latb_i4_loop

/* ---- Remaining 1..3 rows of M_sub ---- */
.Latb_i1_loop:
    test r10, r10
    jle  .Latb_done

    xor  rcx, rcx
.Latb_i1_j4_loop:
    mov  rax, [rsp + 184]
    sub  rax, rcx
    cmp  rax, 4
    jl   .Latb_i1_j1_loop
    xorps xmm8, xmm8
    mov  rbx, r13
    mov  rdx, [rsp + 160]
    lea  rdx, [rdx + rcx*4]
    mov  r9,  [rsp + 176]
    test r9, r9
    jz   .Latb_i1_j4_store
.Latb_i1_j4_k:
    movups xmm0, [rdx]
    movss  xmm2, [rbx]
    shufps xmm2, xmm2, 0
    mulps  xmm2, xmm0
    addps  xmm8, xmm2
    add  rbx, rsi
    add  rdx, r15
    dec  r9
    jnz  .Latb_i1_j4_k
.Latb_i1_j4_store:
    movups [r14 + rcx*4], xmm8
    add  rcx, 4
    jmp  .Latb_i1_j4_loop

.Latb_i1_j1_loop:
    cmp  rcx, [rsp + 184]
    jge  .Latb_i1_next
    xorps xmm8, xmm8
    mov  rbx, r13
    mov  rdx, [rsp + 160]
    lea  rdx, [rdx + rcx*4]
    mov  r9,  [rsp + 176]
    test r9, r9
    jz   .Latb_i1_j1_store
.Latb_i1_j1_k:
    movss xmm0, [rdx]
    mulss xmm0, [rbx]
    addss xmm8, xmm0
    add  rbx, rsi
    add  rdx, r15
    dec  r9
    jnz  .Latb_i1_j1_k
.Latb_i1_j1_store:
    movss [r14 + rcx*4], xmm8
    inc  rcx
    jmp  .Latb_i1_j1_loop

.Latb_i1_next:
    add  r13, 4
    add  r14, r15
    dec  r10
    jmp  .Latb_i1_loop

.Latb_done:
    movaps xmm6,  [rsp +   0]
    movaps xmm7,  [rsp +  16]
    movaps xmm8,  [rsp +  32]
    movaps xmm9,  [rsp +  48]
    movaps xmm10, [rsp +  64]
    movaps xmm11, [rsp +  80]
    movaps xmm12, [rsp +  96]
    movaps xmm13, [rsp + 112]
    movaps xmm14, [rsp + 128]
    movaps xmm15, [rsp + 144]
    add  rsp, 200
    pop  r15
    pop  r14
    pop  r13
    pop  r12
    pop  rsi
    pop  rdi
    pop  rbx
    pop  rbp
    ret


/* ============================================================================
 * 3. matmul_a_bt_asm(A, B, C, M, K, N)
 *    Computes C(M, N) = A(M, K) * B(N, K)^T
 *    Windows x64 args:
 *      rcx = const float* A (M x K)
 *      rdx = const float* B (N x K)
 *      r8  = float* C       (M x N)
 *      r9d = int M
 *      [rbp + 48] = int K
 *      [rbp + 56] = int N
 * ============================================================================ */
.globl matmul_a_bt_asm
.def matmul_a_bt_asm; .scl 2; .type 32; .endef
.p2align 4
matmul_a_bt_asm:
    push rbp
    mov  rbp, rsp
    push rbx
    push rdi
    push rsi
    push r12
    push r13
    push r14
    push r15
    sub  rsp, 40                   /* 7*8 + 40 = 96 (16-byte aligned), only xmm0..xmm5 used! */

    movsxd r10, r9d                /* M */
    movsxd r11, dword ptr [rbp + 48] /* K */
    movsxd r12, dword ptr [rbp + 56] /* N */
    lea  r13, [r11 * 4]            /* K*4 (row stride of A and B) */
    lea  r14, [r12 * 4]            /* N*4 (row stride of C) */
    mov  [rsp + 0], rdx            /* B base */

    mov  rsi, rcx                  /* &A[i, 0] */
    mov  rdi, r8                   /* &C[i, 0] */

    test r10, r10
    jle  .Labt_done

.Labt_i_loop:
    mov  rbx, [rsp + 0]            /* &B[0, 0] */
    xor  rcx, rcx                  /* j = 0 */

.Labt_j_loop:
    cmp  rcx, r12
    jge  .Labt_i_next

    xorps xmm0, xmm0
    xorps xmm1, xmm1
    xor  rax, rax                  /* k = 0 */

    /* Process 8 floats per iteration */
    mov  r8, r11
    sub  r8, 8
    cmp  rax, r8
    jg   .Labt_k4_check

.p2align 4
.Labt_k8_loop:
    movups xmm2, [rsi + rax*4]
    movups xmm3, [rbx + rax*4]
    mulps  xmm2, xmm3
    addps  xmm0, xmm2

    movups xmm4, [rsi + rax*4 + 16]
    movups xmm5, [rbx + rax*4 + 16]
    mulps  xmm4, xmm5
    addps  xmm1, xmm4

    add  rax, 8
    cmp  rax, r8
    jle  .Labt_k8_loop

.Labt_k4_check:
    addps xmm0, xmm1
    mov  r8, r11
    sub  r8, 4
    cmp  rax, r8
    jg   .Labt_hsum

    movups xmm2, [rsi + rax*4]
    movups xmm3, [rbx + rax*4]
    mulps  xmm2, xmm3
    addps  xmm0, xmm2
    add  rax, 4

.Labt_hsum:
    /* Horizontal sum of xmm0 -> scalar xmm0[0] */
    movhlps xmm1, xmm0
    addps   xmm0, xmm1
    movaps  xmm1, xmm0
    shufps  xmm1, xmm1, 1
    addss   xmm0, xmm1

    /* Scalar tail for remaining 0..3 elements of K */
.Labt_k1_loop:
    cmp  rax, r11
    jge  .Labt_store
    movss xmm2, [rsi + rax*4]
    mulss xmm2, [rbx + rax*4]
    addss xmm0, xmm2
    inc  rax
    jmp  .Labt_k1_loop

.Labt_store:
    movss [rdi + rcx*4], xmm0
    add  rbx, r13                  /* next row of B */
    inc  rcx
    jmp  .Labt_j_loop

.Labt_i_next:
    add  rsi, r13                  /* next row of A */
    add  rdi, r14                  /* next row of C */
    dec  r10
    jnz  .Labt_i_loop

.Labt_done:
    add  rsp, 40
    pop  r15
    pop  r14
    pop  r13
    pop  r12
    pop  rsi
    pop  rdi
    pop  rbx
    pop  rbp
    ret


/* ============================================================================
 * 4. relu_forward_asm(const float* Z, float* A, size_t n)
 *    rcx = Z, rdx = A, r8 = n (only uses volatile xmm0..xmm2)
 * ============================================================================ */
.globl relu_forward_asm
.def relu_forward_asm; .scl 2; .type 32; .endef
.p2align 4
relu_forward_asm:
    xorps xmm0, xmm0
    xor  rax, rax

.Lrf_8:
    mov  r9, r8
    sub  r9, rax
    cmp  r9, 8
    jl   .Lrf_4
    movups xmm1, [rcx + rax*4]
    movups xmm2, [rcx + rax*4 + 16]
    maxps  xmm1, xmm0
    maxps  xmm2, xmm0
    movups [rdx + rax*4], xmm1
    movups [rdx + rax*4 + 16], xmm2
    add  rax, 8
    jmp  .Lrf_8

.Lrf_4:
    cmp  r9, 4
    jl   .Lrf_1
    movups xmm1, [rcx + rax*4]
    maxps  xmm1, xmm0
    movups [rdx + rax*4], xmm1
    add  rax, 4

.Lrf_1:
    cmp  rax, r8
    jge  .Lrf_done
    movss xmm1, [rcx + rax*4]
    maxss xmm1, xmm0
    movss [rdx + rax*4], xmm1
    inc  rax
    jmp  .Lrf_1

.Lrf_done:
    ret


/* ============================================================================
 * 5. relu_backward_asm(const float* dA, const float* Z, float* dZ, size_t n)
 *    rcx = dA, rdx = Z, r8 = dZ, r9 = n (only uses volatile xmm0..xmm4)
 * ============================================================================ */
.globl relu_backward_asm
.def relu_backward_asm; .scl 2; .type 32; .endef
.p2align 4
relu_backward_asm:
    xorps xmm0, xmm0
    xor  rax, rax

.Lrb_8:
    mov  r10, r9
    sub  r10, rax
    cmp  r10, 8
    jl   .Lrb_4
    movaps xmm1, xmm0
    movaps xmm2, xmm0
    movups xmm5, [rdx + rax*4]
    cmpltps xmm1, xmm5                  /* mask: 0.0 < Z[i..i+3] */
    movups xmm5, [rdx + rax*4 + 16]
    cmpltps xmm2, xmm5                  /* mask: 0.0 < Z[i+4..i+7] */
    movups xmm3, [rcx + rax*4]
    movups xmm4, [rcx + rax*4 + 16]
    andps  xmm3, xmm1
    andps  xmm4, xmm2
    movups [r8 + rax*4], xmm3
    movups [r8 + rax*4 + 16], xmm4
    add  rax, 8
    jmp  .Lrb_8

.Lrb_4:
    cmp  r10, 4
    jl   .Lrb_1
    movaps xmm1, xmm0
    movups xmm5, [rdx + rax*4]
    cmpltps xmm1, xmm5
    movups xmm3, [rcx + rax*4]
    andps  xmm3, xmm1
    movups [r8 + rax*4], xmm3
    add  rax, 4

.Lrb_1:
    cmp  rax, r9
    jge  .Lrb_done
    movss  xmm1, xmm0
    cmpltss xmm1, [rdx + rax*4]
    movss  xmm3, [rcx + rax*4]
    andps  xmm3, xmm1
    movss  [r8 + rax*4], xmm3
    inc  rax
    jmp  .Lrb_1

.Lrb_done:
    ret


/* ============================================================================
 * 6. sgd_momentum_asm(float* param, float* vel, const float* grad, size_t n,
 *                     float lr, float momentum)
 *    Windows x64 args:
 *      rcx = param
 *      rdx = vel
 *      r8  = grad
 *      r9  = n
 *      [rsp + 40] = float lr       (before any push)
 *      [rsp + 48] = float momentum (before any push)
 *    Uses ONLY volatile xmm0..xmm5!
 * ============================================================================ */
.globl sgd_momentum_asm
.def sgd_momentum_asm; .scl 2; .type 32; .endef
.p2align 4
sgd_momentum_asm:
    movss  xmm4, dword ptr [rsp + 40]   /* lr */
    shufps xmm4, xmm4, 0
    movss  xmm5, dword ptr [rsp + 48]   /* momentum */
    shufps xmm5, xmm5, 0
    xor  rax, rax

.Lsgd_8:
    mov  r10, r9
    sub  r10, rax
    cmp  r10, 8
    jl   .Lsgd_4

    /* First 4 floats */
    movups xmm0, [rdx + rax*4]          /* vel */
    mulps  xmm0, xmm5                   /* momentum * vel */
    movups xmm1, [r8  + rax*4]          /* grad */
    addps  xmm0, xmm1                   /* new_vel */
    movups [rdx + rax*4], xmm0
    mulps  xmm0, xmm4                   /* lr * new_vel */
    movups xmm2, [rcx + rax*4]          /* param */
    subps  xmm2, xmm0
    movups [rcx + rax*4], xmm2

    /* Next 4 floats */
    movups xmm0, [rdx + rax*4 + 16]
    mulps  xmm0, xmm5
    movups xmm1, [r8  + rax*4 + 16]
    addps  xmm0, xmm1
    movups [rdx + rax*4 + 16], xmm0
    mulps  xmm0, xmm4
    movups xmm2, [rcx + rax*4 + 16]
    subps  xmm2, xmm0
    movups [rcx + rax*4 + 16], xmm2

    add  rax, 8
    jmp  .Lsgd_8

.Lsgd_4:
    cmp  r10, 4
    jl   .Lsgd_1
    movups xmm0, [rdx + rax*4]
    mulps  xmm0, xmm5
    movups xmm1, [r8  + rax*4]
    addps  xmm0, xmm1
    movups [rdx + rax*4], xmm0
    mulps  xmm0, xmm4
    movups xmm2, [rcx + rax*4]
    subps  xmm2, xmm0
    movups [rcx + rax*4], xmm2
    add  rax, 4

.Lsgd_1:
    cmp  rax, r9
    jge  .Lsgd_done
    movss xmm0, [rdx + rax*4]
    mulss xmm0, xmm5
    addss xmm0, [r8 + rax*4]
    movss [rdx + rax*4], xmm0
    mulss xmm0, xmm4
    movss xmm2, [rcx + rax*4]
    subss xmm2, xmm0
    movss [rcx + rax*4], xmm2
    inc  rax
    jmp  .Lsgd_1

.Lsgd_done:
    ret


/* ============================================================================
 * 7. maxpool2x2_forward_c4_asm(const float* x_img, float* y_img, uint8_t* idx_img,
 *                              int H, int W, int C)
 *    Branchless SSE2 2x2 stride-2 MaxPool for NHWC with C multiple of 4 (C=8, 16).
 *    Exact strict '>' tie-breaking in order 0:(0,0), 1:(0,1), 2:(1,0), 3:(1,1).
 *    Windows x64 args:
 *      rcx = x_img
 *      rdx = y_img
 *      r8  = idx_img
 *      r9d = H
 *      [rbp + 48] = W
 *      [rbp + 56] = C
 * ============================================================================ */
.globl maxpool2x2_forward_c4_asm
.def maxpool2x2_forward_c4_asm; .scl 2; .type 32; .endef
.p2align 4
maxpool2x2_forward_c4_asm:
    push rbp
    mov  rbp, rsp
    push rbx
    push rdi
    push rsi
    push r12
    push r13
    push r14
    push r15
    sub  rsp, 72                   /* 7*8 + 72 = 128 (16-byte aligned) */
    movaps [rsp +  0], xmm6
    movaps [rsp + 16], xmm7
    movaps [rsp + 32], xmm8

    /* Broadcast int32 constants {1}, {2}, {3} into xmm6, xmm7, xmm8 */
    mov  eax, 1
    movd xmm6, eax
    pshufd xmm6, xmm6, 0
    mov  eax, 2
    movd xmm7, eax
    pshufd xmm7, xmm7, 0
    mov  eax, 3
    movd xmm8, eax
    pshufd xmm8, xmm8, 0

    movsxd r14, r9d                /* H */
    shr  r14, 1                    /* Ho = H / 2 */
    movsxd rax, dword ptr [rbp + 48] /* W */
    movsxd rdi, dword ptr [rbp + 56] /* C */
    mov  rbx, rax
    shr  rbx, 1                    /* Wo = W / 2 */
    mov  [rsp + 48], rbx           /* save Wo */

    /* r13 = C * 4 (pixel stride in bytes)
     * r12 = W * C * 4 (row stride of X in bytes)
     */
    lea  r13, [rdi * 4]
    imul r12, rax, 4
    imul r12, rdi

    mov  rsi, rcx                  /* rsi = &X[2*y, 0, 0] */
    test r14, r14
    jle  .Lmp_done

.Lmp_y_loop:
    mov  rbx, rsi                  /* p0 = &X[2*y, 2*x, 0] */
    mov  rcx, [rsp + 48]           /* x remaining = Wo */
    test rcx, rcx
    jle  .Lmp_y_next

.p2align 4
.Lmp_x_loop:
    lea  r10, [rbx + r13]          /* p1 = p0 + C*4 */
    lea  r11, [rbx + r12]          /* p2 = p0 + W*C*4 */
    lea  r15, [r11 + r13]          /* p3 = p2 + C*4 */
    xor  rax, rax                  /* c = 0 */

.Lmp_c_loop:
    cmp  rax, rdi
    jge  .Lmp_x_next

    movups xmm0, [rbx + rax*4]     /* mv = p0 */
    pxor   xmm4, xmm4              /* mi = {0,0,0,0} */

    /* Compare p1 > mv */
    movups xmm1, [r10 + rax*4]
    movaps xmm2, xmm0
    cmpltps xmm2, xmm1             /* mask = (mv < p1) */
    maxps  xmm0, xmm1
    movdqa xmm3, xmm2
    pand   xmm3, xmm6              /* mask & 1 */
    pandn  xmm2, xmm4              /* (~mask) & mi */
    por    xmm3, xmm2
    movdqa xmm4, xmm3

    /* Compare p2 > mv */
    movups xmm1, [r11 + rax*4]
    movaps xmm2, xmm0
    cmpltps xmm2, xmm1
    maxps  xmm0, xmm1
    movdqa xmm3, xmm2
    pand   xmm3, xmm7              /* mask & 2 */
    pandn  xmm2, xmm4
    por    xmm3, xmm2
    movdqa xmm4, xmm3

    /* Compare p3 > mv */
    movups xmm1, [r15 + rax*4]
    movaps xmm2, xmm0
    cmpltps xmm2, xmm1
    maxps  xmm0, xmm1
    movdqa xmm3, xmm2
    pand   xmm3, xmm8              /* mask & 3 */
    pandn  xmm2, xmm4
    por    xmm3, xmm2
    movdqa xmm4, xmm3

    /* Store 4 max floats and 4 packed uint8 argmax indices */
    movups [rdx + rax*4], xmm0
    packssdw xmm4, xmm4
    packuswb xmm4, xmm4
    movd   dword ptr [r8 + rax], xmm4

    add  rax, 4
    jmp  .Lmp_c_loop

.Lmp_x_next:
    add  rdx, r13                  /* y_img += C*4 */
    add  r8,  rdi                  /* idx_img += C */
    lea  rbx, [rbx + r13*2]        /* p0 += 2*C*4 */
    dec  rcx
    jnz  .Lmp_x_loop

.Lmp_y_next:
    lea  rsi, [rsi + r12*2]        /* X row += 2*W*C*4 */
    dec  r14
    jnz  .Lmp_y_loop

.Lmp_done:
    movaps xmm6, [rsp +  0]
    movaps xmm7, [rsp + 16]
    movaps xmm8, [rsp + 32]
    add  rsp, 72
    pop  r15
    pop  r14
    pop  r13
    pop  r12
    pop  rsi
    pop  rdi
    pop  rbx
    pop  rbp
    ret


/* ============================================================================
 * 8. col2im_3x3_c8_accum_asm(const float* dcol_img, float* dx_img, int Ho, int Wo)
 *    Vectorized SSE accumulation for 3x3 valid conv with C_in = 8 (24 floats = 6 xmm per ky).
 *    Expects dx_img (shape (Ho+2) x (Wo+2) x 8) to be pre-zeroed.
 *    Windows x64 args:
 *      rcx = dcol_img (stride 72*4 = 288 bytes per output patch)
 *      rdx = dx_img
 *      r8d = Ho
 *      r9d = Wo
 *    Uses ONLY volatile xmm0..xmm5!
 * ============================================================================ */
.globl col2im_3x3_c8_accum_asm
.def col2im_3x3_c8_accum_asm; .scl 2; .type 32; .endef
.p2align 4
col2im_3x3_c8_accum_asm:
    push rbp
    mov  rbp, rsp
    push rbx
    push rdi
    push rsi

    movsxd r8, r8d                 /* Ho */
    movsxd r9, r9d                 /* Wo */
    lea  r10, [r9 + 2]
    shl  r10, 5                    /* W_stride = (Wo + 2) * 8 * 4 bytes */

    test r8, r8
    jle  .Lc2i_done

.Lc2i_y_loop:
    mov  rdi, rdx                  /* &dx[y, 0, 0] */
    mov  rbx, r9                   /* x = Wo */
    test rbx, rbx
    jle  .Lc2i_y_next

.p2align 4
.Lc2i_x_loop:
    /* ky = 0: rsi = &dx[y+0, x, 0], dcol offset 0..95 (24 floats = 6 xmm) */
    mov  rsi, rdi
    movups xmm0, [rsi +  0]
    movups xmm1, [rcx +  0]
    addps  xmm0, xmm1
    movups [rsi +  0], xmm0
    movups xmm2, [rsi + 16]
    movups xmm3, [rcx + 16]
    addps  xmm2, xmm3
    movups [rsi + 16], xmm2
    movups xmm4, [rsi + 32]
    movups xmm5, [rcx + 32]
    addps  xmm4, xmm5
    movups [rsi + 32], xmm4
    movups xmm0, [rsi + 48]
    movups xmm1, [rcx + 48]
    addps  xmm0, xmm1
    movups [rsi + 48], xmm0
    movups xmm2, [rsi + 64]
    movups xmm3, [rcx + 64]
    addps  xmm2, xmm3
    movups [rsi + 64], xmm2
    movups xmm4, [rsi + 80]
    movups xmm5, [rcx + 80]
    addps  xmm4, xmm5
    movups [rsi + 80], xmm4

    /* ky = 1: rsi = &dx[y+1, x, 0], dcol offset 96..191 */
    add  rsi, r10
    movups xmm0, [rsi +  0]
    movups xmm1, [rcx + 96]
    addps  xmm0, xmm1
    movups [rsi +  0], xmm0
    movups xmm2, [rsi + 16]
    movups xmm3, [rcx + 112]
    addps  xmm2, xmm3
    movups [rsi + 16], xmm2
    movups xmm4, [rsi + 32]
    movups xmm5, [rcx + 128]
    addps  xmm4, xmm5
    movups [rsi + 32], xmm4
    movups xmm0, [rsi + 48]
    movups xmm1, [rcx + 144]
    addps  xmm0, xmm1
    movups [rsi + 48], xmm0
    movups xmm2, [rsi + 64]
    movups xmm3, [rcx + 160]
    addps  xmm2, xmm3
    movups [rsi + 64], xmm2
    movups xmm4, [rsi + 80]
    movups xmm5, [rcx + 176]
    addps  xmm4, xmm5
    movups [rsi + 80], xmm4

    /* ky = 2: rsi = &dx[y+2, x, 0], dcol offset 192..287 */
    add  rsi, r10
    movups xmm0, [rsi +  0]
    movups xmm1, [rcx + 192]
    addps  xmm0, xmm1
    movups [rsi +  0], xmm0
    movups xmm2, [rsi + 16]
    movups xmm3, [rcx + 208]
    addps  xmm2, xmm3
    movups [rsi + 16], xmm2
    movups xmm4, [rsi + 32]
    movups xmm5, [rcx + 224]
    addps  xmm4, xmm5
    movups [rsi + 32], xmm4
    movups xmm0, [rsi + 48]
    movups xmm1, [rcx + 240]
    addps  xmm0, xmm1
    movups [rsi + 48], xmm0
    movups xmm2, [rsi + 64]
    movups xmm3, [rcx + 256]
    addps  xmm2, xmm3
    movups [rsi + 64], xmm2
    movups xmm4, [rsi + 80]
    movups xmm5, [rcx + 272]
    addps  xmm4, xmm5
    movups [rsi + 80], xmm4

    add  rcx, 288
    add  rdi, 32
    dec  rbx
    jnz  .Lc2i_x_loop

.Lc2i_y_next:
    add  rdx, r10
    dec  r8
    jnz  .Lc2i_y_loop

.Lc2i_done:
    pop  rsi
    pop  rdi
    pop  rbx
    pop  rbp
    ret
