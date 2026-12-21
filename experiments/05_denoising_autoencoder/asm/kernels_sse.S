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
 * 7. vec_add_asm(float* dst, const float* src, size_t n)
 *    dst[i] += src[i] (8 floats per iteration, volatile xmm0..xmm3 only)
 * ============================================================================ */
.globl vec_add_asm
.def vec_add_asm; .scl 2; .type 32; .endef
.p2align 4
vec_add_asm:
    xor  rax, rax
.Lva_8:
    mov  r9, r8
    sub  r9, rax
    cmp  r9, 8
    jl   .Lva_4
    movups xmm0, [rcx + rax*4]
    movups xmm1, [rdx + rax*4]
    addps  xmm0, xmm1
    movups [rcx + rax*4], xmm0
    movups xmm2, [rcx + rax*4 + 16]
    movups xmm3, [rdx + rax*4 + 16]
    addps  xmm2, xmm3
    movups [rcx + rax*4 + 16], xmm2
    add  rax, 8
    jmp  .Lva_8
.Lva_4:
    cmp  r9, 4
    jl   .Lva_1
    movups xmm0, [rcx + rax*4]
    movups xmm1, [rdx + rax*4]
    addps  xmm0, xmm1
    movups [rcx + rax*4], xmm0
    add  rax, 4
.Lva_1:
    cmp  rax, r8
    jge  .Lva_done
    movss xmm0, [rcx + rax*4]
    addss xmm0, [rdx + rax*4]
    movss [rcx + rax*4], xmm0
    inc  rax
    jmp  .Lva_1
.Lva_done:
    ret


/* ============================================================================
 * 8. layernorm_forward_asm(X, gamma, beta, Y, xhat_out, rstd_out, rows, D)
 *    Windows x64 args:
 *      rcx = const float* X
 *      rdx = const float* gamma
 *      r8  = const float* beta
 *      r9  = float* Y
 *      [rbp + 48] = float* xhat_out (nullable)
 *      [rbp + 56] = float* rstd_out (nullable)
 *      [rbp + 64] = int rows
 *      [rbp + 72] = int D (multiple of 4)
 * ============================================================================ */
.globl layernorm_forward_asm
.def layernorm_forward_asm; .scl 2; .type 32; .endef
.p2align 4
layernorm_forward_asm:
    push rbp
    mov  rbp, rsp
    push rbx
    push rdi
    push rsi
    push r12
    push r13
    push r14
    push r15
    sub  rsp, 88                   /* 7*8 + 88 = 144 (16-byte aligned) */
    movaps [rsp +  0], xmm6
    movaps [rsp + 16], xmm7
    movaps [rsp + 32], xmm8
    movaps [rsp + 48], xmm9

    mov  r10, [rbp + 48]           /* xhat_out */
    mov  r11, [rbp + 56]           /* rstd_out */
    movsxd r12, dword ptr [rbp + 64] /* rows */
    movsxd r13, dword ptr [rbp + 72] /* D */
    lea  r14, [r13 * 4]            /* D * 4 bytes */

    /* xmm8 = inv_d = 1.0f / (float)D */
    mov  eax, 0x3F800000           /* 1.0f */
    movd xmm8, eax
    cvtsi2ss xmm0, r13d
    divss xmm8, xmm0

    /* xmm9 = 1e-5f */
    mov  eax, 0x3727C5AC
    movd xmm9, eax

    mov  rsi, rcx                  /* X row ptr */
    mov  rdi, r9                   /* Y row ptr */
    xor  r15, r15                  /* row index r = 0 */

.Lln_row:
    cmp  r15, r12
    jge  .Lln_done

    /* Pass 1: mean */
    xorps xmm0, xmm0
    xor  rax, rax
.Lln_mean:
    cmp  rax, r13
    jge  .Lln_mean_fin
    movups xmm1, [rsi + rax*4]
    addps  xmm0, xmm1
    add  rax, 4
    jmp  .Lln_mean
.Lln_mean_fin:
    movhlps xmm1, xmm0
    addps   xmm0, xmm1
    movaps  xmm1, xmm0
    shufps  xmm1, xmm1, 1
    addss   xmm0, xmm1
    mulss   xmm0, xmm8             /* mean */
    movaps  xmm6, xmm0
    shufps  xmm6, xmm6, 0          /* broadcast mean */

    /* Pass 2: variance */
    xorps xmm0, xmm0
    xor  rax, rax
.Lln_var:
    cmp  rax, r13
    jge  .Lln_var_fin
    movups xmm1, [rsi + rax*4]
    subps  xmm1, xmm6
    mulps  xmm1, xmm1
    addps  xmm0, xmm1
    add  rax, 4
    jmp  .Lln_var
.Lln_var_fin:
    movhlps xmm1, xmm0
    addps   xmm0, xmm1
    movaps  xmm1, xmm0
    shufps  xmm1, xmm1, 1
    addss   xmm0, xmm1
    mulss   xmm0, xmm8             /* var */
    addss   xmm0, xmm9             /* var + 1e-5f */
    sqrtss  xmm0, xmm0
    mov  eax, 0x3F800000           /* 1.0f */
    movd xmm7, eax
    divss xmm7, xmm0               /* rstd = 1.0f / sqrt(var + 1e-5) */
    test r11, r11
    jz   .Lln_skip_rstd
    movss [r11 + r15*4], xmm7
.Lln_skip_rstd:
    shufps xmm7, xmm7, 0           /* broadcast rstd */

    /* Pass 3: normalize + affine */
    xor  rax, rax
    test r10, r10
    jz   .Lln_norm_no_xh

.Lln_norm_xh:
    cmp  rax, r13
    jge  .Lln_next
    movups xmm0, [rsi + rax*4]
    subps  xmm0, xmm6
    mulps  xmm0, xmm7              /* xhat */
    movups [r10 + rax*4], xmm0
    movups xmm1, [rdx + rax*4]     /* gamma */
    mulps  xmm0, xmm1
    movups xmm2, [r8 + rax*4]      /* beta */
    addps  xmm0, xmm2
    movups [rdi + rax*4], xmm0
    add  rax, 4
    jmp  .Lln_norm_xh

.Lln_norm_no_xh:
    cmp  rax, r13
    jge  .Lln_next
    movups xmm0, [rsi + rax*4]
    subps  xmm0, xmm6
    mulps  xmm0, xmm7
    movups xmm1, [rdx + rax*4]
    mulps  xmm0, xmm1
    movups xmm2, [r8 + rax*4]
    addps  xmm0, xmm2
    movups [rdi + rax*4], xmm0
    add  rax, 4
    jmp  .Lln_norm_no_xh

.Lln_next:
    add  rsi, r14
    add  rdi, r14
    test r10, r10
    jz   .Lln_next_r
    add  r10, r14
.Lln_next_r:
    inc  r15
    jmp  .Lln_row

.Lln_done:
    movaps xmm6, [rsp +  0]
    movaps xmm7, [rsp + 16]
    movaps xmm8, [rsp + 32]
    movaps xmm9, [rsp + 48]
    add  rsp, 88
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
 * 9. adamw_step_asm(param, m, v, grad, n, lr, wd, bc1_inv, bc2_inv)
 *    Windows x64 args:
 *      rcx = float* param
 *      rdx = float* m
 *      r8  = float* v
 *      r9  = const float* grad
 *      [rbp + 48] = size_t n
 *      [rbp + 56] = float lr
 *      [rbp + 64] = float wd
 *      [rbp + 72] = float bc1_inv
 *      [rbp + 80] = float bc2_inv
 * ============================================================================ */
.globl adamw_step_asm
.def adamw_step_asm; .scl 2; .type 32; .endef
.p2align 4
adamw_step_asm:
    push rbp
    mov  rbp, rsp
    push rbx
    sub  rsp, 168                  /* 1*8 + 168 = 176 (16-byte aligned) */
    movaps [rsp +   0], xmm6
    movaps [rsp +  16], xmm7
    movaps [rsp +  32], xmm8
    movaps [rsp +  48], xmm9
    movaps [rsp +  64], xmm10
    movaps [rsp +  80], xmm11
    movaps [rsp +  96], xmm12
    movaps [rsp + 112], xmm13
    movaps [rsp + 128], xmm14

    mov  r10, [rbp + 48]           /* n */

    mov  eax, 0x3F666666           /* beta1 = 0.9f */
    movd xmm6, eax
    shufps xmm6, xmm6, 0
    mov  eax, 0x3DCCCCCD           /* 1 - beta1 = 0.1f */
    movd xmm7, eax
    shufps xmm7, xmm7, 0
    mov  eax, 0x3F7FBE77           /* beta2 = 0.999f */
    movd xmm8, eax
    shufps xmm8, xmm8, 0
    mov  eax, 0x3A83126F           /* 1 - beta2 = 0.001f */
    movd xmm9, eax
    shufps xmm9, xmm9, 0
    mov  eax, 0x322BCC77           /* eps = 1e-8f */
    movd xmm10, eax
    shufps xmm10, xmm10, 0

    movss  xmm11, dword ptr [rbp + 56] /* lr */
    shufps xmm11, xmm11, 0
    movss  xmm12, dword ptr [rbp + 64] /* wd */
    shufps xmm12, xmm12, 0
    movss  xmm13, dword ptr [rbp + 72] /* bc1_inv */
    shufps xmm13, xmm13, 0
    movss  xmm14, dword ptr [rbp + 80] /* bc2_inv */
    shufps xmm14, xmm14, 0

    xor  rax, rax
.Law_4:
    mov  r11, r10
    sub  r11, rax
    cmp  r11, 4
    jl   .Law_1

    movups xmm0, [r9 + rax*4]      /* g */
    movups xmm1, [rdx + rax*4]     /* m */
    mulps  xmm1, xmm6              /* b1 * m */
    movaps xmm3, xmm0
    mulps  xmm3, xmm7              /* (1-b1) * g */
    addps  xmm1, xmm3              /* new m */
    movups [rdx + rax*4], xmm1

    movups xmm2, [r8 + rax*4]      /* v */
    mulps  xmm2, xmm8              /* b2 * v */
    movaps xmm4, xmm0
    mulps  xmm4, xmm4              /* g^2 */
    mulps  xmm4, xmm9              /* (1-b2) * g^2 */
    addps  xmm2, xmm4              /* new v */
    movups [r8 + rax*4], xmm2

    mulps  xmm1, xmm13             /* m_hat */
    mulps  xmm2, xmm14             /* v_hat */
    sqrtps xmm2, xmm2              /* sqrt(v_hat) */
    addps  xmm2, xmm10             /* sqrt(v_hat) + eps */
    divps  xmm1, xmm2              /* m_hat / (sqrt(v_hat) + eps) */

    movups xmm3, [rcx + rax*4]     /* p */
    movaps xmm4, xmm3
    mulps  xmm4, xmm12             /* wd * p */
    addps  xmm1, xmm4
    mulps  xmm1, xmm11             /* lr * update */
    subps  xmm3, xmm1              /* p -= lr * update */
    movups [rcx + rax*4], xmm3

    add  rax, 4
    jmp  .Law_4

.Law_1:
    cmp  rax, r10
    jge  .Law_done
    movss xmm0, [r9 + rax*4]
    movss xmm1, [rdx + rax*4]
    mulss xmm1, xmm6
    movaps xmm3, xmm0
    mulss xmm3, xmm7
    addss xmm1, xmm3
    movss [rdx + rax*4], xmm1

    movss xmm2, [r8 + rax*4]
    mulss xmm2, xmm8
    movaps xmm4, xmm0
    mulss xmm4, xmm4
    mulss xmm4, xmm9
    addss xmm2, xmm4
    movss [r8 + rax*4], xmm2

    mulss xmm1, xmm13
    mulss xmm2, xmm14
    sqrtss xmm2, xmm2
    addss xmm2, xmm10
    divss xmm1, xmm2

    movss xmm3, [rcx + rax*4]
    movaps xmm4, xmm3
    mulss xmm4, xmm12
    addss xmm1, xmm4
    mulss xmm1, xmm11
    subss xmm3, xmm1
    movss [rcx + rax*4], xmm3

    inc  rax
    jmp  .Law_1

.Law_done:
    movaps xmm6,  [rsp +   0]
    movaps xmm7,  [rsp +  16]
    movaps xmm8,  [rsp +  32]
    movaps xmm9,  [rsp +  48]
    movaps xmm10, [rsp +  64]
    movaps xmm11, [rsp +  80]
    movaps xmm12, [rsp +  96]
    movaps xmm13, [rsp + 112]
    movaps xmm14, [rsp + 128]
    add  rsp, 168
    pop  rbx
    pop  rbp
    ret


/* ============================================================================
 * 10. matmul_at_b_accum_asm(A_sub, B, C_sub, M_sub, K, N, A_stride)
 *     Register-blocked 4x8 SSE accumulating GEMM for BPTT:
 *     C_sub(M_sub, N) += A_sub(K, M_sub)^T * B(K, N)
 * ============================================================================ */
.globl matmul_at_b_accum_asm
.def matmul_at_b_accum_asm; .scl 2; .type 32; .endef
.p2align 4
matmul_at_b_accum_asm:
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

    mov  [rsp + 160], rdx
    movsxd r10, r9d
    movsxd r11, dword ptr [rbp + 48]
    movsxd r12, dword ptr [rbp + 56]
    movsxd rax, dword ptr [rbp + 64]
    mov  [rsp + 176], r11
    mov  [rsp + 184], r12
    shl  rax, 2
    mov  [rsp + 192], rax

    mov  r13, rcx
    mov  r14, r8
    lea  r15, [r12 * 4]
    mov  rsi, rax

    test r10, r10
    jle  .Latba_done

.Latba_i4_loop:
    cmp  r10, 4
    jl   .Latba_i1_loop
    xor  rcx, rcx

.Latba_i4_j8_loop:
    mov  rax, [rsp + 184]
    sub  rax, rcx
    cmp  rax, 8
    jl   .Latba_i4_j4_check

    /* Load existing C_sub(i..i+3, j..j+7) into xmm8..xmm15 */
    lea  rax, [r14 + rcx*4]
    movups xmm8,  [rax]
    movups xmm9,  [rax + 16]
    add  rax, r15
    movups xmm10, [rax]
    movups xmm11, [rax + 16]
    add  rax, r15
    movups xmm12, [rax]
    movups xmm13, [rax + 16]
    add  rax, r15
    movups xmm14, [rax]
    movups xmm15, [rax + 16]

    mov  rbx, r13
    mov  rdx, [rsp + 160]
    lea  rdx, [rdx + rcx*4]
    mov  r9,  [rsp + 176]

    mov  r11, r9
    shr  r11, 1
    test r11, r11
    jz   .Latba_i4_j8_k1

.p2align 4
.Latba_i4_j8_k2:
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
    jnz  .Latba_i4_j8_k2

.Latba_i4_j8_k1:
    test r9, 1
    jz   .Latba_i4_j8_store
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

.Latba_i4_j8_store:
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
    jmp  .Latba_i4_j8_loop

.Latba_i4_j4_check:
    cmp  rax, 4
    jl   .Latba_i4_j1_loop
    lea  rax, [r14 + rcx*4]
    movups xmm8, [rax]
    add  rax, r15
    movups xmm10, [rax]
    add  rax, r15
    movups xmm12, [rax]
    add  rax, r15
    movups xmm14, [rax]
    mov  rbx, r13
    mov  rdx, [rsp + 160]
    lea  rdx, [rdx + rcx*4]
    mov  r9,  [rsp + 176]
    test r9, r9
    jz   .Latba_i4_j4_store
.Latba_i4_j4_k:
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
    jnz  .Latba_i4_j4_k
.Latba_i4_j4_store:
    lea  rax, [r14 + rcx*4]
    movups [rax], xmm8
    add  rax, r15
    movups [rax], xmm10
    add  rax, r15
    movups [rax], xmm12
    add  rax, r15
    movups [rax], xmm14
    add  rcx, 4

.Latba_i4_j1_loop:
    cmp  rcx, [rsp + 184]
    jge  .Latba_i4_next
    xorps xmm8, xmm8
    mov  rbx, r13
    mov  rdx, [rsp + 160]
    lea  rdx, [rdx + rcx*4]
    mov  r9,  [rsp + 176]
    test r9, r9
    jz   .Latba_i4_j1_store
.Latba_i4_j1_k:
    movss  xmm0, [rdx]
    shufps xmm0, xmm0, 0
    movups xmm2, [rbx]
    mulps  xmm2, xmm0
    addps  xmm8, xmm2
    add  rbx, rsi
    add  rdx, r15
    dec  r9
    jnz  .Latba_i4_j1_k
.Latba_i4_j1_store:
    lea  rax, [r14 + rcx*4]
    movss xmm0, [rax]
    addss xmm0, xmm8
    movss [rax], xmm0
    shufps xmm8, xmm8, 0x39
    add  rax, r15
    movss xmm0, [rax]
    addss xmm0, xmm8
    movss [rax], xmm0
    shufps xmm8, xmm8, 0x39
    add  rax, r15
    movss xmm0, [rax]
    addss xmm0, xmm8
    movss [rax], xmm0
    shufps xmm8, xmm8, 0x39
    add  rax, r15
    movss xmm0, [rax]
    addss xmm0, xmm8
    movss [rax], xmm0
    inc  rcx
    jmp  .Latba_i4_j1_loop

.Latba_i4_next:
    add  r13, 16
    lea  r14, [r14 + r15*4]
    sub  r10, 4
    jmp  .Latba_i4_loop

.Latba_i1_loop:
    test r10, r10
    jle  .Latba_done
    xor  rcx, rcx
.Latba_i1_j1_loop:
    cmp  rcx, [rsp + 184]
    jge  .Latba_i1_next
    movss xmm8, [r14 + rcx*4]
    mov  rbx, r13
    mov  rdx, [rsp + 160]
    lea  rdx, [rdx + rcx*4]
    mov  r9,  [rsp + 176]
    test r9, r9
    jz   .Latba_i1_j1_store
.Latba_i1_j1_k:
    movss xmm0, [rdx]
    mulss xmm0, [rbx]
    addss xmm8, xmm0
    add  rbx, rsi
    add  rdx, r15
    dec  r9
    jnz  .Latba_i1_j1_k
.Latba_i1_j1_store:
    movss [r14 + rcx*4], xmm8
    inc  rcx
    jmp  .Latba_i1_j1_loop
.Latba_i1_next:
    add  r13, 4
    add  r14, r15
    dec  r10
    jmp  .Latba_i1_loop

.Latba_done:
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
 * 11. gru_bwd_part1_asm(dh_next, hp, zt, nt, dz, dh_prev, dpre_n, n)
 *     Fused SSE2 GRU BPTT backward step 1:
 *       dz[i]     = dh_next[i] * (hp[i] - nt[i])
 *       dh_prev[i]= dh_next[i] * zt[i]
 *       dpre_n[i] = dh_next[i] * (1 - zt[i]) * (1 - nt[i]^2)
 *     Windows x64 args:
 *       rcx = dh_next, rdx = hp, r8 = zt, r9 = nt
 *       [rbp + 48] = dz, [rbp + 56] = dh_prev, [rbp + 64] = dpre_n, [rbp + 72] = n
 * ============================================================================ */
.globl gru_bwd_part1_asm
.def gru_bwd_part1_asm; .scl 2; .type 32; .endef
.p2align 4
gru_bwd_part1_asm:
    push rbp
    mov  rbp, rsp
    push rbx
    push rdi
    push rsi
    sub  rsp, 24                   /* 3*8 + 24 = 48 (16-byte aligned) */
    movaps [rsp + 0], xmm6

    mov  r10, [rbp + 48]           /* dz */
    mov  r11, [rbp + 56]           /* dh_prev */
    mov  rdi, [rbp + 64]           /* dpre_n */
    mov  rsi, [rbp + 72]           /* n */

    mov  eax, 0x3F800000           /* 1.0f */
    movd xmm6, eax
    shufps xmm6, xmm6, 0

    xor  rax, rax
.Lgb1_4:
    mov  rbx, rsi
    sub  rbx, rax
    cmp  rbx, 4
    jl   .Lgb1_1

    movups xmm0, [rcx + rax*4]     /* dh */
    movups xmm1, [rdx + rax*4]     /* hp */
    movups xmm2, [r8  + rax*4]     /* zt */
    movups xmm3, [r9  + rax*4]     /* nt */

    /* dz = dh * (hp - nt) */
    movaps xmm4, xmm1
    subps  xmm4, xmm3
    mulps  xmm4, xmm0
    movups [r10 + rax*4], xmm4

    /* dh_prev = dh * zt */
    movaps xmm4, xmm0
    mulps  xmm4, xmm2
    movups [r11 + rax*4], xmm4

    /* dpre_n = dh * (1 - zt) * (1 - nt^2) */
    movaps xmm4, xmm6
    subps  xmm4, xmm2
    mulps  xmm4, xmm0
    movaps xmm5, xmm3
    mulps  xmm5, xmm5
    movaps xmm1, xmm6
    subps  xmm1, xmm5
    mulps  xmm4, xmm1
    movups [rdi + rax*4], xmm4

    add  rax, 4
    jmp  .Lgb1_4

.Lgb1_1:
    cmp  rax, rsi
    jge  .Lgb1_done
    movss xmm0, [rcx + rax*4]
    movss xmm1, [rdx + rax*4]
    movss xmm2, [r8  + rax*4]
    movss xmm3, [r9  + rax*4]

    movaps xmm4, xmm1
    subss  xmm4, xmm3
    mulss  xmm4, xmm0
    movss  [r10 + rax*4], xmm4

    movaps xmm4, xmm0
    mulss  xmm4, xmm2
    movss  [r11 + rax*4], xmm4

    movaps xmm4, xmm6
    subss  xmm4, xmm2
    mulss  xmm4, xmm0
    movaps xmm5, xmm3
    mulss  xmm5, xmm5
    movaps xmm1, xmm6
    subss  xmm1, xmm5
    mulss  xmm4, xmm1
    movss  [rdi + rax*4], xmm4

    inc  rax
    jmp  .Lgb1_1

.Lgb1_done:
    movaps xmm6, [rsp + 0]
    add  rsp, 24
    pop  rsi
    pop  rdi
    pop  rbx
    pop  rbp
    ret


/* ============================================================================
 * Phase 4 (Denoising Autoencoder) SSE2 Kernels — Windows x64 ABI (Intel syntax)
 * ============================================================================ */

    .section .rdata,"dr"
    .align 16
.L_dae_one_f32:
    .long 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000

    .text

/* void dae_relu_forward_asm(float* x, size_t n)
 *   rcx = x, rdx = n
 */
    .globl dae_relu_forward_asm
    .def dae_relu_forward_asm; .scl 2; .type 32; .endef
dae_relu_forward_asm:
    xorps xmm0, xmm0
.L_rf_loop8:
    cmp rdx, 8
    jb .L_rf_loop4
    movups xmm1, [rcx]
    movups xmm2, [rcx + 16]
    maxps xmm1, xmm0
    maxps xmm2, xmm0
    movups [rcx], xmm1
    movups [rcx + 16], xmm2
    add rcx, 32
    sub rdx, 8
    jmp .L_rf_loop8
.L_rf_loop4:
    cmp rdx, 4
    jb .L_rf_tail
    movups xmm1, [rcx]
    maxps xmm1, xmm0
    movups [rcx], xmm1
    add rcx, 16
    sub rdx, 4
.L_rf_tail:
    test rdx, rdx
    jz .L_rf_done
.L_rf_scalar:
    movss xmm1, [rcx]
    maxss xmm1, xmm0
    movss [rcx], xmm1
    add rcx, 4
    dec rdx
    jnz .L_rf_scalar
.L_rf_done:
    ret


/* void dae_relu_backward_asm(const float* act, const float* grad_in, float* grad_out, size_t n)
 *   rcx = act, rdx = grad_in, r8 = grad_out, r9 = n
 */
    .globl dae_relu_backward_asm
    .def dae_relu_backward_asm; .scl 2; .type 32; .endef
dae_relu_backward_asm:
    xorps xmm0, xmm0
.L_rb_loop4:
    cmp r9, 4
    jb .L_rb_tail
    movups xmm1, [rcx]
    movups xmm2, [rdx]
    movaps xmm3, xmm0
    cmpltps xmm3, xmm1
    andps xmm2, xmm3
    movups [r8], xmm2
    add rcx, 16
    add rdx, 16
    add r8, 16
    sub r9, 4
    jmp .L_rb_loop4
.L_rb_tail:
    test r9, r9
    jz .L_rb_done
.L_rb_scalar:
    movss xmm1, [rcx]
    movss xmm2, [rdx]
    movaps xmm3, xmm0
    cmpltss xmm3, xmm1
    andps xmm2, xmm3
    movss [r8], xmm2
    add rcx, 4
    add rdx, 4
    add r8, 4
    dec r9
    jnz .L_rb_scalar
.L_rb_done:
    ret


/* double mse_sigmoid_grad_asm(const float* pred, const float* target, float* dz4, size_t n, float scale)
 *   rcx = pred, rdx = target, r8 = dz4, r9 = n, [rbp+48] = scale (float)
 *   Returns sum((pred[i] - target[i])^2) in xmm0 (double)
 *   Writes dz4[i] = scale * (pred[i] - target[i]) * pred[i] * (1.0f - pred[i])
 */
    .globl mse_sigmoid_grad_asm
    .def mse_sigmoid_grad_asm; .scl 2; .type 32; .endef
mse_sigmoid_grad_asm:
    push rbp
    mov rbp, rsp

    xorpd xmm0, xmm0
    movaps xmm1, [rip + .L_dae_one_f32]
    movss xmm2, [rbp + 48]
    shufps xmm2, xmm2, 0

.L_msg_loop4:
    cmp r9, 4
    jb .L_msg_reduce
    movups xmm3, [rcx]
    movups xmm4, [rdx]
    movaps xmm5, xmm3
    subps xmm5, xmm4

    /* double-precision squared-error accumulation */
    cvtps2pd xmm4, xmm5
    mulpd xmm4, xmm4
    addpd xmm0, xmm4
    movhlps xmm4, xmm5
    cvtps2pd xmm4, xmm4
    mulpd xmm4, xmm4
    addpd xmm0, xmm4

    /* dz4 = scale * diff * yh * (1 - yh) */
    movaps xmm4, xmm1
    subps xmm4, xmm3
    mulps xmm4, xmm3
    mulps xmm5, xmm2
    mulps xmm5, xmm4
    movups [r8], xmm5

    add rcx, 16
    add rdx, 16
    add r8, 16
    sub r9, 4
    jmp .L_msg_loop4

.L_msg_reduce:
    movapd xmm4, xmm0
    unpckhpd xmm4, xmm4
    addsd xmm0, xmm4

    test r9, r9
    jz .L_msg_done
.L_msg_scalar:
    movss xmm3, [rcx]
    movss xmm4, [rdx]
    movaps xmm5, xmm3
    subss xmm5, xmm4

    cvtss2sd xmm4, xmm5
    mulsd xmm4, xmm4
    addsd xmm0, xmm4

    movss xmm4, xmm1
    subss xmm4, xmm3
    mulss xmm4, xmm3
    mulss xmm5, xmm2
    mulss xmm5, xmm4
    movss [r8], xmm5

    add rcx, 4
    add rdx, 4
    add r8, 4
    dec r9
    jnz .L_msg_scalar

.L_msg_done:
    pop rbp
    ret


/* void bias_grad_sum_asm(const float* dZ, float* db, int M, int N)
 *   rcx = dZ, rdx = db, r8d = M, r9d = N
 */
    .globl bias_grad_sum_asm
    .def bias_grad_sum_asm; .scl 2; .type 32; .endef
bias_grad_sum_asm:
    movsxd r8, r8d
    movsxd r9, r9d
    xorps xmm0, xmm0

    /* Zero db[0..N-1] */
    mov r10, rdx
    mov r11, r9
.L_bgs_z4:
    cmp r11, 4
    jb .L_bgs_z1
    movups [r10], xmm0
    add r10, 16
    sub r11, 4
    jmp .L_bgs_z4
.L_bgs_z1:
    test r11, r11
    jz .L_bgs_rows
.L_bgs_z1_loop:
    movss [r10], xmm0
    add r10, 4
    dec r11
    jnz .L_bgs_z1_loop

.L_bgs_rows:
    test r8, r8
    jle .L_bgs_done
.L_bgs_row_loop:
    mov r10, rdx
    mov r11, r9
.L_bgs_c4:
    cmp r11, 4
    jb .L_bgs_c1
    movups xmm0, [r10]
    movups xmm1, [rcx]
    addps xmm0, xmm1
    movups [r10], xmm0
    add r10, 16
    add rcx, 16
    sub r11, 4
    jmp .L_bgs_c4
.L_bgs_c1:
    test r11, r11
    jz .L_bgs_next_row
.L_bgs_c1_loop:
    movss xmm0, [r10]
    addss xmm0, [rcx]
    movss [r10], xmm0
    add r10, 4
    add rcx, 4
    dec r11
    jnz .L_bgs_c1_loop
.L_bgs_next_row:
    dec r8
    jnz .L_bgs_row_loop

.L_bgs_done:
    ret
