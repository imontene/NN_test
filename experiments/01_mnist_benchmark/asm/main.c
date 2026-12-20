/*
 * Minimal C11 harness for the x86-64 SSE Assembly MNIST MLP (784 -> 128 -> 64 -> 10).
 *
 * All compute kernels (>98% of runtime: forward/backward matmuls, ReLU, SGD+Momentum)
 * execute in hand-written GNU Assembler (kernels_sse.S). This harness handles IDX I/O,
 * deterministic SplitMix64 initialization/shuffling, Softmax exp/log, OpenMP 2-thread
 * block dispatch over the ASM micro-kernels, and JSON metrics export.
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

#include "kernels.h"

#define INPUT_DIM 784
#define HIDDEN1_DIM 128
#define HIDDEN2_DIM 64
#define OUTPUT_DIM 10
#define PI_VAL 3.14159265358979323846

static double now_seconds(void) {
#ifdef _WIN32
    static LARGE_INTEGER freq = {0};
    LARGE_INTEGER cnt;
    if (freq.QuadPart == 0) QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&cnt);
    return (double)cnt.QuadPart / (double)freq.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
#endif
}

/* 16-byte aligned heap allocation for optimal SSE movups/cache-line alignment */
static float* alloc_f32(size_t count) {
    size_t bytes = count * sizeof(float);
#ifdef _WIN32
    float* p = (float*)_aligned_malloc(bytes, 32);
#else
    float* p = NULL;
    if (posix_memalign((void**)&p, 32, bytes) != 0) p = NULL;
#endif
    if (!p) {
        fprintf(stderr, "Allocation failed (%zu bytes)\n", bytes);
        exit(1);
    }
    memset(p, 0, bytes);
    return p;
}

static void free_f32(float* p) {
#ifdef _WIN32
    _aligned_free(p);
#else
    free(p);
#endif
}

/* Deterministic SplitMix64 PRNG identical to Python, C++, and Rust */
typedef struct {
    uint64_t state;
} SplitMix64;

static inline uint64_t sm64_next(SplitMix64* rng) {
    rng->state += 0x9E3779B97F4A7C15ULL;
    uint64_t z = rng->state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static inline double sm64_open01(SplitMix64* rng) {
    return (double)((sm64_next(rng) >> 11) + 1ULL) * (1.0 / 9007199254740992.0);
}

static void sm64_fill_normal_f32(SplitMix64* rng, float* out, size_t n, double std_dev) {
    const double two_pi = 2.0 * PI_VAL;
    for (size_t i = 0; i < n; i += 2) {
        double u1 = sm64_open01(rng);
        double u2 = sm64_open01(rng);
        double r = sqrt(-2.0 * log(u1)) * std_dev;
        double theta = two_pi * u2;
        out[i] = (float)(r * cos(theta));
        if (i + 1 < n) out[i + 1] = (float)(r * sin(theta));
    }
}

static void sm64_shuffle(SplitMix64* rng, int* indices, int n) {
    for (int i = 0; i < n; ++i) indices[i] = i;
    for (int i = n - 1; i > 0; --i) {
        int j = (int)(sm64_next(rng) % (uint64_t)(i + 1));
        int tmp = indices[i];
        indices[i] = indices[j];
        indices[j] = tmp;
    }
}

/* MNIST IDX binary loader */
static uint32_t read_be_u32(FILE* f) {
    uint8_t b[4];
    if (fread(b, 1, 4, f) != 4) {
        fprintf(stderr, "Unexpected EOF reading IDX header\n");
        exit(1);
    }
    return ((uint32_t)b[0] << 24) | ((uint32_t)b[1] << 16) | ((uint32_t)b[2] << 8) | (uint32_t)b[3];
}

typedef struct {
    int count;
    float* images;
    uint8_t* labels;
} Dataset;

static Dataset load_mnist_split(const char* img_path, const char* lbl_path) {
    Dataset ds = {0, NULL, NULL};

    FILE* fi = fopen(img_path, "rb");
    if (!fi) {
        fprintf(stderr, "Cannot open %s\n", img_path);
        exit(1);
    }
    uint32_t magic = read_be_u32(fi);
    if (magic != 2051) {
        fprintf(stderr, "Invalid image magic %u\n", magic);
        exit(1);
    }
    uint32_t count = read_be_u32(fi);
    uint32_t rows = read_be_u32(fi);
    uint32_t cols = read_be_u32(fi);
    size_t total = (size_t)count * rows * cols;
    uint8_t* raw = (uint8_t*)malloc(total);
    if (!raw || fread(raw, 1, total, fi) != total) {
        fprintf(stderr, "Failed reading image payload\n");
        exit(1);
    }
    fclose(fi);

    ds.count = (int)count;
    ds.images = alloc_f32(total);
    const float scale = 1.0f / 255.0f;
    for (size_t i = 0; i < total; ++i) ds.images[i] = (float)raw[i] * scale;
    free(raw);

    FILE* fl = fopen(lbl_path, "rb");
    if (!fl) {
        fprintf(stderr, "Cannot open %s\n", lbl_path);
        exit(1);
    }
    uint32_t lmagic = read_be_u32(fl);
    if (lmagic != 2049) {
        fprintf(stderr, "Invalid label magic %u\n", lmagic);
        exit(1);
    }
    uint32_t lcount = read_be_u32(fl);
    ds.labels = (uint8_t*)malloc(lcount);
    if (!ds.labels || fread(ds.labels, 1, lcount, fl) != lcount) {
        fprintf(stderr, "Failed reading label payload\n");
        exit(1);
    }
    fclose(fl);
    return ds;
}

/* Dispatch wrappers: single-thread direct call, or OpenMP block split across ASM kernels */
static void dispatch_matmul_add_bias(
    const float* A, const float* B, const float* bias, float* C,
    int M, int K, int N, int threads
) {
#ifdef _OPENMP
    if (threads > 1 && (long long)M * K * N >= 65536LL) {
#pragma omp parallel num_threads(threads)
        {
            int tid = omp_get_thread_num();
            int nt = omp_get_num_threads();
            /* Keep row blocks multiples of 4 where possible so the 4x8 ASM kernel stays active */
            int blocks4 = (M + 3) / 4;
            int b_start = (blocks4 * tid) / nt;
            int b_end = (blocks4 * (tid + 1)) / nt;
            int r_start = b_start * 4;
            int r_end = b_end * 4;
            if (r_end > M) r_end = M;
            if (r_start < r_end) {
                matmul_add_bias_asm(
                    A + (size_t)r_start * K, B, bias,
                    C + (size_t)r_start * N, r_end - r_start, K, N
                );
            }
        }
        return;
    }
#else
    (void)threads;
#endif
    matmul_add_bias_asm(A, B, bias, C, M, K, N);
}

static void dispatch_matmul_at_b(
    const float* A, const float* B, float* C,
    int M, int K, int N, int threads
) {
#ifdef _OPENMP
    if (threads > 1 && (long long)M * K * N >= 65536LL) {
#pragma omp parallel num_threads(threads)
        {
            int tid = omp_get_thread_num();
            int nt = omp_get_num_threads();
            int blocks4 = (M + 3) / 4;
            int b_start = (blocks4 * tid) / nt;
            int b_end = (blocks4 * (tid + 1)) / nt;
            int r_start = b_start * 4;
            int r_end = b_end * 4;
            if (r_end > M) r_end = M;
            if (r_start < r_end) {
                matmul_at_b_asm(
                    A + r_start, B, C + (size_t)r_start * N,
                    r_end - r_start, K, N, M
                );
            }
        }
        return;
    }
#else
    (void)threads;
#endif
    matmul_at_b_asm(A, B, C, M, K, N, M);
}

static void dispatch_matmul_a_bt(
    const float* A, const float* B, float* C,
    int M, int K, int N, int threads
) {
#ifdef _OPENMP
    if (threads > 1 && (long long)M * K * N >= 65536LL) {
#pragma omp parallel num_threads(threads)
        {
            int tid = omp_get_thread_num();
            int nt = omp_get_num_threads();
            int r_start = (M * tid) / nt;
            int r_end = (M * (tid + 1)) / nt;
            if (r_start < r_end) {
                matmul_a_bt_asm(
                    A + (size_t)r_start * K, B, C + (size_t)r_start * N,
                    r_end - r_start, K, N
                );
            }
        }
        return;
    }
#else
    (void)threads;
#endif
    matmul_a_bt_asm(A, B, C, M, K, N);
}

typedef struct {
    float *W1, *b1, *W2, *b2, *W3, *b3;
    float *vW1, *vb1, *vW2, *vb2, *vW3, *vb3;
    float *Xb, *Z1, *A1, *Z2, *A2, *Z3, *P;
    float *dZ3, *dA2, *dZ2, *dA1, *dZ1;
    float *dW1, *db1, *dW2, *db2, *dW3, *db3;
} MnistMLP;

static MnistMLP mlp_create(SplitMix64* rng, int max_batch) {
    MnistMLP m;
    m.W1 = alloc_f32(INPUT_DIM * HIDDEN1_DIM);
    m.b1 = alloc_f32(HIDDEN1_DIM);
    m.W2 = alloc_f32(HIDDEN1_DIM * HIDDEN2_DIM);
    m.b2 = alloc_f32(HIDDEN2_DIM);
    m.W3 = alloc_f32(HIDDEN2_DIM * OUTPUT_DIM);
    m.b3 = alloc_f32(OUTPUT_DIM);

    sm64_fill_normal_f32(rng, m.W1, INPUT_DIM * HIDDEN1_DIM, sqrt(2.0 / INPUT_DIM));
    sm64_fill_normal_f32(rng, m.W2, HIDDEN1_DIM * HIDDEN2_DIM, sqrt(2.0 / HIDDEN1_DIM));
    sm64_fill_normal_f32(rng, m.W3, HIDDEN2_DIM * OUTPUT_DIM, sqrt(1.0 / HIDDEN2_DIM));

    m.vW1 = alloc_f32(INPUT_DIM * HIDDEN1_DIM);
    m.vb1 = alloc_f32(HIDDEN1_DIM);
    m.vW2 = alloc_f32(HIDDEN1_DIM * HIDDEN2_DIM);
    m.vb2 = alloc_f32(HIDDEN2_DIM);
    m.vW3 = alloc_f32(HIDDEN2_DIM * OUTPUT_DIM);
    m.vb3 = alloc_f32(OUTPUT_DIM);

    m.Xb = alloc_f32((size_t)max_batch * INPUT_DIM);
    m.Z1 = alloc_f32((size_t)max_batch * HIDDEN1_DIM);
    m.A1 = alloc_f32((size_t)max_batch * HIDDEN1_DIM);
    m.Z2 = alloc_f32((size_t)max_batch * HIDDEN2_DIM);
    m.A2 = alloc_f32((size_t)max_batch * HIDDEN2_DIM);
    m.Z3 = alloc_f32((size_t)max_batch * OUTPUT_DIM);
    m.P  = alloc_f32((size_t)max_batch * OUTPUT_DIM);

    m.dZ3 = alloc_f32((size_t)max_batch * OUTPUT_DIM);
    m.dA2 = alloc_f32((size_t)max_batch * HIDDEN2_DIM);
    m.dZ2 = alloc_f32((size_t)max_batch * HIDDEN2_DIM);
    m.dA1 = alloc_f32((size_t)max_batch * HIDDEN1_DIM);
    m.dZ1 = alloc_f32((size_t)max_batch * HIDDEN1_DIM);

    m.dW1 = alloc_f32(INPUT_DIM * HIDDEN1_DIM);
    m.db1 = alloc_f32(HIDDEN1_DIM);
    m.dW2 = alloc_f32(HIDDEN1_DIM * HIDDEN2_DIM);
    m.db2 = alloc_f32(HIDDEN2_DIM);
    m.dW3 = alloc_f32(HIDDEN2_DIM * OUTPUT_DIM);
    m.db3 = alloc_f32(OUTPUT_DIM);
    return m;
}

static void mlp_destroy(MnistMLP* m) {
    free_f32(m->W1);  free_f32(m->b1);  free_f32(m->W2);  free_f32(m->b2);  free_f32(m->W3);  free_f32(m->b3);
    free_f32(m->vW1); free_f32(m->vb1); free_f32(m->vW2); free_f32(m->vb2); free_f32(m->vW3); free_f32(m->vb3);
    free_f32(m->Xb);  free_f32(m->Z1);  free_f32(m->A1);  free_f32(m->Z2);  free_f32(m->A2);  free_f32(m->Z3);  free_f32(m->P);
    free_f32(m->dZ3); free_f32(m->dA2); free_f32(m->dZ2); free_f32(m->dA1); free_f32(m->dZ1);
    free_f32(m->dW1); free_f32(m->db1); free_f32(m->dW2); free_f32(m->db2); free_f32(m->dW3); free_f32(m->db3);
}

static double mlp_train_batch(
    MnistMLP* m, const Dataset* train, const int* batch_idx,
    int b, float lr, float momentum, int threads
) {
    for (int i = 0; i < b; ++i) {
        memcpy(
            m->Xb + (size_t)i * INPUT_DIM,
            train->images + (size_t)batch_idx[i] * INPUT_DIM,
            INPUT_DIM * sizeof(float)
        );
    }

    /* Forward Layer 1 */
    dispatch_matmul_add_bias(m->Xb, m->W1, m->b1, m->Z1, b, INPUT_DIM, HIDDEN1_DIM, threads);
    relu_forward_asm(m->Z1, m->A1, (size_t)b * HIDDEN1_DIM);

    /* Forward Layer 2 */
    dispatch_matmul_add_bias(m->A1, m->W2, m->b2, m->Z2, b, HIDDEN1_DIM, HIDDEN2_DIM, threads);
    relu_forward_asm(m->Z2, m->A2, (size_t)b * HIDDEN2_DIM);

    /* Forward Layer 3 + Softmax + Cross-Entropy */
    dispatch_matmul_add_bias(m->A2, m->W3, m->b3, m->Z3, b, HIDDEN2_DIM, OUTPUT_DIM, threads);

    double loss_sum = 0.0;
    const float inv_b = 1.0f / (float)b;
    for (int i = 0; i < b; ++i) {
        const float* zr = m->Z3 + (size_t)i * OUTPUT_DIM;
        float* pr = m->P + (size_t)i * OUTPUT_DIM;
        float* dzr = m->dZ3 + (size_t)i * OUTPUT_DIM;

        float max_z = zr[0];
        for (int j = 1; j < OUTPUT_DIM; ++j) if (zr[j] > max_z) max_z = zr[j];
        float sum_exp = 0.0f;
        for (int j = 0; j < OUTPUT_DIM; ++j) {
            pr[j] = expf(zr[j] - max_z);
            sum_exp += pr[j];
        }
        float inv_s = 1.0f / sum_exp;
        for (int j = 0; j < OUTPUT_DIM; ++j) pr[j] *= inv_s;

        uint8_t y = train->labels[batch_idx[i]];
        float py = pr[y] > 1e-12f ? pr[y] : 1e-12f;
        loss_sum += -(double)logf(py);

        for (int j = 0; j < OUTPUT_DIM; ++j) dzr[j] = pr[j];
        dzr[y] -= 1.0f;
        for (int j = 0; j < OUTPUT_DIM; ++j) dzr[j] *= inv_b;
    }

    /* Backward Layer 3 */
    dispatch_matmul_at_b(m->A2, m->dZ3, m->dW3, HIDDEN2_DIM, b, OUTPUT_DIM, threads);
    memset(m->db3, 0, OUTPUT_DIM * sizeof(float));
    for (int i = 0; i < b; ++i) {
        const float* dzr = m->dZ3 + (size_t)i * OUTPUT_DIM;
        for (int j = 0; j < OUTPUT_DIM; ++j) m->db3[j] += dzr[j];
    }

    dispatch_matmul_a_bt(m->dZ3, m->W3, m->dA2, b, OUTPUT_DIM, HIDDEN2_DIM, threads);
    relu_backward_asm(m->dA2, m->Z2, m->dZ2, (size_t)b * HIDDEN2_DIM);

    /* Backward Layer 2 */
    dispatch_matmul_at_b(m->A1, m->dZ2, m->dW2, HIDDEN1_DIM, b, HIDDEN2_DIM, threads);
    memset(m->db2, 0, HIDDEN2_DIM * sizeof(float));
    for (int i = 0; i < b; ++i) {
        const float* dzr = m->dZ2 + (size_t)i * HIDDEN2_DIM;
        for (int j = 0; j < HIDDEN2_DIM; ++j) m->db2[j] += dzr[j];
    }

    dispatch_matmul_a_bt(m->dZ2, m->W2, m->dA1, b, HIDDEN2_DIM, HIDDEN1_DIM, threads);
    relu_backward_asm(m->dA1, m->Z1, m->dZ1, (size_t)b * HIDDEN1_DIM);

    /* Backward Layer 1 */
    dispatch_matmul_at_b(m->Xb, m->dZ1, m->dW1, INPUT_DIM, b, HIDDEN1_DIM, threads);
    memset(m->db1, 0, HIDDEN1_DIM * sizeof(float));
    for (int i = 0; i < b; ++i) {
        const float* dzr = m->dZ1 + (size_t)i * HIDDEN1_DIM;
        for (int j = 0; j < HIDDEN1_DIM; ++j) m->db1[j] += dzr[j];
    }

    /* SGD with momentum (ASM SSE) */
    sgd_momentum_asm(m->W3, m->vW3, m->dW3, HIDDEN2_DIM * OUTPUT_DIM, lr, momentum);
    sgd_momentum_asm(m->b3, m->vb3, m->db3, OUTPUT_DIM, lr, momentum);
    sgd_momentum_asm(m->W2, m->vW2, m->dW2, HIDDEN1_DIM * HIDDEN2_DIM, lr, momentum);
    sgd_momentum_asm(m->b2, m->vb2, m->db2, HIDDEN2_DIM, lr, momentum);
    sgd_momentum_asm(m->W1, m->vW1, m->dW1, INPUT_DIM * HIDDEN1_DIM, lr, momentum);
    sgd_momentum_asm(m->b1, m->vb1, m->db1, HIDDEN1_DIM, lr, momentum);

    return loss_sum;
}

static void mlp_evaluate(
    const MnistMLP* m, const Dataset* ds, int eval_batch, int threads,
    double* out_loss, double* out_acc
) {
    float* z1 = alloc_f32((size_t)eval_batch * HIDDEN1_DIM);
    float* a1 = alloc_f32((size_t)eval_batch * HIDDEN1_DIM);
    float* z2 = alloc_f32((size_t)eval_batch * HIDDEN2_DIM);
    float* a2 = alloc_f32((size_t)eval_batch * HIDDEN2_DIM);
    float* z3 = alloc_f32((size_t)eval_batch * OUTPUT_DIM);

    double loss_sum = 0.0;
    int correct = 0;

    for (int start = 0; start < ds->count; start += eval_batch) {
        int b = ds->count - start;
        if (b > eval_batch) b = eval_batch;
        const float* xp = ds->images + (size_t)start * INPUT_DIM;

        dispatch_matmul_add_bias(xp, m->W1, m->b1, z1, b, INPUT_DIM, HIDDEN1_DIM, threads);
        relu_forward_asm(z1, a1, (size_t)b * HIDDEN1_DIM);

        dispatch_matmul_add_bias(a1, m->W2, m->b2, z2, b, HIDDEN1_DIM, HIDDEN2_DIM, threads);
        relu_forward_asm(z2, a2, (size_t)b * HIDDEN2_DIM);

        dispatch_matmul_add_bias(a2, m->W3, m->b3, z3, b, HIDDEN2_DIM, OUTPUT_DIM, threads);

        for (int i = 0; i < b; ++i) {
            const float* zr = z3 + (size_t)i * OUTPUT_DIM;
            float max_z = zr[0];
            int pred = 0;
            for (int j = 1; j < OUTPUT_DIM; ++j) {
                if (zr[j] > max_z) {
                    max_z = zr[j];
                    pred = j;
                }
            }
            float probs[OUTPUT_DIM];
            float sum_exp = 0.0f;
            for (int j = 0; j < OUTPUT_DIM; ++j) {
                probs[j] = expf(zr[j] - max_z);
                sum_exp += probs[j];
            }
            uint8_t y = ds->labels[start + i];
            if (pred == (int)y) ++correct;
            float py = probs[y] / sum_exp;
            if (py < 1e-12f) py = 1e-12f;
            loss_sum += -(double)logf(py);
        }
    }

    free_f32(z1); free_f32(a1); free_f32(z2); free_f32(a2); free_f32(z3);
    *out_loss = loss_sum / (double)ds->count;
    *out_acc = (double)correct / (double)ds->count;
}

typedef struct {
    int epoch;
    double train_loss;
    double test_loss;
    double test_acc;
    double train_s;
    double eval_s;
} EpochRecord;

int main(int argc, char** argv) {
    const char* data_dir = NULL;
    const char* json_out = NULL;
    int epochs = 5;
    int batch_size = 64;
    float lr = 0.05f;
    float momentum = 0.9f;
    uint64_t seed = 42;
    int threads = 1;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--data-dir") == 0 && i + 1 < argc) data_dir = argv[++i];
        else if (strcmp(argv[i], "--epochs") == 0 && i + 1 < argc) epochs = atoi(argv[++i]);
        else if (strcmp(argv[i], "--batch-size") == 0 && i + 1 < argc) batch_size = atoi(argv[++i]);
        else if (strcmp(argv[i], "--lr") == 0 && i + 1 < argc) lr = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--momentum") == 0 && i + 1 < argc) momentum = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) seed = strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) threads = atoi(argv[++i]);
        else if (strcmp(argv[i], "--json-out") == 0 && i + 1 < argc) json_out = argv[++i];
        else {
            fprintf(stderr, "Unknown argument: %s\n", argv[i]);
            return 1;
        }
    }

    if (!data_dir) {
        fprintf(stderr, "Usage: mnist_mlp_asm --data-dir <path> [--epochs 5] [--threads 1] [--json-out file.json]\n");
        return 1;
    }
    if (threads < 1) threads = 1;

#ifdef _OPENMP
    omp_set_num_threads(threads);
    const char* runtime_str = threads > 1
        ? "x86-64 SSE ASM (GAS) + C11 harness (OpenMP 2T)"
        : "x86-64 SSE ASM (GAS) + C11 harness (1T)";
#else
    threads = 1;
    const char* runtime_str = "x86-64 SSE ASM (GAS) + C11 harness (1T)";
#endif

    char p_tr_img[512], p_tr_lbl[512], p_te_img[512], p_te_lbl[512];
    snprintf(p_tr_img, sizeof(p_tr_img), "%s/train-images-idx3-ubyte", data_dir);
    snprintf(p_tr_lbl, sizeof(p_tr_lbl), "%s/train-labels-idx1-ubyte", data_dir);
    snprintf(p_te_img, sizeof(p_te_img), "%s/t10k-images-idx3-ubyte", data_dir);
    snprintf(p_te_lbl, sizeof(p_te_lbl), "%s/t10k-labels-idx1-ubyte", data_dir);

    double t_load0 = now_seconds();
    Dataset train = load_mnist_split(p_tr_img, p_tr_lbl);
    Dataset test = load_mnist_split(p_te_img, p_te_lbl);
    double load_time_s = now_seconds() - t_load0;

    SplitMix64 rng = { seed };
    double t_init0 = now_seconds();
    MnistMLP mlp = mlp_create(&rng, batch_size);
    double init_time_s = now_seconds() - t_init0;

    printf("[ASM x86-64 SSE] %s | threads=%d | epochs=%d | batch_size=%d | lr=%.4g | momentum=%.4g\n",
           runtime_str, threads, epochs, batch_size, lr, momentum);
    fflush(stdout);

    int* indices = (int*)malloc((size_t)train.count * sizeof(int));
    EpochRecord* history = (EpochRecord*)malloc((size_t)epochs * sizeof(EpochRecord));
    double total_train_s = 0.0;
    double total_eval_s = 0.0;

    for (int ep = 1; ep <= epochs; ++ep) {
        double t_ep0 = now_seconds();
        sm64_shuffle(&rng, indices, train.count);
        double loss_sum = 0.0;
        for (int start = 0; start < train.count; start += batch_size) {
            int b = train.count - start;
            if (b > batch_size) b = batch_size;
            loss_sum += mlp_train_batch(&mlp, &train, indices + start, b, lr, momentum, threads);
        }
        double ep_train_s = now_seconds() - t_ep0;
        total_train_s += ep_train_s;

        double t_ev0 = now_seconds();
        double test_loss = 0.0, test_acc = 0.0;
        mlp_evaluate(&mlp, &test, 256, threads, &test_loss, &test_acc);
        double ep_eval_s = now_seconds() - t_ev0;
        total_eval_s += ep_eval_s;

        double train_loss = loss_sum / (double)train.count;
        history[ep - 1] = (EpochRecord){ ep, train_loss, test_loss, test_acc, ep_train_s, ep_eval_s };

        printf("  Epoch %2d/%d | train_loss=%.4f | test_loss=%.4f | test_acc=%.2f%% | train=%.3fs | eval=%.3fs\n",
               ep, epochs, train_loss, test_loss, test_acc * 100.0, ep_train_s, ep_eval_s);
        fflush(stdout);
    }

    /* Dedicated inference timing (average of 5 passes over 10k test images) */
    double t_inf0 = now_seconds();
    double final_test_loss = 0.0, final_test_acc = 0.0;
    for (int pass = 0; pass < 5; ++pass) {
        mlp_evaluate(&mlp, &test, 256, threads, &final_test_loss, &final_test_acc);
    }
    double inference_10k_s = (now_seconds() - t_inf0) / 5.0;
    double train_ips = ((double)train.count * epochs) / total_train_s;
    double infer_ips = (double)test.count / inference_10k_s;

    printf("[ASM x86-64 SSE] Done | total_train=%.3fs (%.0f img/s) | infer_10k=%.1fms | final_acc=%.2f%%\n",
           total_train_s, train_ips, inference_10k_s * 1000.0, final_test_acc * 100.0);

    if (json_out) {
        FILE* out = fopen(json_out, "w");
        if (!out) {
            fprintf(stderr, "Cannot write JSON output: %s\n", json_out);
            return 1;
        }
        fprintf(out, "{\n");
        fprintf(out, "  \"language\": \"ASM (x86-64 SSE)\",\n");
        fprintf(out, "  \"runtime\": \"%s\",\n", runtime_str);
        fprintf(out, "  \"threads\": %d,\n", threads);
        fprintf(out, "  \"epochs\": %d,\n", epochs);
        fprintf(out, "  \"batch_size\": %d,\n", batch_size);
        fprintf(out, "  \"lr\": %.8f,\n", lr);
        fprintf(out, "  \"momentum\": %.8f,\n", momentum);
        fprintf(out, "  \"seed\": %llu,\n", (unsigned long long)seed);
        fprintf(out, "  \"load_time_s\": %.8f,\n", load_time_s);
        fprintf(out, "  \"init_time_s\": %.8f,\n", init_time_s);
        fprintf(out, "  \"total_train_time_s\": %.8f,\n", total_train_s);
        fprintf(out, "  \"total_eval_time_s\": %.8f,\n", total_eval_s);
        fprintf(out, "  \"avg_epoch_train_s\": %.8f,\n", total_train_s / (double)epochs);
        fprintf(out, "  \"train_samples_per_sec\": %.8f,\n", train_ips);
        fprintf(out, "  \"inference_10k_s\": %.8f,\n", inference_10k_s);
        fprintf(out, "  \"inference_samples_per_sec\": %.8f,\n", infer_ips);
        fprintf(out, "  \"final_train_loss\": %.8f,\n", history[epochs - 1].train_loss);
        fprintf(out, "  \"final_test_loss\": %.8f,\n", final_test_loss);
        fprintf(out, "  \"final_test_accuracy\": %.8f,\n", final_test_acc);
        fprintf(out, "  \"history\": [\n");
        for (int i = 0; i < epochs; ++i) {
            EpochRecord* h = &history[i];
            fprintf(out,
                    "    {\"epoch\": %d, \"train_loss\": %.8f, \"test_loss\": %.8f, "
                    "\"test_accuracy\": %.8f, \"train_time_s\": %.8f, \"eval_time_s\": %.8f}%s\n",
                    h->epoch, h->train_loss, h->test_loss, h->test_acc, h->train_s, h->eval_s,
                    (i + 1 < epochs) ? "," : "");
        }
        fprintf(out, "  ]\n");
        fprintf(out, "}\n");
        fclose(out);
    }

    free(indices);
    free(history);
    mlp_destroy(&mlp);
    free_f32(train.images); free(train.labels);
    free_f32(test.images);  free(test.labels);
    return 0;
}
