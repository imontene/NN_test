/*
 * Fashion-MNIST Denoising Autoencoder (784 -> 128 -> 32 -> 128 -> 784, MSE, AdamW)
 * Core GEMM, ReLU, MSE+Sigmoid grad, bias reduction, and AdamW in x86-64 SSE2 ASM (GAS).
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <time.h>
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

#include "kernels.h"

#define IN_DIM 784
#define H1_DIM 128
#define LATENT_DIM 32
#define H2_DIM 128
#define OUT_DIM 784
#define N_TRAIN 20000
#define N_TEST 5000
#define N_STREAM 1000

static const int SAMPLE_INDICES[10] = {19, 2, 1, 13, 6, 8, 4, 9, 18, 0};

static double now_seconds(void) {
#ifdef _WIN32
    static LARGE_INTEGER freq = {0};
    if (freq.QuadPart == 0) QueryPerformanceFrequency(&freq);
    LARGE_INTEGER ctr;
    QueryPerformanceCounter(&ctr);
    return (double)ctr.QuadPart / (double)freq.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
#endif
}

static float* alloc_f32(size_t n) {
    float* p = (float*)calloc(n ? n : 1, sizeof(float));
    if (!p) { fprintf(stderr, "OOM (%zu floats)\n", n); exit(1); }
    return p;
}

static float* read_f32_bin(const char* path, size_t count) {
    FILE* f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "Failed to open %s\n", path); exit(1); }
    float* buf = alloc_f32(count);
    size_t got = fread(buf, sizeof(float), count, f);
    fclose(f);
    if (got != count) { fprintf(stderr, "Short read on %s\n", path); exit(1); }
    return buf;
}

typedef struct { uint64_t state; } SplitMix64;

static uint64_t sm64_next_u64(SplitMix64* rng) {
    rng->state += 0x9E3779B97F4A7C15ULL;
    uint64_t z = rng->state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static double sm64_next_f64_open01(SplitMix64* rng) {
    return ((double)(sm64_next_u64(rng) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
}

static void sm64_fill_normal_f32(SplitMix64* rng, float* out, size_t n, double std_dev) {
    const double TWO_PI = 6.283185307179586476925286766559;
    for (size_t i = 0; i < n; i += 2) {
        double u1 = sm64_next_f64_open01(rng);
        double u2 = sm64_next_f64_open01(rng);
        double r = sqrt(-2.0 * log(u1)) * std_dev;
        double th = TWO_PI * u2;
        out[i] = (float)(r * cos(th));
        if (i + 1 < n) out[i + 1] = (float)(r * sin(th));
    }
}

static void sm64_shuffle(SplitMix64* rng, int* idx, int n) {
    for (int i = 0; i < n; ++i) idx[i] = i;
    for (int i = n - 1; i > 0; --i) {
        int j = (int)(sm64_next_u64(rng) % (uint64_t)(i + 1));
        int tmp = idx[i]; idx[i] = idx[j]; idx[j] = tmp;
    }
}

static void dispatch_matmul_add_bias(const float* A, const float* B, const float* bias, float* C,
                                     int M, int K, int N, int threads) {
#ifdef _OPENMP
    if (threads > 1 && M >= 16 && (long long)M * K * N >= 500000LL) {
#pragma omp parallel
        {
            int tid = omp_get_thread_num(), nt = omp_get_num_threads();
            int r0 = (M * tid) / nt, r1 = (M * (tid + 1)) / nt;
            if (r0 < r1)
                matmul_add_bias_asm(A + (size_t)r0 * K, B, bias, C + (size_t)r0 * N, r1 - r0, K, N);
        }
        return;
    }
#else
    (void)threads;
#endif
    matmul_add_bias_asm(A, B, bias, C, M, K, N);
}

static void dispatch_matmul_a_bt(const float* A, const float* B, float* C,
                                 int M, int K, int N, int threads) {
#ifdef _OPENMP
    if (threads > 1 && M >= 16 && (long long)M * K * N >= 500000LL) {
#pragma omp parallel
        {
            int tid = omp_get_thread_num(), nt = omp_get_num_threads();
            int r0 = (M * tid) / nt, r1 = (M * (tid + 1)) / nt;
            if (r0 < r1)
                matmul_a_bt_asm(A + (size_t)r0 * K, B, C + (size_t)r0 * N, r1 - r0, K, N);
        }
        return;
    }
#else
    (void)threads;
#endif
    matmul_a_bt_asm(A, B, C, M, K, N);
}

static void dispatch_matmul_at_b(const float* A, const float* B, float* C,
                                 int M, int K, int N, int threads) {
    memset(C, 0, (size_t)M * N * sizeof(float));
#ifdef _OPENMP
    if (threads > 1 && M >= 16 && (long long)M * K * N >= 500000LL) {
#pragma omp parallel
        {
            int tid = omp_get_thread_num(), nt = omp_get_num_threads();
            int r0 = (M * tid) / nt, r1 = (M * (tid + 1)) / nt;
            if (r0 < r1)
                matmul_at_b_accum_asm(A + r0, B, C + (size_t)r0 * N, r1 - r0, K, N, M);
        }
        return;
    }
#else
    (void)threads;
#endif
    matmul_at_b_accum_asm(A, B, C, M, K, N, M);
}

typedef struct { float *data, *grad, *m, *v; size_t n; int use_wd; } Param;

static Param param_new(size_t n, int use_wd) {
    Param p = { alloc_f32(n), alloc_f32(n), alloc_f32(n), alloc_f32(n), n, use_wd };
    return p;
}

static void param_free(Param* p) { free(p->data); free(p->grad); free(p->m); free(p->v); }

typedef struct {
    Param W1, b1, W2, b2, W3, b3, W4, b4;
    Param* all_params[8];
    int step_num;

    float *x_noisy_b, *x_clean_b, *h1, *z, *h2, *y_hat;
    float *dz4, *dh2, *dz3, *dz, *dz2, *dh1, *dz1;
} DenoisingAE;

static void dae_init(DenoisingAE* ae, SplitMix64* rng, int max_b) {
    memset(ae, 0, sizeof(*ae));
    ae->W1 = param_new(IN_DIM * H1_DIM, 1); sm64_fill_normal_f32(rng, ae->W1.data, ae->W1.n, sqrt(2.0 / IN_DIM));
    ae->b1 = param_new(H1_DIM, 0);
    ae->W2 = param_new(H1_DIM * LATENT_DIM, 1); sm64_fill_normal_f32(rng, ae->W2.data, ae->W2.n, sqrt(2.0 / H1_DIM));
    ae->b2 = param_new(LATENT_DIM, 0);
    ae->W3 = param_new(LATENT_DIM * H2_DIM, 1); sm64_fill_normal_f32(rng, ae->W3.data, ae->W3.n, sqrt(2.0 / LATENT_DIM));
    ae->b3 = param_new(H2_DIM, 0);
    ae->W4 = param_new(H2_DIM * OUT_DIM, 1); sm64_fill_normal_f32(rng, ae->W4.data, ae->W4.n, sqrt(1.0 / H2_DIM));
    ae->b4 = param_new(OUT_DIM, 0);

    ae->all_params[0] = &ae->W1; ae->all_params[1] = &ae->b1;
    ae->all_params[2] = &ae->W2; ae->all_params[3] = &ae->b2;
    ae->all_params[4] = &ae->W3; ae->all_params[5] = &ae->b3;
    ae->all_params[6] = &ae->W4; ae->all_params[7] = &ae->b4;

    ae->x_noisy_b = alloc_f32((size_t)max_b * IN_DIM);
    ae->x_clean_b = alloc_f32((size_t)max_b * OUT_DIM);
    ae->h1 = alloc_f32((size_t)max_b * H1_DIM);
    ae->z = alloc_f32((size_t)max_b * LATENT_DIM);
    ae->h2 = alloc_f32((size_t)max_b * H2_DIM);
    ae->y_hat = alloc_f32((size_t)max_b * OUT_DIM);
    ae->dz4 = alloc_f32((size_t)max_b * OUT_DIM);
    ae->dh2 = alloc_f32((size_t)max_b * H2_DIM);
    ae->dz3 = alloc_f32((size_t)max_b * H2_DIM);
    ae->dz = alloc_f32((size_t)max_b * LATENT_DIM);
    ae->dz2 = alloc_f32((size_t)max_b * LATENT_DIM);
    ae->dh1 = alloc_f32((size_t)max_b * H1_DIM);
    ae->dz1 = alloc_f32((size_t)max_b * H1_DIM);
}

static size_t dae_total_params(const DenoisingAE* ae) {
    size_t s = 0;
    for (int i = 0; i < 8; ++i) s += ae->all_params[i]->n;
    return s;
}

static double dae_train_batch(
    DenoisingAE* ae, const float* X_noisy, const float* X_clean, const int* bidx,
    int b, float lr, float wd, int threads
) {
    for (int i = 0; i < b; ++i) {
        size_t src = (size_t)bidx[i] * IN_DIM;
        size_t dst = (size_t)i * IN_DIM;
        memcpy(ae->x_noisy_b + dst, X_noisy + src, IN_DIM * sizeof(float));
        memcpy(ae->x_clean_b + dst, X_clean + src, OUT_DIM * sizeof(float));
    }

    /* Forward */
    dispatch_matmul_add_bias(ae->x_noisy_b, ae->W1.data, ae->b1.data, ae->h1, b, IN_DIM, H1_DIM, threads);
    dae_relu_forward_asm(ae->h1, (size_t)b * H1_DIM);

    dispatch_matmul_add_bias(ae->h1, ae->W2.data, ae->b2.data, ae->z, b, H1_DIM, LATENT_DIM, threads);
    dae_relu_forward_asm(ae->z, (size_t)b * LATENT_DIM);

    dispatch_matmul_add_bias(ae->z, ae->W3.data, ae->b3.data, ae->h2, b, LATENT_DIM, H2_DIM, threads);
    dae_relu_forward_asm(ae->h2, (size_t)b * H2_DIM);

    size_t n_out = (size_t)b * OUT_DIM;
    dispatch_matmul_add_bias(ae->h2, ae->W4.data, ae->b4.data, ae->y_hat, b, H2_DIM, OUT_DIM, threads);
    for (size_t i = 0; i < n_out; ++i) ae->y_hat[i] = 1.0f / (1.0f + expf(-ae->y_hat[i]));

    float scale = 2.0f / (float)n_out;
    double sq_sum = mse_sigmoid_grad_asm(ae->y_hat, ae->x_clean_b, ae->dz4, n_out, scale);

    /* Backward */
    dispatch_matmul_at_b(ae->h2, ae->dz4, ae->W4.grad, H2_DIM, b, OUT_DIM, threads);
    bias_grad_sum_asm(ae->dz4, ae->b4.grad, b, OUT_DIM);

    dispatch_matmul_a_bt(ae->dz4, ae->W4.data, ae->dh2, b, OUT_DIM, H2_DIM, threads);
    dae_relu_backward_asm(ae->h2, ae->dh2, ae->dz3, (size_t)b * H2_DIM);

    dispatch_matmul_at_b(ae->z, ae->dz3, ae->W3.grad, LATENT_DIM, b, H2_DIM, threads);
    bias_grad_sum_asm(ae->dz3, ae->b3.grad, b, H2_DIM);

    dispatch_matmul_a_bt(ae->dz3, ae->W3.data, ae->dz, b, H2_DIM, LATENT_DIM, threads);
    dae_relu_backward_asm(ae->z, ae->dz, ae->dz2, (size_t)b * LATENT_DIM);

    dispatch_matmul_at_b(ae->h1, ae->dz2, ae->W2.grad, H1_DIM, b, LATENT_DIM, threads);
    bias_grad_sum_asm(ae->dz2, ae->b2.grad, b, LATENT_DIM);

    dispatch_matmul_a_bt(ae->dz2, ae->W2.data, ae->dh1, b, LATENT_DIM, H1_DIM, threads);
    dae_relu_backward_asm(ae->h1, ae->dh1, ae->dz1, (size_t)b * H1_DIM);

    dispatch_matmul_at_b(ae->x_noisy_b, ae->dz1, ae->W1.grad, IN_DIM, b, H1_DIM, threads);
    bias_grad_sum_asm(ae->dz1, ae->b1.grad, b, H1_DIM);

    /* AdamW in SSE2 ASM */
    ++ae->step_num;
    float bc1 = (float)(1.0 / (1.0 - pow(0.9, ae->step_num)));
    float bc2 = (float)(1.0 / (1.0 - pow(0.999, ae->step_num)));
    for (int i = 0; i < 8; ++i) {
        Param* p = ae->all_params[i];
        adamw_step_asm(p->data, p->m, p->v, p->grad, p->n, lr, p->use_wd ? wd : 0.0f, bc1, bc2);
    }
    return sq_sum / (double)n_out;
}

static void dae_reconstruct_batch(const DenoisingAE* ae, const float* X_noisy, int n, int eval_b, int threads, float* out) {
    float* eh1 = alloc_f32((size_t)eval_b * H1_DIM);
    float* ez = alloc_f32((size_t)eval_b * LATENT_DIM);
    float* eh2 = alloc_f32((size_t)eval_b * H2_DIM);
    for (int s = 0; s < n; s += eval_b) {
        int b = n - s; if (b > eval_b) b = eval_b;
        const float* xptr = X_noisy + (size_t)s * IN_DIM;
        float* optr = out + (size_t)s * OUT_DIM;
        dispatch_matmul_add_bias(xptr, ae->W1.data, ae->b1.data, eh1, b, IN_DIM, H1_DIM, threads);
        dae_relu_forward_asm(eh1, (size_t)b * H1_DIM);
        dispatch_matmul_add_bias(eh1, ae->W2.data, ae->b2.data, ez, b, H1_DIM, LATENT_DIM, threads);
        dae_relu_forward_asm(ez, (size_t)b * LATENT_DIM);
        dispatch_matmul_add_bias(ez, ae->W3.data, ae->b3.data, eh2, b, LATENT_DIM, H2_DIM, threads);
        dae_relu_forward_asm(eh2, (size_t)b * H2_DIM);
        dispatch_matmul_add_bias(eh2, ae->W4.data, ae->b4.data, optr, b, H2_DIM, OUT_DIM, threads);
        for (size_t i = 0; i < (size_t)b * OUT_DIM; ++i) optr[i] = 1.0f / (1.0f + expf(-optr[i]));
    }
    free(eh1); free(ez); free(eh2);
}

static void dae_denoise_1by1(const DenoisingAE* ae, const float* X_noisy, int n, float* out) {
    float sh1[H1_DIM], sz[LATENT_DIM], sh2[H2_DIM];
    for (int i = 0; i < n; ++i) {
        const float* x = X_noisy + (size_t)i * IN_DIM;
        float* y = out + (size_t)i * OUT_DIM;
        matmul_add_bias_asm(x, ae->W1.data, ae->b1.data, sh1, 1, IN_DIM, H1_DIM);
        dae_relu_forward_asm(sh1, H1_DIM);
        matmul_add_bias_asm(sh1, ae->W2.data, ae->b2.data, sz, 1, H1_DIM, LATENT_DIM);
        dae_relu_forward_asm(sz, LATENT_DIM);
        matmul_add_bias_asm(sz, ae->W3.data, ae->b3.data, sh2, 1, LATENT_DIM, H2_DIM);
        dae_relu_forward_asm(sh2, H2_DIM);
        matmul_add_bias_asm(sh2, ae->W4.data, ae->b4.data, y, 1, H2_DIM, OUT_DIM);
        for (int d = 0; d < OUT_DIM; ++d) y[d] = 1.0f / (1.0f + expf(-y[d]));
    }
}

typedef struct { int epoch; double train_mse, test_mse, test_psnr, train_s, eval_s; } Rec;

int main(int argc, char** argv) {
    const char* data_dir = NULL;
    const char* json_out = NULL;
    int epochs = 10, batch_size = 64, threads = 1;
    float lr = 2e-3f, wd = 1e-4f;
    uint64_t seed = 42;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--data-dir") == 0 && i + 1 < argc) data_dir = argv[++i];
        else if (strcmp(argv[i], "--epochs") == 0 && i + 1 < argc) epochs = atoi(argv[++i]);
        else if (strcmp(argv[i], "--batch-size") == 0 && i + 1 < argc) batch_size = atoi(argv[++i]);
        else if (strcmp(argv[i], "--lr") == 0 && i + 1 < argc) lr = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--weight-decay") == 0 && i + 1 < argc) wd = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) seed = strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) threads = atoi(argv[++i]);
        else if (strcmp(argv[i], "--json-out") == 0 && i + 1 < argc) json_out = argv[++i];
    }
    if (!data_dir) { fprintf(stderr, "Missing --data-dir\n"); return 1; }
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

    char p[512];
    double t_load0 = now_seconds();
    snprintf(p, sizeof(p), "%s/train_clean.bin", data_dir); float* train_clean = read_f32_bin(p, (size_t)N_TRAIN * IN_DIM);
    snprintf(p, sizeof(p), "%s/train_noisy.bin", data_dir); float* train_noisy = read_f32_bin(p, (size_t)N_TRAIN * IN_DIM);
    snprintf(p, sizeof(p), "%s/test_clean.bin", data_dir);  float* test_clean  = read_f32_bin(p, (size_t)N_TEST * IN_DIM);
    snprintf(p, sizeof(p), "%s/test_noisy.bin", data_dir);  float* test_noisy  = read_f32_bin(p, (size_t)N_TEST * IN_DIM);
    double load_time_s = now_seconds() - t_load0;

    SplitMix64 rng = { seed };
    double t_init0 = now_seconds();
    DenoisingAE ae;
    dae_init(&ae, &rng, batch_size);
    double init_time_s = now_seconds() - t_init0;

    printf("[ASM x86-64 SSE] DAE(784->128->32->128->784) | params=%zu | %s | threads=%d | epochs=%d | B=%d\n",
           dae_total_params(&ae), runtime_str, threads, epochs, batch_size);
    fflush(stdout);

    int* indices = (int*)malloc((size_t)N_TRAIN * sizeof(int));
    float* recon = alloc_f32((size_t)N_TEST * OUT_DIM);
    float* stream_out = alloc_f32((size_t)N_STREAM * OUT_DIM);
    Rec* history = (Rec*)malloc((size_t)epochs * sizeof(Rec));
    double total_train_s = 0.0, total_eval_s = 0.0;

    for (int ep = 1; ep <= epochs; ++ep) {
        double t0 = now_seconds();
        sm64_shuffle(&rng, indices, N_TRAIN);
        double mse_sum = 0.0; int nb = 0;
        for (int s = 0; s < N_TRAIN; s += batch_size) {
            int b = N_TRAIN - s; if (b > batch_size) b = batch_size;
            mse_sum += dae_train_batch(&ae, train_noisy, train_clean, indices + s, b, lr, wd, threads);
            ++nb;
        }
        double ep_train_s = now_seconds() - t0;
        total_train_s += ep_train_s;

        double te0 = now_seconds();
        dae_reconstruct_batch(&ae, test_noisy, N_TEST, 128, threads, recon);
        double ep_eval_s = now_seconds() - te0;
        total_eval_s += ep_eval_s;

        double tmse = 0.0;
        size_t n_tot = (size_t)N_TEST * OUT_DIM;
        for (size_t i = 0; i < n_tot; ++i) {
            double d = (double)recon[i] - (double)test_clean[i];
            tmse += d * d;
        }
        tmse /= (double)n_tot;
        double tpsnr = 10.0 * log10(1.0 / tmse);
        history[ep - 1] = (Rec){ ep, mse_sum / nb, tmse, tpsnr, ep_train_s, ep_eval_s };
        printf("  Epoch %2d/%d | train_mse=%.5f | test_mse=%.5f | PSNR=%.2f dB | train=%.3fs\n",
               ep, epochs, mse_sum / nb, tmse, tpsnr, ep_train_s);
        fflush(stdout);
    }

    double ts0 = now_seconds();
    dae_denoise_1by1(&ae, test_noisy, N_STREAM, stream_out);
    double infer_1000_s = now_seconds() - ts0;
    double infer_ips = (double)N_STREAM / infer_1000_s;

    dae_reconstruct_batch(&ae, test_noisy, N_TEST, 128, threads, recon);
    double final_mse = 0.0;
    size_t n_tot = (size_t)N_TEST * OUT_DIM;
    for (size_t i = 0; i < n_tot; ++i) {
        double d = (double)recon[i] - (double)test_clean[i];
        final_mse += d * d;
    }
    final_mse /= (double)n_tot;
    double final_psnr = 10.0 * log10(1.0 / final_mse);
    double train_ips = (double)(N_TRAIN * epochs) / total_train_s;

    printf("[ASM x86-64 SSE] Done | train=%.3fs (%.0f img/s) | infer_1000(B=1)=%.3fs (%.0f img/s) | test_mse=%.5f | PSNR=%.2f dB\n",
           total_train_s, train_ips, infer_1000_s, infer_ips, final_mse, final_psnr);

    if (json_out) {
        FILE* out = fopen(json_out, "w");
        if (!out) return 1;
        fprintf(out, "{\n");
        fprintf(out, "  \"language\": \"ASM (x86-64 SSE)\",\n");
        fprintf(out, "  \"runtime\": \"%s\",\n", runtime_str);
        fprintf(out, "  \"threads\": %d,\n", threads);
        fprintf(out, "  \"parameters\": %zu,\n", dae_total_params(&ae));
        fprintf(out, "  \"epochs\": %d,\n", epochs);
        fprintf(out, "  \"batch_size\": %d,\n", batch_size);
        fprintf(out, "  \"lr\": %.8f,\n", lr);
        fprintf(out, "  \"weight_decay\": %.8f,\n", wd);
        fprintf(out, "  \"seed\": %llu,\n", (unsigned long long)seed);
        fprintf(out, "  \"load_time_s\": %.8f,\n", load_time_s);
        fprintf(out, "  \"init_time_s\": %.8f,\n", init_time_s);
        fprintf(out, "  \"total_train_time_s\": %.8f,\n", total_train_s);
        fprintf(out, "  \"total_eval_time_s\": %.8f,\n", total_eval_s);
        fprintf(out, "  \"train_img_per_sec\": %.8f,\n", train_ips);
        fprintf(out, "  \"infer_1000_s\": %.8f,\n", infer_1000_s);
        fprintf(out, "  \"infer_img_per_sec\": %.8f,\n", infer_ips);
        fprintf(out, "  \"final_train_mse\": %.8f,\n", history[epochs - 1].train_mse);
        fprintf(out, "  \"final_test_mse\": %.8f,\n", final_mse);
        fprintf(out, "  \"final_test_psnr_db\": %.8f,\n", final_psnr);
        fprintf(out, "  \"sample_indices\": [19, 2, 1, 13, 6, 8, 4, 9, 18, 0],\n");
        fprintf(out, "  \"sample_recon\": [\n");
        for (int s = 0; s < 10; ++s) {
            const float* img = recon + (size_t)SAMPLE_INDICES[s] * OUT_DIM;
            fprintf(out, "    [");
            for (int q = 0; q < OUT_DIM; ++q) fprintf(out, "%.4f%s", img[q], q + 1 < OUT_DIM ? "," : "");
            fprintf(out, "]%s\n", s + 1 < 10 ? "," : "");
        }
        fprintf(out, "  ],\n  \"history\": [\n");
        for (int i = 0; i < epochs; ++i) {
            Rec* h = &history[i];
            fprintf(out, "    {\"epoch\": %d, \"train_mse\": %.8f, \"test_mse\": %.8f, \"test_psnr_db\": %.8f, \"train_time_s\": %.8f, \"eval_time_s\": %.8f}%s\n",
                    h->epoch, h->train_mse, h->test_mse, h->test_psnr, h->train_s, h->eval_s,
                    i + 1 < epochs ? "," : "");
        }
        fprintf(out, "  ]\n}\n");
        fclose(out);
    }

    free(indices); free(recon); free(stream_out); free(history);
    free(train_clean); free(train_noisy); free(test_clean); free(test_noisy);
    for (int i = 0; i < 8; ++i) param_free(ae.all_params[i]);
    free(ae.x_noisy_b); free(ae.x_clean_b); free(ae.h1); free(ae.z); free(ae.h2); free(ae.y_hat);
    free(ae.dz4); free(ae.dh2); free(ae.dz3); free(ae.dz); free(ae.dz2); free(ae.dh1); free(ae.dz1);
    return 0;
}
