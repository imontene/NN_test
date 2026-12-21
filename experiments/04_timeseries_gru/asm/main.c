/*
 * Minimal C11 harness for the x86-64 SSE Assembly GRU + BPTT Forecaster (Mackey-Glass).
 *
 * Uses hand-written GNU Assembler (kernels_sse.S) for:
 *   - 4x8 SSE GEMM (matmul_add_bias_asm, matmul_at_b_accum_asm, matmul_a_bt_asm)
 *   - Fused SSE2 GRU BPTT backward step (gru_bwd_part1_asm)
 *   - Vectorized SSE2 residual add (vec_add_asm) and AdamW optimizer (adamw_step_asm)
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

#define HIDDEN_DIM 64
#define SEQ_LEN 48
#define N_TRAIN 6400
#define N_TEST 1600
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

static float* alloc_f32(size_t count) {
    size_t bytes = count * sizeof(float);
#ifdef _WIN32
    float* p = (float*)_aligned_malloc(bytes, 32);
#else
    float* p = NULL;
    if (posix_memalign((void**)&p, 32, bytes) != 0) p = NULL;
#endif
    if (!p) { fprintf(stderr, "Alloc failed\n"); exit(1); }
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

typedef struct { uint64_t state; } SplitMix64;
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
        double u1 = sm64_open01(rng), u2 = sm64_open01(rng);
        double r = sqrt(-2.0 * log(u1)) * std_dev;
        double theta = two_pi * u2;
        out[i] = (float)(r * cos(theta));
        if (i + 1 < n) out[i + 1] = (float)(r * sin(theta));
    }
}
static void sm64_shuffle(SplitMix64* rng, int* idx, int n) {
    for (int i = 0; i < n; ++i) idx[i] = i;
    for (int i = n - 1; i > 0; --i) {
        int j = (int)(sm64_next(rng) % (uint64_t)(i + 1));
        int tmp = idx[i]; idx[i] = idx[j]; idx[j] = tmp;
    }
}

static float* read_f32_bin(const char* path, size_t count) {
    FILE* f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "Cannot open %s\n", path); exit(1); }
    float* buf = alloc_f32(count);
    if (fread(buf, sizeof(float), count, f) != count) exit(1);
    fclose(f);
    return buf;
}

static void dispatch_matmul_add_bias(
    const float* A, const float* B, const float* bias, float* C, int M, int K, int N, int threads
) {
#ifdef _OPENMP
    if (threads > 1 && (long long)M * K * N >= 65536LL) {
#pragma omp parallel num_threads(threads)
        {
            int tid = omp_get_thread_num(), nt = omp_get_num_threads();
            int blocks4 = (M + 3) / 4;
            int r_start = ((blocks4 * tid) / nt) * 4;
            int r_end = ((blocks4 * (tid + 1)) / nt) * 4;
            if (r_end > M) r_end = M;
            if (r_start < r_end)
                matmul_add_bias_asm(A + (size_t)r_start * K, B, bias, C + (size_t)r_start * N, r_end - r_start, K, N);
        }
        return;
    }
#else
    (void)threads;
#endif
    matmul_add_bias_asm(A, B, bias, C, M, K, N);
}

static void dispatch_matmul_at_b_accum(
    const float* A, const float* B, float* C, int M, int K, int N, int threads
) {
#ifdef _OPENMP
    if (threads > 1 && (long long)M * K * N >= 65536LL) {
#pragma omp parallel num_threads(threads)
        {
            int tid = omp_get_thread_num(), nt = omp_get_num_threads();
            int blocks4 = (M + 3) / 4;
            int r_start = ((blocks4 * tid) / nt) * 4;
            int r_end = ((blocks4 * (tid + 1)) / nt) * 4;
            if (r_end > M) r_end = M;
            if (r_start < r_end)
                matmul_at_b_accum_asm(A + r_start, B, C + (size_t)r_start * N, r_end - r_start, K, N, M);
        }
        return;
    }
#else
    (void)threads;
#endif
    matmul_at_b_accum_asm(A, B, C, M, K, N, M);
}

static void dispatch_matmul_a_bt(
    const float* A, const float* B, float* C, int M, int K, int N, int threads
) {
#ifdef _OPENMP
    if (threads > 1 && (long long)M * K * N >= 65536LL) {
#pragma omp parallel num_threads(threads)
        {
            int tid = omp_get_thread_num(), nt = omp_get_num_threads();
            int r_start = (M * tid) / nt, r_end = (M * (tid + 1)) / nt;
            if (r_start < r_end)
                matmul_a_bt_asm(A + (size_t)r_start * K, B, C + (size_t)r_start * N, r_end - r_start, K, N);
        }
        return;
    }
#else
    (void)threads;
#endif
    matmul_a_bt_asm(A, B, C, M, K, N);
}

typedef struct { float *data, *grad, *m, *v; size_t n; int use_wd; } Param;
static Param param_new(size_t n, int use_wd) {
    Param p = { alloc_f32(n), alloc_f32(n), alloc_f32(n), alloc_f32(n), n, use_wd };
    return p;
}
static void param_free(Param* p) { free_f32(p->data); free_f32(p->grad); free_f32(p->m); free_f32(p->v); }

typedef struct {
    Param W_zr, U_zr, b_zr, W_n, U_n, b_n, W_out, b_out;
    Param* all_params[8];
    int step_num;

    float *x_t, *h_hist, *z_hist, *r_hist, *rh_hist, *n_hist;
    float *pre_zr, *pre_n, *dh_next, *dh_prev, *dz, *dpre_n, *drh, *dpre_zr, *dh_from_zr;
} GruForecaster;

static void gru_init(GruForecaster* g, SplitMix64* rng, int max_b) {
    memset(g, 0, sizeof(*g));
    double u_std = sqrt(1.0 / (double)HIDDEN_DIM);
    g->W_zr = param_new(2 * HIDDEN_DIM, 0); sm64_fill_normal_f32(rng, g->W_zr.data, g->W_zr.n, 0.2);
    g->U_zr = param_new(HIDDEN_DIM * 2 * HIDDEN_DIM, 1); sm64_fill_normal_f32(rng, g->U_zr.data, g->U_zr.n, u_std);
    g->b_zr = param_new(2 * HIDDEN_DIM, 0);
    g->W_n  = param_new(HIDDEN_DIM, 0); sm64_fill_normal_f32(rng, g->W_n.data, g->W_n.n, 0.2);
    g->U_n  = param_new(HIDDEN_DIM * HIDDEN_DIM, 1); sm64_fill_normal_f32(rng, g->U_n.data, g->U_n.n, u_std);
    g->b_n  = param_new(HIDDEN_DIM, 0);
    g->W_out = param_new(HIDDEN_DIM, 1); sm64_fill_normal_f32(rng, g->W_out.data, g->W_out.n, u_std);
    g->b_out = param_new(1, 0);

    g->all_params[0] = &g->W_zr; g->all_params[1] = &g->U_zr; g->all_params[2] = &g->b_zr;
    g->all_params[3] = &g->W_n;  g->all_params[4] = &g->U_n;  g->all_params[5] = &g->b_n;
    g->all_params[6] = &g->W_out; g->all_params[7] = &g->b_out;

    size_t bh = (size_t)max_b * HIDDEN_DIM;
    g->x_t = alloc_f32((size_t)max_b);
    g->h_hist = alloc_f32((size_t)(SEQ_LEN + 1) * bh);
    g->z_hist = alloc_f32((size_t)SEQ_LEN * bh);
    g->r_hist = alloc_f32((size_t)SEQ_LEN * bh);
    g->rh_hist = alloc_f32((size_t)SEQ_LEN * bh);
    g->n_hist = alloc_f32((size_t)SEQ_LEN * bh);
    g->pre_zr = alloc_f32((size_t)max_b * 2 * HIDDEN_DIM);
    g->pre_n = alloc_f32(bh);
    g->dh_next = alloc_f32(bh);
    g->dh_prev = alloc_f32(bh);
    g->dz = alloc_f32(bh);
    g->dpre_n = alloc_f32(bh);
    g->drh = alloc_f32(bh);
    g->dpre_zr = alloc_f32((size_t)max_b * 2 * HIDDEN_DIM);
    g->dh_from_zr = alloc_f32(bh);
}

static size_t gru_total_params(const GruForecaster* g) {
    size_t s = 0;
    for (int i = 0; i < 8; ++i) s += g->all_params[i]->n;
    return s;
}

static double gru_train_batch(
    GruForecaster* g, const float* X_all, const float* Y_all, const int* bidx,
    int b, float lr, float wd, int threads
) {
    size_t bh = (size_t)b * HIDDEN_DIM;
    memset(g->h_hist, 0, bh * sizeof(float));

    for (int t = 0; t < SEQ_LEN; ++t) {
        for (int i = 0; i < b; ++i) g->x_t[i] = X_all[(size_t)bidx[i] * SEQ_LEN + t];
        const float* hp = g->h_hist + (size_t)t * bh;
        float* zt = g->z_hist + (size_t)t * bh;
        float* rt = g->r_hist + (size_t)t * bh;
        float* rht = g->rh_hist + (size_t)t * bh;
        float* nt = g->n_hist + (size_t)t * bh;
        float* ht = g->h_hist + (size_t)(t + 1) * bh;

        dispatch_matmul_add_bias(hp, g->U_zr.data, g->b_zr.data, g->pre_zr, b, HIDDEN_DIM, 2 * HIDDEN_DIM, threads);
        for (int i = 0; i < b; ++i) {
            float xi = g->x_t[i];
            float* pz = g->pre_zr + (size_t)i * (2 * HIDDEN_DIM);
            const float* hpi = hp + (size_t)i * HIDDEN_DIM;
            float* zti = zt + (size_t)i * HIDDEN_DIM;
            float* rti = rt + (size_t)i * HIDDEN_DIM;
            float* rhti = rht + (size_t)i * HIDDEN_DIM;
            for (int d = 0; d < HIDDEN_DIM; ++d) {
                zti[d] = 1.0f / (1.0f + expf(-(pz[d] + xi * g->W_zr.data[d])));
                float rv = 1.0f / (1.0f + expf(-(pz[HIDDEN_DIM + d] + xi * g->W_zr.data[HIDDEN_DIM + d])));
                rti[d] = rv;
                rhti[d] = rv * hpi[d];
            }
        }
        dispatch_matmul_add_bias(rht, g->U_n.data, g->b_n.data, g->pre_n, b, HIDDEN_DIM, HIDDEN_DIM, threads);
        for (int i = 0; i < b; ++i) {
            float xi = g->x_t[i];
            size_t off = (size_t)i * HIDDEN_DIM;
            for (int d = 0; d < HIDDEN_DIM; ++d) {
                float nv = tanhf(g->pre_n[off + d] + xi * g->W_n.data[d]);
                nt[off + d] = nv;
                ht[off + d] = (1.0f - zt[off + d]) * nv + zt[off + d] * hp[off + d];
            }
        }
    }

    for (int i = 0; i < 8; ++i) memset(g->all_params[i]->grad, 0, g->all_params[i]->n * sizeof(float));

    const float* h_last = g->h_hist + (size_t)SEQ_LEN * bh;
    double mse_sum = 0.0;
    float scale_d = 2.0f / (float)b;
    for (int i = 0; i < b; ++i) {
        const float* hi = h_last + (size_t)i * HIDDEN_DIM;
        float yh = g->b_out.data[0];
        for (int d = 0; d < HIDDEN_DIM; ++d) yh += hi[d] * g->W_out.data[d];
        float df = yh - Y_all[bidx[i]];
        mse_sum += (double)df * (double)df;
        float dy = df * scale_d;
        g->b_out.grad[0] += dy;
        float* dh0 = g->dh_next + (size_t)i * HIDDEN_DIM;
        for (int d = 0; d < HIDDEN_DIM; ++d) {
            g->W_out.grad[d] += dy * hi[d];
            dh0[d] = dy * g->W_out.data[d];
        }
    }

    /* BPTT backward */
    for (int t = SEQ_LEN - 1; t >= 0; --t) {
        for (int i = 0; i < b; ++i) g->x_t[i] = X_all[(size_t)bidx[i] * SEQ_LEN + t];
        const float* hp = g->h_hist + (size_t)t * bh;
        const float* zt = g->z_hist + (size_t)t * bh;
        const float* rt = g->r_hist + (size_t)t * bh;
        const float* rht = g->rh_hist + (size_t)t * bh;
        const float* nt = g->n_hist + (size_t)t * bh;

        gru_bwd_part1_asm(g->dh_next, hp, zt, nt, g->dz, g->dh_prev, g->dpre_n, bh);

        dispatch_matmul_at_b_accum(rht, g->dpre_n, g->U_n.grad, HIDDEN_DIM, b, HIDDEN_DIM, threads);
        for (int i = 0; i < b; ++i) {
            float xi = g->x_t[i];
            const float* dpn = g->dpre_n + (size_t)i * HIDDEN_DIM;
            for (int d = 0; d < HIDDEN_DIM; ++d) { g->W_n.grad[d] += xi * dpn[d]; g->b_n.grad[d] += dpn[d]; }
        }

        dispatch_matmul_a_bt(g->dpre_n, g->U_n.data, g->drh, b, HIDDEN_DIM, HIDDEN_DIM, threads);

        for (int i = 0; i < b; ++i) {
            size_t off = (size_t)i * HIDDEN_DIM;
            float* dpz = g->dpre_zr + (size_t)i * (2 * HIDDEN_DIM);
            float* dpr = dpz + HIDDEN_DIM;
            for (int d = 0; d < HIDDEN_DIM; ++d) {
                float dr = g->drh[off + d] * hp[off + d];
                g->dh_prev[off + d] += g->drh[off + d] * rt[off + d];
                float zv = zt[off + d], rv = rt[off + d];
                dpz[d] = g->dz[off + d] * zv * (1.0f - zv);
                dpr[d] = dr * rv * (1.0f - rv);
            }
        }

        dispatch_matmul_at_b_accum(hp, g->dpre_zr, g->U_zr.grad, HIDDEN_DIM, b, 2 * HIDDEN_DIM, threads);
        for (int i = 0; i < b; ++i) {
            float xi = g->x_t[i];
            const float* dpzr = g->dpre_zr + (size_t)i * (2 * HIDDEN_DIM);
            for (int d = 0; d < 2 * HIDDEN_DIM; ++d) { g->W_zr.grad[d] += xi * dpzr[d]; g->b_zr.grad[d] += dpzr[d]; }
        }

        dispatch_matmul_a_bt(g->dpre_zr, g->U_zr.data, g->dh_from_zr, b, 2 * HIDDEN_DIM, HIDDEN_DIM, threads);
        vec_add_asm(g->dh_prev, g->dh_from_zr, bh);
        memcpy(g->dh_next, g->dh_prev, bh * sizeof(float));
    }

    /* AdamW update in SSE2 ASM */
    ++g->step_num;
    float bc1 = (float)(1.0 / (1.0 - pow(0.9, g->step_num)));
    float bc2 = (float)(1.0 / (1.0 - pow(0.999, g->step_num)));
    for (int i = 0; i < 8; ++i) {
        Param* p = g->all_params[i];
        adamw_step_asm(p->data, p->m, p->v, p->grad, p->n, lr, p->use_wd ? wd : 0.0f, bc1, bc2);
    }
    return mse_sum / (double)b;
}

static void gru_predict_batch(const GruForecaster* g, const float* X, int n, int eval_b, int threads, float* preds) {
    float* h = alloc_f32((size_t)eval_b * HIDDEN_DIM);
    float* pz = alloc_f32((size_t)eval_b * 2 * HIDDEN_DIM);
    float* rh = alloc_f32((size_t)eval_b * HIDDEN_DIM);
    float* pn = alloc_f32((size_t)eval_b * HIDDEN_DIM);
    float* zb = alloc_f32((size_t)eval_b * HIDDEN_DIM);
    for (int start = 0; start < n; start += eval_b) {
        int b = n - start; if (b > eval_b) b = eval_b;
        memset(h, 0, (size_t)b * HIDDEN_DIM * sizeof(float));
        for (int t = 0; t < SEQ_LEN; ++t) {
            dispatch_matmul_add_bias(h, g->U_zr.data, g->b_zr.data, pz, b, HIDDEN_DIM, 2 * HIDDEN_DIM, threads);
            for (int i = 0; i < b; ++i) {
                float xi = X[(size_t)(start + i) * SEQ_LEN + t];
                float* pzi = pz + (size_t)i * (2 * HIDDEN_DIM);
                size_t off = (size_t)i * HIDDEN_DIM;
                for (int d = 0; d < HIDDEN_DIM; ++d) {
                    zb[off + d] = 1.0f / (1.0f + expf(-(pzi[d] + xi * g->W_zr.data[d])));
                    rh[off + d] = (1.0f / (1.0f + expf(-(pzi[HIDDEN_DIM + d] + xi * g->W_zr.data[HIDDEN_DIM + d])))) * h[off + d];
                }
            }
            dispatch_matmul_add_bias(rh, g->U_n.data, g->b_n.data, pn, b, HIDDEN_DIM, HIDDEN_DIM, threads);
            for (int i = 0; i < b; ++i) {
                float xi = X[(size_t)(start + i) * SEQ_LEN + t];
                size_t off = (size_t)i * HIDDEN_DIM;
                for (int d = 0; d < HIDDEN_DIM; ++d) {
                    float nv = tanhf(pn[off + d] + xi * g->W_n.data[d]);
                    h[off + d] = (1.0f - zb[off + d]) * nv + zb[off + d] * h[off + d];
                }
            }
        }
        for (int i = 0; i < b; ++i) {
            float acc = g->b_out.data[0];
            for (int d = 0; d < HIDDEN_DIM; ++d) acc += h[(size_t)i * HIDDEN_DIM + d] * g->W_out.data[d];
            preds[start + i] = acc;
        }
    }
    free_f32(h); free_f32(pz); free_f32(rh); free_f32(pn); free_f32(zb);
}

static void gru_predict_streaming_1by1(const GruForecaster* g, const float* X, int n, float* preds) {
    float h[HIDDEN_DIM], pz[2 * HIDDEN_DIM], z[HIDDEN_DIM], rh[HIDDEN_DIM], pn[HIDDEN_DIM];
    for (int i = 0; i < n; ++i) {
        memset(h, 0, sizeof(h));
        const float* seq = X + (size_t)i * SEQ_LEN;
        for (int t = 0; t < SEQ_LEN; ++t) {
            float xt = seq[t];
            matmul_add_bias_asm(h, g->U_zr.data, g->b_zr.data, pz, 1, HIDDEN_DIM, 2 * HIDDEN_DIM);
            for (int d = 0; d < HIDDEN_DIM; ++d) {
                z[d] = 1.0f / (1.0f + expf(-(pz[d] + xt * g->W_zr.data[d])));
                rh[d] = (1.0f / (1.0f + expf(-(pz[HIDDEN_DIM + d] + xt * g->W_zr.data[HIDDEN_DIM + d])))) * h[d];
            }
            matmul_add_bias_asm(rh, g->U_n.data, g->b_n.data, pn, 1, HIDDEN_DIM, HIDDEN_DIM);
            for (int d = 0; d < HIDDEN_DIM; ++d) {
                float nv = tanhf(pn[d] + xt * g->W_n.data[d]);
                h[d] = (1.0f - z[d]) * nv + z[d] * h[d];
            }
        }
        float acc = g->b_out.data[0];
        for (int d = 0; d < HIDDEN_DIM; ++d) acc += h[d] * g->W_out.data[d];
        preds[i] = acc;
    }
}

typedef struct { int epoch; double train_mse, test_mse, test_rmse, test_r2, train_s, eval_s; } Rec;

int main(int argc, char** argv) {
    const char* data_dir = NULL;
    const char* json_out = NULL;
    int epochs = 8, batch_size = 32, threads = 1;
    float lr = 3e-3f, wd = 1e-4f;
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
    snprintf(p, sizeof(p), "%s/train_x.bin", data_dir); float* train_x = read_f32_bin(p, (size_t)N_TRAIN * SEQ_LEN);
    snprintf(p, sizeof(p), "%s/train_y.bin", data_dir); float* train_y = read_f32_bin(p, N_TRAIN);
    snprintf(p, sizeof(p), "%s/test_x.bin", data_dir);  float* test_x  = read_f32_bin(p, (size_t)N_TEST * SEQ_LEN);
    snprintf(p, sizeof(p), "%s/test_y.bin", data_dir);  float* test_y  = read_f32_bin(p, N_TEST);
    double load_time_s = now_seconds() - t_load0;

    SplitMix64 rng = { seed };
    double t_init0 = now_seconds();
    GruForecaster gru;
    gru_init(&gru, &rng, batch_size);
    double init_time_s = now_seconds() - t_init0;

    double y_mean = 0.0; for (int i = 0; i < N_TEST; ++i) y_mean += test_y[i]; y_mean /= N_TEST;
    double test_var = 0.0; for (int i = 0; i < N_TEST; ++i) { double d = test_y[i] - y_mean; test_var += d * d; } test_var /= N_TEST;

    printf("[ASM x86-64 SSE] GRU(%d) | params=%zu | %s | threads=%d | epochs=%d | B=%d | T=%d\n",
           HIDDEN_DIM, gru_total_params(&gru), runtime_str, threads, epochs, batch_size, SEQ_LEN);
    fflush(stdout);

    int* indices = (int*)malloc((size_t)N_TRAIN * sizeof(int));
    float* preds = alloc_f32(N_TEST);
    Rec* history = (Rec*)malloc((size_t)epochs * sizeof(Rec));
    double total_train_s = 0.0, total_eval_s = 0.0;

    for (int ep = 1; ep <= epochs; ++ep) {
        double t0 = now_seconds();
        sm64_shuffle(&rng, indices, N_TRAIN);
        double mse_sum = 0.0; int nb = 0;
        for (int start = 0; start < N_TRAIN; start += batch_size) {
            int b = N_TRAIN - start; if (b > batch_size) b = batch_size;
            mse_sum += gru_train_batch(&gru, train_x, train_y, indices + start, b, lr, wd, threads);
            ++nb;
        }
        double ep_train_s = now_seconds() - t0;
        total_train_s += ep_train_s;

        double te0 = now_seconds();
        gru_predict_batch(&gru, test_x, N_TEST, 64, threads, preds);
        double ep_eval_s = now_seconds() - te0;
        total_eval_s += ep_eval_s;

        double tmse = 0.0; for (int i = 0; i < N_TEST; ++i) { double d = preds[i] - test_y[i]; tmse += d * d; } tmse /= N_TEST;
        double trmse = sqrt(tmse), tr2 = 1.0 - tmse / test_var;
        history[ep - 1] = (Rec){ ep, mse_sum / nb, tmse, trmse, tr2, ep_train_s, ep_eval_s };
        printf("  Epoch %2d/%d | train_mse=%.5f | test_rmse=%.4f | R2=%.5f | train=%.3fs\n",
               ep, epochs, mse_sum / nb, trmse, tr2, ep_train_s);
        fflush(stdout);
    }

    double ts0 = now_seconds();
    gru_predict_streaming_1by1(&gru, test_x, N_TEST, preds);
    double stream_s = now_seconds() - ts0;
    double final_mse = 0.0; for (int i = 0; i < N_TEST; ++i) { double d = preds[i] - test_y[i]; final_mse += d * d; } final_mse /= N_TEST;
    double final_rmse = sqrt(final_mse), final_r2 = 1.0 - final_mse / test_var;

    double train_sps = (double)(N_TRAIN * epochs) / total_train_s;
    double stream_steps_ps = (double)(N_TEST * SEQ_LEN) / stream_s;
    printf("[ASM x86-64 SSE] Done | train=%.3fs (%.0f seq/s) | stream_1600=%.3fs (%.0f steps/s) | RMSE=%.4f | R2=%.5f\n",
           total_train_s, train_sps, stream_s, stream_steps_ps, final_rmse, final_r2);

    if (json_out) {
        FILE* out = fopen(json_out, "w");
        if (!out) return 1;
        fprintf(out, "{\n");
        fprintf(out, "  \"language\": \"ASM (x86-64 SSE)\",\n");
        fprintf(out, "  \"runtime\": \"%s\",\n", runtime_str);
        fprintf(out, "  \"threads\": %d,\n", threads);
        fprintf(out, "  \"parameters\": %zu,\n", gru_total_params(&gru));
        fprintf(out, "  \"epochs\": %d,\n", epochs);
        fprintf(out, "  \"batch_size\": %d,\n", batch_size);
        fprintf(out, "  \"seq_len\": %d,\n", SEQ_LEN);
        fprintf(out, "  \"lr\": %.8f,\n", lr);
        fprintf(out, "  \"weight_decay\": %.8f,\n", wd);
        fprintf(out, "  \"seed\": %llu,\n", (unsigned long long)seed);
        fprintf(out, "  \"load_time_s\": %.8f,\n", load_time_s);
        fprintf(out, "  \"init_time_s\": %.8f,\n", init_time_s);
        fprintf(out, "  \"total_train_time_s\": %.8f,\n", total_train_s);
        fprintf(out, "  \"total_eval_time_s\": %.8f,\n", total_eval_s);
        fprintf(out, "  \"train_seq_per_sec\": %.8f,\n", train_sps);
        fprintf(out, "  \"stream_infer_1600_s\": %.8f,\n", stream_s);
        fprintf(out, "  \"stream_steps_per_sec\": %.8f,\n", stream_steps_ps);
        fprintf(out, "  \"final_train_mse\": %.8f,\n", history[epochs - 1].train_mse);
        fprintf(out, "  \"final_test_mse\": %.8f,\n", final_mse);
        fprintf(out, "  \"final_test_rmse\": %.8f,\n", final_rmse);
        fprintf(out, "  \"final_test_r2\": %.8f,\n", final_r2);
        fprintf(out, "  \"sample_truth\": [");
        for (int i = 0; i < 200; ++i) fprintf(out, "%.8f%s", test_y[i], i + 1 < 200 ? ", " : "");
        fprintf(out, "],\n  \"sample_pred\": [");
        for (int i = 0; i < 200; ++i) fprintf(out, "%.8f%s", preds[i], i + 1 < 200 ? ", " : "");
        fprintf(out, "],\n  \"history\": [\n");
        for (int i = 0; i < epochs; ++i) {
            Rec* h = &history[i];
            fprintf(out, "    {\"epoch\": %d, \"train_mse\": %.8f, \"test_mse\": %.8f, \"test_rmse\": %.8f, \"test_r2\": %.8f, \"train_time_s\": %.8f, \"eval_time_s\": %.8f}%s\n",
                    h->epoch, h->train_mse, h->test_mse, h->test_rmse, h->test_r2, h->train_s, h->eval_s,
                    i + 1 < epochs ? "," : "");
        }
        fprintf(out, "  ]\n}\n");
        fclose(out);
    }

    free(indices); free(history); free_f32(preds);
    free_f32(train_x); free_f32(train_y); free_f32(test_x); free_f32(test_y);
    for (int i = 0; i < 8; ++i) param_free(gru.all_params[i]);
    return 0;
}
