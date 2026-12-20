/*
 * Minimal C11 harness for the x86-64 SSE Assembly Mini-Transformer (Don Quijote CharGPT).
 *
 * All heavy linear projections (QKV, Output, FFN, LM Head), LayerNorm forward,
 * residual vector adds, and AdamW parameter updates run in hand-written GNU Assembler
 * (kernels_sse.S). Supports 1-thread and 2-thread OpenMP execution.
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

#define D_MODEL 64
#define N_HEADS 4
#define D_HEAD 16
#define N_LAYERS 2
#define D_FF 256
#define CTX_LEN 64
#define PI_VAL 3.14159265358979323846
#define GELU_C 0.7978845608f
#define GELU_K 0.044715f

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

typedef struct {
    int vocab_size;
    uint8_t* train_ids; size_t train_len;
    uint8_t* val_ids; size_t val_len;
    char chars[256][8];
    int prompt_ids[256]; int prompt_len;
} Corpus;

static uint8_t* read_bin(const char* path, size_t* out_len) {
    FILE* f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "Cannot open %s\n", path); exit(1); }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t* buf = (uint8_t*)malloc((size_t)sz);
    if (!buf || fread(buf, 1, (size_t)sz, f) != (size_t)sz) exit(1);
    fclose(f);
    *out_len = (size_t)sz;
    return buf;
}

static Corpus load_corpus(const char* dir) {
    Corpus c;
    memset(&c, 0, sizeof(c));
    char p[512];
    snprintf(p, sizeof(p), "%s/train.bin", dir); c.train_ids = read_bin(p, &c.train_len);
    snprintf(p, sizeof(p), "%s/val.bin", dir); c.val_ids = read_bin(p, &c.val_len);
    snprintf(p, sizeof(p), "%s/vocab_chars.txt", dir);
    FILE* vf = fopen(p, "r");
    if (!vf) { fprintf(stderr, "Cannot open %s\n", p); exit(1); }
    char line[2048];
    if (!fgets(line, sizeof(line), vf)) exit(1);
    c.vocab_size = atoi(line);
    if (!fgets(line, sizeof(line), vf)) exit(1);
    char* tok = strtok(line, " \t\r\n");
    while (tok && c.prompt_len < 256) { c.prompt_ids[c.prompt_len++] = atoi(tok); tok = strtok(NULL, " \t\r\n"); }
    for (int i = 0; i < c.vocab_size; ++i) {
        if (!fgets(line, sizeof(line), vf)) exit(1);
        int len = 0;
        for (int j = 0; line[j] && line[j] != '\r' && line[j] != '\n' && line[j + 1]; j += 2) {
            unsigned int v = 0;
            sscanf(line + j, "%2x", &v);
            c.chars[i][len++] = (char)v;
        }
        c.chars[i][len] = '\0';
    }
    fclose(vf);
    return c;
}

/* OpenMP block dispatchers over ASM GEMM kernels */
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
            if (r_start < r_end) {
                matmul_add_bias_asm(A + (size_t)r_start * K, B, bias, C + (size_t)r_start * N, r_end - r_start, K, N);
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
            if (r_start < r_end) {
                matmul_at_b_asm(A + r_start, B, C + (size_t)r_start * N, r_end - r_start, K, N, M);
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
    const float* A, const float* B, float* C, int M, int K, int N, int threads
) {
#ifdef _OPENMP
    if (threads > 1 && (long long)M * K * N >= 65536LL) {
#pragma omp parallel num_threads(threads)
        {
            int tid = omp_get_thread_num(), nt = omp_get_num_threads();
            int r_start = (M * tid) / nt, r_end = (M * (tid + 1)) / nt;
            if (r_start < r_end) {
                matmul_a_bt_asm(A + (size_t)r_start * K, B, C + (size_t)r_start * N, r_end - r_start, K, N);
            }
        }
        return;
    }
#else
    (void)threads;
#endif
    matmul_a_bt_asm(A, B, C, M, K, N);
}

static void layernorm_backward(
    const float* dY, const float* xhat, const float* rstd, const float* gamma,
    float* dX, float* dgamma, float* dbeta, int rows
) {
    memset(dgamma, 0, D_MODEL * sizeof(float));
    memset(dbeta, 0, D_MODEL * sizeof(float));
    const float inv_d = 1.0f / (float)D_MODEL;
    float dxhat[D_MODEL];
    for (int r = 0; r < rows; ++r) {
        const float* dyr = dY + (size_t)r * D_MODEL;
        const float* xhr = xhat + (size_t)r * D_MODEL;
        float* dxr = dX + (size_t)r * D_MODEL;
        float m1 = 0.0f, m2 = 0.0f;
        for (int d = 0; d < D_MODEL; ++d) {
            dgamma[d] += dyr[d] * xhr[d];
            dbeta[d] += dyr[d];
            float dh = dyr[d] * gamma[d];
            dxhat[d] = dh;
            m1 += dh;
            m2 += dh * xhr[d];
        }
        m1 *= inv_d; m2 *= inv_d;
        float rs = rstd[r];
        for (int d = 0; d < D_MODEL; ++d) dxr[d] = rs * (dxhat[d] - m1 - xhr[d] * m2);
    }
}

static void attention_forward(
    const float* qkv, float* probs_out, float* attn_out, int B, int T, int threads
) {
    const float scale = 1.0f / sqrtf((float)D_HEAD);
    const int bh_total = B * N_HEADS;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (threads > 1 && bh_total >= 4 && T >= 16)
#endif
    for (int bh = 0; bh < bh_total; ++bh) {
        int b = bh / N_HEADS, h = bh % N_HEADS, h_off = h * D_HEAD;
        float* p_mat = probs_out ? (probs_out + (size_t)bh * T * T) : NULL;
        float scores[CTX_LEN], p_row[CTX_LEN];
        for (int i = 0; i < T; ++i) {
            const float* q_i = qkv + ((size_t)b * T + i) * (3 * D_MODEL) + h_off;
            float mx = -1e30f;
            for (int j = 0; j <= i; ++j) {
                const float* k_j = qkv + ((size_t)b * T + j) * (3 * D_MODEL) + D_MODEL + h_off;
                float acc = 0.0f;
                for (int d = 0; d < D_HEAD; ++d) acc += q_i[d] * k_j[d];
                float s = acc * scale;
                scores[j] = s;
                if (s > mx) mx = s;
            }
            float se = 0.0f;
            for (int j = 0; j <= i; ++j) { p_row[j] = expf(scores[j] - mx); se += p_row[j]; }
            float inv_se = 1.0f / se;
            for (int j = 0; j <= i; ++j) p_row[j] *= inv_se;
            if (p_mat) {
                float* dst_p = p_mat + (size_t)i * T;
                memcpy(dst_p, p_row, (size_t)(i + 1) * sizeof(float));
                for (int j = i + 1; j < T; ++j) dst_p[j] = 0.0f;
            }
            float* out_i = attn_out + ((size_t)b * T + i) * D_MODEL + h_off;
            memset(out_i, 0, D_HEAD * sizeof(float));
            for (int j = 0; j <= i; ++j) {
                const float* v_j = qkv + ((size_t)b * T + j) * (3 * D_MODEL) + 2 * D_MODEL + h_off;
                float pv = p_row[j];
                for (int d = 0; d < D_HEAD; ++d) out_i[d] += pv * v_j[d];
            }
        }
    }
}

static void attention_backward(
    const float* qkv, const float* probs, const float* d_attn_out, float* dqkv, int B, int T, int threads
) {
    const float scale = 1.0f / sqrtf((float)D_HEAD);
    memset(dqkv, 0, (size_t)B * T * 3 * D_MODEL * sizeof(float));
    const int bh_total = B * N_HEADS;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (threads > 1 && bh_total >= 4)
#endif
    for (int bh = 0; bh < bh_total; ++bh) {
        int b = bh / N_HEADS, h = bh % N_HEADS, h_off = h * D_HEAD;
        const float* p_mat = probs + (size_t)bh * T * T;
        float dp_row[CTX_LEN];
        for (int i = 0; i < T; ++i) {
            const float* p_row = p_mat + (size_t)i * T;
            const float* do_i = d_attn_out + ((size_t)b * T + i) * D_MODEL + h_off;
            const float* q_i = qkv + ((size_t)b * T + i) * (3 * D_MODEL) + h_off;
            float* dq_i = dqkv + ((size_t)b * T + i) * (3 * D_MODEL) + h_off;
            float dot_p_dp = 0.0f;
            for (int j = 0; j <= i; ++j) {
                const float* v_j = qkv + ((size_t)b * T + j) * (3 * D_MODEL) + 2 * D_MODEL + h_off;
                float* dv_j = dqkv + ((size_t)b * T + j) * (3 * D_MODEL) + 2 * D_MODEL + h_off;
                float pv = p_row[j], dp = 0.0f;
                for (int d = 0; d < D_HEAD; ++d) { dv_j[d] += pv * do_i[d]; dp += do_i[d] * v_j[d]; }
                dp_row[j] = dp;
                dot_p_dp += pv * dp;
            }
            for (int j = 0; j <= i; ++j) {
                float ds = p_row[j] * (dp_row[j] - dot_p_dp) * scale;
                const float* k_j = qkv + ((size_t)b * T + j) * (3 * D_MODEL) + D_MODEL + h_off;
                float* dk_j = dqkv + ((size_t)b * T + j) * (3 * D_MODEL) + D_MODEL + h_off;
                for (int d = 0; d < D_HEAD; ++d) { dq_i[d] += ds * k_j[d]; dk_j[d] += ds * q_i[d]; }
            }
        }
    }
}

typedef struct {
    float *data, *grad, *m, *v;
    size_t n;
    int use_wd;
} Param;

static Param param_new(size_t n, int use_wd) {
    Param p = { alloc_f32(n), alloc_f32(n), alloc_f32(n), alloc_f32(n), n, use_wd };
    return p;
}

static void param_free(Param* p) {
    free_f32(p->data); free_f32(p->grad); free_f32(p->m); free_f32(p->v);
}

typedef struct {
    Param ln1_g, ln1_b, W_qkv, b_qkv, W_o, b_o;
    Param ln2_g, ln2_b, W_fc1, b_fc1, W_fc2, b_fc2;
    float *ln1, *xhat1, *rstd1, *qkv, *probs, *attn_out, *proj;
    float *ln2, *xhat2, *rstd2, *h_ff1, *g_ff1, *gelu_t, *h_ff2;
} Block;

typedef struct {
    int V, step_num;
    Param wte, wpe, lnf_g, lnf_b, W_lm, b_lm;
    Block blocks[N_LAYERS];
    Param* all_params[6 + N_LAYERS * 12];
    int num_params;

    float *x_cur, *lnf, *xhat_f, *rstd_f, *logits, *dlogits;
    float *dx, *dx_tmp, *dln, *dg_ff1, *dh_ff1, *dattn, *dqkv;
} CharGPT;

static void gpt_init(CharGPT* g, int V, SplitMix64* rng, int max_b) {
    memset(g, 0, sizeof(*g));
    g->V = V;
    int max_bt = max_b * CTX_LEN;
    double proj_std = 0.02 / sqrt(2.0 * N_LAYERS);

    g->wte = param_new((size_t)V * D_MODEL, 0); sm64_fill_normal_f32(rng, g->wte.data, g->wte.n, 0.02);
    g->wpe = param_new(CTX_LEN * D_MODEL, 0); sm64_fill_normal_f32(rng, g->wpe.data, g->wpe.n, 0.02);

    for (int l = 0; l < N_LAYERS; ++l) {
        Block* b = &g->blocks[l];
        b->ln1_g = param_new(D_MODEL, 0); for (int d = 0; d < D_MODEL; ++d) b->ln1_g.data[d] = 1.0f;
        b->ln1_b = param_new(D_MODEL, 0);
        b->W_qkv = param_new(D_MODEL * 3 * D_MODEL, 1); sm64_fill_normal_f32(rng, b->W_qkv.data, b->W_qkv.n, 0.02);
        b->b_qkv = param_new(3 * D_MODEL, 0);
        b->W_o = param_new(D_MODEL * D_MODEL, 1); sm64_fill_normal_f32(rng, b->W_o.data, b->W_o.n, proj_std);
        b->b_o = param_new(D_MODEL, 0);
        b->ln2_g = param_new(D_MODEL, 0); for (int d = 0; d < D_MODEL; ++d) b->ln2_g.data[d] = 1.0f;
        b->ln2_b = param_new(D_MODEL, 0);
        b->W_fc1 = param_new(D_MODEL * D_FF, 1); sm64_fill_normal_f32(rng, b->W_fc1.data, b->W_fc1.n, 0.02);
        b->b_fc1 = param_new(D_FF, 0);
        b->W_fc2 = param_new(D_FF * D_MODEL, 1); sm64_fill_normal_f32(rng, b->W_fc2.data, b->W_fc2.n, proj_std);
        b->b_fc2 = param_new(D_MODEL, 0);

        b->ln1 = alloc_f32((size_t)max_bt * D_MODEL); b->xhat1 = alloc_f32((size_t)max_bt * D_MODEL);
        b->rstd1 = alloc_f32((size_t)max_bt); b->qkv = alloc_f32((size_t)max_bt * 3 * D_MODEL);
        b->probs = alloc_f32((size_t)max_b * N_HEADS * CTX_LEN * CTX_LEN);
        b->attn_out = alloc_f32((size_t)max_bt * D_MODEL); b->proj = alloc_f32((size_t)max_bt * D_MODEL);
        b->ln2 = alloc_f32((size_t)max_bt * D_MODEL); b->xhat2 = alloc_f32((size_t)max_bt * D_MODEL);
        b->rstd2 = alloc_f32((size_t)max_bt); b->h_ff1 = alloc_f32((size_t)max_bt * D_FF);
        b->g_ff1 = alloc_f32((size_t)max_bt * D_FF); b->gelu_t = alloc_f32((size_t)max_bt * D_FF);
        b->h_ff2 = alloc_f32((size_t)max_bt * D_MODEL);
    }

    g->lnf_g = param_new(D_MODEL, 0); for (int d = 0; d < D_MODEL; ++d) g->lnf_g.data[d] = 1.0f;
    g->lnf_b = param_new(D_MODEL, 0);
    g->W_lm = param_new(D_MODEL * (size_t)V, 1); sm64_fill_normal_f32(rng, g->W_lm.data, g->W_lm.n, 0.02);
    g->b_lm = param_new((size_t)V, 0);

    int k = 0;
    g->all_params[k++] = &g->wte; g->all_params[k++] = &g->wpe;
    for (int l = 0; l < N_LAYERS; ++l) {
        Block* b = &g->blocks[l];
        g->all_params[k++] = &b->ln1_g; g->all_params[k++] = &b->ln1_b;
        g->all_params[k++] = &b->W_qkv; g->all_params[k++] = &b->b_qkv;
        g->all_params[k++] = &b->W_o;   g->all_params[k++] = &b->b_o;
        g->all_params[k++] = &b->ln2_g; g->all_params[k++] = &b->ln2_b;
        g->all_params[k++] = &b->W_fc1; g->all_params[k++] = &b->b_fc1;
        g->all_params[k++] = &b->W_fc2; g->all_params[k++] = &b->b_fc2;
    }
    g->all_params[k++] = &g->lnf_g; g->all_params[k++] = &g->lnf_b;
    g->all_params[k++] = &g->W_lm;  g->all_params[k++] = &g->b_lm;
    g->num_params = k;

    g->x_cur = alloc_f32((size_t)max_bt * D_MODEL); g->lnf = alloc_f32((size_t)max_bt * D_MODEL);
    g->xhat_f = alloc_f32((size_t)max_bt * D_MODEL); g->rstd_f = alloc_f32((size_t)max_bt);
    g->logits = alloc_f32((size_t)max_bt * V); g->dlogits = alloc_f32((size_t)max_bt * V);
    g->dx = alloc_f32((size_t)max_bt * D_MODEL); g->dx_tmp = alloc_f32((size_t)max_bt * D_MODEL);
    g->dln = alloc_f32((size_t)max_bt * D_MODEL); g->dg_ff1 = alloc_f32((size_t)max_bt * D_FF);
    g->dh_ff1 = alloc_f32((size_t)max_bt * D_FF); g->dattn = alloc_f32((size_t)max_bt * D_MODEL);
    g->dqkv = alloc_f32((size_t)max_bt * 3 * D_MODEL);
}

static size_t gpt_total_params(const CharGPT* g) {
    size_t s = 0;
    for (int i = 0; i < g->num_params; ++i) s += g->all_params[i]->n;
    return s;
}

static void gpt_forward_logits(CharGPT* g, const uint8_t* x_ids, int B, int T, int threads) {
    int bt = B * T;
    for (int b = 0; b < B; ++b) {
        for (int t = 0; t < T; ++t) {
            const float* te = g->wte.data + (size_t)x_ids[b * T + t] * D_MODEL;
            const float* pe = g->wpe.data + (size_t)t * D_MODEL;
            float* dst = g->x_cur + (size_t)(b * T + t) * D_MODEL;
            for (int d = 0; d < D_MODEL; ++d) dst[d] = te[d] + pe[d];
        }
    }
    for (int l = 0; l < N_LAYERS; ++l) {
        Block* blk = &g->blocks[l];
        layernorm_forward_asm(g->x_cur, blk->ln1_g.data, blk->ln1_b.data, blk->ln1, NULL, NULL, bt, D_MODEL);
        dispatch_matmul_add_bias(blk->ln1, blk->W_qkv.data, blk->b_qkv.data, blk->qkv, bt, D_MODEL, 3 * D_MODEL, threads);
        attention_forward(blk->qkv, NULL, blk->attn_out, B, T, threads);
        dispatch_matmul_add_bias(blk->attn_out, blk->W_o.data, blk->b_o.data, blk->proj, bt, D_MODEL, D_MODEL, threads);
        vec_add_asm(g->x_cur, blk->proj, (size_t)bt * D_MODEL);

        layernorm_forward_asm(g->x_cur, blk->ln2_g.data, blk->ln2_b.data, blk->ln2, NULL, NULL, bt, D_MODEL);
        dispatch_matmul_add_bias(blk->ln2, blk->W_fc1.data, blk->b_fc1.data, blk->h_ff1, bt, D_MODEL, D_FF, threads);
        size_t nff = (size_t)bt * D_FF;
        for (size_t i = 0; i < nff; ++i) {
            float v = blk->h_ff1[i];
            float th = tanhf(GELU_C * (v + GELU_K * v * v * v));
            blk->g_ff1[i] = 0.5f * v * (1.0f + th);
        }
        dispatch_matmul_add_bias(blk->g_ff1, blk->W_fc2.data, blk->b_fc2.data, blk->h_ff2, bt, D_FF, D_MODEL, threads);
        vec_add_asm(g->x_cur, blk->h_ff2, (size_t)bt * D_MODEL);
    }
    layernorm_forward_asm(g->x_cur, g->lnf_g.data, g->lnf_b.data, g->lnf, NULL, NULL, bt, D_MODEL);
    dispatch_matmul_add_bias(g->lnf, g->W_lm.data, g->b_lm.data, g->logits, bt, D_MODEL, g->V, threads);
}

static double gpt_train_step(
    CharGPT* g, const uint8_t* x_ids, const uint8_t* y_ids, int B, int T, float lr, float wd, int threads
) {
    int bt = B * T;
    for (int b = 0; b < B; ++b) {
        for (int t = 0; t < T; ++t) {
            const float* te = g->wte.data + (size_t)x_ids[b * T + t] * D_MODEL;
            const float* pe = g->wpe.data + (size_t)t * D_MODEL;
            float* dst = g->x_cur + (size_t)(b * T + t) * D_MODEL;
            for (int d = 0; d < D_MODEL; ++d) dst[d] = te[d] + pe[d];
        }
    }
    for (int l = 0; l < N_LAYERS; ++l) {
        Block* blk = &g->blocks[l];
        layernorm_forward_asm(g->x_cur, blk->ln1_g.data, blk->ln1_b.data, blk->ln1, blk->xhat1, blk->rstd1, bt, D_MODEL);
        dispatch_matmul_add_bias(blk->ln1, blk->W_qkv.data, blk->b_qkv.data, blk->qkv, bt, D_MODEL, 3 * D_MODEL, threads);
        attention_forward(blk->qkv, blk->probs, blk->attn_out, B, T, threads);
        dispatch_matmul_add_bias(blk->attn_out, blk->W_o.data, blk->b_o.data, blk->proj, bt, D_MODEL, D_MODEL, threads);
        vec_add_asm(g->x_cur, blk->proj, (size_t)bt * D_MODEL);

        layernorm_forward_asm(g->x_cur, blk->ln2_g.data, blk->ln2_b.data, blk->ln2, blk->xhat2, blk->rstd2, bt, D_MODEL);
        dispatch_matmul_add_bias(blk->ln2, blk->W_fc1.data, blk->b_fc1.data, blk->h_ff1, bt, D_MODEL, D_FF, threads);
        size_t nff = (size_t)bt * D_FF;
        for (size_t i = 0; i < nff; ++i) {
            float v = blk->h_ff1[i];
            float th = tanhf(GELU_C * (v + GELU_K * v * v * v));
            blk->gelu_t[i] = th;
            blk->g_ff1[i] = 0.5f * v * (1.0f + th);
        }
        dispatch_matmul_add_bias(blk->g_ff1, blk->W_fc2.data, blk->b_fc2.data, blk->h_ff2, bt, D_FF, D_MODEL, threads);
        vec_add_asm(g->x_cur, blk->h_ff2, (size_t)bt * D_MODEL);
    }

    layernorm_forward_asm(g->x_cur, g->lnf_g.data, g->lnf_b.data, g->lnf, g->xhat_f, g->rstd_f, bt, D_MODEL);
    dispatch_matmul_add_bias(g->lnf, g->W_lm.data, g->b_lm.data, g->logits, bt, D_MODEL, g->V, threads);

    double loss_sum = 0.0;
    float inv_bt = 1.0f / (float)bt;
    for (int r = 0; r < bt; ++r) {
        const float* lr_row = g->logits + (size_t)r * g->V;
        float* dl = g->dlogits + (size_t)r * g->V;
        float mx = lr_row[0];
        for (int k = 1; k < g->V; ++k) if (lr_row[k] > mx) mx = lr_row[k];
        float se = 0.0f;
        for (int k = 0; k < g->V; ++k) { dl[k] = expf(lr_row[k] - mx); se += dl[k]; }
        float inv_se = 1.0f / se;
        for (int k = 0; k < g->V; ++k) dl[k] *= inv_se;
        uint8_t y = y_ids[r];
        float py = dl[y] > 1e-12f ? dl[y] : 1e-12f;
        loss_sum += -(double)logf(py);
        dl[y] -= 1.0f;
        for (int k = 0; k < g->V; ++k) dl[k] *= inv_bt;
    }

    /* Backward LM Head + Final LN */
    dispatch_matmul_at_b(g->lnf, g->dlogits, g->W_lm.grad, D_MODEL, bt, g->V, threads);
    memset(g->b_lm.grad, 0, (size_t)g->V * sizeof(float));
    for (int r = 0; r < bt; ++r)
        for (int k = 0; k < g->V; ++k) g->b_lm.grad[k] += g->dlogits[(size_t)r * g->V + k];

    dispatch_matmul_a_bt(g->dlogits, g->W_lm.data, g->dln, bt, g->V, D_MODEL, threads);
    layernorm_backward(g->dln, g->xhat_f, g->rstd_f, g->lnf_g.data, g->dx, g->lnf_g.grad, g->lnf_b.grad, bt);

    for (int l = N_LAYERS - 1; l >= 0; --l) {
        Block* blk = &g->blocks[l];
        /* Backward FFN */
        dispatch_matmul_at_b(blk->g_ff1, g->dx, blk->W_fc2.grad, D_FF, bt, D_MODEL, threads);
        memset(blk->b_fc2.grad, 0, D_MODEL * sizeof(float));
        for (int r = 0; r < bt; ++r)
            for (int d = 0; d < D_MODEL; ++d) blk->b_fc2.grad[d] += g->dx[(size_t)r * D_MODEL + d];

        dispatch_matmul_a_bt(g->dx, blk->W_fc2.data, g->dg_ff1, bt, D_MODEL, D_FF, threads);
        size_t nff = (size_t)bt * D_FF;
        for (size_t i = 0; i < nff; ++i) {
            float v = blk->h_ff1[i], th = blk->gelu_t[i];
            float dgelu = 0.5f * (1.0f + th) + 0.5f * v * (1.0f - th * th) * GELU_C * (1.0f + 3.0f * GELU_K * v * v);
            g->dh_ff1[i] = g->dg_ff1[i] * dgelu;
        }
        dispatch_matmul_at_b(blk->ln2, g->dh_ff1, blk->W_fc1.grad, D_MODEL, bt, D_FF, threads);
        memset(blk->b_fc1.grad, 0, D_FF * sizeof(float));
        for (int r = 0; r < bt; ++r)
            for (int d = 0; d < D_FF; ++d) blk->b_fc1.grad[d] += g->dh_ff1[(size_t)r * D_FF + d];

        dispatch_matmul_a_bt(g->dh_ff1, blk->W_fc1.data, g->dln, bt, D_FF, D_MODEL, threads);
        layernorm_backward(g->dln, blk->xhat2, blk->rstd2, blk->ln2_g.data, g->dx_tmp, blk->ln2_g.grad, blk->ln2_b.grad, bt);
        vec_add_asm(g->dx, g->dx_tmp, (size_t)bt * D_MODEL);

        /* Backward Attention */
        dispatch_matmul_at_b(blk->attn_out, g->dx, blk->W_o.grad, D_MODEL, bt, D_MODEL, threads);
        memset(blk->b_o.grad, 0, D_MODEL * sizeof(float));
        for (int r = 0; r < bt; ++r)
            for (int d = 0; d < D_MODEL; ++d) blk->b_o.grad[d] += g->dx[(size_t)r * D_MODEL + d];

        dispatch_matmul_a_bt(g->dx, blk->W_o.data, g->dattn, bt, D_MODEL, D_MODEL, threads);
        attention_backward(blk->qkv, blk->probs, g->dattn, g->dqkv, B, T, threads);

        dispatch_matmul_at_b(blk->ln1, g->dqkv, blk->W_qkv.grad, D_MODEL, bt, 3 * D_MODEL, threads);
        memset(blk->b_qkv.grad, 0, 3 * D_MODEL * sizeof(float));
        for (int r = 0; r < bt; ++r)
            for (int d = 0; d < 3 * D_MODEL; ++d) blk->b_qkv.grad[d] += g->dqkv[(size_t)r * (3 * D_MODEL) + d];

        dispatch_matmul_a_bt(g->dqkv, blk->W_qkv.data, g->dln, bt, 3 * D_MODEL, D_MODEL, threads);
        layernorm_backward(g->dln, blk->xhat1, blk->rstd1, blk->ln1_g.data, g->dx_tmp, blk->ln1_g.grad, blk->ln1_b.grad, bt);
        vec_add_asm(g->dx, g->dx_tmp, (size_t)bt * D_MODEL);
    }

    /* Backward Embeddings */
    memset(g->wte.grad, 0, g->wte.n * sizeof(float));
    memset(g->wpe.grad, 0, g->wpe.n * sizeof(float));
    for (int b = 0; b < B; ++b) {
        for (int t = 0; t < T; ++t) {
            const float* dxr = g->dx + (size_t)(b * T + t) * D_MODEL;
            float* gwte = g->wte.grad + (size_t)x_ids[b * T + t] * D_MODEL;
            float* gwpe = g->wpe.grad + (size_t)t * D_MODEL;
            vec_add_asm(gwte, dxr, D_MODEL);
            vec_add_asm(gwpe, dxr, D_MODEL);
        }
    }

    /* AdamW update in x86-64 SSE2 ASM */
    ++g->step_num;
    float bc1_inv = (float)(1.0 / (1.0 - pow(0.9, g->step_num)));
    float bc2_inv = (float)(1.0 / (1.0 - pow(0.999, g->step_num)));
    for (int i = 0; i < g->num_params; ++i) {
        Param* p = g->all_params[i];
        adamw_step_asm(p->data, p->m, p->v, p->grad, p->n, lr, p->use_wd ? wd : 0.0f, bc1_inv, bc2_inv);
    }
    return loss_sum / (double)bt;
}

static double gpt_evaluate_val(CharGPT* g, const Corpus* c, int B, int eval_batches, int threads) {
    int bt = B * CTX_LEN;
    uint8_t* xb = (uint8_t*)malloc((size_t)bt);
    uint8_t* yb = (uint8_t*)malloc((size_t)bt);
    double loss_sum = 0.0;
    for (int bi = 0; bi < eval_batches; ++bi) {
        int base = bi * bt;
        for (int r = 0; r < B; ++r) {
            int s = base + r * CTX_LEN;
            memcpy(xb + (size_t)r * CTX_LEN, c->val_ids + s, CTX_LEN);
            memcpy(yb + (size_t)r * CTX_LEN, c->val_ids + s + 1, CTX_LEN);
        }
        gpt_forward_logits(g, xb, B, CTX_LEN, threads);
        double bl = 0.0;
        for (int r = 0; r < bt; ++r) {
            const float* lr_row = g->logits + (size_t)r * g->V;
            float mx = lr_row[0];
            for (int k = 1; k < g->V; ++k) if (lr_row[k] > mx) mx = lr_row[k];
            float se = 0.0f;
            for (int k = 0; k < g->V; ++k) se += expf(lr_row[k] - mx);
            float py = expf(lr_row[yb[r]] - mx) / se;
            if (py < 1e-12f) py = 1e-12f;
            bl += -(double)logf(py);
        }
        loss_sum += bl / (double)bt;
    }
    free(xb); free(yb);
    return loss_sum / (double)eval_batches;
}

static int gpt_generate(
    CharGPT* g, const int* prompt, int prompt_len, int gen_tokens, float temp, uint64_t seed, int threads, int* out_seq
) {
    SplitMix64 grng = { seed };
    for (int i = 0; i < prompt_len; ++i) out_seq[i] = prompt[i];
    int len = prompt_len;
    uint8_t ctx[CTX_LEN];
    float probs[256];
    float inv_t = 1.0f / temp;
    for (int step = 0; step < gen_tokens; ++step) {
        int cur_t = len < CTX_LEN ? len : CTX_LEN;
        int start = len - cur_t;
        for (int i = 0; i < cur_t; ++i) ctx[i] = (uint8_t)out_seq[start + i];
        gpt_forward_logits(g, ctx, 1, cur_t, threads);
        const float* last = g->logits + (size_t)(cur_t - 1) * g->V;
        float mx = last[0] * inv_t;
        for (int k = 1; k < g->V; ++k) { float v = last[k] * inv_t; if (v > mx) mx = v; }
        float se = 0.0f;
        for (int k = 0; k < g->V; ++k) { probs[k] = expf(last[k] * inv_t - mx); se += probs[k]; }
        double u = sm64_open01(&grng), cdf = 0.0;
        int nxt = g->V - 1;
        for (int k = 0; k < g->V; ++k) {
            cdf += (double)(probs[k] / se);
            if (u <= cdf) { nxt = k; break; }
        }
        out_seq[len++] = nxt;
    }
    return len;
}

static void write_json_escaped(FILE* f, const char* s) {
    for (const unsigned char* p = (const unsigned char*)s; *p; ++p) {
        if (*p == '"') fputs("\\\"", f);
        else if (*p == '\\') fputs("\\\\", f);
        else if (*p == '\n') fputs("\\n", f);
        else if (*p == '\r') fputs("\\r", f);
        else if (*p == '\t') fputs("\\t", f);
        else fputc(*p, f);
    }
}

typedef struct { int step; double train_loss, val_loss, elapsed_s; } Rec;

int main(int argc, char** argv) {
    const char* data_dir = NULL;
    const char* json_out = NULL;
    int steps = 200, batch_size = 16, eval_batches = 16, gen_tokens = 256, threads = 1;
    float lr = 3e-3f, wd = 0.01f;
    uint64_t seed = 42;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--data-dir") == 0 && i + 1 < argc) data_dir = argv[++i];
        else if (strcmp(argv[i], "--steps") == 0 && i + 1 < argc) steps = atoi(argv[++i]);
        else if (strcmp(argv[i], "--batch-size") == 0 && i + 1 < argc) batch_size = atoi(argv[++i]);
        else if (strcmp(argv[i], "--lr") == 0 && i + 1 < argc) lr = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--weight-decay") == 0 && i + 1 < argc) wd = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) seed = strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--eval-batches") == 0 && i + 1 < argc) eval_batches = atoi(argv[++i]);
        else if (strcmp(argv[i], "--gen-tokens") == 0 && i + 1 < argc) gen_tokens = atoi(argv[++i]);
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

    double t_load0 = now_seconds();
    Corpus corpus = load_corpus(data_dir);
    double load_time_s = now_seconds() - t_load0;

    SplitMix64 rng = { seed };
    double t_init0 = now_seconds();
    CharGPT gpt;
    gpt_init(&gpt, corpus.vocab_size, &rng, batch_size);
    double init_time_s = now_seconds() - t_init0;

    printf("[ASM x86-64 SSE] CharGPT | params=%zu | V=%d | %s | threads=%d | steps=%d | B=%d | T=%d\n",
           gpt_total_params(&gpt), corpus.vocab_size, runtime_str, threads, steps, batch_size, CTX_LEN);
    fflush(stdout);

    double val0 = gpt_evaluate_val(&gpt, &corpus, batch_size, eval_batches, threads);
    printf("  Step   0/%d | val_loss=%.4f\n", steps, val0);
    fflush(stdout);

    uint64_t max_start = corpus.train_len - CTX_LEN - 1;
    int eval_every = steps / 5; if (eval_every < 1) eval_every = 1;
    uint8_t* xb = (uint8_t*)malloc((size_t)batch_size * CTX_LEN);
    uint8_t* yb = (uint8_t*)malloc((size_t)batch_size * CTX_LEN);
    Rec history[32]; int hist_len = 0;
    double total_train_s = 0.0, total_eval_s = 0.0, last_loss = val0;

    for (int st = 1; st <= steps; ++st) {
        double t0 = now_seconds();
        for (int r = 0; r < batch_size; ++r) {
            uint64_t pos = sm64_next(&rng) % max_start;
            memcpy(xb + (size_t)r * CTX_LEN, corpus.train_ids + pos, CTX_LEN);
            memcpy(yb + (size_t)r * CTX_LEN, corpus.train_ids + pos + 1, CTX_LEN);
        }
        last_loss = gpt_train_step(&gpt, xb, yb, batch_size, CTX_LEN, lr, wd, threads);
        total_train_s += now_seconds() - t0;

        if (st % eval_every == 0 || st == steps) {
            double te0 = now_seconds();
            double vl = gpt_evaluate_val(&gpt, &corpus, batch_size, eval_batches, threads);
            total_eval_s += now_seconds() - te0;
            if (hist_len < 32) history[hist_len++] = (Rec){ st, last_loss, vl, total_train_s };
            printf("  Step %3d/%d | train_loss=%.4f | val_loss=%.4f | train_elapsed=%.2fs\n",
                   st, steps, last_loss, vl, total_train_s);
            fflush(stdout);
        }
    }

    int* gen_seq = (int*)malloc((size_t)(corpus.prompt_len + gen_tokens + 4) * sizeof(int));
    double tg0 = now_seconds();
    int total_seq = gpt_generate(&gpt, corpus.prompt_ids, corpus.prompt_len, gen_tokens, 0.75f, seed + 1000, threads, gen_seq);
    double gen_time_s = now_seconds() - tg0;

    char* gen_text = (char*)calloc((size_t)total_seq * 8 + 16, 1);
    for (int i = 0; i < total_seq; ++i) strcat(gen_text, corpus.chars[gen_seq[i]]);

    double train_tps = (double)(steps * batch_size * CTX_LEN) / total_train_s;
    double gen_tps = (double)gen_tokens / gen_time_s;
    printf("[ASM x86-64 SSE] Done | train=%.3fs (%.0f tok/s) | gen_%dtok=%.3fs (%.1f tok/s) | val_loss=%.4f\n",
           total_train_s, train_tps, gen_tokens, gen_time_s, gen_tps, history[hist_len - 1].val_loss);

    if (json_out) {
        FILE* out = fopen(json_out, "w");
        if (!out) return 1;
        fprintf(out, "{\n");
        fprintf(out, "  \"language\": \"ASM (x86-64 SSE)\",\n");
        fprintf(out, "  \"runtime\": \"%s\",\n", runtime_str);
        fprintf(out, "  \"threads\": %d,\n", threads);
        fprintf(out, "  \"vocab_size\": %d,\n", corpus.vocab_size);
        fprintf(out, "  \"parameters\": %zu,\n", gpt_total_params(&gpt));
        fprintf(out, "  \"steps\": %d,\n", steps);
        fprintf(out, "  \"batch_size\": %d,\n", batch_size);
        fprintf(out, "  \"context_len\": %d,\n", CTX_LEN);
        fprintf(out, "  \"lr\": %.8f,\n", lr);
        fprintf(out, "  \"weight_decay\": %.8f,\n", wd);
        fprintf(out, "  \"seed\": %llu,\n", (unsigned long long)seed);
        fprintf(out, "  \"load_time_s\": %.8f,\n", load_time_s);
        fprintf(out, "  \"init_time_s\": %.8f,\n", init_time_s);
        fprintf(out, "  \"total_train_time_s\": %.8f,\n", total_train_s);
        fprintf(out, "  \"total_eval_time_s\": %.8f,\n", total_eval_s);
        fprintf(out, "  \"train_tokens_per_sec\": %.8f,\n", train_tps);
        fprintf(out, "  \"gen_tokens\": %d,\n", gen_tokens);
        fprintf(out, "  \"gen_time_s\": %.8f,\n", gen_time_s);
        fprintf(out, "  \"gen_tokens_per_sec\": %.8f,\n", gen_tps);
        fprintf(out, "  \"initial_val_loss\": %.8f,\n", val0);
        fprintf(out, "  \"final_train_loss\": %.8f,\n", history[hist_len - 1].train_loss);
        fprintf(out, "  \"final_val_loss\": %.8f,\n", history[hist_len - 1].val_loss);
        fprintf(out, "  \"generated_sample\": \"");
        write_json_escaped(out, gen_text);
        fprintf(out, "\",\n  \"history\": [\n");
        for (int i = 0; i < hist_len; ++i) {
            fprintf(out, "    {\"step\": %d, \"train_loss\": %.8f, \"val_loss\": %.8f, \"elapsed_train_s\": %.8f}%s\n",
                    history[i].step, history[i].train_loss, history[i].val_loss, history[i].elapsed_s,
                    (i + 1 < hist_len) ? "," : "");
        }
        fprintf(out, "  ]\n}\n");
        fclose(out);
    }

    free(xb); free(yb); free(gen_seq); free(gen_text);
    free(corpus.train_ids); free(corpus.val_ids);
    for (int i = 0; i < gpt.num_params; ++i) param_free(gpt.all_params[i]);
    return 0;
}
