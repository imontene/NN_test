// Character-level Mini-Transformer (Decoder-only GPT) from scratch in C++17.
// Zero external dependencies (optional OpenMP with -fopenmp).
// Exact mathematical match to Python (NumPy), Rust, and ASM x86-64 SSE implementations.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

constexpr int D_MODEL = 64;
constexpr int N_HEADS = 4;
constexpr int D_HEAD = D_MODEL / N_HEADS; // 16
constexpr int N_LAYERS = 2;
constexpr int D_FF = 4 * D_MODEL;         // 256
constexpr int CTX_LEN = 64;
constexpr double PI = 3.14159265358979323846;
constexpr float GELU_C = 0.7978845608f;   // sqrt(2 / pi)
constexpr float GELU_K = 0.044715f;

struct SplitMix64 {
    uint64_t state;
    explicit SplitMix64(uint64_t seed) : state(seed) {}

    uint64_t next_u64() {
        state += 0x9E3779B97F4A7C15ULL;
        uint64_t z = state;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

    double next_f64_open01() {
        return static_cast<double>((next_u64() >> 11) + 1ULL) * (1.0 / 9007199254740992.0);
    }

    void fill_normal_f32(std::vector<float>& out, double std_dev) {
        const size_t n = out.size();
        const double two_pi = 2.0 * PI;
        for (size_t i = 0; i < n; i += 2) {
            const double u1 = next_f64_open01();
            const double u2 = next_f64_open01();
            const double r = std::sqrt(-2.0 * std::log(u1)) * std_dev;
            const double theta = two_pi * u2;
            out[i] = static_cast<float>(r * std::cos(theta));
            if (i + 1 < n) out[i + 1] = static_cast<float>(r * std::sin(theta));
        }
    }
};

struct Corpus {
    int vocab_size = 0;
    std::vector<uint8_t> train_ids;
    std::vector<uint8_t> val_ids;
    std::vector<std::string> chars;
    std::vector<int> prompt_ids;
};

static std::string decode_hex(const std::string& hex) {
    std::string out;
    for (size_t i = 0; i + 1 < hex.size(); i += 2) {
        unsigned int v = std::stoul(hex.substr(i, 2), nullptr, 16);
        out.push_back(static_cast<char>(v));
    }
    return out;
}

static std::vector<uint8_t> read_bin(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("Cannot open " + path);
    const auto sz = f.tellg();
    f.seekg(0);
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    f.read(reinterpret_cast<char*>(buf.data()), sz);
    return buf;
}

Corpus load_corpus(const std::string& dir) {
    Corpus c;
    c.train_ids = read_bin(dir + "/train.bin");
    c.val_ids = read_bin(dir + "/val.bin");
    std::ifstream vf(dir + "/vocab_chars.txt");
    if (!vf) throw std::runtime_error("Cannot open vocab_chars.txt");
    std::string line;
    std::getline(vf, line);
    c.vocab_size = std::stoi(line);
    std::getline(vf, line);
    {
        std::istringstream iss(line);
        int tok;
        while (iss >> tok) c.prompt_ids.push_back(tok);
    }
    c.chars.resize(static_cast<size_t>(c.vocab_size));
    for (int i = 0; i < c.vocab_size; ++i) {
        std::getline(vf, line);
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
        c.chars[static_cast<size_t>(i)] = decode_hex(line);
    }
    return c;
}

// SIMD-friendly dense matrix kernels
static inline void axpy_row(float* __restrict dst, const float* __restrict src, float alpha, int n) {
#ifdef _OPENMP
#pragma omp simd
#endif
    for (int j = 0; j < n; ++j) dst[j] += alpha * src[j];
}

static inline float dot_row(const float* __restrict a, const float* __restrict b, int k) {
    float acc = 0.0f;
    for (int p = 0; p < k; ++p) acc += a[p] * b[p];
    return acc;
}

void matmul_add_bias(
    const float* __restrict A, const float* __restrict B, const float* __restrict bias,
    float* __restrict C, int M, int K, int N, int threads
) {
    auto run_row = [&](int i) {
        float* __restrict cr = C + static_cast<size_t>(i) * N;
        std::memcpy(cr, bias, static_cast<size_t>(N) * sizeof(float));
        const float* __restrict ar = A + static_cast<size_t>(i) * K;
        for (int k = 0; k < K; ++k) axpy_row(cr, B + static_cast<size_t>(k) * N, ar[k], N);
    };
#ifdef _OPENMP
    if (threads > 1 && static_cast<long long>(M) * K * N >= 65536LL) {
#pragma omp parallel for schedule(static)
        for (int i = 0; i < M; ++i) run_row(i);
        return;
    }
#else
    (void)threads;
#endif
    for (int i = 0; i < M; ++i) run_row(i);
}

void matmul_at_b(
    const float* __restrict A, const float* __restrict B, float* __restrict C,
    int M, int K, int N, int threads
) {
    auto run_row = [&](int i) {
        float* __restrict cr = C + static_cast<size_t>(i) * N;
        std::memset(cr, 0, static_cast<size_t>(N) * sizeof(float));
        for (int k = 0; k < K; ++k) axpy_row(cr, B + static_cast<size_t>(k) * N, A[static_cast<size_t>(k) * M + i], N);
    };
#ifdef _OPENMP
    if (threads > 1 && static_cast<long long>(M) * K * N >= 65536LL) {
#pragma omp parallel for schedule(static)
        for (int i = 0; i < M; ++i) run_row(i);
        return;
    }
#else
    (void)threads;
#endif
    for (int i = 0; i < M; ++i) run_row(i);
}

void matmul_a_bt(
    const float* __restrict A, const float* __restrict B, float* __restrict C,
    int M, int K, int N, int threads
) {
    auto run_row = [&](int i) {
        const float* __restrict ar = A + static_cast<size_t>(i) * K;
        float* __restrict cr = C + static_cast<size_t>(i) * N;
        for (int j = 0; j < N; ++j) cr[j] = dot_row(ar, B + static_cast<size_t>(j) * K, K);
    };
#ifdef _OPENMP
    if (threads > 1 && static_cast<long long>(M) * K * N >= 65536LL) {
#pragma omp parallel for schedule(static)
        for (int i = 0; i < M; ++i) run_row(i);
        return;
    }
#else
    (void)threads;
#endif
    for (int i = 0; i < M; ++i) run_row(i);
}

void layernorm_forward(
    const float* __restrict X, const float* __restrict gamma, const float* __restrict beta,
    float* __restrict Y, float* __restrict xhat, float* __restrict rstd_out, int rows
) {
    const float inv_d = 1.0f / static_cast<float>(D_MODEL);
    for (int r = 0; r < rows; ++r) {
        const float* xr = X + static_cast<size_t>(r) * D_MODEL;
        float* yr = Y + static_cast<size_t>(r) * D_MODEL;
        float* xhr = xhat ? (xhat + static_cast<size_t>(r) * D_MODEL) : nullptr;
        float mean = 0.0f;
        for (int d = 0; d < D_MODEL; ++d) mean += xr[d];
        mean *= inv_d;
        float var = 0.0f;
        for (int d = 0; d < D_MODEL; ++d) { const float df = xr[d] - mean; var += df * df; }
        var *= inv_d;
        const float rs = 1.0f / std::sqrt(var + 1e-5f);
        if (rstd_out) rstd_out[r] = rs;
        for (int d = 0; d < D_MODEL; ++d) {
            const float xh = (xr[d] - mean) * rs;
            if (xhr) xhr[d] = xh;
            yr[d] = xh * gamma[d] + beta[d];
        }
    }
}

void layernorm_backward(
    const float* __restrict dY, const float* __restrict xhat, const float* __restrict rstd,
    const float* __restrict gamma, float* __restrict dX, float* __restrict dgamma,
    float* __restrict dbeta, int rows
) {
    std::memset(dgamma, 0, D_MODEL * sizeof(float));
    std::memset(dbeta, 0, D_MODEL * sizeof(float));
    const float inv_d = 1.0f / static_cast<float>(D_MODEL);
    for (int r = 0; r < rows; ++r) {
        const float* dyr = dY + static_cast<size_t>(r) * D_MODEL;
        const float* xhr = xhat + static_cast<size_t>(r) * D_MODEL;
        float* dxr = dX + static_cast<size_t>(r) * D_MODEL;
        float m1 = 0.0f, m2 = 0.0f;
        float dxhat[D_MODEL];
        for (int d = 0; d < D_MODEL; ++d) {
            dgamma[d] += dyr[d] * xhr[d];
            dbeta[d] += dyr[d];
            const float dh = dyr[d] * gamma[d];
            dxhat[d] = dh;
            m1 += dh;
            m2 += dh * xhr[d];
        }
        m1 *= inv_d;
        m2 *= inv_d;
        const float rs = rstd[r];
        for (int d = 0; d < D_MODEL; ++d) dxr[d] = rs * (dxhat[d] - m1 - xhr[d] * m2);
    }
}

void attention_forward(
    const float* __restrict qkv, float* __restrict probs_out, float* __restrict attn_out,
    int B, int T, int threads
) {
    const float scale = 1.0f / std::sqrt(static_cast<float>(D_HEAD));
    const int bh_total = B * N_HEADS;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (threads > 1 && bh_total >= 4 && T >= 16)
#endif
    for (int bh = 0; bh < bh_total; ++bh) {
        const int b = bh / N_HEADS;
        const int h = bh % N_HEADS;
        const int h_off = h * D_HEAD;
        float* p_mat = probs_out ? (probs_out + static_cast<size_t>(bh) * T * T) : nullptr;
        float scores[CTX_LEN];
        float p_row[CTX_LEN];

        for (int i = 0; i < T; ++i) {
            const float* q_i = qkv + (static_cast<size_t>(b) * T + i) * (3 * D_MODEL) + h_off;
            float mx = -1e30f;
            for (int j = 0; j <= i; ++j) {
                const float* k_j = qkv + (static_cast<size_t>(b) * T + j) * (3 * D_MODEL) + D_MODEL + h_off;
                float s = dot_row(q_i, k_j, D_HEAD) * scale;
                scores[j] = s;
                if (s > mx) mx = s;
            }
            float se = 0.0f;
            for (int j = 0; j <= i; ++j) {
                float e = std::exp(scores[j] - mx);
                p_row[j] = e;
                se += e;
            }
            const float inv_se = 1.0f / se;
            for (int j = 0; j <= i; ++j) p_row[j] *= inv_se;
            if (p_mat) {
                float* dst_p = p_mat + static_cast<size_t>(i) * T;
                std::memcpy(dst_p, p_row, static_cast<size_t>(i + 1) * sizeof(float));
                for (int j = i + 1; j < T; ++j) dst_p[j] = 0.0f;
            }
            float* out_i = attn_out + (static_cast<size_t>(b) * T + i) * D_MODEL + h_off;
            std::memset(out_i, 0, D_HEAD * sizeof(float));
            for (int j = 0; j <= i; ++j) {
                const float* v_j = qkv + (static_cast<size_t>(b) * T + j) * (3 * D_MODEL) + 2 * D_MODEL + h_off;
                axpy_row(out_i, v_j, p_row[j], D_HEAD);
            }
        }
    }
}

void attention_backward(
    const float* __restrict qkv, const float* __restrict probs, const float* __restrict d_attn_out,
    float* __restrict dqkv, int B, int T, int threads
) {
    const float scale = 1.0f / std::sqrt(static_cast<float>(D_HEAD));
    std::memset(dqkv, 0, static_cast<size_t>(B) * T * 3 * D_MODEL * sizeof(float));
    const int bh_total = B * N_HEADS;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (threads > 1 && bh_total >= 4)
#endif
    for (int bh = 0; bh < bh_total; ++bh) {
        const int b = bh / N_HEADS;
        const int h = bh % N_HEADS;
        const int h_off = h * D_HEAD;
        const float* p_mat = probs + static_cast<size_t>(bh) * T * T;
        float dp_row[CTX_LEN];

        for (int i = 0; i < T; ++i) {
            const float* p_row = p_mat + static_cast<size_t>(i) * T;
            const float* do_i = d_attn_out + (static_cast<size_t>(b) * T + i) * D_MODEL + h_off;
            const float* q_i = qkv + (static_cast<size_t>(b) * T + i) * (3 * D_MODEL) + h_off;
            float* dq_i = dqkv + (static_cast<size_t>(b) * T + i) * (3 * D_MODEL) + h_off;

            float dot_p_dp = 0.0f;
            for (int j = 0; j <= i; ++j) {
                const float* v_j = qkv + (static_cast<size_t>(b) * T + j) * (3 * D_MODEL) + 2 * D_MODEL + h_off;
                float* dv_j = dqkv + (static_cast<size_t>(b) * T + j) * (3 * D_MODEL) + 2 * D_MODEL + h_off;
                axpy_row(dv_j, do_i, p_row[j], D_HEAD);
                const float dp = dot_row(do_i, v_j, D_HEAD);
                dp_row[j] = dp;
                dot_p_dp += p_row[j] * dp;
            }
            for (int j = 0; j <= i; ++j) {
                const float ds = p_row[j] * (dp_row[j] - dot_p_dp) * scale;
                const float* k_j = qkv + (static_cast<size_t>(b) * T + j) * (3 * D_MODEL) + D_MODEL + h_off;
                float* dk_j = dqkv + (static_cast<size_t>(b) * T + j) * (3 * D_MODEL) + D_MODEL + h_off;
                axpy_row(dq_i, k_j, ds, D_HEAD);
                axpy_row(dk_j, q_i, ds, D_HEAD);
            }
        }
    }
}

struct Param {
    std::vector<float> data, grad, m, v;
    bool use_wd = false;
    Param() = default;
    Param(size_t n, bool wd) : data(n, 0.0f), grad(n, 0.0f), m(n, 0.0f), v(n, 0.0f), use_wd(wd) {}
};

struct Block {
    Param ln1_g, ln1_b, W_qkv, b_qkv, W_o, b_o;
    Param ln2_g, ln2_b, W_fc1, b_fc1, W_fc2, b_fc2;

    // Training activation caches
    std::vector<float> ln1, xhat1, rstd1, qkv, probs, attn_out, proj;
    std::vector<float> ln2, xhat2, rstd2, h_ff1, g_ff1, gelu_t, h_ff2;

    Block(SplitMix64& rng, int max_bt, int max_b)
        : ln1_g(D_MODEL, false), ln1_b(D_MODEL, false),
          W_qkv(D_MODEL * 3 * D_MODEL, true), b_qkv(3 * D_MODEL, false),
          W_o(D_MODEL * D_MODEL, true), b_o(D_MODEL, false),
          ln2_g(D_MODEL, false), ln2_b(D_MODEL, false),
          W_fc1(D_MODEL * D_FF, true), b_fc1(D_FF, false),
          W_fc2(D_FF * D_MODEL, true), b_fc2(D_MODEL, false),
          ln1(static_cast<size_t>(max_bt) * D_MODEL),
          xhat1(static_cast<size_t>(max_bt) * D_MODEL),
          rstd1(static_cast<size_t>(max_bt)),
          qkv(static_cast<size_t>(max_bt) * 3 * D_MODEL),
          probs(static_cast<size_t>(max_b) * N_HEADS * CTX_LEN * CTX_LEN),
          attn_out(static_cast<size_t>(max_bt) * D_MODEL),
          proj(static_cast<size_t>(max_bt) * D_MODEL),
          ln2(static_cast<size_t>(max_bt) * D_MODEL),
          xhat2(static_cast<size_t>(max_bt) * D_MODEL),
          rstd2(static_cast<size_t>(max_bt)),
          h_ff1(static_cast<size_t>(max_bt) * D_FF),
          g_ff1(static_cast<size_t>(max_bt) * D_FF),
          gelu_t(static_cast<size_t>(max_bt) * D_FF),
          h_ff2(static_cast<size_t>(max_bt) * D_MODEL) {
        const double proj_std = 0.02 / std::sqrt(2.0 * N_LAYERS);
        std::fill(ln1_g.data.begin(), ln1_g.data.end(), 1.0f);
        rng.fill_normal_f32(W_qkv.data, 0.02);
        rng.fill_normal_f32(W_o.data, proj_std);
        std::fill(ln2_g.data.begin(), ln2_g.data.end(), 1.0f);
        rng.fill_normal_f32(W_fc1.data, 0.02);
        rng.fill_normal_f32(W_fc2.data, proj_std);
    }
};

struct CharGPT {
    int V = 0;
    int step_num = 0;
    Param wte, wpe, lnf_g, lnf_b, W_lm, b_lm;
    std::vector<Block> blocks;
    std::vector<Param*> all_params;

    // Shared scratch buffers
    std::vector<float> x_cur, lnf, xhat_f, rstd_f, logits, dlogits;
    std::vector<float> dx, dx_tmp, dln, dg_ff1, dh_ff1, dattn, dqkv;

    CharGPT(int vocab_size, SplitMix64& rng, int max_b)
        : V(vocab_size),
          wte(static_cast<size_t>(vocab_size) * D_MODEL, false),
          wpe(CTX_LEN * D_MODEL, false),
          lnf_g(D_MODEL, false), lnf_b(D_MODEL, false),
          W_lm(D_MODEL * static_cast<size_t>(vocab_size), true),
          b_lm(static_cast<size_t>(vocab_size), false) {
        const int max_bt = max_b * CTX_LEN;
        rng.fill_normal_f32(wte.data, 0.02);
        rng.fill_normal_f32(wpe.data, 0.02);
        blocks.reserve(N_LAYERS);
        for (int l = 0; l < N_LAYERS; ++l) blocks.emplace_back(rng, max_bt, max_b);
        std::fill(lnf_g.data.begin(), lnf_g.data.end(), 1.0f);
        rng.fill_normal_f32(W_lm.data, 0.02);

        all_params = {&wte, &wpe};
        for (auto& blk : blocks) {
            all_params.insert(all_params.end(), {
                &blk.ln1_g, &blk.ln1_b, &blk.W_qkv, &blk.b_qkv, &blk.W_o, &blk.b_o,
                &blk.ln2_g, &blk.ln2_b, &blk.W_fc1, &blk.b_fc1, &blk.W_fc2, &blk.b_fc2
            });
        }
        all_params.insert(all_params.end(), {&lnf_g, &lnf_b, &W_lm, &b_lm});

        x_cur.resize(static_cast<size_t>(max_bt) * D_MODEL);
        lnf.resize(static_cast<size_t>(max_bt) * D_MODEL);
        xhat_f.resize(static_cast<size_t>(max_bt) * D_MODEL);
        rstd_f.resize(static_cast<size_t>(max_bt));
        logits.resize(static_cast<size_t>(max_bt) * V);
        dlogits.resize(static_cast<size_t>(max_bt) * V);
        dx.resize(static_cast<size_t>(max_bt) * D_MODEL);
        dx_tmp.resize(static_cast<size_t>(max_bt) * D_MODEL);
        dln.resize(static_cast<size_t>(max_bt) * D_MODEL);
        dg_ff1.resize(static_cast<size_t>(max_bt) * D_FF);
        dh_ff1.resize(static_cast<size_t>(max_bt) * D_FF);
        dattn.resize(static_cast<size_t>(max_bt) * D_MODEL);
        dqkv.resize(static_cast<size_t>(max_bt) * 3 * D_MODEL);
    }

    size_t total_params() const {
        size_t s = 0;
        for (const auto* p : all_params) s += p->data.size();
        return s;
    }

    void forward_logits(const uint8_t* x_ids, int B, int T, int threads, float* out_logits) {
        const int bt = B * T;
        for (int b = 0; b < B; ++b) {
            for (int t = 0; t < T; ++t) {
                const float* te = wte.data.data() + static_cast<size_t>(x_ids[b * T + t]) * D_MODEL;
                const float* pe = wpe.data.data() + static_cast<size_t>(t) * D_MODEL;
                float* dst = x_cur.data() + static_cast<size_t>(b * T + t) * D_MODEL;
                for (int d = 0; d < D_MODEL; ++d) dst[d] = te[d] + pe[d];
            }
        }
        for (int l = 0; l < N_LAYERS; ++l) {
            auto& blk = blocks[static_cast<size_t>(l)];
            layernorm_forward(x_cur.data(), blk.ln1_g.data.data(), blk.ln1_b.data.data(), blk.ln1.data(), nullptr, nullptr, bt);
            matmul_add_bias(blk.ln1.data(), blk.W_qkv.data.data(), blk.b_qkv.data.data(), blk.qkv.data(), bt, D_MODEL, 3 * D_MODEL, threads);
            attention_forward(blk.qkv.data(), nullptr, blk.attn_out.data(), B, T, threads);
            matmul_add_bias(blk.attn_out.data(), blk.W_o.data.data(), blk.b_o.data.data(), blk.proj.data(), bt, D_MODEL, D_MODEL, threads);
            for (size_t i = 0; i < static_cast<size_t>(bt) * D_MODEL; ++i) x_cur[i] += blk.proj[i];

            layernorm_forward(x_cur.data(), blk.ln2_g.data.data(), blk.ln2_b.data.data(), blk.ln2.data(), nullptr, nullptr, bt);
            matmul_add_bias(blk.ln2.data(), blk.W_fc1.data.data(), blk.b_fc1.data.data(), blk.h_ff1.data(), bt, D_MODEL, D_FF, threads);
            const size_t nff = static_cast<size_t>(bt) * D_FF;
            for (size_t i = 0; i < nff; ++i) {
                const float v = blk.h_ff1[i];
                const float th = std::tanh(GELU_C * (v + GELU_K * v * v * v));
                blk.g_ff1[i] = 0.5f * v * (1.0f + th);
            }
            matmul_add_bias(blk.g_ff1.data(), blk.W_fc2.data.data(), blk.b_fc2.data.data(), blk.h_ff2.data(), bt, D_FF, D_MODEL, threads);
            for (size_t i = 0; i < static_cast<size_t>(bt) * D_MODEL; ++i) x_cur[i] += blk.h_ff2[i];
        }
        layernorm_forward(x_cur.data(), lnf_g.data.data(), lnf_b.data.data(), lnf.data(), nullptr, nullptr, bt);
        matmul_add_bias(lnf.data(), W_lm.data.data(), b_lm.data.data(), out_logits, bt, D_MODEL, V, threads);
    }

    double train_step(const uint8_t* x_ids, const uint8_t* y_ids, int B, int T, float lr, float wd, int threads) {
        const int bt = B * T;
        for (int b = 0; b < B; ++b) {
            for (int t = 0; t < T; ++t) {
                const float* te = wte.data.data() + static_cast<size_t>(x_ids[b * T + t]) * D_MODEL;
                const float* pe = wpe.data.data() + static_cast<size_t>(t) * D_MODEL;
                float* dst = x_cur.data() + static_cast<size_t>(b * T + t) * D_MODEL;
                for (int d = 0; d < D_MODEL; ++d) dst[d] = te[d] + pe[d];
            }
        }

        for (int l = 0; l < N_LAYERS; ++l) {
            auto& blk = blocks[static_cast<size_t>(l)];
            layernorm_forward(x_cur.data(), blk.ln1_g.data.data(), blk.ln1_b.data.data(), blk.ln1.data(), blk.xhat1.data(), blk.rstd1.data(), bt);
            matmul_add_bias(blk.ln1.data(), blk.W_qkv.data.data(), blk.b_qkv.data.data(), blk.qkv.data(), bt, D_MODEL, 3 * D_MODEL, threads);
            attention_forward(blk.qkv.data(), blk.probs.data(), blk.attn_out.data(), B, T, threads);
            matmul_add_bias(blk.attn_out.data(), blk.W_o.data.data(), blk.b_o.data.data(), blk.proj.data(), bt, D_MODEL, D_MODEL, threads);
            for (size_t i = 0; i < static_cast<size_t>(bt) * D_MODEL; ++i) x_cur[i] += blk.proj[i];

            layernorm_forward(x_cur.data(), blk.ln2_g.data.data(), blk.ln2_b.data.data(), blk.ln2.data(), blk.xhat2.data(), blk.rstd2.data(), bt);
            matmul_add_bias(blk.ln2.data(), blk.W_fc1.data.data(), blk.b_fc1.data.data(), blk.h_ff1.data(), bt, D_MODEL, D_FF, threads);
            const size_t nff = static_cast<size_t>(bt) * D_FF;
            for (size_t i = 0; i < nff; ++i) {
                const float v = blk.h_ff1[i];
                const float th = std::tanh(GELU_C * (v + GELU_K * v * v * v));
                blk.gelu_t[i] = th;
                blk.g_ff1[i] = 0.5f * v * (1.0f + th);
            }
            matmul_add_bias(blk.g_ff1.data(), blk.W_fc2.data.data(), blk.b_fc2.data.data(), blk.h_ff2.data(), bt, D_FF, D_MODEL, threads);
            for (size_t i = 0; i < static_cast<size_t>(bt) * D_MODEL; ++i) x_cur[i] += blk.h_ff2[i];
        }

        layernorm_forward(x_cur.data(), lnf_g.data.data(), lnf_b.data.data(), lnf.data(), xhat_f.data(), rstd_f.data(), bt);
        matmul_add_bias(lnf.data(), W_lm.data.data(), b_lm.data.data(), logits.data(), bt, D_MODEL, V, threads);

        // Cross-entropy loss + dlogits
        double loss_sum = 0.0;
        const float inv_bt = 1.0f / static_cast<float>(bt);
        for (int r = 0; r < bt; ++r) {
            const float* lr_row = logits.data() + static_cast<size_t>(r) * V;
            float* dl = dlogits.data() + static_cast<size_t>(r) * V;
            float mx = lr_row[0];
            for (int k = 1; k < V; ++k) if (lr_row[k] > mx) mx = lr_row[k];
            float se = 0.0f;
            for (int k = 0; k < V; ++k) { dl[k] = std::exp(lr_row[k] - mx); se += dl[k]; }
            const float inv_se = 1.0f / se;
            for (int k = 0; k < V; ++k) dl[k] *= inv_se;
            const uint8_t y = y_ids[r];
            loss_sum += -static_cast<double>(std::log(std::max(dl[y], 1e-12f)));
            dl[y] -= 1.0f;
            for (int k = 0; k < V; ++k) dl[k] *= inv_bt;
        }

        // Backward LM head + final LN
        matmul_at_b(lnf.data(), dlogits.data(), W_lm.grad.data(), D_MODEL, bt, V, threads);
        std::fill(b_lm.grad.begin(), b_lm.grad.end(), 0.0f);
        for (int r = 0; r < bt; ++r)
            for (int k = 0; k < V; ++k) b_lm.grad[k] += dlogits[static_cast<size_t>(r) * V + k];

        matmul_a_bt(dlogits.data(), W_lm.data.data(), dln.data(), bt, V, D_MODEL, threads);
        layernorm_backward(dln.data(), xhat_f.data(), rstd_f.data(), lnf_g.data.data(), dx.data(), lnf_g.grad.data(), lnf_b.grad.data(), bt);

        for (int l = N_LAYERS - 1; l >= 0; --l) {
            auto& blk = blocks[static_cast<size_t>(l)];
            // Backward FFN
            matmul_at_b(blk.g_ff1.data(), dx.data(), blk.W_fc2.grad.data(), D_FF, bt, D_MODEL, threads);
            std::fill(blk.b_fc2.grad.begin(), blk.b_fc2.grad.end(), 0.0f);
            for (int r = 0; r < bt; ++r)
                for (int d = 0; d < D_MODEL; ++d) blk.b_fc2.grad[d] += dx[static_cast<size_t>(r) * D_MODEL + d];

            matmul_a_bt(dx.data(), blk.W_fc2.data.data(), dg_ff1.data(), bt, D_MODEL, D_FF, threads);
            const size_t nff = static_cast<size_t>(bt) * D_FF;
            for (size_t i = 0; i < nff; ++i) {
                const float v = blk.h_ff1[i];
                const float th = blk.gelu_t[i];
                const float dgelu = 0.5f * (1.0f + th) + 0.5f * v * (1.0f - th * th) * GELU_C * (1.0f + 3.0f * GELU_K * v * v);
                dh_ff1[i] = dg_ff1[i] * dgelu;
            }
            matmul_at_b(blk.ln2.data(), dh_ff1.data(), blk.W_fc1.grad.data(), D_MODEL, bt, D_FF, threads);
            std::fill(blk.b_fc1.grad.begin(), blk.b_fc1.grad.end(), 0.0f);
            for (int r = 0; r < bt; ++r)
                for (int d = 0; d < D_FF; ++d) blk.b_fc1.grad[d] += dh_ff1[static_cast<size_t>(r) * D_FF + d];

            matmul_a_bt(dh_ff1.data(), blk.W_fc1.data.data(), dln.data(), bt, D_FF, D_MODEL, threads);
            layernorm_backward(dln.data(), blk.xhat2.data(), blk.rstd2.data(), blk.ln2_g.data.data(), dx_tmp.data(), blk.ln2_g.grad.data(), blk.ln2_b.grad.data(), bt);
            for (size_t i = 0; i < static_cast<size_t>(bt) * D_MODEL; ++i) dx[i] += dx_tmp[i];

            // Backward Attention
            matmul_at_b(blk.attn_out.data(), dx.data(), blk.W_o.grad.data(), D_MODEL, bt, D_MODEL, threads);
            std::fill(blk.b_o.grad.begin(), blk.b_o.grad.end(), 0.0f);
            for (int r = 0; r < bt; ++r)
                for (int d = 0; d < D_MODEL; ++d) blk.b_o.grad[d] += dx[static_cast<size_t>(r) * D_MODEL + d];

            matmul_a_bt(dx.data(), blk.W_o.data.data(), dattn.data(), bt, D_MODEL, D_MODEL, threads);
            attention_backward(blk.qkv.data(), blk.probs.data(), dattn.data(), dqkv.data(), B, T, threads);

            matmul_at_b(blk.ln1.data(), dqkv.data(), blk.W_qkv.grad.data(), D_MODEL, bt, 3 * D_MODEL, threads);
            std::fill(blk.b_qkv.grad.begin(), blk.b_qkv.grad.end(), 0.0f);
            for (int r = 0; r < bt; ++r)
                for (int d = 0; d < 3 * D_MODEL; ++d) blk.b_qkv.grad[d] += dqkv[static_cast<size_t>(r) * (3 * D_MODEL) + d];

            matmul_a_bt(dqkv.data(), blk.W_qkv.data.data(), dln.data(), bt, 3 * D_MODEL, D_MODEL, threads);
            layernorm_backward(dln.data(), blk.xhat1.data(), blk.rstd1.data(), blk.ln1_g.data.data(), dx_tmp.data(), blk.ln1_g.grad.data(), blk.ln1_b.grad.data(), bt);
            for (size_t i = 0; i < static_cast<size_t>(bt) * D_MODEL; ++i) dx[i] += dx_tmp[i];
        }

        // Backward Embeddings
        std::fill(wte.grad.begin(), wte.grad.end(), 0.0f);
        std::fill(wpe.grad.begin(), wpe.grad.end(), 0.0f);
        for (int b = 0; b < B; ++b) {
            for (int t = 0; t < T; ++t) {
                const float* dxr = dx.data() + static_cast<size_t>(b * T + t) * D_MODEL;
                float* gwte = wte.grad.data() + static_cast<size_t>(x_ids[b * T + t]) * D_MODEL;
                float* gwpe = wpe.grad.data() + static_cast<size_t>(t) * D_MODEL;
                for (int d = 0; d < D_MODEL; ++d) { gwte[d] += dxr[d]; gwpe[d] += dxr[d]; }
            }
        }

        // AdamW step
        ++step_num;
        const float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
        const float bc1_inv = static_cast<float>(1.0 / (1.0 - std::pow(0.9, step_num)));
        const float bc2_inv = static_cast<float>(1.0 / (1.0 - std::pow(0.999, step_num)));
        for (auto* p : all_params) {
            const float p_wd = p->use_wd ? wd : 0.0f;
            const size_t n = p->data.size();
            float* __restrict pd = p->data.data();
            float* __restrict pm = p->m.data();
            float* __restrict pv = p->v.data();
            const float* __restrict pg = p->grad.data();
            for (size_t i = 0; i < n; ++i) {
                const float g = pg[i];
                const float mi = b1 * pm[i] + (1.0f - b1) * g;
                const float vi = b2 * pv[i] + (1.0f - b2) * g * g;
                pm[i] = mi;
                pv[i] = vi;
                const float mhat = mi * bc1_inv;
                const float vhat = vi * bc2_inv;
                pd[i] -= lr * (mhat / (std::sqrt(vhat) + eps) + p_wd * pd[i]);
            }
        }
        return loss_sum / static_cast<double>(bt);
    }

    double evaluate_val(const std::vector<uint8_t>& val_ids, int B, int eval_batches, int threads) {
        double loss_sum = 0.0;
        std::vector<uint8_t> xb(static_cast<size_t>(B) * CTX_LEN), yb(static_cast<size_t>(B) * CTX_LEN);
        const int bt = B * CTX_LEN;
        for (int bi = 0; bi < eval_batches; ++bi) {
            const int base = bi * bt;
            for (int r = 0; r < B; ++r) {
                const int s = base + r * CTX_LEN;
                std::memcpy(xb.data() + static_cast<size_t>(r) * CTX_LEN, val_ids.data() + s, CTX_LEN);
                std::memcpy(yb.data() + static_cast<size_t>(r) * CTX_LEN, val_ids.data() + s + 1, CTX_LEN);
            }
            forward_logits(xb.data(), B, CTX_LEN, threads, logits.data());
            double b_loss = 0.0;
            for (int r = 0; r < bt; ++r) {
                const float* lr_row = logits.data() + static_cast<size_t>(r) * V;
                float mx = lr_row[0];
                for (int k = 1; k < V; ++k) if (lr_row[k] > mx) mx = lr_row[k];
                float se = 0.0f;
                for (int k = 0; k < V; ++k) se += std::exp(lr_row[k] - mx);
                const float py = std::max(std::exp(lr_row[yb[r]] - mx) / se, 1e-12f);
                b_loss += -static_cast<double>(std::log(py));
            }
            loss_sum += b_loss / static_cast<double>(bt);
        }
        return loss_sum / static_cast<double>(eval_batches);
    }

    std::vector<int> generate(const std::vector<int>& prompt, int gen_tokens, float temp, uint64_t seed, int threads) {
        SplitMix64 grng(seed);
        std::vector<int> seq = prompt;
        std::vector<uint8_t> ctx(CTX_LEN);
        std::vector<float> probs(static_cast<size_t>(V));
        const float inv_t = 1.0f / temp;
        for (int g = 0; g < gen_tokens; ++g) {
            const int cur_t = std::min(static_cast<int>(seq.size()), CTX_LEN);
            const int start = static_cast<int>(seq.size()) - cur_t;
            for (int i = 0; i < cur_t; ++i) ctx[static_cast<size_t>(i)] = static_cast<uint8_t>(seq[static_cast<size_t>(start + i)]);
            forward_logits(ctx.data(), 1, cur_t, threads, logits.data());
            const float* last = logits.data() + static_cast<size_t>(cur_t - 1) * V;
            float mx = last[0] * inv_t;
            for (int k = 1; k < V; ++k) { float v = last[k] * inv_t; if (v > mx) mx = v; }
            float se = 0.0f;
            for (int k = 0; k < V; ++k) { probs[static_cast<size_t>(k)] = std::exp(last[k] * inv_t - mx); se += probs[static_cast<size_t>(k)]; }
            const double u = grng.next_f64_open01();
            double cdf = 0.0;
            int nxt = V - 1;
            for (int k = 0; k < V; ++k) {
                cdf += static_cast<double>(probs[static_cast<size_t>(k)] / se);
                if (u <= cdf) { nxt = k; break; }
            }
            seq.push_back(nxt);
        }
        return seq;
    }
};

std::string json_escape(const std::string& s) {
    std::string out;
    for (unsigned char c : s) {
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else out.push_back(static_cast<char>(c));
    }
    return out;
}

double sec_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

} // namespace

int main(int argc, char** argv) {
    std::string data_dir, json_out;
    int steps = 200, batch_size = 16, eval_batches = 16, gen_tokens = 256, threads = 1;
    float lr = 3e-3f, wd = 0.01f;
    uint64_t seed = 42;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto nv = [&]() -> std::string { return argv[++i]; };
        if (a == "--data-dir") data_dir = nv();
        else if (a == "--steps") steps = std::stoi(nv());
        else if (a == "--batch-size") batch_size = std::stoi(nv());
        else if (a == "--lr") lr = std::stof(nv());
        else if (a == "--weight-decay") wd = std::stof(nv());
        else if (a == "--seed") seed = std::stoull(nv());
        else if (a == "--eval-batches") eval_batches = std::stoi(nv());
        else if (a == "--gen-tokens") gen_tokens = std::stoi(nv());
        else if (a == "--threads") threads = std::stoi(nv());
        else if (a == "--json-out") json_out = nv();
    }
    if (data_dir.empty()) { std::cerr << "Missing --data-dir\n"; return 1; }

#ifdef _OPENMP
    omp_set_num_threads(std::max(1, threads));
    const std::string runtime_str = threads > 1 ? "GCC C++17 (OpenMP)" : "GCC C++17 (single-thread)";
#else
    threads = 1;
    const std::string runtime_str = "GCC C++17 (single-thread)";
#endif

    const auto t_load0 = std::chrono::steady_clock::now();
    const Corpus corpus = load_corpus(data_dir);
    const double load_time_s = sec_since(t_load0);

    SplitMix64 rng(seed);
    const auto t_init0 = std::chrono::steady_clock::now();
    CharGPT gpt(corpus.vocab_size, rng, batch_size);
    const double init_time_s = sec_since(t_init0);

    std::cout << "[C++17] CharGPT | params=" << gpt.total_params() << " | V=" << corpus.vocab_size
              << " | " << runtime_str << " | threads=" << threads
              << " | steps=" << steps << " | B=" << batch_size << " | T=" << CTX_LEN << "\n" << std::flush;

    const double val0 = gpt.evaluate_val(corpus.val_ids, batch_size, eval_batches, threads);
    std::cout << "  Step   0/" << steps << " | val_loss=" << std::fixed << std::setprecision(4) << val0 << "\n" << std::flush;

    const uint64_t max_start = corpus.train_ids.size() - CTX_LEN - 1;
    const int eval_every = std::max(1, steps / 5);
    std::vector<uint8_t> xb(static_cast<size_t>(batch_size) * CTX_LEN), yb(static_cast<size_t>(batch_size) * CTX_LEN);
    struct Rec { int step; double train_loss, val_loss, elapsed_s; };
    std::vector<Rec> history;
    double total_train_s = 0.0, total_eval_s = 0.0, last_loss = val0;

    for (int st = 1; st <= steps; ++st) {
        const auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < batch_size; ++r) {
            const uint64_t pos = rng.next_u64() % max_start;
            std::memcpy(xb.data() + static_cast<size_t>(r) * CTX_LEN, corpus.train_ids.data() + pos, CTX_LEN);
            std::memcpy(yb.data() + static_cast<size_t>(r) * CTX_LEN, corpus.train_ids.data() + pos + 1, CTX_LEN);
        }
        last_loss = gpt.train_step(xb.data(), yb.data(), batch_size, CTX_LEN, lr, wd, threads);
        total_train_s += sec_since(t0);

        if (st % eval_every == 0 || st == steps) {
            const auto te0 = std::chrono::steady_clock::now();
            const double vl = gpt.evaluate_val(corpus.val_ids, batch_size, eval_batches, threads);
            total_eval_s += sec_since(te0);
            history.push_back({st, last_loss, vl, total_train_s});
            std::cout << "  Step " << std::setw(3) << st << "/" << steps
                      << " | train_loss=" << std::setprecision(4) << last_loss
                      << " | val_loss=" << vl
                      << " | train_elapsed=" << std::setprecision(2) << total_train_s << "s\n" << std::flush;
        }
    }

    const auto tg0 = std::chrono::steady_clock::now();
    const auto gen_ids = gpt.generate(corpus.prompt_ids, gen_tokens, 0.75f, seed + 1000, threads);
    const double gen_time_s = sec_since(tg0);
    std::string gen_text;
    for (int id : gen_ids) gen_text += corpus.chars[static_cast<size_t>(id)];

    const double train_tps = static_cast<double>(steps * batch_size * CTX_LEN) / total_train_s;
    const double gen_tps = static_cast<double>(gen_tokens) / gen_time_s;
    std::cout << "[C++17] Done | train=" << std::setprecision(3) << total_train_s << "s ("
              << std::setprecision(0) << train_tps << " tok/s) | gen_" << gen_tokens << "tok="
              << std::setprecision(3) << gen_time_s << "s (" << std::setprecision(1) << gen_tps
              << " tok/s) | val_loss=" << std::setprecision(4) << history.back().val_loss << "\n" << std::flush;

    if (!json_out.empty()) {
        std::ofstream out(json_out);
        out << std::fixed << std::setprecision(8);
        out << "{\n"
            << "  \"language\": \"C++17\",\n"
            << "  \"runtime\": \"" << runtime_str << "\",\n"
            << "  \"threads\": " << threads << ",\n"
            << "  \"vocab_size\": " << corpus.vocab_size << ",\n"
            << "  \"parameters\": " << gpt.total_params() << ",\n"
            << "  \"steps\": " << steps << ",\n"
            << "  \"batch_size\": " << batch_size << ",\n"
            << "  \"context_len\": " << CTX_LEN << ",\n"
            << "  \"lr\": " << lr << ",\n"
            << "  \"weight_decay\": " << wd << ",\n"
            << "  \"seed\": " << seed << ",\n"
            << "  \"load_time_s\": " << load_time_s << ",\n"
            << "  \"init_time_s\": " << init_time_s << ",\n"
            << "  \"total_train_time_s\": " << total_train_s << ",\n"
            << "  \"total_eval_time_s\": " << total_eval_s << ",\n"
            << "  \"train_tokens_per_sec\": " << train_tps << ",\n"
            << "  \"gen_tokens\": " << gen_tokens << ",\n"
            << "  \"gen_time_s\": " << gen_time_s << ",\n"
            << "  \"gen_tokens_per_sec\": " << gen_tps << ",\n"
            << "  \"initial_val_loss\": " << val0 << ",\n"
            << "  \"final_train_loss\": " << history.back().train_loss << ",\n"
            << "  \"final_val_loss\": " << history.back().val_loss << ",\n"
            << "  \"generated_sample\": \"" << json_escape(gen_text) << "\",\n"
            << "  \"history\": [\n";
        for (size_t i = 0; i < history.size(); ++i) {
            const auto& h = history[i];
            out << "    {\"step\": " << h.step << ", \"train_loss\": " << h.train_loss
                << ", \"val_loss\": " << h.val_loss << ", \"elapsed_train_s\": " << h.elapsed_s << "}"
                << (i + 1 < history.size() ? "," : "") << "\n";
        }
        out << "  ]\n}\n";
    }
    return 0;
}
