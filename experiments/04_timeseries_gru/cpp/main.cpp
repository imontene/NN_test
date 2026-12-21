// Gated Recurrent Unit (GRU) with Backpropagation Through Time (BPTT) in C++17.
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
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

constexpr int HIDDEN_DIM = 64;
constexpr int SEQ_LEN = 48;
constexpr int N_TRAIN = 6400;
constexpr int N_TEST = 1600;
constexpr double PI = 3.14159265358979323846;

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
            const double u1 = next_f64_open01(), u2 = next_f64_open01();
            const double r = std::sqrt(-2.0 * std::log(u1)) * std_dev;
            const double theta = two_pi * u2;
            out[i] = static_cast<float>(r * std::cos(theta));
            if (i + 1 < n) out[i + 1] = static_cast<float>(r * std::sin(theta));
        }
    }

    void shuffle_indices(std::vector<int>& idx) {
        std::iota(idx.begin(), idx.end(), 0);
        for (size_t i = idx.size() - 1; i > 0; --i) {
            const size_t j = static_cast<size_t>(next_u64() % (i + 1));
            std::swap(idx[i], idx[j]);
        }
    }
};

std::vector<float> read_f32_bin(const std::string& path, size_t count) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot open " + path);
    std::vector<float> buf(count);
    f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(count * sizeof(float)));
    return buf;
}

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

// C(M, N) = A(M, K) * B(K, N) + x_col(M) * w_in(N) + bias(N)
void gru_linear_fwd(
    const float* __restrict A, const float* __restrict B,
    const float* __restrict x_col, const float* __restrict w_in, const float* __restrict bias,
    float* __restrict C, int M, int K, int N, int threads
) {
    auto run_row = [&](int i) {
        float* __restrict cr = C + static_cast<size_t>(i) * N;
        const float xi = x_col[i];
        for (int j = 0; j < N; ++j) cr[j] = bias[j] + xi * w_in[j];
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

// C(M, N) += A(K, M)^T * B(K, N)
void matmul_at_b_accum(
    const float* __restrict A, const float* __restrict B, float* __restrict C,
    int M, int K, int N, int threads
) {
    auto run_row = [&](int i) {
        float* __restrict cr = C + static_cast<size_t>(i) * N;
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

// C(M, N) = A(M, K) * B(N, K)^T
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

struct Param {
    std::vector<float> data, grad, m, v;
    bool use_wd = false;
    Param(size_t n, bool wd) : data(n, 0.0f), grad(n, 0.0f), m(n, 0.0f), v(n, 0.0f), use_wd(wd) {}
};

struct GruForecaster {
    Param W_zr, U_zr, b_zr, W_n, U_n, b_n, W_out, b_out;
    std::vector<Param*> all_params;
    int step_num = 0;

    // Pre-allocated BPTT buffers
    std::vector<float> x_t_buf;
    std::vector<float> h_hist, z_hist, r_hist, rh_hist, n_hist;
    std::vector<float> pre_zr, pre_n, yhat, dyhat;
    std::vector<float> dh_next, dh_prev, dn, dz, dpre_n, drh, dpre_zr, dh_from_zr;

    GruForecaster(SplitMix64& rng, int max_b)
        : W_zr(2 * HIDDEN_DIM, false),
          U_zr(HIDDEN_DIM * 2 * HIDDEN_DIM, true),
          b_zr(2 * HIDDEN_DIM, false),
          W_n(HIDDEN_DIM, false),
          U_n(HIDDEN_DIM * HIDDEN_DIM, true),
          b_n(HIDDEN_DIM, false),
          W_out(HIDDEN_DIM, true),
          b_out(1, false),
          x_t_buf(static_cast<size_t>(max_b)),
          h_hist(static_cast<size_t>(SEQ_LEN + 1) * max_b * HIDDEN_DIM),
          z_hist(static_cast<size_t>(SEQ_LEN) * max_b * HIDDEN_DIM),
          r_hist(static_cast<size_t>(SEQ_LEN) * max_b * HIDDEN_DIM),
          rh_hist(static_cast<size_t>(SEQ_LEN) * max_b * HIDDEN_DIM),
          n_hist(static_cast<size_t>(SEQ_LEN) * max_b * HIDDEN_DIM),
          pre_zr(static_cast<size_t>(max_b) * 2 * HIDDEN_DIM),
          pre_n(static_cast<size_t>(max_b) * HIDDEN_DIM),
          yhat(static_cast<size_t>(max_b)),
          dyhat(static_cast<size_t>(max_b)),
          dh_next(static_cast<size_t>(max_b) * HIDDEN_DIM),
          dh_prev(static_cast<size_t>(max_b) * HIDDEN_DIM),
          dn(static_cast<size_t>(max_b) * HIDDEN_DIM),
          dz(static_cast<size_t>(max_b) * HIDDEN_DIM),
          dpre_n(static_cast<size_t>(max_b) * HIDDEN_DIM),
          drh(static_cast<size_t>(max_b) * HIDDEN_DIM),
          dpre_zr(static_cast<size_t>(max_b) * 2 * HIDDEN_DIM),
          dh_from_zr(static_cast<size_t>(max_b) * HIDDEN_DIM) {
        const double u_std = std::sqrt(1.0 / HIDDEN_DIM);
        rng.fill_normal_f32(W_zr.data, 0.2);
        rng.fill_normal_f32(U_zr.data, u_std);
        rng.fill_normal_f32(W_n.data, 0.2);
        rng.fill_normal_f32(U_n.data, u_std);
        rng.fill_normal_f32(W_out.data, u_std);
        all_params = {&W_zr, &U_zr, &b_zr, &W_n, &U_n, &b_n, &W_out, &b_out};
    }

    size_t total_params() const {
        size_t s = 0;
        for (const auto* p : all_params) s += p->data.size();
        return s;
    }

    double train_batch(
        const std::vector<float>& X_all, const std::vector<float>& Y_all,
        const int* bidx, int b, float lr, float wd, int threads
    ) {
        const size_t bh = static_cast<size_t>(b) * HIDDEN_DIM;
        std::memset(h_hist.data(), 0, bh * sizeof(float));

        // Forward over T=48 steps
        for (int t = 0; t < SEQ_LEN; ++t) {
            for (int i = 0; i < b; ++i) x_t_buf[static_cast<size_t>(i)] = X_all[static_cast<size_t>(bidx[i]) * SEQ_LEN + t];
            const float* hp = h_hist.data() + static_cast<size_t>(t) * bh;
            float* zt = z_hist.data() + static_cast<size_t>(t) * bh;
            float* rt = r_hist.data() + static_cast<size_t>(t) * bh;
            float* rht = rh_hist.data() + static_cast<size_t>(t) * bh;
            float* nt = n_hist.data() + static_cast<size_t>(t) * bh;
            float* ht = h_hist.data() + static_cast<size_t>(t + 1) * bh;

            gru_linear_fwd(hp, U_zr.data.data(), x_t_buf.data(), W_zr.data.data(), b_zr.data.data(),
                           pre_zr.data(), b, HIDDEN_DIM, 2 * HIDDEN_DIM, threads);
            for (int i = 0; i < b; ++i) {
                const float* pz = pre_zr.data() + static_cast<size_t>(i) * (2 * HIDDEN_DIM);
                const float* pr = pz + HIDDEN_DIM;
                const float* hpi = hp + static_cast<size_t>(i) * HIDDEN_DIM;
                float* zti = zt + static_cast<size_t>(i) * HIDDEN_DIM;
                float* rti = rt + static_cast<size_t>(i) * HIDDEN_DIM;
                float* rhti = rht + static_cast<size_t>(i) * HIDDEN_DIM;
                for (int d = 0; d < HIDDEN_DIM; ++d) {
                    zti[d] = 1.0f / (1.0f + std::exp(-pz[d]));
                    const float rv = 1.0f / (1.0f + std::exp(-pr[d]));
                    rti[d] = rv;
                    rhti[d] = rv * hpi[d];
                }
            }
            gru_linear_fwd(rht, U_n.data.data(), x_t_buf.data(), W_n.data.data(), b_n.data.data(),
                           pre_n.data(), b, HIDDEN_DIM, HIDDEN_DIM, threads);
            for (size_t idx = 0; idx < bh; ++idx) {
                const float nv = std::tanh(pre_n[idx]);
                nt[idx] = nv;
                ht[idx] = (1.0f - zt[idx]) * nv + zt[idx] * hp[idx];
            }
        }

        // Readout + MSE
        const float* h_last = h_hist.data() + static_cast<size_t>(SEQ_LEN) * bh;
        double mse_sum = 0.0;
        const float scale_d = 2.0f / static_cast<float>(b);
        for (auto* p : all_params) std::fill(p->grad.begin(), p->grad.end(), 0.0f);

        for (int i = 0; i < b; ++i) {
            const float* hi = h_last + static_cast<size_t>(i) * HIDDEN_DIM;
            const float yh = dot_row(hi, W_out.data.data(), HIDDEN_DIM) + b_out.data[0];
            const float df = yh - Y_all[static_cast<size_t>(bidx[i])];
            mse_sum += static_cast<double>(df) * static_cast<double>(df);
            const float dy = df * scale_d;
            b_out.grad[0] += dy;
            axpy_row(W_out.grad.data(), hi, dy, HIDDEN_DIM);
            float* dh0 = dh_next.data() + static_cast<size_t>(i) * HIDDEN_DIM;
            for (int d = 0; d < HIDDEN_DIM; ++d) dh0[d] = dy * W_out.data[d];
        }

        // BPTT backward from t = SEQ_LEN - 1 down to 0
        for (int t = SEQ_LEN - 1; t >= 0; --t) {
            for (int i = 0; i < b; ++i) x_t_buf[static_cast<size_t>(i)] = X_all[static_cast<size_t>(bidx[i]) * SEQ_LEN + t];
            const float* hp = h_hist.data() + static_cast<size_t>(t) * bh;
            const float* zt = z_hist.data() + static_cast<size_t>(t) * bh;
            const float* rt = r_hist.data() + static_cast<size_t>(t) * bh;
            const float* rht = rh_hist.data() + static_cast<size_t>(t) * bh;
            const float* nt = n_hist.data() + static_cast<size_t>(t) * bh;

            for (size_t idx = 0; idx < bh; ++idx) {
                const float dh = dh_next[idx];
                const float zv = zt[idx], nv = nt[idx];
                const float dnv = dh * (1.0f - zv);
                dz[idx] = dh * (hp[idx] - nv);
                dh_prev[idx] = dh * zv;
                dpre_n[idx] = dnv * (1.0f - nv * nv);
            }

            matmul_at_b_accum(rht, dpre_n.data(), U_n.grad.data(), HIDDEN_DIM, b, HIDDEN_DIM, threads);
            for (int i = 0; i < b; ++i) {
                const float* dpn = dpre_n.data() + static_cast<size_t>(i) * HIDDEN_DIM;
                axpy_row(W_n.grad.data(), dpn, x_t_buf[static_cast<size_t>(i)], HIDDEN_DIM);
                for (int d = 0; d < HIDDEN_DIM; ++d) b_n.grad[d] += dpn[d];
            }

            matmul_a_bt(dpre_n.data(), U_n.data.data(), drh.data(), b, HIDDEN_DIM, HIDDEN_DIM, threads);

            for (int i = 0; i < b; ++i) {
                const size_t off = static_cast<size_t>(i) * HIDDEN_DIM;
                float* dpz = dpre_zr.data() + static_cast<size_t>(i) * (2 * HIDDEN_DIM);
                float* dpr = dpz + HIDDEN_DIM;
                for (int d = 0; d < HIDDEN_DIM; ++d) {
                    const float dr = drh[off + d] * hp[off + d];
                    dh_prev[off + d] += drh[off + d] * rt[off + d];
                    const float zv = zt[off + d], rv = rt[off + d];
                    dpz[d] = dz[off + d] * zv * (1.0f - zv);
                    dpr[d] = dr * rv * (1.0f - rv);
                }
            }

            matmul_at_b_accum(hp, dpre_zr.data(), U_zr.grad.data(), HIDDEN_DIM, b, 2 * HIDDEN_DIM, threads);
            for (int i = 0; i < b; ++i) {
                const float* dpzr = dpre_zr.data() + static_cast<size_t>(i) * (2 * HIDDEN_DIM);
                axpy_row(W_zr.grad.data(), dpzr, x_t_buf[static_cast<size_t>(i)], 2 * HIDDEN_DIM);
                for (int d = 0; d < 2 * HIDDEN_DIM; ++d) b_zr.grad[d] += dpzr[d];
            }

            matmul_a_bt(dpre_zr.data(), U_zr.data.data(), dh_from_zr.data(), b, 2 * HIDDEN_DIM, HIDDEN_DIM, threads);
            for (size_t idx = 0; idx < bh; ++idx) dh_next[idx] = dh_prev[idx] + dh_from_zr[idx];
        }

        // AdamW step
        ++step_num;
        const float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
        const float bc1_inv = static_cast<float>(1.0 / (1.0 - std::pow(0.9, step_num)));
        const float bc2_inv = static_cast<float>(1.0 / (1.0 - std::pow(0.999, step_num)));
        for (auto* p : all_params) {
            const float pwd = p->use_wd ? wd : 0.0f;
            for (size_t i = 0; i < p->data.size(); ++i) {
                const float g = p->grad[i];
                const float mi = b1 * p->m[i] + (1.0f - b1) * g;
                const float vi = b2 * p->v[i] + (1.0f - b2) * g * g;
                p->m[i] = mi; p->v[i] = vi;
                p->data[i] -= lr * ((mi * bc1_inv) / (std::sqrt(vi * bc2_inv) + eps) + pwd * p->data[i]);
            }
        }
        return mse_sum / static_cast<double>(b);
    }

    std::vector<float> predict_batch(const std::vector<float>& X, int n, int eval_b, int threads) {
        std::vector<float> preds(static_cast<size_t>(n));
        std::vector<float> h(static_cast<size_t>(eval_b) * HIDDEN_DIM);
        std::vector<float> pz(static_cast<size_t>(eval_b) * 2 * HIDDEN_DIM);
        std::vector<float> rh(static_cast<size_t>(eval_b) * HIDDEN_DIM);
        std::vector<float> pn(static_cast<size_t>(eval_b) * HIDDEN_DIM);
        std::vector<float> xt(static_cast<size_t>(eval_b));
        std::vector<float> zbuf(static_cast<size_t>(eval_b) * HIDDEN_DIM);

        for (int start = 0; start < n; start += eval_b) {
            const int b = std::min(eval_b, n - start);
            std::fill(h.begin(), h.begin() + static_cast<size_t>(b) * HIDDEN_DIM, 0.0f);
            for (int t = 0; t < SEQ_LEN; ++t) {
                for (int i = 0; i < b; ++i) xt[static_cast<size_t>(i)] = X[static_cast<size_t>(start + i) * SEQ_LEN + t];
                gru_linear_fwd(h.data(), U_zr.data.data(), xt.data(), W_zr.data.data(), b_zr.data.data(),
                               pz.data(), b, HIDDEN_DIM, 2 * HIDDEN_DIM, threads);
                for (int i = 0; i < b; ++i) {
                    const float* pzi = pz.data() + static_cast<size_t>(i) * (2 * HIDDEN_DIM);
                    const float* pri = pzi + HIDDEN_DIM;
                    const size_t off = static_cast<size_t>(i) * HIDDEN_DIM;
                    for (int d = 0; d < HIDDEN_DIM; ++d) {
                        zbuf[off + d] = 1.0f / (1.0f + std::exp(-pzi[d]));
                        rh[off + d] = (1.0f / (1.0f + std::exp(-pri[d]))) * h[off + d];
                    }
                }
                gru_linear_fwd(rh.data(), U_n.data.data(), xt.data(), W_n.data.data(), b_n.data.data(),
                               pn.data(), b, HIDDEN_DIM, HIDDEN_DIM, threads);
                for (size_t idx = 0; idx < static_cast<size_t>(b) * HIDDEN_DIM; ++idx) {
                    const float nv = std::tanh(pn[idx]);
                    h[idx] = (1.0f - zbuf[idx]) * nv + zbuf[idx] * h[idx];
                }
            }
            for (int i = 0; i < b; ++i) {
                preds[static_cast<size_t>(start + i)] =
                    dot_row(h.data() + static_cast<size_t>(i) * HIDDEN_DIM, W_out.data.data(), HIDDEN_DIM) + b_out.data[0];
            }
        }
        return preds;
    }

    std::vector<float> predict_streaming_1by1(const std::vector<float>& X, int n) {
        std::vector<float> preds(static_cast<size_t>(n));
        float h[HIDDEN_DIM], pz[2 * HIDDEN_DIM], z[HIDDEN_DIM], rh[HIDDEN_DIM], pn[HIDDEN_DIM];
        for (int i = 0; i < n; ++i) {
            std::memset(h, 0, sizeof(h));
            const float* seq = X.data() + static_cast<size_t>(i) * SEQ_LEN;
            for (int t = 0; t < SEQ_LEN; ++t) {
                const float xt = seq[t];
                for (int j = 0; j < 2 * HIDDEN_DIM; ++j) pz[j] = b_zr.data[j] + xt * W_zr.data[j];
                for (int k = 0; k < HIDDEN_DIM; ++k) axpy_row(pz, U_zr.data.data() + static_cast<size_t>(k) * (2 * HIDDEN_DIM), h[k], 2 * HIDDEN_DIM);
                for (int d = 0; d < HIDDEN_DIM; ++d) {
                    z[d] = 1.0f / (1.0f + std::exp(-pz[d]));
                    rh[d] = (1.0f / (1.0f + std::exp(-pz[HIDDEN_DIM + d]))) * h[d];
                }
                for (int j = 0; j < HIDDEN_DIM; ++j) pn[j] = b_n.data[j] + xt * W_n.data[j];
                for (int k = 0; k < HIDDEN_DIM; ++k) axpy_row(pn, U_n.data.data() + static_cast<size_t>(k) * HIDDEN_DIM, rh[k], HIDDEN_DIM);
                for (int d = 0; d < HIDDEN_DIM; ++d) {
                    const float nv = std::tanh(pn[d]);
                    h[d] = (1.0f - z[d]) * nv + z[d] * h[d];
                }
            }
            preds[static_cast<size_t>(i)] = dot_row(h, W_out.data.data(), HIDDEN_DIM) + b_out.data[0];
        }
        return preds;
    }
};

double sec_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

} // namespace

int main(int argc, char** argv) {
    std::string data_dir, json_out;
    int epochs = 8, batch_size = 32, threads = 1;
    float lr = 3e-3f, wd = 1e-4f;
    uint64_t seed = 42;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto nv = [&]() -> std::string { return argv[++i]; };
        if (a == "--data-dir") data_dir = nv();
        else if (a == "--epochs") epochs = std::stoi(nv());
        else if (a == "--batch-size") batch_size = std::stoi(nv());
        else if (a == "--lr") lr = std::stof(nv());
        else if (a == "--weight-decay") wd = std::stof(nv());
        else if (a == "--seed") seed = std::stoull(nv());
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
    const auto train_x = read_f32_bin(data_dir + "/train_x.bin", static_cast<size_t>(N_TRAIN) * SEQ_LEN);
    const auto train_y = read_f32_bin(data_dir + "/train_y.bin", N_TRAIN);
    const auto test_x = read_f32_bin(data_dir + "/test_x.bin", static_cast<size_t>(N_TEST) * SEQ_LEN);
    const auto test_y = read_f32_bin(data_dir + "/test_y.bin", N_TEST);
    const double load_time_s = sec_since(t_load0);

    SplitMix64 rng(seed);
    const auto t_init0 = std::chrono::steady_clock::now();
    GruForecaster gru(rng, batch_size);
    const double init_time_s = sec_since(t_init0);

    double y_mean = 0.0;
    for (float v : test_y) y_mean += v;
    y_mean /= N_TEST;
    double test_var = 0.0;
    for (float v : test_y) { double df = v - y_mean; test_var += df * df; }
    test_var /= N_TEST;

    std::cout << "[C++17] GRU(" << HIDDEN_DIM << ") | params=" << gru.total_params()
              << " | " << runtime_str << " | threads=" << threads
              << " | epochs=" << epochs << " | B=" << batch_size << " | T=" << SEQ_LEN << "\n" << std::flush;

    std::vector<int> indices(N_TRAIN);
    struct Rec { int epoch; double train_mse, test_mse, test_rmse, test_r2, train_s, eval_s; };
    std::vector<Rec> history;
    double total_train_s = 0.0, total_eval_s = 0.0;

    for (int ep = 1; ep <= epochs; ++ep) {
        const auto t0 = std::chrono::steady_clock::now();
        rng.shuffle_indices(indices);
        double mse_sum = 0.0;
        int nb = 0;
        for (int start = 0; start < N_TRAIN; start += batch_size) {
            const int b = std::min(batch_size, N_TRAIN - start);
            mse_sum += gru.train_batch(train_x, train_y, indices.data() + start, b, lr, wd, threads);
            ++nb;
        }
        const double ep_train_s = sec_since(t0);
        total_train_s += ep_train_s;

        const auto te0 = std::chrono::steady_clock::now();
        const auto preds = gru.predict_batch(test_x, N_TEST, 64, threads);
        const double ep_eval_s = sec_since(te0);
        total_eval_s += ep_eval_s;

        double tmse = 0.0;
        for (int i = 0; i < N_TEST; ++i) { double df = preds[i] - test_y[i]; tmse += df * df; }
        tmse /= N_TEST;
        const double trmse = std::sqrt(tmse);
        const double tr2 = 1.0 - tmse / test_var;
        history.push_back({ep, mse_sum / nb, tmse, trmse, tr2, ep_train_s, ep_eval_s});
        std::cout << "  Epoch " << std::setw(2) << ep << "/" << epochs
                  << " | train_mse=" << std::fixed << std::setprecision(5) << (mse_sum / nb)
                  << " | test_rmse=" << std::setprecision(4) << trmse
                  << " | R2=" << std::setprecision(5) << tr2
                  << " | train=" << std::setprecision(3) << ep_train_s << "s\n" << std::flush;
    }

    const auto ts0 = std::chrono::steady_clock::now();
    const auto stream_preds = gru.predict_streaming_1by1(test_x, N_TEST);
    const double stream_s = sec_since(ts0);
    double final_mse = 0.0;
    for (int i = 0; i < N_TEST; ++i) { double df = stream_preds[i] - test_y[i]; final_mse += df * df; }
    final_mse /= N_TEST;
    const double final_rmse = std::sqrt(final_mse);
    const double final_r2 = 1.0 - final_mse / test_var;

    const double train_sps = static_cast<double>(N_TRAIN * epochs) / total_train_s;
    const double stream_steps_ps = static_cast<double>(N_TEST * SEQ_LEN) / stream_s;
    std::cout << "[C++17] Done | train=" << std::setprecision(3) << total_train_s << "s ("
              << std::setprecision(0) << train_sps << " seq/s) | stream_1600="
              << std::setprecision(3) << stream_s << "s (" << std::setprecision(0) << stream_steps_ps
              << " steps/s) | RMSE=" << std::setprecision(4) << final_rmse
              << " | R2=" << std::setprecision(5) << final_r2 << "\n" << std::flush;

    if (!json_out.empty()) {
        std::ofstream out(json_out);
        out << std::fixed << std::setprecision(8);
        out << "{\n"
            << "  \"language\": \"C++17\",\n"
            << "  \"runtime\": \"" << runtime_str << "\",\n"
            << "  \"threads\": " << threads << ",\n"
            << "  \"parameters\": " << gru.total_params() << ",\n"
            << "  \"epochs\": " << epochs << ",\n"
            << "  \"batch_size\": " << batch_size << ",\n"
            << "  \"seq_len\": " << SEQ_LEN << ",\n"
            << "  \"lr\": " << lr << ",\n"
            << "  \"weight_decay\": " << wd << ",\n"
            << "  \"seed\": " << seed << ",\n"
            << "  \"load_time_s\": " << load_time_s << ",\n"
            << "  \"init_time_s\": " << init_time_s << ",\n"
            << "  \"total_train_time_s\": " << total_train_s << ",\n"
            << "  \"total_eval_time_s\": " << total_eval_s << ",\n"
            << "  \"train_seq_per_sec\": " << train_sps << ",\n"
            << "  \"stream_infer_1600_s\": " << stream_s << ",\n"
            << "  \"stream_steps_per_sec\": " << stream_steps_ps << ",\n"
            << "  \"final_train_mse\": " << history.back().train_mse << ",\n"
            << "  \"final_test_mse\": " << final_mse << ",\n"
            << "  \"final_test_rmse\": " << final_rmse << ",\n"
            << "  \"final_test_r2\": " << final_r2 << ",\n"
            << "  \"sample_truth\": [";
        for (int i = 0; i < 200; ++i) out << test_y[i] << (i + 1 < 200 ? ", " : "");
        out << "],\n  \"sample_pred\": [";
        for (int i = 0; i < 200; ++i) out << stream_preds[i] << (i + 1 < 200 ? ", " : "");
        out << "],\n  \"history\": [\n";
        for (size_t i = 0; i < history.size(); ++i) {
            const auto& h = history[i];
            out << "    {\"epoch\": " << h.epoch << ", \"train_mse\": " << h.train_mse
                << ", \"test_mse\": " << h.test_mse << ", \"test_rmse\": " << h.test_rmse
                << ", \"test_r2\": " << h.test_r2 << ", \"train_time_s\": " << h.train_s
                << ", \"eval_time_s\": " << h.eval_s << "}" << (i + 1 < history.size() ? "," : "") << "\n";
        }
        out << "  ]\n}\n";
    }
    return 0;
}
