// Fashion-MNIST Denoising Autoencoder (784 -> 128 -> 32 -> 128 -> 784, MSE, AdamW)
// Implemented from scratch in C++17 + OpenMP (zero external libraries).

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

constexpr int IN_DIM = 784;
constexpr int H1_DIM = 128;
constexpr int LATENT_DIM = 32;
constexpr int H2_DIM = 128;
constexpr int OUT_DIM = 784;
constexpr int N_TRAIN = 20000;
constexpr int N_TEST = 5000;
constexpr int N_STREAM = 1000;
constexpr int SAMPLE_INDICES[10] = {19, 2, 1, 13, 6, 8, 4, 9, 18, 0};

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
        return (static_cast<double>(next_u64() >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    }

    void fill_normal_f32(std::vector<float>& out, double std_dev) {
        constexpr double TWO_PI = 6.283185307179586476925286766559;
        const size_t n = out.size();
        for (size_t i = 0; i < n; i += 2) {
            const double u1 = next_f64_open01();
            const double u2 = next_f64_open01();
            const double r = std::sqrt(-2.0 * std::log(u1)) * std_dev;
            const double th = TWO_PI * u2;
            out[i] = static_cast<float>(r * std::cos(th));
            if (i + 1 < n) out[i + 1] = static_cast<float>(r * std::sin(th));
        }
    }

    void shuffle_indices(std::vector<int>& idx) {
        for (int i = 0; i < static_cast<int>(idx.size()); ++i) idx[static_cast<size_t>(i)] = i;
        for (int i = static_cast<int>(idx.size()) - 1; i > 0; --i) {
            const int j = static_cast<int>(next_u64() % static_cast<uint64_t>(i + 1));
            std::swap(idx[static_cast<size_t>(i)], idx[static_cast<size_t>(j)]);
        }
    }
};

std::vector<float> read_f32_bin(const std::string& path, size_t count) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Failed to open " + path);
    std::vector<float> buf(count);
    f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(count * sizeof(float)));
    if (!f) throw std::runtime_error("Short read on " + path);
    return buf;
}

static inline void axpy_row(float* __restrict y, const float* __restrict x, float a, int n) {
#pragma omp simd
    for (int j = 0; j < n; ++j) y[j] += a * x[j];
}

static inline float dot_row(const float* __restrict a, const float* __restrict b, int n) {
    float acc = 0.0f;
#pragma omp simd reduction(+ : acc)
    for (int j = 0; j < n; ++j) acc += a[j] * b[j];
    return acc;
}

// C[M, N] = A[M, K] * B[K, N] + bias[N]
void matmul_add_bias(const float* A, const float* B, const float* bias, float* C,
                     int M, int K, int N, int threads) {
    auto row_fn = [&](int i) {
        float* c = C + static_cast<size_t>(i) * N;
        std::memcpy(c, bias, static_cast<size_t>(N) * sizeof(float));
        const float* a = A + static_cast<size_t>(i) * K;
        for (int k = 0; k < K; ++k) {
            axpy_row(c, B + static_cast<size_t>(k) * N, a[k], N);
        }
    };
#ifdef _OPENMP
    if (threads > 1 && M >= 16 && static_cast<long long>(M) * K * N >= 500000LL) {
#pragma omp parallel for schedule(static)
        for (int i = 0; i < M; ++i) row_fn(i);
        return;
    }
#else
    (void)threads;
#endif
    for (int i = 0; i < M; ++i) row_fn(i);
}

// C[M, N] = A[M, K] * B[N, K]^T
void matmul_a_bt(const float* A, const float* B, float* C, int M, int K, int N, int threads) {
    auto row_fn = [&](int i) {
        const float* a = A + static_cast<size_t>(i) * K;
        float* c = C + static_cast<size_t>(i) * N;
        for (int j = 0; j < N; ++j) {
            c[j] = dot_row(a, B + static_cast<size_t>(j) * K, K);
        }
    };
#ifdef _OPENMP
    if (threads > 1 && M >= 16 && static_cast<long long>(M) * K * N >= 500000LL) {
#pragma omp parallel for schedule(static)
        for (int i = 0; i < M; ++i) row_fn(i);
        return;
    }
#else
    (void)threads;
#endif
    for (int i = 0; i < M; ++i) row_fn(i);
}

// C[M, N] = A[K, M]^T * B[K, N]
void matmul_at_b(const float* A, const float* B, float* C, int M, int K, int N, int threads) {
    auto row_fn = [&](int m) {
        float* c = C + static_cast<size_t>(m) * N;
        std::memset(c, 0, static_cast<size_t>(N) * sizeof(float));
        for (int k = 0; k < K; ++k) {
            const float a_km = A[static_cast<size_t>(k) * M + m];
            axpy_row(c, B + static_cast<size_t>(k) * N, a_km, N);
        }
    };
#ifdef _OPENMP
    if (threads > 1 && M >= 16 && static_cast<long long>(M) * K * N >= 500000LL) {
#pragma omp parallel for schedule(static)
        for (int m = 0; m < M; ++m) row_fn(m);
        return;
    }
#else
    (void)threads;
#endif
    for (int m = 0; m < M; ++m) row_fn(m);
}

void bias_grad_sum(const float* dZ, float* db, int M, int N) {
    std::memset(db, 0, static_cast<size_t>(N) * sizeof(float));
    for (int i = 0; i < M; ++i) {
        const float* row = dZ + static_cast<size_t>(i) * N;
#pragma omp simd
        for (int j = 0; j < N; ++j) db[j] += row[j];
    }
}

struct Param {
    std::vector<float> data, grad, m, v;
    bool use_wd = true;
    Param(size_t n, bool wd) : data(n, 0.0f), grad(n, 0.0f), m(n, 0.0f), v(n, 0.0f), use_wd(wd) {}
};

struct DenoisingAE {
    Param W1, b1, W2, b2, W3, b3, W4, b4;
    std::vector<Param*> all_params;
    int step_num = 0;

    // Reusable batch buffers
    std::vector<float> x_noisy_b, x_clean_b, h1, z, h2, y_hat;
    std::vector<float> dz4, dh2, dz3, dz, dz2, dh1, dz1;

    DenoisingAE(SplitMix64& rng, int max_b)
        : W1(IN_DIM * H1_DIM, true), b1(H1_DIM, false),
          W2(H1_DIM * LATENT_DIM, true), b2(LATENT_DIM, false),
          W3(LATENT_DIM * H2_DIM, true), b3(H2_DIM, false),
          W4(H2_DIM * OUT_DIM, true), b4(OUT_DIM, false),
          x_noisy_b(static_cast<size_t>(max_b) * IN_DIM),
          x_clean_b(static_cast<size_t>(max_b) * OUT_DIM),
          h1(static_cast<size_t>(max_b) * H1_DIM),
          z(static_cast<size_t>(max_b) * LATENT_DIM),
          h2(static_cast<size_t>(max_b) * H2_DIM),
          y_hat(static_cast<size_t>(max_b) * OUT_DIM),
          dz4(static_cast<size_t>(max_b) * OUT_DIM),
          dh2(static_cast<size_t>(max_b) * H2_DIM),
          dz3(static_cast<size_t>(max_b) * H2_DIM),
          dz(static_cast<size_t>(max_b) * LATENT_DIM),
          dz2(static_cast<size_t>(max_b) * LATENT_DIM),
          dh1(static_cast<size_t>(max_b) * H1_DIM),
          dz1(static_cast<size_t>(max_b) * H1_DIM) {
        rng.fill_normal_f32(W1.data, std::sqrt(2.0 / IN_DIM));
        rng.fill_normal_f32(W2.data, std::sqrt(2.0 / H1_DIM));
        rng.fill_normal_f32(W3.data, std::sqrt(2.0 / LATENT_DIM));
        rng.fill_normal_f32(W4.data, std::sqrt(1.0 / H2_DIM));
        all_params = {&W1, &b1, &W2, &b2, &W3, &b3, &W4, &b4};
    }

    size_t total_params() const {
        size_t s = 0;
        for (const auto* p : all_params) s += p->data.size();
        return s;
    }

    double train_batch(const std::vector<float>& X_noisy, const std::vector<float>& X_clean,
                       const int* bidx, int b, float lr, float wd, int threads) {
        for (int i = 0; i < b; ++i) {
            const size_t src = static_cast<size_t>(bidx[i]) * IN_DIM;
            const size_t dst = static_cast<size_t>(i) * IN_DIM;
            std::memcpy(x_noisy_b.data() + dst, X_noisy.data() + src, IN_DIM * sizeof(float));
            std::memcpy(x_clean_b.data() + dst, X_clean.data() + src, OUT_DIM * sizeof(float));
        }

        // Forward
        matmul_add_bias(x_noisy_b.data(), W1.data.data(), b1.data.data(), h1.data(), b, IN_DIM, H1_DIM, threads);
        for (size_t i = 0; i < static_cast<size_t>(b) * H1_DIM; ++i) h1[i] = h1[i] > 0.0f ? h1[i] : 0.0f;

        matmul_add_bias(h1.data(), W2.data.data(), b2.data.data(), z.data(), b, H1_DIM, LATENT_DIM, threads);
        for (size_t i = 0; i < static_cast<size_t>(b) * LATENT_DIM; ++i) z[i] = z[i] > 0.0f ? z[i] : 0.0f;

        matmul_add_bias(z.data(), W3.data.data(), b3.data.data(), h2.data(), b, LATENT_DIM, H2_DIM, threads);
        for (size_t i = 0; i < static_cast<size_t>(b) * H2_DIM; ++i) h2[i] = h2[i] > 0.0f ? h2[i] : 0.0f;

        matmul_add_bias(h2.data(), W4.data.data(), b4.data.data(), y_hat.data(), b, H2_DIM, OUT_DIM, threads);
        const size_t n_out = static_cast<size_t>(b) * OUT_DIM;
        const float scale = 2.0f / static_cast<float>(n_out);
        double sq_sum = 0.0;
        for (size_t i = 0; i < n_out; ++i) {
            const float yh = 1.0f / (1.0f + std::exp(-y_hat[i]));
            y_hat[i] = yh;
            const float diff = yh - x_clean_b[i];
            sq_sum += static_cast<double>(diff) * static_cast<double>(diff);
            dz4[i] = scale * diff * yh * (1.0f - yh);
        }

        // Backward
        matmul_at_b(h2.data(), dz4.data(), W4.grad.data(), H2_DIM, b, OUT_DIM, threads);
        bias_grad_sum(dz4.data(), b4.grad.data(), b, OUT_DIM);

        matmul_a_bt(dz4.data(), W4.data.data(), dh2.data(), b, OUT_DIM, H2_DIM, threads);
        for (size_t i = 0; i < static_cast<size_t>(b) * H2_DIM; ++i) dz3[i] = h2[i] > 0.0f ? dh2[i] : 0.0f;

        matmul_at_b(z.data(), dz3.data(), W3.grad.data(), LATENT_DIM, b, H2_DIM, threads);
        bias_grad_sum(dz3.data(), b3.grad.data(), b, H2_DIM);

        matmul_a_bt(dz3.data(), W3.data.data(), dz.data(), b, H2_DIM, LATENT_DIM, threads);
        for (size_t i = 0; i < static_cast<size_t>(b) * LATENT_DIM; ++i) dz2[i] = z[i] > 0.0f ? dz[i] : 0.0f;

        matmul_at_b(h1.data(), dz2.data(), W2.grad.data(), H1_DIM, b, LATENT_DIM, threads);
        bias_grad_sum(dz2.data(), b2.grad.data(), b, LATENT_DIM);

        matmul_a_bt(dz2.data(), W2.data.data(), dh1.data(), b, LATENT_DIM, H1_DIM, threads);
        for (size_t i = 0; i < static_cast<size_t>(b) * H1_DIM; ++i) dz1[i] = h1[i] > 0.0f ? dh1[i] : 0.0f;

        matmul_at_b(x_noisy_b.data(), dz1.data(), W1.grad.data(), IN_DIM, b, H1_DIM, threads);
        bias_grad_sum(dz1.data(), b1.grad.data(), b, H1_DIM);

        // AdamW
        ++step_num;
        const float bc1 = static_cast<float>(1.0 / (1.0 - std::pow(0.9, step_num)));
        const float bc2 = static_cast<float>(1.0 / (1.0 - std::pow(0.999, step_num)));
        constexpr float eps = 1e-8f;
        for (Param* p : all_params) {
            const float wdp = p->use_wd ? wd : 0.0f;
            float* d = p->data.data();
            float* m = p->m.data();
            float* v = p->v.data();
            const float* g = p->grad.data();
            const size_t n = p->data.size();
            for (size_t i = 0; i < n; ++i) {
                m[i] = 0.9f * m[i] + 0.1f * g[i];
                v[i] = 0.999f * v[i] + 0.001f * g[i] * g[i];
                const float mh = m[i] * bc1;
                const float vh = v[i] * bc2;
                d[i] -= lr * (mh / (std::sqrt(vh) + eps) + wdp * d[i]);
            }
        }
        return sq_sum / static_cast<double>(n_out);
    }

    std::vector<float> reconstruct_batch(const std::vector<float>& X_noisy, int n, int eval_b, int threads) {
        std::vector<float> out(static_cast<size_t>(n) * OUT_DIM);
        std::vector<float> eh1(static_cast<size_t>(eval_b) * H1_DIM);
        std::vector<float> ez(static_cast<size_t>(eval_b) * LATENT_DIM);
        std::vector<float> eh2(static_cast<size_t>(eval_b) * H2_DIM);
        for (int s = 0; s < n; s += eval_b) {
            const int b = std::min(eval_b, n - s);
            const float* xptr = X_noisy.data() + static_cast<size_t>(s) * IN_DIM;
            float* optr = out.data() + static_cast<size_t>(s) * OUT_DIM;
            matmul_add_bias(xptr, W1.data.data(), b1.data.data(), eh1.data(), b, IN_DIM, H1_DIM, threads);
            for (size_t i = 0; i < static_cast<size_t>(b) * H1_DIM; ++i) eh1[i] = eh1[i] > 0.0f ? eh1[i] : 0.0f;
            matmul_add_bias(eh1.data(), W2.data.data(), b2.data.data(), ez.data(), b, H1_DIM, LATENT_DIM, threads);
            for (size_t i = 0; i < static_cast<size_t>(b) * LATENT_DIM; ++i) ez[i] = ez[i] > 0.0f ? ez[i] : 0.0f;
            matmul_add_bias(ez.data(), W3.data.data(), b3.data.data(), eh2.data(), b, LATENT_DIM, H2_DIM, threads);
            for (size_t i = 0; i < static_cast<size_t>(b) * H2_DIM; ++i) eh2[i] = eh2[i] > 0.0f ? eh2[i] : 0.0f;
            matmul_add_bias(eh2.data(), W4.data.data(), b4.data.data(), optr, b, H2_DIM, OUT_DIM, threads);
            for (size_t i = 0; i < static_cast<size_t>(b) * OUT_DIM; ++i) optr[i] = 1.0f / (1.0f + std::exp(-optr[i]));
        }
        return out;
    }

    std::vector<float> denoise_1by1(const std::vector<float>& X_noisy, int n) {
        std::vector<float> out(static_cast<size_t>(n) * OUT_DIM);
        float sh1[H1_DIM], sz[LATENT_DIM], sh2[H2_DIM];
        for (int i = 0; i < n; ++i) {
            const float* x = X_noisy.data() + static_cast<size_t>(i) * IN_DIM;
            float* y = out.data() + static_cast<size_t>(i) * OUT_DIM;

            std::memcpy(sh1, b1.data.data(), H1_DIM * sizeof(float));
            for (int k = 0; k < IN_DIM; ++k) axpy_row(sh1, W1.data.data() + static_cast<size_t>(k) * H1_DIM, x[k], H1_DIM);
            for (int d = 0; d < H1_DIM; ++d) sh1[d] = sh1[d] > 0.0f ? sh1[d] : 0.0f;

            std::memcpy(sz, b2.data.data(), LATENT_DIM * sizeof(float));
            for (int k = 0; k < H1_DIM; ++k) axpy_row(sz, W2.data.data() + static_cast<size_t>(k) * LATENT_DIM, sh1[k], LATENT_DIM);
            for (int d = 0; d < LATENT_DIM; ++d) sz[d] = sz[d] > 0.0f ? sz[d] : 0.0f;

            std::memcpy(sh2, b3.data.data(), H2_DIM * sizeof(float));
            for (int k = 0; k < LATENT_DIM; ++k) axpy_row(sh2, W3.data.data() + static_cast<size_t>(k) * H2_DIM, sz[k], H2_DIM);
            for (int d = 0; d < H2_DIM; ++d) sh2[d] = sh2[d] > 0.0f ? sh2[d] : 0.0f;

            std::memcpy(y, b4.data.data(), OUT_DIM * sizeof(float));
            for (int k = 0; k < H2_DIM; ++k) axpy_row(y, W4.data.data() + static_cast<size_t>(k) * OUT_DIM, sh2[k], OUT_DIM);
            for (int d = 0; d < OUT_DIM; ++d) y[d] = 1.0f / (1.0f + std::exp(-y[d]));
        }
        return out;
    }
};

double sec_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

} // namespace

int main(int argc, char** argv) {
    std::string data_dir, json_out;
    int epochs = 10, batch_size = 64, threads = 1;
    float lr = 2e-3f, wd = 1e-4f;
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
    const auto train_clean = read_f32_bin(data_dir + "/train_clean.bin", static_cast<size_t>(N_TRAIN) * IN_DIM);
    const auto train_noisy = read_f32_bin(data_dir + "/train_noisy.bin", static_cast<size_t>(N_TRAIN) * IN_DIM);
    const auto test_clean = read_f32_bin(data_dir + "/test_clean.bin", static_cast<size_t>(N_TEST) * IN_DIM);
    const auto test_noisy = read_f32_bin(data_dir + "/test_noisy.bin", static_cast<size_t>(N_TEST) * IN_DIM);
    const double load_time_s = sec_since(t_load0);

    SplitMix64 rng(seed);
    const auto t_init0 = std::chrono::steady_clock::now();
    DenoisingAE ae(rng, batch_size);
    const double init_time_s = sec_since(t_init0);

    std::cout << "[C++17] DAE(784->128->32->128->784) | params=" << ae.total_params()
              << " | " << runtime_str << " | threads=" << threads
              << " | epochs=" << epochs << " | B=" << batch_size << "\n" << std::flush;

    std::vector<int> indices(N_TRAIN);
    struct Rec { int epoch; double train_mse, test_mse, test_psnr, train_s, eval_s; };
    std::vector<Rec> history;
    double total_train_s = 0.0, total_eval_s = 0.0;

    for (int ep = 1; ep <= epochs; ++ep) {
        const auto t0 = std::chrono::steady_clock::now();
        rng.shuffle_indices(indices);
        double mse_sum = 0.0;
        int nb = 0;
        for (int s = 0; s < N_TRAIN; s += batch_size) {
            const int b = std::min(batch_size, N_TRAIN - s);
            mse_sum += ae.train_batch(train_noisy, train_clean, indices.data() + s, b, lr, wd, threads);
            ++nb;
        }
        const double ep_train_s = sec_since(t0);
        total_train_s += ep_train_s;

        const auto te0 = std::chrono::steady_clock::now();
        const auto recon = ae.reconstruct_batch(test_noisy, N_TEST, 128, threads);
        const double ep_eval_s = sec_since(te0);
        total_eval_s += ep_eval_s;

        double tmse = 0.0;
        for (size_t i = 0; i < recon.size(); ++i) {
            const double d = static_cast<double>(recon[i]) - static_cast<double>(test_clean[i]);
            tmse += d * d;
        }
        tmse /= static_cast<double>(recon.size());
        const double tpsnr = 10.0 * std::log10(1.0 / tmse);
        history.push_back({ep, mse_sum / nb, tmse, tpsnr, ep_train_s, ep_eval_s});
        std::cout << "  Epoch " << std::setw(2) << ep << "/" << epochs
                  << " | train_mse=" << std::fixed << std::setprecision(5) << (mse_sum / nb)
                  << " | test_mse=" << tmse
                  << " | PSNR=" << std::setprecision(2) << tpsnr << " dB"
                  << " | train=" << std::setprecision(3) << ep_train_s << "s\n" << std::flush;
    }

    const auto ts0 = std::chrono::steady_clock::now();
    const auto stream_out = ae.denoise_1by1(test_noisy, N_STREAM);
    const double infer_1000_s = sec_since(ts0);
    const double infer_ips = static_cast<double>(N_STREAM) / infer_1000_s;

    const auto final_recon = ae.reconstruct_batch(test_noisy, N_TEST, 128, threads);
    double final_mse = 0.0;
    for (size_t i = 0; i < final_recon.size(); ++i) {
        const double d = static_cast<double>(final_recon[i]) - static_cast<double>(test_clean[i]);
        final_mse += d * d;
    }
    final_mse /= static_cast<double>(final_recon.size());
    const double final_psnr = 10.0 * std::log10(1.0 / final_mse);
    const double train_ips = static_cast<double>(N_TRAIN * epochs) / total_train_s;

    std::cout << "[C++17] Done | train=" << std::fixed << std::setprecision(3) << total_train_s
              << "s (" << std::setprecision(0) << train_ips << " img/s) | infer_1000(B=1)="
              << std::setprecision(3) << infer_1000_s << "s (" << std::setprecision(0) << infer_ips
              << " img/s) | test_mse=" << std::setprecision(5) << final_mse
              << " | PSNR=" << std::setprecision(2) << final_psnr << " dB\n" << std::flush;

    if (!json_out.empty()) {
        std::ofstream out(json_out);
        out << std::fixed << std::setprecision(8);
        out << "{\n";
        out << "  \"language\": \"C++17\",\n";
        out << "  \"runtime\": \"" << runtime_str << "\",\n";
        out << "  \"threads\": " << threads << ",\n";
        out << "  \"parameters\": " << ae.total_params() << ",\n";
        out << "  \"epochs\": " << epochs << ",\n";
        out << "  \"batch_size\": " << batch_size << ",\n";
        out << "  \"lr\": " << lr << ",\n";
        out << "  \"weight_decay\": " << wd << ",\n";
        out << "  \"seed\": " << seed << ",\n";
        out << "  \"load_time_s\": " << load_time_s << ",\n";
        out << "  \"init_time_s\": " << init_time_s << ",\n";
        out << "  \"total_train_time_s\": " << total_train_s << ",\n";
        out << "  \"total_eval_time_s\": " << total_eval_s << ",\n";
        out << "  \"train_img_per_sec\": " << train_ips << ",\n";
        out << "  \"infer_1000_s\": " << infer_1000_s << ",\n";
        out << "  \"infer_img_per_sec\": " << infer_ips << ",\n";
        out << "  \"final_train_mse\": " << history.back().train_mse << ",\n";
        out << "  \"final_test_mse\": " << final_mse << ",\n";
        out << "  \"final_test_psnr_db\": " << final_psnr << ",\n";
        out << "  \"sample_indices\": [19, 2, 1, 13, 6, 8, 4, 9, 18, 0],\n";
        out << "  \"sample_recon\": [\n";
        out << std::setprecision(4);
        for (int s = 0; s < 10; ++s) {
            const float* img = final_recon.data() + static_cast<size_t>(SAMPLE_INDICES[s]) * OUT_DIM;
            out << "    [";
            for (int p = 0; p < OUT_DIM; ++p) out << img[p] << (p + 1 < OUT_DIM ? "," : "");
            out << "]" << (s + 1 < 10 ? "," : "") << "\n";
        }
        out << std::setprecision(8);
        out << "  ],\n  \"history\": [\n";
        for (size_t i = 0; i < history.size(); ++i) {
            const auto& h = history[i];
            out << "    {\"epoch\": " << h.epoch
                << ", \"train_mse\": " << h.train_mse
                << ", \"test_mse\": " << h.test_mse
                << ", \"test_psnr_db\": " << h.test_psnr
                << ", \"train_time_s\": " << h.train_s
                << ", \"eval_time_s\": " << h.eval_s << "}"
                << (i + 1 < history.size() ? "," : "") << "\n";
        }
        out << "  ]\n}\n";
    }
    return 0;
}
