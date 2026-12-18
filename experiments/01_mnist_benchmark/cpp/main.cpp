// MNIST Multi-Layer Perceptron (784 -> 128 -> 64 -> 10) in C++17.
// Zero external dependencies (optional OpenMP when compiled with -fopenmp).
// Exact same architecture, PRNG, initialization, shuffle, and SGD+Momentum math
// as the Python and Rust implementations.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

constexpr int INPUT_DIM = 784;
constexpr int HIDDEN1_DIM = 128;
constexpr int HIDDEN2_DIM = 64;
constexpr int OUTPUT_DIM = 10;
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
            const double u1 = next_f64_open01();
            const double u2 = next_f64_open01();
            const double r = std::sqrt(-2.0 * std::log(u1)) * std_dev;
            const double theta = two_pi * u2;
            out[i] = static_cast<float>(r * std::cos(theta));
            if (i + 1 < n) {
                out[i + 1] = static_cast<float>(r * std::sin(theta));
            }
        }
    }

    void shuffle_indices(std::vector<int>& indices) {
        std::iota(indices.begin(), indices.end(), 0);
        for (size_t i = indices.size() - 1; i > 0; --i) {
            const size_t j = static_cast<size_t>(next_u64() % (i + 1));
            std::swap(indices[i], indices[j]);
        }
    }
};

uint32_t read_be_u32(std::ifstream& in) {
    uint8_t buf[4];
    in.read(reinterpret_cast<char*>(buf), 4);
    if (!in) throw std::runtime_error("Unexpected EOF while reading IDX header");
    return (static_cast<uint32_t>(buf[0]) << 24) |
           (static_cast<uint32_t>(buf[1]) << 16) |
           (static_cast<uint32_t>(buf[2]) << 8) |
           static_cast<uint32_t>(buf[3]);
}

struct Dataset {
    int count = 0;
    std::vector<float> images; // count * 784
    std::vector<uint8_t> labels;
};

Dataset load_mnist_split(const std::string& img_path, const std::string& lbl_path) {
    Dataset ds;
    {
        std::ifstream f(img_path, std::ios::binary);
        if (!f) throw std::runtime_error("Cannot open image file: " + img_path);
        const uint32_t magic = read_be_u32(f);
        if (magic != 2051) throw std::runtime_error("Invalid image magic in " + img_path);
        const uint32_t count = read_be_u32(f);
        const uint32_t rows = read_be_u32(f);
        const uint32_t cols = read_be_u32(f);
        const size_t total = static_cast<size_t>(count) * rows * cols;
        std::vector<uint8_t> raw(total);
        f.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(total));
        if (!f) throw std::runtime_error("Truncated image file: " + img_path);
        ds.count = static_cast<int>(count);
        ds.images.resize(total);
        const float scale = 1.0f / 255.0f;
        for (size_t i = 0; i < total; ++i) {
            ds.images[i] = static_cast<float>(raw[i]) * scale;
        }
    }
    {
        std::ifstream f(lbl_path, std::ios::binary);
        if (!f) throw std::runtime_error("Cannot open label file: " + lbl_path);
        const uint32_t magic = read_be_u32(f);
        if (magic != 2049) throw std::runtime_error("Invalid label magic in " + lbl_path);
        const uint32_t count = read_be_u32(f);
        ds.labels.resize(count);
        f.read(reinterpret_cast<char*>(ds.labels.data()), static_cast<std::streamsize>(count));
        if (!f) throw std::runtime_error("Truncated label file: " + lbl_path);
    }
    return ds;
}

// Cache-friendly, SIMD auto-vectorizable dense kernels:

static inline void axpy_row(float* __restrict dst, const float* __restrict src, float alpha, int n) {
#ifdef _OPENMP
#pragma omp simd
#endif
    for (int j = 0; j < n; ++j) {
        dst[j] += alpha * src[j];
    }
}

static inline float dot_row(const float* __restrict a, const float* __restrict b, int k) {
    float acc = 0.0f;
    for (int p = 0; p < k; ++p) {
        acc += a[p] * b[p];
    }
    return acc;
}

// C(M, N) = A(M, K) * B(K, N) + bias(N)
void matmul_add_bias(
    const float* __restrict A,
    const float* __restrict B,
    const float* __restrict bias,
    float* __restrict C,
    int M, int K, int N,
    int threads
) {
    auto run_row = [&](int i) {
        float* __restrict c_row = C + static_cast<size_t>(i) * N;
        std::memcpy(c_row, bias, static_cast<size_t>(N) * sizeof(float));
        const float* __restrict a_row = A + static_cast<size_t>(i) * K;
        for (int k = 0; k < K; ++k) {
            axpy_row(c_row, B + static_cast<size_t>(k) * N, a_row[k], N);
        }
    };

#ifdef _OPENMP
    if (threads > 1 && M * K * N >= 65536) {
#pragma omp parallel for schedule(static)
        for (int i = 0; i < M; ++i) {
            run_row(i);
        }
        return;
    }
#else
    (void)threads;
#endif
    for (int i = 0; i < M; ++i) {
        run_row(i);
    }
}

// C(M, N) = A(K, M)^T * B(K, N)
// Outer loop over M keeps c_row (N floats) hot in L1 cache and is race-free across threads.
void matmul_at_b(
    const float* __restrict A,
    const float* __restrict B,
    float* __restrict C,
    int M, int K, int N,
    int threads
) {
    auto run_row = [&](int i) {
        float* __restrict c_row = C + static_cast<size_t>(i) * N;
        std::memset(c_row, 0, static_cast<size_t>(N) * sizeof(float));
        for (int k = 0; k < K; ++k) {
            axpy_row(c_row, B + static_cast<size_t>(k) * N, A[static_cast<size_t>(k) * M + i], N);
        }
    };

#ifdef _OPENMP
    if (threads > 1 && M * K * N >= 65536) {
#pragma omp parallel for schedule(static)
        for (int i = 0; i < M; ++i) {
            run_row(i);
        }
        return;
    }
#else
    (void)threads;
#endif
    for (int i = 0; i < M; ++i) {
        run_row(i);
    }
}

// C(M, N) = A(M, K) * B(N, K)^T
void matmul_a_bt(
    const float* __restrict A,
    const float* __restrict B,
    float* __restrict C,
    int M, int K, int N,
    int threads
) {
    auto run_row = [&](int i) {
        const float* __restrict a_row = A + static_cast<size_t>(i) * K;
        float* __restrict c_row = C + static_cast<size_t>(i) * N;
        for (int j = 0; j < N; ++j) {
            c_row[j] = dot_row(a_row, B + static_cast<size_t>(j) * K, K);
        }
    };

#ifdef _OPENMP
    if (threads > 1 && M * K * N >= 65536) {
#pragma omp parallel for schedule(static)
        for (int i = 0; i < M; ++i) {
            run_row(i);
        }
        return;
    }
#else
    (void)threads;
#endif
    for (int i = 0; i < M; ++i) {
        run_row(i);
    }
}

void sgd_momentum_update(
    std::vector<float>& param,
    std::vector<float>& vel,
    const std::vector<float>& grad,
    float lr,
    float momentum
) {
    const size_t n = param.size();
    float* __restrict p = param.data();
    float* __restrict v = vel.data();
    const float* __restrict g = grad.data();
    for (size_t i = 0; i < n; ++i) {
        const float vi = momentum * v[i] + g[i];
        v[i] = vi;
        p[i] -= lr * vi;
    }
}

struct MnistMLP {
    std::vector<float> W1, b1, W2, b2, W3, b3;
    std::vector<float> vW1, vb1, vW2, vb2, vW3, vb3;

    // Reusable scratch buffers
    std::vector<float> Xb, Z1, A1, Z2, A2, Z3, P;
    std::vector<float> dZ3, dA2, dZ2, dA1, dZ1;
    std::vector<float> dW1, db1, dW2, db2, dW3, db3;

    MnistMLP(SplitMix64& rng, int max_batch)
        : W1(INPUT_DIM * HIDDEN1_DIM),
          b1(HIDDEN1_DIM, 0.0f),
          W2(HIDDEN1_DIM * HIDDEN2_DIM),
          b2(HIDDEN2_DIM, 0.0f),
          W3(HIDDEN2_DIM * OUTPUT_DIM),
          b3(OUTPUT_DIM, 0.0f),
          vW1(W1.size(), 0.0f),
          vb1(b1.size(), 0.0f),
          vW2(W2.size(), 0.0f),
          vb2(b2.size(), 0.0f),
          vW3(W3.size(), 0.0f),
          vb3(b3.size(), 0.0f),
          Xb(static_cast<size_t>(max_batch) * INPUT_DIM),
          Z1(static_cast<size_t>(max_batch) * HIDDEN1_DIM),
          A1(static_cast<size_t>(max_batch) * HIDDEN1_DIM),
          Z2(static_cast<size_t>(max_batch) * HIDDEN2_DIM),
          A2(static_cast<size_t>(max_batch) * HIDDEN2_DIM),
          Z3(static_cast<size_t>(max_batch) * OUTPUT_DIM),
          P(static_cast<size_t>(max_batch) * OUTPUT_DIM),
          dZ3(static_cast<size_t>(max_batch) * OUTPUT_DIM),
          dA2(static_cast<size_t>(max_batch) * HIDDEN2_DIM),
          dZ2(static_cast<size_t>(max_batch) * HIDDEN2_DIM),
          dA1(static_cast<size_t>(max_batch) * HIDDEN1_DIM),
          dZ1(static_cast<size_t>(max_batch) * HIDDEN1_DIM),
          dW1(W1.size()),
          db1(b1.size()),
          dW2(W2.size()),
          db2(b2.size()),
          dW3(W3.size()),
          db3(b3.size()) {
        rng.fill_normal_f32(W1, std::sqrt(2.0 / INPUT_DIM));
        rng.fill_normal_f32(W2, std::sqrt(2.0 / HIDDEN1_DIM));
        rng.fill_normal_f32(W3, std::sqrt(1.0 / HIDDEN2_DIM));
    }

    double train_batch(
        const Dataset& train,
        const int* batch_indices,
        int b,
        float lr,
        float momentum,
        int threads
    ) {
        // Gather mini-batch into contiguous buffer
        for (int i = 0; i < b; ++i) {
            const float* src = train.images.data() + static_cast<size_t>(batch_indices[i]) * INPUT_DIM;
            float* dst = Xb.data() + static_cast<size_t>(i) * INPUT_DIM;
            std::memcpy(dst, src, INPUT_DIM * sizeof(float));
        }

        // Forward Layer 1
        matmul_add_bias(Xb.data(), W1.data(), b1.data(), Z1.data(), b, INPUT_DIM, HIDDEN1_DIM, threads);
        const size_t n1 = static_cast<size_t>(b) * HIDDEN1_DIM;
        for (size_t i = 0; i < n1; ++i) {
            A1[i] = Z1[i] > 0.0f ? Z1[i] : 0.0f;
        }

        // Forward Layer 2
        matmul_add_bias(A1.data(), W2.data(), b2.data(), Z2.data(), b, HIDDEN1_DIM, HIDDEN2_DIM, threads);
        const size_t n2 = static_cast<size_t>(b) * HIDDEN2_DIM;
        for (size_t i = 0; i < n2; ++i) {
            A2[i] = Z2[i] > 0.0f ? Z2[i] : 0.0f;
        }

        // Forward Layer 3 + Softmax + Cross-Entropy Loss
        matmul_add_bias(A2.data(), W3.data(), b3.data(), Z3.data(), b, HIDDEN2_DIM, OUTPUT_DIM, threads);
        double loss_sum = 0.0;
        const float inv_b = 1.0f / static_cast<float>(b);

        for (int i = 0; i < b; ++i) {
            const float* z_row = Z3.data() + static_cast<size_t>(i) * OUTPUT_DIM;
            float* p_row = P.data() + static_cast<size_t>(i) * OUTPUT_DIM;
            float* dz_row = dZ3.data() + static_cast<size_t>(i) * OUTPUT_DIM;

            float max_z = z_row[0];
            for (int j = 1; j < OUTPUT_DIM; ++j) {
                if (z_row[j] > max_z) max_z = z_row[j];
            }
            float sum_exp = 0.0f;
            for (int j = 0; j < OUTPUT_DIM; ++j) {
                p_row[j] = std::exp(z_row[j] - max_z);
                sum_exp += p_row[j];
            }
            const float inv_sum = 1.0f / sum_exp;
            for (int j = 0; j < OUTPUT_DIM; ++j) {
                p_row[j] *= inv_sum;
            }

            const uint8_t y = train.labels[static_cast<size_t>(batch_indices[i])];
            const float py = std::max(p_row[y], 1e-12f);
            loss_sum += -static_cast<double>(std::log(py));

            for (int j = 0; j < OUTPUT_DIM; ++j) {
                dz_row[j] = p_row[j];
            }
            dz_row[y] -= 1.0f;
            for (int j = 0; j < OUTPUT_DIM; ++j) {
                dz_row[j] *= inv_b;
            }
        }

        // Backward Layer 3
        matmul_at_b(A2.data(), dZ3.data(), dW3.data(), HIDDEN2_DIM, b, OUTPUT_DIM, threads);
        std::fill(db3.begin(), db3.end(), 0.0f);
        for (int i = 0; i < b; ++i) {
            const float* dz_row = dZ3.data() + static_cast<size_t>(i) * OUTPUT_DIM;
            for (int j = 0; j < OUTPUT_DIM; ++j) db3[j] += dz_row[j];
        }

        matmul_a_bt(dZ3.data(), W3.data(), dA2.data(), b, OUTPUT_DIM, HIDDEN2_DIM, threads);
        for (size_t i = 0; i < n2; ++i) {
            dZ2[i] = Z2[i] > 0.0f ? dA2[i] : 0.0f;
        }

        // Backward Layer 2
        matmul_at_b(A1.data(), dZ2.data(), dW2.data(), HIDDEN1_DIM, b, HIDDEN2_DIM, threads);
        std::fill(db2.begin(), db2.end(), 0.0f);
        for (int i = 0; i < b; ++i) {
            const float* dz_row = dZ2.data() + static_cast<size_t>(i) * HIDDEN2_DIM;
            for (int j = 0; j < HIDDEN2_DIM; ++j) db2[j] += dz_row[j];
        }

        matmul_a_bt(dZ2.data(), W2.data(), dA1.data(), b, HIDDEN2_DIM, HIDDEN1_DIM, threads);
        for (size_t i = 0; i < n1; ++i) {
            dZ1[i] = Z1[i] > 0.0f ? dA1[i] : 0.0f;
        }

        // Backward Layer 1
        matmul_at_b(Xb.data(), dZ1.data(), dW1.data(), INPUT_DIM, b, HIDDEN1_DIM, threads);
        std::fill(db1.begin(), db1.end(), 0.0f);
        for (int i = 0; i < b; ++i) {
            const float* dz_row = dZ1.data() + static_cast<size_t>(i) * HIDDEN1_DIM;
            for (int j = 0; j < HIDDEN1_DIM; ++j) db1[j] += dz_row[j];
        }

        // SGD with momentum
        sgd_momentum_update(W3, vW3, dW3, lr, momentum);
        sgd_momentum_update(b3, vb3, db3, lr, momentum);
        sgd_momentum_update(W2, vW2, dW2, lr, momentum);
        sgd_momentum_update(b2, vb2, db2, lr, momentum);
        sgd_momentum_update(W1, vW1, dW1, lr, momentum);
        sgd_momentum_update(b1, vb1, db1, lr, momentum);

        return loss_sum;
    }

    std::pair<double, double> evaluate(const Dataset& ds, int eval_batch, int threads) {
        double loss_sum = 0.0;
        int correct = 0;

        std::vector<float> z1(static_cast<size_t>(eval_batch) * HIDDEN1_DIM);
        std::vector<float> a1(static_cast<size_t>(eval_batch) * HIDDEN1_DIM);
        std::vector<float> z2(static_cast<size_t>(eval_batch) * HIDDEN2_DIM);
        std::vector<float> a2(static_cast<size_t>(eval_batch) * HIDDEN2_DIM);
        std::vector<float> z3(static_cast<size_t>(eval_batch) * OUTPUT_DIM);

        for (int start = 0; start < ds.count; start += eval_batch) {
            const int b = std::min(eval_batch, ds.count - start);
            const float* x_ptr = ds.images.data() + static_cast<size_t>(start) * INPUT_DIM;

            matmul_add_bias(x_ptr, W1.data(), b1.data(), z1.data(), b, INPUT_DIM, HIDDEN1_DIM, threads);
            const size_t n1 = static_cast<size_t>(b) * HIDDEN1_DIM;
            for (size_t i = 0; i < n1; ++i) a1[i] = z1[i] > 0.0f ? z1[i] : 0.0f;

            matmul_add_bias(a1.data(), W2.data(), b2.data(), z2.data(), b, HIDDEN1_DIM, HIDDEN2_DIM, threads);
            const size_t n2 = static_cast<size_t>(b) * HIDDEN2_DIM;
            for (size_t i = 0; i < n2; ++i) a2[i] = z2[i] > 0.0f ? z2[i] : 0.0f;

            matmul_add_bias(a2.data(), W3.data(), b3.data(), z3.data(), b, HIDDEN2_DIM, OUTPUT_DIM, threads);

            for (int i = 0; i < b; ++i) {
                const float* zr = z3.data() + static_cast<size_t>(i) * OUTPUT_DIM;
                float max_z = zr[0];
                int pred = 0;
                for (int j = 1; j < OUTPUT_DIM; ++j) {
                    if (zr[j] > max_z) {
                        max_z = zr[j];
                        pred = j;
                    }
                }
                float sum_exp = 0.0f;
                float probs[OUTPUT_DIM];
                for (int j = 0; j < OUTPUT_DIM; ++j) {
                    probs[j] = std::exp(zr[j] - max_z);
                    sum_exp += probs[j];
                }
                const uint8_t y = ds.labels[static_cast<size_t>(start + i)];
                if (pred == static_cast<int>(y)) ++correct;
                const float py = std::max(probs[y] / sum_exp, 1e-12f);
                loss_sum += -static_cast<double>(std::log(py));
            }
        }
        return {loss_sum / ds.count, static_cast<double>(correct) / ds.count};
    }
};

struct EpochRecord {
    int epoch;
    double train_loss;
    double test_loss;
    double test_acc;
    double train_s;
    double eval_s;
};

double seconds_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

} // namespace

int main(int argc, char** argv) {
    std::string data_dir;
    std::string json_out;
    int epochs = 10;
    int batch_size = 64;
    float lr = 0.05f;
    float momentum = 0.9f;
    uint64_t seed = 42;
    int threads = 1;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto need_val = [&](const std::string& name) -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("Missing value for " + name);
            return argv[++i];
        };
        if (arg == "--data-dir") data_dir = need_val(arg);
        else if (arg == "--epochs") epochs = std::stoi(need_val(arg));
        else if (arg == "--batch-size") batch_size = std::stoi(need_val(arg));
        else if (arg == "--lr") lr = std::stof(need_val(arg));
        else if (arg == "--momentum") momentum = std::stof(need_val(arg));
        else if (arg == "--seed") seed = std::stoull(need_val(arg));
        else if (arg == "--threads") threads = std::stoi(need_val(arg));
        else if (arg == "--json-out") json_out = need_val(arg);
        else {
            std::cerr << "Unknown argument: " << arg << "\n";
            return 1;
        }
    }

    if (data_dir.empty()) {
        std::cerr << "Usage: mnist_mlp --data-dir <path> [--epochs 10] [--batch-size 64] [--threads 1] [--json-out file.json]\n";
        return 1;
    }

#ifdef _OPENMP
    omp_set_num_threads(std::max(1, threads));
    const std::string runtime_str = "GCC C++17 (OpenMP enabled)";
#else
    threads = 1;
    const std::string runtime_str = "GCC C++17 (single-thread)";
#endif

    const auto t_load0 = std::chrono::steady_clock::now();
    const Dataset train = load_mnist_split(
        data_dir + "/train-images-idx3-ubyte",
        data_dir + "/train-labels-idx1-ubyte"
    );
    const Dataset test = load_mnist_split(
        data_dir + "/t10k-images-idx3-ubyte",
        data_dir + "/t10k-labels-idx1-ubyte"
    );
    const double load_time_s = seconds_since(t_load0);

    SplitMix64 rng(seed);
    const auto t_init0 = std::chrono::steady_clock::now();
    MnistMLP mlp(rng, batch_size);
    const double init_time_s = seconds_since(t_init0);

    std::cout << "[C++17] " << runtime_str << " | threads=" << threads
              << " | epochs=" << epochs << " | batch_size=" << batch_size
              << " | lr=" << lr << " | momentum=" << momentum << "\n";

    std::vector<int> indices(static_cast<size_t>(train.count));
    std::vector<EpochRecord> history;
    history.reserve(static_cast<size_t>(epochs));

    double total_train_s = 0.0;
    double total_eval_s = 0.0;

    for (int ep = 1; ep <= epochs; ++ep) {
        const auto t_ep0 = std::chrono::steady_clock::now();
        rng.shuffle_indices(indices);
        double loss_sum = 0.0;
        for (int start = 0; start < train.count; start += batch_size) {
            const int b = std::min(batch_size, train.count - start);
            loss_sum += mlp.train_batch(train, indices.data() + start, b, lr, momentum, threads);
        }
        const double ep_train_s = seconds_since(t_ep0);
        total_train_s += ep_train_s;

        const auto t_ev0 = std::chrono::steady_clock::now();
        const auto [test_loss, test_acc] = mlp.evaluate(test, 256, threads);
        const double ep_eval_s = seconds_since(t_ev0);
        total_eval_s += ep_eval_s;

        const double train_loss = loss_sum / train.count;
        history.push_back({ep, train_loss, test_loss, test_acc, ep_train_s, ep_eval_s});

        std::cout << "  Epoch " << std::setw(2) << ep << "/" << epochs
                  << " | train_loss=" << std::fixed << std::setprecision(4) << train_loss
                  << " | test_loss=" << test_loss
                  << " | test_acc=" << std::setprecision(2) << (test_acc * 100.0) << "%"
                  << " | train=" << std::setprecision(3) << ep_train_s << "s"
                  << " | eval=" << ep_eval_s << "s\n";
    }

    // Dedicated inference benchmark (average of 5 passes over 10k test images)
    const auto t_inf0 = std::chrono::steady_clock::now();
    double final_test_loss = 0.0;
    double final_test_acc = 0.0;
    for (int pass = 0; pass < 5; ++pass) {
        auto [l, a] = mlp.evaluate(test, 256, threads);
        final_test_loss = l;
        final_test_acc = a;
    }
    const double inference_10k_s = seconds_since(t_inf0) / 5.0;
    const double train_ips = (static_cast<double>(train.count) * epochs) / total_train_s;
    const double infer_ips = static_cast<double>(test.count) / inference_10k_s;

    std::cout << "[C++17] Done | total_train=" << std::fixed << std::setprecision(3) << total_train_s << "s"
              << " (" << std::setprecision(0) << train_ips << " img/s)"
              << " | infer_10k=" << std::setprecision(1) << (inference_10k_s * 1000.0) << "ms"
              << " | final_acc=" << std::setprecision(2) << (final_test_acc * 100.0) << "%\n";

    if (!json_out.empty()) {
        std::ofstream out(json_out);
        if (!out) throw std::runtime_error("Cannot write JSON output: " + json_out);
        out << std::fixed << std::setprecision(8);
        out << "{\n";
        out << "  \"language\": \"C++17\",\n";
        out << "  \"runtime\": \"" << runtime_str << "\",\n";
        out << "  \"threads\": " << threads << ",\n";
        out << "  \"epochs\": " << epochs << ",\n";
        out << "  \"batch_size\": " << batch_size << ",\n";
        out << "  \"lr\": " << lr << ",\n";
        out << "  \"momentum\": " << momentum << ",\n";
        out << "  \"seed\": " << seed << ",\n";
        out << "  \"load_time_s\": " << load_time_s << ",\n";
        out << "  \"init_time_s\": " << init_time_s << ",\n";
        out << "  \"total_train_time_s\": " << total_train_s << ",\n";
        out << "  \"total_eval_time_s\": " << total_eval_s << ",\n";
        out << "  \"avg_epoch_train_s\": " << (total_train_s / epochs) << ",\n";
        out << "  \"train_samples_per_sec\": " << train_ips << ",\n";
        out << "  \"inference_10k_s\": " << inference_10k_s << ",\n";
        out << "  \"inference_samples_per_sec\": " << infer_ips << ",\n";
        out << "  \"final_train_loss\": " << history.back().train_loss << ",\n";
        out << "  \"final_test_loss\": " << final_test_loss << ",\n";
        out << "  \"final_test_accuracy\": " << final_test_acc << ",\n";
        out << "  \"history\": [\n";
        for (size_t i = 0; i < history.size(); ++i) {
            const auto& h = history[i];
            out << "    {\"epoch\": " << h.epoch
                << ", \"train_loss\": " << h.train_loss
                << ", \"test_loss\": " << h.test_loss
                << ", \"test_accuracy\": " << h.test_acc
                << ", \"train_time_s\": " << h.train_s
                << ", \"eval_time_s\": " << h.eval_s << "}"
                << (i + 1 < history.size() ? "," : "") << "\n";
        }
        out << "  ]\n";
        out << "}\n";
    }

    return 0;
}
