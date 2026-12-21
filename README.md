# NN_test — Experimentos Básicos de Redes Neuronales

Repositorio personal de experimentos prácticos y benchmarks de redes neuronales implementadas **desde cero** (sin PyTorch ni TensorFlow), comparando rendimiento y equivalencia numérica en **Python**, **C++17**, **Rust** y **ASM x86-64 SSE**.

## Estructura del Repositorio

```text
NN_test/
└── experiments/
    ├── 01_mnist_benchmark/          # Fase 0: MLP denso en MNIST
    ├── 02_fashion_mnist_cnn/        # Fase 1: CNN (Conv2D + MaxPool) en Fashion-MNIST
    ├── 03_char_transformer/         # Fase 2: Mini-Transformer de caracteres (Don Quijote)
    ├── 04_timeseries_gru/           # Fase 3: Red Recurrente GRU + BPTT en Mackey-Glass
    └── 05_denoising_autoencoder/    # Fase 4 (próxima): Autoencoder Denoising (no supervisado)
```

## Plan de Fases y Experimentos

| # | Fase | Experimento | Arquitectura / Patrón | Lenguajes | Estado | Informe |
|---|---|---|---|---|---|---|
| 01 | Base | [MNIST MLP Benchmark](experiments/01_mnist_benchmark/README.md) | MLP (`784→128→64→10`), GEMM denso | Python, C++17, Rust, ASM x86-64 SSE | Completado | [Ver informe](experiments/01_mnist_benchmark/REPORT.md) |
| 02 | Fase 1 | [Fashion-MNIST CNN](experiments/02_fashion_mnist_cnn/README.md) | CNN (`Conv 5×5 → Pool → Conv 3×3 → Pool → FC`), `im2col`/`col2im` + `MaxPool2D` | Python, C++17, Rust, ASM x86-64 SSE | Completado | [Ver informe](experiments/02_fashion_mnist_cnn/REPORT.md) |
| 03 | Fase 2 | [Mini-Transformer de caracteres](experiments/03_char_transformer/README.md) | `Embedding → 2×(LayerNorm + Multi-Head Attention + GELU MLP)`, generación autoregresiva | Python, C++17, Rust, ASM x86-64 SSE | Completado | [Ver informe](experiments/03_char_transformer/REPORT.md) |
| 04 | Fase 3 | [GRU en Series Temporales](experiments/04_timeseries_gru/README.md) | `GRU(64) → Dense(1)` con BPTT secuencial paso a paso (Mackey-Glass caótico) | Python, C++17, Rust, ASM x86-64 SSE | Completado | [Ver informe](experiments/04_timeseries_gru/REPORT.md) |
| 05 | Fase 4 | Autoencoder Denoising | `784→128→32→128→784` (MSE), reconstrucción visual sin supervisión | Python, C++17, Rust, ASM x86-64 SSE | Planificado | — |
