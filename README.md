# NN_test — Experimentos Básicos de Redes Neuronales

Repositorio personal de experimentos prácticos y benchmarks de redes neuronales implementadas **desde cero** (sin PyTorch ni TensorFlow), comparando rendimiento y equivalencia numérica en **Python (NumPy)**, **C++17**, **Rust** (`#![forbid(unsafe_code)]`, 0 crates) y **ASM x86-64 SSE (GNU Assembler)** en modos de 1 y 2 hilos sobre **Intel Core 2 Duo T6670 @ 2.20 GHz (SSE4.1)**.

## Estructura del Repositorio

```text
NN_test/
└── experiments/
    ├── 01_mnist_benchmark/          # Fase 0: MLP denso en MNIST
    ├── 02_fashion_mnist_cnn/        # Fase 1: CNN (Conv2D + MaxPool) en Fashion-MNIST
    ├── 03_char_transformer/         # Fase 2: Mini-Transformer de caracteres (Don Quijote)
    ├── 04_timeseries_gru/           # Fase 3: Red Recurrente GRU + BPTT en Mackey-Glass
    └── 05_denoising_autoencoder/    # Fase 4: Autoencoder Denoising en Fashion-MNIST (no supervisado)
```

## Plan de Fases y Resultados Completados

| # | Fase | Experimento | Arquitectura / Patrón | Ganador Entrenamiento | Ganador Inferencia (`B=1`) | Métrica Clave | Estado | Informe |
|---|---|---|---|---|---|---|---|---|
| 01 | Base | [MNIST MLP Benchmark](experiments/01_mnist_benchmark/README.md) | MLP (`784→128→64→10`), GEMM denso | **ASM SSE 2T** (`55.4 s`) | — | 97.33% acc | Completado | [Ver informe](experiments/01_mnist_benchmark/REPORT.md) |
| 02 | Fase 1 | [Fashion-MNIST CNN](experiments/02_fashion_mnist_cnn/README.md) | CNN (`Conv 5×5 → Pool → Conv 3×3 → Pool → FC`), `im2col`/`col2im` | **ASM SSE 2T** (`146.3 s`, 2.68×) | — | 89.03% acc | Completado | [Ver informe](experiments/02_fashion_mnist_cnn/REPORT.md) |
| 03 | Fase 2 | [Mini-Transformer de caracteres](experiments/03_char_transformer/README.md) | `Embedding → 2×(LN + MHA + GELU MLP)`, generación autoregresiva | **ASM SSE 2T** (`158.9 s`, 2.74×) | **Rust 1T** (`513 tok/s`, 21.4×) | Val loss `1.83` | Completado | [Ver informe](experiments/03_char_transformer/REPORT.md) |
| 04 | Fase 3 | [GRU en Series Temporales](experiments/04_timeseries_gru/README.md) | `GRU(64) → Dense(1)` con BPTT secuencial (Mackey-Glass caótico) | **Python 1T** (`63.4 s`) / **ASM 2T** (`11.9 s/ép.`) | **ASM SSE** (`45,601 pasos/s`, 4.35×) | RMSE `0.0315` ($R^2=0.9990$) | Completado | [Ver informe](experiments/04_timeseries_gru/REPORT.md) |
| 05 | Fase 4 | [Autoencoder Denoising](experiments/05_denoising_autoencoder/README.md) | `784→128→32→128→784` (MSE), reconstrucción visual sin supervisión | **ASM SSE 2T** (`94.0 s`, 1.16×) | **ASM SSE** (`4,778 img/s`, 3.16×) | PSNR `17.17 dB` (+5.52 dB) | Completado | [Ver informe](experiments/05_denoising_autoencoder/REPORT.md) |
