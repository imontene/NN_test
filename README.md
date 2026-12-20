# NN_test — Experimentos Básicos de Redes Neuronales

Repositorio personal de experimentos prácticos y benchmarks de redes neuronales implementadas desde cero.

## Estructura del Repositorio

```text
NN_test/
└── experiments/
    └── 01_mnist_benchmark/    # MLP para reconocimiento de dígitos MNIST en Python, C++, Rust y ASM x86-64 SSE
```

## Índice de Experimentos

| # | Experimento | Descripción | Lenguajes | Informe |
|---|---|---|---|---|
| 01 | [MNIST MLP Benchmark](experiments/01_mnist_benchmark/README.md) | Diseño de una red neuronal MLP (`784 → 128 → 64 → 10`) entrenada desde cero en MNIST, comparando tiempos de entrenamiento e inferencia. | Python (NumPy + Puro), C++17, Rust, ASM x86-64 SSE | [Ver informe completo](experiments/01_mnist_benchmark/REPORT.md) |
