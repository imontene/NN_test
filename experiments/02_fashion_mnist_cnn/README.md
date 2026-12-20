# Experimento 02 (Fase 1): Red Convolucional (CNN) en Fashion-MNIST

Implementación **desde cero** de una Red Neuronal Convolucional (**CNN**) para clasificar las 10 categorías de prendas de **Fashion-MNIST** (`60,000` imágenes de entrenamiento y `10,000` de prueba), replicada de forma matemáticamente equivalente en **Python (NumPy)**, **C++17**, **Rust** y **ASM x86-64 SSE (GNU Assembler)**.

> Consulta el análisis completo y las gráficas de resultados en [**REPORT.md**](REPORT.md).

## Arquitectura de la CNN (Layout NHWC, convoluciones válidas sin padding)

```text
Entrada (28×28×1)
  ──► Conv1 (1→8, 5×5, valid) ──► ReLU ──► MaxPool(2×2)  [12×12×8]
  ──► Conv2 (8→16, 3×3, valid) ──► ReLU ──► MaxPool(2×2) [5×5×16 = 400]
  ──► FC1 (400→64) ──► ReLU ──► FC2 (64→10) ──► Softmax
```

- **Parámetros entrenables**: `27,690` (`208 + 1,168 + 25,664 + 650`).
- **Optimizador**: Mini-batch SGD con Momentum (`batch_size = 64`, `lr = 0.02`, `momentum = 0.9`, `epochs = 3`, `seed = 42`).
- **Kernels en ASM x86-64 SSE (`asm/kernels_sse.S`)**: micro-kernels `4×8` SSE para `im2col + GEMM` y `FC`, `ReLU` y `SGD+Momentum` vectorizados, más dos nuevos kernels específicos para CNN: `maxpool2x2_forward_c4_asm` (SSE2 *branchless* con empaquetado de índices `uint8`) y `col2im_3x3_c8_accum_asm` (acumulación vectorial de 6 registros `xmm` por fila de filtro).

## Cómo Ejecutar

```bash
# 1. Descargar Fashion-MNIST
python experiments/02_fashion_mnist_cnn/scripts/download_fashion_mnist.py

# 2. Compilar, probar kernels ASM y ejecutar el benchmark completo (1 y 2 hilos)
python experiments/02_fashion_mnist_cnn/scripts/run_benchmark.py
```
