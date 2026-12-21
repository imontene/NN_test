# Experimento 05 (Fase 4): Autoencoder Denoising en Fashion-MNIST (Aprendizaje No Supervisado)

Implementación desde cero (sin PyTorch/TensorFlow) de un **Autoencoder Denoising** simétrico (`784 → 128 → 32 → 128 → 784`, **209,968 parámetros**, compresión **24.5×** en el espacio latente) entrenado con **MSE** y **AdamW** para eliminar ruido gaussiano intenso ($\sigma = 0.35$) de imágenes de **Fashion-MNIST**, comparando **Python (NumPy)**, **C++17**, **Rust** y **ASM x86-64 SSE (GNU Assembler)** en modos de 1 y 2 hilos.

## Arquitectura y Especificación

- **Dataset**: `20,000` imágenes de entrenamiento + `5,000` de prueba de Fashion-MNIST (`28×28 = 784` píxeles en `[0, 1]`), corrompidas con ruido gaussiano determinista $\sigma = 0.35$ recortado a `[0, 1]`.
- **Línea base (entrada con ruido sin procesar)**: `MSE = 0.06842`, `PSNR = 11.65 dB`.
- **Modelo**: `784 → 128 (ReLU) → 32 (ReLU, cuello de botella) → 128 (ReLU) → 784 (Sigmoid)`.
- **Entrenamiento**: `8 épocas` (`160,000` imágenes), `batch_size = 64`, `AdamW(lr = 2e-3, wd = 1e-4)`, semilla determinista `SplitMix64(42)`.
- **Inferencia en tiempo real**: reconstrucción 1 a 1 (`batch = 1`) sobre `1,000` imágenes ruidosas de test.
- **Validación visual**: galería SVG (`results/reconstructions.svg`) comparando **Original limpia vs Entrada ruidosa vs Reconstruida** en las 10 categorías de Fashion-MNIST.

## Estructura

- `scripts/prepare_dataset.py` — Generación determinista de pares `(limpia, ruidosa)` a partir de Fashion-MNIST.
- `scripts/run_benchmark.py` — Compilación, pruebas unitarias ASM, benchmark 1T/2T y generación de 4 SVGs (incluyendo galería visual `reconstructions.svg`).
- `python/dae.py` — Implementación en Python + NumPy.
- `cpp/` — Implementación en C++17 + OpenMP (sin librerías externas).
- `rust/` — Implementación en Rust seguro (`#![forbid(unsafe_code)]`, 0 crates, `std::thread::scope` con umbral de grano grueso).
- `asm/` — Kernels SSE2 en GNU Assembler (`kernels_sse.S`: GEMM 4×8 + `relu_forward_asm` + `relu_backward_asm` + `mse_sigmoid_grad_asm` + `bias_grad_sum_asm` + `adamw_step_asm`) + arnés C11 + pruebas unitarias (`test_kernels.c`).
- `results/` — Resultados consolidados (`benchmark_results.json`) y 4 gráficas SVG.
- `REPORT.md` — Informe técnico completo en español.

## Cómo ejecutar

```bash
python scripts/run_benchmark.py
```
