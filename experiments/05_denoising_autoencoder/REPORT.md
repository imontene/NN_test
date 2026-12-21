# Informe de Benchmark — Experimento 05 (Fase 4): Autoencoder Denoising en Fashion-MNIST

**Python (NumPy) vs C++17 vs Rust vs ASM x86-64 SSE (GNU Assembler)**  
*Modos de 1 hilo y 2 hilos — Aprendizaje no supervisado (`784→128→32→128→784`), reconstrucción visual e inferencia `batch = 1` desde cero*

---

## 1. Resumen Ejecutivo

En la Fase 4 —cierre del plan de 4 fases del repositorio— implementamos desde cero un **Autoencoder Denoising** simétrico (`784 → 128 → 32 → 128 → 784`, **209,968 parámetros**, compresión **24.5×** en el espacio latente) entrenado de forma **no supervisada** con pérdida **MSE** y optimizador **AdamW** para reconstruir prendas de **Fashion-MNIST** a partir de imágenes fuertemente corrompidas con ruido gaussiano ($\sigma = 0.35$).

**Resultados destacados**:

1. **ASM x86-64 SSE lidera todas las categorías del benchmark**:
   - **Entrenamiento 2 hilos (ganador absoluto)**: **`94.03 s`** (`1,702 img/s`), superando a **Python/NumPy 2T (`109.26 s`, 1.16×)**, **Rust 2T (`137.12 s`, 1.46×)** y **C++17 2T (`149.68 s`, 1.59×)**.
   - **Entrenamiento 1 hilo**: **`111.13 s`** (`1,440 img/s`), superando por estrecho margen a **Python/NumPy/OpenBLAS (`112.23 s`, 1.01×)** y claramente a **Rust (`140.75 s`, 1.27×)** y **C++17 (`146.16 s`, 1.32×)**.
   - **Inferencia denoising en tiempo real (`batch = 1`, 1,000 imágenes)**: **`4,778 img/s`** (`209 µs/imagen`), **3.16× más rápido que Python 2T** (`1,511 img/s`) y **2.25× más rápido que Python 1T** (`2,128 img/s`).
2. **Reconstrucción visual y salto de +5.52 dB en PSNR**: partiendo de una entrada con ruido severo (`MSE = 0.06842`, `PSNR = 11.65 dB`), el autoencoder reduce el error cuadrático medio en **3.57×** hasta **`MSE = 0.01917–0.01933`** (**`PSNR = 17.14–17.17 dB`**) en las 8 configuraciones, recuperando contornos y siluetas limpias en las 10 categorías de Fashion-MNIST.
3. **Equivalencia numérica verificada**: las 4 implementaciones convergen por trayectorias superpuestas (`PSNR = 15.68 → 16.31 → 16.63 → 16.84 → 16.98 → 17.06 → 17.11 → 17.17 dB`).

---

## 2. Reconstrucción Visual: Antes vs Después del Denoising

![Galería visual de reconstrucción del Autoencoder Denoising en Fashion-MNIST](results/reconstructions.svg)

A pesar de forzar toda la información de cada imagen de `784` píxeles a través de un cuello de botella de apenas **`32` neuronas** (tasa de compresión **24.5 : 1**), el decodificador elimina casi todo el ruido de alta frecuencia y reconstruye fielmente la estructura global de cada prenda (camisetas, pantalones, sandalias, bolsos y botines).

---

## 3. Especificación del Modelo y Kernels ASM x86-64 SSE

### 3.1 Dataset y Protocolo

- **Origen**: Fashion-MNIST (`20,000` imágenes de entrenamiento + `5,000` de prueba, `28×28 = 784` floats en `[0, 1]`).
- **Corrupción determinista**: $x_{\text{noisy}} = \text{clip}(x_{\text{clean}} + \mathcal{N}(0, 0.35^2), 0, 1)$.
- **Línea base sin procesar**: `MSE = 0.06842` | **`PSNR = 11.65 dB`**.
- **Entrenamiento**: `8 épocas` (`160,000` imágenes procesadas, `2,504` pasos AdamW), `batch_size = 64`, `lr = 2e-3`, `weight_decay = 1e-4`, `SplitMix64(42)`.

### 3.2 Arquitectura Simétrica (`209,968` parámetros)

| Capa | Transformación | Activación | Parámetros |
|---|---|---|---:|
| Encoder 1 | `784 → 128` (`W1`, `b1`) | ReLU | 100,480 |
| Encoder 2 (Cuello de botella) | `128 → 32` (`W2`, `b2`) | ReLU | 4,128 |
| Decoder 1 | `32 → 128` (`W3`, `b3`) | ReLU | 4,224 |
| Decoder 2 (Salida) | `128 → 784` (`W4`, `b4`) | Sigmoid | 101,136 |
| **Total** | **Compresión 24.5× (`784 → 32 → 784`)** | **MSE + AdamW** | **209,968** |

### 3.3 Cuatro Nuevos Kernels SSE2 en GNU Assembler

Sobre la base de los kernels GEMM 4×8 y AdamW de las fases anteriores, se añadieron 4 nuevos kernels SSE2 en [`asm/kernels_sse.S`](asm/kernels_sse.S) (ABI Windows x64, sintaxis Intel):

1. **`dae_relu_forward_asm`**: ReLU in-place vectorizado a 8 floats/iteración (`maxps`).
2. **`dae_relu_backward_asm`**: máscara ReLU con `cmpltps` registro-a-registro + `andps` sin riesgos de alineación.
3. **`mse_sigmoid_grad_asm`**: kernel fusionado de **1 pasada** que acumula el error cuadrático en **doble precisión** (`cvtps2pd` + `mulpd` + `addpd`) y escribe simultáneamente el gradiente exacto $\frac{2}{BN}(\hat{x}-x)\hat{x}(1-\hat{x})$ de la capa de salida.
4. **`bias_grad_sum_asm`**: reducción por filas SSE2 (`addps`) para el gradiente de los sesgos (especialmente `db4` de 784 elementos).

Todas las pruebas unitarias en [`asm/test_kernels.c`](asm/test_kernels.c) pasaron antes del benchmark:

```text
[PASS] relu_forward_asm (n=8192): max_diff=0.00e+00
[PASS] relu_backward_asm (n=8192): max_diff=0.00e+00
[PASS] relu_forward_asm (n=23): max_diff=0.00e+00
[PASS] relu_backward_asm (n=23): max_diff=0.00e+00
[PASS] mse_sigmoid_grad_asm sq_sum (n=50176): max_diff=2.11e-10
[PASS] mse_sigmoid_grad_asm dz (n=50176): max_diff=4.55e-13
[PASS] mse_sigmoid_grad_asm sq_sum (n=19): max_diff=0.00e+00
[PASS] mse_sigmoid_grad_asm dz (n=19): max_diff=9.31e-10
[PASS] bias_grad_sum_asm (M=64, N=784): max_diff=0.00e+00
[PASS] bias_grad_sum_asm (M=17, N=19): max_diff=0.00e+00
ALL DENOISING AUTOENCODER ASM SSE KERNEL TESTS PASSED!
```

---

## 4. Entorno de Hardware y Compilación

| Recurso | Especificación |
|---|---|
| **CPU** | Intel Core 2 Duo T6670 @ 2.20 GHz (2 núcleos / 2 hilos, **SSE4.1 máx.**, caché L2 compartida de 2 MB) |
| **RAM / SO** | 7.84 GB RAM · Windows 10 x64 (`10.0.19045`) |
| **Python / NumPy** | CPython `3.12.6` + NumPy `2.1.1` (OpenBLAS) |
| **C / C++ / GAS** | MSYS2 MinGW64 `gcc`/`g++ 16.2.0` (`-O3 -march=native -fopenmp`, `OMP_WAIT_POLICY=PASSIVE` en 2T) |
| **Rust** | `rustc 1.100.1` (`--release`, `RUSTFLAGS="-C target-cpu=native"`, `#![forbid(unsafe_code)]`, 0 crates) |

---

## 5. Resultados de Entrenamiento (8 épocas, 160,000 imágenes, $B = 64$)

![Comparativa de tiempos de entrenamiento del Autoencoder Denoising](results/training_time_comparison.svg)

| Implementación | Hilos | Tiempo total (s) | Rendimiento (img/s) | Escalado 2T vs 1T | Test MSE final | Test PSNR final | Ganancia PSNR |
|---|---:|---:|---:|---:|---:|---:|---:|
| **ASM x86-64 SSE (OpenMP)** | 2 | **94.03** | **1,702** | **1.18×** | 0.01919 | **17.17 dB** | **+5.52 dB** |
| **Python (NumPy / OpenBLAS)** | 2 | 109.26 | 1,464 | 1.03× | **0.01917** | **17.17 dB** | **+5.52 dB** |
| **ASM x86-64 SSE** | 1 | **111.13** | **1,440** | — | 0.01919 | **17.17 dB** | **+5.52 dB** |
| **Python (NumPy / OpenBLAS)** | 1 | 112.23 | 1,426 | — | **0.01917** | **17.17 dB** | **+5.52 dB** |
| **Rust (`std::thread`)** | 2 | 137.12 | 1,167 | 1.03× | 0.01922 | 17.16 dB | +5.51 dB |
| **Rust (`--release`)** | 1 | 140.75 | 1,137 | — | 0.01922 | 17.16 dB | +5.51 dB |
| **C++17 (`-O3`)** | 1 | 146.16 | 1,095 | — | 0.01933 | 17.14 dB | +5.49 dB |
| **C++17 (OpenMP)** | 2 | 149.68 | 1,069 | 0.98× | 0.01933 | 17.14 dB | +5.49 dB |

---

## 6. Resultados de Inferencia Denoising en Tiempo Real (`batch = 1`, 1,000 imágenes)

![Comparativa de velocidad de inferencia denoising batch=1](results/denoising_inference_comparison.svg)

| Implementación | Tiempo 1,000 imgs (s) | Velocidad (img/s) | Latencia media / imagen | Aceleración vs Python 2T |
|---|---:|---:|---:|---:|
| **ASM x86-64 SSE (1T)** | **0.209** | **4,778** | **209 µs** | **3.16×** |
| **ASM x86-64 SSE (2T run)** | **0.210** | **4,760** | **210 µs** | **3.15×** |
| **C++17 (1T)** | **0.223** | **4,475** | **223 µs** | **2.96×** |
| **Rust (2T run)** | 0.249 | 4,021 | 249 µs | 2.66× |
| **Rust (1T)** | 0.261 | 3,831 | 261 µs | 2.54× |
| **C++17 (2T run)** | 0.275 | 3,632 | 275 µs | 2.40× |
| **Python (NumPy, 1T)** | 0.470 | 2,128 | 470 µs | 1.41× |
| **Python (NumPy, 2T)** | 0.662 | 1,511 | 662 µs | 1.00× |

---

## 7. Equivalencia Matemática y Curvas de Aprendizaje

![Curvas de aprendizaje Test MSE y PSNR en los 4 lenguajes](results/learning_curves.svg)

| Época | Train MSE (todos) | Test MSE (ASM / Py / Rust / C++) | Test PSNR (dB) |
|---:|---:|---|---:|
| 0 (ruido) | — | `0.06842` | `11.65 dB` |
| 1 | `0.04184` | `0.02706 / 0.02706 / 0.02706 / 0.02703` | `15.68 dB` |
| 2 | `0.02488` | `0.02339 / 0.02341 / 0.02339 / 0.02341` | `16.31 dB` |
| 4 | `0.02093` | `0.02071 / 0.02073 / 0.02070 / 0.02061` | `16.84–16.86 dB` |
| 6 | `0.01958` | `0.01968 / 0.01969 / 0.01967 / 0.01958` | `17.06–17.08 dB` |
| 8 | `0.01873` | `0.01919 / 0.01917 / 0.01922 / 0.01933` | **`17.14–17.17 dB`** |

---

## 8. Análisis Técnico

1. **Por qué ASM SSE gana tanto en 1T (`111.1 s`) como en 2T (`94.0 s`) y en `batch = 1` (`4,778 img/s`)**: el 96% de los FLOPs del autoencoder reside en las dos matrices simétricas `W1 (784×128)` y `W4 (128×784)` (`100,352` pesos cada una). Los micro-kernels SSE2 4×8 (`matmul_add_bias_asm`, `matmul_a_bt_asm`, `matmul_at_b_accum_asm`) junto a la fusión de `mse_sigmoid_grad_asm` y `adamw_step_asm` minimizan el tráfico de caché y superan incluso al SGEMM de OpenBLAS/NumPy.
2. **Por qué el escalado 2T fue más moderado (`1.03×–1.18×`) que en CNN/Transformer (`1.63×–1.84×`)**:
   - **Ancho de banda de memoria y caché L2 compartida de 2 MB**: solo el estado de AdamW (`data`, `grad`, `m`, `v`) para `209,968` parámetros ocupa **`3.36 MB`** (> caché L2 de 2 MB del Core 2 Duo), por lo que los dos núcleos compiten por el bus FSB/DDR2 al actualizar `W1` y `W4` en cada uno de los `2,504` pasos (además de la capa `sigmoid` mono-hilo sobre `50,176` píxeles por lote).
   - **Throttling térmico sostenido**: en las 4 implementaciones se aprecia que las épocas 1–2 son ~20–30% más rápidas que las épocas 4–8 (p. ej. `asm_1t`: `11.04 s` en época 2 frente a `17.28 s` en época 5), efecto físico real de un portátil Core 2 Duo bajo carga continua del 100%.
3. **Umbral de paralelización en Rust (`M·K·N >= 500,000`)**: aplicando la lección aprendida en la Fase 3 (GRU), evitar `std::thread::scope` en las capas estrechas (`128→32` y `32→128`) impidió cualquier regresión en `rust_2t`, que pasó de empeorar `0.59×` en Fase 3 a mejorar ligeramente (`140.75 s → 137.12 s`, `1.03×`) aquí.

---

## 9. Balance Final del Proyecto Completo (5 Experimentos × 4 Lenguajes)

Con la Fase 4 completada, el repositorio **NN_test** cubre las **5 familias fundamentales de redes neuronales** implementadas 100% desde cero en **Python (NumPy)**, **C++17**, **Rust seguro** y **ASM x86-64 SSE**:

| Exp. | Fase | Arquitectura y Tarea | Parámetros | Ganador Entrenamiento | Ganador Inferencia (`B=1` / 10k) | Métrica Lograda |
|---|---|---|---:|---|---|---|
| **01** | Base | **MNIST MLP** (`784→128→64→10`, clasificación) | 109,386 | **ASM SSE 2T** (`55.40 s`) | **ASM SSE 2T** (`380.4 ms` / 10k, 2.38×) | **97.40%–97.69%** test acc |
| **02** | Fase 1 | **Fashion-MNIST CNN** (`Conv 5×5 + Conv 3×3 + MaxPool`) | 27,690 | **ASM SSE 2T** (`58.02 s`, 1.82× vs Py 2T) | **ASM SSE 2T** (`2,213 ms` / 10k, 3.46×) | **83.50%–84.59%** test acc (3 ép.) |
| **03** | Fase 2 | **Mini-Transformer** (*Don Quijote*, 2 capas, 4 cabezas) | 112,577 | **ASM SSE 2T** (`39.49 s`, 1.71× vs Py 2T) | **Rust 1T** (`87.4 tok/s`, 1.31× vs Py 2T) | Val loss **2.2921** (256 chars idénticos) |
| **04** | Fase 3 | **GRU + BPTT** (Mackey-Glass caótico, $T=48$, $+6$) | 12,737 | **Python 1T** (`63.35 s`) / **ASM 2T** ép. estables (`11.89 s/ép.`) | **ASM SSE** (`45,601 pasos/s`, **4.35×**) | Mejor **RMSE 0.0315** ($R^2 = 0.9990$) |
| **05** | Fase 4 | **Autoencoder Denoising** (`784→128→32→128→784`, MSE) | 209,968 | **ASM SSE 2T** (`94.03 s`, 1.16× vs Py 2T) | **ASM SSE** (`4,778 img/s`, **3.16×**) | **PSNR 17.17 dB** (+5.52 dB) |

### Conclusión Global del Repositorio
- **ASM x86-64 SSE** demostró ser totalmente viable en arquitectura moderna (GNU Assembler + pequeño arnés C11 + pruebas unitarias), ganando **4 de 5** benchmarks de entrenamiento en 2 hilos (y siendo el más rápido por época en régimen estable en el 5.º) y **4 de 5** benchmarks de inferencia, siempre con equivalencia numérica verificada frente a Python, C++17 y Rust.
- **Python (NumPy/OpenBLAS)** brilla cuando el trabajo se concentra en GEMMs grandes y ufuncs vectorizados (`exp`/`tanh`) con lotes amplios en 1 hilo, pero pierde **entre 2.4× y 4.35×** en inferencia en tiempo real (`batch = 1`) o manipulación intensiva de tensores 4D (Fase 1).
- **C++17 y Rust (`#![forbid(unsafe_code)]`)** entregan rendimiento cercano al ensamblador en inferencia `batch = 1` y excelente portabilidad sin dependencias externas, demostrando además la importancia crítica de elegir la granularidad de paralelización y *thread pools* persistentes en cargas secuenciales.

Todos los datos brutos del experimento se encuentran en [`results/benchmark_results.json`](results/benchmark_results.json).
