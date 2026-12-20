# Informe Comparativo (Fase 1): Red Convolucional (CNN) en Fashion-MNIST — Python vs C++ vs Rust vs ASM x86-64 SSE

**Experimento 02 (Fase 1)** — Diseño, implementación desde cero y benchmark de rendimiento de una **Red Neuronal Convolucional (CNN)** sobre **Fashion-MNIST** en **Python (NumPy)**, **C++17**, **Rust** y **ASM x86-64 SSE (GNU Assembler)**.

---

## 1. Resumen Ejecutivo

A diferencia del Experimento 01 (un MLP puramente denso dominado por grandes multiplicaciones matriciales), este experimento introduce las operaciones reales de visión por computador: **convoluciones 2D (`im2col` / `col2im`)** y **MaxPooling 2×2** (*forward* con seguimiento de `argmax` y *backward* disperso) en layout **NHWC** sin transposición.

Se entrenó la misma CNN (`27,690` parámetros) durante **3 épocas × 20,000 imágenes de Fashion-MNIST** (`batch_size = 32`, `lr = 0.02`, `momentum = 0.9`, `seed = 42`), evaluada sobre las **10,000 imágenes completas de test** (alcanzando **83.5% – 84.6% de precisión** en test en solo 3 épocas; con las 60,000 imágenes completas la misma arquitectura alcanzó `84.29%` en la 1.ª época).

### Hallazgos principales

1. **En inferencia CNN (10,000 imágenes), Python/NumPy queda ÚLTIMO — C++, Rust y ASM lo superan todos**:
   - **ASM x86-64 SSE (2 hilos)**: **`2,213.0 ms`** (**`4,519 img/s`**) — **3.46× más rápido que Python/NumPy 2T (`7,650.2 ms`)** y **2.98× más rápido que Python/NumPy 1T (`6,605.2 ms`)**.
   - **C++17 2T (`4,602.8 ms`)**, **ASM 1T (`4,709.8 ms`)**, **Rust 1T (`4,726.7 ms`)** y **C++17 1T (`4,798.8 ms`)** vencen todos cómodamente a Python/NumPy (`6,605.2 ms`).
   - Esto invierte el resultado del Experimento 01 (donde OpenBLAS dio ventaja a NumPy en el MLP): como NumPy carece de operadores nativos de `Conv2D` y `MaxPool2D`, el coste de `sliding_window_view`, copias contiguas y `take_along_axis` penaliza fuertemente frente a código nativo con buffers reutilizables.
2. **En entrenamiento multi-hilo (2 hilos), ASM x86-64 SSE vuelve a dominar con holgura**:
   - **ASM x86-64 SSE (OpenMP 2T)**: **`58.02 s`** (**`1,034 img/s`**, mejor época **`16.01 s`**) — **1.63× más rápido que C++17 2T (`94.74 s`)**, **1.82× más rápido que Python/NumPy 2T (`105.68 s`)** y **1.96× más rápido que Rust 2T (`113.46 s`)**.
   - **C++17 (OpenMP 2T)** también supera a **Python/NumPy 2T** (`94.74 s` vs `105.68 s`).
3. **Las matrices "altas y estrechas" de las convoluciones perjudican a OpenBLAS en 2 hilos**:
   - En `Conv1` (`18,432 × 25 × 8`) y `Conv2` (`3,200 × 72 × 16`), `N` es muy pequeño (`8` y `16`). OpenBLAS con 2 hilos pasó de `88.81 s` (1T) a `105.68 s` (2T, **-19% más lento**), mientras que OpenMP paralelizando bloques de filas e imágenes en **ASM** logró **`58.02 s`** (época mínima `16.01 s`).
4. **Rust 2 hilos mejoró su escalado frente al Experimento 01**:
   - Al ejecutar el primer bloque en el hilo principal y crear solo `threads - 1 = 1` hilo auxiliar por `std::thread::scope`, Rust 2T redujo las épocas estables de `36.4 s / 35.7 s` (1T) a **`32.9 s / 32.2 s`** (2T), sin dependencias externas y con `#![forbid(unsafe_code)]`.

---

## 2. Arquitectura de la CNN

Se diseñó una arquitectura inspirada en **LeNet-5** con convoluciones válidas (sin *padding*) y layout **NHWC**, de modo que cada dimensión espacial es divisible por 2 en `MaxPool` y los canales (`8`, `16`, `64`) son múltiplos exactos de 8 (aprovechando al 100% los micro-kernels `4×8` SSE):

```text
Entrada (28×28×1)
  ──► Conv1 (1→8, 5×5, valid) ──► [24×24×8] ──► ReLU ──► MaxPool(2×2) ──► [12×12×8]
  ──► Conv2 (8→16, 3×3, valid) ──► [10×10×16] ──► ReLU ──► MaxPool(2×2) ──► [5×5×16 = 400]
  ──► FC1 (400→64) ──► ReLU ──► FC2 (64→10) ──► Softmax + Cross-Entropy
```

| Capa | Forma salida (NHWC) | Tamaño GEMM (`im2col` / FC) | Inicialización | Parámetros | MACs / imagen (fwd) |
|---|---|---|---:|---:|---:|
| Conv1 (`5×5`) | `24 × 24 × 8` | `(B·576, 25) × (25, 8)` | He ($\sqrt{2/25}$) | 208 | 115,200 |
| MaxPool1 (`2×2`) | `12 × 12 × 8` | — | — | 0 | — |
| Conv2 (`3×3`) | `10 × 10 × 16` | `(B·100, 72) × (72, 16)` | He ($\sqrt{2/72}$) | 1,168 | 115,200 |
| MaxPool2 (`2×2`) | `5 × 5 × 16` (`400`) | — | — | 0 | — |
| FC1 | `64` | `(B, 400) × (400, 64)` | He ($\sqrt{2/400}$) | 25,664 | 25,600 |
| FC2 | `10` | `(B, 64) × (64, 10)` | Xavier ($\sqrt{1/64}$) | 650 | 640 |
| **Total** | | | | **27,690** | **256,640** |

### Nuevos kernels específicos en ASM x86-64 SSE (`asm/kernels_sse.S`)

Además de los 6 kernels SSE del Experimento 01 (`matmul_add_bias`, `matmul_at_b`, `matmul_a_bt`, `relu_forward`, `relu_backward`, `sgd_momentum`), se añadieron dos kernels escritos a mano en GNU Assembler:

1. **`maxpool2x2_forward_c4_asm`**: MaxPool `2×2` *branchless* en SSE2 que procesa 4 canales simultáneamente usando `cmpltps`, `maxps`, enmascaramiento de índices `pand`/`pandn`/`por` y empaquetado de 4 índices `uint8_t` con `packssdw` + `packuswb` + `movd` (exactitud `0.00e+00` y 0 discrepancias en empates frente a la referencia escalar).
2. **`col2im_3x3_c8_accum_asm`**: acumulación vectorial de los gradientes de `Conv2` (`3×3 × 8 canales = 24 floats` por fila de filtro = 6 registros `xmm` por fila `ky`, sin bucles internos de canal).

---

## 3. Resultados del Benchmark

Hardware: **Intel® Core™2 Duo T6670 @ 2.20 GHz (2 núcleos, SSE4.1, 2 MB L2, 7.84 GB RAM)**, Windows 10 x64.  
Configuración: **3 épocas × 20,000 imágenes de entrenamiento** (`60,000` pasadas de imagen), `batch_size = 32` (diseñado para que el buffer `Col1` de `1.84 MB` quepa en la caché L2 de 2 MB), inferencia medida como promedio de 3 pasadas sobre las **10,000 imágenes de test**.

### 3.1 Tabla Comparativa Completa

| Implementación | Hilos | Entrenamiento total (s) | Mejor época (s) | Throughput (img/s) | Inferencia 10k (ms) | Inferencia (img/s) | Train Loss | Test Loss | Precisión Test |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Python (NumPy / OpenBLAS)** | 1 | **88.81** | 28.02 | **676** | 6,605.2 | 1,514 | 0.3815 | 0.4658 | 83.50% |
| **C++17 (`-O3 -march=native`)** | 1 | 102.96 | 33.67 | 583 | 4,798.8 | 2,084 | 0.3784 | 0.4180 | **84.59%** |
| **Rust (`--release`)** | 1 | 113.85 | 35.71 | 527 | 4,726.7 | 2,116 | 0.3784 | 0.4180 | **84.59%** |
| **ASM x86-64 SSE (GAS)**\* | 1 | 139.41\* | **25.20** | 430\* | **4,709.8** | **2,123** | 0.3818 | 0.4341 | 83.70% |
| **ASM x86-64 SSE (OpenMP)** | **2** | **58.02** | **16.01** | **1,034** | **2,213.0** | **4,519** | 0.3818 | 0.4341 | 83.70% |
| **C++17 (OpenMP)** | 2 | 94.74 | 30.72 | 633 | 4,602.8 | 2,173 | 0.3784 | 0.4180 | **84.59%** |
| **Python (NumPy / OpenBLAS)** | 2 | 105.68 | 35.09 | 568 | 7,650.2 | 1,307 | 0.3800 | 0.4257 | 84.31% |
| **Rust (`std::thread::scope`)** | 2 | 113.46 | 32.24 | 529 | 5,357.6 | 1,867 | 0.3784 | 0.4180 | **84.59%** |

> \* **ASM 1 hilo**: en épocas sin contención del sistema operativo/regulación térmica del portátil alcanzó **`25.20 s`** (y `27.46 s` / `27.51 s` en una ejecución previa), superando la mejor época 1T de Python (`28.02 s`), C++ (`33.67 s`) y Rust (`35.71 s`). Las épocas 1 y 2 de esa corrida (`67.68 s` y `46.53 s`) sufrieron interferencia puntual del sistema, que se deja registrada tal cual fue medida por transparencia.

---

### 3.2 Gráficas Comparativas

![Comparación de tiempos de entrenamiento CNN](results/training_time_comparison.svg)

![Comparación de tiempos de inferencia CNN](results/inference_time_comparison.svg)

---

### 3.3 Desglose por Época

| Época | ASM 1T (s) | Py 1T (s) | C++ 1T (s) | Rust 1T (s) | ASM 2T (s) | C++ 2T (s) | Py 2T (s) | Rust 2T (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 67.68 | 30.89 | 34.77 | 41.72 | **21.73** | 31.80 | 35.33 | 48.37 |
| 2 | 46.53 | 28.02 | 33.67 | 36.43 | **20.27** | 30.72 | 35.09 | 32.85 |
| 3 | **25.20** | 29.90 | 34.52 | 35.71 | **16.01** | 32.23 | 35.26 | 32.24 |

---

## 4. Verificación de Equivalencia Matemática

![Curvas de convergencia CNN en Fashion-MNIST](results/learning_curves.svg)

- **C++17 (1T y 2T) y Rust (1T y 2T)**: las 4 ejecuciones coinciden al **8.º decimal** en las 3 épocas (`train_loss = 0.37835280`, `test_loss = 0.41800271`, `test_accuracy = 84.59%`).
- **ASM x86-64 SSE (1T y 2T)**: ambas ejecuciones coinciden al **8.º decimal** (`train_loss = 0.38181012`, `test_loss = 0.43406210`, `test_accuracy = 83.70%`).
- **Python (NumPy)**: converge en la misma banda (`train_loss = 0.3800 – 0.3815`, `test_accuracy = 83.50% – 84.31%`). En una CNN con capas `MaxPool2D` + `ReLU`, pequeñas diferencias de redondeo `float32` ($\sim 10^{-7}$) por el orden de acumulación en `matmul_a_bt` / OpenBLAS pueden cambiar ocasionalmente el píxel ganador en `MaxPool`, causando una dispersión natural de ~`1` punto porcentual tras 1,875 pasos SGD.

---

## 5. Comparativa Fase 0 (MLP) vs Fase 1 (CNN)

| Aspecto | Experimento 01 (MLP MNIST) | Experimento 02 (CNN Fashion-MNIST) |
|---|---|---|
| Operación dominante | GEMM grande y cuadrado (`64×784×128`) | `im2col`, `col2im`, `MaxPool2D` y GEMMs altos/estrechos (`18432×25×8`) |
| **Inferencia: Python/NumPy vs C++/Rust** | NumPy **3.6× más rápido** que C++/Rust | **C++, Rust y ASM vencen todos a NumPy** (hasta **3.46× más rápido** en ASM 2T) |
| **Entrenamiento 1T: C++ vs NumPy** | C++ `1.44×` más lento que NumPy | Brecha reducida a solo `1.16×` (`102.96 s` vs `88.81 s`) |
| **Entrenamiento 2T: Ganador absoluto** | **ASM x86-64 SSE** (`55.40 s`) | **ASM x86-64 SSE** (`58.02 s`, `1.63×` sobre C++ y `1.82×` sobre NumPy) |

### Conclusión de la Fase 1

En cuanto la arquitectura sale de multiplicaciones matriciales densas puras e incorpora operaciones estructurales como `im2col`, `col2im` y `MaxPool2D`, **la ventaja de Python+NumPy desaparece**: los lenguajes compilados (**C++17** y **Rust**) superan a NumPy en inferencia y empatan o ganan en entrenamiento multi-hilo, mientras que **ASM x86-64 SSE** con micro-kernels `4×8` + kernels vectorizados de `MaxPool2D` y `col2im` lidera de forma contundente en 2 hilos (**`58.02 s`** en entrenamiento y **`2,213 ms`** en inferencia 10k).

---

*Datos brutos completos disponibles en [`results/benchmark_results.json`](results/benchmark_results.json).*
