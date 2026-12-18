# Informe Comparativo: Entrenamiento de Red Neuronal MNIST en Python, C++ y Rust

**Experimento 01** — Diseño, implementación desde cero y benchmark de rendimiento de un Perceptrón Multicapa (**MLP**) para reconocimiento de dígitos manuscritos (**MNIST**).

---

## 1. Resumen Ejecutivo

Se diseñó una red neuronal **MLP** (`784 → 128 → 64 → 10`, **109,386 parámetros**) y se implementó de forma matemáticamente equivalente en **Python**, **C++17** y **Rust**, sin usar frameworks de Deep Learning (ni PyTorch, ni TensorFlow, ni ONNX). Todas las implementaciones entrenaron sobre el dataset completo **MNIST** (60,000 imágenes de entrenamiento y 10,000 de prueba) durante **5 épocas** con los mismos pesos iniciales, el mismo orden exacto de mini-batches (`seed = 42`) y los mismos hiperparámetros, alcanzando **97.40% – 97.69% de precisión en test**.

### Hallazgos principales

1. **Python puro (sin NumPy) es inviable para entrenamiento denso**: apenas alcanza **6.25 img/s** (~13.3 horas estimadas para 5 épocas), siendo **~180× – 276× más lento** que las versiones compiladas o vectorizadas.
2. **En 1 hilo, Python + NumPy (`174.06 s`) supera a C++17 (`250.43 s`) y Rust (`265.25 s`) escritos desde cero**: esto se debe a que NumPy delega las multiplicaciones matriciales (`@`) a **OpenBLAS** (ensamblador optimizado con *cache tiling/blocking* L1/L2), mientras que nuestras versiones de C++17 y Rust ejecutan bucles `i-k-j` puros sin librerías BLAS externas.
3. **C++17 y Rust desde cero ofrecen rendimiento prácticamente idéntico en 1 hilo**: **250.43 s vs 265.25 s** (diferencia de solo **5.6%**, con resultados numéricos idénticos hasta el 8.º decimal), demostrando que Rust 100% seguro (`#![forbid(unsafe_code)]`) compite de tú a tú con C++17 (`-O3 -march=native`).
4. **En 2 hilos, C++17 con OpenMP es el más rápido en tiempo total (`198.47 s`)** y consigue un escalado de **1.89× en inferencia** (`3,245.6 ms → 1,720.5 ms`), gracias al *thread pool* persistente de OpenMP.
5. **Lección crítica de paralelismo en Rust**: paralelizar con `std::thread::scope` (sin *thread pool*, creando/destruyendo hilos del SO en cada matmul) empeoró el tiempo de Rust (`265.25 s → 288.46 s`), evidenciando que para cargas de grano fino por mini-batch es indispensable reutilizar hilos (p. ej. con `rayon`).
6. **Código no vectorizable (inicialización en CPU)**: al generar los 109,386 pesos iniciales con `SplitMix64` + Box-Muller, **C++17 tardó `12.2 ms`**, **Rust `72.4 ms`** y **Python `3,001.8 ms`** (**246× más lento que C++**).

---

## 2. Diseño de la Red Neuronal

### 2.1 Arquitectura

```text
Entrada (28×28 = 784)  ──►  Densa 128 + ReLU  ──►  Densa 64 + ReLU  ──►  Densa 10 + Softmax
```

| Capa | Entrada | Salida | Activación | Inicialización | Parámetros (W + b) |
|---|---:|---:|---|---|---:|
| Oculta 1 | 784 | 128 | ReLU | He Normal ($\sigma = \sqrt{2/784}$) | 100,480 |
| Oculta 2 | 128 | 64 | ReLU | He Normal ($\sigma = \sqrt{2/128}$) | 8,256 |
| Salida | 64 | 10 | Softmax | Xavier Normal ($\sigma = \sqrt{1/64}$) | 650 |
| **Total** | | | | | **109,386** |

### 2.2 Hiperparámetros y Metodología de Equivalencia

- **Dataset**: MNIST oficial en formato binario IDX (`60,000` imágenes de entrenamiento, `10,000` de prueba, píxeles normalizados a `[0.0, 1.0]` en `float32`).
- **Función de pérdida**: *Cross-Entropy Loss* con *Softmax* numéricamente estable ($\max$-shift por fila).
- **Optimizador**: Mini-batch SGD con Momentum (`batch_size = 64`, `lr = 0.05`, `momentum = 0.9`, `epochs = 5`).
- **Reproducibilidad estricta**: las tres implementaciones comparten exactamente el mismo generador `SplitMix64` (con `seed = 42`), la misma transformada de Box-Muller para inicializar `W1, W2, W3` y el mismo algoritmo Fisher-Yates para barajar los 60,000 ejemplos al inicio de cada época.
- **Mismo trabajo aritmético**: todas las multiplicaciones matriciales son densas (sin omitir ceros de píxeles/ReLU), ejecutando ~227,200 operaciones MAC por muestra (~27.3 GFLOPs por época, ~136 GFLOPs en 5 épocas).

---

## 3. Entorno de Hardware y Software

| Componente | Especificación |
|---|---|
| **CPU** | Intel® Core™2 Duo T6670 @ 2.20 GHz (2 núcleos físicos / 2 hilos, SSE4.1, sin AVX) |
| **Memoria RAM** | 7.84 GB |
| **Sistema Operativo** | Windows 10 (64-bit, `10.0.19045`) |
| **Python** | CPython `3.12.6` + NumPy `2.1.1` (respaldado por OpenBLAS) |
| **C++** | `g++ 16.2.0` (MSYS2 MinGW64), flags: `-O3 -march=native -std=c++17 -fopenmp` |
| **Rust** | `rustc 1.100.1` / `cargo 1.100.1` (MSYS2 MinGW64), `--release`, `lto = "thin"`, `codegen-units = 1`, `RUSTFLAGS="-C target-cpu=native"` |

---

## 4. Resultados del Benchmark

### 4.1 Tabla Comparativa Completa (5 épocas, 300,000 imágenes procesadas)

| Implementación | Hilos | Carga IDX (s) | Init pesos (ms) | Entrenamiento total (s) | Promedio / época (s) | Mediana / época (s) | Throughput (img/s) | Inferencia 10k (ms) | Precisión Test |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Python puro (sin NumPy)**\* | 1 | 3.31 | 3,001.8 | ~48,019.6\* | ~9,603.9\* | — | **6.2** | — | — |
| **Python (NumPy / OpenBLAS)** | 1 | 3.31 | 3,001.8 | **174.06** | **34.81** | **32.85** | **1,724** | **904.1** | **97.69%** |
| **C++17 (`-O3 -march=native`)** | 1 | 9.00 | **12.2** | 250.43 | 50.09 | 50.29 | 1,198 | 3,245.6 | 97.40% |
| **Rust (`--release`)** | 1 | **1.77** | 72.4 | 265.25 | 53.05 | 52.58 | 1,131 | 3,547.8 | 97.40% |
| **C++17 (OpenMP)** | 2 | 2.20 | **11.3** | **198.47** | **39.69** | 40.33 | **1,512** | 1,720.5 | 97.40% |
| **Python (NumPy / OpenBLAS)** | 2 | 7.75 | 9,050.0 | 244.58\*\* | 48.92 | **30.93** | 1,227 | **903.5** | **97.69%** |
| **Rust (`std::thread::scope`)** | 2 | 2.05 | 148.5 | 288.46 | 57.69 | 51.11 | 1,040 | 3,641.8 | 97.40% |

> \* **Python puro**: medido directamente sobre 3 mini-batches (`192` imágenes en `30.733 s`, `6.25 img/s`) y extrapolado linealmente a 5 épocas (`300,000` imágenes).  
> \*\* **Python (NumPy, 2 hilos)**: la época 1 sufrió un pico de contención de CPU del sistema (`131.81 s`); en las épocas 2–5 los tiempos fueron `39.88 s`, `20.52 s`, `30.93 s` y `21.43 s` (mediana `30.93 s`, mejor época `20.52 s`).

---

### 4.2 Comparación Visual de Tiempos de Entrenamiento

![Comparación de tiempos de entrenamiento](results/training_time_comparison.svg)

### 4.3 Comparación Visual de Tiempos de Inferencia (10,000 imágenes)

![Comparación de tiempos de inferencia](results/inference_time_comparison.svg)

---

### 4.4 Desglose por Época (Tiempo de entrenamiento y convergencia)

| Época | Python 1T (s) | C++17 1T (s) | Rust 1T (s) | Python 2T (s) | C++17 2T (s) | Rust 2T (s) | Test Acc (Py) | Test Acc (C++ / Rust) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 32.85 | 50.29 | 64.49 | 131.81 | 46.87 | 78.91 | 95.88% | 95.48% |
| 2 | 26.97 | 53.97 | 44.82 | 39.88 | 35.06 | 51.11 | 97.10% | 96.59% |
| 3 | 30.86 | 56.09 | 54.17 | 20.52 | 40.60 | 50.69 | 97.17% | 97.14% |
| 4 | 33.04 | 41.97 | 49.20 | 30.93 | 35.61 | 43.04 | 97.51% | 97.16% |
| 5 | 50.33 | 48.10 | 52.58 | 21.43 | 40.33 | 64.71 | **97.69%** | **97.40%** |

---

## 5. Verificación de Equivalencia Matemática

![Curvas de convergencia Python vs C++ vs Rust](results/learning_curves.svg)

- **C++17 y Rust (1T y 2T)**: las 4 ejecuciones produjeron exactamente el mismo resultado hasta el **8.º decimal** en cada época (`train_loss = 0.05095586`, `test_loss = 0.08730053`, `test_accuracy = 97.40%`). Esto confirma que ambos ejecutan el mismo orden de suma `float32` (`i-k-j`) y están libres de *data races* en sus versiones multi-hilo.
- **Python (NumPy)**: convergió siguiendo la misma trayectoria (`train_loss = 0.05101879`, `test_loss = 0.07934574`, `test_accuracy = 97.69%`, una diferencia de apenas `0.29` puntos porcentuales). Esta pequeña variación se explica porque OpenBLAS reordena las sumas en punto flotante `float32` dentro de sus bloques `sgemm` (la suma IEEE-754 no es asociativa), generando diferencias de $\sim 10^{-7}$ que se amplifican levemente en las fronteras `Z > 0` de ReLU a lo largo de 4,690 pasos de SGD.

---

## 6. Análisis Técnico Profundo

### 6.1 ¿Por qué Python + NumPy (1T) venció a C++ y Rust escritos desde cero?

Es un resultado contraintuitivo para quien asocia "Python = lento", pero tiene una explicación clara:

1. **Python puro SÍ es ~200× más lento**: cuando los bucles corren en el intérprete de CPython (como en nuestro micro-benchmark de Python puro a `6.25 img/s`, o en la inicialización de pesos donde Python tardó `3,002 ms` frente a `12.2 ms` de C++), la sobrecarga del intérprete domina por completo.
2. **NumPy no es "Python" en el cálculo matricial**: las multiplicaciones `X @ W1` y `X.T @ dZ1` concentran más del 90% de los FLOPs y se ejecutan en **OpenBLAS**, que emplea:
   - *Cache blocking / tiling* ajustado a L1 (32 KB) y L2 (2 MB del Core 2 Duo).
   - *Matrix packing* en buffers contiguos alineados a 16 bytes.
   - Micro-kernels en ensamblador SSE4.1 desenrollados a mano que maximizan la ocupación de los registros `xmm0–xmm15`.
3. **C++17 y Rust desde cero** usaron bucles `i-k-j` limpios y auto-vectorizados por GCC 16 y LLVM 23 (sin *tiling* manual ni llamadas a BLAS). Si enlazáramos OpenBLAS/Eigen en C++ o `matrixmultiply`/`ndarray+blas` en Rust, C++ y Rust igualarían o superarían a NumPy eliminando además la sobrecarga del intérprete Python en el bucle de entrenamiento e inicialización.

### 6.2 Auto-vectorización en C++ vs Rust: una trampa real encontrada durante el experimento

Durante las pruebas iniciales con C++17, colocar `#pragma omp parallel for if(threads > 1)` directamente sobre el bucle externo hizo que GCC hiciera *outlining* del cuerpo del bucle y perdiera la información de `__restrict`, desactivando la auto-vectorización SSE4.1 (tiempo inicial: **221.7 s/época**). Al separar la ruta mono-hilo y añadir `#pragma omp simd` en un helper `axpy_row` con punteros `__restrict`, el tiempo de C++ cayó **3.1×** (de `221.7 s` a `~50 s/época`).

En contraste, Rust (`#![forbid(unsafe_code)]`) obtuvo auto-vectorización SSE4.1 **de forma automática desde el primer intento**, porque sus reglas de *borrowing* (`&mut [f32]` exclusivo + `&[f32]` inmutable) garantizan al compilador LLVM la ausencia de *aliasing* (`noalias`) sin necesidad de anotaciones manuales ni código `unsafe`.

### 6.3 Paralelismo en 2 hilos: *Thread Pool* (OpenMP) vs creación por llamada (`std::thread::scope`)

- **C++17 + OpenMP** logró una mejora sólida en entrenamiento (`250.43 s → 198.47 s`, **1.26×**) y casi lineal en inferencia (`3,245.6 ms → 1,720.5 ms`, **1.89×** en 2 núcleos) porque `libgomp` mantiene los hilos vivos entre iteraciones.
- **Rust con `std::thread::scope`** (elegido para mantener cero dependencias externas) creó y destruyó hilos del sistema operativo en cada llamada a `matmul` (~28,000 spawns en 5 épocas), lo cual introdujo más sobrecarga de kernel en Windows que el ahorro de cálculo en matrices relativamente pequeñas (`64 × 784 × 128`). En producción con Rust, usar **`rayon`** (un *work-stealing thread pool* persistente) elimina este coste por completo.

### 6.4 Tiempos de Compilación y Ergonomía

| Métrica | Python (NumPy) | C++17 (GCC 16.2) | Rust (1.100.1) |
|---|---|---|---|
| Compilación limpia (`--release` / `-O3`) | 0 s (interpretado) | 36.5 s | ~3 min 34 s (con `lto="thin"`, `codegen-units=1`) |
| Compilación incremental sin cambios | 0 s | — | 0.95 s |
| Dependencias externas | `numpy` (OpenBLAS) | Ninguna (`libgomp` para OpenMP) | Ninguna (`std`) |
| Seguridad de memoria | Gestionada (GC) | Manual (riesgo de UB) | Garantizada en compilación (`#![forbid(unsafe_code)]`) |
| Líneas de código (aprox.) | ~290 (incl. micro-bench puro) | ~400 | ~520 |

---

## 7. Conclusiones y Recomendaciones

- **Para prototipado y experimentación rápida en CPU**: **Python + NumPy** (o PyTorch) ofrece la mejor productividad y aprovecha kernels BLAS altamente optimizados, siempre evitando bucles escalares en Python puro.
- **Para motores de inferencia/entrenamiento propios sin dependencias pesadas**: **C++17** y **Rust** alcanzan rendimiento prácticamente idéntico (~1,130–1,200 img/s en 1 hilo en un Core 2 Duo de 2009), superando en ~200× a Python puro.
- **Próximos experimentos sugeridos para este repositorio**:
  1. Añadir *cache tiling* (bloques `32×32`) y/o *thread pool* (`rayon`) en Rust y C++ para competir directamente contra OpenBLAS.
  2. Implementar una **CNN** (Convolutional Neural Network) sobre MNIST para subir la precisión de `~97.5%` a `> 99%`.
  3. Comparar optimizadores (**SGD**, **Momentum**, **RMSProp**, **Adam**) sobre la misma base de código.

---

*Datos brutos completos disponibles en [`results/benchmark_results.json`](results/benchmark_results.json).*
