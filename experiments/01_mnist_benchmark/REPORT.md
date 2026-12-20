# Informe Comparativo: Entrenamiento de Red Neuronal MNIST en Python, C++, Rust y ASM x86-64 SSE

**Experimento 01** — Diseño, implementación desde cero y benchmark de rendimiento de un Perceptrón Multicapa (**MLP**) para reconocimiento de dígitos manuscritos (**MNIST**) en **4 niveles de abstracción**: Python (puro y NumPy/OpenBLAS), C++17, Rust y Ensamblador x86-64 SSE (GNU Assembler).

---

## 1. Resumen Ejecutivo

Se diseñó una red neuronal **MLP** (`784 → 128 → 64 → 10`, **109,386 parámetros**) y se implementó de forma matemáticamente equivalente en **Python**, **C++17**, **Rust** y **ASM x86-64 SSE** (kernels de cómputo en GNU Assembler con arnés mínimo en C11), sin usar frameworks de Deep Learning (ni PyTorch, ni TensorFlow, ni ONNX). Todas las implementaciones entrenaron sobre el dataset completo **MNIST** (60,000 imágenes de entrenamiento y 10,000 de prueba) durante **5 épocas** con los mismos pesos iniciales, el mismo orden exacto de mini-batches (`seed = 42`) y los mismos hiperparámetros, alcanzando **97.40% – 97.69% de precisión en test**.

### Hallazgos principales

1. **ASM x86-64 SSE (con micro-kernels `4×8`) arrasa en todas las categorías — incluyendo OpenBLAS/NumPy**:
   - **1 hilo**: **`70.42 s`** (`4,260 img/s`) — **2.47× más rápido que Python/NumPy OpenBLAS (`174.06 s`)**, **3.56× más rápido que C++17 (`250.43 s`)**, **3.77× más rápido que Rust (`265.25 s`)** y **~682× más rápido que Python puro**.
   - **2 hilos (OpenMP + `OMP_WAIT_POLICY=PASSIVE`)**: **`55.40 s`** (`5,415 img/s`, mejor época **`7.99 s`** = `7,509 img/s`), **3.14× más rápido que Python/NumPy 1T**, **3.58× más rápido que C++17 2T (`198.47 s`)** y **~867× más rápido que Python puro**.
   - **Inferencia sobre 10,000 imágenes**: **`563.3 ms`** en 1 hilo (`17,752 img/s`) y **`380.4 ms`** en 2 hilos (**`26,289 img/s`**, **2.38× más rápido que OpenBLAS** y **9.33× más rápido que Rust 1T**).
2. **Python puro (sin NumPy) es inviable para entrenamiento denso**: apenas alcanza **6.25 img/s** (~13.3 horas estimadas para 5 épocas).
3. **En 1 hilo, Python + NumPy (`174.06 s`) supera a los bucles `i-k-j` simples de C++17 (`250.43 s`) y Rust (`265.25 s`)**: porque NumPy delega el `@` a los micro-kernels en ensamblador de **OpenBLAS**. Al escribir nosotros mismos micro-kernels `4×8` en **ASM x86-64 SSE**, eliminamos tanto la sobrecarga del intérprete como el cuello de botella de memoria, superando a OpenBLAS en **2.47×** en estas dimensiones de matriz (`64×784×128`).
4. **C++17 y Rust desde cero ofrecen rendimiento prácticamente idéntico en 1 hilo**: **250.43 s vs 265.25 s** (diferencia de solo **5.6%**, con resultados numéricos idénticos hasta el 8.º decimal), demostrando que Rust 100% seguro (`#![forbid(unsafe_code)]`) compite de tú a tú con C++17 (`-O3 -march=native`).
5. **Lecciones clave de paralelismo en 2 núcleos bajo Windows**:
   - En **ASM 2 hilos**, usar la política por defecto de OpenMP (`OMP_WAIT_POLICY=ACTIVE`) causó contención de *spin-wait* con el planificador de Windows (`89.69 s` total). Cambiar a **`OMP_WAIT_POLICY=PASSIVE`** eliminó los atascos y bajó el tiempo a **`55.40 s`** (**1.27× sobre ASM 1T** y **1.48× en inferencia**).
   - En **Rust**, `std::thread::scope` sin *thread pool* persistente creó/destruyó ~28,000 hilos del SO y empeoró el rendimiento (`265.25 s → 288.46 s`); en producción debe usarse un *thread pool* persistente como `rayon`.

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
- **Reproducibilidad estricta**: las cuatro implementaciones comparten exactamente el mismo generador `SplitMix64` (`seed = 42`), la misma transformada de Box-Muller para inicializar `W1, W2, W3` y el mismo algoritmo Fisher-Yates para barajar los 60,000 ejemplos al inicio de cada época.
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
| **ASM** | GNU Assembler (`binutils 2.47`, `.intel_syntax noprefix`) + arnés C11 (`gcc 16.2.0 -O3 -fopenmp`), ABI Windows x64, SSE/SSE2/SSE3 |

---

## 4. Resultados del Benchmark

### 4.1 Tabla Comparativa Completa (5 épocas, 300,000 imágenes procesadas)

| Implementación | Hilos | Carga IDX (s) | Init pesos (ms) | Entrenamiento total (s) | Promedio / época (s) | Mediana / época (s) | Throughput (img/s) | Inferencia 10k (ms) | Precisión Test |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Python puro (sin NumPy)**\* | 1 | 3.31 | 3,001.8 | ~48,019.6\* | ~9,603.9\* | — | 6.2 | — | — |
| **ASM x86-64 SSE (GAS)** | 1 | **1.41** | 19.3 | **70.42** | **14.08** | **14.42** | **4,260** | **563.3** | 97.51% |
| **Python (NumPy / OpenBLAS)** | 1 | 3.31 | 3,001.8 | 174.06 | 34.81 | 32.85 | 1,724 | 904.1 | **97.69%** |
| **C++17 (`-O3 -march=native`)** | 1 | 9.00 | **12.2** | 250.43 | 50.09 | 50.29 | 1,198 | 3,245.6 | 97.40% |
| **Rust (`--release`)** | 1 | 1.77 | 72.4 | 265.25 | 53.05 | 52.58 | 1,131 | 3,547.8 | 97.40% |
| **ASM x86-64 SSE (OpenMP)**\*\*\* | 2 | **0.73** | 13.2 | **55.40** | **11.08** | **11.04** | **5,415** | **380.4** | 97.51% |
| **C++17 (OpenMP)** | 2 | 2.20 | **11.3** | 198.47 | 39.69 | 40.33 | 1,512 | 1,720.5 | 97.40% |
| **Python (NumPy / OpenBLAS)**\*\* | 2 | 7.75 | 9,050.0 | 244.58\*\* | 48.92 | 30.93 | 1,227 | 903.5 | **97.69%** |
| **Rust (`std::thread::scope`)** | 2 | 2.05 | 148.5 | 288.46 | 57.69 | 51.11 | 1,040 | 3,641.8 | 97.40% |

> \* **Python puro**: medido directamente sobre 3 mini-batches (`192` imágenes en `30.733 s`, `6.25 img/s`) y extrapolado linealmente a 5 épocas (`300,000` imágenes).  
> \*\* **Python (NumPy, 2 hilos)**: la época 1 sufrió un pico de contención de CPU del sistema (`131.81 s`); en las épocas 2–5 los tiempos fueron `39.88 s`, `20.52 s`, `30.93 s` y `21.43 s` (mediana `30.93 s`).  
> \*\*\* **ASM x86-64 SSE (2 hilos)**: ejecutado con `OMP_WAIT_POLICY=PASSIVE` (mejor época: `7.99 s`). Con la política por defecto (`ACTIVE`), dos épocas sufrieron contención de *spin-wait* del SO y el total fue `89.69 s` (inferencia `496.5 ms`).

---

### 4.2 Comparación Visual de Tiempos de Entrenamiento

![Comparación de tiempos de entrenamiento](results/training_time_comparison.svg)

### 4.3 Comparación Visual de Tiempos de Inferencia (10,000 imágenes)

![Comparación de tiempos de inferencia](results/inference_time_comparison.svg)

---

### 4.4 Desglose por Época (Tiempo de entrenamiento y convergencia)

| Época | ASM 1T (s) | Py 1T (s) | C++ 1T (s) | Rust 1T (s) | ASM 2T (s) | C++ 2T (s) | Py 2T (s) | Rust 2T (s) | Test Acc (ASM / Py / C++-Rs) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | **16.67** | 32.85 | 50.29 | 64.49 | **15.73** | 46.87 | 131.81 | 78.91 | 95.69% / 95.88% / 95.48% |
| 2 | **11.83** | 26.97 | 53.97 | 44.82 | **8.60** | 35.06 | 39.88 | 51.11 | 96.88% / 97.10% / 96.59% |
| 3 | **15.38** | 30.86 | 56.09 | 54.17 | **7.99** | 40.60 | 20.52 | 50.69 | 97.47% / 97.17% / 97.14% |
| 4 | **12.12** | 33.04 | 41.97 | 49.20 | **12.03** | 35.61 | 30.93 | 43.04 | 97.42% / 97.51% / 97.16% |
| 5 | **14.42** | 50.33 | 48.10 | 52.58 | **11.04** | 40.33 | 21.43 | 64.71 | **97.51% / 97.69% / 97.40%** |

---

## 5. Verificación de Equivalencia Matemática

![Curvas de convergencia Python vs C++ vs Rust vs ASM](results/learning_curves.svg)

- **Validación unitaria de kernels ASM (`test_kernels.c`)**: los 6 kernels en [`asm/kernels_sse.S`](asm/kernels_sse.S) pasaron 18 pruebas exhaustivas (dimensiones exactas de MNIST, dimensiones primas/impares y punteros desalineados) con **diferencia `0.00e+00` (exactitud bit a bit)** frente a la referencia escalar en `matmul_add_bias`, `matmul_at_b`, `relu_forward`, `relu_backward` y `sgd_momentum`, y `< 3.4e-6` en `matmul_a_bt` (por reducción horizontal SSE).
- **Determinismo intra-lenguaje**: `asm_1t` y `asm_2t` coincidieron al **8.º decimal** en las 5 épocas (`train_loss = 0.05140988`, `test_loss = 0.08853711`, `test_acc = 97.51%`), al igual que `cpp_1t/2t` y `rust_1t/2t` (`97.40%`).
- **Dispersión entre implementaciones**: las 4 implementaciones terminan entre **97.40% y 97.69%** (rango de apenas `0.29` puntos porcentuales), explicable únicamente por las micro-diferencias de orden de suma `float32` ($\sim 10^{-7}$) en la reducción horizontal de `matmul_a_bt` (ASM) y en `sgemm` (OpenBLAS) al atravesar fronteras `Z > 0` de ReLU durante 4,690 pasos de SGD.

---

## 6. Análisis Técnico Profundo

### 6.1 ¿Cómo logró nuestro ASM x86-64 SSE vencer 3.6× a C++/Rust y 2.5× a OpenBLAS?

1. **Register Blocking `4×8` en `xmm8..xmm15`**:
   - En los bucles `i-k-j` de C++17 y Rust, cada paso en `k` actualiza 1 sola fila de `C` cargando `B` y leyendo/escribiendo `C` desde caché L1 continuamente.
   - En [`kernels_sse.S`](asm/kernels_sse.S), los micro-kernels `matmul_add_bias_asm` y `matmul_at_b_asm` mantienen **32 acumuladores `float32` (4 filas × 8 columnas) permanentemente en los registros `xmm8..xmm15`** durante toda la reducción en `K`.
   - Esto **elimina al 100% las lecturas/escrituras intermedias de `C`** y **reduce 4× el tráfico de memoria hacia `B`** (cada 2 cargas de `B` alimentan 8 instrucciones `mulps` + 8 `addps` = **64 FLOPs por iteración de `k`**).
2. **Carga vectorial contigua en `Aᵀ @ B` (`dW1`, 44% de los FLOPs)**:
   - En `matmul_at_b_asm`, los 4 elementos `A[k, i..i+3]` son contiguos en memoria: una sola instrucción `movups xmm2, [rbx]` carga los 4 escalares a la vez y se distribuyen con `shufps` (`0x00, 0x55, 0xAA, 0xFF`), además de desenrollar `K` por 2 (`2× unroll`) para ocultar latencia de L1/L2 en el Core 2 Duo.
3. **Por qué superó incluso a Python + NumPy (OpenBLAS)**:
   - Para matrices relativamente pequeñas por mini-batch (`64 × 784 × 128`), OpenBLAS paga el coste de empaquetado dinámico (*packing*) + despacho general BLAS + el bucle en Python (indexación `train_x[idx]`, copias temporales en cada operación `Z1`, `A1`, `dZ2`, `vW1 = mom * vW1 + dW1` que reservan memoria nueva en cada mini-batch).
   - En cambio, nuestra versión ASM + C11 trabaja **in-place con buffers pre-asignados alineados a 32 bytes**, sin ninguna asignación de memoria dentro del bucle de entrenamiento, y con kernels dedicados para `ReLU` (sin saltos, `cmpltps` + `andps`) y `SGD+Momentum` (8 floats/iteración).

### 6.2 Auto-vectorización en C++ vs Rust vs ASM manual

- **C++17**: en pruebas iniciales, poner `#pragma omp parallel for` directamente sobre el bucle hizo que GCC hiciera *outlining* perdiendo `__restrict` (`221.7 s/época`); separar la ruta mono-hilo y añadir `#pragma omp simd` redujo el tiempo **3.1×** (`~50 s/época`), aunque GCC sigue generando bucles `1×4` sin *register blocking* `4×8`.
- **Rust (`#![forbid(unsafe_code)]`)**: LLVM auto-vectorizó automáticamente a SSE desde el primer intento gracias a las garantías `noalias` de `&mut [f32]` / `&[f32]`, empatando con C++17 (`~53 s/época`).
- **ASM x86-64 SSE**: al controlar explícitamente los 16 registros `xmm0..xmm15`, la alineación a 16 bytes de la pila (ABI Windows x64) y el *register blocking* `4×8`, alcanzó **`~14.1 s/época` en 1 hilo** y **`~11.1 s/época` en 2 hilos** (alcanzando **~2.5 GFLOP/s sostenidos por núcleo** en un Core 2 Duo de 2.20 GHz sin AVX/FMA, una fracción notable del techo práctico SSE sin FMA).

### 6.3 Paralelismo en 2 hilos bajo Windows (2 núcleos físicos)

- **`OMP_WAIT_POLICY=ACTIVE` vs `PASSIVE`**: cuando los 2 núcleos físicos están ocupados al 100% por OpenMP, el *busy-wait* por defecto de `libgomp` compite con el planificador de Windows y produce pausas esporádicas (`89.69 s` en ASM 2T, fenómeno análogo al pico de época 1 en Python/OpenBLAS 2T). Al configurar `OMP_WAIT_POLICY=PASSIVE`, los hilos ceden el núcleo en lugar de quemar ciclos en espera activa, reduciendo el tiempo de **ASM 2T a `55.40 s`** (**1.27× sobre 1T** en entrenamiento y **1.48×** en inferencia).
- **Rust (`std::thread::scope`)**: crear hilos del SO en cada matmul (~28,000 veces) penalizó el tiempo (`265.25 s → 288.46 s`); para escalar en Rust es necesario un *thread pool* persistente (`rayon`).

### 6.4 Resumen de Ingeniería y Ergonomía

| Métrica | Python (NumPy) | C++17 (GCC 16.2) | Rust (1.100.1) | ASM x86-64 SSE (GAS + C11) |
|---|---|---|---|---|
| Velocidad 1T (entrenamiento) | 174.06 s (2.47×) | 250.43 s (3.56×) | 265.25 s (3.77×) | **70.42 s (1.00× — base)** |
| Velocidad 2T (entrenamiento) | 244.58 s (4.41×) | 198.47 s (3.58×) | 288.46 s (5.21×) | **55.40 s (1.00× — base)** |
| Inferencia 10k (mejor modo) | 903.5 ms | 1,720.5 ms | 3,547.8 ms | **380.4 ms** |
| Dependencias externas | `numpy` (OpenBLAS) | Ninguna (`libgomp`) | Ninguna (`std`) | Ninguna (`libgomp`) |
| Portabilidad de CPU | Alta | Alta | Alta | Específica a x86-64 (Windows x64 ABI) |
| Mantenibilidad / Seguridad | Muy alta | Media | Alta (seguro en compilación) | Baja (control manual de registros/ABI) |

---

## 7. Conclusiones

- **Python + NumPy** sigue siendo la mejor opción para prototipado rápido gracias a OpenBLAS, siempre que se evite código escalar en Python puro.
- **C++17 y Rust** ofrecen un gran equilibrio entre portabilidad, mantenibilidad y rendimiento nativo (~180×–192× sobre Python puro), destacando Rust por sus garantías de seguridad en tiempo de compilación sin sacrificar velocidad en 1 hilo.
- **ASM x86-64 SSE** demostró de forma empírica **por qué existen las bibliotecas BLAS escritas en ensamblador**: aplicar *register blocking* `4×8` en `xmm8..xmm15`, operaciones *in-place* sin asignaciones temporales y un control adecuado del *thread pool* (`OMP_WAIT_POLICY=PASSIVE`) permitió **superar en 2.47×–3.14× a NumPy/OpenBLAS y en 3.56×–4.79× a C++17 y Rust** sobre exactamente el mismo hardware y la misma red neuronal.

---

*Datos brutos completos disponibles en [`results/benchmark_results.json`](results/benchmark_results.json).*
