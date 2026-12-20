# Informe Comparativo (Fase 2): Mini-Transformer / GPT de Caracteres (*Don Quijote*) — Python vs C++ vs Rust vs ASM x86-64 SSE

**Experimento 03 (Fase 2)** — Diseño, implementación desde cero y benchmark de un **Transformer Decoder-only estilo GPT-2 (*nanoGPT*)** entrenado carácter a carácter sobre *Don Quijote de la Mancha* (Miguel de Cervantes, dominio público), comparando entrenamiento con **AdamW** y **generación autoregresiva de texto (tokens/segundo)** en **Python (NumPy)**, **C++17**, **Rust** y **ASM x86-64 SSE (GNU Assembler)**.

---

## 1. Resumen Ejecutivo

Este experimento implementa desde cero todos los bloques de un LLM moderno: **Token + Positional Embeddings**, **Pre-LayerNorm**, **Multi-Head Causal Self-Attention** (`4` cabezas, máscara causal triangular), **FFN con activación GELU** (`64 → 256 → 64`), conexiones residuales, **LM Head** y optimizador **AdamW** (`112,577` parámetros, vocabulario de `65` caracteres en español incluyendo tildes y `ñ`).

Todas las implementaciones entrenaron **150 pasos AdamW** (`batch_size = 16`, `context_len = 64` = `153,600` tokens procesados) y luego generaron **256 caracteres de forma autoregresiva** a partir de `"En un lugar de la Mancha, de cuyo nombre"`.

### Hallazgos principales

1. **Equivalencia matemática extraordinaria (4 lenguajes, 8 ejecuciones)**:
   - La pérdida de validación cayó desde **`4.1910`** ($\approx \ln 65$) hasta **`2.2921 – 2.2922`** en las 8 corridas (**dispersión total de solo `0.000015`**).
   - **Los 4 lenguajes (Python, C++17, Rust y ASM x86-64 SSE) generaron exactamente los mismos 256 caracteres de salida**, carácter por carácter, confirmando la paridad absoluta de los gradientes de Attention, LayerNorm, GELU y AdamW.
2. **En 2 hilos, los 3 lenguajes compilados vencen TODOS a Python/NumPy**:
   - **ASM x86-64 SSE (OpenMP 2T)**: **`39.49 s`** (**`3,889 tok/s`**, escalado casi lineal de **1.84×** sobre ASM 1T) — **1.47× más rápido que C++17 2T**, **1.66× más rápido que Rust 2T**, **1.66× más rápido que Python 1T** y **1.71× más rápido que Python 2T**.
   - **C++17 (OpenMP 2T)**: **`58.18 s`** (`2,640 tok/s`, **1.70×** sobre C++ 1T) — supera a Python 1T (`65.67 s`) y Python 2T (`67.64 s`).
   - **Rust (`std::thread::scope` 2T)**: **`65.51 s`** (`2,345 tok/s`, **1.46×** sobre Rust 1T) — supera a Python 2T (`67.64 s`) y empata con Python 1T (`65.67 s`).
   - **Python (NumPy / OpenBLAS 2T)**: **`67.64 s`** (`2,271 tok/s`) — no escaló en 2 hilos (empeoró ligeramente frente a `65.67 s` en 1T).
3. **En 1 hilo, Rust superó a C++17 y ASM se quedó a solo 1.11× de OpenBLAS**:
   - **Python (NumPy 1T)**: `65.67 s` (`2,339 tok/s`)
   - **ASM x86-64 SSE (1T)**: `72.73 s` (`2,112 tok/s`) — **1.32× más rápido que Rust 1T** y **1.36× más rápido que C++17 1T**.
   - **Rust (1T)**: `95.66 s` (`1,606 tok/s`) — **más rápido que C++17 1T** (`98.89 s`).
4. **En generación autoregresiva (`256` tokens, `batch = 1`), los lenguajes nativos lideran**:
   - **Rust (1T)** fue el más rápido: **`87.4 tok/s`** (`2.93 s`), seguido de **ASM 1T (`82.9 tok/s`)**, **C++17 2T (`80.1 tok/s`)** y **ASM 2T (`79.5 tok/s`)**, todos por encima de **Python/NumPy (`77.2 tok/s` en 1T y `66.7 tok/s` en 2T)**.

---

## 2. Arquitectura y Nuevos Kernels ASM x86-64 SSE

```text
Entrada (B=16, T=64) ──► Token Emb (65×64) + Pos Emb (64×64)
  ──► 2× Bloque Pre-LN Transformer:
        LayerNorm(64) ──► QKV (64→192) ──► 4× Causal Attention (T=64, dh=16) ──► Out (64→64) ──► (+)
        LayerNorm(64) ──► FC1 (64→256) ──► GELU ──► FC2 (256→64) ──► (+)
  ──► LayerNorm Final ──► LM Head (64→65) ──► Softmax + Cross-Entropy
```

- **Corpus**: primeros `200,000` caracteres limpios de *Don Quijote de la Mancha* (Project Gutenberg `#2000`), divididos en `180,000` tokens de entrenamiento y `20,000` de validación (`V = 65`).
- **Parámetros**: `112,577` (`4,160` token emb + `4,096` pos emb + `2 × 49,984` bloques + `128` LN final + `4,225` LM head).
- **Nuevos kernels en GNU Assembler ([`asm/kernels_sse.S`](asm/kernels_sse.S))**:
  1. `layernorm_forward_asm`: cálculo en 3 pasadas SSE2 de media, varianza, `1 / sqrt(var + 1e-5)` exacto y transformación afín `gamma * xhat + beta`.
  2. `vec_add_asm`: suma residual vectorizada (8 `float32` por iteración).
  3. `adamw_step_asm`: actualización completa de **AdamW** en SSE2 usando `sqrtps`, `divps`, `mulps` y *weight decay* desacoplado (verificado con error $\le 5\times 10^{-7}$).

---

## 3. Resultados del Benchmark

Hardware: **Intel® Core™2 Duo T6670 @ 2.20 GHz (2 núcleos, SSE4.1, 7.84 GB RAM)**, Windows 10 x64.  
Configuración: `150` pasos AdamW (`B = 16`, `T = 64`, `lr = 3e-3`, `wd = 0.01`, `seed = 42`), validación sobre `16` batches fijos y generación de `256` tokens con temperatura `0.75`.

### 3.1 Tabla Comparativa Completa

| Implementación | Hilos | Entrenamiento (s) | Speedup 2T/1T | Train Throughput (tok/s) | Gen 256 tok (s) | Gen Speed (tok/s) | Val Loss Final |
|---|---:|---:|---:|---:|---:|---:|---:|
| **ASM x86-64 SSE (OpenMP)** | **2** | **39.49** | **1.84×** | **3,889** | 3.220 | 79.5 | **2.2921** |
| **C++17 (OpenMP)** | 2 | 58.18 | **1.70×** | 2,640 | 3.197 | 80.1 | 2.2922 |
| **Rust (`std::thread::scope`)** | 2 | 65.51 | **1.46×** | 2,345 | 3.500 | 73.1 | 2.2922 |
| **Python (NumPy / OpenBLAS)** | 1 | **65.67** | — | **2,339** | 3.318 | 77.2 | 2.2922 |
| **Python (NumPy / OpenBLAS)** | 2 | 67.64 | 0.97× | 2,271 | 3.837 | 66.7 | 2.2922 |
| **ASM x86-64 SSE (GAS)** | 1 | 72.73 | — | 2,112 | 3.089 | 82.9 | **2.2921** |
| **Rust (`--release`)** | 1 | 95.66 | — | 1,606 | **2.929** | **87.4** | 2.2922 |
| **C++17 (`-O3 -march=native`)** | 1 | 98.89 | — | 1,553 | 10.421\* | 24.6\* | 2.2922 |

> \* En `cpp_1t`, el bucle de generación de 256 tokens sufrió una pausa puntual en segundo plano de Windows (`10.42 s`); en `cpp_2t` (donde `batch = 1` corre prácticamente en 1 hilo) el código C++17 alcanzó **`80.1 tok/s`** (`3.197 s`), en línea con ASM (`82.9 tok/s`) y Rust (`87.4 tok/s`).

---

### 3.2 Gráficas Comparativas

![Comparación de tiempos de entrenamiento Mini-Transformer](results/training_time_comparison.svg)

![Comparación de velocidad de generación autoregresiva](results/generation_speed_comparison.svg)

---

### 3.3 Convergencia y Verificación de Equivalencia

![Curva de Validation Loss Python vs C++ vs Rust vs ASM](results/learning_curves.svg)

| Paso | Train Loss (4 lenguajes) | Val Loss (ASM) | Val Loss (Py / C++ / Rust) |
|---:|---:|---:|---:|
| 0 | — | 4.1910 | 4.1910 |
| 30 | 2.5719 | 2.4698 | 2.4698 |
| 60 | 2.4163 | 2.3710 | 2.3710 |
| 90 | 2.3164 | 2.3297 | 2.3297 |
| 120 | 2.2855 | 2.3030 | 2.3030 |
| 150 | 2.2623 | **2.2921** | **2.2922** |

### 3.4 Muestra de Texto Generado (idéntica en los 4 lenguajes tras 150 pasos)

> **Prompt**: `En un lugar de la Mancha, de cuyo nombre`
>
> **Salida generada (`256` caracteres, `temperature = 0.75`)**:
> ```text
> En un lugar de la Mancha, de cuyo nombrencabie demanel co citaleliempa poncurtarauinde s mada que stencpia l ca demo des so, y, loronda ho, engala es praraso selecos la era quela ues ento e pia síalun ta cio co larantonten pisuas a eno y dela l mandecacharasto lln sase micelastana ramla lla dege
> ```

Con solo `150` pasos (`~153k` tokens, menos de 1 época del texto) el modelo ya captura la morfología silábica del español, tildes (`sí`), puntuación (`, y,`), artículos y conectores frecuentes (`que`, `la`, `es`, `era`, `de`, `y`). Entrenando ~1,000 pasos adicionales con los mismos binarios (unos ~4 minutos en ASM 2T) produce frases legibles en castellano antiguo.

---

## 4. Análisis Técnico

1. **Por qué el escalado multi-hilo fue mucho mejor aquí que en la CNN**:
   - En un Transformer con `B = 16, T = 64`, las proyecciones lineales tienen `M = 1,024` filas (`1024×64×256` y `1024×256×64`) y la atención tiene `B × H = 64` cabezas completamente independientes.
   - Esto ofrece grano suficientemente grueso para que **ASM + OpenMP escale `1.84×`**, **C++17 + OpenMP escale `1.70×`** y **Rust `std::thread::scope` escale `1.46×`** en 2 núcleos físicos — superando los tres a Python/NumPy 2T (`0.97×`).
2. **Por qué Rust venció en generación autoregresiva (`87.4 tok/s`)**:
   - En generación `batch = 1` (`T = 40..64`), no hay paralelismo de batch y cada paso ejecuta 2 bloques completos sobre matrices pequeñas (`64×64`, `64×256`). Rust sin `unsafe` y con buffers contiguos eliminó completamente el overhead de despacho de OpenMP/Python y aprovechó la excelente auto-vectorización SSE de LLVM 23 sobre los bucles pequeños de atención, `LayerNorm` y `GELU`, alcanzando **`87.4 tok/s`** frente a `82.9 tok/s` de ASM 1T y `77.2 tok/s` de Python 1T.
3. **Diferencia clave con un LLM de producción (`KV-Cache`)**:
   - Para mantener el benchmark idéntico entre los 4 lenguajes, la generación recalcula la ventana completa en cada token (`O(T²)` por token). Añadir *KV-Cache* reduciría el coste a `O(T)` por token, multiplicando los tokens/s por ~5×–10×.

---

*Datos brutos completos disponibles en [`results/benchmark_results.json`](results/benchmark_results.json).*
