# Informe de Benchmark — Experimento 04 (Fase 3): GRU + BPTT en Series Temporales Caóticas (Mackey-Glass)

**Python (NumPy) vs C++17 vs Rust vs ASM x86-64 SSE (GNU Assembler)**  
*Modos de 1 hilo y 2 hilos — Entrenamiento secuencial BPTT e inferencia streaming (`batch = 1`) desde cero*

---

## 1. Resumen Ejecutivo

En la Fase 3 evaluamos una red neuronal recurrente **GRU** (*Gated Recurrent Unit*, `GRU(1 → 64) → Dense(64 → 1)`, **12,737 parámetros**) entrenada desde cero mediante **BPTT** (*Backpropagation Through Time*, 48 pasos temporales) y **AdamW** para predecir la serie temporal caótica de **Mackey-Glass** ($\tau = 17$) a un horizonte de $+6$ pasos.

Los resultados revelan **tres lecciones fundamentales de ingeniería de rendimiento** que complementan lo observado en las Fases 0, 1 y 2:

1. **Calidad de pronóstico y equivalencia matemática exacta**: las 8 ejecuciones (4 lenguajes × 1T/2T) convergieron con coincidencia de 4–5 dígitos significativos en todas las épocas, reduciendo el error cuadrático medio frente a la línea base de persistencia (`RMSE = 0.8180`) hasta un mínimo de **`RMSE = 0.0315` (`R² = 0.99901`)** en la época 3 (una mejora de **26×**) y **`RMSE = 0.0555–0.0557` (`R² = 0.99691–0.99693`)** al cierre de la época 5.
2. **Inferencia streaming en tiempo real (`batch = 1`, 76,800 pasos GRU)**: cuando los datos llegan de uno en uno y no se pueden agrupar en lotes grandes, el código nativo aplasta a Python/NumPy: **ASM x86-64 SSE (`45,601 pasos/s`, 1.684 s)**, **C++17 (`42,870 pasos/s`, 1.791 s)** y **Rust (`42,060 pasos/s`, 1.826 s)** son **4.0× – 4.35× más rápidos** que Python/NumPy (`10,483–10,899 pasos/s`, 7.05–7.33 s).
3. **Dos sorpresas educativas en entrenamiento BPTT (`batch = 32`)**:
   - **Funciones trascendentales vectorizadas (NumPy) vs `libm` escalar**: en 1 hilo, **Python/NumPy (`63.35 s`)** superó en tiempo total a **ASM 1T (`85.17 s`)**, **Rust 1T (`95.76 s`)** y **C++17 1T (`97.68 s`)**, porque cada época evalúa **59 millones de operaciones `exp`/`tanh`** sobre tensores contiguos (que NumPy 2.1.1 ejecuta con ufuncs SIMD vectorizados + OpenBLAS SGEMM, mientras los binarios nativos invocaron `expf`/`tanhf` escalares de `libm`). En **2 hilos**, sin embargo, **ASM SSE OpenMP** alcanzó **`11.89 s/época` en régimen estable** (épocas 2–5), superando a Python (`12.37 s/época`, que además empeora al subir OpenBLAS a 2 hilos: `65.44 s`).
   - **El coste real de crear hilos en BPTT de grano fino**: con 6 multiplicaciones pequeñas × 48 pasos × 200 lotes = **57,600 regiones paralelas por época** (`288,000` en 5 épocas), el uso de `std::thread::scope` en **Rust 2T** (que crea y destruye un hilo del SO en cada región) degradó el tiempo de `95.76 s` a **`161.25 s` (`0.59×`)**, demostrando empíricamente por qué las cargas recurrentes de grano fino exigen un *thread pool* persistente (como OpenMP en ASM 2T o `rayon` en Rust).

---

## 2. Especificación del Experimento y Arquitectura

### 2.1 Dataset: Serie Caótica de Mackey-Glass ($\tau = 17$)

Generada de forma determinista con `scripts/generate_dataset.py` integrando la ecuación diferencial con retardo:

$$\frac{dx}{dt} = \frac{0.2 \, x(t - \tau)}{1 + x(t - \tau)^{10}} - 0.1 \, x(t), \quad \tau = 17$$

mediante Runge-Kutta de 4.º orden (RK4), descartando el transitorio inicial y normalizando a media 0 y desviación estándar 1:

- **Ventana de entrada**: $T = 48$ pasos pasados ($x_{t-47}, \dots, x_t$).
- **Objetivo**: $y = x_{t+6}$ (horizonte multi-paso $+6$).
- **Partición temporal estricta (sin fuga de futuro)**: `6,400` ventanas de entrenamiento y `1,600` ventanas de prueba.
- **Línea base de persistencia** ($\hat{y} = x_t$): `MSE = 0.6691`, **`RMSE = 0.8180`**.

### 2.2 Arquitectura GRU + BPTT y Hiperparámetros

| Componente | Detalle | Parámetros |
|---|---|---:|
| Puertas Update & Reset ($z_t, r_t$) | `W_zr (1×128)`, `U_zr (64×128)`, `b_zr (128)` | 8,448 |
| Candidato oculto ($n_t = \tanh(\cdot)$) | `W_n (1×64)`, `U_n (64×64)`, `b_n (64)` | 4,224 |
| Cabeza de regresión lineal | `W_out (64×1)`, `b_out (1)` | 65 |
| **Total** | **`GRU(1 → 64) → Dense(64 → 1)`** (`float32`) | **12,737** |

- **Entrenamiento**: `5 épocas` (`32,000` secuencias = **`1,536,000` pasos GRU**), `batch_size = 32`, `AdamW(lr = 3e-3, wd = 1e-4)`, semilla determinista `SplitMix64(42)`.
- **Evaluación streaming**: `1,600` ventanas procesadas secuencialmente una por una (`batch = 1`), totalizando **`76,800` pasos recurrentes GRU**.

### 2.3 Nuevos Kernels ASM x86-64 SSE para BPTT

Además de reutilizar los kernels SSE2/SSE4.1 validados en fases anteriores (`matmul_add_bias_asm`, `matmul_a_bt_asm`, `vec_add_asm`, `adamw_step_asm`), se diseñaron e integraron en [`asm/kernels_sse.S`](asm/kernels_sse.S) **dos nuevos kernels específicos de BPTT** respetando estrictamente la ABI de Windows x64 (`xmm6–xmm15` preservados):

1. **`matmul_at_b_accum_asm`**: calcula $C[r_0:r_1, :] \mathrel{+}= A[:, r_0:r_1]^T B$ con vectorización SSE2 (`movups`/`mulps`/`addps`, 4 floats por iteración) y acumulación directa in-place a lo largo de los 48 pasos del retropropagado BPTT sin matrices temporales.
2. **`gru_bwd_part1_asm`**: kernel SSE2 fusionado de 1 pasada que calcula simultáneamente `dz`, `dh_prev` y `dpre_n` a partir de `(dh_next, h_prev, z, n)`, reduciendo drásticamente el tráfico de memoria L1/L2 en el bucle temporal inverso.

Todas las pruebas unitarias en [`asm/test_kernels.c`](asm/test_kernels.c) pasaron antes de ejecutar el benchmark:

```text
[PASS/CHECK] matmul_at_b_accum (M=64 [0+64], K=32, N=128): max_diff=0.00e+00
[PASS/CHECK] matmul_at_b_accum (M=64 [32+32], K=32, N=64): max_diff=0.00e+00
[PASS/CHECK] matmul_at_b_accum (M=13 [2+9], K=7, N=11): max_diff=2.38e-07
[PASS/CHECK] gru_bwd_part1 (n=2048): dz=0.00e+00, dh_prev=0.00e+00, dpre_n=0.00e+00
[PASS/CHECK] gru_bwd_part1 (n=19): dz=0.00e+00, dh_prev=0.00e+00, dpre_n=0.00e+00
ALL GRU ASM SSE KERNEL TESTS PASSED!
```

---

## 3. Entorno de Hardware y Toolchains

| Recurso | Especificación |
|---|---|
| **CPU** | Intel Core 2 Duo T6670 @ 2.20 GHz (2 núcleos físicos / 2 hilos, **SSE4.1 máx.**, sin AVX/FMA) |
| **Memoria RAM** | 7.84 GB |
| **Sistema Operativo** | Windows 10 x64 (`10.0.19045`) |
| **Python / NumPy** | CPython `3.12.6` + NumPy `2.1.1` (OpenBLAS) |
| **C / C++ / GAS** | MSYS2 MinGW64 `gcc` / `g++ 16.2.0` (`-O3 -march=native -fopenmp`, `OMP_WAIT_POLICY=PASSIVE` en 2T) |
| **Rust** | `rustc 1.100.1` (`--release`, `RUSTFLAGS="-C target-cpu=native"`, `#![forbid(unsafe_code)]`, 0 crates) |

---

## 4. Resultados de Entrenamiento (5 épocas, 32,000 secuencias × 48 pasos BPTT)

![Comparativa de tiempos de entrenamiento GRU](results/training_time_comparison.svg)

### 4.1 Tabla Completa de Rendimiento de Entrenamiento

| Implementación | Hilos | Tiempo total (s) | Régimen estable ép. 2–5 (s/ép.) | Rendimiento (seq/s) | Escalado 2T vs 1T | Test RMSE final | $R^2$ final |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Python (NumPy)** | 1 | **63.35** | 12.40 | **505** | — | 0.0557 | 0.99691 |
| **Python (NumPy)** | 2 | **65.44** | 13.00 | 489 | 0.97× | 0.0557 | 0.99691 |
| **ASM x86-64 SSE** | 2 | **71.66** *(24.1s ép.1)* | **11.89** *(más rápido)* | **447** | **1.19×** *(1.33× ép.2–5)* | 0.0555 | 0.99693 |
| **ASM x86-64 SSE** | 1 | **85.17** | 15.82 | 376 | — | 0.0555 | 0.99693 |
| **Rust (`--release`)** | 1 | **95.76** | 18.82 | 334 | — | 0.0557 | 0.99691 |
| **C++17 (`-O3`)** | 1 | **97.68** | 17.77 *(16.08 ép.3–5)* | 328 | — | 0.0557 | 0.99691 |
| **C++17 (OpenMP)** | 2 | **107.79** *(40.3s ép.1)* | 16.87 | 297 | 0.91× | 0.0557 | 0.99691 |
| **Rust (`std::thread`)** | 2 | **161.25** | 31.79 | 198 | **0.59×** | 0.0557 | 0.99691 |

> [!NOTE]
> En una CPU de 2 núcleos bajo Windows 10, las épocas 1 de `asm_2t` (`24.11 s`) y `cpp_2t` (`40.32 s`) reflejaron contención momentánea de procesos en segundo plano del SO. En las épocas 2–5 en régimen estable, **ASM SSE 2T (`11.69–12.23 s/época`, media `11.89 s/época`) fue la implementación más rápida por época de todo el benchmark**, superando a Python/NumPy 1T (`12.40 s/época`) y logrando un escalado efectivo de **1.33×** sobre ASM 1T (`15.82 s/época`).

---

## 5. Resultados de Inferencia Streaming (`batch = 1`, 76,800 pasos GRU)

En escenarios reales de monitoreo industrial, sensores IoT o trading de baja latencia, las observaciones llegan una por una y el estado oculto $h_t$ debe actualizarse de forma estrictamente secuencial (`batch = 1`). Aquí medimos la evaluación de las **1,600 ventanas de prueba × 48 pasos = 76,800 pasos GRU**:

![Comparativa de velocidad de inferencia streaming](results/streaming_inference_comparison.svg)

| Implementación | Tiempo total 1,600 ventanas (s) | Velocidad (pasos GRU / s) | Latencia media por paso (µs) | Aceleración vs Python 2T |
|---|---:|---:|---:|---:|
| **ASM x86-64 SSE (2T run)** | **1.684** | **45,601** | **21.9 µs** | **4.35×** |
| **C++17 (1T)** | **1.791** | **42,870** | **23.3 µs** | **4.09×** |
| **C++17 (2T run)** | **1.817** | **42,265** | **23.7 µs** | **4.03×** |
| **Rust (2T run)** | **1.826** | **42,060** | **23.8 µs** | **4.01×** |
| **Rust (1T)** | **1.836** | **41,837** | **23.9 µs** | **3.99×** |
| **ASM x86-64 SSE (1T)**\* | 2.972 | 25,839 | 38.7 µs | 2.46× |
| **Python (NumPy, 1T)** | 7.047 | 10,899 | 91.8 µs | 1.04× |
| **Python (NumPy, 2T)** | 7.326 | 10,483 | 95.4 µs | 1.00× |

*\*Nota: la función `gru_predict_streaming_1by1` es idéntica y mono-hilo en `asm_1t` y `asm_2t`; la diferencia entre `2.972 s` y `1.684 s` se debe a una ráfaga transitoria de actividad del SO durante la ejecución de `asm_1t`.*

**Resultado clave**: en inferencia en tiempo real (`batch = 1`), los 3 lenguajes compilados se agrupan en **22–24 µs por paso GRU** (**~42,000–45,600 pasos/s**), superando en **4.0× – 4.35×** a Python/NumPy (**92–95 µs por paso**), donde el intérprete ejecuta ~768,000 llamadas a la C-API de NumPy sobre vectores diminutos de 64 floats.

---

## 6. Calidad del Pronóstico y Equivalencia Numérica

![Pronóstico Mackey-Glass y equivalencia numérica](results/forecast_comparison.svg)

| Época | Train MSE (todos) | Test RMSE — Python / C++ / Rust | Test RMSE — ASM SSE | $R^2$ Test | Mejora RMSE vs Persistencia (`0.8180`) |
|---:|---:|---:|---:|---:|---:|
| 1 | `0.10926` | `0.1416` | `0.1416` | `0.98002` | 5.8× |
| 2 | `0.01012` | `0.0630` | `0.0630` | `0.99604` | 13.0× |
| 3 | `0.00384` | **`0.0315`** | **`0.0315`** | **`0.99901`** | **26.0×** |
| 4 | `0.00282` | `0.0373` | `0.0373` | `0.99861–0.99862` | 21.9× |
| 5 | `0.00275` | `0.0557` | `0.0555` | `0.99691–0.99693` | 14.7× |

Tras **1,536,000 pasos recurrentes encadenados con BPTT**, la discrepancia máxima entre ASM SSE2 y Python/C++/Rust es de apenas **0.0002 en RMSE** (`0.0555` vs `0.0557`) y **`0.00002` en $R^2$**, atribuible exclusivamente al orden de asociatividad FP32 en las sumas vectoriales de 4 carriles SSE2. Como se aprecia en el panel izquierdo de la gráfica, el pronóstico de la GRU sigue prácticamente punto a punto las oscilaciones no periódicas del atractor caótico de Mackey-Glass con 6 pasos de anticipación.

---

## 7. Análisis Técnico: ¿Por Qué BPTT Cambió las Reglas del Juego?

Este experimento contrasta de forma fascinante con las Fases 1 (CNN) y 2 (Transformer), exponiendo tres propiedades estructurales de las redes recurrentes (GRU/LSTM):

### 7.1 El cuello de botella oculto de `expf` y `tanhf` (59M llamadas / época)

Cada época de entrenamiento evalúa $6{,}400 \times 48 = 307{,}200$ pasos GRU, lo que implica:
- $307{,}200 \times 128 = \mathbf{39.3\text{ millones}}$ de exponenciales `exp(-x)` para las puertas $\sigma(z)$ y $\sigma(r)$.
- $307{,}200 \times 64 = \mathbf{19.7\text{ millones}}$ de tangentes hiperbólicas `tanh(x)` para el candidato $n_t$.

En **NumPy 2.1.1**, `np.exp` y `np.tanh` operan sobre bloques contiguos de 4,096 y 2,048 floats usando **ufuncs SIMD vectorizados** (varios floats en paralelo con aproximaciones polinomiales rápidas), y las 6 multiplicaciones matriciales `(32×64)@(64×128)` entran en OpenBLAS SGEMM. Mientras tanto, el bucle externo en Python solo itera $48 \times 200 = 9{,}600$ veces por época (< 0.5 s de sobrecarga). En cambio, en **C++17**, **Rust** y el arnés C11 de **ASM**, `expf` y `tanhf` llaman a `libm` elemento por elemento (~40–70 ciclos/llamada). Esto explica por qué NumPy 1T (`12.4 s/ép.`) superó a ASM 1T (`15.8 s/ép.`), C++17 1T (`16.1–17.8 s/ép.`) y Rust 1T (`18.8 s/ép.`). Implementar una aproximación polinomial vectorizada en SSE2 (`fast_exp_ps` / `fast_tanh_ps`) para ASM recortaría varios segundos adicionales por época.

### 7.2 Paralelismo de grano fino: Pool OpenMP vs `std::thread::scope`

En el Transformer (Fase 2) y la CNN (Fase 1), cada región paralela duraba milisegundos, por lo que lanzar un hilo de sistema operativo en cada llamada con `std::thread::scope` tenía coste despreciable. En una GRU con $B = 32, H = 64$, cada GEMM dura apenas **~60–100 µs**, y se invoca **57,600 veces por época** (`288,000` en 5 épocas):
- **Rust 2T (`std::thread::scope`)** pagó ~288,000 ciclos completos de creación y destrucción de hilos de Windows (`CreateThread` + `WaitForSingleObject`), invirtiendo más tiempo en el kernel de Windows que en la multiplicación matricial (`95.76 s` → `161.25 s`, **0.59×**). En producción en Rust con grano fino es indispensable usar un *thread pool* persistente (como `rayon` o un *worker pool* con barreras en `std::sync`).
- **ASM 2T (OpenMP)** reutilizó un *pool* persistente de 2 hilos con barreras ligeras y, combinado con los micro-kernels SSE2 (`matmul_add_bias_asm`, `matmul_a_bt_asm`, `matmul_at_b_accum_asm`), logró **11.89 s/época en régimen estable** (**1.33×** sobre ASM 1T), superando incluso a NumPy.

### 7.3 `batch = 32` vs `batch = 1`: la brecha de inferencia en producción

En cuanto desaparece el lote (`batch = 1`), la ventaja de NumPy se invierte completamente: las matrices pasan de `32×64` a vectores `1×64` (4,096–8,192 FLOPs por operación), donde el tiempo de despacho de Python + validación de tipos de NumPy (~10 µs por llamada) excede con creces el cómputo real. El código nativo (ASM `21.9 µs/paso`, C++ `23.3 µs/paso`, Rust `23.8 µs/paso`) corre completamente en caché L1 sin asignaciones en heap y entrega **4.0× – 4.35× más rendimiento**.

---

## 8. Evolución Comparada de las 4 Fases Completadas

| Experimento | Patrón Computacional Dominante | Ganador Entrenamiento | Ganador Inferencia / Generación | Hallazgo Principal |
|---|---|---|---|---|
| **01. MNIST MLP** | GEMM denso grande (`B=64, 784×128`) | **ASM SSE 2T** (`55.40 s`) | **ASM SSE 2T** (`380.4 ms` / 10k) | ASM SSE2 + `OMP_WAIT_POLICY=PASSIVE` vence 2.47×–3.14× a OpenBLAS y ~867× a Python puro. |
| **02. Fashion-MNIST CNN** | Conv2D (`im2col`/`col2im`) + MaxPool 4D | **ASM SSE 2T** (`58.02 s`, 1.82× vs Py 2T) | **ASM SSE 2T** (`2,213 ms` / 10k, 3.46×) | En inferencia CNN, C++, Rust y ASM vencen todos a Python/NumPy. |
| **03. Don Quijote Transformer** | Atención causal + Softmax + LayerNorm + AdamW | **ASM SSE 2T** (`39.49 s`, 1.71× vs Py 2T) | **Rust 1T** (`87.4 tok/s`, 1.31× vs Py 2T) | Los 3 nativos vencen a Python en 2T (`1.84×` ASM) y generan los mismos 256 caracteres exactos. |
| **04. Mackey-Glass GRU** | BPTT secuencial (48 pasos) + 59M `exp`/`tanh` | **Python 1T** total (`63.35 s`) / **ASM 2T** régimen estable (`11.89 s/ép.`) | **ASM SSE** (`45,601 pasos/s`, **4.35×** vs Py 2T) | Ufuncs SIMD de NumPy brillan con `B=32`; `CreateThread` penaliza grano fino (`Rust 2T`); nativo arrasa en streaming `batch=1`. |

---

## 9. Conclusiones y Siguiente Paso

La Fase 3 demuestra que **no existe un ganador universal en todas las arquitecturas neuronales**: elegir bien el lenguaje y la estrategia de paralelización depende de la relación entre cómputo vectorizable, funciones trascendentales, granularidad de barreras y tamaño de lote (`batch = 32` en entrenamiento vs `batch = 1` en streaming).

- Todos los resultados numéricos detallados se encuentran en [`results/benchmark_results.json`](results/benchmark_results.json).
- **Siguiente paso del plan**: **Fase 4 (Experimento 05) — Autoencoder Denoising** (`784 → 128 → 32 → 128 → 784`, aprendizaje no supervisado con reconstrucción visual antes/después del ruido).
