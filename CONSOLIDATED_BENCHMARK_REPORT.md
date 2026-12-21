# Redes Neuronales Desde Cero: Python vs C++17 vs Rust vs Ensamblador x86-64 SSE

**Informe Consolidado de los 5 Experimentos de Benchmark del Proyecto `NN_test`**  
*Cinco arquitecturas fundamentales de Deep Learning implementadas sin frameworks (sin PyTorch ni TensorFlow), medidas y comparadas en 1 y 2 hilos sobre el mismo hardware.*

---

## 1. ¿De Qué Trata Este Proyecto? (Premisa y Propósito)

En la inteligencia artificial moderna casi todo el mundo entrena redes neuronales llamando a unas pocas líneas de PyTorch o TensorFlow. Eso oculta qué ocurre realmente bajo el capó: millones de multiplicaciones matriciales, movimientos de memoria entre la RAM y la caché del procesador, funciones matemáticas costosas como exponenciales y tangentes hiperbólicas, y la coordinación entre núcleos de CPU.

El proyecto **`NN_test`** nació con una pregunta directa y exigente:

> **¿Qué ocurre si diseñamos e implementamos desde cero las cinco familias principales de redes neuronales —un Perceptrón Multicapa (MLP), una Red Convolucional (CNN), un Mini-Transformer estilo GPT-2, una Red Recurrente (GRU) y un Autoencoder Denoising— y programamos exactamente las mismas matemáticas en cuatro niveles de abstracción distintos: Python (puro y con NumPy), C++17, Rust seguro y Ensamblador x86-64 SSE a mano?**

Para que la comparación no fuese un ejercicio teórico sino una medición real y justa, se aplicaron cuatro reglas estrictas en todos los experimentos:

1. **Cero frameworks de Deep Learning**: nada de PyTorch, TensorFlow, ONNX ni librerías de álgebra lineal externas en C++, Rust o ASM (en Python se usó NumPy como referencia realista de la industria, además de medir Python puro en el Experimento 01 para cuantificar el coste real del intérprete).
2. **Equivalencia matemática verificable**: todas las implementaciones de cada experimento comparten los mismos pesos iniciales, el mismo generador pseudoaleatorio determinista (`SplitMix64`, semilla `42`), el mismo algoritmo de mezcla de datos (`Fisher-Yates`), la misma precisión (`float32`) y los mismos hiperparámetros. Si una versión corre más rápido, es porque ejecuta mejor el código, nunca porque tome atajos matemáticos.
3. **Mismo hardware modesto y revelador**: todo se ejecutó en un único equipo real con procesador **Intel® Core™2 Duo T6670 @ 2.20 GHz** (2 núcleos físicos, instrucciones vectoriales hasta **SSE4.1**, sin AVX/AVX2/FMA y solo **2 MB de caché L2 compartida**). Un procesador con recursos limitados actúa como un microscopio: amplifica cada fallo de caché, cada copia innecesaria en memoria y cada ineficiencia de paralelización que un servidor moderno con 64 núcleos disimularía.
4. **Doble escenario de uso**: se midió tanto el **entrenamiento por lotes** (donde el paralelismo de datos suele ayudar a NumPy/OpenBLAS) como la **inferencia o generación en tiempo real** (incluyendo casos `batch = 1`, donde las entradas llegan una a una y el coste del intérprete queda al descubierto).

---

## 2. El Laboratorio: Hardware, Software y Metodología

### Tabla 1 — Entorno de Hardware y Compiladores (común a los 5 experimentos)

| Componente | Especificación Exacta | Relevancia para el Rendimiento |
|---|---|---|
| **Procesador (CPU)** | Intel® Core™2 Duo T6670 @ 2.20 GHz | 2 núcleos físicos / 2 hilos. Máximo conjunto SIMD: **SSE4.1** (registros de 128 bits = 4 `float32` por instrucción; **sin AVX ni FMA**). |
| **Jerarquía de caché** | 32 KB L1 datos / núcleo · **2 MB L2 compartida** | Cualquier estructura de trabajo superior a 2 MB (como buffers `im2col` grandes o estados de AdamW) desborda al bus de memoria RAM. |
| **Memoria RAM** | 7.84 GB | Suficiente para mantener todos los datasets en memoria sin paginación a disco. |
| **Sistema Operativo** | Windows 10 x64 (`10.0.19045`) | Planificador estándar de escritorio; introduce una interacción crítica con OpenMP (`OMP_WAIT_POLICY=ACTIVE` vs `PASSIVE`) y costes reales de creación de hilos (`CreateThread`). |
| **Python + NumPy** | CPython `3.12.6` + NumPy `2.1.1` (OpenBLAS) | Referencia estándar en ciencia de datos. En operaciones vectoriales delega en OpenBLAS (ensamblador altamente optimizado) y ufuncs SIMD en C. |
| **C++17** | MSYS2 MinGW64 `g++ 16.2.0` (`-O3 -march=native -std=c++17 -fopenmp`) | Código nativo sin librerías externas; usa bucles `i-k-j` con `#pragma omp simd` y paralelización OpenMP. |
| **Rust** | MSYS2 MinGW64 `rustc 1.100.1` (`--release`, `-C target-cpu=native`) | **100% Rust seguro** (`#![forbid(unsafe_code)]`) y **0 crates externos**. Paralelismo mediante `std::thread::scope` de la biblioteca estándar. |
| **ASM x86-64 SSE** | GNU Assembler (`binutils 2.47`, sintaxis Intel) + arnés mínimo C11 (`gcc 16.2.0 -O3 -fopenmp`) | Micro-kernels críticos escritos a mano en ensamblador (ABI Windows x64, preservando `xmm6–xmm15`), validados previamente mediante pruebas unitarias automatizadas (`test_kernels.c`). |

### Tabla 2 — Controles de Rigor Científico y Reproducibilidad

| Control Metodológico | Implementación Compartida en los 4 Lenguajes | Por Qué Importa |
|---|---|---|
| **Generador aleatorio (PRNG)** | `SplitMix64` idéntico bit a bit (`seed = 42`) | Garantiza que Python, C++, Rust y ASM inicialicen exactamente los mismos pesos y reciban los mini-batches en el mismo orden. |
| **Inicialización de pesos** | Transformada de Box-Muller exacta (He Normal para ReLU/GELU, Xavier Normal para Softmax/Sigmoid) | Evita sesgos de convergencia entre implementaciones. |
| **Aritmética** | `float32` en tensores y pesos; `float64` en acumuladores de métricas (loss, MSE, PSNR) | Refleja el estándar de entrenamiento en CPU y permite aislar diferencias de redondeo (`~1e-7`) de errores de programación. |
| **Pruebas unitarias ASM** | Suite `test_kernels.c` ejecutada antes de cada benchmark | Verifica cada kernel SSE contra una referencia escalar en dimensiones alineadas, impares/primas y punteros desalineados. |
| **Política OpenMP en 2 hilos** | `OMP_WAIT_POLICY=PASSIVE` (descubierta en Exp. 01 y aplicada en adelante) | Evita que el *spin-wait* activo de `libgomp` sature los 2 núcleos y pelee con Windows, lo que llegó a provocar pausas de +34 s en el Exp. 01. |
| **Transparencia ante ruido del SO** | Se reportan siempre los tiempos medidos tal cual, anotando picos térmicos o del SO | En un portátil real bajo Windows, el throttling térmico y procesos en segundo plano existen; documentarlos añade rigor honesto. |

---

## 3. Panorama General de los 5 Experimentos

El repositorio recorre de forma progresiva cinco paradigmas distintos del aprendizaje profundo, elegidos deliberadamente porque cada uno estresa una parte distinta del ordenador:

### Tabla 3 — Mapa Arquitectónico de las 5 Fases

| Exp. | Fase | Arquitectura y Dataset | Tarea y Paradigma | Parámetros | Optimizador y Lote | Patrón Computacional Dominante | Calidad / Métrica Alcanzada |
|---|---|---|---|---:|---|---|---|
| **01** | Base | **MLP** (`784→128→64→10`) sobre **MNIST** (`60k` train / `10k` test) | Clasificación supervisada de dígitos manuscritos | 109,386 | SGD + Momentum (`B=64`, 5 ép., `300k` imgs) | Multiplicaciones matriciales densas grandes (**GEMM**) | **97.40% – 97.69%** precisión en test |
| **02** | Fase 1 | **CNN** (`Conv 5×5 → Pool → Conv 3×3 → Pool → FC`) sobre **Fashion-MNIST** (`20k` train / `10k` test) | Visión por computador supervisada (10 prendas) | 27,690 | SGD + Momentum (`B=32`, 3 ép., `60k` imgs) | Tensores 4D NHWC, `im2col`/`col2im`, `MaxPool2D` y GEMMs "altos y estrechos" | **83.50% – 84.59%** precisión en test (en solo 3 ép.) |
| **03** | Fase 2 | **Mini-Transformer GPT** (2 capas, 4 cabezas, $D=64$, $T=64$) sobre ***Don Quijote*** (`200k` chars, $V=65$) | Modelado generativo de lenguaje carácter a carácter | 112,577 | AdamW (`B=16`, 150 pasos, `153.6k` tokens) | Multi-Head Causal Self-Attention, Softmax, LayerNorm, GELU y generación autoregresiva | Val Loss **`4.1910 → 2.2921`**; **256 caracteres idénticos** en los 4 lenguajes |
| **04** | Fase 3 | **GRU + BPTT** (`GRU(1→64) → Dense(1)`) sobre **Mackey-Glass** caótico ($\tau=17$, $T=48$, horizonte $+6$) | Pronóstico secuencial de sistemas dinámicos caóticos | 12,737 | AdamW (`B=32`, 5 ép., `1.536M` pasos GRU) | 48 pasos secuenciales de BPTT, **59M llamadas `exp`/`tanh`/época** y streaming `B=1` | Mejor **RMSE `0.0315`** ($R^2=0.99901$, **26×** mejor que persistencia `0.8180`); final `0.0555–0.0557` |
| **05** | Fase 4 | **Autoencoder Denoising** (`784→128→32→128→784`) sobre **Fashion-MNIST** con ruido ($\sigma=0.35$) | Reconstrucción visual **no supervisada** y compresión 24.5× | 209,968 | AdamW (`B=64`, 8 ép., `160k` imgs) | GEMMs simétricos grandes (`784×128`), estado AdamW de `3.36 MB` (> caché L2) y Sigmoid | **PSNR `11.65 → 17.17 dB`** (**+5.52 dB**); MSE reducido **3.57×** (`0.06842 → 0.01917`) |

### Tabla 4 — Esfuerzo de Ingeniería: Líneas de Código (LOC) por Experimento y Lenguaje

Una pregunta clave en divulgación es cuánto código hace falta escribir para conseguir cada ganancia de velocidad:

| Experimento | Python (NumPy) | C++17 (0 deps) | Rust seguro (0 crates) | ASM `.S` (acumulado)* | Arnés C11 + `.h` | Tests ASM (`test_kernels.c`) |
|---|---:|---:|---:|---:|---:|---:|
| **01. MNIST MLP** | 513 *(incl. Py puro)* | 635 | 806 | 1,253 | 695 | 219 |
| **02. Fashion-MNIST CNN** | 402 | 709 | 811 | 1,540 | 698 | 141 |
| **03. Mini-Transformer** | 533 | 818 | 916 | 1,613 | 846 | 142 |
| **04. Mackey-Glass GRU** | 377 | 561 | 586 | 2,088 | 601 | 73 |
| **05. Autoencoder Denoising** | 310 | 492 | 554 | 2,327 | 503 | 107 |
| **Promedio por experimento** | **427 LOC** | **643 LOC** | **735 LOC** | **1,764 LOC** | **669 LOC** | **136 LOC** |

*\*Nota: la biblioteca `kernels_sse.S` fue acumulativa —cada experimento reutilizó los micro-kernels GEMM/AdamW ya probados de los anteriores y añadió únicamente los kernels nuevos necesarios para esa arquitectura (~73 a ~475 líneas nuevas por fase).*

**Lectura divulgativa de la Tabla 4**: escribir una red neuronal desde cero en **C++17** o **Rust** requiere apenas **1.5× a 1.7×** más líneas que en Python/NumPy (sin frameworks). Dar el salto a **ASM x86-64 SSE** exige entre **4× y 6×** más código (incluyendo arnés C11 y pruebas unitarias) más un control riguroso de registros y convenciones de llamada (ABI).

---

## 4. Gran Cuadro Consolidado de Resultados (Los 5 Benchmarks Cara a Cara)

### Tabla 5 — Entrenamiento en 1 Hilo (Single-Thread): Tiempo Total en Segundos (menor es mejor)

Entre paréntesis se muestra el factor respecto a la implementación más rápida en 1 hilo de ese experimento (`1.00×` = ganador 1T):

| Experimento | ASM x86-64 SSE (1T) | Python / NumPy (1T) | C++17 `-O3` (1T) | Rust `--release` (1T) | Ganador 1T |
|---|---|---|---|---|---|
| **01. MNIST MLP** (5 ép., `300k` imgs) | **70.42 s (1.00×)** | 174.06 s (2.47×) | 250.43 s (3.56×) | 265.25 s (3.77×) | **ASM SSE** *(Py puro: ~48,020 s = 682×)* |
| **02. Fashion-MNIST CNN** (3 ép., `60k` imgs) | 139.41 s\* *(mejor ép. **25.20 s**)* | **88.81 s (1.00×)** *(mejor ép. 28.02 s)* | 102.96 s (1.16×) | 113.85 s (1.28×) | **Python/NumPy** total / **ASM** mejor época |
| **03. Don Quijote Transformer** (150 pasos) | 72.73 s (1.11×) | **65.67 s (1.00×)** | 98.89 s (1.51×) | 95.66 s (1.46×) | **Python/NumPy** *(ASM a 1.11×; Rust > C++)* |
| **04. Mackey-Glass GRU** (5 ép., `32k` secs) | 85.17 s (1.34×) | **63.35 s (1.00×)** | 97.68 s (1.54×) | 95.76 s (1.51×) | **Python/NumPy** *(59M `exp`/`tanh` SIMD/ép.)* |
| **05. Autoencoder Denoising** (8 ép., `160k` imgs) | **111.13 s (1.00×)** | 112.23 s (1.01×) | 146.16 s (1.32×) | 140.75 s (1.27×) | **ASM SSE** *(empate técnico con OpenBLAS)* |

*\*En Exp. 02 `asm_1t`, las épocas 1 y 2 sufrieron interferencia puntual del SO (`67.68 s` y `46.53 s`), mientras que la época 3 libre de interferencia marcó `25.20 s`, más rápida que la mejor época de Python (`28.02 s`).*

### Tabla 6 — Entrenamiento en 2 Hilos (Multi-Thread): Tiempo Total y Escalado (`2T vs 1T`)

| Experimento | ASM SSE OpenMP (2T) | C++17 OpenMP (2T) | Rust `std::thread` (2T) | Python OpenBLAS (2T) | Ganador Absoluto (2T) |
|---|---|---|---|---|---|
| **01. MNIST MLP** | **55.40 s** *(1.27×)* | 198.47 s *(1.26×)* | 288.46 s *(0.92×)* | 244.58 s\*\* *(0.71×)* | **ASM SSE 2T** (3.58× vs C++, 4.41× vs Py 2T) |
| **02. Fashion-MNIST CNN** | **58.02 s** *(~1.58× ép. limpias)* | 94.74 s *(1.09×)* | 113.46 s *(1.00×)* | 105.68 s *(0.84×)* | **ASM SSE 2T** (1.63× vs C++, 1.82× vs Py 2T) |
| **03. Don Quijote Transformer** | **39.49 s** *(**1.84×**)* | 58.18 s *(**1.70×**)* | 65.51 s *(**1.46×**)* | 67.64 s *(0.97×)* | **ASM SSE 2T** (todos los nativos vencen a Py) |
| **04. Mackey-Glass GRU** | 71.66 s *(1.19×; **11.89 s/ép.** ép. 2–5)* | 107.79 s *(0.91×)* | 161.25 s *(**0.59×**)* | **65.44 s** *(0.97×)* | **Python 1T/2T** total / **ASM 2T** régimen estable |
| **05. Autoencoder Denoising** | **94.03 s** *(1.18×)* | 149.68 s *(0.98×)* | 137.12 s *(1.03×)* | 109.26 s *(1.03×)* | **ASM SSE 2T** (1.16× vs Py 2T, 1.46× vs Rust) |

*\*\*En Exp. 01 `python_2t`, la época 1 sufrió un pico de contención de Windows (`131.81 s`); en épocas 2–5 su mediana fue `30.93 s/ép.`*

### Tabla 7 — Inferencia y Generación en Tiempo Real (mayor velocidad / menor latencia es mejor)

Aquí es donde la brecha entre código interpretado y código compilado se vuelve más nítida, especialmente cuando el tamaño de lote baja a **`batch = 1`**:

| Experimento | Escenario Medido | ASM SSE | C++17 | Rust | Python (NumPy) | Ganador y Ventaja sobre Python |
|---|---|---|---|---|---|---|
| **01. MNIST MLP** | Inferencia `10,000` imgs (por lotes) | **380.4 ms** *(2T: 26,289 img/s)* · 563.3 ms (1T) | 1,720.5 ms (2T) · 3,245.6 ms (1T) | 3,547.8 ms (1T) · 3,641.8 ms (2T) | 903.5 ms (2T) · 904.1 ms (1T) | **ASM SSE 2T** (**2.38×** sobre NumPy) |
| **02. Fashion-MNIST CNN** | Inferencia `10,000` imgs (por lotes) | **2,213.0 ms** *(2T: 4,519 img/s)* · 4,709.8 ms (1T) | 4,602.8 ms (2T) · 4,798.8 ms (1T) | 4,726.7 ms (1T) · 5,357.6 ms (2T) | 6,605.2 ms (1T) · 7,650.2 ms (2T) | **ASM SSE 2T** (**3.46×** vs Py 2T; los 3 nativos vencen a Py) |
| **03. Don Quijote Transformer** | Generación autoregresiva `256` tokens (`batch = 1`) | 82.9 tok/s (1T) · 79.5 tok/s (2T) | 80.1 tok/s (2T) · 24.6\* (1T) | **87.4 tok/s** (1T) · 73.1 tok/s (2T) | 77.2 tok/s (1T) · 66.7 tok/s (2T) | **Rust 1T** (**1.31×** vs Py 2T; **1.13×** vs Py 1T) |
| **04. Mackey-Glass GRU** | Streaming tiempo real `1,600 × 48 = 76,800` pasos (`batch = 1`) | **45,601 pasos/s** *(21.9 µs/paso)* | **42,870 pasos/s** *(23.3 µs/paso)* | **42,060 pasos/s** *(23.8 µs/paso)* | 10,899 pasos/s (1T) · 10,483 pasos/s (2T) | **ASM SSE** (**4.35×** vs Py 2T; todos los nativos ≥ **4.0×**) |
| **05. Autoencoder Denoising** | Denoising 1 a 1 de `1,000` imgs (`batch = 1`) | **4,778 img/s** *(209 µs/img)* | 4,475 img/s *(223 µs/img)* | 4,021 img/s *(249 µs/img)* | 2,128 img/s (1T) · 1,511 img/s (2T) | **ASM SSE** (**3.16×** vs Py 2T; **2.25×** vs Py 1T) |

### Tabla 8 — Verificación de Equivalencia Matemática Across los 4 Lenguajes

| Experimento | Métrica Principal | Python (NumPy) | C++17 | Rust | ASM x86-64 SSE | Dispersión Máxima Observada |
|---|---|---|---|---|---|---|
| **01. MNIST MLP** | Precisión Test (`10k` imgs) | 97.69% | 97.40% | 97.40% | 97.51% | 0.29 pp (C++ y Rust idénticos al 8.º decimal) |
| **02. Fashion-MNIST CNN** | Precisión Test (`10k` imgs) | 83.50% – 84.31% | 84.59% | 84.59% | 83.70% | ~1.09 pp (cambios de empate `MaxPool` por redondeo `1e-7`) |
| **03. Don Quijote Transformer** | Validation Loss + 256 chars generados | `2.2922` | `2.2922` | `2.2922` | `2.2921` | **`0.000015`** y **100% de los 256 caracteres idénticos** |
| **04. Mackey-Glass GRU** | Test RMSE final / $R^2$ (Mejor ép. 3) | `0.0557` / `0.99691` (`0.0315`) | `0.0557` / `0.99691` (`0.0315`) | `0.0557` / `0.99691` (`0.0315`) | `0.0555` / `0.99693` (`0.0315`) | `0.0002` RMSE tras **1.536 millones de pasos BPTT** |
| **05. Autoencoder Denoising** | Test MSE / PSNR (dB) | `0.01917` / `17.17 dB` | `0.01933` / `17.14 dB` | `0.01922` / `17.16 dB` | `0.01919` / `17.17 dB` | `0.00016` MSE / `0.03 dB` PSNR |

---

## 5. Crónica Detallada: Qué Ocurrió en Cada Experimento y Por Qué

### 5.1 Experimento 01 (Fase 0): MNIST MLP — El Duelo del Álgebra Lineal Densa

**La pregunta**: ¿Qué tan rápido se entrena una red clásica de reconocimiento de dígitos manuscritos (`784 → 128 → 64 → 10`, 109,386 parámetros, ~136 GFLOPs en 5 épocas) cuando bajamos desde Python puro hasta Ensamblador?

**Lo que descubrimos**:
- **El abismo de Python puro**: sin NumPy, ejecutar bucles anidados sobre listas de Python procesó apenas **6.25 imágenes por segundo** (`30.73 s` para solo 192 imágenes, lo que equivale a **~13.3 horas** para completar 5 épocas). En el mismo equipo, **ASM x86-64 SSE en 2 hilos** terminó las 5 épocas en **55.40 segundos** (**~867 veces más rápido**).
- **Por qué NumPy (174 s) venció a C++17 (250 s) y Rust (265 s) en 1 hilo**: un mito frecuente es pensar que "cualquier código en C++ o Rust es automáticamente más rápido que Python". En este experimento demostramos lo contrario: los bucles `i-k-j` limpios escritos en C++17 y Rust, aunque auto-vectorizados por GCC y LLVM, actualizan una sola fila a la vez y releen la matriz `B` de caché constantemente. En cambio, cuando Python escribe `X @ W1`, delega el trabajo pesado en **OpenBLAS**, una biblioteca cuyos micro-kernels fueron escritos a mano en ensamblador durante décadas.
- **Cómo vencimos incluso a OpenBLAS con nuestro propio ASM (`70.42 s` en 1T, `55.40 s` en 2T)**: al escribir micro-kernels **`4×8` en SSE2** que mantienen 32 acumuladores `float32` simultáneamente dentro de los registros `xmm8..xmm15` del procesador, eliminamos el 100% de las lecturas/escrituras intermedias de la matriz de salida `C` y redujimos 4× las lecturas de `B`. Además, al trabajar con buffers pre-asignados *in-place* (sin las copias temporales que crea NumPy en cada mini-batch), superamos a OpenBLAS en **2.47× en 1 hilo** y **3.14× en 2 hilos**.
- **Dos hallazgos de ingeniería inesperados**:
  1. En C++, poner `#pragma omp parallel for` directamente encima del bucle `i-k-j` hizo que GCC perdiera la optimización `__restrict`, desplomando el rendimiento a `221.7 s/época`; extraer la función `axpy_row` con `#pragma omp simd` aceleró C++ en **3.1×** (`~50 s/época`).
  2. En ASM con 2 hilos bajo Windows, la configuración por defecto de OpenMP (`OMP_WAIT_POLICY=ACTIVE`) hacía que los hilos quemasen CPU esperando en barreras (*spin-wait*) mientras competían con el sistema operativo (`89.69 s`). Cambiar a **`OMP_WAIT_POLICY=PASSIVE`** bajó el tiempo a **`55.40 s`** (mejor época: `7.99 s`).

#### Tabla 9 — Experimento 01 (MNIST MLP): Resultados Completos (5 épocas, 300,000 imágenes)

| Implementación | Hilos | Carga IDX (s) | Init Pesos (ms) | Entrenamiento (s) | Promedio / Época (s) | Throughput (img/s) | Inferencia 10k (ms) | Precisión Test |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Python puro (sin NumPy)**\* | 1 | 3.31 | 3,001.8 | ~48,019.6\* | ~9,603.9\* | 6.2 | — | — |
| **ASM x86-64 SSE (OpenMP)** | 2 | **0.73** | 13.2 | **55.40** | **11.08** | **5,415** | **380.4** | 97.51% |
| **ASM x86-64 SSE (GAS)** | 1 | 1.41 | 19.3 | **70.42** | **14.08** | **4,260** | **563.3** | 97.51% |
| **Python (NumPy / OpenBLAS)** | 1 | 3.31 | 3,001.8 | 174.06 | 34.81 | 1,724 | 904.1 | **97.69%** |
| **C++17 (OpenMP)** | 2 | 2.20 | **11.3** | 198.47 | 39.69 | 1,512 | 1,720.5 | 97.40% |
| **Python (NumPy / OpenBLAS)** | 2 | 7.75 | 9,050.0 | 244.58 | 48.92 | 1,227 | 903.5 | **97.69%** |
| **C++17 (`-O3`)** | 1 | 9.00 | 12.2 | 250.43 | 50.09 | 1,198 | 3,245.6 | 97.40% |
| **Rust (`--release`)** | 1 | 1.77 | 72.4 | 265.25 | 53.05 | 1,131 | 3,547.8 | 97.40% |
| **Rust (`std::thread::scope`)** | 2 | 2.05 | 148.5 | 288.46 | 57.69 | 1,040 | 3,641.8 | 97.40% |

*\*Extrapolado linealmente desde la medición directa de 192 imágenes en 30.733 s.*

---

### 5.2 Experimento 02 (Fase 1): Fashion-MNIST CNN — Cuando las Imágenes Rompen el Hechizo de NumPy

**La pregunta**: En visión por computador real no basta con capas densas; hacen falta convoluciones 2D (`im2col` / `col2im`) y reducción espacial (`MaxPool2D` con índices `argmax`). ¿Sigue protegiendo OpenBLAS a Python cuando el algoritmo se complica?

**Lo que descubrimos**:
- **Inversión histórica en inferencia**: mientras que en el MLP (Exp. 01) NumPy era `3.6×` más rápido que C++ y Rust en inferencia, en la CNN **Python/NumPy quedó último absoluto** (`6,605 ms` en 1T y `7,650 ms` en 2T). **Todos** los lenguajes compilados lo derrotaron con facilidad: **ASM 2T (`2,213 ms`, 3.46× más rápido)**, **C++ 2T (`4,603 ms`)**, **ASM 1T (`4,710 ms`)**, **Rust 1T (`4,727 ms`)** y **C++ 1T (`4,799 ms`)**. ¿La razón? NumPy no tiene operadores nativos de convolución ni pooling, así que obliga a crear vistas con `sliding_window_view`, copias contiguas temporales y búsquedas indexadas que saturan la RAM.
- **Matrices "altas y estrechas"**: en `Conv1` (`18,432 × 25 × 8`) y `Conv2` (`3,200 × 72 × 16`), las matrices tienen apenas 8 y 16 columnas. OpenBLAS en 2 hilos no sabe dividir bien matrices tan estrechas y **empeoró un 19%** (`88.81 s → 105.68 s`). En cambio, OpenMP en ASM repartiendo bloques de filas e imágenes, apoyado en los nuevos kernels SSE `maxpool2x2_forward_c4_asm` (*branchless* con `cmpltps` + `packuswb`) y `col2im_3x3_c8_accum_asm`, arrasó en **`58.02 s`** (mejor época **`16.01 s`**).
- **Tamaño de lote calculado para la caché L2**: se eligió `batch_size = 32` precisamente para que el buffer `im2col` de la primera convolución (`1.84 MB`) cupiera entero dentro de la **caché L2 de 2 MB** del Core 2 Duo.

#### Tabla 10 — Experimento 02 (Fashion-MNIST CNN): Resultados Completos (3 épocas, 60,000 imágenes, 27,690 params)

| Implementación | Hilos | Entrenamiento (s) | Mejor Época (s) | Throughput (img/s) | Inferencia 10k (ms) | Inferencia (img/s) | Test Loss | Precisión Test |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **ASM x86-64 SSE (OpenMP)** | **2** | **58.02** | **16.01** | **1,034** | **2,213.0** | **4,519** | 0.4341 | 83.70% |
| **Python (NumPy / OpenBLAS)** | 1 | 88.81 | 28.02 | 676 | 6,605.2 | 1,514 | 0.4658 | 83.50% |
| **C++17 (OpenMP)** | 2 | 94.74 | 30.72 | 633 | 4,602.8 | 2,173 | 0.4180 | **84.59%** |
| **C++17 (`-O3`)** | 1 | 102.96 | 33.67 | 583 | 4,798.8 | 2,084 | 0.4180 | **84.59%** |
| **Python (NumPy / OpenBLAS)** | 2 | 105.68 | 35.09 | 568 | 7,650.2 | 1,307 | 0.4257 | 84.31% |
| **Rust (`std::thread::scope`)** | 2 | 113.46 | 32.24 | 529 | 5,357.6 | 1,867 | 0.4180 | **84.59%** |
| **Rust (`--release`)** | 1 | 113.85 | 35.71 | 527 | 4,726.7 | 2,116 | 0.4180 | **84.59%** |
| **ASM x86-64 SSE (GAS)**\* | 1 | 139.41\* | **25.20** | 430\* | 4,709.8 | 2,123 | 0.4341 | 83.70% |

*\*Épocas 1 y 2 con interferencia del SO (`67.68 s` y `46.53 s`); época 3 limpia: `25.20 s` (la mejor época 1T de todo el experimento).*

---

### 5.3 Experimento 03 (Fase 2): Mini-Transformer (*Don Quijote*) — Un Micro-GPT desde Cero

**La pregunta**: ¿Podemos implementar todos los ladrillos de un LLM moderno —Embeddings, Pre-LayerNorm, Multi-Head Causal Self-Attention con 4 cabezas, GELU, conexiones residuales y AdamW— en 4 lenguajes distintos y comprobar si escalan al generar texto en español?

**Lo que descubrimos**:
- **Paridad matemática asombrosa**: entrenando 150 pasos AdamW (`153,600` tokens de *Don Quijote de la Mancha*), la pérdida de validación cayó desde `4.1910` ($\approx \ln 65$) hasta **`2.2921 – 2.2922`** en las 8 ejecuciones (dispersión máxima de `0.000015`). Al pedirles generar **256 caracteres** tras el prompt *"En un lugar de la Mancha, de cuyo nombre"*, **Python, C++17, Rust y ASM SSE generaron exactamente la misma cadena de 256 caracteres, letra por letra**, incluyendo tildes (`sí`) y puntuación.
- **El mejor escalado multi-hilo de todo el proyecto**: un Transformer tiene `B × T = 1,024` filas en sus proyecciones lineales y `B × H = 64` cabezas de atención independientes. Esa paralelización de grano grueso permitió que en 2 núcleos físicos **ASM escalara `1.84×`** (`72.73 s → 39.49 s`), **C++17 escalara `1.70×`** (`98.89 s → 58.18 s`) y **Rust escalara `1.46×`** (`95.66 s → 65.51 s`), venciendo **los tres** a Python/NumPy 2T (`67.64 s`, que empeoró `0.97×`).
- **Victoria sorpresa de Rust en generación autoregresiva**: al generar texto token a token (`batch = 1`), no existe paralelismo de lote y las matrices son pequeñas (`64×64`, `64×256`). **Rust 1T (`87.4 tok/s`)** venció a ASM 1T (`82.9 tok/s`), C++ 2T (`80.1 tok/s`) y Python (`77.2 tok/s` en 1T y `66.7 tok/s` en 2T), aprovechando la sobresaliente auto-vectorización SSE de LLVM sobre bloques pequeños sin ningún coste de sincronización de hilos.

#### Tabla 11 — Experimento 03 (Mini-Transformer *Don Quijote*): Resultados Completos (150 pasos, 112,577 params)

| Implementación | Hilos | Entrenamiento (s) | Escalado 2T/1T | Throughput (tok/s) | Gen 256 tok (s) | Velocidad Gen (tok/s) | Val Loss Final |
|---|---:|---:|---:|---:|---:|---:|---:|
| **ASM x86-64 SSE (OpenMP)** | **2** | **39.49** | **1.84×** | **3,889** | 3.220 | 79.5 | **2.2921** |
| **C++17 (OpenMP)** | 2 | 58.18 | **1.70×** | 2,640 | 3.197 | 80.1 | 2.2922 |
| **Rust (`std::thread::scope`)** | 2 | 65.51 | **1.46×** | 2,345 | 3.500 | 73.1 | 2.2922 |
| **Python (NumPy / OpenBLAS)** | 1 | 65.67 | — | 2,339 | 3.318 | 77.2 | 2.2922 |
| **Python (NumPy / OpenBLAS)** | 2 | 67.64 | 0.97× | 2,271 | 3.837 | 66.7 | 2.2922 |
| **ASM x86-64 SSE (GAS)** | 1 | 72.73 | — | 2,112 | 3.089 | 82.9 | **2.2921** |
| **Rust (`--release`)** | 1 | 95.66 | — | 1,606 | **2.929** | **87.4** | 2.2922 |
| **C++17 (`-O3`)** | 1 | 98.89 | — | 1,553 | 10.421\* | 24.6\* | 2.2922 |

*\*Pausa puntual de Windows durante el bucle de generación en `cpp_1t`; en `cpp_2t` (donde `B=1` corre en 1 hilo) C++17 registró `80.1 tok/s` (`3.197 s`).*

---

### 5.4 Experimento 04 (Fase 3): GRU + BPTT en Mackey-Glass Caótico — Las Tres Sorpresas de las Redes Recurrentes

**La pregunta**: En un sistema dinámico caótico (ecuación diferencial de Mackey-Glass, $\tau = 17$, horizonte $+6$), cada paso temporal $t$ depende estrictamente de $h_{t-1}$: no se puede paralelizar a lo largo del tiempo. ¿Qué ocurre cuando entrenamos con 48 pasos secuenciales de BPTT y luego hacemos predicción en streaming en tiempo real (`batch = 1`)?

**Lo que descubrimos — el experimento más pedagógico de toda la serie**:
1. **Pronóstico sobresaliente**: frente a la línea base de persistencia ($\hat{y} = x_t$, `RMSE = 0.8180`), la GRU de apenas 12,737 parámetros desplomó el error hasta **`RMSE = 0.0315` (`R² = 0.99901`)** en la época 3 (**26 veces menos error**) y cerró la época 5 en `0.0555–0.0557` (`R² = 0.9969`) con coincidencia de 4–5 dígitos entre los 4 lenguajes.
2. **Sorpresa 1 — Por qué Python/NumPy (`63.35 s`) ganó el entrenamiento total**: cada época evalúa **39.3 millones de exponenciales (`sigmoid`) y 19.7 millones de `tanh`** (**59 millones de operaciones trascendentales por época**). NumPy 2.1.1 ejecuta `np.exp` y `np.tanh` sobre buffers de 2,048–4,096 elementos usando **ufuncs SIMD vectorizados** (varios floats a la vez), mientras que C++, Rust y el arnés C11 de ASM llamaron a `expf`/`tanhf` escalares de `libm` (~40–70 ciclos por elemento). Aun así, en **2 hilos en régimen estable (épocas 2–5)**, **ASM SSE OpenMP (`11.89 s/época`) sí venció a Python (`12.40 s/época`)**; solo perdió el acumulado total (`71.66 s` vs `63.35 s`) por un pico de `24.11 s` en su época 1.
3. **Sorpresa 2 — El colapso de crear 288,000 hilos (`Rust 2T = 161.25 s`, `0.59×`)**: en BPTT hay 6 matrices diminutas (`32×64`) × 48 pasos × 200 lotes = **57,600 regiones paralelas por época** (`288,000` en 5 épocas). Cada GEMM duraba solo ~60–100 µs, menos que lo que tarda Windows en crear y destruir un hilo (`CreateThread`, ~200–400 µs). Usar `std::thread::scope` sin *thread pool* persistente fue como contratar y despedir a un ayudante para apretar cada tornillo individual. OpenMP en ASM, al reutilizar un pool persistente, logró escalar `1.33×` en épocas estables.
4. **Sorpresa 3 — Revancha brutal en streaming `batch = 1` (`76,800` pasos GRU)**: en cuanto desaparece el lote, el código nativo aplasta a Python por **4.0× – 4.35×**: **ASM (`45,601 pasos/s`, 21.9 µs/paso)**, **C++17 (`42,870 pasos/s`)** y **Rust (`42,060 pasos/s`)** frente a Python (`10,483–10,899 pasos/s`, ~92–95 µs/paso).

#### Tabla 12 — Experimento 04 (Mackey-Glass GRU + BPTT): Entrenamiento y Streaming (5 épocas, 12,737 params)

| Implementación | Hilos | Entrenamiento Total (s) | Régimen Estable Ép. 2–5 (s/ép.) | Escalado 2T/1T | Streaming `B=1` 76.8k pasos (s) | Velocidad Streaming (pasos/s) | Latencia / Paso (µs) | Test RMSE Final |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Python (NumPy)** | 1 | **63.35** | 12.40 | — | 7.047 | 10,899 | 91.8 | 0.0557 |
| **Python (NumPy)** | 2 | 65.44 | 13.00 | 0.97× | 7.326 | 10,483 | 95.4 | 0.0557 |
| **ASM x86-64 SSE (OpenMP)** | 2 | 71.66 | **11.89** *(más rápido)* | **1.19×** *(1.33× est.)* | **1.684** | **45,601 (4.35×)** | **21.9** | 0.0555 |
| **ASM x86-64 SSE (GAS)** | 1 | 85.17 | 15.82 | — | 2.972\* | 25,839\* | 38.7\* | 0.0555 |
| **Rust (`--release`)** | 1 | 95.76 | 18.82 | — | 1.836 | 41,837 (3.99×) | 23.9 | 0.0557 |
| **C++17 (`-O3`)** | 1 | 97.68 | 17.77 | — | **1.791** | **42,870 (4.09×)** | **23.3** | 0.0557 |
| **C++17 (OpenMP)** | 2 | 107.79 | 16.87 | 0.91× | 1.817 | 42,265 (4.03×) | 23.7 | 0.0557 |
| **Rust (`std::thread`)** | 2 | 161.25 | 31.79 | **0.59×** | 1.826 | 42,060 (4.01×) | 23.8 | 0.0557 |

*\*La función de streaming `batch=1` es mono-hilo e idéntica en `asm_1t` y `asm_2t`; la corrida `asm_1t` sufrió una breve ráfaga del SO durante esos ~2 s.*

---

### 5.5 Experimento 05 (Fase 4): Autoencoder Denoising — Reconstrucción Visual y el Muro de la Caché L2

**La pregunta**: ¿Qué sucede en aprendizaje **no supervisado** cuando comprimimos imágenes ruidosas de Fashion-MNIST (`784` píxeles, ruido gaussiano $\sigma = 0.35$, `PSNR = 11.65 dB`) por un cuello de botella de apenas `32` neuronas (`784 → 128 → 32 → 128 → 784`, 209,968 parámetros) para reconstruir la prenda limpia?

**Lo que descubrimos**:
- **Triplete absoluto de ASM x86-64 SSE**: ganó en **1 hilo (`111.13 s`)**, en **2 hilos (`94.03 s`, `1,702 img/s`)** y en **inferencia denoising `batch = 1` (`4,778 img/s`, `209 µs/imagen`, 3.16× sobre Python 2T)**. Cuatro nuevos kernels SSE2 (`dae_relu_forward_asm`, `dae_relu_backward_asm`, `mse_sigmoid_grad_asm` fusionado en doble precisión y `bias_grad_sum_asm`) complementaron a los micro-kernels GEMM 4×8.
- **Reconstrucción visual verificada (+5.52 dB PSNR)**: el error cuadrático medio cayó **3.57×** (`0.06842 → 0.01917–0.01933`), elevando la relación señal-ruido pico desde `11.65 dB` hasta **`17.17 dB`** y recuperando siluetas nítidas en las 10 categorías (camiseta, pantalón, suéter, vestido, abrigo, sandalia, camisa, zapatilla, bolso y botín).
- **El muro de la caché L2 de 2 MB y el throttling térmico**: con `209,968` parámetros, solo los 4 vectores de AdamW (`data`, `grad`, `m`, `v`) ocupan **`3.36 MB`** —más que los 2 MB de caché L2 compartida del Core 2 Duo. Eso convierte el entrenamiento multi-hilo en una carga parcialmente limitada por el ancho de banda de memoria RAM (explicando por qué el escalado 2T se moderó a `1.03×–1.18×` frente al `1.84×` del Transformer). Además, aplicar la lección de la Fase 3 en Rust (paralelizar solo matrices grandes con `M·K·N >= 500,000`) evitó cualquier regresión en `rust_2t` (`140.75 s → 137.12 s`).

#### Tabla 13 — Experimento 05 (Autoencoder Denoising): Resultados Completos (8 épocas, 160,000 imgs, 209,968 params)

| Implementación | Hilos | Entrenamiento (s) | Throughput (img/s) | Escalado 2T/1T | Inferencia `B=1` 1k imgs (s) | Velocidad `B=1` (img/s) | Latencia / Img (µs) | Test MSE | Test PSNR (dB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **ASM x86-64 SSE (OpenMP)** | **2** | **94.03** | **1,702** | **1.18×** | **0.210** | **4,760 (3.15×)** | **210** | 0.01919 | **17.17** |
| **Python (NumPy / OpenBLAS)** | 2 | 109.26 | 1,464 | 1.03× | 0.662 | 1,511 (1.00×) | 662 | **0.01917** | **17.17** |
| **ASM x86-64 SSE (GAS)** | 1 | **111.13** | **1,440** | — | **0.209** | **4,778 (3.16×)** | **209** | 0.01919 | **17.17** |
| **Python (NumPy / OpenBLAS)** | 1 | 112.23 | 1,426 | — | 0.470 | 2,128 (1.41×) | 470 | **0.01917** | **17.17** |
| **Rust (`std::thread`)** | 2 | 137.12 | 1,167 | 1.03× | 0.249 | 4,021 (2.66×) | 249 | 0.01922 | 17.16 |
| **Rust (`--release`)** | 1 | 140.75 | 1,137 | — | 0.261 | 3,831 (2.54×) | 261 | 0.01922 | 17.16 |
| **C++17 (`-O3`)** | 1 | 146.16 | 1,095 | — | **0.223** | **4,475 (2.96×)** | **223** | 0.01933 | 17.14 |
| **C++17 (OpenMP)** | 2 | 149.68 | 1,069 | 0.98× | 0.275 | 3,632 (2.40×) | 275 | 0.01933 | 17.14 |

---

## 6. Las 7 Grandes Lecciones de Ingeniería de Sistemas y Deep Learning

Esta sección sintetiza las conclusiones transversales que emergen al observar los 5 experimentos juntos:

### Lección 1: El mito de "Python es lento" — cuándo es verdad y cuándo es falso
- **En Python puro** (bucles sobre listas), el mito se queda corto: es **~700× a ~870× más lento** que ASM y **~180× más lento** que C++/Rust.
- **Con NumPy**, Python deja de ser Python en el código caliente y pasa a ser un "control remoto" que dispara código C y ensamblador de OpenBLAS. Por eso ganó o empató en 1 hilo en 3 de 5 entrenamientos con lotes grandes (`Exp 02`, `03`, `04` y a 1% en `Exp 05`).
- **Dónde se rompe el hechizo de NumPy**:
  1. Cuando el algoritmo exige manipular tensores sin operador BLAS nativo (convoluciones `im2col`/`MaxPool` de la CNN).
  2. Cuando se escala a múltiples hilos en matrices pequeñas o estrechas (OpenBLAS 2T **empeoró** en 4 de 5 experimentos: `0.71×`, `0.84×`, `0.97×`, `0.97×`).
  3. En **inferencia en tiempo real (`batch = 1`)**, donde el coste de cruzar la frontera Python→C en cada paso hace que el código nativo sea **3× a 4.35× más rápido** (y hasta **3.46×** en CNN por lotes).

### Lección 2: Por qué el Ensamblador a mano venció incluso a GCC 16, LLVM y OpenBLAS
No es "magia del ensamblador", sino **tres técnicas concretas de arquitectura de CPU**:
1. **Register Blocking `4×8`**: mantener 32 acumuladores en `xmm8..xmm15` equivale a tener todos los ingredientes sobre la encimera de la cocina en lugar de caminar a la nevera (caché L1/RAM) tras cada cucharada. Esto reduce 4× el tráfico de lectura de `B` y 100% las escrituras intermedias de `C`.
2. **Cero asignaciones temporales**: cada lote se computa *in-place* sobre memoria pre-reservada y alineada.
3. **Fusión de kernels**: combinar operaciones contiguas en una sola pasada de memoria (como `gru_bwd_part1_asm` o `mse_sigmoid_grad_asm`) evita leer y reescribir el mismo tensor 3 veces.

### Tabla 14 — Catálogo Completo de los 17 Kernels x86-64 SSE Escritos a Mano (GNU Assembler)

| # | Kernel ASM (`kernels_sse.S`) | Experimento de Origen | Operación / Técnica SSE2-SSE4.1 | Error Máximo en `test_kernels.c` |
|---:|---|---|---|---|
| 1 | `matmul_add_bias_asm` | Exp. 01 (MLP) | GEMM `C = A·B + b` con *register blocking* `4×8` en `xmm8..xmm15` | `0.00e+00` (bit a bit) |
| 2 | `matmul_at_b_asm` | Exp. 01 (MLP) | GEMM `C = Aᵀ·B` con carga vectorial `movups` + `shufps` + `2× unroll` | `0.00e+00` (bit a bit) |
| 3 | `matmul_a_bt_asm` | Exp. 01 (MLP) | GEMM `C = A·Bᵀ` con productos punto vectoriales y reducción horizontal | `< 3.4e-6` |
| 4 | `relu_forward_asm` | Exp. 01 (MLP) | `maxps` con vector cero, 8 floats/iteración | `0.00e+00` |
| 5 | `relu_backward_asm` | Exp. 01 (MLP) | Máscara *branchless* `cmpltps` (registro) + `andps` | `0.00e+00` |
| 6 | `sgd_momentum_asm` | Exp. 01 (MLP) | Actualización SGD + Momentum vectorizada (8 floats/iteración) | `0.00e+00` |
| 7 | `maxpool2x2_forward_c4_asm` | Exp. 02 (CNN) | MaxPool 2×2 *branchless* 4 canales + empaquetado `argmax` `packuswb` | `0.00e+00` (0 empates distintos) |
| 8 | `col2im_3x3_c8_accum_asm` | Exp. 02 (CNN) | Acumulación vectorial de gradientes `3×3×8 = 24 floats` en 6 `xmm` | `0.00e+00` |
| 9 | `layernorm_forward_asm` | Exp. 03 (GPT) | 3 pasadas SSE2: media, varianza, `1/sqrt(var+ε)` y afín `γ·x̂+β` | `< 1e-6` |
| 10 | `vec_add_asm` | Exp. 03 (GPT) | Suma residual vectorizada `dst += src` (8 floats/iteración) | `0.00e+00` |
| 11 | `adamw_step_asm` | Exp. 03 (GPT) | AdamW completo en SSE2 (`sqrtps`, `divps` y *weight decay* desacoplado) | `≤ 5.0e-7` |
| 12 | `matmul_at_b_accum_asm` | Exp. 04 (GRU) | Acumulación in-place `C += Aᵀ·B` por rangos de filas para BPTT | `0.00e+00` (alineado) / `2.38e-7` |
| 13 | `gru_bwd_part1_asm` | Exp. 04 (GRU) | Retropropagado GRU fusionado de 1 pasada (`dz`, `dh_prev`, `dpre_n`) | `0.00e+00` |
| 14 | `dae_relu_forward_asm` | Exp. 05 (DAE) | ReLU in-place unrolled `8×` con colas `4×` y escalar | `0.00e+00` |
| 15 | `dae_relu_backward_asm` | Exp. 05 (DAE) | ReLU backward out-of-place `(act, grad_in -> grad_out)` | `0.00e+00` |
| 16 | `mse_sigmoid_grad_asm` | Exp. 05 (DAE) | Kernel fusionado: suma MSE en `double` (`cvtps2pd`/`addpd`) + `dz4` | `2.11e-10` (rel. `4e-14`) / `4.55e-13` |
| 17 | `bias_grad_sum_asm` | Exp. 05 (DAE) | Reducción por filas SSE2 para gradientes de sesgo (`db4` de 784) | `0.00e+00` |

### Lección 3: C++17 vs Rust (`#![forbid(unsafe_code)]`) — Seguridad sin peaje en 1 hilo
En los 5 experimentos, **Rust 100% seguro** (sin una sola línea de `unsafe` y sin crates externos) compitió de tú a tú con **C++17** (`-O3 -march=native`):
- **Rust venció a C++17 en 1 hilo** en **3 de 5 experimentos** (Transformer: `95.66 s` vs `98.89 s`; GRU: `95.76 s` vs `97.68 s`; Autoencoder: `140.75 s` vs `146.16 s`) y ganó la generación autoregresiva de texto (`87.4 tok/s`).
- **C++17 venció a Rust** en MLP (`250.4 s` vs `265.3 s`), CNN (`103.0 s` vs `113.9 s`) y especialmente en **2 hilos con OpenMP**, gracias a disponer de un *thread pool* persistente integrado en el compilador (`libgomp`).
- Un detalle práctico: activar `lto = "thin"` + `codegen-units = 1` en Rust (Exp. 01) alargó la compilación a >3 minutos en el Core 2 Duo sin beneficio real frente a `opt-level = 3` (~16–20 s en Exps. 02–05).

### Lección 4: El paralelismo no es gratis — Granularidad y *Thread Pools*

### Tabla 15 — Matriz Comparativa de Escalado Multi-Hilo (`2T vs 1T`) en los 5 Experimentos

| Experimento | Grano de Cada Región Paralela | ASM OpenMP (2T/1T) | C++17 OpenMP (2T/1T) | Rust `std::thread` (2T/1T) | Python OpenBLAS (2T/1T) | Causa Dominante del Escalado |
|---|---|---:|---:|---:|---:|---|
| **01. MNIST MLP** | Medio-grueso (`64×784×128`) | **1.27×** *(con `PASSIVE`)* | **1.26×** | 0.92× | 0.71× | `PASSIVE` elimina *spin-wait*; `std::thread` crea 28k hilos. |
| **02. Fashion-MNIST CNN** | Grueso en `im2col`, estrecho en `N` | **~1.58×** *(ép. limpias)* | 1.09× | 1.00× | 0.84× | OpenBLAS sufre con `N=8, 16`; OpenMP sobre filas/imágenes escala bien. |
| **03. Don Quijote GPT** | **Muy grueso** (`1024×64×256`, 64 cabezas) | **1.84×** | **1.70×** | **1.46×** | 0.97× | Máximo cociente cómputo/sincronización; los 3 nativos brillan. |
| **04. Mackey-Glass GRU** | **Ultra-fino** (`32×64`, 288k regiones) | **1.19×** *(1.33× ép. 2–5)* | 0.91× | **0.59×** | 0.97× | 288,000 `CreateThread` destruyen a Rust 2T; pool OpenMP resiste. |
| **05. Autoencoder DAE** | Grande en `W1/W4`, pero **3.36 MB > L2** | **1.18×** | 0.98× | 1.03× | 1.03× | Saturación de caché L2 (2 MB) y ancho de banda DDR2/FSB. |

### Lección 5: Las funciones trascendentales (`exp`, `tanh`, `sigmoid`) son un cuello de botella silencioso
En el Experimento 04 (GRU), el 100% de las miradas suele ir hacia las multiplicaciones matriciales, pero los números demostraron que **59 millones de `expf`/`tanhf` por época** pesaron tanto como los GEMM. Mientras las bibliotecas estándar `libm` de C/C++/Rust calculan `expf` de forma escalar y con precisión estricta IEEE-754, los ufuncs SIMD de NumPy vectorizan 4–8 elementos simultáneamente. Cualquier motor de inferencia de alto rendimiento (como `llama.cpp` o `oneDNN`) incluye aproximaciones polinomiales vectorizadas (`fast_exp_ps`) por exactamente esta razón.

### Lección 6: Entrenar por lotes no se parece a servir en producción (`batch = 1`)
En producción real (un sensor IoT prediciendo una serie temporal, un chatbot generando un token tras otro, o una cámara limpiando un fotograma), no siempre puedes esperar a juntar 64 peticiones. Al bajar a **`batch = 1`**, la ventaja de Python/NumPy se desploma:
- **GRU streaming**: código nativo **4.0× – 4.35× más rápido** (`21.9 µs` vs `95.4 µs` por paso).
- **Autoencoder denoising**: código nativo **2.66× – 3.16× más rápido** (`209 µs` vs `662 µs` por imagen).
- **Transformer autoregresivo**: Rust/ASM/C++ **1.20× – 1.31× más rápidos** que Python 2T.

### Lección 7: Aritmética de coma flotante (`float32`) — Por qué `a + (b + c) != (a + b) + c`
En nuestros 5 experimentos logramos reproducibilidad extraordinaria, pero también observamos un fenómeno real de cálculo numérico: la suma en coma flotante no es estrictamente asociativa. Cuando un kernel SSE suma 4 carriles en paralelo (`addps`) en distinto orden que un bucle escalar, aparece una diferencia de $\sim 10^{-7}$. En un Transformer suave con `LayerNorm` y `GELU`, eso produjo apenas `0.000015` de diferencia y **cero** cambios en 256 caracteres; en cambio, en una CNN con `MaxPool2D` y `ReLU` (funciones con esquinas bruscas donde un empate `0.5000001` vs `0.5000000` cambia qué neurona recibe el gradiente), esa diferencia microscópica se amplifica naturalmente a ~1 punto porcentual tras miles de pasos SGD sin que exista ningún bug.

---

## 7. Guía Práctica de Decisión: ¿Qué Lenguaje Elegir?

### Tabla 16 — Matriz de Decisión para Ingeniería y Ciencia de Datos

| Escenario / Prioridad | Mejor Elección | Segunda Opción | Por Qué (Respaldado por Nuestros Datos) |
|---|---|---|---|
| **Prototipado rápido e investigación** | **Python + NumPy** *(o frameworks)* | — | Menos código (~310–530 LOC), desarrollo 5× más ágil y rendimiento competitivo en 1 hilo si la arquitectura se reduce a GEMM + ufuncs grandes. |
| **Inferencia en producción / Edge / `batch = 1`** | **Rust** o **C++17** | **ASM SSE** (hotspots) | 0 dependencias, binarios pequeños, latencias de microsegundos (**3× – 4.35×** sobre Python en streaming/denoising) y seguridad de memoria en Rust. |
| **Máximo rendimiento en CPU específica o librerías base** | **C/C++/Rust + micro-kernels ASM SIMD** | C++17 con intrínsecos | La arquitectura híbrida del proyecto (arnés de alto nivel + pocos cientos de líneas ASM en los bucles críticos) ganó **4 de 5** entrenamientos 2T y **3 de 5** pruebas de inferencia. |
| **Paralelismo multi-hilo en cargas de grano fino** | **OpenMP (`PASSIVE`)** o **Rust + `rayon`** | Pool de hilos manual | Nunca usar `std::thread::scope` por llamada sobre matrices pequeñas (degradó `0.59×` en GRU); reutilizar siempre un *thread pool* persistente. |

---

## 8. Glosario Divulgativo de Términos Clave

### Tabla 17 — Glosario Técnico Accesible

| Término | Explicación Clara | Dónde Apareció en los Experimentos |
|---|---|---|
| **GEMM** (*General Matrix Multiply*) | Multiplicación de matrices $C = A \cdot B + C$. Es el corazón aritmético de casi toda red neuronal. | Dominante en MLP (Exp. 01), Autoencoder (Exp. 05) y proyecciones del Transformer (Exp. 03). |
| **SIMD / SSE2 / SSE4.1** | *Single Instruction, Multiple Data*. Instrucciones de CPU que operan sobre 4 números `float32` simultáneamente dentro de un registro `xmm` de 128 bits. | Base de todos los kernels en `kernels_sse.S` y de la auto-vectorización de GCC/LLVM. |
| **Register Blocking (`4×8`)** | Técnica que mantiene un bloque de 4×8 resultados parciales dentro de los registros internos de la CPU durante todo el bucle interno, evitando viajes a memoria. | Clave para que ASM venciera 2.47× a OpenBLAS y 3.56× a C++ en el Exp. 01. |
| **`im2col` / `col2im`** | Truco que reorganiza ventanas 2D de una imagen en columnas de una matriz para poder calcular convoluciones usando GEMM estándar (y el proceso inverso en *backward*). | Exp. 02 (Fashion-MNIST CNN); responsable de que NumPy perdiera hasta 3.46× en inferencia. |
| **BPTT** (*Backpropagation Through Time*) | Desenrollar una red recurrente paso a paso hacia atrás en el tiempo para acumular gradientes en los mismos pesos compartidos. | Exp. 04 (Mackey-Glass GRU, 48 pasos temporales encadenados). |
| **AdamW** | Optimizador adaptativo moderno que mantiene media (`m`) y varianza (`v`) de los gradientes por parámetro y aplica decaimiento de pesos (*weight decay*) desacoplado. | Exps. 03, 04 y 05; en Exp. 05 sus 4 buffers ocuparon 3.36 MB (desbordando la L2 de 2 MB). |
| **PSNR** (*Peak Signal-to-Noise Ratio*) | Medida logarítmica en decibelios (dB) de fidelidad de reconstrucción de imágenes: $\text{PSNR} = 10 \log_{10}(1/\text{MSE})$. Más alto es mejor. | Exp. 05 (Autoencoder Denoising): saltó de `11.65 dB` a `17.17 dB` (+5.52 dB). |
| **`OMP_WAIT_POLICY=PASSIVE`** | Variable de entorno de OpenMP que indica a los hilos inactivos que cedan la CPU al sistema operativo en vez de girar en espera activa (*spin-wait*). | Exp. 01: bajó ASM 2T de `89.69 s` a `55.40 s` en un procesador de 2 núcleos bajo Windows. |
| **OpenBLAS** | Biblioteca abierta de álgebra lineal escrita en C y ensamblador que impulsa silenciosamente las operaciones `@` y `dot` de NumPy. | Explicó por qué Python+NumPy ganó 1T en Exps. 02, 03 y 04, y por qué perdió al subir a 2T en matrices estrechas. |
| **Ufunc SIMD** | Función universal de NumPy compilada en C con vectorización SIMD para operar sobre arrays completos sin volver al intérprete de Python. | Explicó el liderazgo de NumPy 1T en las 59M de `exp`/`tanh` del Exp. 04 (GRU). |

---

## 9. Cierre y Referencias del Repositorio

Todos los experimentos, códigos fuente reproducibles (Python, C++17, Rust y ASM x86-64 SSE), scripts de generación de datos, pruebas unitarias de kernels, gráficas vectoriales SVG y ficheros `benchmark_results.json` completos se encuentran organizados en el repositorio **`NN_test`**:

- **Experimento 01 (Base — MNIST MLP)**: `experiments/01_mnist_benchmark/REPORT.md`
- **Experimento 02 (Fase 1 — Fashion-MNIST CNN)**: `experiments/02_fashion_mnist_cnn/REPORT.md`
- **Experimento 03 (Fase 2 — Don Quijote Mini-Transformer)**: `experiments/03_char_transformer/REPORT.md`
- **Experimento 04 (Fase 3 — Mackey-Glass GRU + BPTT)**: `experiments/04_timeseries_gru/REPORT.md`
- **Experimento 05 (Fase 4 — Fashion-MNIST Autoencoder Denoising)**: `experiments/05_denoising_autoencoder/REPORT.md`
