# Experimento 04 (Fase 3): Series Temporales Caóticas (Mackey-Glass) con GRU + BPTT

Implementación desde cero (sin PyTorch/TensorFlow) de una red neuronal recurrente **GRU** (*Gated Recurrent Unit*) entrenada con **BPTT** (*Backpropagation Through Time*) y **AdamW** para pronóstico multi-paso sobre la serie temporal caótica de **Mackey-Glass** ($\tau = 17$, horizonte $+6$), comparada en **Python (NumPy)**, **C++17**, **Rust** y **ASM x86-64 SSE (GNU Assembler)** en modos de 1 y 2 hilos.

## Arquitectura y Especificación

- **Serie temporal**: Ecuación diferencial con retardo de Mackey-Glass ($\tau = 17$, integrada con RK4, normalizada a media 0 y desviación estándar 1).
- **Ventanas**: $T = 48$ pasos de contexto $\rightarrow$ predicción a horizonte $+6$ (`6,400` ventanas de entrenamiento, `1,600` de prueba).
- **Línea base de persistencia** ($\hat{y} = x_{t}$): `RMSE = 0.8180`, `MSE = 0.6691`.
- **Modelo**: `GRU(1 → 64) → Dense(64 → 1)` — **12,737 parámetros** en `float32`.
- **Entrenamiento**: `5 épocas`, `batch_size = 32`, `AdamW(lr=3e-3, wd=1e-4)`, semilla determinista `SplitMix64(42)`.
- **Inferencia streaming**: evaluación paso a paso con `batch = 1` sobre las 1,600 ventanas de test (**76,800 pasos recurrentes GRU**), diseñada para medir la sobrecarga real del intérprete frente a código nativo cuando no es posible amortizarla en lotes grandes.

## Estructura

- `scripts/generate_dataset.py` — Generación determinista de Mackey-Glass (RK4) y división train/test binaria (`float32`).
- `scripts/run_benchmark.py` — Compilación, pruebas unitarias ASM, ejecución 1T/2T y generación de gráficas SVG.
- `python/gru_ts.py` — Implementación en Python + NumPy.
- `cpp/` — Implementación en C++17 + OpenMP (sin librerías externas).
- `rust/` — Implementación en Rust seguro (`#![forbid(unsafe_code)]`, cero crates externos, `std::thread::scope`).
- `asm/` — Kernels SSE2/SSE4.1 en GNU Assembler (`kernels_sse.S`, incluyendo `matmul_at_b_accum_asm` y `gru_bwd_part1_asm` para BPTT) + arnés C11 + pruebas unitarias (`test_kernels.c`).
- `results/` — Resultados consolidados (`benchmark_results.json`) y gráficas SVG.
- `REPORT.md` — Informe técnico completo en español.

## Cómo ejecutar

```bash
python scripts/run_benchmark.py
```

Parámetros opcionales: `--epochs 5 --batch-size 32 --lr 0.003 --weight-decay 0.0001 --seed 42 --multi-threads 2`.
