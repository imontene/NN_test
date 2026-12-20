# Experimento 03 (Fase 2): Mini-Transformer / GPT de Caracteres (*Don Quijote*)

Implementación **desde cero** (sin PyTorch ni librerías de Deep Learning) de un **Transformer Decoder-only (estilo GPT-2 / nanoGPT)** entrenado carácter a carácter sobre *Don Quijote de la Mancha* (Miguel de Cervantes, dominio público), comparando entrenamiento e **inferencia autoregresiva (tokens/segundo)** en **Python (NumPy)**, **C++17**, **Rust** y **ASM x86-64 SSE (GNU Assembler)**.

> Consulta el análisis completo, muestras de texto generado y gráficas en [**REPORT.md**](REPORT.md).

## Arquitectura (Pre-LN GPT)

```text
Tokens (B×64) ──► Token Emb (V×64) + Pos Emb (64×64)
  ──► 2× Bloque Transformer:
        LayerNorm ──► Multi-Head Causal Self-Attention (4 cabezas × 16) ──► Residual (+)
        LayerNorm ──► FFN (64 → 256 GELU → 64) ──► Residual (+)
  ──► LayerNorm Final ──► LM Head (64 → V) ──► Softmax + Cross-Entropy
```

- **Parámetros entrenables**: `112,577` (`V = 65` caracteres en español).
- **Optimizador**: **AdamW** (`lr = 3e-3`, `β₁ = 0.9`, `β₂ = 0.999`, `ε = 1e-8`, `weight_decay = 0.01`).
- **Nuevos kernels en ASM x86-64 SSE (`asm/kernels_sse.S`)**: `layernorm_forward_asm`, `vec_add_asm` y `adamw_step_asm` (con `sqrtps`/`divps` SSE2), además de los micro-kernels GEMM `4×8`.

## Cómo Ejecutar

```bash
# 1. Descargar y tokenizar Don Quijote
python experiments/03_char_transformer/scripts/download_quijote.py

# 2. Compilar, probar kernels ASM y ejecutar el benchmark completo (1 y 2 hilos)
python experiments/03_char_transformer/scripts/run_benchmark.py
```
