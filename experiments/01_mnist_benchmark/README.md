# Experimento 01: Reconocimiento de Dígitos MNIST (Python vs C++ vs Rust)

Diseño e implementación **desde cero** (sin PyTorch, TensorFlow ni frameworks de Deep Learning) de una red neuronal multicapa (**MLP**) para clasificación de dígitos manuscritos (**MNIST**, 60,000 imágenes de entrenamiento y 10,000 de prueba), replicada de forma matemáticamente idéntica en **Python**, **C++17** y **Rust** para comparar su rendimiento.

> Consulta el análisis completo y las gráficas de resultados en [**REPORT.md**](REPORT.md).

## Arquitectura de la Red Neuronal

- **Entrada**: 784 neuronas (`28 × 28` píxeles en escala de grises normalizados a `[0, 1]` en `float32`).
- **Capa oculta 1**: 128 neuronas, activación **ReLU** (inicialización He Normal).
- **Capa oculta 2**: 64 neuronas, activación **ReLU** (inicialización He Normal).
- **Capa de salida**: 10 neuronas (dígitos `0–9`), activación **Softmax** (inicialización Xavier Normal).
- **Total de parámetros entrenables**: `109,386` (`784×128 + 128 + 128×64 + 64 + 64×10 + 10`).
- **Función de pérdida**: Entropía cruzada categórica (*Cross-Entropy Loss*).
- **Optimizador**: Mini-batch SGD con Momentum (`lr = 0.05`, `momentum = 0.9`, `batch_size = 64`, `epochs = 5` por defecto; configurable con `--epochs`).
- **Reproducibilidad**: Las tres implementaciones usan el mismo generador pseudoaleatorio (`SplitMix64` + Box-Muller + Fisher-Yates con `seed = 42`), garantizando los mismos pesos iniciales y el mismo orden exacto de mini-batches.

## Cómo Ejecutar

### 1. Descargar el dataset MNIST

```bash
python experiments/01_mnist_benchmark/scripts/download_mnist.py
```

### 2. Ejecutar el benchmark completo (compila C++ y Rust, ejecuta todo y genera gráficas)

```bash
python experiments/01_mnist_benchmark/scripts/run_benchmark.py
```

### 3. Ejecutar cada implementación por separado

#### Python (NumPy)
```bash
OPENBLAS_NUM_THREADS=1 python experiments/01_mnist_benchmark/python/mnist_mlp.py \
  --data-dir experiments/01_mnist_benchmark/data --epochs 5 --threads 1
```

#### C++17 (GCC + OpenMP)
```bash
g++ -O3 -march=native -std=c++17 -fopenmp \
  experiments/01_mnist_benchmark/cpp/main.cpp \
  -o experiments/01_mnist_benchmark/cpp/build/mnist_mlp
./experiments/01_mnist_benchmark/cpp/build/mnist_mlp \
  --data-dir experiments/01_mnist_benchmark/data --epochs 5 --threads 1
```

#### Rust (sin dependencias externas)
```bash
cd experiments/01_mnist_benchmark/rust
RUSTFLAGS="-C target-cpu=native" cargo build --release
./target/release/mnist_mlp --data-dir ../data --epochs 5 --threads 1
```
