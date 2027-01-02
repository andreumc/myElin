# myElin

**myElin** (`v2.2.0`) es una librería **C++20 _header-only_** apoyada en Eigen3
para redes neuronales compactas (2D) en CPU, diseñada con dos pilares acoplados:

1. **Entrenamiento compacto y numéricamente verificable sobre CPU/Eigen**, con
   _autograd_ dinámico, `gradcheck` en `double`, paridad numérica `float64`
   frente a PyTorch, checkpoints con reanudación exacta y CI verificado bajo
   `ASan`/`UBSan`.
2. **Despliegue CPU ligero, determinista y _zero-allocation_**: formato binario
   autocontenido `.myelin` v1 (exportable desde PyTorch o C++), plegado
   algebraico, cuantización PTQ `int8 -> int32` portable y motor plano
   `InferenceEngine` con **0 asignaciones en _heap_** verificadas en CI.

> **Primera _release_ pública estable (`v2.2.0`):** `myElin` cubre ya el ciclo
> completo desde entrenamiento (en PyTorch o en C++) hasta inferencia
> determinista en producción. Si la pruebas en un proyecto real (robótica,
> control, filtrado de sensores o sistemas embebidos), cualquier _issue_,
> informe de bug o _feedback_ sobre ergonomía y rendimiento es muy bienvenido.

## Cuándo usar (y cuándo NO usar) `myElin`

| Usa `myElin` si necesitas... | Mejor usa ONNX Runtime / TensorRT / PyTorch si necesitas... |
| :--- | :--- |
| Redes compactas (MLPs de control, sensores, robótica, regresión/clasificación tabular 2D) en C++20. | Visión 2D (`Conv2D`), modelos grandes, Transformers o LLMs. |
| **Cero dependencias pesadas** fuera de Eigen3 (`header-only`, ~MB de RSS frente a cientos de MB). | Aceleración GPU/CUDA o NPU dedicada. |
| Inferencia en `batch=1` con **0 reservas en _heap_** y latencia `p99` predecible en tiempo real. | Importación directa de grafos ONNX arbitrarios o micro-kernels SIMD `int8` específicos por arquitectura. |
| Código pequeño, legible y auditable, con paridad `float64` verificada contra PyTorch. | Ecosistema completo de operadores de _deep learning_ generalista. |

> **Alcance y ecosistema:** `myElin` se centra exclusivamente en redes
> neuronales compactas (2D) sobre CPU. Los modelos clásicos de ML tabular viven
> aparte en la rama en C ([`mini_ml_c`](https://github.com/andreumc/mini_ml_c)
> / `loCus`), sin acoplamiento de código entre repositorios.

## Características (`v2.2.0`)

- **100 % _header-only_ en C++20** bajo `include/myelin/` con **9 targets CMake
  exportables** (`myelin::core`, `myelin::autograd`, `myelin::optim`,
  `myelin::data`, `myelin::metrics`, `myelin::nn`, `myelin::io`,
  `myelin::infer`, `myelin::myelin`) sin forzar OpenMP al consumidor.
- **Motor de _autograd_ dinámico (`myelin::autograd`):** `TensorT<Scalar>`
  (`float`/`double`, `RowMajor`), vistas externas sin copia, operadores y
  pérdidas fusionadas, `NoGradGuard` RAII y exportación a Graphviz `.dot`.
- **Optimizadores y _LR schedulers_ (`myelin::optim`):** `SGD` (momentum,
  dampening, Nesterov, weight decay), `RMSprop` (`centered`, momentum), `Adam`,
  `AdamW`, recorte de gradientes (`clip_grad_norm`, `clip_grad_value`) y
  _schedulers_ (`Constant`, `Step`, `Exponential`, `LinearWarmup`,
  `CosineAnnealing` con _warmup_).
- **Capas modulares y entrenamiento (`myelin::nn`, `myelin::data`,
  `myelin::metrics`):** `Linear`, `ReLU`, `LeakyReLU`, `Sigmoid`, `Tanh`,
  `Softmax`, `Dropout`, `BatchNorm1d`, `LayerNorm`, `Sequential`, `EvalGuard`,
  `Trainer` (_early stopping_, `partial_fit`, historial CSV), `DataLoader`,
  `StandardScaler`/`MinMaxScaler`, CSV sin dependencias y métricas.
- **Serialización, exportación PyTorch y checkpoints (`myelin::io`):** formato
  binario `.myelin` v1 (`myelin_format.hpp` sin dependencias de Eigen,
  _little-endian_, IEEE-754, secciones TLV, protección anti-OOM y `CRC32` IEEE
  802.3), exportador oficial desde PyTorch (`scripts/export_pytorch_to_myelin.py`)
  y checkpoints completos con reanudación exacta bit a bit.
- **Inferencia determinista y cuantización (`myelin::infer`):**
  - `fold_model()`: poda `Dropout`, absorbe `BatchNorm1d` (con o sin `affine`)
    en su `Linear` previa y pliega `StandardScaler` en la primera `Linear`
    (conservando etapa afín explícita cuando no son adyacentes).
  - `quantize_ptq()`: cuantización PTQ `int8 -> int32` portable desacoplada de
    `TensorT` (calibración `MinMax`/`Percentile`, pesos simétricos
    _per-channel_, fusión `Linear -> ReLU`, protección de canales muertos,
    _fallback_ `FP32` y persistencia en `.myelin` v1).
  - `InferenceEngine`: camino plano sin `TensorT` ni grafo, buffers _ping-pong_
    preasignados con `.noalias()`, API `std::span` para `FP32`/`FP64`/`INT8` y
    **0 asignaciones en _heap_** verificadas en CI.
- **Verificación estricta:** **23 tests** en CTest bajo `release` y `sanitize`
  (`ASan` + `UBSan`), incluyendo `gradcheck` en `double`, paridad `float64` y
  carga `.myelin` desde PyTorch (sin requerir Python en CI), compilación
  aislada sin Eigen de `myelin_format.hpp`, verificación `0 allocs` con control
  positivo (`operator new` + `EIGEN_RUNTIME_NO_MALLOC` + hook nativo de ASan) y
  empaquetado CMake (`find_package` + `FetchContent`) en GitHub Actions.

## Estructura del proyecto

```text
myElin/
├── .github/workflows/ci.yml              # CI: release, sanitize y packaging (install + FetchContent)
├── bench/
│   ├── bench_basic.cpp                   # Benchmark GEMM, MLP compacto y entrenamiento denso
│   └── bench_inference.cpp               # Latencia p50/p95/p99/max y RSS (batch=1, Eigen puro vs myElin)
├── cmake/
│   └── myelinConfig.cmake.in             # Plantilla relocalizable para find_package(myelin)
├── examples/
│   ├── autograd_dot.cpp                  # Exportación del grafo de autograd a Graphviz (.dot)
│   ├── consumer_cmake/                   # Proyecto consumidor externo (find_package y FetchContent)
│   └── robotics_sensor_pipeline.cpp      # Pipeline end-to-end de sensores -> .myelin -> INT8 -> Engine
├── include/
│   └── myelin/
│       ├── autograd/                     # TensorT, autograd, NoGradGuard y dot_export
│       ├── core/                         # types, activations, losses, gradcheck y rng
│       ├── data/                         # dataset, dataloader, preprocessing y csv
│       ├── infer/
│       │   ├── engine.hpp                # InferenceEngine zero-allocation (FP32/FP64/INT8)
│       │   ├── folding.hpp               # Plegado algebraico (Dropout, BatchNorm1d, StandardScaler)
│       │   └── quantization.hpp          # PTQ int8 -> int32 portable y sección QuantParams
│       ├── io/
│       │   ├── checkpoint.hpp            # Checkpoints completos (modelo, optim, scheduler, Trainer, PRNG)
│       │   ├── myelin_format.hpp         # Formato binario .myelin v1 autocontenido (sin Eigen)
│       │   └── serializer.hpp            # Serialización/carga de Sequential y StandardScaler
│       ├── metrics/                      # Métricas de regresión y clasificación
│       ├── nn/                           # Module, Linear, activaciones, Dropout, BN/LN, Sequential, Trainer
│       ├── optim/                        # SGD, RMSprop, Adam, AdamW, clipping y LR schedulers
│       ├── myelin.hpp                    # Cabecera paraguas de la API pública
│       └── version.hpp                   # Macros y constantes constexpr de versión (2.2.0)
├── progression/                          # 8 hitos ejecutables (01 manual SGD -> 08 inferencia INT8)
├── scripts/
│   ├── bench_pytorch_cpu.py              # Comparativa opcional de latencia y RSS en PyTorch CPU
│   ├── export_pytorch_to_myelin.py       # Exportador oficial PyTorch -> .myelin v1
│   └── generate_pytorch_reference.py     # Generador determinista del fixture PyTorch float64
├── src/
│   └── main.cpp                          # Demo mínima ejecutable
├── test/
│   ├── fixtures/                         # Fixtures versionados de paridad e importación PyTorch
│   └── test_*.cpp                        # Suite de 23 tests unitarios en CTest
├── CMakeLists.txt
├── CMakePresets.json
├── LICENSE
└── README.md
```

## Requisitos

- Compilador compatible con **C++20** (`GCC >= 10` o `Clang >= 13`).
- **CMake >= 3.20** y **Ninja** (para los presets de `CMakePresets.json`).
- **Eigen >= 3.4** (`libeigen3-dev` en Ubuntu 24.04+).
- **OpenMP** (opcional; usado únicamente en los binarios propios del repositorio y desactivado en `sanitize`).
- **Graphviz** (`dot`, opcional; para renderizar grafos `.dot`).

## Compilación y pruebas

```bash
git clone https://github.com/andreumc/myElin.git
cd myElin

# Release (-O3 -march=native)
cmake --preset release
cmake --build --preset release
ctest --preset release
./build/release/myelin

# Depuración con AddressSanitizer y UndefinedBehaviorSanitizer
cmake --preset sanitize
cmake --build --preset sanitize
ctest --preset sanitize

# Ejemplo end-to-end de robótica/sensores
./build/release/example_robotics_sensor_pipeline

# Suite de progresión histórica (Hitos 01 a 08)
for prog in ./build/release/prog_*; do "$prog"; done
```

Los fixtures de PyTorch vienen versionados en `test/fixtures/` (CTest no
requiere Python ni PyTorch). Para regenerarlos localmente:

```bash
python3 scripts/generate_pytorch_reference.py
python3 scripts/export_pytorch_to_myelin.py --generate-fixtures
```

## Benchmarks reproducibles (`batch=1`, 1 hilo)

```bash
cmake --preset bench
cmake --build --preset bench --target bench_inference
./build/bench/bench_inference

# Comparativa opcional en proceso separado (requiere PyTorch instalado):
python3 scripts/bench_pytorch_cpu.py
```

### Resultados de referencia medidos

Entorno de medida: `AMD Ryzen 7 7840HS / Ubuntu 24.04.5 LTS / GCC 13.3.0 (-O3 -march=native), 1 hilo, batch=1` (RSS del proceso C++: **6.18 MB actual / 7.39 MB pico `VmHWM`**).

| Arquitectura (`batch=1`) | Backend | p50 (µs) | p95 (µs) | p99 (µs) | `.myelin` (KB) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `16 -> 64 -> 64 -> 4` | Eigen puro (`FP32`) | 0.27 | 0.66 | 0.70 | 21.92 |
| `16 -> 64 -> 64 -> 4` | `myElin Engine FP32` | 0.27 | 0.32 | 0.38 | 21.92 |
| `16 -> 64 -> 64 -> 4` | `myElin Engine INT8` | 1.08 | 1.12 | 1.32 | 6.88 |
| `16 -> 64 -> 64 -> 4` | `myElin Sequential (NoGrad)` | 0.46 | 0.50 | 0.52 | 21.92 |
| `32 -> 128 -> 128 -> 8` | Eigen puro (`FP32`) | 0.77 | 0.79 | 0.80 | 85.43 |
| `32 -> 128 -> 128 -> 8` | `myElin Engine FP32` | 0.77 | 0.79 | 0.80 | 85.43 |
| `32 -> 128 -> 128 -> 8` | `myElin Engine INT8` | 1.86 | 2.12 | 2.62 | 23.66 |
| `32 -> 128 -> 128 -> 8` | `myElin Sequential (NoGrad)` | 1.03 | 1.07 | 1.10 | 85.43 |
| `128 -> 256 -> 256 -> 16` | Eigen puro (`FP32`) | 3.08 | 3.09 | 3.29 | 402.47 |
| `128 -> 256 -> 256 -> 16` | `myElin Engine FP32` | 3.10 | 3.13 | 3.31 | 402.47 |
| `128 -> 256 -> 256 -> 16` | `myElin Engine INT8` | 6.33 | 6.46 | 6.79 | 104.72 |
| `128 -> 256 -> 256 -> 16` | `myElin Sequential (NoGrad)` | 3.61 | 3.66 | 3.83 | 402.47 |

**Lectura honesta de `FP32` vs `INT8` en `v2.2.0`:**

- `myElin Engine FP32` iguala en latencia al MLP escrito directamente en Eigen
  puro (misma ruta `gemv` `RowMajor` con `.noalias()`, 0 reservas dinámicas y
  sin el coste de despacho de `TensorT`/`autograd` ni el _overhead_ de
  Python/PyTorch en `batch=1`).
- `myElin Engine INT8` está implementado en C++20 portable (sin intrínsecos
  SIMD `int8` a mano): reduce en **3.2×–3.8×** el tamaño del archivo `.myelin`
  y el consumo de memoria de pesos, pero en CPUs x86_64/ARM modernas con
  FPU/AVX2/FMA es más lento en latencia pura frente a Eigen `FP32` vectorizado.
  Úsalo cuando la prioridad sea huella de memoria/Flash o evaluar degradación
  de cuantización, y elige `Engine FP32` cuando busques la mínima latencia en
  CPU con FPU SIMD.

## Integración en otros proyectos (CMake)

### Con `FetchContent`

```cmake
include(FetchContent)
FetchContent_Declare(
  myelin
  GIT_REPOSITORY https://github.com/andreumc/myElin.git
  GIT_TAG v2.2.0
)
FetchContent_MakeAvailable(myelin)

target_link_libraries(mi_app PRIVATE myelin::myelin)
```

### Instalando el paquete (`find_package`)

```bash
cmake -S . -B build/install -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DMYELIN_BUILD_TESTS=OFF -DMYELIN_BUILD_EXAMPLES=OFF \
  -DMYELIN_BUILD_PROGRESSION=OFF -DMYELIN_BUILD_APP=OFF
cmake --install build/install --prefix ~/.local
```

```cmake
find_package(myelin 2.2 REQUIRED)
target_link_libraries(mi_app PRIVATE myelin::myelin)
```

## Uso rápido: de PyTorch (o C++) a inferencia _zero-allocation_

```cpp
#include <array>
#include <myelin/myelin.hpp>

// 1) Cargar un modelo .myelin (exportado desde PyTorch o entrenado en C++)
auto engine = myelin::infer::InferenceEngine::from_file("modelo.myelin");

// 2) Inferencia determinista en tiempo real (0 asignaciones en heap)
std::array<float, 9> sensores = {0.1f, -0.05f, 9.81f, 0.01f, 0.02f, -0.01f,
                                 120.0f, 119.5f, 4.1f};
std::array<float, 4> logits = {};
engine.predict(sensores, logits);
```

## Versiones publicadas

- **v1.1.0:** modularización en `include/myelin/`, precisión parametrizada
  (`float`/`double`), activaciones estables, pérdidas fusionadas y `gradcheck`
  en `double`.
- **v2.0.0:** librería 100 % _header-only_ en C++20, _autograd_ dinámico,
  optimizadores y _LR schedulers_, capas modulares (`Linear`, `Dropout`,
  `BatchNorm1d`, `LayerNorm`, `Sequential`, `EvalGuard`), `DataLoader`/CSV/
  scalers/métricas, `Trainer`, paridad `float64` frente a PyTorch y empaquetado
  CMake.
- **v2.1.0:** formato binario versionado `.myelin` v1 (`myelin_format.hpp` sin
  Eigen + `CRC32`), exportador oficial desde PyTorch y checkpoints completos
  con reanudación exacta bit a bit.
- **v2.2.0:** plegado algebraico (`fold_model`), cuantización PTQ
  `int8 -> int32` portable (`quantize_ptq`), motor plano `InferenceEngine` con
  0 asignaciones en _heap_ verificadas en CI, benchmarks de latencia/RSS y
  ejemplo end-to-end de robótica/sensores.

## Licencia

Distribuido bajo licencia MIT. Consulta [LICENSE](LICENSE) para más detalles.
