# myElin

**myElin** (inspirada en la mielina —*my-Elin*— por su foco en redes neuronales
compactas, rápidas y limpias) es una librería **C++20 *header-only*** apoyada en
Eigen3 con una doble vertiente acoplada:

1. **Entrenamiento compacto y numéricamente verificable en 2D sobre CPU/Eigen**,
   con *autograd* dinámico, `gradcheck` en `double`, validación cruzada contra
   PyTorch `float64` y CI 100 % verificado bajo `ASan`/`UBSan`.
2. **Motor de inferencia CPU ligero, determinista y *zero-allocation***
   orientado a despliegue en tiempo real en robótica, sensores, control y
   sistemas embebidos (en desarrollo en `v2.1.0`–`v2.2.0`).

> **Alcance y ecosistema:** `myElin` se centra exclusivamente en redes
> compactas 2D sobre CPU. La visión 2D y el entrenamiento acelerado en GPU
> (CUDA, `cuBLAS` y *kernels* propios) vivirán en el repositorio compañero
> **`myElinCU`**, conectado con `myElin` mediante el formato binario `.myelin`
> y los mismos *fixtures* de paridad `float64`. Los modelos clásicos de ML
> tabular quedan separados en la rama en C
> ([`mini_ml_c`](https://github.com/andreumc/mini_ml_c) / `loCus`), sin
> interoperabilidad acoplada.

## Características (`v2.0.0`)

- **100 % *header-only* en C++20** bajo `include/myelin/` con 7 targets CMake
  exportables (`myelin::core`, `myelin::autograd`, `myelin::optim`,
  `myelin::data`, `myelin::metrics`, `myelin::nn`, `myelin::myelin`) sin forzar
  dependencias de OpenMP al consumidor.
- **Motor de *autograd* dinámico** (`TensorT<Scalar>` sobre matrices `RowMajor`
  en `float`/`double`, vistas externas sin copia, operadores diferenciables,
  activaciones y pérdidas fusionadas, `NoGradGuard` RAII y exportación a
  Graphviz `.dot`).
- **Optimizadores y *LR schedulers* (`myelin::optim`):** `SGD` (momentum,
  dampening, Nesterov, weight decay), `RMSprop` (estándar, `centered`,
  momentum), `Adam` (L2 acoplado), `AdamW` (weight decay desacoplado), recorte
  de gradientes (`clip_grad_norm`, `clip_grad_value`) y *schedulers*
  (`ConstantLR`, `StepLR`, `ExponentialLR`, `LinearWarmupLR`,
  `CosineAnnealingLR` con *warmup*).
- **Capas modulares y bucle de entrenamiento (`myelin::nn`):** `Module`,
  `Linear` (inicialización He/Xavier/Zeros), `ReLU`, `LeakyReLU`, `Sigmoid`,
  `Tanh`, `Softmax`, `Dropout` invertido, `BatchNorm1d` (con corrección de
  Bessel en *running stats*), `LayerNorm`, `Sequential`, guards RAII
  (`TrainModeGuard` / `EvalGuard`) y `Trainer` con validación, *early stopping*
  (restaurando pesos y buffers de `BatchNorm1d`), `partial_fit` e historial CSV.
- **Datos y métricas (`myelin::data`, `myelin::metrics`):** `TensorDataset`,
  `train_val_split`, `DataLoader` con barajado determinista, `StandardScaler`,
  `MinMaxScaler`, lectura/escritura CSV sin dependencias, `MSE`/`RMSE`/`MAE`/
  $R^2$, `accuracy`, matriz de confusión y `ClassificationReport`.
- **Verificación estricta:** `gradcheck` por diferencias finitas centradas en
  `double`, paridad numérica `float64` frente a PyTorch (5 suites en CTest sin
  requerir Python en CI), suite de **15 tests** en `release` y `sanitize`
  (`ASan` + `UBSan`), 7 hitos ejecutables en `progression/` y empaquetado CMake
  verificado en GitHub Actions (`find_package` + `FetchContent`).

## Estructura del proyecto

```text
myElin/
├── .github/workflows/ci.yml           # CI: release, sanitize y packaging (install + FetchContent)
├── bench/
│   └── bench_basic.cpp                # Benchmark GEMM, MLP compacto (b=1, b=32) y MLP denso
├── cmake/
│   └── myelinConfig.cmake.in          # Plantilla relocalizable para find_package(myelin)
├── examples/
│   ├── autograd_dot.cpp               # Exportación del grafo de autograd a Graphviz (.dot)
│   └── consumer_cmake/                # Proyecto consumidor externo (find_package y FetchContent)
├── include/
│   └── myelin/
│       ├── autograd/
│       │   ├── autograd.hpp           # Operadores diferenciables, activaciones y pérdidas fusionadas
│       │   ├── dot_export.hpp         # Exportación del grafo computacional a Graphviz (.dot)
│       │   ├── no_grad.hpp            # NoGradGuard / GradModeGuard RAII (thread_local)
│       │   └── tensor.hpp             # TensorT<Scalar> con vistas Eigen y backward()
│       ├── core/
│       │   ├── activations.hpp        # Activaciones vectorizadas y derivadas
│       │   ├── gradcheck.hpp          # Verificación numérica de gradientes (double)
│       │   ├── losses.hpp             # Pérdidas de regresión y clasificación fusionada
│       │   └── types.hpp              # Concept FloatingScalar, tipos RowMajor y traits
│       ├── data/
│       │   ├── csv.hpp                # parse_csv, load_csv, write_csv y constructores de dataset
│       │   ├── dataloader.hpp         # DataLoaderT con range-for, shuffle determinista y drop_last
│       │   ├── dataset.hpp            # BatchT, DatasetT, TensorDatasetT y train_val_split
│       │   └── preprocessing.hpp      # StandardScaler, MinMaxScaler, one_hot_encode y argmax_rows
│       ├── metrics/
│       │   └── metrics.hpp            # MSE, RMSE, MAE, R2, confusion_matrix y ClassificationReport
│       ├── nn/
│       │   ├── activations.hpp        # Módulos ReLU, LeakyReLU, Sigmoid, Tanh y Softmax
│       │   ├── containers.hpp         # SequentialT con propagación train/eval, buffers y summary()
│       │   ├── dropout.hpp            # Inverted Dropout sobre autograd
│       │   ├── linear.hpp             # LinearT con inicializaciones He/Xavier/Zeros
│       │   ├── module.hpp             # ModuleT, manual_seed, TrainModeGuard y EvalGuard
│       │   ├── norm.hpp               # BatchNorm1dT y LayerNormT (nodos fusionados)
│       │   └── trainer.hpp            # TrainerT con validación, early stopping, partial_fit y CSV
│       ├── optim/
│       │   ├── adam.hpp               # Adam (L2 acoplado) y AdamW (weight decay desacoplado)
│       │   ├── optimizer.hpp          # OptimizerT y clipping de gradientes (norm / value)
│       │   ├── rmsprop.hpp            # RMSprop (alpha, centered, momentum, weight decay)
│       │   ├── scheduler.hpp          # Constant, Step, Exponential, LinearWarmup y CosineAnnealing
│       │   └── sgd.hpp                # SGD (momentum, dampening, Nesterov, weight decay)
│       ├── myelin.hpp                 # Cabecera paraguas de la API pública
│       └── version.hpp                # Macros y constantes constexpr de versión (2.0.0)
├── progression/                       # 7 hitos ejecutables que muestran la evolución histórica
├── scripts/
│   └── generate_pytorch_reference.py  # Generador determinista del fixture PyTorch float64
├── src/
│   └── main.cpp                       # Demo mínima ejecutable (XOR con nn::Sequential y Trainer)
├── test/
│   ├── fixtures/
│   │   └── pytorch_reference.txt      # Fixture float64 versionado (PyTorch)
│   └── test_*.cpp                     # Suite de 15 tests unitarios en CTest
├── .gitignore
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

# Release (-O3 -march=native + OpenMP en binarios propios)
cmake --preset release
cmake --build --preset release
ctest --preset release
./build/release/myelin

# Depuración con AddressSanitizer y UndefinedBehaviorSanitizer
cmake --preset sanitize
cmake --build --preset sanitize
ctest --preset sanitize

# Benchmark GEMM + MLP compacto (batch=1 / batch=32) + MLP denso
cmake --preset bench
cmake --build --preset bench --target bench_basic
./build/bench/bench_basic

# Suite de progresión histórica (Hitos 01 a 07)
for prog in ./build/release/prog_*; do "$prog"; done
```

El fixture de paridad frente a PyTorch ya viene versionado en
`test/fixtures/pytorch_reference.txt` (CTest no requiere Python ni PyTorch).
Para regenerarlo localmente con PyTorch instalado:

```bash
python3 scripts/generate_pytorch_reference.py
```

Para exponer `compile_commands.json` a `clangd` en la raíz del repositorio:

```bash
ln -sf build/release/compile_commands.json compile_commands.json
```

## Integración en otros proyectos (CMake)

### Con `FetchContent`

```cmake
include(FetchContent)
FetchContent_Declare(
  myelin
  GIT_REPOSITORY https://github.com/andreumc/myElin.git
  GIT_TAG v2.0.0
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
find_package(myelin 2.0 REQUIRED)
target_link_libraries(mi_app PRIVATE myelin::myelin)
```

## Uso rápido

```cpp
#include <myelin/myelin.hpp>

namespace data = myelin::data;
namespace metrics = myelin::metrics;
namespace nn = myelin::nn;
namespace optim = myelin::optim;

nn::manual_seed(42ULL);

nn::Sequential model;
model.emplace<nn::Linear>(2, 12, true, nn::InitScheme::XavierUniform)
    .emplace<nn::Tanh>()
    .emplace<nn::Linear>(12, 1, true, nn::InitScheme::XavierUniform);

optim::AdamW opt(model.parameters(), 0.05f, 0.9f, 0.999f, 1e-8f, 1e-4f);
optim::CosineAnnealingLR sched(opt, 300, 0.005f, 15, 0.1f);
nn::Trainer trainer(model, opt, myelin::Loss::BCEWithLogits, &sched);

data::TensorDataset ds(X, y);
nn::FitConfig cfg;
cfg.epochs = 300;
cfg.batch_size = 0; // full-batch

trainer.fit(ds, cfg);

nn::EvalGuard eval_guard(model);
myelin::NoGradGuard no_grad;
myelin::Matrixf logits = trainer.predict(X);
double acc = metrics::binary_accuracy(y, logits, 0.0);
```

## Visualización del grafo de autograd (Graphviz)

Cualquier tensor resultante de operaciones diferenciables puede exportarse a
`.dot` con `myelin::export_dot(root, nombre)` o `myelin::write_dot_file(...)`:

```bash
./build/release/example_autograd_dot | dot -Tsvg -o /tmp/mlp_autograd.svg
./build/release/example_autograd_dot --diamond | dot -Tsvg -o /tmp/diamond.svg
```

## Hoja de ruta

- **v1.1.0 (completada):** modularización en `include/myelin/`, precisión
  parametrizada (`float`/`double`), activaciones estables, pérdidas fusionadas y
  `gradcheck` en `double`.
- **v2.0.0 (completada):** librería 100 % *header-only* en C++20, motor de
  *autograd* dinámico + `NoGradGuard` + exportación `.dot`, optimizadores
  (`SGD`/`RMSprop`/`Adam`/`AdamW`, *clipping*, *LR schedulers*), capas modulares
  (`Linear`, `Dropout`, `BatchNorm1d`, `LayerNorm`, `Sequential`, `EvalGuard`),
  `DataLoader`/CSV/scalers/métricas, `Trainer` (*early stopping*, `partial_fit`),
  paridad `float64` contra PyTorch y empaquetado CMake (`install`/`FetchContent`).
- **v2.1.0:** formato binario versionado `.myelin` v1 (cabecera autocontenida
  sin Eigen/CUDA, *little-endian*, `rank+shape`, secciones etiquetadas y
  `CRC32`), exportador oficial desde PyTorch (`state_dict` -> `.myelin`) y
  checkpoints completos con reanudación exacta bit a bit.
- **v2.2.0:** plegado algebraico (`StandardScaler`/`BatchNorm1d` -> `Linear`,
  poda de `Dropout`), cuantización PTQ `int8 -> int32` desacoplada de `TensorT`,
  `InferenceEngine` *zero-allocation* verificado en CI (0 reservas en *heap*),
  benchmarks de latencia `p50`/`p95`/`p99` + RSS y ejemplo *end-to-end* de
  robótica/sensores.
- **v3.0.0:** grafos no secuenciales (`register_module`, `Residual`/`ResMLP`,
  multi-cabeza), `GELU` exacto/`SiLU`/`RMSNorm`, ergonomía con `std::span` y
  modelos de señales en tiempo real (`GRUCell` y `Conv1D` causal).
- **v3.1.0:** planificador estático de arena alineada para DAGs en
  `InferenceEngine`, compilador AOT `myelin-codegen` (`.myelin` -> `.hpp` con
  pesos `constexpr` en `.rodata`), QAT (`FakeQuant`/`STE`) y fachada opcional
  C-ABI (`c_api.h`).
- **v3.2.0:** algoritmos especializados para redes compactas (`L-BFGS` y
  `Levenberg-Marquardt` sobre `Eigen::LDLT`, pérdida NLL gaussiana
  heterocedástica, `EnsembleEngine` para incertidumbre/OOD y
  `DistillationLoss`).

## Licencia

Distribuido bajo licencia MIT. Consulta [LICENSE](LICENSE) para más detalles.
