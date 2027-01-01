# myElin

**myElin** (inspirada en la mielina —_my-Elin_— por su foco en redes neuronales
compactas, rápidas y limpias) es una librería **C++20 _header-only_** apoyada en
Eigen3 con una doble vertiente acoplada:

1. **Entrenamiento compacto y numéricamente verificable en 2D sobre CPU/Eigen**,
   con _autograd_ dinámico, `gradcheck` en `double`, validación cruzada contra
   PyTorch `float64` y CI 100 % verificado bajo `ASan`/`UBSan`.
2. **Motor de inferencia CPU ligero, determinista y _zero-allocation_**
   orientado a despliegue en tiempo real en robótica, sensores, control y
   sistemas embebidos.

> **Alcance y ecosistema:** `myElin` se centra exclusivamente en redes
> neuronales compactas (2D) sobre CPU. El aprendizaje profundo a mayor escala,
> y el soporte GPU/visión quedan fuera de este repositorio
> (actualmente planteado como `myElinCU`). Por su parte, los modelos
> clásicos de ML tabular residen en la rama en C
> ([`mini_ml_c`](https://github.com/andreumc/mini_ml_c) / `loCus`). Las tres
> piezas se mantienen independientes, con la intención de compartir un formato
> binario ligero y genérico (independiente de Eigen y CUDA) para facilitar el
> despliegue de modelos compactos en sistemas embebidos y microcontroladores.

## Características (`v2.1.0`)

- **100 % _header-only_ en C++20** bajo `include/myelin/` con 9 targets CMake
  exportables (`myelin::core`, `myelin::autograd`, `myelin::optim`,
  `myelin::data`, `myelin::metrics`, `myelin::nn`, `myelin::io`,
  `myelin::infer`, `myelin::myelin`) sin forzar dependencias de OpenMP al
  consumidor.
- **Motor de _autograd_ dinámico** (`TensorT<Scalar>` sobre matrices `RowMajor`
  en `float`/`double`, vistas externas sin copia, operadores diferenciables,
  activaciones y pérdidas fusionadas, `NoGradGuard` RAII y exportación a
  Graphviz `.dot`).
- **Optimizadores y _LR schedulers_ (`myelin::optim`):** `SGD` (momentum,
  dampening, Nesterov, weight decay), `RMSprop` (estándar, `centered`,
  momentum), `Adam` (L2 acoplado), `AdamW` (weight decay desacoplado), recorte
  de gradientes (`clip_grad_norm`, `clip_grad_value`) y _schedulers_
  (`ConstantLR`, `StepLR`, `ExponentialLR`, `LinearWarmupLR`,
  `CosineAnnealingLR` con _warmup_).
- **Capas modulares y bucle de entrenamiento (`myelin::nn`):** `Module`,
  `Linear` (inicialización He/Xavier/Zeros), `ReLU`, `LeakyReLU`, `Sigmoid`,
  `Tanh`, `Softmax`, `Dropout` invertido, `BatchNorm1d` (con corrección de
  Bessel en _running stats_), `LayerNorm`, `Sequential`, guards RAII
  (`TrainModeGuard` / `EvalGuard`) y `Trainer` con validación, _early stopping_
  (restaurando pesos y buffers de `BatchNorm1d`), `partial_fit` e historial CSV.
- **Datos y métricas (`myelin::data`, `myelin::metrics`):** `TensorDataset`,
  `train_val_split`, `DataLoader` con barajado determinista, `StandardScaler`,
  `MinMaxScaler`, lectura/escritura CSV sin dependencias, `MSE`/`RMSE`/`MAE`/
  $R^2$, `accuracy`, matriz de confusión y `ClassificationReport`.
- **Serialización binaria versionada (`myelin::io`, formato `.myelin` v1):**
  cabecera autocontenida `myelin_format.hpp` sin dependencias de Eigen ni
  CUDA (_little-endian_, IEEE-754, secciones TLV extensibles, tensores
  `rank + shape[]`, validación anti-OOM y pie `CRC32` IEEE 802.3), más
  `save_model`/`load_model` para modelos `Sequential`, buffers de
  `BatchNorm1d`, `StandardScaler` opcional, metadatos, exportador oficial
  desde PyTorch (`scripts/export_pytorch_to_myelin.py`) con carga verificada en
  CTest para `float32` y `float64`, y checkpoints completos
  (`save_checkpoint`/`load_checkpoint` para modelo, optimizadores, _LR
  schedulers_, `Trainer`/`EarlyStopping` y PRNG con `prng_id` explícito).
- **Plegado algebraico, cuantización PTQ e inferencia _zero-allocation_
  (`myelin::infer`):** `fold_model()` poda capas `Dropout`, absorbe
  `BatchNorm1d` (con o sin parámetros afines) en su `Linear` inmediatamente
  anterior y pliega `StandardScaler` en la primera `Linear` (conservando etapa
  afín explícita cuando no son adyacentes); `quantize_ptq()` añade cuantización
  `int8 -> int32` portable desacoplada de `TensorT` (calibración
  `MinMax`/`Percentile`, pesos `int8` simétricos _per-channel_, redondeo RNE,
  fusión `Linear -> ReLU`, protección de canales muertos, _fallback_ FP32 para
  no linealidades y persistencia en `.myelin` v1 mediante
  `SectionTag::QuantParams`); `InferenceEngine` ofrece un camino plano sin
  `TensorT` ni grafo, con buffers _ping-pong_ preasignados, API `std::span`
  para FP32/FP64/INT8 y garantía de 0 asignaciones en heap verificada en CI.
- **Verificación estricta:** `gradcheck` por diferencias finitas centradas en
  `double`, paridad numérica `float64` frente a PyTorch (5 suites en CTest sin
  requerir Python en CI), suite de **23 tests** (incluida compilación aislada
  de `myelin_format.hpp` sin Eigen, importación `.myelin` desde PyTorch,
  reanudación exacta de checkpoints, plegado algebraico, PTQ `int8 -> int32`,
  `InferenceEngine` y verificación de 0 reservas en heap) en `release` y
  `sanitize` (`ASan` + `UBSan`), 7 hitos ejecutables en `progression/` y
  empaquetado CMake verificado en GitHub Actions (`find_package` +
  `FetchContent`).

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
│       │   ├── rng.hpp                # prng_format_id y serialización portable de mt19937_64
│       │   └── types.hpp              # Concept FloatingScalar, tipos RowMajor y traits
│       ├── data/
│       │   ├── csv.hpp                # parse_csv, load_csv, write_csv y constructores de dataset
│       │   ├── dataloader.hpp         # DataLoaderT con range-for, shuffle determinista y drop_last
│       │   ├── dataset.hpp            # BatchT, DatasetT, TensorDatasetT y train_val_split
│       │   └── preprocessing.hpp      # StandardScaler, MinMaxScaler, one_hot_encode y argmax_rows
│       ├── infer/
│       │   ├── engine.hpp             # InferenceEngine zero-allocation (FP32/FP64/INT8, buffers ping-pong)
│       │   ├── folding.hpp            # Plegado algebraico (Dropout, BatchNorm1d, StandardScaler)
│       │   └── quantization.hpp       # Cuantización PTQ int8->int32, calibración y QuantParams .myelin
│       ├── io/
│       │   ├── checkpoint.hpp         # Checkpoints completos (.myelin + CheckpointState)
│       │   ├── myelin_format.hpp      # Formato binario .myelin v1 autocontenido (sin Eigen)
│       │   └── serializer.hpp         # Serialización/carga de Sequential y StandardScaler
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
│       └── version.hpp                # Macros y constantes constexpr de versión (2.1.0)
├── progression/                       # 7 hitos ejecutables que muestran la evolución histórica
├── scripts/
│   ├── export_pytorch_to_myelin.py    # Exportador oficial PyTorch -> .myelin v1 y generador de fixtures
│   └── generate_pytorch_reference.py  # Generador determinista del fixture PyTorch float64
├── src/
│   └── main.cpp                       # Demo mínima ejecutable (XOR con nn::Sequential y Trainer)
├── test/
│   ├── fixtures/
│   │   ├── pytorch_model_f32.myelin   # Modelo PyTorch exportado a .myelin v1 (float32)
│   │   ├── pytorch_model_f64.myelin   # Modelo PyTorch exportado a .myelin v1 (float64)
│   │   ├── pytorch_model_io.txt       # Entradas y salidas de referencia PyTorch para importación
│   │   └── pytorch_reference.txt      # Fixture float64 versionado (PyTorch)
│   └── test_*.cpp                     # Suite de 23 tests unitarios en CTest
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
python3 scripts/export_pytorch_to_myelin.py --generate-fixtures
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

## Versiones y dirección actual

- **v1.1.0 (publicada):** modularización en `include/myelin/`, precisión
  parametrizada (`float`/`double`), activaciones estables, pérdidas fusionadas y
  `gradcheck` en `double`.
- **v2.0.0 (publicada):** librería 100 % _header-only_ en C++20, _autograd_
  dinámico (`NoGradGuard`, exportación `.dot`), optimizadores y _LR schedulers_,
  capas modulares (`Linear`, `Dropout`, `BatchNorm1d`, `LayerNorm`,
  `Sequential`, `EvalGuard`), `DataLoader`/CSV/scalers/métricas, `Trainer`
  (_early stopping_, `partial_fit`), paridad `float64` contra PyTorch y
  empaquetado CMake (`install`/`FetchContent`).
- **v2.1.0 (publicada):** formato binario versionado `.myelin` v1
  (`myelin_format.hpp` sin Eigen/CUDA + `CRC32`), serialización de modelos y
  `StandardScaler`, exportador oficial desde PyTorch y checkpoints completos
  con reanudación exacta bit a bit.

La línea actual de trabajo se centra en plegado algebraico, cuantización
`int8` e inferencia CPU sin asignaciones dinámicas.

## Licencia

Distribuido bajo licencia MIT. Consulta [LICENSE](LICENSE) para más detalles.
