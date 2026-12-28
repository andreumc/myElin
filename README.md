# myElin

**myElin** (inspirada en la mielina —_my-Elin_— por su foco en redes neuronales
compactas, rápidas y limpias en C++17) es un motor modular de aprendizaje
profundo apoyado en Eigen3, orientado a claridad matemática, estabilidad
numérica, verificación automática con sanitizers e inferencia eficiente en CPU
(con soporte preparado para backend CUDA opcional). Evolución en C++ del
proyecto de bajo nivel [`mini_ml_c`](https://github.com/andreumc/mini_ml_c),
reservando los modelos clásicos de aprendizaje automático para la rama en C
(próximamente).

## Características

- Arquitectura modular bajo `include/myelin/` con targets CMake por capas
  (`myelin::core`, `myelin::autograd`, `myelin::data`, `myelin::metrics`,
  `myelin::optim`, `myelin::nn`, `myelin::myelin`).
- Motor de _autograd_ dinámico (`TensorT<Scalar>` con abstracción `Device`,
  operadores diferenciables, activaciones y pérdidas fusionadas, `NoGradGuard`
  RAII y exportación de grafos a Graphviz `.dot`).
- Optimizadores desacoplados y _LR schedulers_ en `myelin::optim`: `SGD`
  (momentum, dampening, Nesterov y weight decay), `RMSprop` (estándar,
  `centered`, momentum), `Adam` (L2 acoplado), `AdamW` (weight decay
  desacoplado), recorte de gradientes (`clip_grad_norm` y `clip_grad_value`) y
  planificadores (`ConstantLR`, `StepLR`, `ExponentialLR`, `LinearWarmupLR` y
  `CosineAnnealingLR` con _warmup_).
- Capas modulares y bucle de entrenamiento sobre _autograd_ en `myelin::nn`:
  `ModuleT` (parámetros y _buffers_ de estado), `LinearT` (con `InitScheme`
  Xavier/He/Zeros y bias opcional), módulos de activación (`ReLU`, `LeakyReLU`,
  `Sigmoid`, `Tanh`, `Softmax`), `DropoutT` invertido, normalización fusionada
  (`BatchNorm1dT` con _running stats_ y corrección de Bessel, y `LayerNormT`),
  `SequentialT` (propagación de `train()`/`eval()`, deduplicación de parámetros
  y _buffers_, y `summary()`), `TrainerT` (bucle train/val desacoplado,
  _early stopping_ con restauración de mejores pesos y _buffers_, `partial_fit`,
  recorte de gradientes, métricas exactas en $O(1)$ de memoria y exportación
  CSV del historial) y semilla determinista `myelin::nn::manual_seed`.
- Pipeline de datos en `myelin::data`: `TensorDatasetT`, `train_val_split`
  determinista, `DataLoaderT` con soporte _range-based for_, barajado por época,
  `drop_last` y `reset_seed()`, lectura/escritura CSV sin dependencias
  (`load_csv`, `write_csv`, `load_csv_dataset`, `load_csv_classification`) y
  preprocesado numéricamente estable (`StandardScaler`, `MinMaxScaler`,
  `one_hot_encode`, `argmax_rows`).
- Métricas de evaluación en `myelin::metrics`: regresión (`mse`, `rmse`, `mae`,
  $R^2$) y clasificación (`accuracy_score`, `binary_accuracy`,
  `confusion_matrix`, `ClassificationReport` con precisión/recall/F1 por clase,
  macro y ponderada).
- Precisión parametrizada con plantillas `float` (`Matrixf`, `SequentialModelf`)
  y `double` (`Matrixd`, `SequentialModeld`) en el mismo binario sobre matrices
  `RowMajor` de Eigen con instanciación explícita.
- Modelo secuencial legado `SequentialModelT<Scalar>` encapsulado (sin estado
  global estático) con capas densas configurables e inicialización diferenciada:
  He (Kaiming) uniforme para `ReLU` y `LeakyReLU`, y Xavier/Glorot uniforme para
  el resto, con semilla determinista.
- Activaciones vectorizadas y estables: `ReLU`, `LeakyReLU`, `Sigmoid`, `Tanh`,
  `Softmax` y `Linear`.
- Pérdidas de regresión (`MSE`, `MAE`, `Huber`) y clasificación fusionada
  (`BCEWithLogits`, `SoftmaxCrossEntropy` con `log-sum-exp`), manteniendo
  `BinaryCrossEntropy`.
- Entrenamiento _full-batch_ y _mini-batch_ con barajado determinista y vistas
  `.topRows()` para reutilizar buffers sin reiniciar el estado de Adam en lotes
  incompletos.
- Verificación numérica de gradientes en `double` por diferencias finitas
  centradas (`gradcheck.hpp`) y validación cruzada numérica en `float64` frente
  a PyTorch (`test_pytorch_parity.cpp` con fixture determinista versionado).
- Compilación con CMake Presets (`debug`, `sanitize`, `release`, `bench`),
  Ninja, soporte OpenMP opcional, suite de 15 tests en CTest, suite histórica
  ejecutable en `progression/` (`MYELIN_BUILD_PROGRESSION=ON`) e integración
  continua con GitHub Actions (`release` y `sanitize`).

## Estructura del proyecto

```text
myElin/
├── .github/
│   └── workflows/
│       └── ci.yml                  # CI con presets release y sanitize
├── bench/
│   └── bench_basic.cpp             # Benchmark de GEMM (8192x8192) y MLP denso
├── examples/
│   └── autograd_dot.cpp            # Ejemplo de exportación del grafo a Graphviz (.dot)
├── include/
│   └── myelin/
│       ├── autograd/
│       │   ├── autograd.hpp        # Operadores diferenciables, activaciones y pérdidas fusionadas
│       │   ├── dot_export.hpp      # Exportación del grafo computacional a Graphviz (.dot)
│       │   ├── no_grad.hpp         # NoGradGuard / GradModeGuard RAII (thread_local)
│       │   └── tensor.hpp          # TensorT<Scalar> con vistas Eigen, Device y backward()
│       ├── core/
│       │   ├── activations.hpp     # Activaciones vectorizadas y derivadas
│       │   ├── gradcheck.hpp       # Verificación numérica de gradientes (double)
│       │   ├── losses.hpp          # Pérdidas de regresión y clasificación fusionada
│       │   └── types.hpp           # Tipos RowMajor y traits float/double
│       ├── data/
│       │   ├── csv.hpp             # parse_csv, load_csv, write_csv y constructores de datasets
│       │   ├── dataloader.hpp      # DataLoaderT (range-for, shuffle determinista, drop_last)
│       │   ├── dataset.hpp         # BatchT, DatasetT, TensorDatasetT y train_val_split
│       │   └── preprocessing.hpp   # StandardScalerT, MinMaxScalerT, one_hot_encode y argmax_rows
│       ├── metrics/
│       │   └── metrics.hpp         # MSE/RMSE/MAE/R2, confusion_matrix y ClassificationReport
│       ├── nn/
│       │   ├── activations.hpp     # Módulos ReLU, LeakyReLU, Sigmoid, Tanh y Softmax
│       │   ├── containers.hpp      # SequentialT (train/eval, deduplicación de params/buffers y summary)
│       │   ├── dropout.hpp         # DropoutT invertido sobre autograd
│       │   ├── linear.hpp          # LinearT con InitScheme (Xavier/He/Zeros) y bias opcional
│       │   ├── module.hpp          # Clase base ModuleT (parameters/buffers) y PRNG thread_local
│       │   ├── norm.hpp            # BatchNorm1dT (running stats + Bessel + buffers) y LayerNormT
│       │   ├── sequential.hpp      # Modelo secuencial legado parametrizado por precisión
│       │   └── trainer.hpp         # TrainerT (fit, partial_fit, early stopping, evaluate, CSV history)
│       ├── optim/
│       │   ├── adam.hpp            # Adam (L2 acoplado) y AdamW (weight decay desacoplado)
│       │   ├── optimizer.hpp       # Clase base OptimizerT y clipping de gradientes
│       │   ├── rmsprop.hpp         # RMSprop (alpha, centered, momentum, weight decay)
│       │   ├── scheduler.hpp       # ConstantLR, StepLR, ExponentialLR, LinearWarmupLR y CosineAnnealingLR
│       │   └── sgd.hpp             # SGD (momentum, dampening, Nesterov, weight decay)
│       └── myelin.hpp              # Cabecera paraguas de la API pública
├── progression/                    # Hitos históricos ejecutables sobre el mismo problema
│   ├── 01_v1_manual_sgd.cpp        # Hito 01: v1.0.0 (backprop manual, Sigmoid, MSE, SGD)
│   ├── 02_core_precision_losses.cpp# Hito 02: v1.1.0 (float/double, LeakyReLU, SoftmaxCE, gradcheck)
│   ├── 03_autograd_graph.cpp       # Hito 03: Tensor, autograd, NoGradGuard y export .dot
│   ├── 04_optim_schedulers.cpp     # Hito 04: Nesterov, RMSprop, AdamW, clipping y CosineWarmup
│   ├── 05_nn_modules.cpp           # Hito 05: nn::Sequential, Linear, Dropout y train/eval
│   ├── 06_norm_and_dataloader.cpp  # Hito 06: BatchNorm1d, LayerNorm y DataLoader mini-batch
│   ├── 07_trainer_pipeline.cpp     # Hito 07: CSV, StandardScaler, Trainer, EarlyStopping y Report
│   ├── common.hpp                  # Dataset espiral 3-clases y utilidades de formato
│   └── README.md                   # Guía de los hitos progresivos
├── scripts/
│   └── generate_pytorch_reference.py # Generador determinista de referencia PyTorch (float64)
├── src/
│   ├── nn/
│   │   └── sequential.cpp          # Implementación e instanciación explícita float/double
│   └── main.cpp                    # Ejemplo mínimo ejecutable (XOR)
├── test/
│   ├── fixtures/
│   │   └── pytorch_reference.txt   # Fixture numérico de referencia en float64 (PyTorch)
│   ├── test_activations.cpp        # Tests de activaciones y estabilidad numérica
│   ├── test_autograd_graph.cpp     # Tests de nodos fusionados, NoGradGuard y export .dot
│   ├── test_autograd_ops.cpp       # Tests de operadores básicos y grafo dinámico
│   ├── test_data_metrics.cpp       # Tests de scalers, CSV, métricas y pipeline end-to-end
│   ├── test_gradcheck.cpp          # Tests de gradcheck y cadena MLP de 2 capas
│   ├── test_losses.cpp             # Tests de pérdidas y variantes fusionadas
│   ├── test_nn.cpp                 # Tests de Module, Linear, activaciones, Dropout y Sequential
│   ├── test_norm_data.cpp          # Tests de BatchNorm1d, LayerNorm, TensorDataset y DataLoader
│   ├── test_optim.cpp              # Tests de SGD, RMSprop, Adam/AdamW, clipping y XOR
│   ├── test_precision.cpp          # Tests de precisión float/double y reproducibilidad
│   ├── test_pytorch_parity.cpp     # Validación cruzada numérica en double frente a PyTorch
│   ├── test_scheduler.cpp          # Tests de los 5 LR schedulers y reset/resume
│   ├── test_smoke.cpp              # Tests automáticos (mini-batch, XOR, validaciones)
│   ├── test_tensor.cpp             # Tests de Tensor, vistas externas y gradientes
│   └── test_trainer.cpp            # Tests de Trainer, early stopping, buffers BN, partial_fit y CSV
├── .gitignore
├── CMakeLists.txt
├── CMakePresets.json
├── LICENSE
└── README.md
```

## Requisitos

- Compilador compatible con C++17 (`GCC` o `Clang`).
- CMake >= 3.20 y Ninja (para los presets de `CMakePresets.json`).
- Eigen >= 3.3 (`libeigen3-dev` en Ubuntu/Debian).
- OpenMP (opcional; se desactiva automáticamente en el perfil `sanitize`).
- Graphviz (`dot`, opcional; para renderizar los grafos de _autograd_ exportados en formato `.dot`).

## Compilación y pruebas

```sh
git clone https://github.com/andreumc/myElin.git
cd myElin

# Release (OpenMP + -O3 -march=native)
cmake --preset release
cmake --build --preset release
ctest --preset release
./build/release/myelin

# Depuración con AddressSanitizer y UndefinedBehaviorSanitizer
cmake --preset sanitize
cmake --build --preset sanitize
ctest --preset sanitize

# Benchmark GEMM + MLP
cmake --preset bench
cmake --build --preset bench --target bench_basic
./build/bench/bench_basic
```

Para exponer `compile_commands.json` a `clangd` en la raíz del repositorio:

```sh
ln -sf build/release/compile_commands.json compile_commands.json
```

> **Paridad numérica con PyTorch:** el fixture de referencia en `float64` ya viene
> versionado en `test/fixtures/pytorch_reference.txt`, por lo que `test_pytorch_parity`
> se ejecuta en CTest y en CI sin necesidad de instalar Python ni PyTorch. Si se
> desea regenerarlo localmente con PyTorch instalado:
>
> ```sh
> python3 scripts/generate_pytorch_reference.py
> ```

## Uso rápido

```cpp
#include <myelin/myelin.hpp>

namespace nn = myelin::nn;
namespace optim = myelin::optim;
namespace data = myelin::data;

nn::manual_seed(42ULL);
data::TensorDatasetf ds(X, y);

nn::Sequential model;
model.emplace<nn::Linear>(2, 12, true, nn::InitScheme::XavierUniform)
    .emplace<nn::Tanh>()
    .emplace<nn::Linear>(12, 1, true, nn::InitScheme::XavierUniform);

optim::AdamW opt(model.parameters(), 0.05f, 0.9f, 0.999f, 1e-8f, 1e-4f);
optim::CosineAnnealingLR sched(opt, 300, 0.005f, 15, 0.1f);
nn::Trainer trainer(model, opt, myelin::Loss::BCEWithLogits, &sched);

nn::FitConfig cfg;
cfg.epochs = 300;
cfg.batch_size = 0; // 0 = full-batch

trainer.fit(ds, cfg);
myelin::Matrixf logits = trainer.predict(X);
```

## Progresión histórica (`progression/`)

La carpeta [progression/](progression/README.md) compila 7 ejecutables
(`MYELIN_BUILD_PROGRESSION=ON` por defecto, fuera de CTest) que resuelven el
mismo problema de clasificación no lineal (espiral de 3 clases) usando solo las
capacidades disponibles en cada hito de la librería:

```sh
# Ejecutar toda la progresión en orden
for prog in ./build/release/prog_*; do "$prog"; done

# O un hito concreto con detalle época a época
./build/release/prog_05_nn_modules --verbose
```

## Visualización del grafo de autograd (Graphviz)

Cualquier tensor resultante de operaciones diferenciables puede exportarse a
formato `.dot` con `myelin::export_dot(root, nombre)` o guardarse en disco con
`myelin::write_dot_file(root, ruta, nombre)`. Los parámetros entrenables
(`requires_grad=true`) se muestran en azul, las constantes con borde discontinuo
y las operaciones como elipses.

El repositorio incluye el ejemplo `example_autograd_dot` (compilado con
`-DMYELIN_BUILD_EXAMPLES=ON`, activado por defecto):

```sh
# Generar y renderizar directamente en SVG (sin archivos temporales en el repo)
./build/release/example_autograd_dot | dot -Tsvg -o /tmp/mlp_autograd.svg

# O guardar el archivo .dot en disco y renderizarlo después
./build/release/example_autograd_dot /tmp/mlp_autograd.dot
dot -Tpng /tmp/mlp_autograd.dot -o /tmp/mlp_autograd.png

# También incluye un grafo en diamante con nodos compartidos
./build/release/example_autograd_dot --diamond | dot -Tsvg -o /tmp/diamond.svg
```

Si no tienes Graphviz instalado (`sudo apt install graphviz` en Ubuntu/Debian),
puedes ejecutar `./build/release/example_autograd_dot` sin argumentos y pegar la
salida DOT en cualquier visor online de Graphviz.

## Hoja de ruta

- **v1.1.0 (completada):** modularización en `include/myelin/`, precisión
  parametrizada (`float`/`double`), `LeakyReLU`/`Tanh`/`Softmax`, pérdidas
  fusionadas (`BCEWithLogits`, `SoftmaxCrossEntropy`) y verificación numérica de
  gradientes (_gradcheck_ en `double`).
- **v2.0.0:** motor de _autograd_ dinámico (`Tensor` con abstracción `Device`
  preparada para GPU), `NoGradGuard` y exportación `.dot`; optimizadores
  desacoplados (`SGD` momentum/Nesterov, `RMSprop`, `AdamW`, _clipping_,
  _LR schedulers_); capas modulares (`Module`, `Dense`, `Dropout`) con camino
  de inferencia desacoplado; `DataLoader`/CSV/preprocesado; validación con
  _early stopping_ y `partial_fit`; referencia cruzada frente a NumPy/PyTorch;
  empaquetado CMake (`install()`, `myelinConfig.cmake` y `FetchContent`).
- **v2.1.0:** métricas de evaluación (`accuracy`, matriz de confusión, `F1`,
  $R^2$, logger CSV) y serialización binaria versionada con checkpoints del
  optimizador.
- **v2.2.0:** cuantización PTQ `int8` con inferencia entera (`int8 -> int32`),
  `InferenceEngine` _zero-allocation_ con benchmark de latencia p99,
  interoperabilidad con PyTorch y `mini_ml_c`, y ejemplo _end-to-end_ orientado
  a robótica/sensores.
- **v3.0.0 – v3.2.0 (etapa opcional):** series temporales (`LayerNorm`, `GELU`,
  `Conv1D`), visión ligera (`Tensor4D`, `Conv2D`, _pooling_, `BatchNorm2D`) y
  backend opcional CUDA (`cuBLAS` y _kernels_ propios tras
  `-DMYELIN_ENABLE_CUDA=ON`, manteniendo CPU/Eigen por defecto).

## Licencia

Distribuido bajo licencia MIT. Consulta [LICENSE](LICENSE) para más detalles.
