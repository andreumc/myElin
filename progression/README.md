# Progresión histórica de `myElin` (`progression/`)

Esta carpeta recoge la evolución real de la librería hito a hito sobre **el
mismo problema** (espiral no lineal de 3 clases con ruido gaussiano, 360
muestras de entrenamiento y 300 de validación, arquitectura `2 -> 64 -> 64 -> 3`,
300 épocas). Cada programa utiliza únicamente las capacidades desbloqueadas
hasta ese punto del historial Git.

## Hitos disponibles

| Ejecutable                      | Hito / Commits                   | Qué desbloquea respecto al anterior                                                                                                       |
| :------------------------------ | :------------------------------- | :---------------------------------------------------------------------------------------------------------------------------------------- |
| `prog_01_v1_manual_sgd`         | `v1.0.0` (`a1e9e5a` → `ae19c5b`) | Matrices `float32`, `Sigmoid`, `MSE`, regla de la cadena y SGD escritos a mano.                                                           |
| `prog_02_core_precision_losses` | `v1.1.0` (`86f1114` → `c6a55a3`) | Precisión `float`/`double`, `LeakyReLU` + He, `SoftmaxCrossEntropy` fusionada y `gradcheck`.                                              |
| `prog_03_autograd_graph`        | Autograd (`1bd429a` → `3f79fa0`) | `Tensor`, grafo dinámico, `backward()` automático, `NoGradGuard` y exportación `.dot`.                                                    |
| `prog_04_optim_schedulers`      | Optim (`bf9fb01` → `38dd633`)    | `SGD(Nesterov)`, `RMSprop`, `AdamW`, `clip_grad_norm` y `CosineAnnealingLR` con _warmup_.                                                 |
| `prog_05_nn_modules`            | Commit 11                        | `nn::Sequential`, `nn::Linear`, activaciones como módulos, `nn::Dropout` y `train()`/`eval()`.                                            |
| `prog_06_norm_and_dataloader`   | Commit 12                        | `nn::BatchNorm1d`, `nn::LayerNorm`, `data::TensorDataset`, `data::DataLoader` con _mini-batches_ y prueba de estrés con escalas dispares. |
| `prog_07_trainer_pipeline`      | Commits 13–14                    | Pipeline completo: carga CSV, `StandardScaler`, `nn::Trainer` con _early stopping_ + restauración de pesos/buffers, `partial_fit` y `ClassificationReport` con matriz de confusión. |
| `prog_08_inference_int8`        | `v2.2.0` (Commits 21–24)         | Ciclo completo de despliegue en CPU: entrenamiento con `StandardScaler`/`BatchNorm1d`/`Dropout`, serialización `.myelin` v1, plegado algebraico (`fold_model`), cuantización PTQ `int8 -> int32` (`quantize_ptq`) e inferencia _zero-allocation_ con `InferenceEngine` comparando exactitud, tamaño de archivo y latencias `p50`/`p95`/`p99`. |

## Cómo ejecutarlos

```sh
cmake --preset release && cmake --build --preset release

# Ejecutar un hito concreto (añade --verbose para ver época a época)
./build/release/prog_01_v1_manual_sgd
./build/release/prog_05_nn_modules --verbose

# Recorrer toda la progresión de principio a fin
for prog in ./build/release/prog_*; do "$prog"; done
```
