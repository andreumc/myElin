#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

#include <myelin/myelin.hpp>

using myelin::Matrixd;
using myelin::Matrixf;
using myelin::MatrixT;
using myelin::NoGradGuard;
using myelin::TensorT;
namespace data = myelin::data;
namespace infer = myelin::infer;
namespace io = myelin::io;
namespace nn = myelin::nn;

namespace {

int g_failures = 0;

void check(bool cond, const char *msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << '\n';
    ++g_failures;
  }
}

template <typename Exc, typename Fn>
void check_throws(Fn &&fn, const char *msg) {
  bool caught = false;
  try {
    fn();
  } catch (const Exc &) {
    caught = true;
  } catch (...) {
    caught = false;
  }
  check(caught, msg);
}

template <typename DerivedA, typename DerivedB>
void check_matrix_allclose(const Eigen::MatrixBase<DerivedA> &actual,
                           const Eigen::MatrixBase<DerivedB> &expected,
                           double atol, double rtol, const char *msg) {
  if (actual.rows() != expected.rows() || actual.cols() != expected.cols()) {
    std::cerr << "FAIL: " << msg << " (formas distintas)\n";
    ++g_failures;
    return;
  }
  double worst_err = 0.0;
  double worst_tol = 0.0;
  bool ok = true;
  for (Eigen::Index r = 0; r < actual.rows(); ++r) {
    for (Eigen::Index c = 0; c < actual.cols(); ++c) {
      const double a = static_cast<double>(actual(r, c));
      const double e = static_cast<double>(expected(r, c));
      if (!std::isfinite(a) || !std::isfinite(e)) {
        ok = false;
        worst_err = std::numeric_limits<double>::infinity();
        break;
      }
      const double diff = std::abs(a - e);
      const double tol = atol + rtol * std::max(std::abs(a), std::abs(e));
      if (diff > tol) {
        ok = false;
        if (diff > worst_err) {
          worst_err = diff;
          worst_tol = tol;
        }
      }
    }
  }
  if (!ok) {
    std::cerr << "FAIL: " << msg << " (worst_err=" << worst_err
              << ", tol=" << worst_tol << ")\n";
    ++g_failures;
  }
}

template <typename Scalar>
void test_full_folding_order_and_immutability(double atol, double rtol) {
  nn::manual_seed(2026ULL);

  // Arquitectura diseñada para validar el orden exacto:
  //   StandardScaler (con col constante)
  //   -> Linear(4->8, bias=false) -> BatchNorm1d(8, affine=true) -> LeakyReLU
  //   -> Dropout(0.3) -> Linear(8->5, bias=true) -> Dropout(0.2)
  //   -> BatchNorm1d(5, affine=false) -> Tanh -> Linear(5->3, bias=true)
  // Al podar Dropout en el paso 1, Linear(8->5) y BatchNorm1d(5, affine=false)
  // quedan adyacentes y se pliegan en el paso 2.
  nn::SequentialT<Scalar> model;
  model
      .template emplace<nn::LinearT<Scalar>>(4, 8, false,
                                             nn::InitScheme::HeNormal)
      .template emplace<nn::BatchNorm1dT<Scalar>>(
          8, static_cast<Scalar>(1e-4), static_cast<Scalar>(0.2), true, true)
      .template emplace<nn::LeakyReLUT<Scalar>>(static_cast<Scalar>(0.15))
      .template emplace<nn::DropoutT<Scalar>>(static_cast<Scalar>(0.3))
      .template emplace<nn::LinearT<Scalar>>(8, 5, true,
                                             nn::InitScheme::XavierUniform)
      .template emplace<nn::DropoutT<Scalar>>(static_cast<Scalar>(0.2))
      .template emplace<nn::BatchNorm1dT<Scalar>>(
          5, static_cast<Scalar>(1e-3), static_cast<Scalar>(0.15), false, true)
      .template emplace<nn::TanhT<Scalar>>()
      .template emplace<nn::LinearT<Scalar>>(5, 3, true,
                                             nn::InitScheme::XavierNormal);

  // Parámetros no triviales en BN0
  auto *bn0 = dynamic_cast<nn::BatchNorm1dT<Scalar> *>(model[1].get());
  bn0->weight().matrix() << static_cast<Scalar>(1.2), static_cast<Scalar>(0.8),
      static_cast<Scalar>(1.4), static_cast<Scalar>(0.7),
      static_cast<Scalar>(1.1), static_cast<Scalar>(0.9),
      static_cast<Scalar>(1.3), static_cast<Scalar>(0.6);
  bn0->bias().matrix() << static_cast<Scalar>(0.1), static_cast<Scalar>(-0.2),
      static_cast<Scalar>(0.3), static_cast<Scalar>(-0.1),
      static_cast<Scalar>(0.05), static_cast<Scalar>(-0.15),
      static_cast<Scalar>(0.2), static_cast<Scalar>(-0.05);

  // Datos con escalas dispares y columna 3 constante (5.0)
  MatrixT<Scalar> x_train(4, 4);
  x_train << static_cast<Scalar>(120.0), static_cast<Scalar>(-0.04),
      static_cast<Scalar>(3.2), static_cast<Scalar>(5.0),
      static_cast<Scalar>(80.0), static_cast<Scalar>(0.02),
      static_cast<Scalar>(-1.7), static_cast<Scalar>(5.0),
      static_cast<Scalar>(152.0), static_cast<Scalar>(0.07),
      static_cast<Scalar>(0.5), static_cast<Scalar>(5.0),
      static_cast<Scalar>(98.0), static_cast<Scalar>(-0.01),
      static_cast<Scalar>(2.1), static_cast<Scalar>(5.0);

  data::StandardScalerT<Scalar> scaler;
  const MatrixT<Scalar> x_tr_scaled = scaler.fit_transform(x_train);

  // Dos pasadas en train() para poblar running_mean y running_var
  (void)model(TensorT<Scalar>::from_matrix(x_tr_scaled, false));
  (void)model(TensorT<Scalar>::from_matrix(
      x_tr_scaled * static_cast<Scalar>(1.15), false));

  auto folded = infer::fold_model<Scalar>(model, &scaler, {{"folded", "true"}});

  check(folded.stats.original_layers == 9U &&
            folded.stats.folded_layers == 5U &&
            folded.stats.dropouts_pruned == 2U &&
            folded.stats.batchnorms_folded == 2U &&
            folded.stats.batchnorms_kept == 0U && folded.stats.scaler_folded,
        "Estadísticas de plegado completo incorrectas");
  check(!folded.package.scaler.has_value() &&
            !folded.explicit_input_affine.has_value(),
        "StandardScaler plegado no debe dejar scaler residual");
  check(!folded.package.model.is_training(),
        "El modelo plegado debe quedar en modo eval()");

  // Evaluación original vs plegada (batch=4 y batch=1) sobre entradas CRUDAS
  MatrixT<Scalar> x_eval(4, 4);
  x_eval << static_cast<Scalar>(110.5), static_cast<Scalar>(0.03),
      static_cast<Scalar>(-0.8), static_cast<Scalar>(5.0),
      static_cast<Scalar>(135.0), static_cast<Scalar>(-0.02),
      static_cast<Scalar>(1.9), static_cast<Scalar>(5.0),
      static_cast<Scalar>(92.0), static_cast<Scalar>(0.05),
      static_cast<Scalar>(0.1), static_cast<Scalar>(5.0),
      static_cast<Scalar>(105.0), static_cast<Scalar>(-0.03),
      static_cast<Scalar>(-2.4), static_cast<Scalar>(5.0);
  MatrixT<Scalar> x_single = x_eval.topRows(1);

  nn::EvalGuard eval_orig(model);
  NoGradGuard ng;

  const TensorT<Scalar> y_orig_b4 =
      model(TensorT<Scalar>::from_matrix(scaler.transform(x_eval), false));
  const TensorT<Scalar> y_fold_b4 =
      folded.package.model(TensorT<Scalar>::from_matrix(x_eval, false));
  check_matrix_allclose(y_fold_b4.const_view(), y_orig_b4.const_view(), atol,
                        rtol, "Equivalencia plegado completo (batch=4)");

  const TensorT<Scalar> y_orig_b1 =
      model(TensorT<Scalar>::from_matrix(scaler.transform(x_single), false));
  const TensorT<Scalar> y_fold_b1 =
      folded.package.model(TensorT<Scalar>::from_matrix(x_single, false));
  check_matrix_allclose(y_fold_b1.const_view(), y_orig_b1.const_view(), atol,
                        rtol, "Equivalencia plegado completo (batch=1)");

  // Serialización .myelin del modelo plegado
  const auto blob = io::serialize_model<Scalar>(folded.package.model, nullptr,
                                                folded.package.metadata);
  auto reloaded = io::deserialize_model<Scalar>(blob);
  nn::EvalGuard eval_reloaded(reloaded.model);
  const TensorT<Scalar> y_reloaded =
      reloaded.model(TensorT<Scalar>::from_matrix(x_eval, false));
  check_matrix_allclose(y_reloaded.const_view(), y_fold_b4.const_view(), 0.0,
                        0.0, "Round-trip .myelin del modelo plegado");

  // Inmutabilidad: mutar el modelo original no debe afectar al plegado
  auto *orig_lin0 = dynamic_cast<nn::LinearT<Scalar> *>(model[0].get());
  orig_lin0->weight().matrix().setZero();
  const TensorT<Scalar> y_fold_after =
      folded.package.model(TensorT<Scalar>::from_matrix(x_eval, false));
  check_matrix_allclose(y_fold_after.const_view(), y_fold_b4.const_view(), 0.0,
                        0.0, "El modelo plegado debe ser independiente del original");
}

void test_non_adjacent_preserves_explicit_affine() {
  nn::manual_seed(77ULL);

  // 1) StandardScaler -> ReLU -> Linear: StandardScaler NO puede absorberse
  {
    nn::Sequentiald model;
    model.emplace<nn::ReLUd>()
        .emplace<nn::Lineard>(3, 2, true, nn::InitScheme::XavierUniform);

    Matrixd x_tr(3, 3);
    x_tr << 10.0, -2.0, 5.0,
            20.0,  0.0, 5.0,
            30.0,  2.0, 5.0;
    data::StandardScalerd scaler;
    (void)scaler.fit(x_tr);

    auto folded = infer::fold_model(model, &scaler);
    check(!folded.stats.scaler_folded && folded.package.scaler.has_value() &&
              folded.explicit_input_affine.has_value(),
          "StandardScaler seguido de ReLU no debe plegarse");

    const Matrixd x_scaled = scaler.transform(x_tr);
    const Matrixd x_aff = folded.explicit_input_affine->apply(x_tr);
    check_matrix_allclose(x_aff, x_scaled, 1e-12, 1e-12,
                          "explicit_input_affine debe igualar StandardScaler");

    nn::EvalGuard g_orig(model);
    NoGradGuard ng;
    const auto y_orig = model(TensorT<double>::from_matrix(x_scaled, false));
    const auto y_fold =
        folded.package.model(TensorT<double>::from_matrix(x_aff, false));
    check_matrix_allclose(y_fold.const_view(), y_orig.const_view(), 1e-12,
                          1e-12, "Salida con etapa afín explícita de scaler");
  }

  // 2) StandardScaler -> BatchNorm1d -> Linear: ni BN ni Scaler adyacen a Linear
  {
    nn::Sequentiald model;
    model.emplace<nn::BatchNorm1dd>(3, 1e-5, 0.2, true, true)
        .emplace<nn::Lineard>(3, 2, true, nn::InitScheme::XavierUniform);

    Matrixd x(4, 3);
    x << 1.0, 2.0, 3.0,
         2.0, 4.0, 6.0,
         3.0, 6.0, 9.0,
         4.0, 8.0, 12.0;
    data::StandardScalerd scaler;
    const Matrixd xs = scaler.fit_transform(x);
    (void)model(TensorT<double>::from_matrix(xs, false));

    auto folded = infer::fold_model(model, &scaler);
    check(!folded.stats.scaler_folded && folded.stats.batchnorms_folded == 0U &&
              folded.stats.batchnorms_kept == 1U &&
              folded.stats.folded_layers == 2U,
          "BN inicial y Scaler sin Linear inicial no deben plegarse");

    const auto *bn_kept =
        dynamic_cast<const nn::BatchNorm1dd *>(folded.package.model[0].get());
    check(bn_kept != nullptr, "La capa 0 debe seguir siendo BatchNorm1d");
    const auto bn_aff = infer::extract_batchnorm_affine(*bn_kept);

    nn::EvalGuard g_orig(model);
    NoGradGuard ng;
    const auto bn_out_direct =
        model[0]->forward(TensorT<double>::from_matrix(xs, false));
    check_matrix_allclose(bn_aff.apply(xs), bn_out_direct.const_view(), 1e-12,
                          1e-12,
                          "extract_batchnorm_affine debe igualar BN en eval()");
  }

  // 3) Linear -> ReLU -> BatchNorm1d -> Linear: BN separado por ReLU no se pliega
  {
    nn::Sequentiald model;
    model.emplace<nn::Lineard>(3, 4, true, nn::InitScheme::HeNormal)
        .emplace<nn::ReLUd>()
        .emplace<nn::BatchNorm1dd>(4, 1e-5, 0.2, true, true)
        .emplace<nn::Lineard>(4, 2, true, nn::InitScheme::XavierNormal);

    Matrixd x(4, 3);
    x << 0.5, -1.2, 0.8, -0.3, 1.4, 0.2, 1.1, 0.3, -0.9, -0.8, -0.4, 1.5;
    (void)model(TensorT<double>::from_matrix(x, false));

    auto folded = infer::fold_model(model);
    check(folded.stats.batchnorms_folded == 0U &&
              folded.stats.batchnorms_kept == 1U &&
              folded.stats.folded_layers == 4U,
          "BN tras ReLU no debe plegarse en la Linear anterior");

    nn::EvalGuard g_orig(model);
    NoGradGuard ng;
    const auto y_orig = model(TensorT<double>::from_matrix(x, false));
    const auto y_fold =
        folded.package.model(TensorT<double>::from_matrix(x, false));
    check_matrix_allclose(y_fold.const_view(), y_orig.const_view(), 1e-12,
                          1e-12, "Equivalencia con BN no adyacente conservado");
  }

  // 4) BatchNorm1d con track_running_stats=false no puede plegarse estáticamente
  {
    nn::Sequentiald model;
    model.emplace<nn::Lineard>(3, 4, true, nn::InitScheme::HeNormal)
        .emplace<nn::BatchNorm1dd>(4, 1e-5, 0.1, true, false);
    auto folded = infer::fold_model(model);
    check(folded.stats.batchnorms_folded == 0U &&
              folded.stats.batchnorms_kept == 1U,
          "BN con track_running_stats=false no debe plegarse");

    const auto *bn_no_track =
        dynamic_cast<const nn::BatchNorm1dd *>(model[1].get());
    check_throws<std::invalid_argument>(
        [&]() { (void)infer::extract_batchnorm_affine(*bn_no_track); },
        "extract_batchnorm_affine sin running stats debe lanzar");
  }

  // 5) Dos BatchNorm1d seguidos tras Linear se pliegan ambos en la misma Linear
  {
    nn::Sequentiald model;
    model.emplace<nn::Lineard>(3, 4, false, nn::InitScheme::HeNormal)
        .emplace<nn::BatchNorm1dd>(4, 1e-5, 0.3, true, true)
        .emplace<nn::BatchNorm1dd>(4, 1e-4, 0.2, false, true);

    Matrixd x(4, 3);
    x << 1.2, -0.5, 0.7, -0.9, 1.4, 0.3, 0.4, 0.8, -1.1, -0.2, -0.6, 1.3;
    (void)model(TensorT<double>::from_matrix(x, false));

    auto folded = infer::fold_model(model);
    check(folded.stats.batchnorms_folded == 2U &&
              folded.stats.folded_layers == 1U,
          "Dos BN consecutivos tras Linear deben plegarse en 1 sola Linear");

    nn::EvalGuard g_orig(model);
    NoGradGuard ng;
    const auto y_orig = model(TensorT<double>::from_matrix(x, false));
    const auto y_fold =
        folded.package.model(TensorT<double>::from_matrix(x, false));
    check_matrix_allclose(y_fold.const_view(), y_orig.const_view(), 1e-12,
                          1e-12, "Equivalencia con doble BN plegado");
  }
}

template <typename Scalar>
void test_pytorch_fixture_folding(const std::string &fixtures_dir,
                                  const std::string &tag, double atol,
                                  double rtol) {
  auto pkg = io::load_model_package<Scalar>(
      fixtures_dir + "/pytorch_model_" + tag + ".myelin");
  auto folded = infer::fold_model(pkg);

  // El fixture de PyTorch tiene 11 capas + StandardScaler:
  // 1 Dropout podado + 2 BatchNorm1d plegados (LayerNorm se conserva) => 8 capas
  check(folded.stats.original_layers == 11U &&
            folded.stats.folded_layers == 8U &&
            folded.stats.dropouts_pruned == 1U &&
            folded.stats.batchnorms_folded == 2U &&
            folded.stats.batchnorms_kept == 0U && folded.stats.scaler_folded,
        "Estadísticas de plegado del fixture PyTorch incorrectas");

  MatrixT<Scalar> x_raw(3, 4);
  x_raw << static_cast<Scalar>(12.5), static_cast<Scalar>(-0.04),
      static_cast<Scalar>(3.2), static_cast<Scalar>(5.0),
      static_cast<Scalar>(8.0), static_cast<Scalar>(0.02),
      static_cast<Scalar>(-1.7), static_cast<Scalar>(5.0),
      static_cast<Scalar>(15.2), static_cast<Scalar>(0.07),
      static_cast<Scalar>(0.5), static_cast<Scalar>(5.0);

  nn::EvalGuard g_orig(pkg.model);
  NoGradGuard ng;
  const auto y_orig = pkg.model(
      TensorT<Scalar>::from_matrix(pkg.scaler->transform(x_raw), false));
  const auto y_fold =
      folded.package.model(TensorT<Scalar>::from_matrix(x_raw, false));

  check_matrix_allclose(y_fold.const_view(), y_orig.const_view(), atol, rtol,
                        "Fixture PyTorch plegado vs original");
}

void test_validations() {
  check_throws<std::invalid_argument>(
      []() {
        nn::Sequential empty_m;
        (void)infer::fold_model(empty_m);
      },
      "fold_model sobre Sequential vacío debe lanzar");

  check_throws<std::invalid_argument>(
      []() {
        nn::Sequential only_drop;
        only_drop.emplace<nn::Dropout>(0.5f);
        (void)infer::fold_model(only_drop);
      },
      "fold_model sobre modelo con solo Dropout debe lanzar");

  check_throws<std::invalid_argument>(
      []() {
        nn::Sequential m;
        m.emplace<nn::Linear>(3, 2);
        data::StandardScaler unfitted;
        (void)infer::fold_model(m, &unfitted);
      },
      "fold_model con StandardScaler sin ajustar debe lanzar");

  check_throws<std::invalid_argument>(
      []() {
        nn::Sequentiald m;
        m.emplace<nn::Lineard>(3, 2);
        Matrixd x = Matrixd::Ones(2, 4);
        data::StandardScalerd sc;
        (void)sc.fit(x);
        (void)infer::fold_model(m, &sc);
      },
      "fold_model con StandardScaler de dimensiones distintas debe lanzar");

  check_throws<std::invalid_argument>(
      []() {
        nn::Sequentiald m;
        m.emplace<nn::Lineard>(3, 4).emplace<nn::BatchNorm1dd>(5);
        (void)infer::fold_model(m);
      },
      "fold_model con Linear.out != BatchNorm.num_features debe lanzar");
}

} // namespace

int main(int argc, char **argv) {
  std::string fixtures_dir = std::string(MYELIN_SOURCE_DIR) + "/test/fixtures";
  if (argc > 1) {
    fixtures_dir = argv[1];
  }

  test_full_folding_order_and_immutability<float>(1e-6, 1e-5);
  test_full_folding_order_and_immutability<double>(1e-12, 1e-12);
  test_non_adjacent_preserves_explicit_affine();
  test_pytorch_fixture_folding<float>(fixtures_dir, "f32", 1e-6, 1e-5);
  test_pytorch_fixture_folding<double>(fixtures_dir, "f64", 1e-12, 1e-12);
  test_validations();

  if (g_failures > 0) {
    std::cerr << "test_folding: " << g_failures << " fallos.\n";
    return 1;
  }

  std::cout << "test_folding: OK\n";
  return 0;
}
