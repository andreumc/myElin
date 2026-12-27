#include <cmath>
#include <cstddef>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <unordered_set>
#include <vector>

#include <myelin/myelin.hpp>

using myelin::check_gradient;
using myelin::Matrixd;
using myelin::Matrixf;
using myelin::NoGradGuard;
using myelin::softmax_cross_entropy_loss;
using myelin::sum;
using myelin::Tensord;
using myelin::Tensorf;
namespace nn = myelin::nn;
namespace optim = myelin::optim;
namespace data = myelin::data;

namespace {

int g_failures = 0;

void check(bool cond, const char *msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << '\n';
    ++g_failures;
  }
}

bool approx(double a, double b, double tol = 1e-10) {
  return std::isfinite(a) && std::isfinite(b) && std::abs(a - b) <= tol;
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

void test_batchnorm1d_forward_and_running_stats() {
  // col 0: [1, 3, 5, 7] -> mean=4, var_biased=5, var_unbiased=20/3
  // col 1: [-2, 0, 2, 4] -> mean=1, var_biased=5, var_unbiased=20/3
  Matrixd mX(4, 2);
  mX << 1.0, -2.0,
        3.0,  0.0,
        5.0,  2.0,
        7.0,  4.0;
  Tensord X = Tensord::from_matrix(mX, true);

  nn::BatchNorm1dd bn(2, 1e-5, 0.2, true, true);
  check(bn.num_parameters() == 4, "BatchNorm1d(2) affine debe tener 4 params");
  check(bn.num_batches_tracked() == 0, "num_batches_tracked inicial == 0");

  Tensord y = bn(X);
  check(bn.num_batches_tracked() == 1, "num_batches_tracked debe ser 1");

  const auto yv = y.const_view();
  for (Eigen::Index c = 0; c < 2; ++c) {
    const double col_mean = yv.col(c).mean();
    const double col_var = (yv.col(c).array() - col_mean).square().mean();
    check(approx(col_mean, 0.0, 1e-12), "BatchNorm1d salida media != 0");
    check(approx(col_var, 5.0 / (5.0 + 1e-5), 1e-12),
          "BatchNorm1d salida varianza incorrecta");
  }

  // Running stats con Bessel (momentum = 0.2):
  // running_mean = 0.8 * 0 + 0.2 * [4, 1] = [0.8, 0.2]
  // running_var  = 0.8 * 1 + 0.2 * (20/3)
  check(approx(bn.running_mean()(0), 0.8) && approx(bn.running_mean()(1), 0.2),
        "BatchNorm1d running_mean incorrecto");
  const double expected_rvar = 0.8 * 1.0 + 0.2 * (20.0 / 3.0);
  check(approx(bn.running_var()(0), expected_rvar) &&
            approx(bn.running_var()(1), expected_rvar),
        "BatchNorm1d running_var (Bessel) incorrecto");

  // En eval() admite batch_size=1 y no modifica running stats
  bn.eval();
  Matrixd mSingle(1, 2);
  mSingle << 2.8, 1.2;
  Tensord X1 = Tensord::from_matrix(mSingle, false);
  Tensord y1 = bn(X1);
  check(bn.num_batches_tracked() == 1,
        "eval() no debe actualizar num_batches_tracked");
  const double exp0 = (2.8 - 0.8) / std::sqrt(expected_rvar + 1e-5);
  const double exp1 = (1.2 - 0.2) / std::sqrt(expected_rvar + 1e-5);
  check(approx(y1(0, 0), exp0) && approx(y1(0, 1), exp1),
        "BatchNorm1d en eval() debe normalizar usando running stats");

  bn.reset_running_stats();
  check(bn.num_batches_tracked() == 0 && bn.running_mean().isZero() &&
            bn.running_var().isOnes(),
        "reset_running_stats() debe restaurar 0 / 1 / 0");

  {
    bn.train();
    NoGradGuard ng;
    Tensord yn = bn(X);
    check(!yn.requires_grad() && yn.is_leaf(),
          "BatchNorm1d bajo NoGradGuard no debe registrar grafo");
  }

  {
    nn::BatchNorm1dd bn_plain(2, 1e-5, 0.1, false, false);
    check(bn_plain.parameters().empty(),
          "BatchNorm1d(affine=false) no debe exponer parámetros");
    check_throws<std::logic_error>(
        [&]() { (void)bn_plain.weight(); },
        "weight() con affine=false debe lanzar logic_error");
    check_throws<std::logic_error>(
        [&]() { (void)bn_plain.running_mean(); },
        "running_mean() con track_running_stats=false debe lanzar logic_error");
  }
}

void test_batchnorm1d_gradcheck() {
  Matrixd mX(4, 3);
  mX <<  0.6, -1.2,  0.4,
        -0.8,  0.5,  1.5,
         1.3,  0.9, -0.7,
        -0.2, -0.4,  0.8;
  Matrixd mG(4, 3);
  mG <<  0.7, -0.5,  1.1,
        -0.3,  0.8, -0.6,
         0.4, -0.9,  0.2,
         1.2,  0.3, -0.8;

  // 1) train() con affine=true
  {
    nn::BatchNorm1dd bn(3, 1e-5, 0.1, true, true);
    bn.weight().matrix() << 1.3, 0.7, -0.9;
    bn.bias().matrix() << 0.2, -0.4, 0.5;

    Tensord X = Tensord::from_matrix(mX, true);
    Tensord G = Tensord::from_matrix(mG, false);

    auto forward = [&]() { return sum(bn(X) * G); };
    Tensord out = forward();
    check(out.num_parents() == 1, "sum debe tener 1 padre");
    out.backward();

    check(check_gradient(X.matrix(), X.const_grad(),
                         [&]() { return forward().item(); })
              .passed,
          "BatchNorm1d train() gradcheck X");
    check(check_gradient(bn.weight().matrix(), bn.weight().const_grad(),
                         [&]() { return forward().item(); })
              .passed,
          "BatchNorm1d train() gradcheck gamma");
    check(check_gradient(bn.bias().matrix(), bn.bias().const_grad(),
                         [&]() { return forward().item(); })
              .passed,
          "BatchNorm1d train() gradcheck beta");
  }

  // 2) eval() con running stats no triviales
  {
    nn::BatchNorm1dd bn(3, 1e-5, 0.5, true, true);
    bn.weight().matrix() << 1.4, -0.6, 0.8;
    bn.bias().matrix() << -0.3, 0.1, 0.7;

    (void)bn(Tensord::from_matrix(mX, false));
    bn.eval();

    Tensord X = Tensord::from_matrix(mX, true);
    Tensord G = Tensord::from_matrix(mG, false);

    auto forward = [&]() { return sum(bn(X) * G); };
    forward().backward();

    check(check_gradient(X.matrix(), X.const_grad(),
                         [&]() { return forward().item(); })
              .passed,
          "BatchNorm1d eval() gradcheck X");
    check(check_gradient(bn.weight().matrix(), bn.weight().const_grad(),
                         [&]() { return forward().item(); })
              .passed,
          "BatchNorm1d eval() gradcheck gamma");
    check(check_gradient(bn.bias().matrix(), bn.bias().const_grad(),
                         [&]() { return forward().item(); })
              .passed,
          "BatchNorm1d eval() gradcheck beta");
  }

  // 3) affine=false en train()
  {
    nn::BatchNorm1dd bn(3, 1e-5, 0.1, false, true);
    Tensord X = Tensord::from_matrix(mX, true);
    Tensord G = Tensord::from_matrix(mG, false);

    auto forward = [&]() { return sum(bn(X) * G); };
    forward().backward();

    check(check_gradient(X.matrix(), X.const_grad(),
                         [&]() { return forward().item(); })
              .passed,
          "BatchNorm1d(affine=false) gradcheck X");
  }
}

void test_layernorm_forward_and_gradcheck() {
  Matrixd mX(3, 4);
  mX <<  1.0,  3.0,  5.0,  7.0,
        -2.0,  0.5,  1.5,  4.0,
         0.3, -0.7,  2.1, -1.3;
  Matrixd mG(3, 4);
  mG <<  0.5, -1.1,  0.8, -0.4,
        -0.7,  0.9, -0.2,  1.3,
         0.6,  0.2, -0.9,  0.4;

  // 1) Normalización exacta por fila + invariancia train()/eval() + batch=1
  {
    nn::LayerNormd ln(4, 1e-5, true);
    Tensord X = Tensord::from_matrix(mX, false);
    Tensord y_train = ln(X);
    ln.eval();
    Tensord y_eval = ln(X);

    check(y_train.const_view().isApprox(y_eval.const_view(), 1e-12),
          "LayerNorm debe dar salida idéntica en train() y eval()");

    for (Eigen::Index r = 0; r < mX.rows(); ++r) {
      const double row_mean = y_train.const_view().row(r).mean();
      check(approx(row_mean, 0.0, 1e-12),
            "LayerNorm debe centrar cada fila a media 0");
    }

    ln.train();
    Tensord single = Tensord::from_matrix(mX.topRows(1), true);
    Tensord y1 = ln(single);
    check(y1.rows() == 1 && y1.cols() == 4 && y1.const_view().allFinite(),
          "LayerNorm debe funcionar con batch_size=1");
  }

  // 2) Gradcheck en double de X, gamma y beta
  {
    nn::LayerNormd ln(4, 1e-5, true);
    ln.weight().matrix() << 1.2, -0.8, 0.5, 1.7;
    ln.bias().matrix() << 0.1, -0.3, 0.4, -0.2;

    Tensord X = Tensord::from_matrix(mX, true);
    Tensord G = Tensord::from_matrix(mG, false);

    auto forward = [&]() { return sum(ln(X) * G); };
    forward().backward();

    check(check_gradient(X.matrix(), X.const_grad(),
                         [&]() { return forward().item(); })
              .passed,
          "LayerNorm gradcheck X");
    check(check_gradient(ln.weight().matrix(), ln.weight().const_grad(),
                         [&]() { return forward().item(); })
              .passed,
          "LayerNorm gradcheck gamma");
    check(check_gradient(ln.bias().matrix(), ln.bias().const_grad(),
                         [&]() { return forward().item(); })
              .passed,
          "LayerNorm gradcheck beta");
  }

  // 3) Sequential con Linear + LayerNorm + LeakyReLU + Linear
  {
    nn::manual_seed(33ULL);
    nn::Sequentiald model;
    model.emplace<nn::Lineard>(3, 4, true, nn::InitScheme::XavierNormal)
        .emplace<nn::LayerNormd>(4)
        .emplace<nn::LeakyReLUd>(0.1)
        .emplace<nn::Lineard>(4, 2, true, nn::InitScheme::XavierNormal);

    Matrixd x_in(2, 3);
    x_in << 0.5, -0.4, 0.8, -0.7, 1.1, -0.2;
    Matrixd y_tgt(2, 2);
    y_tgt << 1.0, 0.0, 0.0, 1.0;

    Tensord X = Tensord::from_matrix(x_in, true);
    Tensord Y = Tensord::from_matrix(y_tgt, false);

    auto forward = [&]() { return softmax_cross_entropy_loss(Y, model(X)); };
    forward().backward();

    for (auto &p : model.parameters()) {
      check(check_gradient(p.matrix(), p.const_grad(),
                           [&]() { return forward().item(); })
                .passed,
            "Sequential + LayerNorm gradcheck parámetro");
    }
  }
}

void test_dataset_and_dataloader() {
  constexpr Eigen::Index kN = 10;
  Matrixd X(kN, 2);
  Matrixd Y(kN, 1);
  for (Eigen::Index i = 0; i < kN; ++i) {
    X(i, 0) = static_cast<double>(i);
    X(i, 1) = static_cast<double>(i * 10);
    Y(i, 0) = static_cast<double>(i * 2);
  }

  data::TensorDatasetd ds(X, Y);
  check(ds.size() == 10 && ds.input_dim() == 2 && ds.target_dim() == 1,
        "TensorDataset metadatos incorrectos");

  // 1) Sin shuffle, drop_last=false (10 / 3 -> 3, 3, 3, 1)
  {
    data::DataLoaderd loader(ds, 3, false, false);
    check(loader.num_batches() == 4, "num_batches debe ser 4");

    std::vector<Eigen::Index> sizes;
    std::vector<int> seen_ids;
    for (const auto &batch : loader) {
      sizes.push_back(batch.size());
      for (Eigen::Index r = 0; r < batch.size(); ++r) {
        const int id = static_cast<int>(std::llround(batch.inputs(r, 0)));
        check(approx(batch.inputs(r, 1), id * 10.0) &&
                  approx(batch.targets(r, 0), id * 2.0),
              "Alineación inputs/targets en batch incorrecta");
        seen_ids.push_back(id);
      }
    }
    check(sizes == (std::vector<Eigen::Index>{3, 3, 3, 1}),
          "Tamaños de lote sin drop_last incorrectos");
    check(seen_ids == (std::vector<int>{0, 1, 2, 3, 4, 5, 6, 7, 8, 9}),
          "Orden secuencial sin shuffle incorrecto");
  }

  // 2) Con drop_last=true (10 / 3 -> 3 lotes de 3)
  {
    data::DataLoaderd loader(ds, 3, false, true);
    check(loader.num_batches() == 3, "num_batches con drop_last debe ser 3");
    std::size_t count = 0;
    for (const auto &batch : loader) {
      check(batch.size() == 3, "Todos los lotes con drop_last deben medir 3");
      ++count;
    }
    check(count == 3, "Iteración con drop_last debe dar 3 lotes");
  }

  // 3) Shuffle determinista entre épocas + reset_seed
  {
    data::DataLoaderd loader(ds, 4, true, false, 999ULL);
    auto collect_epoch = [&]() {
      std::vector<int> ids;
      for (const auto &batch : loader) {
        for (Eigen::Index r = 0; r < batch.size(); ++r) {
          ids.push_back(static_cast<int>(std::llround(batch.inputs(r, 0))));
        }
      }
      return ids;
    };

    const auto ep1 = collect_epoch();
    const auto ep2 = collect_epoch();
    check(ep1.size() == 10 && ep2.size() == 10,
          "Cada época con shuffle debe cubrir las 10 muestras");
    check(std::unordered_set<int>(ep1.begin(), ep1.end()).size() == 10,
          "Shuffle no debe repetir ni perder muestras");
    check(ep1 != ep2, "Épocas consecutivas deben barajar distinto");

    loader.reset_seed(999ULL);
    const auto ep1_again = collect_epoch();
    check(ep1 == ep1_again,
          "reset_seed debe reproducir exactamente el mismo barajado");
  }

  // 4) train_val_split
  {
    auto [tr, va] = data::train_val_split(ds, 0.3, true, 123ULL);
    check(tr.size() == 7 && va.size() == 3,
          "train_val_split(10, 0.3) debe producir 7 y 3");

    std::unordered_set<int> all_ids;
    for (Eigen::Index i = 0; i < tr.inputs().rows(); ++i) {
      all_ids.insert(static_cast<int>(std::llround(tr.inputs()(i, 0))));
    }
    for (Eigen::Index i = 0; i < va.inputs().rows(); ++i) {
      all_ids.insert(static_cast<int>(std::llround(va.inputs()(i, 0))));
    }
    check(all_ids.size() == 10,
          "train_val_split debe particionar las 10 muestras sin solapamiento");
  }

  // 5) Dataset vacío
  {
    data::TensorDatasetd empty_ds(Matrixd(0, 2), Matrixd(0, 1));
    data::DataLoaderd loader(empty_ds, 4, true, false);
    check(loader.num_batches() == 0, "Dataset vacío debe tener 0 lotes");
    std::size_t iters = 0;
    for (const auto &b : loader) {
      (void)b;
      ++iters;
    }
    check(iters == 0, "Iterar sobre DataLoader vacío no debe ejecutar cuerpo");
  }
}

void test_end_to_end_ill_scaled_training() {
  // Problema binario separable con escalas muy dispares:
  // x0 en [99, 101], x1 en [-0.01, 0.01]; frontera: (x0 - 100) + 100 * x1 > 0
  constexpr Eigen::Index kN = 120;
  Matrixf X(kN, 2);
  Matrixf Y = Matrixf::Zero(kN, 2);

  std::mt19937 rng(77);
  std::uniform_real_distribution<float> u(-1.0f, 1.0f);
  for (Eigen::Index i = 0; i < kN; ++i) {
    const float a = u(rng);
    const float b = u(rng);
    X(i, 0) = 100.0f + a;
    X(i, 1) = 0.01f * b;
    const Eigen::Index cls = ((a + b) > 0.0f) ? 1 : 0;
    Y(i, cls) = 1.0f;
  }

  data::TensorDatasetf full_ds(std::move(X), std::move(Y));
  auto [train_ds, val_ds] = data::train_val_split(full_ds, 0.25, true, 77ULL);
  data::DataLoaderf train_loader(train_ds, 16, true, true, 77ULL);

  nn::manual_seed(77ULL);
  nn::Sequential model;
  model.emplace<nn::BatchNorm1d>(2)
      .emplace<nn::Linear>(2, 16, true, nn::InitScheme::HeNormal)
      .emplace<nn::BatchNorm1d>(16)
      .emplace<nn::LeakyReLU>(0.05f)
      .emplace<nn::Linear>(16, 2, true, nn::InitScheme::XavierNormal);

  optim::AdamW opt(model.parameters(), 0.03f, 0.9f, 0.999f, 1e-8f, 1e-4f);

  for (int epoch = 0; epoch < 60; ++epoch) {
    model.train();
    for (const auto &batch : train_loader) {
      opt.zero_grad();
      Tensorf loss =
          softmax_cross_entropy_loss(batch.targets, model(batch.inputs));
      loss.backward();
      opt.step();
    }
  }

  model.eval();
  NoGradGuard ng;
  Tensorf val_x = Tensorf::from_matrix(val_ds.inputs(), false);
  Tensorf logits = model(val_x);

  Eigen::Index correct = 0;
  for (Eigen::Index i = 0; i < val_ds.inputs().rows(); ++i) {
    Eigen::Index pred = 0;
    Eigen::Index truth = 0;
    logits.const_view().row(i).maxCoeff(&pred);
    val_ds.targets().row(i).maxCoeff(&truth);
    if (pred == truth) {
      ++correct;
    }
  }
  const double acc =
      100.0 * static_cast<double>(correct) / static_cast<double>(val_ds.size());
  check(acc >= 90.0,
        "MLP con BatchNorm1d + DataLoader debe superar 90% en datos mal "
        "escalados");
}

void test_validations() {
  check_throws<std::invalid_argument>(
      []() { nn::BatchNorm1dd bn(0); },
      "BatchNorm1d num_features <= 0 debe lanzar invalid_argument");
  check_throws<std::invalid_argument>(
      []() { nn::BatchNorm1dd bn(2, 0.0); },
      "BatchNorm1d eps <= 0 debe lanzar invalid_argument");
  check_throws<std::invalid_argument>(
      []() { nn::BatchNorm1dd bn(2, 1e-5, 1.5); },
      "BatchNorm1d momentum > 1 debe lanzar invalid_argument");
  check_throws<std::invalid_argument>(
      []() {
        nn::BatchNorm1dd bn(2);
        (void)bn(Tensord::ones(1, 2, false));
      },
      "BatchNorm1d en train() con 1 muestra debe lanzar invalid_argument");

  check_throws<std::invalid_argument>(
      []() { nn::LayerNormd ln(0); },
      "LayerNorm num_features <= 0 debe lanzar invalid_argument");
  check_throws<std::invalid_argument>(
      []() { nn::LayerNormd ln(3, -1e-5); },
      "LayerNorm eps <= 0 debe lanzar invalid_argument");
  check_throws<std::invalid_argument>(
      []() {
        nn::LayerNormd ln(3);
        (void)ln(Tensord::ones(2, 4, false));
      },
      "LayerNorm con columnas distintas debe lanzar invalid_argument");

  check_throws<std::invalid_argument>(
      []() {
        data::TensorDatasetd ds(Matrixd::Ones(3, 2), Matrixd::Ones(4, 1));
      },
      "TensorDataset con filas distintas debe lanzar invalid_argument");
  check_throws<std::invalid_argument>(
      []() {
        data::TensorDatasetd ds(Matrixd::Ones(4, 2), Matrixd::Ones(4, 1));
        data::DataLoaderd dl(ds, 0);
      },
      "DataLoader con batch_size == 0 debe lanzar invalid_argument");
  check_throws<std::invalid_argument>(
      []() {
        data::TensorDatasetd ds(Matrixd::Ones(4, 2), Matrixd::Ones(4, 1));
        (void)data::train_val_split(ds, 1.0);
      },
      "train_val_split con val_ratio == 1.0 debe lanzar invalid_argument");
}

} // namespace

int main() {
  test_batchnorm1d_forward_and_running_stats();
  test_batchnorm1d_gradcheck();
  test_layernorm_forward_and_gradcheck();
  test_dataset_and_dataloader();
  test_end_to_end_ill_scaled_training();
  test_validations();

  if (g_failures > 0) {
    std::cerr << "test_norm_data: " << g_failures << " fallos.\n";
    return 1;
  }

  std::cout << "test_norm_data: OK\n";
  return 0;
}
