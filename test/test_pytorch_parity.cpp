#include <cmath>
#include <cstddef>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include <myelin/myelin.hpp>

using myelin::bce_with_logits_loss;
using myelin::huber_loss;
using myelin::mae_loss;
using myelin::Matrixd;
using myelin::mse_loss;
using myelin::NoGradGuard;
using myelin::sigmoid;
using myelin::softmax;
using myelin::softmax_cross_entropy_loss;
using myelin::Tensord;
namespace nn = myelin::nn;
namespace optim = myelin::optim;

namespace {

int g_failures = 0;

void check(bool cond, const char *msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << '\n';
    ++g_failures;
  }
}

void check_scalar_near(double actual, double expected, double tol,
                       const char *msg) {
  const double err = std::abs(actual - expected);
  if (!std::isfinite(actual) || !std::isfinite(expected) || err > tol) {
    std::cerr << "FAIL: " << msg << " (actual=" << actual
              << ", expected=" << expected << ", abs_err=" << err
              << ", tol=" << tol << ")\n";
    ++g_failures;
  }
}

template <typename DerivedA, typename DerivedB>
void check_matrix_near(const Eigen::MatrixBase<DerivedA> &actual,
                       const Eigen::MatrixBase<DerivedB> &expected, double tol,
                       const char *msg) {
  if (actual.rows() != expected.rows() || actual.cols() != expected.cols()) {
    std::cerr << "FAIL: " << msg << " (formas distintas: " << actual.rows()
              << "x" << actual.cols() << " vs " << expected.rows() << "x"
              << expected.cols() << ")\n";
    ++g_failures;
    return;
  }
  const double max_err = (actual - expected).cwiseAbs().maxCoeff();
  if (!actual.allFinite() || !expected.allFinite() || max_err > tol) {
    std::cerr << "FAIL: " << msg << " (max_abs_err=" << max_err
              << ", tol=" << tol << ")\n";
    ++g_failures;
  }
}

class ReferenceFixture {
public:
  explicit ReferenceFixture(const std::string &filepath) {
    std::ifstream ifs(filepath);
    if (!ifs) {
      throw std::runtime_error(
          "No se pudo abrir el fixture PyTorch '" + filepath +
          "'. Ejecuta: python3 scripts/generate_pytorch_reference.py");
    }

    std::string line;
    std::size_t line_no = 0;
    while (std::getline(ifs, line)) {
      ++line_no;
      if (line.empty() || line[0] == '#') {
        continue;
      }

      std::istringstream header(line);
      std::string kind;
      std::string key;
      header >> kind >> key;

      if (kind == "SCALAR") {
        double val = 0.0;
        if (!(header >> val)) {
          throw std::runtime_error("Fixture inválido (SCALAR) en línea " +
                                   std::to_string(line_no));
        }
        scalars_.emplace(std::move(key), val);
      } else if (kind == "MATRIX") {
        Eigen::Index rows = 0;
        Eigen::Index cols = 0;
        if (!(header >> rows >> cols) || rows < 0 || cols < 0) {
          throw std::runtime_error("Fixture inválido (MATRIX) en línea " +
                                   std::to_string(line_no));
        }
        std::string data_line;
        if (!std::getline(ifs, data_line)) {
          throw std::runtime_error("Faltan datos para matriz '" + key + "'");
        }
        ++line_no;
        std::istringstream vals(data_line);
        Matrixd mat(rows, cols);
        for (Eigen::Index r = 0; r < rows; ++r) {
          for (Eigen::Index c = 0; c < cols; ++c) {
            if (!(vals >> mat(r, c))) {
              throw std::runtime_error("Datos incompletos para matriz '" + key +
                                       "' en línea " + std::to_string(line_no));
            }
          }
        }
        matrices_.emplace(std::move(key), std::move(mat));
      } else {
        throw std::runtime_error("Tipo desconocido '" + kind + "' en línea " +
                                 std::to_string(line_no));
      }
    }
  }

  double scalar(const std::string &key) const {
    auto it = scalars_.find(key);
    if (it == scalars_.end()) {
      throw std::runtime_error("Falta escalar en fixture: " + key);
    }
    return it->second;
  }

  const Matrixd &matrix(const std::string &key) const {
    auto it = matrices_.find(key);
    if (it == matrices_.end()) {
      throw std::runtime_error("Falta matriz en fixture: " + key);
    }
    return it->second;
  }

private:
  std::unordered_map<std::string, double> scalars_;
  std::unordered_map<std::string, Matrixd> matrices_;
};

void test_case1_mlp_batchnorm_ce(const ReferenceFixture &fix) {
  constexpr double kTol = 1e-11;

  auto l1 = std::make_shared<nn::Lineard>(4, 6, false);
  auto bn = std::make_shared<nn::BatchNorm1dd>(6, 1e-5, 0.2, true, true);
  auto act = std::make_shared<nn::LeakyReLUd>(0.1);
  auto l2 = std::make_shared<nn::Lineard>(6, 3, true);

  l1->weight().matrix() = fix.matrix("case1_W1");
  bn->weight().matrix() = fix.matrix("case1_bn_w");
  bn->bias().matrix() = fix.matrix("case1_bn_b");
  l2->weight().matrix() = fix.matrix("case1_W2");
  l2->bias().matrix() = fix.matrix("case1_b2");

  nn::Sequentiald model;
  model.add(l1).add(bn).add(act).add(l2);

  Tensord X = Tensord::from_matrix(fix.matrix("case1_X"), true);
  Tensord Y = Tensord::from_matrix(fix.matrix("case1_Y"), false);

  Tensord logits = model(X);
  Tensord loss = softmax_cross_entropy_loss(Y, logits);
  loss.backward();

  check_matrix_near(logits.const_view(), fix.matrix("case1_logits"), kTol,
                    "Case1: logits train vs PyTorch");
  check_scalar_near(loss.item(), fix.scalar("case1_loss"), kTol,
                    "Case1: SoftmaxCrossEntropy loss vs PyTorch");
  check_matrix_near(X.const_grad(), fix.matrix("case1_grad_X"), kTol,
                    "Case1: grad X vs PyTorch");
  check_matrix_near(l1->weight().const_grad(), fix.matrix("case1_grad_W1"),
                    kTol, "Case1: grad W1 vs PyTorch");
  check_matrix_near(bn->weight().const_grad(), fix.matrix("case1_grad_bn_w"),
                    kTol, "Case1: grad BatchNorm1d weight vs PyTorch");
  check_matrix_near(bn->bias().const_grad(), fix.matrix("case1_grad_bn_b"),
                    kTol, "Case1: grad BatchNorm1d bias vs PyTorch");
  check_matrix_near(l2->weight().const_grad(), fix.matrix("case1_grad_W2"),
                    kTol, "Case1: grad W2 vs PyTorch");
  check_matrix_near(l2->bias().const_grad(), fix.matrix("case1_grad_b2"), kTol,
                    "Case1: grad b2 vs PyTorch");

  check_matrix_near(bn->running_mean(), fix.matrix("case1_bn_running_mean"),
                    kTol, "Case1: BatchNorm1d running_mean vs PyTorch");
  check_matrix_near(bn->running_var(), fix.matrix("case1_bn_running_var"), kTol,
                    "Case1: BatchNorm1d running_var (Bessel) vs PyTorch");

  // Modo eval() con batch de tamaño 1
  model.eval();
  NoGradGuard ng;
  Tensord X_eval = Tensord::from_matrix(fix.matrix("case1_X_eval"), false);
  Tensord eval_logits = model(X_eval);
  check_matrix_near(eval_logits.const_view(), fix.matrix("case1_eval_logits"),
                    kTol, "Case1: logits eval (N=1) vs PyTorch");
}

void test_case2_mlp_layernorm_bce(const ReferenceFixture &fix) {
  constexpr double kTol = 1e-11;

  auto l1 = std::make_shared<nn::Lineard>(4, 5, true);
  auto ln = std::make_shared<nn::LayerNormd>(5, 1e-5, true);
  auto act = std::make_shared<nn::Tanhd>();
  auto l2 = std::make_shared<nn::Lineard>(5, 1, true);

  l1->weight().matrix() = fix.matrix("case2_W1");
  l1->bias().matrix() = fix.matrix("case2_b1");
  ln->weight().matrix() = fix.matrix("case2_ln_w");
  ln->bias().matrix() = fix.matrix("case2_ln_b");
  l2->weight().matrix() = fix.matrix("case2_W2");
  l2->bias().matrix() = fix.matrix("case2_b2");

  nn::Sequentiald model;
  model.add(l1).add(ln).add(act).add(l2);

  Tensord X = Tensord::from_matrix(fix.matrix("case2_X"), true);
  Tensord Y = Tensord::from_matrix(fix.matrix("case2_Y"), false);

  Tensord logits = model(X);
  Tensord loss = bce_with_logits_loss(Y, logits);
  loss.backward();

  check_matrix_near(logits.const_view(), fix.matrix("case2_logits"), kTol,
                    "Case2: logits vs PyTorch");
  check_scalar_near(loss.item(), fix.scalar("case2_loss"), kTol,
                    "Case2: BCEWithLogits loss vs PyTorch");
  check_matrix_near(X.const_grad(), fix.matrix("case2_grad_X"), kTol,
                    "Case2: grad X vs PyTorch");
  check_matrix_near(l1->weight().const_grad(), fix.matrix("case2_grad_W1"),
                    kTol, "Case2: grad W1 vs PyTorch");
  check_matrix_near(l1->bias().const_grad(), fix.matrix("case2_grad_b1"), kTol,
                    "Case2: grad b1 vs PyTorch");
  check_matrix_near(ln->weight().const_grad(), fix.matrix("case2_grad_ln_w"),
                    kTol, "Case2: grad LayerNorm weight vs PyTorch");
  check_matrix_near(ln->bias().const_grad(), fix.matrix("case2_grad_ln_b"),
                    kTol, "Case2: grad LayerNorm bias vs PyTorch");
  check_matrix_near(l2->weight().const_grad(), fix.matrix("case2_grad_W2"),
                    kTol, "Case2: grad W2 vs PyTorch");
  check_matrix_near(l2->bias().const_grad(), fix.matrix("case2_grad_b2"), kTol,
                    "Case2: grad b2 vs PyTorch");
}

void test_case3_losses_and_activations(const ReferenceFixture &fix) {
  constexpr double kTol = 1e-11;

  Tensord yt = Tensord::from_matrix(fix.matrix("case3_y_true"), false);

  // MSE
  {
    Tensord yp = Tensord::from_matrix(fix.matrix("case3_y_pred"), true);
    Tensord loss = mse_loss(yt, yp);
    loss.backward();
    check_scalar_near(loss.item(), fix.scalar("case3_mse_loss"), kTol,
                      "Case3: MSE loss vs PyTorch");
    check_matrix_near(yp.const_grad(), fix.matrix("case3_mse_grad"), kTol,
                      "Case3: MSE grad vs PyTorch");
  }

  // MAE
  {
    Tensord yp = Tensord::from_matrix(fix.matrix("case3_y_pred"), true);
    Tensord loss = mae_loss(yt, yp);
    loss.backward();
    check_scalar_near(loss.item(), fix.scalar("case3_mae_loss"), kTol,
                      "Case3: MAE loss vs PyTorch");
    check_matrix_near(yp.const_grad(), fix.matrix("case3_mae_grad"), kTol,
                      "Case3: MAE grad vs PyTorch");
  }

  // Huber (delta = 0.75)
  {
    Tensord yp = Tensord::from_matrix(fix.matrix("case3_y_pred"), true);
    Tensord loss = huber_loss(yt, yp, 0.75);
    loss.backward();
    check_scalar_near(loss.item(), fix.scalar("case3_huber_loss"), kTol,
                      "Case3: Huber loss vs PyTorch");
    check_matrix_near(yp.const_grad(), fix.matrix("case3_huber_grad"), kTol,
                      "Case3: Huber grad vs PyTorch");
  }

  // Sigmoid & Softmax
  {
    NoGradGuard ng;
    Tensord yp = Tensord::from_matrix(fix.matrix("case3_y_pred"), false);
    check_matrix_near(sigmoid(yp).const_view(), fix.matrix("case3_sigmoid_out"),
                      kTol, "Case3: Sigmoid vs PyTorch");
    check_matrix_near(softmax(yp).const_view(), fix.matrix("case3_softmax_out"),
                      kTol, "Case3: Softmax vs PyTorch");
  }
}

void test_case4_optimizers_and_clipping(const ReferenceFixture &fix) {
  constexpr double kTol = 1e-11;
  const Matrixd &w0 = fix.matrix("case4_W0");
  const std::vector<Matrixd> grads = {
      fix.matrix("case4_G0"),
      fix.matrix("case4_G1"),
      fix.matrix("case4_G2"),
      fix.matrix("case4_G3"),
  };

  // clip_grad_norm
  {
    Tensord p = Tensord::from_matrix(w0, true);
    p.accumulate_grad(grads[0]);
    std::vector<Tensord> params = {p};
    const double norm_before = optim::clip_grad_norm(params, 1.5);
    check_scalar_near(norm_before, fix.scalar("case4_clip_norm_before"), kTol,
                      "Case4: clip_grad_norm norma previa vs PyTorch");
    check_matrix_near(p.const_grad(), fix.matrix("case4_G0_clipped"), kTol,
                      "Case4: clip_grad_norm gradiente recortado vs PyTorch");
  }

  auto run_steps = [&](auto make_opt) {
    Tensord p = Tensord::from_matrix(w0, true);
    auto opt = make_opt(std::vector<Tensord>{p});
    for (const auto &g : grads) {
      opt.zero_grad();
      p.accumulate_grad(g);
      opt.step();
    }
    return p.const_matrix();
  };

  // SGD Nesterov + weight_decay
  {
    const Matrixd w = run_steps([](std::vector<Tensord> ps) {
      return optim::SGDd(std::move(ps), 0.1, 0.9, 0.05, true, 0.0);
    });
    check_matrix_near(w, fix.matrix("case4_W_sgd_nesterov"), kTol,
                      "Case4: SGD(Nesterov) 4 pasos vs PyTorch");
  }

  // SGD momentum + dampening + weight_decay
  {
    const Matrixd w = run_steps([](std::vector<Tensord> ps) {
      return optim::SGDd(std::move(ps), 0.1, 0.8, 0.02, false, 0.2);
    });
    check_matrix_near(w, fix.matrix("case4_W_sgd_dampening"), kTol,
                      "Case4: SGD(dampening) 4 pasos vs PyTorch");
  }

  // RMSprop estándar + momentum + weight_decay
  {
    const Matrixd w = run_steps([](std::vector<Tensord> ps) {
      return optim::RMSpropd(std::move(ps), 0.05, 0.9, 1e-8, 0.03, 0.5, false);
    });
    check_matrix_near(w, fix.matrix("case4_W_rmsprop"), kTol,
                      "Case4: RMSprop(estándar) 4 pasos vs PyTorch");
  }

  // RMSprop centered: PyTorch usa sqrt(v - g_avg^2 + eps), myElin usa
  // sqrt(max(v - g_avg^2, 0)) + eps (diferencia esperada O(eps) ~ 1e-8)
  {
    const Matrixd w = run_steps([](std::vector<Tensord> ps) {
      return optim::RMSpropd(std::move(ps), 0.05, 0.9, 1e-8, 0.0, 0.4, true);
    });
    check_matrix_near(w, fix.matrix("case4_W_rmsprop_centered"), 1e-6,
                      "Case4: RMSprop(centered) 4 pasos vs PyTorch");
  }

  // Adam (L2 acoplado)
  {
    const Matrixd w = run_steps([](std::vector<Tensord> ps) {
      return optim::Adamd(std::move(ps), 0.05, 0.9, 0.999, 1e-8, 0.1, false);
    });
    check_matrix_near(w, fix.matrix("case4_W_adam"), kTol,
                      "Case4: Adam (L2 acoplado) 4 pasos vs PyTorch");
  }

  // AdamW (weight decay desacoplado)
  {
    const Matrixd w = run_steps([](std::vector<Tensord> ps) {
      return optim::AdamWd(std::move(ps), 0.05, 0.9, 0.999, 1e-8, 0.1);
    });
    check_matrix_near(w, fix.matrix("case4_W_adamw"), kTol,
                      "Case4: AdamW (desacoplado) 4 pasos vs PyTorch");
  }
}

void test_case5_coupled_training_trajectory(const ReferenceFixture &fix) {
  constexpr double kTol = 1e-10;

  auto l1 = std::make_shared<nn::Lineard>(4, 6, false);
  auto bn = std::make_shared<nn::BatchNorm1dd>(6, 1e-5, 0.2, true, true);
  auto act = std::make_shared<nn::LeakyReLUd>(0.1);
  auto l2 = std::make_shared<nn::Lineard>(6, 3, true);

  l1->weight().matrix() = fix.matrix("case1_W1");
  bn->weight().matrix() = fix.matrix("case1_bn_w");
  bn->bias().matrix() = fix.matrix("case1_bn_b");
  l2->weight().matrix() = fix.matrix("case1_W2");
  l2->bias().matrix() = fix.matrix("case1_b2");

  nn::Sequentiald model;
  model.add(l1).add(bn).add(act).add(l2);

  optim::AdamWd opt(model.parameters(), 0.05, 0.9, 0.999, 1e-8, 0.02);
  optim::CosineAnnealingLRd sched(opt, 5, 0.005);

  Tensord X = Tensord::from_matrix(fix.matrix("case1_X"), false);
  Tensord Y = Tensord::from_matrix(fix.matrix("case1_Y"), false);

  Matrixd losses(1, 5);
  Matrixd lrs(1, 5);

  for (Eigen::Index step = 0; step < 5; ++step) {
    lrs(0, step) = opt.learning_rate();
    opt.zero_grad();
    Tensord logits = model(X);
    Tensord loss = softmax_cross_entropy_loss(Y, logits);
    losses(0, step) = loss.item();
    loss.backward();
    (void)optim::clip_grad_norm(opt, 2.0);
    opt.step();
    sched.step();
  }

  check_matrix_near(lrs, fix.matrix("case5_lrs"), kTol,
                    "Case5: trayectoria CosineAnnealingLR vs PyTorch");
  check_matrix_near(losses, fix.matrix("case5_losses"), kTol,
                    "Case5: trayectoria losses (5 pasos) vs PyTorch");
  check_matrix_near(l1->weight().const_view(), fix.matrix("case5_W1_final"),
                    kTol, "Case5: W1 final tras 5 pasos vs PyTorch");
  check_matrix_near(l2->weight().const_view(), fix.matrix("case5_W2_final"),
                    kTol, "Case5: W2 final tras 5 pasos vs PyTorch");
  check_matrix_near(l2->bias().const_view(), fix.matrix("case5_b2_final"), kTol,
                    "Case5: b2 final tras 5 pasos vs PyTorch");
  check_matrix_near(bn->running_mean(), fix.matrix("case5_bn_running_mean"),
                    kTol, "Case5: BN running_mean tras 5 pasos vs PyTorch");
  check_matrix_near(bn->running_var(), fix.matrix("case5_bn_running_var"), kTol,
                    "Case5: BN running_var tras 5 pasos vs PyTorch");
}

} // namespace

int main(int argc, char **argv) {
  std::string fixture_path =
      std::string(MYELIN_SOURCE_DIR) + "/test/fixtures/pytorch_reference.txt";
  if (argc > 1) {
    fixture_path = argv[1];
  }

  try {
    const ReferenceFixture fix(fixture_path);
    test_case1_mlp_batchnorm_ce(fix);
    test_case2_mlp_layernorm_bce(fix);
    test_case3_losses_and_activations(fix);
    test_case4_optimizers_and_clipping(fix);
    test_case5_coupled_training_trajectory(fix);
  } catch (const std::exception &e) {
    std::cerr << "FAIL: excepción en test_pytorch_parity: " << e.what() << '\n';
    return 1;
  }

  check(g_failures == 0, "Resumen de paridad PyTorch");
  if (g_failures > 0) {
    std::cerr << "test_pytorch_parity: " << g_failures << " fallos.\n";
    return 1;
  }

  std::cout << "test_pytorch_parity: OK\n";
  return 0;
}
