#include <cmath>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>

#include <myelin/myelin.hpp>

using myelin::bce_with_logits_loss;
using myelin::check_gradient;
using myelin::Matrixd;
using myelin::Matrixf;
using myelin::softmax_cross_entropy_loss;
using myelin::sum;
using myelin::Tensord;
using myelin::Tensorf;
namespace nn = myelin::nn;
namespace optim = myelin::optim;

namespace {

int g_failures = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << '\n';
    ++g_failures;
  }
}

bool approx(double a, double b, double tol = 1e-10) {
  return std::isfinite(a) && std::isfinite(b) && std::abs(a - b) <= tol;
}

template <typename Exc, typename Fn>
void check_throws(Fn&& fn, const char* msg) {
  bool caught = false;
  try {
    fn();
  } catch (const Exc&) {
    caught = true;
  } catch (...) {
    caught = false;
  }
  check(caught, msg);
}

void test_linear_layer() {
  nn::manual_seed(101ULL);

  // 1) Inicialización y dimensiones con y sin bias
  {
    nn::Lineard lin(3, 4, true, nn::InitScheme::HeNormal);
    check(lin.in_features() == 3 && lin.out_features() == 4, "Dimensiones de Linear incorrectas");
    check(lin.has_bias(), "Linear debe tener bias por defecto");
    check(lin.parameters().size() == 2, "Linear con bias debe exponer 2 tensores");
    check(lin.num_parameters() == 16, "num_parameters debe ser 3*4 + 4 = 16");
    check(lin.weight().const_view().allFinite(), "Pesos deben ser finitos");
    check(lin.bias().const_view().isZero(), "Bias debe inicializarse a 0");

    nn::Lineard no_bias(3, 4, false, nn::InitScheme::Zeros);
    check(!no_bias.has_bias(), "Linear sin bias debe reportar has_bias=false");
    check(no_bias.parameters().size() == 1, "Linear sin bias debe exponer 1 tensor");
    check(no_bias.weight().const_view().isZero(), "InitScheme::Zeros debe inicializar a 0");
    check_throws<std::logic_error>([&]() { (void)no_bias.bias(); },
                                   "Acceder a bias() en Linear sin bias debe lanzar logic_error");
  }

  // 2) Gradcheck en double de X, W y b
  {
    nn::manual_seed(202ULL);
    nn::Lineard lin(3, 2, true, nn::InitScheme::XavierUniform);
    lin.bias().matrix() << 0.15, -0.25;

    Matrixd mX(2, 3);
    mX << 0.6, -0.4, 0.8, -0.3, 0.9, -0.5;
    Matrixd mG(2, 2);
    mG << 0.7, -1.1, -0.5, 0.4;

    Tensord X = Tensord::from_matrix(mX, true);
    Tensord G = Tensord::from_matrix(mG, false);

    auto forward = [&]() { return sum(lin(X) * G); };
    Tensord out = forward();
    out.backward();

    check(check_gradient(X.matrix(), X.const_grad(), [&]() { return forward().item(); }).passed, "Linear gradcheck X");
    check(check_gradient(lin.weight().matrix(), lin.weight().const_grad(), [&]() { return forward().item(); }).passed,
          "Linear gradcheck W");
    check(check_gradient(lin.bias().matrix(), lin.bias().const_grad(), [&]() { return forward().item(); }).passed,
          "Linear gradcheck b");

    lin.zero_grad();
    check(lin.weight().const_grad().isZero() && lin.bias().const_grad().isZero(),
          "Linear::zero_grad debe limpiar W y b");
  }

  // 3) Batch vacío (limpio bajo UBSan)
  {
    nn::Lineard lin(3, 2, true, nn::InitScheme::HeUniform);
    Tensord empty_x = Tensord::zeros(0, 3, true);
    Tensord empty_y = lin(empty_x);
    check(empty_y.rows() == 0 && empty_y.cols() == 2, "Linear con batch vacío debe preservar cols=out_features");
  }

  // 4) Validaciones de dimensiones
  check_throws<std::invalid_argument>([]() { nn::Lineard bad(0, 4); },
                                      "Linear con in_features <= 0 debe lanzar invalid_argument");
  check_throws<std::invalid_argument>(
      []() {
        nn::Lineard lin(3, 2);
        Tensord bad_x = Tensord::ones(2, 5, false);
        (void)lin(bad_x);
      },
      "Linear con cols != in_features debe lanzar invalid_argument");
}

void test_activation_modules() {
  Matrixd mZ(2, 3);
  mZ << -1.2, 0.5, 1.4, 0.3, -0.7, 2.0;
  Tensord z = Tensord::from_matrix(mZ, true);

  nn::ReLUd m_relu;
  nn::LeakyReLUd m_lrelu(0.15);
  nn::Sigmoidd m_sig;
  nn::Tanhd m_tanh;
  nn::Softmaxd m_sm;

  check(m_relu(z).const_view().isApprox(myelin::relu(z).const_view()), "nn::ReLU debe coincidir con myelin::relu");
  check(m_lrelu(z).const_view().isApprox(myelin::leaky_relu(z, 0.15).const_view()),
        "nn::LeakyReLU debe coincidir con myelin::leaky_relu");
  check(m_sig(z).const_view().isApprox(myelin::sigmoid(z).const_view()),
        "nn::Sigmoid debe coincidir con myelin::sigmoid");
  check(m_tanh(z).const_view().isApprox(myelin::tanh(z).const_view()), "nn::Tanh debe coincidir con myelin::tanh");
  check(m_sm(z).const_view().isApprox(myelin::softmax(z).const_view()),
        "nn::Softmax debe coincidir con myelin::softmax");

  check_throws<std::invalid_argument>([]() { nn::LeakyReLUd bad(-0.1); },
                                      "nn::LeakyReLU con alpha < 0 debe lanzar invalid_argument");
}

void test_dropout_module() {
  // 1) Estadística de inverted dropout + enmascaramiento de gradientes en
  // train()
  {
    nn::manual_seed(777ULL);
    nn::Dropoutd drop(0.4);
    Tensord x = Tensord::ones(200, 50, true);

    Tensord y = drop(x);
    const auto yv = y.const_view();
    Eigen::Index zeros = 0;
    const double expected_scale = 1.0 / 0.6;
    bool valid_values = true;

    for (Eigen::Index r = 0; r < yv.rows(); ++r) {
      for (Eigen::Index c = 0; c < yv.cols(); ++c) {
        const double v = yv(r, c);
        if (v == 0.0) {
          ++zeros;
        } else if (!approx(v, expected_scale, 1e-12)) {
          valid_values = false;
        }
      }
    }

    const double drop_rate = static_cast<double>(zeros) / static_cast<double>(yv.size());
    const double mean_val = yv.mean();

    check(valid_values, "Dropout debe emitir solo 0 o 1/(1-p)");
    check(std::abs(drop_rate - 0.4) < 0.03, "Tasa de ceros en Dropout debe acercarse a p=0.4");
    check(std::abs(mean_val - 1.0) < 0.05, "Inverted Dropout debe preservar el valor esperado (~1.0)");

    // Backward debe enmascarar exactamente las mismas entradas
    sum(y).backward();
    check(x.const_grad().isApprox(yv, 1e-12), "Gradiente de Dropout debe coincidir con la máscara escalada");

    // En eval() debe comportarse como identidad exacta
    drop.eval();
    x.zero_grad();
    Tensord y_eval = drop(x);
    check(y_eval.const_view().isApprox(x.const_view()), "Dropout en eval() debe ser identidad exacta");
    sum(y_eval).backward();
    check(x.const_grad().isApprox(Matrixd::Ones(200, 50)), "Gradiente de Dropout en eval() debe ser 1");
  }

  // 2) Reproducibilidad con manual_seed y p == 0
  {
    nn::Dropoutd d0(0.0);
    Tensord x = Tensord::full(4, 4, 2.5, true);
    check(d0(x).const_view().isApprox(x.const_view()), "Dropout(0.0) debe ser identidad incluso en train()");

    nn::Dropoutd d(0.5);
    nn::manual_seed(999ULL);
    Tensord a = d(x);
    nn::manual_seed(999ULL);
    Tensord b = d(x);
    check(a.const_view().isApprox(b.const_view()), "Dropout debe ser determinista bajo manual_seed");
  }

  // 3) Validaciones de p
  check_throws<std::invalid_argument>([]() { nn::Dropoutd bad(-0.1); },
                                      "Dropout con p < 0 debe lanzar invalid_argument");
  check_throws<std::invalid_argument>([]() { nn::Dropoutd bad(1.0); },
                                      "Dropout con p == 1 debe lanzar invalid_argument");
  check_throws<std::invalid_argument>([]() { nn::Dropoutd bad(std::numeric_limits<double>::quiet_NaN()); },
                                      "Dropout con p NaN debe lanzar invalid_argument");
}

void test_sequential_and_training() {
  // 1) Gradcheck de MLP Sequential + propagación de train()/eval() + summary()
  {
    nn::manual_seed(55ULL);
    nn::Sequentiald model;
    model.emplace<nn::LinearT<double>>(3, 5, true, nn::InitScheme::XavierNormal)
        .emplace<nn::Tanhd>()
        .emplace<nn::Dropoutd>(0.3)
        .emplace<nn::LinearT<double>>(5, 2, true, nn::InitScheme::XavierNormal);

    check(model.size() == 4, "Sequential debe contener 4 capas");
    check(model.num_parameters() == (3 * 5 + 5) + (5 * 2 + 2), "num_parameters total del MLP incorrecto");
    check(model.summary().find("Linear(3 -> 5") != std::string::npos, "summary() debe listar las capas");

    model.eval();
    check(!model.is_training() && !model[2]->is_training(), "Sequential::eval() debe propagarse al Dropout interno");

    Matrixd mX(2, 3);
    mX << 0.5, -0.3, 0.7, -0.6, 0.8, -0.2;
    Matrixd mY(2, 2);
    mY << 1.0, 0.0, 0.0, 1.0;

    Tensord X = Tensord::from_matrix(mX, true);
    Tensord Y = Tensord::from_matrix(mY, false);

    auto forward = [&]() { return softmax_cross_entropy_loss(Y, model(X)); };
    Tensord loss = forward();
    loss.backward();

    check(check_gradient(X.matrix(), X.const_grad(), [&]() { return forward().item(); }).passed,
          "Sequential MLP gradcheck X");
    for (auto& p : model.parameters()) {
      check(check_gradient(p.matrix(), p.const_grad(), [&]() { return forward().item(); }).passed,
            "Sequential MLP gradcheck parámetro");
    }
  }

  // 2) Deduplicación de parámetros con capa compartida
  {
    auto shared = std::make_shared<nn::Lineard>(2, 2);
    nn::Sequentiald seq;
    seq.add(shared).add(shared);
    check(seq.parameters().size() == 2, "Sequential debe deduplicar parámetros de capas compartidas");
    optim::SGDd opt(seq.parameters(), 0.01);
    check(opt.parameters().size() == 2, "Optimizer debe aceptar parámetros deduplicados de Sequential");
  }

  // 3) Entrenamiento completo de XOR con Sequential + AdamW + CosineAnnealingLR
  {
    nn::manual_seed(42ULL);
    Matrixf mX(4, 2);
    mX << 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 1.0f, 1.0f;
    Matrixf mY(4, 1);
    mY << 0.0f, 1.0f, 1.0f, 0.0f;

    Tensorf X = Tensorf::from_matrix(mX, false);
    Tensorf Y = Tensorf::from_matrix(mY, false);

    nn::Sequential model;
    model.emplace<nn::Linear>(2, 12, true, nn::InitScheme::XavierUniform)
        .emplace<nn::Tanh>()
        .emplace<nn::Linear>(12, 1, true, nn::InitScheme::XavierUniform);

    optim::AdamW opt(model.parameters(), 0.06f, 0.9f, 0.999f, 1e-8f, 1e-4f);
    optim::CosineAnnealingLR sched(opt, 300, 0.005f, 15, 0.1f);

    float final_loss = 0.0f;
    for (int epoch = 0; epoch < 300; ++epoch) {
      opt.zero_grad();
      Tensorf loss = bce_with_logits_loss(Y, model(X));
      final_loss = loss.item();
      loss.backward();
      opt.step();
      sched.step();
    }

    check(std::isfinite(final_loss) && final_loss < 0.05f,
          "XOR con nn::Sequential + AdamW debe converger (loss < 0.05)");

    model.eval();
    myelin::NoGradGuard ng;
    Tensorf preds = model(X);
    for (Eigen::Index i = 0; i < 4; ++i) {
      check((preds(i, 0) > 0.0f) == (mY(i, 0) > 0.5f), "Predicción XOR con nn::Sequential incorrecta");
    }
  }

  // 4) Capa nula e índice fuera de rango
  check_throws<std::invalid_argument>(
      []() {
        nn::Sequential seq;
        seq.add(nullptr);
      },
      "Sequential::add(nullptr) debe lanzar invalid_argument");
  check_throws<std::out_of_range>(
      []() {
        nn::Sequential seq;
        (void)seq.at(0);
      },
      "Sequential::at fuera de rango debe lanzar out_of_range");
}

void test_eval_and_train_mode_guards() {
  nn::Sequentiald model;
  model.emplace<nn::Lineard>(2, 4)
      .emplace<nn::BatchNorm1dd>(4)
      .emplace<nn::Dropoutd>(0.3);

  check(model.is_training() && model[1]->is_training() &&
            model[2]->is_training(),
        "El modelo debe iniciar en modo train()");

  {
    nn::EvalGuard eg(model);
    check(!model.is_training() && !model[1]->is_training() &&
              !model[2]->is_training(),
          "EvalGuard debe pasar el modelo y subcapas a eval()");
    {
      nn::TrainModeGuard tg(model, true);
      check(model.is_training() && model[2]->is_training(),
            "TrainModeGuard(true) anidado debe reactivar train()");
    }
    check(!model.is_training() && !model[2]->is_training(),
          "Al salir de TrainModeGuard debe restaurarse eval()");
  }
  check(model.is_training() && model[1]->is_training() &&
            model[2]->is_training(),
        "Al salir de EvalGuard debe restaurarse train()");

  // Seguridad frente a excepciones (desde estado previo eval())
  model.eval();
  try {
    nn::TrainModeGuard tg(model, true);
    check(model.is_training(), "TrainModeGuard activo antes de lanzar");
    throw std::runtime_error("boom");
  } catch (const std::runtime_error &) {
  }
  check(!model.is_training() && !model[2]->is_training(),
        "TrainModeGuard debe restaurar el modo previo tras excepción");
}

} // namespace

int main() {
  test_linear_layer();
  test_activation_modules();
  test_dropout_module();
  test_sequential_and_training();
  test_eval_and_train_mode_guards();

  if (g_failures > 0) {
    std::cerr << "test_nn: " << g_failures << " fallos.\n";
    return 1;
  }

  std::cout << "test_nn: OK\n";
  return 0;
}
