#include <iostream>

#include <myelin/myelin.hpp>

static_assert(MYELIN_VERSION_MAJOR == 2 && MYELIN_VERSION_MINOR == 0,
              "Se esperaba myElin v2.0.x");
static_assert(myelin::FloatingScalar<float> && myelin::FloatingScalar<double>);

int main() {
  namespace data = myelin::data;
  namespace metrics = myelin::metrics;
  namespace nn = myelin::nn;
  namespace optim = myelin::optim;

  nn::manual_seed(42ULL);

  myelin::Matrixf X(4, 2);
  X << 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 1.0f, 1.0f;
  myelin::Matrixf y(4, 1);
  y << 0.0f, 1.0f, 1.0f, 0.0f;

  nn::Sequential model;
  model.emplace<nn::Linear>(2, 8, true, nn::InitScheme::XavierUniform)
      .emplace<nn::Tanh>()
      .emplace<nn::Linear>(8, 1, true, nn::InitScheme::XavierUniform);

  optim::AdamW opt(model.parameters(), 0.05f, 0.9f, 0.999f, 1e-8f, 1e-4f);
  nn::Trainer trainer(model, opt, myelin::Loss::BCEWithLogits);

  data::TensorDataset ds(X, y);
  nn::FitConfig cfg;
  cfg.epochs = 250;
  cfg.batch_size = 0;
  cfg.verbose = false;
  trainer.fit(ds, cfg);

  nn::EvalGuard eval_guard(model);
  myelin::NoGradGuard no_grad;
  const myelin::Tensorf logits = model(myelin::Tensorf::from_matrix(X, false));
  const double acc =
      metrics::binary_accuracy(y, logits.const_view(), 0.0);

  std::cout << "consumer_demo (myElin v" << myelin::kVersionString
            << ") | XOR accuracy: " << (acc * 100.0) << "%\n";

  return (acc >= 0.99) ? 0 : 1;
}
