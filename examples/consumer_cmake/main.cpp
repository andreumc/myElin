#include <array>
#include <cmath>
#include <iostream>

#include <myelin/myelin.hpp>

static_assert(MYELIN_VERSION_MAJOR == 2 && MYELIN_VERSION_MINOR >= 2,
              "Se esperaba myElin v2.2+");
static_assert(myelin::FloatingScalar<float> && myelin::FloatingScalar<double>);

int main() {
  namespace data = myelin::data;
  namespace infer = myelin::infer;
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

  auto engine = infer::InferenceEngine::from_sequential(model);
  myelin::Matrixf logits(4, 1);
  for (Eigen::Index r = 0; r < 4; ++r) {
    const std::array<float, 2> in_row = {X(r, 0), X(r, 1)};
    std::array<float, 1> out_row = {0.0f};
    engine.predict(in_row, out_row);
    logits(r, 0) = out_row[0];
  }

  const double acc = metrics::binary_accuracy(y, logits, 0.0);
  std::cout << "consumer_demo (myElin v" << myelin::kVersionString
            << ") | InferenceEngine XOR accuracy: " << (acc * 100.0) << "%\n";

  return (acc >= 0.99) ? 0 : 1;
}
