#include <iomanip>
#include <iostream>

#include <myelin/myelin.hpp>

int main() {
  namespace nn = myelin::nn;
  namespace optim = myelin::optim;
  namespace data = myelin::data;
  namespace metrics = myelin::metrics;

  nn::manual_seed(42ULL);

  myelin::Matrixf X(4, 2);
  X << 0.0f, 0.0f,
       0.0f, 1.0f,
       1.0f, 0.0f,
       1.0f, 1.0f;

  myelin::Matrixf y(4, 1);
  y << 0.0f, 1.0f, 1.0f, 0.0f;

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
  cfg.batch_size = 0; // full-batch
  cfg.verbose = true;
  cfg.log_every = 60;

  std::cout << model.summary() << '\n';
  trainer.fit(ds, cfg);

  const myelin::Matrixf logits = trainer.predict(X);
  const myelin::Matrixf probs = myelin::activation_forward<float>(logits, myelin::Activation::Sigmoid);
  const double acc = metrics::binary_accuracy(y, logits, 0.0);

  std::cout << "\nPredicciones XOR (accuracy=" << std::fixed << std::setprecision(1) << (acc * 100.0) << "%):\n"
            << std::setprecision(4);
  for (Eigen::Index i = 0; i < X.rows(); ++i) {
    const float prob = probs(i, 0);
    const int cls = (logits(i, 0) > 0.0f) ? 1 : 0;
    std::cout << "  [" << X(i, 0) << ", " << X(i, 1) << "] -> logit=" << std::setw(7) << logits(i, 0)
              << " prob=" << prob << " pred=" << cls << " real=" << static_cast<int>(y(i, 0)) << '\n';
  }

  return 0;
}
