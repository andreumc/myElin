#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <myelin/autograd/autograd.hpp>
#include <myelin/autograd/no_grad.hpp>
#include <myelin/core/rng.hpp>
#include <myelin/data/dataloader.hpp>
#include <myelin/metrics/metrics.hpp>
#include <myelin/nn/module.hpp>
#include <myelin/optim/optimizer.hpp>
#include <myelin/optim/scheduler.hpp>

namespace myelin::nn {

struct EpochLog {
  std::size_t epoch = 0;
  double learning_rate = 0.0;
  double train_loss = 0.0;
  double val_loss = std::numeric_limits<double>::quiet_NaN();
  double train_metric = std::numeric_limits<double>::quiet_NaN();
  double val_metric = std::numeric_limits<double>::quiet_NaN();
  double elapsed_ms = 0.0;

  bool has_val() const noexcept { return std::isfinite(val_loss); }
};

struct EvalResult {
  double loss = 0.0;
  double metric = std::numeric_limits<double>::quiet_NaN();
  std::string metric_name;
};

struct FitHistory {
  std::string metric_name;
  std::vector<EpochLog> epochs;
  std::size_t best_epoch = 0;
  double best_val_loss = std::numeric_limits<double>::infinity();
  bool stopped_early = false;

  bool empty() const noexcept { return epochs.empty(); }
  std::size_t size() const noexcept { return epochs.size(); }

  void save_csv(const std::string& filepath) const {
    std::ofstream ofs(filepath);
    if (!ofs) {
      throw std::runtime_error("FitHistory::save_csv: no se pudo abrir " + filepath);
    }

    const std::string m_col = metric_name.empty() ? "metric" : metric_name;
    ofs << "epoch,lr,train_loss,val_loss,train_" << m_col << ",val_" << m_col << ",elapsed_ms\n";

    auto write_opt = [&](double v) {
      if (std::isfinite(v)) {
        ofs << v;
      }
    };

    ofs << std::setprecision(9);
    for (const auto& entry : epochs) {
      ofs << entry.epoch << ',' << entry.learning_rate << ',' << entry.train_loss << ',';
      write_opt(entry.val_loss);
      ofs << ',';
      write_opt(entry.train_metric);
      ofs << ',';
      write_opt(entry.val_metric);
      ofs << ',' << entry.elapsed_ms << '\n';
    }

    ofs.flush();
    if (!ofs.good()) {
      throw std::runtime_error("FitHistory::save_csv: error al escribir " + filepath);
    }
  }
};

template <typename Scalar>
struct FitConfigT {
  static_assert(is_supported_scalar_v<Scalar>, "myelin::nn solo soporta float y double.");

  std::size_t epochs = 100;
  std::size_t batch_size = 32; // 0 = full-batch
  bool shuffle = true;
  bool drop_last = false;
  std::uint64_t seed = 42ULL;

  Scalar clip_grad_norm = Scalar{0}; // > 0 activa recorte global L2
  Scalar huber_delta = kDefaultHuberDelta<Scalar>;

  // Early stopping (requiere conjunto de validación si patience > 0)
  std::size_t patience = 0; // 0 = desactivado
  double min_delta = 0.0;
  bool restore_best_weights = true;

  bool compute_metrics = true;
  bool verbose = false;
  std::size_t log_every = 0; // 0 = automático (~10 salidas)
  std::string history_csv_path;
  std::function<void(const EpochLog&)> on_epoch_end;
};

namespace trainer_detail {

inline std::string default_metric_name(Loss loss_type) {
  switch (loss_type) {
  case Loss::SoftmaxCrossEntropy:
  case Loss::BCEWithLogits:
  case Loss::BinaryCrossEntropy:
    return "accuracy";
  case Loss::MSE:
  case Loss::MAE:
  case Loss::Huber:
    return "r2";
  }
  return "metric";
}

// Acumulador en O(1) memoria: accuracy para clasificación y R^2 exacto (Chan)
// para regresión.
template <typename Scalar>
class MetricAccumulator {
public:
  explicit MetricAccumulator(Loss loss_type) : loss_type_(loss_type) {}

  void update(const TensorT<Scalar>& y_true, const TensorT<Scalar>& y_pred) {
    const auto yt = y_true.const_view();
    const auto yp = y_pred.const_view();
    const Eigen::Index n_rows = yt.rows();
    const Eigen::Index n_cols = yt.cols();
    if (n_rows == 0 || n_cols == 0) {
      return;
    }

    if (loss_type_ == Loss::SoftmaxCrossEntropy) {
      for (Eigen::Index r = 0; r < n_rows; ++r) {
        Eigen::Index pred_c = 0;
        Eigen::Index true_c = 0;
        yp.row(r).maxCoeff(&pred_c);
        yt.row(r).maxCoeff(&true_c);
        if (pred_c == true_c) {
          ++correct_;
        }
      }
      total_ += static_cast<std::size_t>(n_rows);
      return;
    }

    if (loss_type_ == Loss::BCEWithLogits || loss_type_ == Loss::BinaryCrossEntropy) {
      const double thresh = (loss_type_ == Loss::BCEWithLogits) ? 0.0 : 0.5;
      for (Eigen::Index r = 0; r < n_rows; ++r) {
        for (Eigen::Index c = 0; c < n_cols; ++c) {
          const bool p_pos = static_cast<double>(yp(r, c)) > thresh;
          const bool t_pos = static_cast<double>(yt(r, c)) > 0.5;
          if (p_pos == t_pos) {
            ++correct_;
          }
        }
      }
      total_ += static_cast<std::size_t>(n_rows * n_cols);
      return;
    }

    // Regresión: combinación estable de varianzas de Chan para R^2 exacto
    const MatrixT<double> yt_d = yt.template cast<double>();
    const MatrixT<double> yp_d = yp.template cast<double>();
    ss_res_ += (yt_d - yp_d).squaredNorm();

    const double nb = static_cast<double>(yt_d.size());
    const double mean_b = yt_d.mean();
    const double m2_b = (yt_d.array() - mean_b).square().sum();

    if (n_reg_ == 0.0) {
      n_reg_ = nb;
      mean_reg_ = mean_b;
      m2_reg_ = m2_b;
    } else {
      const double n_ab = n_reg_ + nb;
      const double delta = mean_b - mean_reg_;
      m2_reg_ += m2_b + delta * delta * (n_reg_ * nb / n_ab);
      mean_reg_ += delta * (nb / n_ab);
      n_reg_ = n_ab;
    }
  }

  double finalize() const noexcept {
    if (loss_type_ == Loss::SoftmaxCrossEntropy || loss_type_ == Loss::BCEWithLogits ||
        loss_type_ == Loss::BinaryCrossEntropy) {
      if (total_ == 0) {
        return std::numeric_limits<double>::quiet_NaN();
      }
      return static_cast<double>(correct_) / static_cast<double>(total_);
    }

    if (n_reg_ == 0.0) {
      return std::numeric_limits<double>::quiet_NaN();
    }
    if (m2_reg_ <= 0.0) {
      return (ss_res_ == 0.0) ? 1.0 : 0.0;
    }
    return 1.0 - (ss_res_ / m2_reg_);
  }

private:
  Loss loss_type_;
  std::size_t correct_ = 0;
  std::size_t total_ = 0;
  double ss_res_ = 0.0;
  double n_reg_ = 0.0;
  double mean_reg_ = 0.0;
  double m2_reg_ = 0.0;
};

} // namespace trainer_detail

template <typename Scalar> struct TrainerStateT {
  std::size_t current_epoch = 0;
  std::size_t no_improve_count = 0;
  bool has_loader_rng = false;
  std::string loader_rng_state;
  std::vector<MatrixT<Scalar>> best_params;
  std::vector<MatrixT<Scalar>> best_buffers;
  FitHistory history;
};

// Bucle de entrenamiento y validación de alto nivel sobre myelin::nn
template <typename Scalar>
class TrainerT {
  static_assert(is_supported_scalar_v<Scalar>, "myelin::nn solo soporta float y double.");

public:
  using ModuleType = ModuleT<Scalar>;
  using TensorType = TensorT<Scalar>;
  using MatrixType = MatrixT<Scalar>;
  using OptimizerType = optim::OptimizerT<Scalar>;
  using SchedulerType = optim::LRSchedulerT<Scalar>;
  using DatasetType = data::DatasetT<Scalar>;
  using ConfigType = FitConfigT<Scalar>;

  TrainerT(ModuleType& model, OptimizerType& optimizer, Loss loss_type, SchedulerType* scheduler = nullptr)
      : model_(model), optimizer_(optimizer), loss_type_(loss_type), scheduler_(scheduler) {
    history_.metric_name = trainer_detail::default_metric_name(loss_type_);
  }

  TrainerT(const TrainerT&) = delete;
  TrainerT& operator=(const TrainerT&) = delete;
  TrainerT(TrainerT&&) = delete;
  TrainerT& operator=(TrainerT&&) = delete;

  // Reinicia historial y estado de early stopping (conserva pesos actuales)
  void reset_state() {
    current_epoch_ = 0;
    no_improve_count_ = 0;
    has_loader_rng_ = false;
    best_params_.clear();
    best_buffers_.clear();
    history_ = FitHistory{};
    history_.metric_name = trainer_detail::default_metric_name(loss_type_);
  }

  // Entrena desde cero (reseteando historial y contador de épocas)
  FitHistory fit(const DatasetType& train_ds, const ConfigType& cfg = {}, const DatasetType* val_ds = nullptr) {
    reset_state();
    return run_epochs(train_ds, cfg, val_ds);
  }

  FitHistory fit(const DatasetType& train_ds, const DatasetType& val_ds, const ConfigType& cfg = {}) {
    return fit(train_ds, cfg, &val_ds);
  }

  // Continúa entrenando preservando historial, optimizador y mejor snapshot
  FitHistory partial_fit(const DatasetType& train_ds, const ConfigType& cfg = {}, const DatasetType* val_ds = nullptr) {
    return run_epochs(train_ds, cfg, val_ds);
  }

  FitHistory partial_fit(const DatasetType& train_ds, const DatasetType& val_ds, const ConfigType& cfg = {}) {
    return partial_fit(train_ds, cfg, &val_ds);
  }

  EvalResult evaluate(const DatasetType& dataset, std::size_t batch_size = 0,
                      Scalar huber_delta = kDefaultHuberDelta<Scalar>) {
    if (dataset.empty()) {
      throw std::invalid_argument("nn::Trainer::evaluate: el dataset no puede estar vacío.");
    }
    if (loss_type_ == Loss::Huber && (!std::isfinite(huber_delta) || huber_delta <= Scalar{0})) {
      throw std::invalid_argument("nn::Trainer::evaluate: huber_delta debe ser finito y > 0.");
    }

    const std::size_t eff_bs = (batch_size == 0) ? dataset.size() : batch_size;
    data::DataLoaderT<Scalar> loader(dataset, eff_bs, false, false);

    EvalGuard<Scalar> eval_guard(model_);
    NoGradGuard no_grad;

    double loss_sum = 0.0;
    std::size_t sample_count = 0;
    trainer_detail::MetricAccumulator<Scalar> acc(loss_type_);

    for (const auto& batch : loader) {
      TensorType preds = model_.forward(batch.inputs);
      TensorType batch_loss = compute_loss(batch.targets, preds, loss_type_, huber_delta);
      const std::size_t bs = static_cast<std::size_t>(batch.size());
      loss_sum += static_cast<double>(batch_loss.item()) * static_cast<double>(bs);
      sample_count += bs;
      acc.update(batch.targets, preds);
    }

    return EvalResult{loss_sum / static_cast<double>(sample_count), acc.finalize(),
                      trainer_detail::default_metric_name(loss_type_)};
  }

  TensorType predict(const TensorType& inputs) {
    EvalGuard<Scalar> eval_guard(model_);
    NoGradGuard no_grad;
    return model_.forward(inputs);
  }

  MatrixType predict(const MatrixType& inputs) {
    TensorType out = predict(TensorType::from_matrix(inputs, false));
    MatrixType res(out.rows(), out.cols());
    if (!out.empty()) {
      res = out.const_view();
    }
    return res;
  }

  const FitHistory& history() const noexcept { return history_; }
  std::size_t current_epoch() const noexcept { return current_epoch_; }
  Loss loss_type() const noexcept { return loss_type_; }

  ModuleType &model() noexcept { return model_; }
  const ModuleType &model() const noexcept { return model_; }
  OptimizerType &optimizer() noexcept { return optimizer_; }
  const OptimizerType &optimizer() const noexcept { return optimizer_; }
  SchedulerType *scheduler() noexcept { return scheduler_; }
  const SchedulerType *scheduler() const noexcept { return scheduler_; }

  std::size_t no_improve_count() const noexcept { return no_improve_count_; }

  bool restore_best() {
    if (best_params_.empty()) {
      return false;
    }
    restore_best_snapshot();
    return true;
  }

  TrainerStateT<Scalar> state() const {
    TrainerStateT<Scalar> st;
    st.current_epoch = current_epoch_;
    st.no_improve_count = no_improve_count_;
    st.has_loader_rng = has_loader_rng_;
    if (has_loader_rng_) {
      st.loader_rng_state = serialize_prng(loader_rng_);
    }
    st.best_params = best_params_;
    st.best_buffers = best_buffers_;
    st.history = history_;
    return st;
  }

  void set_state(TrainerStateT<Scalar> st) {
    if (!st.best_params.empty()) {
      const auto params = model_.parameters();
      if (st.best_params.size() != params.size()) {
        throw std::invalid_argument(
            "nn::Trainer::set_state: número de best_params incompatible.");
      }
      for (std::size_t i = 0; i < params.size(); ++i) {
        if (st.best_params[i].rows() != params[i].rows() ||
            st.best_params[i].cols() != params[i].cols()) {
          throw std::invalid_argument(
              "nn::Trainer::set_state: forma de best_params incompatible.");
        }
      }
    }
    if (!st.best_buffers.empty()) {
      const auto bufs = model_.buffers();
      if (st.best_buffers.size() != bufs.size()) {
        throw std::invalid_argument(
            "nn::Trainer::set_state: número de best_buffers incompatible.");
      }
      for (std::size_t i = 0; i < bufs.size(); ++i) {
        if (st.best_buffers[i].rows() != bufs[i].rows() ||
            st.best_buffers[i].cols() != bufs[i].cols()) {
          throw std::invalid_argument(
              "nn::Trainer::set_state: forma de best_buffers incompatible.");
        }
      }
    }

    if (st.has_loader_rng) {
      loader_rng_ = deserialize_prng(st.loader_rng_state);
    }
    has_loader_rng_ = st.has_loader_rng;
    current_epoch_ = st.current_epoch;
    no_improve_count_ = st.no_improve_count;
    best_params_ = std::move(st.best_params);
    best_buffers_ = std::move(st.best_buffers);
    history_ = std::move(st.history);
    if (history_.metric_name.empty()) {
      history_.metric_name = trainer_detail::default_metric_name(loss_type_);
    }
  }

private:
  void validate_config(const DatasetType& train_ds, const ConfigType& cfg, const DatasetType* val_ds) const {
    if (train_ds.empty()) {
      throw std::invalid_argument("nn::Trainer: el dataset de entrenamiento está vacío.");
    }
    if (val_ds != nullptr && val_ds->empty()) {
      throw std::invalid_argument("nn::Trainer: el dataset de validación está vacío.");
    }
    if (cfg.epochs == 0) {
      throw std::invalid_argument("nn::Trainer: epochs debe ser > 0.");
    }
    if (!std::isfinite(cfg.clip_grad_norm) || cfg.clip_grad_norm < Scalar{0}) {
      throw std::invalid_argument("nn::Trainer: clip_grad_norm debe ser finito y >= 0.");
    }
    if (!std::isfinite(cfg.min_delta) || cfg.min_delta < 0.0) {
      throw std::invalid_argument("nn::Trainer: min_delta debe ser finito y >= 0.");
    }
    if (loss_type_ == Loss::Huber && (!std::isfinite(cfg.huber_delta) || cfg.huber_delta <= Scalar{0})) {
      throw std::invalid_argument("nn::Trainer: huber_delta debe ser finito y > 0.");
    }
    if (cfg.patience > 0 && val_ds == nullptr) {
      throw std::invalid_argument("nn::Trainer: early stopping (patience > 0) requiere un dataset de validación.");
    }
  }

  void capture_best_snapshot() {
    const auto params = model_.parameters();
    best_params_.resize(params.size());
    for (std::size_t i = 0; i < params.size(); ++i) {
      best_params_[i].resize(params[i].rows(), params[i].cols());
      if (!params[i].empty()) {
        best_params_[i] = params[i].const_view();
      }
    }
    best_buffers_ = model_.buffers();
  }

  void restore_best_snapshot() {
    auto params = model_.parameters();
    if (best_params_.size() != params.size()) {
      throw std::logic_error("nn::Trainer: el número de parámetros cambió durante el entrenamiento.");
    }
    for (std::size_t i = 0; i < params.size(); ++i) {
      if (!params[i].empty()) {
        params[i].view() = best_params_[i];
      }
    }
    model_.set_buffers(best_buffers_);
  }

  FitHistory run_epochs(const DatasetType& train_ds, const ConfigType& cfg, const DatasetType* val_ds) {
    validate_config(train_ds, cfg, val_ds);

    const std::size_t eff_bs = (cfg.batch_size == 0) ? train_ds.size() : cfg.batch_size;
    if (!has_loader_rng_) {
      loader_rng_.seed(cfg.seed);
      has_loader_rng_ = true;
    }
    data::DataLoaderT<Scalar> train_loader(train_ds, eff_bs, cfg.shuffle, cfg.drop_last, cfg.seed);
    train_loader.set_rng(loader_rng_);

    if (train_loader.num_batches() == 0) {
      throw std::invalid_argument("nn::Trainer: batch_size > train_ds.size() con drop_last=true produce 0 lotes.");
    }

    const std::size_t print_step = (cfg.log_every > 0) ? cfg.log_every : std::max<std::size_t>(1, cfg.epochs / 10);

    history_.stopped_early = false;

    for (std::size_t local_ep = 1; local_ep <= cfg.epochs; ++local_ep) {
      const auto ep_t0 = std::chrono::steady_clock::now();
      ++current_epoch_;

      model_.train(true);
      const double ep_lr = static_cast<double>(optimizer_.learning_rate());

      double train_loss_sum = 0.0;
      std::size_t seen = 0;
      trainer_detail::MetricAccumulator<Scalar> train_acc(loss_type_);

      for (const auto& batch : train_loader) {
        optimizer_.zero_grad();
        TensorType preds = model_.forward(batch.inputs);
        TensorType loss_t = compute_loss(batch.targets, preds, loss_type_, cfg.huber_delta);
        loss_t.backward();

        if (cfg.clip_grad_norm > Scalar{0}) {
          (void)optim::clip_grad_norm(optimizer_, cfg.clip_grad_norm);
        }

        optimizer_.step();

        const std::size_t bs = static_cast<std::size_t>(batch.size());
        train_loss_sum += static_cast<double>(loss_t.item()) * static_cast<double>(bs);
        seen += bs;
        if (cfg.compute_metrics) {
          train_acc.update(batch.targets, preds);
        }
      }

      if (scheduler_ != nullptr) {
        scheduler_->step();
      }

      EpochLog log;
      log.epoch = current_epoch_;
      log.learning_rate = ep_lr;
      log.train_loss = train_loss_sum / static_cast<double>(seen);
      if (cfg.compute_metrics) {
        log.train_metric = train_acc.finalize();
      }

      bool trigger_stop = false;
      if (val_ds != nullptr) {
        const EvalResult val_res = evaluate(*val_ds, cfg.batch_size, cfg.huber_delta);
        log.val_loss = val_res.loss;
        if (cfg.compute_metrics) {
          log.val_metric = val_res.metric;
        }

        if (std::isfinite(val_res.loss) && (val_res.loss + cfg.min_delta < history_.best_val_loss)) {
          history_.best_val_loss = val_res.loss;
          history_.best_epoch = current_epoch_;
          no_improve_count_ = 0;
          capture_best_snapshot();
        } else {
          ++no_improve_count_;
          if (cfg.patience > 0 && no_improve_count_ >= cfg.patience) {
            history_.stopped_early = true;
            trigger_stop = true;
          }
        }
      }

      const auto ep_t1 = std::chrono::steady_clock::now();
      log.elapsed_ms = std::chrono::duration<double, std::milli>(ep_t1 - ep_t0).count();

      history_.epochs.push_back(log);

      if (cfg.verbose && (local_ep == 1 || local_ep % print_step == 0 || local_ep == cfg.epochs || trigger_stop)) {
        std::cout << "  Epoch " << std::setw(4) << log.epoch << " | lr=" << std::fixed << std::setprecision(5)
                  << log.learning_rate << " | tr_loss=" << std::setprecision(4) << log.train_loss;
        if (cfg.compute_metrics && std::isfinite(log.train_metric)) {
          std::cout << " | tr_" << history_.metric_name << "=" << log.train_metric;
        }
        if (log.has_val()) {
          std::cout << " | va_loss=" << log.val_loss;
          if (cfg.compute_metrics && std::isfinite(log.val_metric)) {
            std::cout << " | va_" << history_.metric_name << "=" << log.val_metric;
          }
        }
        std::cout << " | " << std::setprecision(1) << log.elapsed_ms << " ms";
        if (trigger_stop) {
          std::cout << " [early stop]";
        }
        std::cout << '\n';
      }

      loader_rng_ = train_loader.rng();

      if (cfg.on_epoch_end) {
        cfg.on_epoch_end(log);
      }

      if (trigger_stop) {
        break;
      }
    }

    if (val_ds != nullptr && cfg.restore_best_weights && !best_params_.empty()) {
      restore_best_snapshot();
    }

    if (!cfg.history_csv_path.empty()) {
      history_.save_csv(cfg.history_csv_path);
    }

    return history_;
  }

  ModuleType& model_;
  OptimizerType& optimizer_;
  Loss loss_type_;
  SchedulerType* scheduler_;

  std::size_t current_epoch_ = 0;
  std::size_t no_improve_count_ = 0;
  std::mt19937_64 loader_rng_{42ULL};
  bool has_loader_rng_ = false;
  std::vector<MatrixType> best_params_;
  std::vector<MatrixType> best_buffers_;
  FitHistory history_;
};

using FitConfigf = FitConfigT<float>;
using FitConfigd = FitConfigT<double>;
using FitConfig = FitConfigf;

using Trainerf = TrainerT<float>;
using Trainerd = TrainerT<double>;
using Trainer = Trainerf;

} // namespace myelin::nn
