#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <myelin/core/rng.hpp>
#include <myelin/data/dataloader.hpp>
#include <myelin/io/serializer.hpp>
#include <myelin/nn/module.hpp>
#include <myelin/nn/trainer.hpp>
#include <myelin/optim/adam.hpp>
#include <myelin/optim/rmsprop.hpp>
#include <myelin/optim/scheduler.hpp>
#include <myelin/optim/sgd.hpp>

namespace myelin::io {

inline constexpr std::uint16_t kCheckpointFormatVersion = 1U;

namespace ckpt_detail {

enum class OptimizerKind : std::uint8_t {
  SGD = 1U,
  RMSprop = 2U,
  Adam = 3U
};

enum class SchedulerKind : std::uint8_t {
  Constant = 1U,
  Step = 2U,
  Exponential = 3U,
  LinearWarmup = 4U,
  CosineAnnealing = 5U
};

inline void write_blob_u32(ByteWriter &w, const std::string &text) {
  if (text.size() > std::numeric_limits<std::uint32_t>::max()) {
    throw std::invalid_argument(
        "myelin::io::checkpoint: blob de texto demasiado grande.");
  }
  w.write_u32(static_cast<std::uint32_t>(text.size()));
  const auto *ptr = reinterpret_cast<const std::uint8_t *>(text.data());
  w.write_bytes(std::span<const std::uint8_t>(ptr, text.size()));
}

inline std::string read_blob_u32(ByteReader &r) {
  const std::uint32_t len = r.read_u32();
  if (len > r.remaining()) {
    throw std::runtime_error(
        "myelin::io::checkpoint: longitud de blob excede los bytes restantes.");
  }
  auto slice = r.read_bytes(len);
  return std::string(reinterpret_cast<const char *>(slice.data()), len);
}

template <FloatingScalar Scalar>
void write_matrix(ByteWriter &w, const MatrixT<Scalar> &mat) {
  w.write_u64(static_cast<std::uint64_t>(mat.rows()));
  w.write_u64(static_cast<std::uint64_t>(mat.cols()));
  for (Eigen::Index r = 0; r < mat.rows(); ++r) {
    for (Eigen::Index c = 0; c < mat.cols(); ++c) {
      detail::write_scalar<Scalar>(w, mat(r, c));
    }
  }
}

template <FloatingScalar Scalar>
MatrixT<Scalar> read_matrix(ByteReader &r) {
  const std::uint64_t rows_u = r.read_u64();
  const std::uint64_t cols_u = r.read_u64();
  if (rows_u > static_cast<std::uint64_t>(
                   std::numeric_limits<Eigen::Index>::max()) ||
      cols_u > static_cast<std::uint64_t>(
                   std::numeric_limits<Eigen::Index>::max())) {
    throw std::runtime_error(
        "myelin::io::checkpoint: dimensiones de matriz fuera de rango.");
  }

  std::uint64_t num_elems = 0ULL;
  std::uint64_t need_bytes = 0ULL;
  if (!checked_mul_u64(rows_u, cols_u, num_elems) ||
      !checked_mul_u64(num_elems, sizeof(Scalar), need_bytes) ||
      need_bytes > static_cast<std::uint64_t>(r.remaining())) {
    throw std::runtime_error(
        "myelin::io::checkpoint: tamaño de matriz excede los bytes restantes.");
  }

  const auto rows = static_cast<Eigen::Index>(rows_u);
  const auto cols = static_cast<Eigen::Index>(cols_u);
  MatrixT<Scalar> mat(rows, cols);
  for (Eigen::Index i = 0; i < rows; ++i) {
    for (Eigen::Index j = 0; j < cols; ++j) {
      mat(i, j) = detail::read_scalar<Scalar>(r);
    }
  }
  return mat;
}

inline bool approx_equal_hp(double a, double b) noexcept {
  return std::abs(a - b) <=
         1e-12 * std::max(1.0, std::max(std::abs(a), std::abs(b)));
}

template <FloatingScalar Scalar>
void encode_optimizer(ByteWriter &w, const optim::OptimizerT<Scalar> &opt) {
  if (const auto *sgd = dynamic_cast<const optim::SGDT<Scalar> *>(&opt)) {
    w.write_u8(static_cast<std::uint8_t>(OptimizerKind::SGD));
    w.write_f64(static_cast<double>(sgd->learning_rate()));
    w.write_u64(static_cast<std::uint64_t>(sgd->step_count()));
    w.write_u32(static_cast<std::uint32_t>(sgd->states().size()));
    w.write_f64(static_cast<double>(sgd->momentum()));
    w.write_f64(static_cast<double>(sgd->dampening()));
    w.write_f64(static_cast<double>(sgd->weight_decay()));
    w.write_u8(sgd->nesterov() ? 1U : 0U);

    for (const auto &st : sgd->states()) {
      w.write_u8(st.initialized ? 1U : 0U);
      if (st.initialized) {
        write_matrix<Scalar>(w, st.velocity);
      }
    }
  } else if (const auto *rms =
                 dynamic_cast<const optim::RMSpropT<Scalar> *>(&opt)) {
    w.write_u8(static_cast<std::uint8_t>(OptimizerKind::RMSprop));
    w.write_f64(static_cast<double>(rms->learning_rate()));
    w.write_u64(static_cast<std::uint64_t>(rms->step_count()));
    w.write_u32(static_cast<std::uint32_t>(rms->states().size()));
    w.write_f64(static_cast<double>(rms->alpha()));
    w.write_f64(static_cast<double>(rms->eps()));
    w.write_f64(static_cast<double>(rms->weight_decay()));
    w.write_f64(static_cast<double>(rms->momentum()));
    w.write_u8(rms->centered() ? 1U : 0U);

    for (const auto &st : rms->states()) {
      w.write_u8(st.initialized ? 1U : 0U);
      if (st.initialized) {
        write_matrix<Scalar>(w, st.square_avg);
        if (rms->centered()) {
          write_matrix<Scalar>(w, st.grad_avg);
        }
        if (rms->momentum() > Scalar{0}) {
          write_matrix<Scalar>(w, st.momentum_buf);
        }
      }
    }
  } else if (const auto *adam =
                 dynamic_cast<const optim::AdamT<Scalar> *>(&opt)) {
    w.write_u8(static_cast<std::uint8_t>(OptimizerKind::Adam));
    w.write_f64(static_cast<double>(adam->learning_rate()));
    w.write_u64(static_cast<std::uint64_t>(adam->step_count()));
    w.write_u32(static_cast<std::uint32_t>(adam->states().size()));
    w.write_f64(static_cast<double>(adam->beta1()));
    w.write_f64(static_cast<double>(adam->beta2()));
    w.write_f64(static_cast<double>(adam->eps()));
    w.write_f64(static_cast<double>(adam->weight_decay()));
    w.write_u8(adam->decoupled_weight_decay() ? 1U : 0U);

    for (const auto &st : adam->states()) {
      w.write_u8(st.initialized ? 1U : 0U);
      if (st.initialized) {
        w.write_u64(static_cast<std::uint64_t>(st.t));
        write_matrix<Scalar>(w, st.m);
        write_matrix<Scalar>(w, st.v);
      }
    }
  } else {
    throw std::runtime_error(
        "myelin::io::checkpoint: tipo de optimizador no soportado.");
  }
}

template <FloatingScalar Scalar>
void decode_optimizer(ByteReader &r, optim::OptimizerT<Scalar> &opt) {
  const auto kind = static_cast<OptimizerKind>(r.read_u8());
  const double lr = r.read_f64();
  const std::uint64_t step_count = r.read_u64();
  const std::uint32_t num_params = r.read_u32();

  if (num_params != opt.parameters().size()) {
    throw std::runtime_error(
        "myelin::io::checkpoint: el número de parámetros del optimizador no "
        "coincide con el checkpoint.");
  }

  switch (kind) {
  case OptimizerKind::SGD: {
    auto *sgd = dynamic_cast<optim::SGDT<Scalar> *>(&opt);
    if (sgd == nullptr) {
      throw std::runtime_error(
          "myelin::io::checkpoint: el checkpoint contiene SGD, pero el "
          "optimizador destino es de otro tipo.");
    }
    const double mom = r.read_f64();
    const double damp = r.read_f64();
    const double wd = r.read_f64();
    const std::uint8_t nest_flag = r.read_u8();
    if (nest_flag != 0U && nest_flag != 1U) {
      throw std::runtime_error(
          "myelin::io::checkpoint: flag nesterov inválido en SGD.");
    }
    const bool nest = (nest_flag == 1U);
    if (!approx_equal_hp(mom, static_cast<double>(sgd->momentum())) ||
        !approx_equal_hp(damp, static_cast<double>(sgd->dampening())) ||
        !approx_equal_hp(wd, static_cast<double>(sgd->weight_decay())) ||
        nest != sgd->nesterov()) {
      throw std::runtime_error(
          "myelin::io::checkpoint: los hiperparámetros de SGD no coinciden con "
          "el checkpoint.");
    }
    std::vector<typename optim::SGDT<Scalar>::ParamState> states(num_params);
    for (std::uint32_t i = 0U; i < num_params; ++i) {
      const std::uint8_t init_flag = r.read_u8();
      if (init_flag != 0U && init_flag != 1U) {
        throw std::runtime_error(
            "myelin::io::checkpoint: flag initialized inválido en SGD.");
      }
      states[i].initialized = (init_flag == 1U);
      if (states[i].initialized) {
        states[i].velocity = read_matrix<Scalar>(r);
      }
    }
    sgd->set_states(std::move(states));
    sgd->set_learning_rate(static_cast<Scalar>(lr));
    sgd->set_step_count(static_cast<std::size_t>(step_count));
    return;
  }

  case OptimizerKind::RMSprop: {
    auto *rms = dynamic_cast<optim::RMSpropT<Scalar> *>(&opt);
    if (rms == nullptr) {
      throw std::runtime_error(
          "myelin::io::checkpoint: el checkpoint contiene RMSprop, pero el "
          "optimizador destino es de otro tipo.");
    }
    const double alpha = r.read_f64();
    const double eps = r.read_f64();
    const double wd = r.read_f64();
    const double mom = r.read_f64();
    const std::uint8_t centered_flag = r.read_u8();
    if (centered_flag != 0U && centered_flag != 1U) {
      throw std::runtime_error(
          "myelin::io::checkpoint: flag centered inválido en RMSprop.");
    }
    const bool centered = (centered_flag == 1U);
    if (!approx_equal_hp(alpha, static_cast<double>(rms->alpha())) ||
        !approx_equal_hp(eps, static_cast<double>(rms->eps())) ||
        !approx_equal_hp(wd, static_cast<double>(rms->weight_decay())) ||
        !approx_equal_hp(mom, static_cast<double>(rms->momentum())) ||
        centered != rms->centered()) {
      throw std::runtime_error(
          "myelin::io::checkpoint: los hiperparámetros de RMSprop no coinciden "
          "con el checkpoint.");
    }
    std::vector<typename optim::RMSpropT<Scalar>::ParamState> states(
        num_params);
    for (std::uint32_t i = 0U; i < num_params; ++i) {
      const std::uint8_t init_flag = r.read_u8();
      if (init_flag != 0U && init_flag != 1U) {
        throw std::runtime_error(
            "myelin::io::checkpoint: flag initialized inválido en RMSprop.");
      }
      states[i].initialized = (init_flag == 1U);
      if (states[i].initialized) {
        states[i].square_avg = read_matrix<Scalar>(r);
        if (centered) {
          states[i].grad_avg = read_matrix<Scalar>(r);
        }
        if (rms->momentum() > Scalar{0}) {
          states[i].momentum_buf = read_matrix<Scalar>(r);
        }
      }
    }
    rms->set_states(std::move(states));
    rms->set_learning_rate(static_cast<Scalar>(lr));
    rms->set_step_count(static_cast<std::size_t>(step_count));
    return;
  }

  case OptimizerKind::Adam: {
    auto *adam = dynamic_cast<optim::AdamT<Scalar> *>(&opt);
    if (adam == nullptr) {
      throw std::runtime_error(
          "myelin::io::checkpoint: el checkpoint contiene Adam/AdamW, pero el "
          "optimizador destino es de otro tipo.");
    }
    const double b1 = r.read_f64();
    const double b2 = r.read_f64();
    const double eps = r.read_f64();
    const double wd = r.read_f64();
    const std::uint8_t decoupled_flag = r.read_u8();
    if (decoupled_flag != 0U && decoupled_flag != 1U) {
      throw std::runtime_error(
          "myelin::io::checkpoint: flag decoupled inválido en Adam.");
    }
    const bool decoupled = (decoupled_flag == 1U);
    if (!approx_equal_hp(b1, static_cast<double>(adam->beta1())) ||
        !approx_equal_hp(b2, static_cast<double>(adam->beta2())) ||
        !approx_equal_hp(eps, static_cast<double>(adam->eps())) ||
        !approx_equal_hp(wd, static_cast<double>(adam->weight_decay())) ||
        decoupled != adam->decoupled_weight_decay()) {
      throw std::runtime_error(
          "myelin::io::checkpoint: los hiperparámetros de Adam/AdamW no "
          "coinciden con el checkpoint.");
    }
    std::vector<typename optim::AdamT<Scalar>::ParamState> states(num_params);
    for (std::uint32_t i = 0U; i < num_params; ++i) {
      const std::uint8_t init_flag = r.read_u8();
      if (init_flag != 0U && init_flag != 1U) {
        throw std::runtime_error(
            "myelin::io::checkpoint: flag initialized inválido en Adam.");
      }
      states[i].initialized = (init_flag == 1U);
      if (states[i].initialized) {
        states[i].t = static_cast<std::size_t>(r.read_u64());
        states[i].m = read_matrix<Scalar>(r);
        states[i].v = read_matrix<Scalar>(r);
      }
    }
    adam->set_states(std::move(states));
    adam->set_learning_rate(static_cast<Scalar>(lr));
    adam->set_step_count(static_cast<std::size_t>(step_count));
    return;
  }
  }

  throw std::runtime_error(
      "myelin::io::checkpoint: OptimizerKind desconocido en el checkpoint.");
}

template <FloatingScalar Scalar>
void encode_scheduler(ByteWriter &w, const optim::LRSchedulerT<Scalar> &sched) {
  auto write_common = [&](SchedulerKind kind) {
    w.write_u8(static_cast<std::uint8_t>(kind));
    w.write_f64(static_cast<double>(sched.base_lr()));
    w.write_f64(static_cast<double>(sched.last_lr()));
    w.write_u64(static_cast<std::uint64_t>(sched.last_step()));
  };

  if (const auto *c =
          dynamic_cast<const optim::ConstantLRT<Scalar> *>(&sched)) {
    write_common(SchedulerKind::Constant);
    w.write_f64(static_cast<double>(c->factor()));
    w.write_u64(static_cast<std::uint64_t>(c->total_iters()));
  } else if (const auto *s =
                 dynamic_cast<const optim::StepLRT<Scalar> *>(&sched)) {
    write_common(SchedulerKind::Step);
    w.write_u64(static_cast<std::uint64_t>(s->step_size()));
    w.write_f64(static_cast<double>(s->gamma()));
  } else if (const auto *e =
                 dynamic_cast<const optim::ExponentialLRT<Scalar> *>(&sched)) {
    write_common(SchedulerKind::Exponential);
    w.write_f64(static_cast<double>(e->gamma()));
  } else if (const auto *lw =
                 dynamic_cast<const optim::LinearWarmupLRT<Scalar> *>(&sched)) {
    write_common(SchedulerKind::LinearWarmup);
    w.write_u64(static_cast<std::uint64_t>(lw->warmup_steps()));
    w.write_f64(static_cast<double>(lw->start_factor()));
  } else if (const auto *ca =
                 dynamic_cast<const optim::CosineAnnealingLRT<Scalar> *>(
                     &sched)) {
    write_common(SchedulerKind::CosineAnnealing);
    w.write_u64(static_cast<std::uint64_t>(ca->t_max()));
    w.write_f64(static_cast<double>(ca->eta_min()));
    w.write_u64(static_cast<std::uint64_t>(ca->warmup_steps()));
    w.write_f64(static_cast<double>(ca->warmup_start_factor()));
    w.write_u8(ca->clamp_after_t_max() ? 1U : 0U);
  } else {
    throw std::runtime_error(
        "myelin::io::checkpoint: tipo de LRScheduler no soportado.");
  }
}

template <FloatingScalar Scalar>
void decode_scheduler(ByteReader &r, optim::LRSchedulerT<Scalar> &sched) {
  const auto kind = static_cast<SchedulerKind>(r.read_u8());
  const double base_lr = r.read_f64();
  const double last_lr = r.read_f64();
  const std::uint64_t last_step = r.read_u64();

  switch (kind) {
  case SchedulerKind::Constant: {
    const auto *c = dynamic_cast<const optim::ConstantLRT<Scalar> *>(&sched);
    if (c == nullptr) {
      throw std::runtime_error(
          "myelin::io::checkpoint: el checkpoint contiene ConstantLR.");
    }
    const double factor = r.read_f64();
    const std::uint64_t total_iters = r.read_u64();
    if (!approx_equal_hp(factor, static_cast<double>(c->factor())) ||
        total_iters != static_cast<std::uint64_t>(c->total_iters())) {
      throw std::runtime_error(
          "myelin::io::checkpoint: hiperparámetros de ConstantLR "
          "incompatibles.");
    }
    break;
  }

  case SchedulerKind::Step: {
    const auto *s = dynamic_cast<const optim::StepLRT<Scalar> *>(&sched);
    if (s == nullptr) {
      throw std::runtime_error(
          "myelin::io::checkpoint: el checkpoint contiene StepLR.");
    }
    const std::uint64_t step_size = r.read_u64();
    const double gamma = r.read_f64();
    if (step_size != static_cast<std::uint64_t>(s->step_size()) ||
        !approx_equal_hp(gamma, static_cast<double>(s->gamma()))) {
      throw std::runtime_error(
          "myelin::io::checkpoint: hiperparámetros de StepLR incompatibles.");
    }
    break;
  }

  case SchedulerKind::Exponential: {
    const auto *e = dynamic_cast<const optim::ExponentialLRT<Scalar> *>(&sched);
    if (e == nullptr) {
      throw std::runtime_error(
          "myelin::io::checkpoint: el checkpoint contiene ExponentialLR.");
    }
    const double gamma = r.read_f64();
    if (!approx_equal_hp(gamma, static_cast<double>(e->gamma()))) {
      throw std::runtime_error(
          "myelin::io::checkpoint: hiperparámetros de ExponentialLR "
          "incompatibles.");
    }
    break;
  }

  case SchedulerKind::LinearWarmup: {
    const auto *lw =
        dynamic_cast<const optim::LinearWarmupLRT<Scalar> *>(&sched);
    if (lw == nullptr) {
      throw std::runtime_error(
          "myelin::io::checkpoint: el checkpoint contiene LinearWarmupLR.");
    }
    const std::uint64_t warmup = r.read_u64();
    const double start_f = r.read_f64();
    if (warmup != static_cast<std::uint64_t>(lw->warmup_steps()) ||
        !approx_equal_hp(start_f, static_cast<double>(lw->start_factor()))) {
      throw std::runtime_error(
          "myelin::io::checkpoint: hiperparámetros de LinearWarmupLR "
          "incompatibles.");
    }
    break;
  }

  case SchedulerKind::CosineAnnealing: {
    const auto *ca =
        dynamic_cast<const optim::CosineAnnealingLRT<Scalar> *>(&sched);
    if (ca == nullptr) {
      throw std::runtime_error(
          "myelin::io::checkpoint: el checkpoint contiene CosineAnnealingLR.");
    }
    const std::uint64_t t_max = r.read_u64();
    const double eta_min = r.read_f64();
    const std::uint64_t warmup = r.read_u64();
    const double start_f = r.read_f64();
    const std::uint8_t clamp_flag = r.read_u8();
    if (clamp_flag != 0U && clamp_flag != 1U) {
      throw std::runtime_error(
          "myelin::io::checkpoint: flag clamp_after_t_max inválido.");
    }
    const bool clamp = (clamp_flag == 1U);
    if (t_max != static_cast<std::uint64_t>(ca->t_max()) ||
        !approx_equal_hp(eta_min, static_cast<double>(ca->eta_min())) ||
        warmup != static_cast<std::uint64_t>(ca->warmup_steps()) ||
        !approx_equal_hp(start_f,
                         static_cast<double>(ca->warmup_start_factor())) ||
        clamp != ca->clamp_after_t_max()) {
      throw std::runtime_error(
          "myelin::io::checkpoint: hiperparámetros de CosineAnnealingLR "
          "incompatibles.");
    }
    break;
  }

  default:
    throw std::runtime_error(
        "myelin::io::checkpoint: SchedulerKind desconocido en el checkpoint.");
  }

  sched.restore_state(static_cast<Scalar>(base_lr),
                      static_cast<Scalar>(last_lr),
                      static_cast<std::size_t>(last_step));
}

template <FloatingScalar Scalar>
void encode_trainer_state(ByteWriter &w, const nn::TrainerT<Scalar> &trainer) {
  const auto st = trainer.state();
  w.write_u8(static_cast<std::uint8_t>(trainer.loss_type()));
  w.write_u64(static_cast<std::uint64_t>(st.current_epoch));
  w.write_u64(static_cast<std::uint64_t>(st.no_improve_count));

  w.write_u8(st.has_loader_rng ? 1U : 0U);
  if (st.has_loader_rng) {
    write_blob_u32(w, st.loader_rng_state);
  }

  w.write_u32(static_cast<std::uint32_t>(st.best_params.size()));
  for (const auto &mat : st.best_params) {
    write_matrix<Scalar>(w, mat);
  }

  w.write_u32(static_cast<std::uint32_t>(st.best_buffers.size()));
  for (const auto &buf : st.best_buffers) {
    write_matrix<Scalar>(w, buf);
  }

  w.write_string_u16(st.history.metric_name);
  w.write_u64(static_cast<std::uint64_t>(st.history.best_epoch));
  w.write_f64(st.history.best_val_loss);
  w.write_u8(st.history.stopped_early ? 1U : 0U);

  w.write_u32(static_cast<std::uint32_t>(st.history.epochs.size()));
  for (const auto &ep : st.history.epochs) {
    w.write_u64(static_cast<std::uint64_t>(ep.epoch));
    w.write_f64(ep.learning_rate);
    w.write_f64(ep.train_loss);
    w.write_f64(ep.val_loss);
    w.write_f64(ep.train_metric);
    w.write_f64(ep.val_metric);
    w.write_f64(ep.elapsed_ms);
  }
}

template <FloatingScalar Scalar>
void decode_trainer_state(ByteReader &r, nn::TrainerT<Scalar> &trainer) {
  const auto loss_type = static_cast<Loss>(r.read_u8());
  if (loss_type != trainer.loss_type()) {
    throw std::runtime_error(
        "myelin::io::checkpoint: la función de pérdida del Trainer no coincide "
        "con el checkpoint.");
  }

  nn::TrainerStateT<Scalar> st;
  st.current_epoch = static_cast<std::size_t>(r.read_u64());
  st.no_improve_count = static_cast<std::size_t>(r.read_u64());

  const std::uint8_t has_rng = r.read_u8();
  if (has_rng != 0U && has_rng != 1U) {
    throw std::runtime_error(
        "myelin::io::checkpoint: flag has_loader_rng inválido.");
  }
  st.has_loader_rng = (has_rng == 1U);
  if (st.has_loader_rng) {
    st.loader_rng_state = read_blob_u32(r);
  }

  const std::uint32_t n_best_p = r.read_u32();
  if (static_cast<std::uint64_t>(n_best_p) > r.remaining() / 16U) {
    throw std::runtime_error(
        "myelin::io::checkpoint: conteo de best_params excede el archivo.");
  }
  st.best_params.reserve(n_best_p);
  for (std::uint32_t i = 0U; i < n_best_p; ++i) {
    st.best_params.push_back(read_matrix<Scalar>(r));
  }

  const std::uint32_t n_best_b = r.read_u32();
  if (static_cast<std::uint64_t>(n_best_b) > r.remaining() / 16U) {
    throw std::runtime_error(
        "myelin::io::checkpoint: conteo de best_buffers excede el archivo.");
  }
  st.best_buffers.reserve(n_best_b);
  for (std::uint32_t i = 0U; i < n_best_b; ++i) {
    st.best_buffers.push_back(read_matrix<Scalar>(r));
  }

  st.history.metric_name = r.read_string_u16();
  st.history.best_epoch = static_cast<std::size_t>(r.read_u64());
  st.history.best_val_loss = r.read_f64();
  const std::uint8_t stopped = r.read_u8();
  if (stopped != 0U && stopped != 1U) {
    throw std::runtime_error(
        "myelin::io::checkpoint: flag stopped_early inválido.");
  }
  st.history.stopped_early = (stopped == 1U);

  const std::uint32_t n_logs = r.read_u32();
  // Cada EpochLog ocupa exactamente 7 * 8 = 56 bytes
  std::uint64_t logs_bytes = 0ULL;
  if (!checked_mul_u64(n_logs, 56ULL, logs_bytes) ||
      logs_bytes > static_cast<std::uint64_t>(r.remaining())) {
    throw std::runtime_error(
        "myelin::io::checkpoint: conteo de EpochLog excede el archivo.");
  }
  st.history.epochs.resize(n_logs);
  for (std::uint32_t i = 0U; i < n_logs; ++i) {
    auto &ep = st.history.epochs[i];
    ep.epoch = static_cast<std::size_t>(r.read_u64());
    ep.learning_rate = r.read_f64();
    ep.train_loss = r.read_f64();
    ep.val_loss = r.read_f64();
    ep.train_metric = r.read_f64();
    ep.val_metric = r.read_f64();
    ep.elapsed_ms = r.read_f64();
  }

  trainer.set_state(std::move(st));
}

template <FloatingScalar Scalar>
void restore_model_in_place(nn::SequentialT<Scalar> &dst,
                            const nn::SequentialT<Scalar> &src) {
  if (dst.size() != src.size()) {
    throw std::runtime_error(
        "myelin::io::checkpoint: número de capas del modelo incompatible.");
  }
  for (std::size_t i = 0; i < dst.size(); ++i) {
    if (dst[i]->name() != src[i]->name()) {
      throw std::runtime_error(
          "myelin::io::checkpoint: arquitectura incompatible en capa " +
          std::to_string(i) + " (esperada '" + dst[i]->name() +
          "', en checkpoint '" + src[i]->name() + "').");
    }
  }

  auto dst_params = dst.parameters();
  const auto src_params = src.parameters();
  if (dst_params.size() != src_params.size()) {
    throw std::runtime_error(
        "myelin::io::checkpoint: número de parámetros incompatible.");
  }
  for (std::size_t i = 0; i < dst_params.size(); ++i) {
    if (!dst_params[i].same_shape(src_params[i])) {
      throw std::runtime_error(
          "myelin::io::checkpoint: forma de parámetro incompatible.");
    }
    if (!dst_params[i].empty()) {
      dst_params[i].view() = src_params[i].const_view();
    }
    dst_params[i].zero_grad();
  }

  dst.set_buffers(src.buffers());
}

} // namespace ckpt_detail

// --- API de serialización/carga en memoria y en disco ---

// Serializa un checkpoint completo a bytes (.myelin v1 + sección CheckpointState)
template <FloatingScalar Scalar>
std::vector<std::uint8_t> serialize_checkpoint(
    const nn::SequentialT<Scalar> &model,
    const optim::OptimizerT<Scalar> *optimizer = nullptr,
    const optim::LRSchedulerT<Scalar> *scheduler = nullptr,
    const nn::TrainerT<Scalar> *trainer = nullptr,
    const data::DataLoaderT<Scalar> *dataloader = nullptr,
    const data::StandardScalerT<Scalar> *scaler = nullptr,
    const std::vector<std::pair<std::string, std::string>> &metadata = {}) {
  const auto base_bytes = serialize_model<Scalar>(model, scaler, metadata);
  MyelinFile container = decode_container(base_bytes);

  ByteWriter w;
  w.write_u16(kCheckpointFormatVersion);
  w.write_u8(static_cast<std::uint8_t>(detail::scalar_dtype<Scalar>()));
  w.write_string_u16(prng_format_id());
  ckpt_detail::write_blob_u32(w, nn::get_rng_state());

  w.write_u8(dataloader != nullptr ? 1U : 0U);
  if (dataloader != nullptr) {
    w.write_u64(static_cast<std::uint64_t>(dataloader->epoch_count()));
    ckpt_detail::write_blob_u32(w, dataloader->rng_state());
  }

  w.write_u8(optimizer != nullptr ? 1U : 0U);
  if (optimizer != nullptr) {
    ckpt_detail::encode_optimizer<Scalar>(w, *optimizer);
  }

  w.write_u8(scheduler != nullptr ? 1U : 0U);
  if (scheduler != nullptr) {
    ckpt_detail::encode_scheduler<Scalar>(w, *scheduler);
  }

  w.write_u8(trainer != nullptr ? 1U : 0U);
  if (trainer != nullptr) {
    ckpt_detail::encode_trainer_state<Scalar>(w, *trainer);
  }

  container.sections.push_back(SectionRecord{
      static_cast<std::uint32_t>(SectionTag::CheckpointState),
      kSectionFlagOptional, w.take_bytes()});

  return encode_container(container);
}

// Restaura un checkpoint in-place sobre un modelo y componentes ya construidos.
// Devuelve el StandardScaler y los metadatos si estaban presentes en el archivo.
template <FloatingScalar Scalar>
ModelPackageT<Scalar> deserialize_checkpoint(
    std::span<const std::uint8_t> bytes, nn::SequentialT<Scalar> &model,
    optim::OptimizerT<Scalar> *optimizer = nullptr,
    optim::LRSchedulerT<Scalar> *scheduler = nullptr,
    nn::TrainerT<Scalar> *trainer = nullptr,
    data::DataLoaderT<Scalar> *dataloader = nullptr) {
  ModelPackageT<Scalar> pkg = deserialize_model<Scalar>(bytes);
  const MyelinFile container = decode_container(bytes);

  const SectionRecord *ckpt_sec = nullptr;
  for (const auto &sec : container.sections) {
    if (sec.tag == static_cast<std::uint32_t>(SectionTag::CheckpointState)) {
      if (ckpt_sec != nullptr) {
        throw std::runtime_error(
            "myelin::io::checkpoint: sección CheckpointState duplicada.");
      }
      ckpt_sec = &sec;
    }
  }
  if (ckpt_sec == nullptr) {
    throw std::runtime_error(
        "myelin::io::checkpoint: el archivo .myelin no contiene sección "
        "CheckpointState.");
  }

  ByteReader r(ckpt_sec->payload);
  const std::uint16_t ckpt_ver = r.read_u16();
  if (ckpt_ver != kCheckpointFormatVersion) {
    throw std::runtime_error(
        "myelin::io::checkpoint: versión de checkpoint no soportada (" +
        std::to_string(ckpt_ver) + ").");
  }

  const std::uint8_t raw_dtype = r.read_u8();
  if (!is_valid_dtype(raw_dtype) ||
      static_cast<DType>(raw_dtype) != detail::scalar_dtype<Scalar>()) {
    throw std::runtime_error(
        "myelin::io::checkpoint: dtype de CheckpointState incompatible.");
  }

  const std::string stored_prng_id = r.read_string_u16();
  if (stored_prng_id != prng_format_id()) {
    throw std::runtime_error(
        "myelin::io::checkpoint: formato de PRNG incompatible ('" +
        stored_prng_id + "' vs '" + std::string(prng_format_id()) + "').");
  }
  const std::string global_rng_blob = ckpt_detail::read_blob_u32(r);

  // Restaura modelo in-place (preservando handles de TensorT en el optimizador)
  ckpt_detail::restore_model_in_place<Scalar>(model, pkg.model);

  const std::uint8_t has_dl = r.read_u8();
  if (has_dl != 0U && has_dl != 1U) {
    throw std::runtime_error(
        "myelin::io::checkpoint: flag has_dataloader inválido.");
  }
  if (has_dl == 1U) {
    const std::uint64_t ep_cnt = r.read_u64();
    const std::string dl_rng = ckpt_detail::read_blob_u32(r);
    if (dataloader != nullptr) {
      dataloader->set_epoch_count(static_cast<std::size_t>(ep_cnt));
      dataloader->set_rng_state(dl_rng);
    }
  } else if (dataloader != nullptr) {
    throw std::runtime_error(
        "myelin::io::checkpoint: se solicitó restaurar DataLoader, pero el "
        "checkpoint no guarda uno.");
  }

  const std::uint8_t has_opt = r.read_u8();
  if (has_opt != 0U && has_opt != 1U) {
    throw std::runtime_error(
        "myelin::io::checkpoint: flag has_optimizer inválido.");
  }
  if (has_opt == 1U) {
    if (optimizer == nullptr) {
      throw std::runtime_error(
          "myelin::io::checkpoint: el checkpoint incluye estado de "
          "optimizador; pasa un Optimizer destino.");
    }
    ckpt_detail::decode_optimizer<Scalar>(r, *optimizer);
  } else if (optimizer != nullptr) {
    throw std::runtime_error(
        "myelin::io::checkpoint: se solicitó restaurar Optimizer, pero el "
        "checkpoint no incluye uno.");
  }

  const std::uint8_t has_sched = r.read_u8();
  if (has_sched != 0U && has_sched != 1U) {
    throw std::runtime_error(
        "myelin::io::checkpoint: flag has_scheduler inválido.");
  }
  if (has_sched == 1U) {
    if (scheduler == nullptr) {
      throw std::runtime_error(
          "myelin::io::checkpoint: el checkpoint incluye estado de "
          "LRScheduler; pasa un scheduler destino.");
    }
    ckpt_detail::decode_scheduler<Scalar>(r, *scheduler);
  } else if (scheduler != nullptr) {
    throw std::runtime_error(
        "myelin::io::checkpoint: se solicitó restaurar LRScheduler, pero el "
        "checkpoint no incluye uno.");
  }

  const std::uint8_t has_trainer = r.read_u8();
  if (has_trainer != 0U && has_trainer != 1U) {
    throw std::runtime_error(
        "myelin::io::checkpoint: flag has_trainer inválido.");
  }
  if (has_trainer == 1U) {
    if (trainer == nullptr) {
      throw std::runtime_error(
          "myelin::io::checkpoint: el checkpoint incluye estado de Trainer; "
          "pasa un Trainer destino.");
    }
    ckpt_detail::decode_trainer_state<Scalar>(r, *trainer);
  } else if (trainer != nullptr) {
    throw std::runtime_error(
        "myelin::io::checkpoint: se solicitó restaurar Trainer, pero el "
        "checkpoint no incluye uno.");
  }

  if (!r.eof()) {
    throw std::runtime_error(
        "myelin::io::checkpoint: bytes sobrantes en la sección "
        "CheckpointState.");
  }

  // Restaurar PRNG global al final (cuando todo lo demás ha validado)
  nn::set_rng_state(global_rng_blob);
  return pkg;
}

// --- Atajos en disco (bucle manual y sobrecarga directa para Trainer) ---

template <FloatingScalar Scalar>
void save_checkpoint(
    const std::string &filepath, const nn::SequentialT<Scalar> &model,
    const optim::OptimizerT<Scalar> *optimizer = nullptr,
    const optim::LRSchedulerT<Scalar> *scheduler = nullptr,
    const nn::TrainerT<Scalar> *trainer = nullptr,
    const data::DataLoaderT<Scalar> *dataloader = nullptr,
    const data::StandardScalerT<Scalar> *scaler = nullptr,
    const std::vector<std::pair<std::string, std::string>> &metadata = {}) {
  const auto bytes = serialize_checkpoint<Scalar>(
      model, optimizer, scheduler, trainer, dataloader, scaler, metadata);
  write_file_bytes(filepath, bytes);
}

template <FloatingScalar Scalar>
ModelPackageT<Scalar> load_checkpoint(
    const std::string &filepath, nn::SequentialT<Scalar> &model,
    optim::OptimizerT<Scalar> *optimizer = nullptr,
    optim::LRSchedulerT<Scalar> *scheduler = nullptr,
    nn::TrainerT<Scalar> *trainer = nullptr,
    data::DataLoaderT<Scalar> *dataloader = nullptr) {
  const auto bytes = read_file_bytes(filepath);
  return deserialize_checkpoint<Scalar>(bytes, model, optimizer, scheduler,
                                        trainer, dataloader);
}

// Sobrecarga ergonómica para Trainer (extrae Sequential, Optimizer y Scheduler)
template <FloatingScalar Scalar>
void save_checkpoint(
    const std::string &filepath, const nn::TrainerT<Scalar> &trainer,
    const data::StandardScalerT<Scalar> *scaler = nullptr,
    const std::vector<std::pair<std::string, std::string>> &metadata = {}) {
  const auto *seq =
      dynamic_cast<const nn::SequentialT<Scalar> *>(&trainer.model());
  if (seq == nullptr) {
    throw std::invalid_argument(
        "myelin::io::save_checkpoint(Trainer): el modelo del Trainer debe ser "
        "un nn::SequentialT.");
  }
  save_checkpoint<Scalar>(filepath, *seq, &trainer.optimizer(),
                          trainer.scheduler(), &trainer, nullptr, scaler,
                          metadata);
}

// Restaura un Trainer completo; continúa entrenando con trainer.partial_fit(...)
template <FloatingScalar Scalar>
ModelPackageT<Scalar> load_checkpoint(const std::string &filepath,
                                      nn::TrainerT<Scalar> &trainer) {
  auto *seq = dynamic_cast<nn::SequentialT<Scalar> *>(&trainer.model());
  if (seq == nullptr) {
    throw std::invalid_argument(
        "myelin::io::load_checkpoint(Trainer): el modelo del Trainer debe ser "
        "un nn::SequentialT.");
  }
  return load_checkpoint<Scalar>(filepath, *seq, &trainer.optimizer(),
                                 trainer.scheduler(), &trainer, nullptr);
}

} // namespace myelin::io
