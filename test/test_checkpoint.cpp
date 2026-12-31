#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <myelin/myelin.hpp>

using myelin::Loss;
using myelin::Matrixd;
using myelin::Matrixf;
using myelin::MatrixT;
using myelin::NoGradGuard;
using myelin::TensorT;
namespace data = myelin::data;
namespace io = myelin::io;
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

struct ScopedFileRemover {
  std::string path;
  ~ScopedFileRemover() { std::remove(path.c_str()); }
};

template <typename Scalar>
bool matrices_bitwise_equal(const MatrixT<Scalar> &a,
                            const MatrixT<Scalar> &b) {
  if (a.rows() != b.rows() || a.cols() != b.cols()) {
    return false;
  }
  if (a.size() == 0) {
    return true;
  }
  return std::memcmp(a.data(), b.data(),
                     static_cast<std::size_t>(a.size()) * sizeof(Scalar)) == 0;
}

template <typename Scalar>
bool scalars_bitwise_equal(Scalar a, Scalar b) {
  return std::memcmp(&a, &b, sizeof(Scalar)) == 0;
}

template <typename Scalar>
std::pair<data::TensorDatasetT<Scalar>, data::TensorDatasetT<Scalar>>
make_synthetic_classification(Eigen::Index n_train, Eigen::Index n_val,
                              bool noisy = false) {
  std::mt19937_64 rng(2026ULL);
  std::normal_distribution<double> n0(0.0, 1.0);

  auto build = [&](Eigen::Index n) {
    MatrixT<Scalar> x(n, 4);
    MatrixT<Scalar> y = MatrixT<Scalar>::Zero(n, 3);
    for (Eigen::Index r = 0; r < n; ++r) {
      for (Eigen::Index c = 0; c < 4; ++c) {
        x(r, c) = static_cast<Scalar>(n0(rng));
      }
      const double score =
          static_cast<double>(x(r, 0)) - 0.7 * static_cast<double>(x(r, 1)) +
          0.4 * static_cast<double>(x(r, 2));
      Eigen::Index cls = (score < -0.5) ? 0 : ((score < 0.5) ? 1 : 2);
      if (noisy && (r % 4 == 0)) {
        cls = (cls + 1) % 3;
      }
      y(r, cls) = Scalar{1};
    }
    return data::TensorDatasetT<Scalar>(std::move(x), std::move(y));
  };

  return {build(n_train), build(n_val)};
}

template <typename Scalar>
nn::SequentialT<Scalar> build_full_mlp(std::uint64_t seed) {
  nn::manual_seed(seed);
  nn::SequentialT<Scalar> m;
  m.template emplace<nn::LinearT<Scalar>>(4, 12, false,
                                          nn::InitScheme::HeNormal)
      .template emplace<nn::BatchNorm1dT<Scalar>>(12, static_cast<Scalar>(1e-5),
                                                  static_cast<Scalar>(0.15),
                                                  true, true)
      .template emplace<nn::LeakyReLUT<Scalar>>(static_cast<Scalar>(0.1))
      .template emplace<nn::DropoutT<Scalar>>(static_cast<Scalar>(0.2))
      .template emplace<nn::LinearT<Scalar>>(12, 8, true,
                                             nn::InitScheme::XavierUniform)
      .template emplace<nn::LayerNormT<Scalar>>(8, static_cast<Scalar>(1e-5),
                                                true)
      .template emplace<nn::TanhT<Scalar>>()
      .template emplace<nn::LinearT<Scalar>>(8, 3, true,
                                             nn::InitScheme::XavierNormal);
  return m;
}

// Test obligatorio: 20 épocas seguidas == 10 + guardar + reconstruir + cargar + 10
template <typename Scalar>
void test_exact_resume_20_vs_10_plus_10(const char *tag) {
  const auto [tr_ds, va_ds] = make_synthetic_classification<Scalar>(64, 32);

  // --- Referencia continua: 20 épocas seguidas ---
  auto ref_model = build_full_mlp<Scalar>(1234ULL);
  optim::AdamWT<Scalar> ref_opt(
      ref_model.parameters(), static_cast<Scalar>(0.02),
      static_cast<Scalar>(0.9), static_cast<Scalar>(0.999),
      static_cast<Scalar>(1e-8), static_cast<Scalar>(1e-3));
  optim::CosineAnnealingLRT<Scalar> ref_sched(
      ref_opt, 20, static_cast<Scalar>(0.001), 4, static_cast<Scalar>(0.1));
  nn::TrainerT<Scalar> ref_trainer(ref_model, ref_opt,
                                   Loss::SoftmaxCrossEntropy, &ref_sched);

  nn::FitConfigT<Scalar> cfg_20;
  cfg_20.epochs = 20;
  cfg_20.batch_size = 16;
  cfg_20.shuffle = true;
  cfg_20.seed = 9001ULL;
  cfg_20.clip_grad_norm = static_cast<Scalar>(5.0);
  cfg_20.patience = 0;
  cfg_20.restore_best_weights = true;

  const nn::FitHistory ref_hist = ref_trainer.fit(tr_ds, va_ds, cfg_20);
  const MatrixT<Scalar> ref_preds = ref_trainer.predict(va_ds.inputs());

  // --- Ejecución partida: 10 épocas -> checkpoint -> reconstrucción -> 10 épocas ---
  const std::string ckpt_path =
      std::string("test_ckpt_resume_") + tag + ".myelin";
  ScopedFileRemover cleanup{ckpt_path};

  {
    auto m1 = build_full_mlp<Scalar>(1234ULL);
    optim::AdamWT<Scalar> opt1(
        m1.parameters(), static_cast<Scalar>(0.02), static_cast<Scalar>(0.9),
        static_cast<Scalar>(0.999), static_cast<Scalar>(1e-8),
        static_cast<Scalar>(1e-3));
    optim::CosineAnnealingLRT<Scalar> sched1(
        opt1, 20, static_cast<Scalar>(0.001), 4, static_cast<Scalar>(0.1));
    nn::TrainerT<Scalar> tr1(m1, opt1, Loss::SoftmaxCrossEntropy, &sched1);

    nn::FitConfigT<Scalar> cfg_first10 = cfg_20;
    cfg_first10.epochs = 10;
    cfg_first10.restore_best_weights = false; // mantener pesos vivos en época 10

    (void)tr1.fit(tr_ds, va_ds, cfg_first10);
    io::save_checkpoint<Scalar>(ckpt_path, tr1, nullptr,
                                {{"stage", "epoch_10"}});
  }

  // Verificar que el checkpoint también es cargable directamente con load_model()
  {
    auto infer_only = io::load_model<Scalar>(ckpt_path);
    check(infer_only.size() == ref_model.size(),
          "Un checkpoint .myelin debe poder cargarse con load_model()");
  }

  // Reconstruir desde cero con OTRA semilla y OTRO LR inicial en el optimizador
  auto m2 = build_full_mlp<Scalar>(999999ULL);
  optim::AdamWT<Scalar> opt2(
      m2.parameters(), static_cast<Scalar>(0.777), static_cast<Scalar>(0.9),
      static_cast<Scalar>(0.999), static_cast<Scalar>(1e-8),
      static_cast<Scalar>(1e-3));
  optim::CosineAnnealingLRT<Scalar> sched2(
      opt2, 20, static_cast<Scalar>(0.001), 4, static_cast<Scalar>(0.1));
  nn::TrainerT<Scalar> tr2(m2, opt2, Loss::SoftmaxCrossEntropy, &sched2);

  const auto pkg = io::load_checkpoint<Scalar>(ckpt_path, tr2);
  check(pkg.metadata.size() == 1U && pkg.metadata[0].second == "epoch_10",
        "Metadatos del checkpoint deben preservarse");
  check(tr2.current_epoch() == 10U && opt2.step_count() == 40U &&
            sched2.last_step() == 10U,
        "Contadores restaurados en época 10 incorrectos");
  check(opt2.states()[0].t == 40U,
        "Contador t interno de AdamW debe haberse restaurado exactamente");

  nn::FitConfigT<Scalar> cfg_next10 = cfg_20;
  cfg_next10.epochs = 10;
  cfg_next10.restore_best_weights = true;

  const nn::FitHistory res_hist = tr2.partial_fit(tr_ds, va_ds, cfg_next10);
  const MatrixT<Scalar> res_preds = tr2.predict(va_ds.inputs());

  check(res_hist.size() == 20U && ref_hist.size() == 20U,
        "El historial reanudado debe sumar exactamente 20 épocas");
  check(res_hist.best_epoch == ref_hist.best_epoch &&
            scalars_bitwise_equal(res_hist.best_val_loss,
                                  ref_hist.best_val_loss),
        "best_epoch y best_val_loss tras reanudar deben ser bit-exactos");

  for (std::size_t i = 0; i < 20U; ++i) {
    const auto &a = ref_hist.epochs[i];
    const auto &b = res_hist.epochs[i];
    check(a.epoch == b.epoch &&
              scalars_bitwise_equal(a.learning_rate, b.learning_rate) &&
              scalars_bitwise_equal(a.train_loss, b.train_loss) &&
              scalars_bitwise_equal(a.val_loss, b.val_loss) &&
              scalars_bitwise_equal(a.train_metric, b.train_metric) &&
              scalars_bitwise_equal(a.val_metric, b.val_metric),
          "Cada época (1..20) debe ser bit-exacta entre 20 seguidas y 10+10");
  }

  const auto p_ref = ref_model.parameters();
  const auto p_res = m2.parameters();
  for (std::size_t i = 0; i < p_ref.size(); ++i) {
    check(matrices_bitwise_equal(p_ref[i].const_matrix(),
                                 p_res[i].const_matrix()),
          "Pesos finales tras 10+10 deben ser bit-exactos a 20 seguidas");
  }

  const auto b_ref = ref_model.buffers();
  const auto b_res = m2.buffers();
  for (std::size_t i = 0; i < b_ref.size(); ++i) {
    check(matrices_bitwise_equal(b_ref[i], b_res[i]),
          "Buffers de BatchNorm1d tras 10+10 deben ser bit-exactos");
  }

  check(matrices_bitwise_equal(ref_preds, res_preds),
        "Predicciones finales tras reanudar deben ser bit-exactas");
}

void test_all_optimizers_schedulers_and_manual_dataloader() {
  const auto [tr_ds, va_ds] = make_synthetic_classification<double>(48, 16);
  (void)va_ds;

  auto run_manual_case = [&](const char *label, auto make_opt,
                             auto make_sched) {
    auto run_steps = [&](nn::Sequentiald &m, optim::Optimizerd &opt,
                         optim::LRSchedulerd &sched, data::DataLoaderd &loader,
                         int epochs) {
      for (int ep = 0; ep < epochs; ++ep) {
        m.train();
        for (const auto &batch : loader) {
          opt.zero_grad();
          auto loss = myelin::softmax_cross_entropy_loss(batch.targets,
                                                         m(batch.inputs));
          loss.backward();
          opt.step();
        }
        sched.step();
      }
    };

    // Referencia: 8 épocas seguidas
    auto m_ref = build_full_mlp<double>(77ULL);
    auto opt_ref = make_opt(m_ref.parameters());
    auto sched_ref = make_sched(*opt_ref);
    data::DataLoaderd dl_ref(tr_ds, 16, true, false, 314ULL);
    run_steps(m_ref, *opt_ref, *sched_ref, dl_ref, 8);

    // Partido: 4 + checkpoint + 4
    auto m1 = build_full_mlp<double>(77ULL);
    auto opt1 = make_opt(m1.parameters());
    auto sched1 = make_sched(*opt1);
    data::DataLoaderd dl1(tr_ds, 16, true, false, 314ULL);
    run_steps(m1, *opt1, *sched1, dl1, 4);

    const auto blob = io::serialize_checkpoint<double>(
        m1, opt1.get(), sched1.get(), nullptr, &dl1);

    auto m2 = build_full_mlp<double>(8888ULL);
    auto opt2 = make_opt(m2.parameters());
    auto sched2 = make_sched(*opt2);
    data::DataLoaderd dl2(tr_ds, 16, true, false, 9999ULL);

    (void)io::deserialize_checkpoint<double>(blob, m2, opt2.get(), sched2.get(),
                                             nullptr, &dl2);
    run_steps(m2, *opt2, *sched2, dl2, 4);

    const auto p_ref = m_ref.parameters();
    const auto p_res = m2.parameters();
    bool exact = true;
    for (std::size_t i = 0; i < p_ref.size(); ++i) {
      if (!matrices_bitwise_equal(p_ref[i].const_matrix(),
                                  p_res[i].const_matrix())) {
        exact = false;
      }
    }
    check(exact, label);
  };

  // 1) SGD (Nesterov + weight_decay) + StepLR
  run_manual_case(
      "Reanudación exacta SGD(Nesterov) + StepLR + DataLoader",
      [](auto ps) {
        return std::make_unique<optim::SGDd>(std::move(ps), 0.05, 0.9, 1e-3,
                                             true, 0.0);
      },
      [](auto &opt) { return std::make_unique<optim::StepLRd>(opt, 3, 0.5); });

  // 2) RMSprop (centered + momentum + weight_decay) + ExponentialLR
  run_manual_case(
      "Reanudación exacta RMSprop(centered) + ExponentialLR + DataLoader",
      [](auto ps) {
        return std::make_unique<optim::RMSpropd>(std::move(ps), 0.01, 0.95,
                                                 1e-8, 1e-3, 0.4, true);
      },
      [](auto &opt) {
        return std::make_unique<optim::ExponentialLRd>(opt, 0.9);
      });

  // 3) Adam (L2 acoplado) + LinearWarmupLR
  run_manual_case(
      "Reanudación exacta Adam + LinearWarmupLR + DataLoader",
      [](auto ps) {
        return std::make_unique<optim::Adamd>(std::move(ps), 0.02, 0.9, 0.999,
                                              1e-8, 1e-3, false);
      },
      [](auto &opt) {
        return std::make_unique<optim::LinearWarmupLRd>(opt, 5, 0.2);
      });

  // 4) AdamW + ConstantLR
  run_manual_case(
      "Reanudación exacta AdamW + ConstantLR + DataLoader",
      [](auto ps) {
        return std::make_unique<optim::AdamWd>(std::move(ps), 0.02, 0.9, 0.999,
                                               1e-8, 1e-2);
      },
      [](auto &opt) {
        return std::make_unique<optim::ConstantLRd>(opt, 0.5, 5);
      });
}

void test_early_stopping_patience_across_checkpoint() {
  // Datos ruidosos + paciencia corta para disparar early stopping tras reanudar
  const auto [tr_ds, va_ds] =
      make_synthetic_classification<double>(48, 48, true);

  auto make_big_model = [](std::uint64_t seed) {
    nn::manual_seed(seed);
    nn::Sequentiald m;
    m.emplace<nn::Lineard>(4, 32, false, nn::InitScheme::HeNormal)
        .emplace<nn::BatchNorm1dd>(32)
        .emplace<nn::LeakyReLUd>(0.05)
        .emplace<nn::Lineard>(32, 3, true, nn::InitScheme::XavierNormal);
    return m;
  };

  nn::FitConfigd cfg;
  cfg.epochs = 120;
  cfg.batch_size = 16;
  cfg.shuffle = true;
  cfg.seed = 555ULL;
  cfg.patience = 6;
  cfg.min_delta = 1e-4;
  cfg.restore_best_weights = true;

  // Referencia continua
  auto m_ref = make_big_model(555ULL);
  optim::AdamWd opt_ref(m_ref.parameters(), 0.05, 0.9, 0.999, 1e-8, 0.0);
  nn::Trainerd tr_ref(m_ref, opt_ref, Loss::SoftmaxCrossEntropy);
  const nn::FitHistory h_ref = tr_ref.fit(tr_ds, va_ds, cfg);
  check(h_ref.stopped_early && h_ref.size() > 4U,
        "La referencia debe disparar early stopping en > 4 épocas");

  // Guardar checkpoint a mitad del camino
  const std::size_t split_epoch = h_ref.size() / 2U;
  std::vector<std::uint8_t> saved_ckpt;
  {
    auto m1 = make_big_model(555ULL);
    optim::AdamWd opt1(m1.parameters(), 0.05, 0.9, 0.999, 1e-8, 0.0);
    nn::Trainerd tr1(m1, opt1, Loss::SoftmaxCrossEntropy);

    nn::FitConfigd cfg_first = cfg;
    cfg_first.epochs = split_epoch;
    cfg_first.restore_best_weights = false;
    (void)tr1.fit(tr_ds, va_ds, cfg_first);
    saved_ckpt = io::serialize_checkpoint<double>(m1, &opt1, nullptr, &tr1);
  }

  // Reanudar y verificar que para en la misma época y restaura los mismos pesos/buffers
  auto m2 = make_big_model(1ULL);
  optim::AdamWd opt2(m2.parameters(), 0.05, 0.9, 0.999, 1e-8, 0.0);
  nn::Trainerd tr2(m2, opt2, Loss::SoftmaxCrossEntropy);

  (void)io::deserialize_checkpoint<double>(saved_ckpt, m2, &opt2, nullptr, &tr2);
  nn::FitConfigd cfg_rest = cfg;
  cfg_rest.epochs = 120 - split_epoch;
  const nn::FitHistory h_res = tr2.partial_fit(tr_ds, va_ds, cfg_rest);

  check(h_res.stopped_early && h_res.size() == h_ref.size() &&
            h_res.best_epoch == h_ref.best_epoch &&
            scalars_bitwise_equal(h_res.best_val_loss, h_ref.best_val_loss),
        "EarlyStopping tras reanudar debe parar en la misma época con igual "
        "best_val_loss");

  const auto b_ref = m_ref.buffers();
  const auto b_res = m2.buffers();
  for (std::size_t i = 0; i < b_ref.size(); ++i) {
    check(matrices_bitwise_equal(b_ref[i], b_res[i]),
          "best_buffers de BatchNorm1d deben restaurarse igual tras early stop");
  }
}

void test_validations_and_prng_id_mismatch() {
  nn::manual_seed(42ULL);
  nn::Sequentiald model;
  model.emplace<nn::Lineard>(3, 2).emplace<nn::ReLUd>();
  optim::AdamWd opt(model.parameters(), 0.01);
  optim::CosineAnnealingLRd sched(opt, 10, 0.001);
  nn::Trainerd trainer(model, opt, Loss::MSE, &sched);

  const auto ckpt_bytes = io::serialize_checkpoint<double>(
      model, &opt, &sched, &trainer);

  // 1) Archivo .myelin sin sección CheckpointState -> debe fallar
  {
    const auto plain_model = io::serialize_model<double>(model);
    check_throws<std::runtime_error>(
        [&]() {
          (void)io::deserialize_checkpoint<double>(plain_model, model, &opt,
                                                   &sched, &trainer);
        },
        "Cargar checkpoint sobre .myelin sin CheckpointState debe fallar");
  }

  // 2) prng_id de otra STL (con CRC32 recalculado válido) -> debe fallar limpiamente
  {
    io::MyelinFile container = io::decode_container(ckpt_bytes);
    for (auto &sec : container.sections) {
      if (sec.tag == static_cast<std::uint32_t>(io::SectionTag::CheckpointState)) {
        // Sustituye el prefijo del prng_id (bytes tras u16 ver + u8 dtype + u16 len)
        sec.payload[5] = 'X';
      }
    }
    const auto patched = io::encode_container(container);
    check_throws<std::runtime_error>(
        [&]() {
          (void)io::deserialize_checkpoint<double>(patched, model, &opt, &sched,
                                                   &trainer);
        },
        "prng_id incompatible debe lanzar runtime_error limpio");
  }

  // 3) Optimizador destino distinto (SGD en vez de AdamW) -> debe fallar
  {
    optim::SGDd wrong_opt(model.parameters(), 0.01);
    check_throws<std::runtime_error>(
        [&]() {
          (void)io::deserialize_checkpoint<double>(ckpt_bytes, model,
                                                   &wrong_opt, &sched, &trainer);
        },
        "Optimizador destino distinto al del checkpoint debe fallar");
  }

  // 4) Scheduler destino distinto (StepLR en vez de CosineAnnealingLR) -> debe fallar
  {
    optim::StepLRd wrong_sched(opt, 5, 0.5);
    check_throws<std::runtime_error>(
        [&]() {
          (void)io::deserialize_checkpoint<double>(ckpt_bytes, model, &opt,
                                                   &wrong_sched, &trainer);
        },
        "Scheduler destino distinto al del checkpoint debe fallar");
  }

  // 5) Arquitectura distinta -> debe fallar
  {
    nn::Sequentiald other;
    other.emplace<nn::Lineard>(3, 4).emplace<nn::ReLUd>();
    optim::AdamWd other_opt(other.parameters(), 0.01);
    optim::CosineAnnealingLRd other_sched(other_opt, 10, 0.001);
    nn::Trainerd other_tr(other, other_opt, Loss::MSE, &other_sched);
    check_throws<std::runtime_error>(
        [&]() {
          (void)io::deserialize_checkpoint<double>(ckpt_bytes, other,
                                                   &other_opt, &other_sched,
                                                   &other_tr);
        },
        "Arquitectura distinta al cargar checkpoint debe fallar");
  }

  // 6) Bit flip -> detectado por CRC32
  {
    auto corrupt = ckpt_bytes;
    corrupt[corrupt.size() - 10U] ^= 0xFFU;
    check_throws<std::runtime_error>(
        [&]() {
          (void)io::deserialize_checkpoint<double>(corrupt, model, &opt, &sched,
                                                   &trainer);
        },
        "Checkpoint corrupto debe fallar por CRC32");
  }
}

} // namespace

int main() {
  test_exact_resume_20_vs_10_plus_10<float>("f32");
  test_exact_resume_20_vs_10_plus_10<double>("f64");
  test_all_optimizers_schedulers_and_manual_dataloader();
  test_early_stopping_patience_across_checkpoint();
  test_validations_and_prng_id_mismatch();

  if (g_failures > 0) {
    std::cerr << "test_checkpoint: " << g_failures << " fallos.\n";
    return 1;
  }

  std::cout << "test_checkpoint: OK\n";
  return 0;
}
