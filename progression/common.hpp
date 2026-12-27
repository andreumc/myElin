#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include <myelin/myelin.hpp>

namespace myelin_prog {

constexpr std::size_t kDefaultEpochs = 300;
constexpr Eigen::Index kInputDim = 2;
constexpr Eigen::Index kHiddenDim = 64;
constexpr Eigen::Index kNumClasses = 3;
constexpr std::uint64_t kDatasetSeed = 2026ULL;
constexpr std::uint64_t kModelSeed = 1234ULL;

template <typename Scalar> struct SpiralDatasetT {
  myelin::MatrixT<Scalar> x_train;
  myelin::MatrixT<Scalar> y_train;
  myelin::MatrixT<Scalar> x_val;
  myelin::MatrixT<Scalar> y_val;
};

template <typename Scalar>
SpiralDatasetT<Scalar>
make_spiral_dataset(Eigen::Index train_per_class = 120,
                    Eigen::Index val_per_class = 100,
                    double noise_std = 0.16,
                    std::uint64_t seed = kDatasetSeed) {
  constexpr double kTwoPi = 6.28318530717958647692;

  std::mt19937_64 rng(seed);
  std::normal_distribution<double> noise(0.0, noise_std);

  auto build_split = [&](Eigen::Index per_class) {
    const Eigen::Index n = per_class * kNumClasses;
    myelin::MatrixT<Scalar> x(n, kInputDim);
    myelin::MatrixT<Scalar> y = myelin::MatrixT<Scalar>::Zero(n, kNumClasses);

    std::vector<Eigen::Index> perm(static_cast<std::size_t>(n));
    std::iota(perm.begin(), perm.end(), Eigen::Index{0});
    std::shuffle(perm.begin(), perm.end(), rng);

    Eigen::Index raw_idx = 0;
    for (Eigen::Index c = 0; c < kNumClasses; ++c) {
      const double phase =
          kTwoPi * static_cast<double>(c) / static_cast<double>(kNumClasses);
      for (Eigen::Index i = 0; i < per_class; ++i) {
        const double r =
            (static_cast<double>(i) + 0.5) / static_cast<double>(per_class);
        const double theta = 4.5 * r + phase;
        const Eigen::Index row = perm[static_cast<std::size_t>(raw_idx++)];

        x(row, 0) = static_cast<Scalar>(r * std::sin(theta) + noise(rng));
        x(row, 1) = static_cast<Scalar>(r * std::cos(theta) + noise(rng));
        y(row, c) = Scalar{1};
      }
    }
    return std::make_pair(std::move(x), std::move(y));
  };

  auto [x_tr, y_tr] = build_split(train_per_class);
  auto [x_va, y_va] = build_split(val_per_class);
  return SpiralDatasetT<Scalar>{std::move(x_tr), std::move(y_tr),
                                std::move(x_va), std::move(y_va)};
}

template <typename Scalar>
myelin::MatrixT<Scalar> init_xavier_normal(Eigen::Index rows, Eigen::Index cols,
                                           std::mt19937_64 &rng) {
  const double stddev =
      std::sqrt(2.0 / static_cast<double>(rows + cols));
  std::normal_distribution<double> dist(0.0, stddev);
  myelin::MatrixT<Scalar> mat(rows, cols);
  for (Eigen::Index r = 0; r < rows; ++r) {
    for (Eigen::Index c = 0; c < cols; ++c) {
      mat(r, c) = static_cast<Scalar>(dist(rng));
    }
  }
  return mat;
}

template <typename Scalar>
myelin::MatrixT<Scalar> init_he_normal(Eigen::Index rows, Eigen::Index cols,
                                       std::mt19937_64 &rng) {
  const double stddev = std::sqrt(2.0 / static_cast<double>(rows));
  std::normal_distribution<double> dist(0.0, stddev);
  myelin::MatrixT<Scalar> mat(rows, cols);
  for (Eigen::Index r = 0; r < rows; ++r) {
    for (Eigen::Index c = 0; c < cols; ++c) {
      mat(r, c) = static_cast<Scalar>(dist(rng));
    }
  }
  return mat;
}

template <typename Scalar>
double classification_accuracy(const myelin::MatrixT<Scalar> &scores,
                               const myelin::MatrixT<Scalar> &y_one_hot) {
  const Eigen::Index n = scores.rows();
  if (n == 0) {
    return 0.0;
  }
  Eigen::Index correct = 0;
  for (Eigen::Index i = 0; i < n; ++i) {
    Eigen::Index pred_cls = 0;
    Eigen::Index true_cls = 0;
    scores.row(i).maxCoeff(&pred_cls);
    y_one_hot.row(i).maxCoeff(&true_cls);
    if (pred_cls == true_cls) {
      ++correct;
    }
  }
  return 100.0 * static_cast<double>(correct) / static_cast<double>(n);
}

template <typename Scalar>
double classification_accuracy(const myelin::TensorT<Scalar> &scores,
                               const myelin::TensorT<Scalar> &y_one_hot) {
  const auto pv = scores.const_view();
  const auto tv = y_one_hot.const_view();
  const Eigen::Index n = pv.rows();
  if (n == 0) {
    return 0.0;
  }
  Eigen::Index correct = 0;
  for (Eigen::Index i = 0; i < n; ++i) {
    Eigen::Index pred_cls = 0;
    Eigen::Index true_cls = 0;
    pv.row(i).maxCoeff(&pred_cls);
    tv.row(i).maxCoeff(&true_cls);
    if (pred_cls == true_cls) {
      ++correct;
    }
  }
  return 100.0 * static_cast<double>(correct) / static_cast<double>(n);
}

struct MetricsRow {
  std::string label;
  double train_loss = 0.0;
  double val_loss = 0.0;
  double train_acc = 0.0;
  double val_acc = 0.0;
  double elapsed_ms = 0.0;
};

inline void print_banner(const std::string &milestone,
                         const std::string &commits,
                         const std::string &unlocked,
                         const std::string &missing) {
  std::cout << "\n============================================================"
               "==================\n";
  std::cout << "  " << milestone << "\n";
  std::cout << "  Commits:      " << commits << "\n";
  std::cout << "  Desbloqueado: " << unlocked << "\n";
  std::cout << "  Aún falta:    " << missing << "\n";
  std::cout << "============================================================"
               "==================\n";
}

inline void print_table(const std::vector<MetricsRow> &rows) {
  std::cout << '\n'
            << std::left << std::setw(36) << "Configuración" << std::right
            << std::setw(10) << "Tr Loss" << std::setw(10) << "Val Loss"
            << std::setw(10) << "Tr Acc" << std::setw(10) << "Val Acc"
            << std::setw(9) << "Gap" << std::setw(11) << "Tiempo\n";
  std::cout << std::string(96, '-') << '\n';

  for (const auto &r : rows) {
    const double gap = r.train_acc - r.val_acc;
    std::cout << std::left << std::setw(36) << r.label << std::right
              << std::fixed << std::setprecision(4) << std::setw(10)
              << r.train_loss << std::setw(10) << r.val_loss
              << std::setprecision(1) << std::setw(9) << r.train_acc << "%"
              << std::setw(9) << r.val_acc << "%" << std::showpos
              << std::setw(8) << gap << "%" << std::noshowpos
              << std::setprecision(1) << std::setw(8) << r.elapsed_ms
              << " ms\n";
  }
  std::cout << '\n';
}

inline bool parse_verbose_flag(int argc, char **argv, const char *desc) {
  bool verbose = false;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "-v" || arg == "--verbose") {
      verbose = true;
    } else if (arg == "-h" || arg == "--help") {
      std::cout << "Uso: " << argv[0] << " [--verbose]\n  " << desc << '\n';
      std::exit(0);
    }
  }
  return verbose;
}

} // namespace myelin_prog
