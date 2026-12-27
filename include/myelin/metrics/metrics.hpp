#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include <myelin/autograd/tensor.hpp>
#include <myelin/data/preprocessing.hpp>

namespace myelin::metrics {

using ConfusionMatrix =
    Eigen::Matrix<std::size_t, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

struct ClassMetrics {
  double precision = 0.0;
  double recall = 0.0;
  double f1 = 0.0;
  std::size_t support = 0;
};

struct ClassificationReport {
  double accuracy = 0.0;
  double macro_precision = 0.0;
  double macro_recall = 0.0;
  double macro_f1 = 0.0;
  double weighted_f1 = 0.0;
  std::size_t total_samples = 0;
  std::vector<ClassMetrics> per_class;
  ConfusionMatrix confusion;

  std::string
  to_string(const std::vector<std::string> &class_names = {}) const {
    const std::size_t num_classes = per_class.size();
    std::ostringstream oss;

    oss << std::left << std::setw(14) << "Clase" << std::right << std::setw(11)
        << "Precision" << std::setw(11) << "Recall" << std::setw(11) << "F1"
        << std::setw(10) << "Support\n";
    oss << std::string(57, '-') << '\n';

    oss << std::fixed << std::setprecision(4);
    for (std::size_t c = 0; c < num_classes; ++c) {
      const std::string label =
          (c < class_names.size()) ? class_names[c] : ("Class " + std::to_string(c));
      oss << std::left << std::setw(14) << label << std::right << std::setw(11)
          << per_class[c].precision << std::setw(11) << per_class[c].recall
          << std::setw(11) << per_class[c].f1 << std::setw(10)
          << per_class[c].support << '\n';
    }

    oss << std::string(57, '-') << '\n';
    oss << std::left << std::setw(14) << "Accuracy" << std::right
        << std::setw(33) << accuracy << std::setw(10) << total_samples << '\n';
    oss << std::left << std::setw(14) << "Macro avg" << std::right
        << std::setw(11) << macro_precision << std::setw(11) << macro_recall
        << std::setw(11) << macro_f1 << std::setw(10) << total_samples << '\n';
    oss << std::left << std::setw(14) << "Weighted F1" << std::right
        << std::setw(33) << weighted_f1 << std::setw(10) << total_samples
        << '\n';

    if (confusion.rows() > 0) {
      oss << "\nMatriz de confusión (filas=real, cols=pred):\n";
      for (Eigen::Index r = 0; r < confusion.rows(); ++r) {
        oss << "  [";
        for (Eigen::Index c = 0; c < confusion.cols(); ++c) {
          oss << std::setw(6) << confusion(r, c);
        }
        oss << " ]\n";
      }
    }
    return oss.str();
  }
};

namespace metrics_detail {

template <typename DerivedA, typename DerivedB>
void validate_regression_shapes(const Eigen::MatrixBase<DerivedA> &y_true,
                                const Eigen::MatrixBase<DerivedB> &y_pred,
                                const char *caller) {
  static_assert(std::is_same_v<typename DerivedA::Scalar,
                               typename DerivedB::Scalar> &&
                    is_supported_scalar_v<typename DerivedA::Scalar>,
                "myelin::metrics solo soporta float y double coincidentes.");

  if (y_true.rows() != y_pred.rows() || y_true.cols() != y_pred.cols()) {
    throw std::invalid_argument(
        std::string("metrics::") + caller +
        ": dimensiones de y_true y y_pred incompatibles.");
  }
  if (y_true.rows() == 0 || y_true.cols() == 0) {
    throw std::invalid_argument(
        std::string("metrics::") + caller +
        ": y_true y y_pred deben contener al menos un elemento.");
  }
}

inline void validate_label_vectors(const std::vector<Eigen::Index> &y_true,
                                   const std::vector<Eigen::Index> &y_pred,
                                   const char *caller) {
  if (y_true.size() != y_pred.size()) {
    throw std::invalid_argument(
        std::string("metrics::") + caller +
        ": y_true y y_pred deben tener la misma longitud.");
  }
  if (y_true.empty()) {
    throw std::invalid_argument(
        std::string("metrics::") + caller +
        ": se requiere al menos una muestra.");
  }
}

template <typename Derived>
std::vector<Eigen::Index>
binary_labels(const Eigen::MatrixBase<Derived> &values, double threshold,
              const char *caller) {
  using Scalar = typename Derived::Scalar;
  static_assert(is_supported_scalar_v<Scalar>,
                "myelin::metrics solo soporta float y double.");

  if (!std::isfinite(threshold)) {
    throw std::invalid_argument(std::string("metrics::") + caller +
                                ": threshold debe ser finito.");
  }
  if (values.cols() != 1 || values.rows() == 0) {
    throw std::invalid_argument(
        std::string("metrics::") + caller +
        ": las entradas binarias deben tener forma (N, 1) con N > 0.");
  }

  std::vector<Eigen::Index> labels(static_cast<std::size_t>(values.rows()));
  for (Eigen::Index r = 0; r < values.rows(); ++r) {
    labels[static_cast<std::size_t>(r)] =
        (static_cast<double>(values(r, 0)) > threshold) ? 1 : 0;
  }
  return labels;
}

} // namespace metrics_detail

// --- Métricas de regresión ---

template <typename DerivedA, typename DerivedB>
double mse(const Eigen::MatrixBase<DerivedA> &y_true,
           const Eigen::MatrixBase<DerivedB> &y_pred) {
  metrics_detail::validate_regression_shapes(y_true, y_pred, "mse");
  const auto diff =
      (y_pred.template cast<double>() - y_true.template cast<double>());
  return diff.squaredNorm() / static_cast<double>(y_true.size());
}

template <typename Scalar>
double mse(const TensorT<Scalar> &y_true, const TensorT<Scalar> &y_pred) {
  if (!y_true.is_cpu() || !y_pred.is_cpu()) {
    throw std::runtime_error("metrics::mse: los tensores deben estar en CPU.");
  }
  return mse(y_true.const_view(), y_pred.const_view());
}

template <typename DerivedA, typename DerivedB>
double rmse(const Eigen::MatrixBase<DerivedA> &y_true,
            const Eigen::MatrixBase<DerivedB> &y_pred) {
  return std::sqrt(mse(y_true, y_pred));
}

template <typename Scalar>
double rmse(const TensorT<Scalar> &y_true, const TensorT<Scalar> &y_pred) {
  return std::sqrt(mse(y_true, y_pred));
}

template <typename DerivedA, typename DerivedB>
double mae(const Eigen::MatrixBase<DerivedA> &y_true,
           const Eigen::MatrixBase<DerivedB> &y_pred) {
  metrics_detail::validate_regression_shapes(y_true, y_pred, "mae");
  const auto diff =
      (y_pred.template cast<double>() - y_true.template cast<double>());
  return diff.cwiseAbs().sum() / static_cast<double>(y_true.size());
}

template <typename Scalar>
double mae(const TensorT<Scalar> &y_true, const TensorT<Scalar> &y_pred) {
  if (!y_true.is_cpu() || !y_pred.is_cpu()) {
    throw std::runtime_error("metrics::mae: los tensores deben estar en CPU.");
  }
  return mae(y_true.const_view(), y_pred.const_view());
}

// Coeficiente de determinación R^2 = 1 - SS_res / SS_tot
// Si y_true es constante (SS_tot == 0): devuelve 1.0 si SS_res == 0, si no 0.0.
template <typename DerivedA, typename DerivedB>
double r2_score(const Eigen::MatrixBase<DerivedA> &y_true,
                const Eigen::MatrixBase<DerivedB> &y_pred) {
  metrics_detail::validate_regression_shapes(y_true, y_pred, "r2_score");

  const MatrixT<double> yt = y_true.template cast<double>();
  const MatrixT<double> yp = y_pred.template cast<double>();
  const double ss_res = (yt - yp).squaredNorm();
  const double y_mean = yt.mean();
  const double ss_tot = (yt.array() - y_mean).square().sum();

  if (ss_tot == 0.0) {
    return (ss_res == 0.0) ? 1.0 : 0.0;
  }
  return 1.0 - (ss_res / ss_tot);
}

template <typename Scalar>
double r2_score(const TensorT<Scalar> &y_true, const TensorT<Scalar> &y_pred) {
  if (!y_true.is_cpu() || !y_pred.is_cpu()) {
    throw std::runtime_error(
        "metrics::r2_score: los tensores deben estar en CPU.");
  }
  return r2_score(y_true.const_view(), y_pred.const_view());
}

// --- Métricas de clasificación ---

inline ConfusionMatrix
confusion_matrix(const std::vector<Eigen::Index> &y_true,
                 const std::vector<Eigen::Index> &y_pred,
                 Eigen::Index num_classes = 0) {
  metrics_detail::validate_label_vectors(y_true, y_pred, "confusion_matrix");
  if (num_classes < 0) {
    throw std::invalid_argument(
        "metrics::confusion_matrix: num_classes debe ser >= 0.");
  }

  Eigen::Index max_label = 0;
  for (std::size_t i = 0; i < y_true.size(); ++i) {
    if (y_true[i] < 0 || y_pred[i] < 0) {
      throw std::invalid_argument(
          "metrics::confusion_matrix: las etiquetas deben ser >= 0.");
    }
    max_label = std::max(max_label, std::max(y_true[i], y_pred[i]));
  }

  const Eigen::Index k = (num_classes == 0) ? (max_label + 1) : num_classes;
  if (k <= max_label) {
    throw std::invalid_argument(
        "metrics::confusion_matrix: num_classes es menor que la etiqueta "
        "máxima presente.");
  }

  ConfusionMatrix cm = ConfusionMatrix::Zero(k, k);
  for (std::size_t i = 0; i < y_true.size(); ++i) {
    ++cm(y_true[i], y_pred[i]);
  }
  return cm;
}

inline double accuracy_score(const std::vector<Eigen::Index> &y_true,
                             const std::vector<Eigen::Index> &y_pred) {
  metrics_detail::validate_label_vectors(y_true, y_pred, "accuracy_score");
  std::size_t correct = 0;
  for (std::size_t i = 0; i < y_true.size(); ++i) {
    if (y_true[i] == y_pred[i]) {
      ++correct;
    }
  }
  return static_cast<double>(correct) / static_cast<double>(y_true.size());
}

inline ClassificationReport
classification_report(const std::vector<Eigen::Index> &y_true,
                      const std::vector<Eigen::Index> &y_pred,
                      Eigen::Index num_classes = 0) {
  ClassificationReport rep;
  rep.confusion = confusion_matrix(y_true, y_pred, num_classes);
  rep.total_samples = y_true.size();

  const Eigen::Index k = rep.confusion.rows();
  rep.per_class.resize(static_cast<std::size_t>(k));

  std::size_t total_correct = 0;
  double sum_prec = 0.0;
  double sum_rec = 0.0;
  double sum_f1 = 0.0;
  double weighted_f1_num = 0.0;

  for (Eigen::Index c = 0; c < k; ++c) {
    const std::size_t tp = rep.confusion(c, c);
    const std::size_t row_sum = rep.confusion.row(c).sum();
    const std::size_t col_sum = rep.confusion.col(c).sum();

    const double prec =
        (col_sum > 0) ? static_cast<double>(tp) / static_cast<double>(col_sum)
                      : 0.0;
    const double rec =
        (row_sum > 0) ? static_cast<double>(tp) / static_cast<double>(row_sum)
                      : 0.0;
    const double f1_val =
        (prec + rec > 0.0) ? (2.0 * prec * rec / (prec + rec)) : 0.0;

    rep.per_class[static_cast<std::size_t>(c)] =
        ClassMetrics{prec, rec, f1_val, row_sum};

    total_correct += tp;
    sum_prec += prec;
    sum_rec += rec;
    sum_f1 += f1_val;
    weighted_f1_num += f1_val * static_cast<double>(row_sum);
  }

  const double k_dbl = static_cast<double>(k);
  rep.accuracy =
      static_cast<double>(total_correct) / static_cast<double>(rep.total_samples);
  rep.macro_precision = sum_prec / k_dbl;
  rep.macro_recall = sum_rec / k_dbl;
  rep.macro_f1 = sum_f1 / k_dbl;
  rep.weighted_f1 = weighted_f1_num / static_cast<double>(rep.total_samples);

  return rep;
}

// Sobrecargas multiclase (y_true one-hot, scores = logits o probabilidades)
template <typename DerivedA, typename DerivedB>
double accuracy_score(const Eigen::MatrixBase<DerivedA> &y_true_oh,
                      const Eigen::MatrixBase<DerivedB> &scores) {
  metrics_detail::validate_regression_shapes(y_true_oh, scores,
                                             "accuracy_score");
  if (y_true_oh.cols() < 2) {
    throw std::invalid_argument(
        "metrics::accuracy_score(one-hot): se requieren >= 2 columnas; para "
        "binaria usa binary_accuracy().");
  }
  return accuracy_score(data::argmax_rows(y_true_oh),
                        data::argmax_rows(scores));
}

template <typename Scalar>
double accuracy_score(const TensorT<Scalar> &y_true_oh,
                      const TensorT<Scalar> &scores) {
  if (!y_true_oh.is_cpu() || !scores.is_cpu()) {
    throw std::runtime_error(
        "metrics::accuracy_score: los tensores deben estar en CPU.");
  }
  return accuracy_score(y_true_oh.const_view(), scores.const_view());
}

template <typename DerivedA, typename DerivedB>
ClassificationReport
classification_report(const Eigen::MatrixBase<DerivedA> &y_true_oh,
                      const Eigen::MatrixBase<DerivedB> &scores) {
  metrics_detail::validate_regression_shapes(y_true_oh, scores,
                                             "classification_report");
  if (y_true_oh.cols() < 2) {
    throw std::invalid_argument(
        "metrics::classification_report(one-hot): se requieren >= 2 columnas; "
        "para binaria usa binary_classification_report().");
  }
  return classification_report(data::argmax_rows(y_true_oh),
                               data::argmax_rows(scores), y_true_oh.cols());
}

template <typename Scalar>
ClassificationReport classification_report(const TensorT<Scalar> &y_true_oh,
                                           const TensorT<Scalar> &scores) {
  if (!y_true_oh.is_cpu() || !scores.is_cpu()) {
    throw std::runtime_error(
        "metrics::classification_report: los tensores deben estar en CPU.");
  }
  return classification_report(y_true_oh.const_view(), scores.const_view());
}

// Clasificación binaria (N, 1): usa threshold=0.5 para probabilidades o 0.0
// para logits
template <typename DerivedA, typename DerivedB>
double binary_accuracy(const Eigen::MatrixBase<DerivedA> &y_true,
                       const Eigen::MatrixBase<DerivedB> &y_pred,
                       double threshold = 0.5) {
  metrics_detail::validate_regression_shapes(y_true, y_pred, "binary_accuracy");
  const auto yt = metrics_detail::binary_labels(y_true, 0.5, "binary_accuracy");
  const auto yp =
      metrics_detail::binary_labels(y_pred, threshold, "binary_accuracy");
  return accuracy_score(yt, yp);
}

template <typename Scalar>
double binary_accuracy(const TensorT<Scalar> &y_true,
                       const TensorT<Scalar> &y_pred, double threshold = 0.5) {
  if (!y_true.is_cpu() || !y_pred.is_cpu()) {
    throw std::runtime_error(
        "metrics::binary_accuracy: los tensores deben estar en CPU.");
  }
  return binary_accuracy(y_true.const_view(), y_pred.const_view(), threshold);
}

template <typename DerivedA, typename DerivedB>
ClassificationReport
binary_classification_report(const Eigen::MatrixBase<DerivedA> &y_true,
                             const Eigen::MatrixBase<DerivedB> &y_pred,
                             double threshold = 0.5) {
  metrics_detail::validate_regression_shapes(y_true, y_pred,
                                             "binary_classification_report");
  const auto yt = metrics_detail::binary_labels(y_true, 0.5,
                                                "binary_classification_report");
  const auto yp = metrics_detail::binary_labels(y_pred, threshold,
                                                "binary_classification_report");
  return classification_report(yt, yp, 2);
}

template <typename Scalar>
ClassificationReport
binary_classification_report(const TensorT<Scalar> &y_true,
                             const TensorT<Scalar> &y_pred,
                             double threshold = 0.5) {
  if (!y_true.is_cpu() || !y_pred.is_cpu()) {
    throw std::runtime_error(
        "metrics::binary_classification_report: los tensores deben estar en "
        "CPU.");
  }
  return binary_classification_report(y_true.const_view(), y_pred.const_view(),
                                      threshold);
}

} // namespace myelin::metrics
