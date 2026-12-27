#pragma once

#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <istream>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include <myelin/data/dataset.hpp>
#include <myelin/data/preprocessing.hpp>

namespace myelin::data {

struct CsvOptions {
  char delimiter = ',';
  bool has_header = true;
  bool skip_empty_lines = true;
  bool trim_whitespace = true;
};

template <typename Scalar> struct CsvTableT {
  static_assert(is_supported_scalar_v<Scalar>,
                "myelin::data solo soporta float y double.");

  std::vector<std::string> headers;
  MatrixT<Scalar> data;

  Eigen::Index rows() const { return data.rows(); }
  Eigen::Index cols() const { return data.cols(); }
};

namespace csv_detail {

inline std::string trim_copy(const std::string &text) {
  std::size_t first = 0;
  while (first < text.size() &&
         std::isspace(static_cast<unsigned char>(text[first])) != 0) {
    ++first;
  }
  std::size_t last = text.size();
  while (last > first &&
         std::isspace(static_cast<unsigned char>(text[last - 1])) != 0) {
    --last;
  }
  return text.substr(first, last - first);
}

inline bool is_blank_line(const std::string &line) {
  for (char ch : line) {
    if (std::isspace(static_cast<unsigned char>(ch)) == 0) {
      return false;
    }
  }
  return true;
}

inline std::vector<std::string> split_csv_line(const std::string &line,
                                               char delimiter,
                                               bool trim_fields,
                                               std::size_t line_no) {
  std::vector<std::string> fields;
  std::string current;
  bool in_quotes = false;

  for (std::size_t i = 0; i < line.size(); ++i) {
    const char ch = line[i];
    if (in_quotes) {
      if (ch == '"') {
        if (i + 1 < line.size() && line[i + 1] == '"') {
          current.push_back('"');
          ++i;
        } else {
          in_quotes = false;
        }
      } else {
        current.push_back(ch);
      }
    } else {
      if (ch == '"') {
        if (!trim_copy(current).empty()) {
          throw std::invalid_argument(
              "data::parse_csv: comilla inesperada en la línea " +
              std::to_string(line_no) + ".");
        }
        current.clear();
        in_quotes = true;
      } else if (ch == delimiter) {
        fields.push_back(trim_fields ? trim_copy(current) : current);
        current.clear();
      } else {
        current.push_back(ch);
      }
    }
  }

  if (in_quotes) {
    throw std::invalid_argument(
        "data::parse_csv: comilla sin cerrar en la línea " +
        std::to_string(line_no) + ".");
  }

  fields.push_back(trim_fields ? trim_copy(current) : current);
  return fields;
}

template <typename Scalar>
Scalar parse_finite_scalar(const std::string &token, std::size_t line_no,
                           std::size_t col_no) {
  const std::string cleaned = trim_copy(token);
  if (cleaned.empty()) {
    throw std::invalid_argument("data::parse_csv: valor vacío en línea " +
                                std::to_string(line_no) + ", columna " +
                                std::to_string(col_no) + ".");
  }

  char *end_ptr = nullptr;
  errno = 0;
  const double val = std::strtod(cleaned.c_str(), &end_ptr);
  if (end_ptr == cleaned.c_str() || *end_ptr != '\0' || errno == ERANGE ||
      !std::isfinite(val)) {
    throw std::invalid_argument(
        "data::parse_csv: valor numérico inválido '" + cleaned +
        "' en línea " + std::to_string(line_no) + ", columna " +
        std::to_string(col_no) + ".");
  }

  const Scalar out = static_cast<Scalar>(val);
  if (!std::isfinite(out)) {
    throw std::invalid_argument(
        "data::parse_csv: desbordamiento al convertir '" + cleaned +
        "' en línea " + std::to_string(line_no) + ", columna " +
        std::to_string(col_no) + ".");
  }
  return out;
}

inline Eigen::Index normalize_col_index(Eigen::Index idx, Eigen::Index n_cols,
                                        const char *caller) {
  const Eigen::Index norm = (idx < 0) ? (n_cols + idx) : idx;
  if (norm < 0 || norm >= n_cols) {
    throw std::out_of_range(std::string("data::") + caller +
                            ": índice de columna fuera de rango (" +
                            std::to_string(idx) + ").");
  }
  return norm;
}

inline std::string format_csv_field(const std::string &field, char delimiter) {
  const bool needs_quotes =
      field.find(delimiter) != std::string::npos ||
      field.find('"') != std::string::npos ||
      field.find('\n') != std::string::npos ||
      field.find('\r') != std::string::npos;
  if (!needs_quotes) {
    return field;
  }
  std::string out = "\"";
  for (char ch : field) {
    if (ch == '"') {
      out += "\"\"";
    } else {
      out.push_back(ch);
    }
  }
  out.push_back('"');
  return out;
}

} // namespace csv_detail

// Parsea un CSV numérico desde cualquier std::istream
template <typename Scalar = float>
CsvTableT<Scalar> parse_csv(std::istream &is, const CsvOptions &opts = {}) {
  static_assert(is_supported_scalar_v<Scalar>,
                "myelin::data solo soporta float y double.");

  if (opts.delimiter == '\n' || opts.delimiter == '\r' ||
      opts.delimiter == '"') {
    throw std::invalid_argument("data::parse_csv: delimitador no válido.");
  }

  CsvTableT<Scalar> table;
  std::vector<Scalar> flat_values;
  std::size_t expected_cols = 0;
  std::size_t data_rows = 0;
  std::size_t line_no = 0;
  bool header_consumed = !opts.has_header;
  bool first_line = true;

  std::string line;
  while (std::getline(is, line)) {
    ++line_no;
    if (!line.empty() && line.back() == '\r') {
      line.pop_back();
    }
    if (first_line) {
      first_line = false;
      // Elimina BOM UTF-8 si está presente
      if (line.size() >= 3 && static_cast<unsigned char>(line[0]) == 0xEF &&
          static_cast<unsigned char>(line[1]) == 0xBB &&
          static_cast<unsigned char>(line[2]) == 0xBF) {
        line.erase(0, 3);
      }
    }

    if (opts.skip_empty_lines && csv_detail::is_blank_line(line)) {
      continue;
    }

    std::vector<std::string> fields = csv_detail::split_csv_line(
        line, opts.delimiter, opts.trim_whitespace, line_no);

    if (!header_consumed) {
      expected_cols = fields.size();
      table.headers = std::move(fields);
      header_consumed = true;
      continue;
    }

    if (expected_cols == 0) {
      expected_cols = fields.size();
    } else if (fields.size() != expected_cols) {
      throw std::invalid_argument(
          "data::parse_csv: número inconsistente de columnas en línea " +
          std::to_string(line_no) + " (esperadas " +
          std::to_string(expected_cols) + ", encontradas " +
          std::to_string(fields.size()) + ").");
    }

    for (std::size_t c = 0; c < fields.size(); ++c) {
      flat_values.push_back(
          csv_detail::parse_finite_scalar<Scalar>(fields[c], line_no, c + 1));
    }
    ++data_rows;
  }

  if (data_rows == 0 || expected_cols == 0) {
    throw std::invalid_argument(
        "data::parse_csv: el CSV no contiene filas de datos.");
  }

  const Eigen::Index n_rows = static_cast<Eigen::Index>(data_rows);
  const Eigen::Index n_cols = static_cast<Eigen::Index>(expected_cols);
  table.data.resize(n_rows, n_cols);
  for (Eigen::Index r = 0; r < n_rows; ++r) {
    for (Eigen::Index c = 0; c < n_cols; ++c) {
      table.data(r, c) =
          flat_values[static_cast<std::size_t>(r * n_cols + c)];
    }
  }

  return table;
}

template <typename Scalar = float>
CsvTableT<Scalar> load_csv(const std::string &filepath,
                           const CsvOptions &opts = {}) {
  std::ifstream ifs(filepath);
  if (!ifs) {
    throw std::runtime_error("data::load_csv: no se pudo abrir " + filepath);
  }
  return parse_csv<Scalar>(ifs, opts);
}

template <typename Derived>
void write_csv(const std::string &filepath,
               const Eigen::MatrixBase<Derived> &mat,
               const std::vector<std::string> &headers = {},
               char delimiter = ',', int precision = 9) {
  using Scalar = typename Derived::Scalar;
  static_assert(is_supported_scalar_v<Scalar>,
                "myelin::data solo soporta float y double.");

  if (delimiter == '\n' || delimiter == '\r' || delimiter == '"') {
    throw std::invalid_argument("data::write_csv: delimitador no válido.");
  }
  if (!headers.empty() &&
      headers.size() != static_cast<std::size_t>(mat.cols())) {
    throw std::invalid_argument(
        "data::write_csv: el número de cabeceras no coincide con mat.cols().");
  }

  std::ofstream ofs(filepath);
  if (!ofs) {
    throw std::runtime_error("data::write_csv: no se pudo abrir " + filepath);
  }

  if (!headers.empty()) {
    for (std::size_t c = 0; c < headers.size(); ++c) {
      if (c > 0) {
        ofs << delimiter;
      }
      ofs << csv_detail::format_csv_field(headers[c], delimiter);
    }
    ofs << '\n';
  }

  ofs << std::setprecision(precision);
  for (Eigen::Index r = 0; r < mat.rows(); ++r) {
    for (Eigen::Index c = 0; c < mat.cols(); ++c) {
      if (c > 0) {
        ofs << delimiter;
      }
      ofs << mat(r, c);
    }
    ofs << '\n';
  }

  ofs.flush();
  if (!ofs.good()) {
    throw std::runtime_error("data::write_csv: error al escribir " + filepath);
  }
}

// Construye un TensorDataset (X, Y) separando target_cols del resto de columnas
// Soporta índices negativos (p. ej. -1 para la última columna).
template <typename Scalar>
TensorDatasetT<Scalar>
make_dataset_from_table(const CsvTableT<Scalar> &table,
                        const std::vector<Eigen::Index> &target_cols) {
  const Eigen::Index n_rows = table.rows();
  const Eigen::Index n_cols = table.cols();
  if (n_rows == 0 || n_cols < 2) {
    throw std::invalid_argument(
        "data::make_dataset_from_table: se requieren filas > 0 y al menos 2 "
        "columnas.");
  }
  if (target_cols.empty()) {
    throw std::invalid_argument(
        "data::make_dataset_from_table: target_cols no puede estar vacío.");
  }

  std::vector<Eigen::Index> norm_targets;
  norm_targets.reserve(target_cols.size());
  std::unordered_set<Eigen::Index> target_set;
  for (Eigen::Index raw_col : target_cols) {
    const Eigen::Index col = csv_detail::normalize_col_index(
        raw_col, n_cols, "make_dataset_from_table");
    if (!target_set.insert(col).second) {
      throw std::invalid_argument(
          "data::make_dataset_from_table: columna objetivo duplicada.");
    }
    norm_targets.push_back(col);
  }

  std::vector<Eigen::Index> feat_cols;
  feat_cols.reserve(static_cast<std::size_t>(n_cols) - norm_targets.size());
  for (Eigen::Index c = 0; c < n_cols; ++c) {
    if (target_set.find(c) == target_set.end()) {
      feat_cols.push_back(c);
    }
  }
  if (feat_cols.empty()) {
    throw std::invalid_argument(
        "data::make_dataset_from_table: debe quedar al menos una columna de "
        "características.");
  }

  MatrixT<Scalar> X(n_rows, static_cast<Eigen::Index>(feat_cols.size()));
  MatrixT<Scalar> Y(n_rows, static_cast<Eigen::Index>(norm_targets.size()));

  for (std::size_t j = 0; j < feat_cols.size(); ++j) {
    X.col(static_cast<Eigen::Index>(j)) = table.data.col(feat_cols[j]);
  }
  for (std::size_t j = 0; j < norm_targets.size(); ++j) {
    Y.col(static_cast<Eigen::Index>(j)) = table.data.col(norm_targets[j]);
  }

  return TensorDatasetT<Scalar>(std::move(X), std::move(Y));
}

template <typename Scalar = float>
TensorDatasetT<Scalar>
load_csv_dataset(const std::string &filepath,
                 const std::vector<Eigen::Index> &target_cols = {-1},
                 const CsvOptions &opts = {}) {
  return make_dataset_from_table<Scalar>(load_csv<Scalar>(filepath, opts),
                                         target_cols);
}

// Construye un TensorDataset de clasificación con columna entera -> one-hot
// Si num_classes == 0, infiere max(label) + 1.
template <typename Scalar>
TensorDatasetT<Scalar>
make_classification_dataset(const CsvTableT<Scalar> &table,
                            Eigen::Index label_col = -1,
                            Eigen::Index num_classes = 0) {
  const Eigen::Index n_rows = table.rows();
  const Eigen::Index n_cols = table.cols();
  if (n_rows == 0 || n_cols < 2) {
    throw std::invalid_argument(
        "data::make_classification_dataset: se requieren filas > 0 y al menos "
        "2 columnas.");
  }
  if (num_classes < 0) {
    throw std::invalid_argument(
        "data::make_classification_dataset: num_classes debe ser >= 0.");
  }

  const Eigen::Index norm_label_col = csv_detail::normalize_col_index(
      label_col, n_cols, "make_classification_dataset");

  std::vector<Eigen::Index> labels(static_cast<std::size_t>(n_rows));
  Eigen::Index max_label = 0;
  for (Eigen::Index r = 0; r < n_rows; ++r) {
    const double raw = static_cast<double>(table.data(r, norm_label_col));
    if (!std::isfinite(raw) || raw < 0.0 || std::floor(raw) != raw) {
      throw std::invalid_argument(
          "data::make_classification_dataset: las etiquetas deben ser enteros "
          ">= 0.");
    }
    const Eigen::Index cls = static_cast<Eigen::Index>(raw);
    labels[static_cast<std::size_t>(r)] = cls;
    if (cls > max_label) {
      max_label = cls;
    }
  }

  const Eigen::Index inferred_classes =
      (num_classes == 0) ? (max_label + 1) : num_classes;
  if (inferred_classes <= max_label) {
    throw std::invalid_argument(
        "data::make_classification_dataset: num_classes es menor que la "
        "etiqueta máxima presente.");
  }

  MatrixT<Scalar> X(n_rows, n_cols - 1);
  Eigen::Index out_c = 0;
  for (Eigen::Index c = 0; c < n_cols; ++c) {
    if (c != norm_label_col) {
      X.col(out_c++) = table.data.col(c);
    }
  }

  MatrixT<Scalar> Y = one_hot_encode<Scalar>(labels, inferred_classes);
  return TensorDatasetT<Scalar>(std::move(X), std::move(Y));
}

template <typename Scalar = float>
TensorDatasetT<Scalar>
load_csv_classification(const std::string &filepath,
                        Eigen::Index label_col = -1,
                        Eigen::Index num_classes = 0,
                        const CsvOptions &opts = {}) {
  return make_classification_dataset<Scalar>(load_csv<Scalar>(filepath, opts),
                                             label_col, num_classes);
}

using CsvTablef = CsvTableT<float>;
using CsvTabled = CsvTableT<double>;
using CsvTable = CsvTablef;

} // namespace myelin::data
