#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include <myelin/data/preprocessing.hpp>
#include <myelin/io/myelin_format.hpp>
#include <myelin/nn/activations.hpp>
#include <myelin/nn/containers.hpp>
#include <myelin/nn/dropout.hpp>
#include <myelin/nn/linear.hpp>
#include <myelin/nn/norm.hpp>

namespace myelin::io {

template <FloatingScalar Scalar> struct ModelPackageT {
  nn::SequentialT<Scalar> model;
  std::optional<data::StandardScalerT<Scalar>> scaler;
  std::vector<std::pair<std::string, std::string>> metadata;
};

namespace detail {

template <FloatingScalar Scalar> inline constexpr DType scalar_dtype() noexcept {
  if constexpr (std::is_same_v<Scalar, float>) {
    return DType::Float32;
  } else {
    return DType::Float64;
  }
}

template <FloatingScalar Scalar>
inline void write_scalar(ByteWriter &w, Scalar v) {
  if constexpr (std::is_same_v<Scalar, float>) {
    w.write_f32(v);
  } else {
    w.write_f64(v);
  }
}

template <FloatingScalar Scalar> inline Scalar read_scalar(ByteReader &r) {
  if constexpr (std::is_same_v<Scalar, float>) {
    return r.read_f32();
  } else {
    return r.read_f64();
  }
}

inline Eigen::Index checked_dim_to_index(std::uint64_t dim,
                                         const char *caller) {
  if (dim == 0ULL ||
      dim > static_cast<std::uint64_t>(
                std::numeric_limits<Eigen::Index>::max())) {
    throw std::runtime_error(std::string("myelin::io::deserialize_model: ") +
                             caller +
                             " tiene dimensión inválida o fuera de rango.");
  }
  return static_cast<Eigen::Index>(dim);
}

template <FloatingScalar Scalar>
TensorRecord pack_matrix_tensor(std::string name,
                                const Eigen::Ref<const MatrixT<Scalar>> &mat) {
  TensorRecord rec;
  rec.name = std::move(name);
  rec.dtype = scalar_dtype<Scalar>();
  rec.shape = {static_cast<std::uint64_t>(mat.rows()),
               static_cast<std::uint64_t>(mat.cols())};

  ByteWriter w;
  w.reserve(static_cast<std::size_t>(mat.size()) * sizeof(Scalar));
  for (Eigen::Index row = 0; row < mat.rows(); ++row) {
    for (Eigen::Index col = 0; col < mat.cols(); ++col) {
      write_scalar<Scalar>(w, mat(row, col));
    }
  }
  rec.raw_data = w.take_bytes();
  return rec;
}

template <FloatingScalar Scalar>
MatrixT<Scalar> unpack_matrix_tensor(const TensorRecord &rec,
                                     Eigen::Index expected_rows,
                                     Eigen::Index expected_cols) {
  if (rec.dtype != scalar_dtype<Scalar>()) {
    throw std::runtime_error(
        "myelin::io::deserialize_model: dtype incompatible en tensor '" +
        rec.name + "' (esperado " + dtype_name(scalar_dtype<Scalar>()) +
        ", encontrado " + dtype_name(rec.dtype) + ").");
  }
  if (rec.shape.size() != 2U ||
      rec.shape[0] != static_cast<std::uint64_t>(expected_rows) ||
      rec.shape[1] != static_cast<std::uint64_t>(expected_cols)) {
    throw std::runtime_error(
        "myelin::io::deserialize_model: shape incompatible en tensor '" +
        rec.name + "'.");
  }

  MatrixT<Scalar> mat(expected_rows, expected_cols);
  ByteReader r(rec.raw_data);
  for (Eigen::Index row = 0; row < expected_rows; ++row) {
    for (Eigen::Index col = 0; col < expected_cols; ++col) {
      mat(row, col) = read_scalar<Scalar>(r);
    }
  }
  if (!r.eof()) {
    throw std::runtime_error(
        "myelin::io::deserialize_model: bytes sobrantes al leer tensor '" +
        rec.name + "'.");
  }
  return mat;
}

template <FloatingScalar Scalar>
std::vector<std::uint8_t>
encode_scaler_section(const data::StandardScalerT<Scalar> &scaler) {
  if (!scaler.is_fitted()) {
    throw std::invalid_argument(
        "myelin::io::serialize_model: StandardScaler debe estar ajustado "
        "(fit) antes de guardarse.");
  }
  const Eigen::Index n_feat = scaler.num_features();
  ByteWriter w;
  w.write_u8(static_cast<std::uint8_t>(scalar_dtype<Scalar>()));
  w.write_u64(static_cast<std::uint64_t>(n_feat));
  w.write_f64(static_cast<double>(scaler.eps()));

  const auto &mean_v = scaler.mean();
  const auto &std_v = scaler.std_dev();
  for (Eigen::Index c = 0; c < n_feat; ++c) {
    write_scalar<Scalar>(w, mean_v(c));
  }
  for (Eigen::Index c = 0; c < n_feat; ++c) {
    write_scalar<Scalar>(w, std_v(c));
  }
  return w.take_bytes();
}

template <FloatingScalar Scalar>
data::StandardScalerT<Scalar>
decode_scaler_section(std::span<const std::uint8_t> payload) {
  ByteReader r(payload);
  const std::uint8_t raw_dtype = r.read_u8();
  if (!is_valid_dtype(raw_dtype) ||
      static_cast<DType>(raw_dtype) != scalar_dtype<Scalar>()) {
    throw std::runtime_error(
        "myelin::io::deserialize_model: dtype de StandardScaler incompatible.");
  }
  const std::uint64_t n_feat = r.read_u64();
  const double eps = r.read_f64();
  if (!std::isfinite(eps) || eps <= 0.0) {
    throw std::runtime_error(
        "myelin::io::deserialize_model: eps de StandardScaler inválido.");
  }
  const Eigen::Index cols =
      checked_dim_to_index(n_feat, "StandardScaler.num_features");

  // Comprobar tamaño antes de reservar (2 vectores: mean y std_dev)
  std::uint64_t expected_bytes = 0ULL;
  if (!checked_mul_u64(n_feat, 2ULL * sizeof(Scalar), expected_bytes) ||
      expected_bytes != static_cast<std::uint64_t>(r.remaining())) {
    throw std::runtime_error(
        "myelin::io::deserialize_model: tamaño de StandardScaler inconsistente "
        "con num_features.");
  }

  RowVectorT<Scalar> mean_v(cols);
  RowVectorT<Scalar> std_v(cols);
  for (Eigen::Index c = 0; c < cols; ++c) {
    mean_v(c) = read_scalar<Scalar>(r);
  }
  for (Eigen::Index c = 0; c < cols; ++c) {
    std_v(c) = read_scalar<Scalar>(r);
  }

  return data::StandardScalerT<Scalar>::from_stats(
      std::move(mean_v), std::move(std_v), static_cast<Scalar>(eps));
}

inline const TensorRecord &
require_tensor(const std::unordered_map<std::string, const TensorRecord *> &map,
               const std::string &name) {
  auto it = map.find(name);
  if (it == map.end()) {
    throw std::runtime_error(
        "myelin::io::deserialize_model: falta el tensor requerido '" + name +
        "'.");
  }
  return *(it->second);
}

} // namespace detail

// Serializa un SequentialT<Scalar> (y opcionalmente StandardScaler + metadatos)
// a un buffer binario en formato .myelin v1.
template <FloatingScalar Scalar>
std::vector<std::uint8_t> serialize_model(
    const nn::SequentialT<Scalar> &model,
    const data::StandardScalerT<Scalar> *scaler = nullptr,
    const std::vector<std::pair<std::string, std::string>> &metadata = {}) {
  if (model.empty()) {
    throw std::invalid_argument(
        "myelin::io::serialize_model: no se puede serializar un Sequential "
        "vacío.");
  }

  std::vector<LayerDescriptor> descriptors;
  std::vector<TensorRecord> tensors;
  descriptors.reserve(model.size());

  const auto &layers = model.layers();
  for (std::size_t idx = 0; idx < layers.size(); ++idx) {
    const auto *raw = layers[idx].get();
    const std::string prefix = "layer." + std::to_string(idx) + ".";
    LayerDescriptor ld;

    if (const auto *lin = dynamic_cast<const nn::LinearT<Scalar> *>(raw)) {
      ld.type = LayerType::Linear;
      ByteWriter hp;
      hp.write_u64(static_cast<std::uint64_t>(lin->in_features()));
      hp.write_u64(static_cast<std::uint64_t>(lin->out_features()));
      hp.write_u8(lin->has_bias() ? 1U : 0U);
      ld.hyperparams = hp.take_bytes();

      tensors.push_back(detail::pack_matrix_tensor<Scalar>(
          prefix + "weight", lin->weight().const_view()));
      if (lin->has_bias()) {
        tensors.push_back(detail::pack_matrix_tensor<Scalar>(
            prefix + "bias", lin->bias().const_view()));
      }
    } else if (dynamic_cast<const nn::ReLUT<Scalar> *>(raw) != nullptr) {
      ld.type = LayerType::ReLU;
    } else if (const auto *lrelu =
                   dynamic_cast<const nn::LeakyReLUT<Scalar> *>(raw)) {
      ld.type = LayerType::LeakyReLU;
      ByteWriter hp;
      hp.write_f64(static_cast<double>(lrelu->alpha()));
      ld.hyperparams = hp.take_bytes();
    } else if (dynamic_cast<const nn::SigmoidT<Scalar> *>(raw) != nullptr) {
      ld.type = LayerType::Sigmoid;
    } else if (dynamic_cast<const nn::TanhT<Scalar> *>(raw) != nullptr) {
      ld.type = LayerType::Tanh;
    } else if (dynamic_cast<const nn::SoftmaxT<Scalar> *>(raw) != nullptr) {
      ld.type = LayerType::Softmax;
    } else if (const auto *drop =
                   dynamic_cast<const nn::DropoutT<Scalar> *>(raw)) {
      ld.type = LayerType::Dropout;
      ByteWriter hp;
      hp.write_f64(static_cast<double>(drop->drop_prob()));
      ld.hyperparams = hp.take_bytes();
    } else if (const auto *bn =
                   dynamic_cast<const nn::BatchNorm1dT<Scalar> *>(raw)) {
      ld.type = LayerType::BatchNorm1d;
      ByteWriter hp;
      hp.write_u64(static_cast<std::uint64_t>(bn->num_features()));
      hp.write_f64(static_cast<double>(bn->eps()));
      hp.write_f64(static_cast<double>(bn->momentum()));
      hp.write_u8(bn->has_affine() ? 1U : 0U);
      hp.write_u8(bn->tracks_running_stats() ? 1U : 0U);
      ld.hyperparams = hp.take_bytes();

      if (bn->has_affine()) {
        tensors.push_back(detail::pack_matrix_tensor<Scalar>(
            prefix + "weight", bn->weight().const_view()));
        tensors.push_back(detail::pack_matrix_tensor<Scalar>(
            prefix + "bias", bn->bias().const_view()));
      }
      if (bn->tracks_running_stats()) {
        MatrixT<Scalar> r_mean = bn->running_mean();
        MatrixT<Scalar> r_var = bn->running_var();
        tensors.push_back(detail::pack_matrix_tensor<Scalar>(
            prefix + "running_mean", r_mean));
        tensors.push_back(detail::pack_matrix_tensor<Scalar>(
            prefix + "running_var", r_var));
      }
    } else if (const auto *ln =
                   dynamic_cast<const nn::LayerNormT<Scalar> *>(raw)) {
      ld.type = LayerType::LayerNorm;
      ByteWriter hp;
      hp.write_u64(static_cast<std::uint64_t>(ln->num_features()));
      hp.write_f64(static_cast<double>(ln->eps()));
      hp.write_u8(ln->has_affine() ? 1U : 0U);
      ld.hyperparams = hp.take_bytes();

      if (ln->has_affine()) {
        tensors.push_back(detail::pack_matrix_tensor<Scalar>(
            prefix + "weight", ln->weight().const_view()));
        tensors.push_back(detail::pack_matrix_tensor<Scalar>(
            prefix + "bias", ln->bias().const_view()));
      }
    } else {
      throw std::runtime_error(
          "myelin::io::serialize_model: tipo de capa no soportado en .myelin "
          "v1 ('" +
          raw->name() + "').");
    }

    descriptors.push_back(std::move(ld));
  }

  MyelinFile file;
  file.header.version_major = kFormatVersionMajor;
  file.header.version_minor = kFormatVersionMinor;
  file.header.model_kind = ModelKind::SequentialNN;
  file.header.default_dtype = detail::scalar_dtype<Scalar>();

  if (!metadata.empty()) {
    file.sections.push_back(SectionRecord{
        static_cast<std::uint32_t>(SectionTag::Metadata), kSectionFlagOptional,
        encode_metadata_section(metadata)});
  }

  if (scaler != nullptr) {
    file.sections.push_back(SectionRecord{
        static_cast<std::uint32_t>(SectionTag::StandardScaler),
        kSectionFlagNone, detail::encode_scaler_section<Scalar>(*scaler)});
  }

  file.sections.push_back(SectionRecord{
      static_cast<std::uint32_t>(SectionTag::SequentialArch), kSectionFlagNone,
      encode_sequential_arch_section(descriptors)});
  file.sections.push_back(SectionRecord{
      static_cast<std::uint32_t>(SectionTag::TensorTable), kSectionFlagNone,
      encode_tensor_table_section(tensors)});

  return encode_container(file);
}

// Deserializa un buffer .myelin v1 en ModelPackageT<Scalar>
template <FloatingScalar Scalar>
ModelPackageT<Scalar>
deserialize_model(std::span<const std::uint8_t> bytes) {
  const MyelinFile file = decode_container(bytes);

  if (file.header.model_kind != ModelKind::SequentialNN) {
    throw std::runtime_error(
        "myelin::io::deserialize_model: el archivo no es un modelo "
        "SequentialNN.");
  }
  if (file.header.default_dtype != detail::scalar_dtype<Scalar>()) {
    throw std::runtime_error(
        std::string("myelin::io::deserialize_model: dtype del archivo (") +
        dtype_name(file.header.default_dtype) +
        ") distinto del tipo solicitado (" +
        dtype_name(detail::scalar_dtype<Scalar>()) + ").");
  }

  ModelPackageT<Scalar> pkg;
  bool has_arch = false;
  bool has_tensors = false;
  std::vector<LayerDescriptor> descriptors;
  std::vector<TensorRecord> tensors;

  for (const auto &sec : file.sections) {
    const auto tag = static_cast<SectionTag>(sec.tag);
    switch (tag) {
    case SectionTag::Metadata:
      pkg.metadata = decode_metadata_section(sec.payload);
      break;
    case SectionTag::StandardScaler:
      pkg.scaler.emplace(detail::decode_scaler_section<Scalar>(sec.payload));
      break;
    case SectionTag::SequentialArch:
      if (has_arch) {
        throw std::runtime_error(
            "myelin::io::deserialize_model: sección SequentialArch duplicada.");
      }
      descriptors = decode_sequential_arch_section(sec.payload);
      has_arch = true;
      break;
    case SectionTag::TensorTable:
      if (has_tensors) {
        throw std::runtime_error(
            "myelin::io::deserialize_model: sección TensorTable duplicada.");
      }
      tensors = decode_tensor_table_section(sec.payload);
      has_tensors = true;
      break;
    default:
      if ((sec.flags & kSectionFlagOptional) == 0U) {
        throw std::runtime_error(
            "myelin::io::deserialize_model: sección obligatoria desconocida "
            "(tag=" +
            std::to_string(sec.tag) + ").");
      }
      break;
    }
  }

  if (!has_arch || !has_tensors) {
    throw std::runtime_error(
        "myelin::io::deserialize_model: faltan secciones obligatorias "
        "(SequentialArch / TensorTable).");
  }
  if (descriptors.empty()) {
    throw std::runtime_error(
        "myelin::io::deserialize_model: SequentialArch no contiene capas.");
  }

  std::unordered_map<std::string, const TensorRecord *> tensor_map;
  tensor_map.reserve(tensors.size());
  for (const auto &tr : tensors) {
    if (!tensor_map.emplace(tr.name, &tr).second) {
      throw std::runtime_error(
          "myelin::io::deserialize_model: nombre de tensor duplicado '" +
          tr.name + "'.");
    }
  }

  for (std::size_t idx = 0; idx < descriptors.size(); ++idx) {
    const auto &ld = descriptors[idx];
    const std::string prefix = "layer." + std::to_string(idx) + ".";
    ByteReader hp(ld.hyperparams);

    switch (ld.type) {
    case LayerType::Linear: {
      const std::uint64_t in_f = hp.read_u64();
      const std::uint64_t out_f = hp.read_u64();
      const std::uint8_t bias_flag = hp.read_u8();
      if (!hp.eof() || (bias_flag != 0U && bias_flag != 1U)) {
        throw std::runtime_error(
            "myelin::io::deserialize_model: hiperparámetros inválidos en "
            "Linear.");
      }
      const auto in_idx = detail::checked_dim_to_index(in_f, "Linear.in");
      const auto out_idx = detail::checked_dim_to_index(out_f, "Linear.out");
      const bool use_bias = (bias_flag == 1U);

      // Validar y desempaquetar antes de reservar buffers de capa (anti-OOM)
      MatrixT<Scalar> w_mat = detail::unpack_matrix_tensor<Scalar>(
          detail::require_tensor(tensor_map, prefix + "weight"), in_idx,
          out_idx);
      std::optional<MatrixT<Scalar>> b_mat;
      if (use_bias) {
        b_mat = detail::unpack_matrix_tensor<Scalar>(
            detail::require_tensor(tensor_map, prefix + "bias"), 1, out_idx);
      }

      auto layer = std::make_shared<nn::LinearT<Scalar>>(
          in_idx, out_idx, use_bias, nn::InitScheme::Zeros);
      layer->weight().matrix() = std::move(w_mat);
      if (use_bias) {
        layer->bias().matrix() = std::move(*b_mat);
      }
      pkg.model.add(std::move(layer));
      break;
    }

    case LayerType::ReLU:
      if (!hp.eof()) {
        throw std::runtime_error(
            "myelin::io::deserialize_model: ReLU no espera hiperparámetros.");
      }
      pkg.model.template emplace<nn::ReLUT<Scalar>>();
      break;

    case LayerType::LeakyReLU: {
      const double alpha = hp.read_f64();
      if (!hp.eof()) {
        throw std::runtime_error(
            "myelin::io::deserialize_model: hiperparámetros inválidos en "
            "LeakyReLU.");
      }
      pkg.model.template emplace<nn::LeakyReLUT<Scalar>>(
          static_cast<Scalar>(alpha));
      break;
    }

    case LayerType::Sigmoid:
      if (!hp.eof()) {
        throw std::runtime_error(
            "myelin::io::deserialize_model: Sigmoid no espera "
            "hiperparámetros.");
      }
      pkg.model.template emplace<nn::SigmoidT<Scalar>>();
      break;

    case LayerType::Tanh:
      if (!hp.eof()) {
        throw std::runtime_error(
            "myelin::io::deserialize_model: Tanh no espera hiperparámetros.");
      }
      pkg.model.template emplace<nn::TanhT<Scalar>>();
      break;

    case LayerType::Softmax:
      if (!hp.eof()) {
        throw std::runtime_error(
            "myelin::io::deserialize_model: Softmax no espera "
            "hiperparámetros.");
      }
      pkg.model.template emplace<nn::SoftmaxT<Scalar>>();
      break;

    case LayerType::Dropout: {
      const double p = hp.read_f64();
      if (!hp.eof()) {
        throw std::runtime_error(
            "myelin::io::deserialize_model: hiperparámetros inválidos en "
            "Dropout.");
      }
      pkg.model.template emplace<nn::DropoutT<Scalar>>(static_cast<Scalar>(p));
      break;
    }

    case LayerType::BatchNorm1d: {
      const std::uint64_t n_feat = hp.read_u64();
      const double eps = hp.read_f64();
      const double momentum = hp.read_f64();
      const std::uint8_t aff_flag = hp.read_u8();
      const std::uint8_t trk_flag = hp.read_u8();
      if (!hp.eof() || (aff_flag != 0U && aff_flag != 1U) ||
          (trk_flag != 0U && trk_flag != 1U)) {
        throw std::runtime_error(
            "myelin::io::deserialize_model: hiperparámetros inválidos en "
            "BatchNorm1d.");
      }
      const auto c_idx =
          detail::checked_dim_to_index(n_feat, "BatchNorm1d.num_features");
      const bool affine = (aff_flag == 1U);
      const bool track = (trk_flag == 1U);

      std::optional<MatrixT<Scalar>> w_mat;
      std::optional<MatrixT<Scalar>> b_mat;
      std::optional<MatrixT<Scalar>> r_mean;
      std::optional<MatrixT<Scalar>> r_var;
      if (affine) {
        w_mat = detail::unpack_matrix_tensor<Scalar>(
            detail::require_tensor(tensor_map, prefix + "weight"), 1, c_idx);
        b_mat = detail::unpack_matrix_tensor<Scalar>(
            detail::require_tensor(tensor_map, prefix + "bias"), 1, c_idx);
      }
      if (track) {
        r_mean = detail::unpack_matrix_tensor<Scalar>(
            detail::require_tensor(tensor_map, prefix + "running_mean"), 1,
            c_idx);
        r_var = detail::unpack_matrix_tensor<Scalar>(
            detail::require_tensor(tensor_map, prefix + "running_var"), 1,
            c_idx);
      }

      auto layer = std::make_shared<nn::BatchNorm1dT<Scalar>>(
          c_idx, static_cast<Scalar>(eps), static_cast<Scalar>(momentum),
          affine, track);
      if (affine) {
        layer->weight().matrix() = std::move(*w_mat);
        layer->bias().matrix() = std::move(*b_mat);
      }
      if (track) {
        layer->set_buffers({std::move(*r_mean), std::move(*r_var)});
      }
      pkg.model.add(std::move(layer));
      break;
    }

    case LayerType::LayerNorm: {
      const std::uint64_t n_feat = hp.read_u64();
      const double eps = hp.read_f64();
      const std::uint8_t aff_flag = hp.read_u8();
      if (!hp.eof() || (aff_flag != 0U && aff_flag != 1U)) {
        throw std::runtime_error(
            "myelin::io::deserialize_model: hiperparámetros inválidos en "
            "LayerNorm.");
      }
      const auto c_idx =
          detail::checked_dim_to_index(n_feat, "LayerNorm.num_features");
      const bool affine = (aff_flag == 1U);

      std::optional<MatrixT<Scalar>> w_mat;
      std::optional<MatrixT<Scalar>> b_mat;
      if (affine) {
        w_mat = detail::unpack_matrix_tensor<Scalar>(
            detail::require_tensor(tensor_map, prefix + "weight"), 1, c_idx);
        b_mat = detail::unpack_matrix_tensor<Scalar>(
            detail::require_tensor(tensor_map, prefix + "bias"), 1, c_idx);
      }

      auto layer = std::make_shared<nn::LayerNormT<Scalar>>(
          c_idx, static_cast<Scalar>(eps), affine);
      if (affine) {
        layer->weight().matrix() = std::move(*w_mat);
        layer->bias().matrix() = std::move(*b_mat);
      }
      pkg.model.add(std::move(layer));
      break;
    }

    default:
      throw std::runtime_error(
          "myelin::io::deserialize_model: LayerType no soportado (" +
          std::to_string(static_cast<std::uint16_t>(ld.type)) + ").");
    }
  }

  return pkg;
}

// --- Atajos directos a archivo en disco ---

template <FloatingScalar Scalar>
void save_model(
    const nn::SequentialT<Scalar> &model, const std::string &filepath,
    const data::StandardScalerT<Scalar> *scaler = nullptr,
    const std::vector<std::pair<std::string, std::string>> &metadata = {}) {
  const auto bytes = serialize_model<Scalar>(model, scaler, metadata);
  write_file_bytes(filepath, bytes);
}

template <FloatingScalar Scalar = float>
ModelPackageT<Scalar> load_model_package(const std::string &filepath) {
  const auto bytes = read_file_bytes(filepath);
  return deserialize_model<Scalar>(bytes);
}

template <FloatingScalar Scalar = float>
nn::SequentialT<Scalar> load_model(const std::string &filepath) {
  return load_model_package<Scalar>(filepath).model;
}

using ModelPackagef = ModelPackageT<float>;
using ModelPackaged = ModelPackageT<double>;
using ModelPackage = ModelPackagef;

} // namespace myelin::io
