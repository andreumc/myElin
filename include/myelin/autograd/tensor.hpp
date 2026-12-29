#pragma once

#include <cstddef>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include <myelin/core/types.hpp>

namespace myelin {

template <FloatingScalar Scalar> class TensorT {
public:
  using ScalarType = Scalar;
  using MatrixType = MatrixT<Scalar>;
  using MapType = Eigen::Map<MatrixType>;
  using ConstMapType = Eigen::Map<const MatrixType>;
  using BackwardFn = std::function<void(const MatrixType &)>;

  struct Impl {
    Eigen::Index rows = 0;
    Eigen::Index cols = 0;
    MatrixType data;
    Scalar *external_ptr = nullptr; // != nullptr => vista externa sin copia
    MatrixType grad;
    bool has_grad = false;
    bool requires_grad = false;

    // Metadatos del grafo computacional dinámico
    std::string op_name;
    std::vector<std::shared_ptr<Impl>> parents;
    BackwardFn backward_fn;
  };

  TensorT() : impl_(std::make_shared<Impl>()) {}

  static TensorT zeros(Eigen::Index num_rows, Eigen::Index num_cols,
                       bool req_grad = false) {
    validate_shape(num_rows, num_cols, "Tensor::zeros");
    return from_matrix(MatrixType::Zero(num_rows, num_cols), req_grad);
  }

  static TensorT ones(Eigen::Index num_rows, Eigen::Index num_cols,
                      bool req_grad = false) {
    validate_shape(num_rows, num_cols, "Tensor::ones");
    return from_matrix(MatrixType::Ones(num_rows, num_cols), req_grad);
  }

  static TensorT full(Eigen::Index num_rows, Eigen::Index num_cols,
                      Scalar fill_value, bool req_grad = false) {
    validate_shape(num_rows, num_cols, "Tensor::full");
    return from_matrix(MatrixType::Constant(num_rows, num_cols, fill_value),
                       req_grad);
  }

  static TensorT from_matrix(MatrixType mat, bool req_grad = false) {
    auto state = std::make_shared<Impl>();
    state->rows = mat.rows();
    state->cols = mat.cols();
    state->data = std::move(mat);
    state->requires_grad = req_grad;
    return TensorT(std::move(state));
  }

  static TensorT from_ref(const Eigen::Ref<const MatrixType> &mat,
                          bool req_grad = false) {
    MatrixType copy = mat;
    return from_matrix(std::move(copy), req_grad);
  }

  // Vista RowMajor sin copia sobre memoria gestionada por el llamador.
  // El llamador debe garantizar que el buffer viva mientras exista el tensor.
  static TensorT from_external(Scalar *ptr, Eigen::Index num_rows,
                               Eigen::Index num_cols, bool req_grad = false) {
    validate_shape(num_rows, num_cols, "Tensor::from_external");
    if (num_rows > 0 && num_cols > 0 && ptr == nullptr) {
      throw std::invalid_argument(
          "Tensor::from_external: puntero nulo con dimensiones > 0.");
    }
    auto state = std::make_shared<Impl>();
    state->rows = num_rows;
    state->cols = num_cols;
    state->external_ptr = ptr;
    state->requires_grad = req_grad;
    return TensorT(std::move(state));
  }

  // Metadatos y forma
  Eigen::Index rows() const { return impl_->rows; }
  Eigen::Index cols() const { return impl_->cols; }
  Eigen::Index size() const { return impl_->rows * impl_->cols; }
  bool empty() const { return impl_->rows == 0 || impl_->cols == 0; }
  bool same_shape(const TensorT &other) const {
    return impl_->rows == other.impl_->rows && impl_->cols == other.impl_->cols;
  }

  bool is_view() const { return impl_->external_ptr != nullptr; }
  bool same_storage(const TensorT &other) const { return impl_ == other.impl_; }

  // Metadatos de autograd
  bool is_leaf() const { return impl_->parents.empty(); }
  const std::string &op_name() const { return impl_->op_name; }
  std::size_t num_parents() const { return impl_->parents.size(); }

  // Acceso a datos
  Scalar *data_ptr() {
    return (impl_->external_ptr != nullptr) ? impl_->external_ptr
                                            : impl_->data.data();
  }

  const Scalar *data_ptr() const {
    return (impl_->external_ptr != nullptr) ? impl_->external_ptr
                                            : impl_->data.data();
  }

  MapType view() { return MapType(data_ptr(), impl_->rows, impl_->cols); }

  ConstMapType const_view() const {
    return ConstMapType(data_ptr(), impl_->rows, impl_->cols);
  }

  MatrixType &matrix() {
    if (impl_->external_ptr != nullptr) {
      throw std::logic_error(
          "Tensor::matrix: el tensor es una vista externa; usa view() o "
          "clone().");
    }
    return impl_->data;
  }

  const MatrixType &const_matrix() const {
    if (impl_->external_ptr != nullptr) {
      throw std::logic_error(
          "Tensor::const_matrix: el tensor es una vista externa; usa "
          "const_view() o clone().");
    }
    return impl_->data;
  }

  Scalar &operator()(Eigen::Index r, Eigen::Index c) {
    check_bounds(r, c);
    return view()(r, c);
  }

  Scalar operator()(Eigen::Index r, Eigen::Index c) const {
    check_bounds(r, c);
    return const_view()(r, c);
  }

  Scalar item() const {
    if (impl_->rows != 1 || impl_->cols != 1) {
      throw std::logic_error("Tensor::item: solo es válido para tensores 1x1.");
    }
    return const_view()(0, 0);
  }

  // Gestión de gradientes
  bool requires_grad() const { return impl_->requires_grad; }
  void set_requires_grad(bool req_grad) { impl_->requires_grad = req_grad; }
  bool has_grad() const { return impl_->has_grad; }

  void ensure_grad() {
    if (!impl_->has_grad) {
      impl_->grad = MatrixType::Zero(impl_->rows, impl_->cols);
      impl_->has_grad = true;
    }
  }

  MatrixType &grad() {
    ensure_grad();
    return impl_->grad;
  }

  const MatrixType &const_grad() const {
    if (!impl_->has_grad) {
      throw std::logic_error(
          "Tensor::const_grad: el tensor todavía no tiene gradiente.");
    }
    return impl_->grad;
  }

  void zero_grad() {
    if (impl_->has_grad) {
      impl_->grad.setZero();
    }
  }

  void accumulate_grad(const Eigen::Ref<const MatrixType> &g) {
    if (g.rows() != impl_->rows || g.cols() != impl_->cols) {
      throw std::invalid_argument(
          "Tensor::accumulate_grad: dimensiones incompatibles.");
    }
    if (!impl_->has_grad) {
      impl_->grad = g;
      impl_->has_grad = true;
    } else {
      impl_->grad += g;
    }
  }

  // Registro de nodo en el grafo y retropropagación en orden topológico inverso
  void set_autograd(std::string op, std::vector<std::shared_ptr<Impl>> parents,
                    BackwardFn backward_fn) {
    impl_->requires_grad = true;
    impl_->op_name = std::move(op);
    impl_->parents = std::move(parents);
    impl_->backward_fn = std::move(backward_fn);
  }

  void backward(const Eigen::Ref<const MatrixType> &grad_output) {
    if (!impl_->requires_grad) {
      throw std::logic_error(
          "Tensor::backward: el tensor no requiere gradiente.");
    }
    if (grad_output.rows() != impl_->rows ||
        grad_output.cols() != impl_->cols) {
      throw std::invalid_argument(
          "Tensor::backward: dimensiones de grad_output incompatibles.");
    }

    std::vector<Impl *> topo;
    std::unordered_set<const Impl *> visited;
    auto build_topo = [&](auto &self, Impl *node) -> void {
      if (node == nullptr || !visited.insert(node).second) {
        return;
      }
      for (const auto &parent : node->parents) {
        self(self, parent.get());
      }
      topo.push_back(node);
    };
    build_topo(build_topo, impl_.get());

    // Reinicia gradientes de nodos intermedios (no hoja) para que llamadas
    // repetidas o sobre subgrafos compartidos no dupliquen su contribución.
    for (Impl *node : topo) {
      if (!node->parents.empty() && node->has_grad) {
        node->grad.setZero();
        node->has_grad = false;
      }
    }

    accumulate_grad(grad_output);

    for (auto it = topo.rbegin(); it != topo.rend(); ++it) {
      Impl *node = *it;
      if (node->requires_grad && node->backward_fn && node->has_grad) {
        node->backward_fn(node->grad);
      }
    }
  }

  void backward() {
    if (impl_->rows != 1 || impl_->cols != 1) {
      throw std::logic_error(
          "Tensor::backward: sin grad_output solo se permite en tensores "
          "escalares (1x1).");
    }
    const MatrixType ones = MatrixType::Ones(1, 1);
    backward(ones);
  }

  // Copia profunda y desconexión del grafo
  TensorT clone(bool keep_requires_grad = false) const {
    MatrixType copy(impl_->rows, impl_->cols);
    if (!empty()) {
      copy = const_view();
    }
    return from_matrix(std::move(copy),
                       keep_requires_grad ? impl_->requires_grad : false);
  }

  TensorT detach() const { return clone(false); }

  // Acceso interno para el motor de autograd
  const std::shared_ptr<Impl> &impl() const { return impl_; }

private:
  explicit TensorT(std::shared_ptr<Impl> state) : impl_(std::move(state)) {}

  static void validate_shape(Eigen::Index num_rows, Eigen::Index num_cols,
                             const char *caller) {
    if (num_rows < 0 || num_cols < 0) {
      throw std::invalid_argument(std::string(caller) +
                                  ": las dimensiones deben ser >= 0.");
    }
  }

  void check_bounds(Eigen::Index r, Eigen::Index c) const {
    if (r < 0 || r >= impl_->rows || c < 0 || c >= impl_->cols) {
      throw std::out_of_range("Tensor: índice fuera de rango.");
    }
  }

  std::shared_ptr<Impl> impl_;
};

using Tensorf = TensorT<float>;
using Tensord = TensorT<double>;
using Tensor = Tensorf;

} // namespace myelin
