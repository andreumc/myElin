// Fuerza comprobación en tiempo de ejecución de malloc en Eigen incluso bajo
// Release (-O3 -DNDEBUG), interceptando eigen_assert antes de incluir Eigen.
#ifndef EIGEN_RUNTIME_NO_MALLOC
#define EIGEN_RUNTIME_NO_MALLOC
#endif

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <new>

namespace myelin_zero_alloc_detail {

struct EigenMallocForbiddenError {
  const char *expr;
};

inline thread_local std::size_t g_eigen_assert_failures = 0U;

[[noreturn]] inline void on_eigen_assert_fail(const char *expr) {
  ++g_eigen_assert_failures;
  throw EigenMallocForbiddenError{expr};
}

} // namespace myelin_zero_alloc_detail

#ifdef eigen_assert
#undef eigen_assert
#endif
#define eigen_assert(x)                                                        \
  do {                                                                         \
    if (!(x)) {                                                                \
      ::myelin_zero_alloc_detail::on_eigen_assert_fail(#x);                    \
    }                                                                          \
  } while (false)

// Detección de AddressSanitizer en GCC y Clang
#if defined(__SANITIZE_ADDRESS__)
#define MYELIN_HAS_ASAN 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
#define MYELIN_HAS_ASAN 1
#else
#define MYELIN_HAS_ASAN 0
#endif
#else
#define MYELIN_HAS_ASAN 0
#endif

#if MYELIN_HAS_ASAN
#if defined(__has_include)
#if __has_include(<sanitizer/allocator_interface.h>)
#include <sanitizer/allocator_interface.h>
#define MYELIN_HAS_ALLOCATOR_INTERFACE_HEADER 1
#endif
#endif
#ifndef MYELIN_HAS_ALLOCATOR_INTERFACE_HEADER
extern "C" int __sanitizer_install_malloc_and_free_hooks(
    void (*malloc_hook)(const volatile void *, std::size_t),
    void (*free_hook)(const volatile void *));
#endif
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <random>
#include <string>
#include <vector>

#include <myelin/myelin.hpp>

// --- Contadores e interceptores de heap ---

namespace {

thread_local bool g_track_allocs = false;
thread_local std::size_t g_heap_alloc_count = 0U;

// Barrera anti-optimización (-O3 heap elision) para los controles positivos
volatile std::uintptr_t g_escape_sink = 0U;

[[gnu::noinline]] void escape_ptr(const void *ptr) noexcept {
  g_escape_sink = reinterpret_cast<std::uintptr_t>(ptr);
}

#if MYELIN_HAS_ASAN

void asan_malloc_hook(const volatile void *, std::size_t) {
  if (g_track_allocs) {
    ++g_heap_alloc_count;
  }
}

void asan_free_hook(const volatile void *) {}

#else

void *alloc_unaligned(std::size_t n) {
  if (g_track_allocs) {
    ++g_heap_alloc_count;
  }
  const std::size_t req = (n == 0U) ? 1U : n;
  void *p = std::malloc(req);
  if (p == nullptr) {
    throw std::bad_alloc();
  }
  return p;
}

void *alloc_aligned(std::size_t n, std::align_val_t al) {
  if (g_track_allocs) {
    ++g_heap_alloc_count;
  }
  const std::size_t align = static_cast<std::size_t>(al);
  const std::size_t eff_align =
      (align < sizeof(void *)) ? sizeof(void *) : align;
  const std::size_t raw_req = (n == 0U) ? eff_align : n;
  const std::size_t rounded =
      ((raw_req + eff_align - 1U) / eff_align) * eff_align;
  void *p = std::aligned_alloc(eff_align, rounded);
  if (p == nullptr) {
    throw std::bad_alloc();
  }
  return p;
}

#endif

} // namespace

#if !MYELIN_HAS_ASAN

void *operator new(std::size_t n) { return alloc_unaligned(n); }
void *operator new[](std::size_t n) { return alloc_unaligned(n); }
void *operator new(std::size_t n, std::align_val_t al) {
  return alloc_aligned(n, al);
}
void *operator new[](std::size_t n, std::align_val_t al) {
  return alloc_aligned(n, al);
}

void operator delete(void *p) noexcept { std::free(p); }
void operator delete[](void *p) noexcept { std::free(p); }
void operator delete(void *p, std::size_t) noexcept { std::free(p); }
void operator delete[](void *p, std::size_t) noexcept { std::free(p); }
void operator delete(void *p, std::align_val_t) noexcept { std::free(p); }
void operator delete[](void *p, std::align_val_t) noexcept { std::free(p); }
void operator delete(void *p, std::size_t, std::align_val_t) noexcept {
  std::free(p);
}
void operator delete[](void *p, std::size_t, std::align_val_t) noexcept {
  std::free(p);
}

#endif

namespace {

int g_failures = 0;

void check(bool cond, const char *msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << '\n';
    ++g_failures;
  }
}

struct ZeroAllocGuard {
  explicit ZeroAllocGuard(bool forbid_eigen_malloc = true)
      : forbid_eigen_(forbid_eigen_malloc) {
    g_heap_alloc_count = 0U;
    myelin_zero_alloc_detail::g_eigen_assert_failures = 0U;
    if (forbid_eigen_) {
      Eigen::internal::set_is_malloc_allowed(false);
    }
    g_track_allocs = true;
  }

  ~ZeroAllocGuard() {
    g_track_allocs = false;
    if (forbid_eigen_) {
      Eigen::internal::set_is_malloc_allowed(true);
    }
  }

  ZeroAllocGuard(const ZeroAllocGuard &) = delete;
  ZeroAllocGuard &operator=(const ZeroAllocGuard &) = delete;

  bool forbid_eigen_;
};

// Control positivo obligatorio: demuestra que los detectores disparan de verdad
// (operator new, operator new alineado, hook ASan y EIGEN_RUNTIME_NO_MALLOC).
void test_positive_controls() {
  volatile std::size_t dyn_len = 64U;

  // 1) std::vector<float> (operator new estándar / ASan malloc hook)
  std::size_t vec_allocs = 0U;
  {
    ZeroAllocGuard guard(false);
    std::vector<float> v(dyn_len, 1.0f);
    escape_ptr(v.data());
    vec_allocs = g_heap_alloc_count;
  }
  check(vec_allocs > 0U,
        "Control positivo: std::vector<float> debe incrementar el contador de "
        "heap");

  // 2) operator new alineado (std::align_val_t{64})
  std::size_t aligned_allocs = 0U;
  {
    ZeroAllocGuard guard(false);
    void *raw = ::operator new(128U, std::align_val_t{64U});
    escape_ptr(raw);
    aligned_allocs = g_heap_alloc_count;
    ::operator delete(raw, std::align_val_t{64U});
  }
  check(aligned_allocs > 0U,
        "Control positivo: operator new(std::align_val_t{64}) debe disparar "
        "el detector");

#if MYELIN_HAS_ASAN
  // 3a) Bajo ASan: el hook nativo también intercepta malloc/posix_memalign de Eigen
  std::size_t eigen_asan_allocs = 0U;
  {
    ZeroAllocGuard guard(false);
    const auto n = static_cast<Eigen::Index>(dyn_len);
    Eigen::MatrixXf m(n, n);
    m(0, 0) = 3.14f;
    escape_ptr(m.data());
    eigen_asan_allocs = g_heap_alloc_count;
  }
  check(eigen_asan_allocs > 0U,
        "Control positivo (ASan): Eigen::MatrixXf dinámico debe ser "
        "interceptado por __sanitizer_install_malloc_and_free_hooks");
#endif

  // 3b) Tanto en Release (-O3 -DNDEBUG) como en Sanitize:
  //     EIGEN_RUNTIME_NO_MALLOC + custom eigen_assert debe atrapar Eigen::MatrixXf
  bool caught_eigen_malloc = false;
  std::size_t eigen_violations = 0U;
  {
    ZeroAllocGuard guard(true);
    try {
      const auto n = static_cast<Eigen::Index>(dyn_len);
      Eigen::MatrixXf m(n, n);
      m(0, 0) = 2.71f;
      escape_ptr(m.data());
    } catch (const myelin_zero_alloc_detail::EigenMallocForbiddenError &) {
      caught_eigen_malloc = true;
    }
    eigen_violations = myelin_zero_alloc_detail::g_eigen_assert_failures;
  }
  check(caught_eigen_malloc && eigen_violations > 0U,
        "Control positivo: Eigen::MatrixXf dinámico debe disparar "
        "EIGEN_RUNTIME_NO_MALLOC + eigen_assert incluso en Release");
}

void test_zero_alloc_fp32_and_wide_layers() {
  namespace data = myelin::data;
  namespace infer = myelin::infer;
  namespace nn = myelin::nn;

  // 1) Red compacta con todas las capas (incl. StandardScaler no plegable,
  //    BatchNorm1d no plegable, LayerNorm, LeakyReLU, ReLU, Tanh, Sigmoid, Softmax)
  nn::manual_seed(42ULL);
  nn::Sequential full_m;
  full_m.emplace<nn::ReLU>()
      .emplace<nn::Linear>(8, 24, false, nn::InitScheme::HeNormal)
      .emplace<nn::BatchNorm1d>(24, 1e-5f, 0.2f, true, true)
      .emplace<nn::LeakyReLU>(0.1f)
      .emplace<nn::Linear>(24, 16, true, nn::InitScheme::XavierUniform)
      .emplace<nn::ReLU>()
      .emplace<nn::BatchNorm1d>(16, 1e-5f, 0.2f, true, true)
      .emplace<nn::LayerNorm>(16, 1e-5f, true)
      .emplace<nn::Tanh>()
      .emplace<nn::Linear>(16, 6, true, nn::InitScheme::XavierNormal)
      .emplace<nn::Sigmoid>()
      .emplace<nn::Softmax>();

  myelin::Matrixf x_init = myelin::Matrixf::Random(8, 8);
  data::StandardScaler scaler;
  const myelin::Matrixf xs = scaler.fit_transform(x_init);
  (void)full_m(myelin::Tensorf::from_matrix(xs, false));

  auto eng_full = infer::InferenceEngine::from_sequential(full_m, &scaler);

  std::array<float, 8> in_s{};
  in_s.fill(0.25f);
  std::array<float, 6> out_s{};
  std::vector<float> batch_in(8U * 8U, 0.25f);
  std::vector<float> batch_out(8U * 6U, 0.0f);

  // Warm-up previo (por si la libm inicializa algo en la primera llamada)
  eng_full.predict(in_s, out_s);

  std::size_t allocs = 0U;
  std::size_t eigen_fail = 0U;
  bool threw = false;
  {
    ZeroAllocGuard guard(true);
    try {
      for (int i = 0; i < 500; ++i) {
        in_s[0] = static_cast<float>(i) * 0.001f;
        eng_full.predict(in_s, out_s);
      }
      for (int i = 0; i < 50; ++i) {
        eng_full.predict_batch(batch_in, batch_out, 8U);
      }
    } catch (...) {
      threw = true;
    }
    allocs = g_heap_alloc_count;
    eigen_fail = myelin_zero_alloc_detail::g_eigen_assert_failures;
  }
  escape_ptr(out_s.data());
  escape_ptr(batch_out.data());

  check(!threw && allocs == 0U && eigen_fail == 0U,
        "InferenceEngine FP32 (todas las capas) debe ejecutar con 0 allocs en "
        "heap");
  check(std::isfinite(out_s[0]) && std::isfinite(batch_out[0]),
        "Salidas FP32 deben ser finitas");

  // 2) Red ancha (128 -> 256 -> 256 -> 16) para confirmar que Eigen gemv no
  //    reserva memoria dinámica ni en capas grandes
  nn::Sequential wide_m;
  wide_m.emplace<nn::Linear>(128, 256, true, nn::InitScheme::HeNormal)
      .emplace<nn::ReLU>()
      .emplace<nn::Linear>(256, 256, true, nn::InitScheme::HeNormal)
      .emplace<nn::ReLU>()
      .emplace<nn::Linear>(256, 16, true, nn::InitScheme::XavierNormal);
  auto eng_wide = infer::InferenceEngine::from_sequential(wide_m);

  std::vector<float> wide_in(128U, 0.1f);
  std::vector<float> wide_out(16U, 0.0f);
  eng_wide.predict(wide_in, wide_out);

  allocs = 0U;
  eigen_fail = 0U;
  threw = false;
  {
    ZeroAllocGuard guard(true);
    try {
      for (int i = 0; i < 200; ++i) {
        wide_in[0] = static_cast<float>(i) * 0.01f;
        eng_wide.predict(wide_in, wide_out);
      }
    } catch (...) {
      threw = true;
    }
    allocs = g_heap_alloc_count;
    eigen_fail = myelin_zero_alloc_detail::g_eigen_assert_failures;
  }
  escape_ptr(wide_out.data());

  check(!threw && allocs == 0U && eigen_fail == 0U,
        "InferenceEngine FP32 ancho (128->256->256->16) debe ejecutar con 0 "
        "allocs en heap");
}

void test_zero_alloc_fp64_and_int8(const std::string &fixtures_dir) {
  namespace infer = myelin::infer;
  namespace io = myelin::io;

  // 1) FP64 sobre pytorch_model_f64.myelin
  {
    auto eng_d =
        infer::InferenceEngined::from_file(fixtures_dir +
                                           "/pytorch_model_f64.myelin");
    std::array<double, 4> in_d = {12.5, -0.04, 3.2, 5.0};
    std::array<double, 3> out_d = {};
    std::vector<double> batch_in(4U * 4U, 1.0);
    std::vector<double> batch_out(4U * 3U, 0.0);

    eng_d.predict(in_d, out_d);

    std::size_t allocs = 0U;
    std::size_t eigen_fail = 0U;
    bool threw = false;
    {
      ZeroAllocGuard guard(true);
      try {
        for (int i = 0; i < 300; ++i) {
          in_d[0] = 10.0 + static_cast<double>(i) * 0.01;
          eng_d.predict(in_d, out_d);
        }
        eng_d.predict_batch(batch_in, batch_out, 4U);
      } catch (...) {
        threw = true;
      }
      allocs = g_heap_alloc_count;
      eigen_fail = myelin_zero_alloc_detail::g_eigen_assert_failures;
    }
    escape_ptr(out_d.data());

    check(!threw && allocs == 0U && eigen_fail == 0U && std::isfinite(out_d[0]),
          "InferenceEngine FP64 (fixture PyTorch) debe ejecutar con 0 allocs");
  }

  // 2) INT8 sobre pytorch_model_f32.myelin cuantizado
  {
    auto pkg = io::load_model_package<float>(fixtures_dir +
                                             "/pytorch_model_f32.myelin");
    std::mt19937_64 rng(2026ULL);
    std::normal_distribution<float> n0(0.0f, 1.0f);
    myelin::Matrixf x_cal(64, 4);
    for (Eigen::Index r = 0; r < x_cal.rows(); ++r) {
      x_cal(r, 0) = 10.5f + 2.5f * n0(rng);
      x_cal(r, 1) = 0.01f + 0.04f * n0(rng);
      x_cal(r, 2) = 0.8f + 1.6f * n0(rng);
      x_cal(r, 3) = 5.0f;
    }
    auto eng_i8 =
        infer::InferenceEngine::from_quantized(infer::quantize_ptq(pkg, x_cal));

    std::array<float, 4> in_f = {12.5f, -0.04f, 3.2f, 5.0f};
    std::array<float, 3> out_f = {};
    std::vector<float> batch_in(8U * 4U, 5.0f);
    std::vector<float> batch_out(8U * 3U, 0.0f);

    eng_i8.predict(in_f, out_f);

    std::size_t allocs = 0U;
    std::size_t eigen_fail = 0U;
    bool threw = false;
    {
      ZeroAllocGuard guard(true);
      try {
        for (int i = 0; i < 500; ++i) {
          in_f[0] = 10.0f + static_cast<float>(i) * 0.01f;
          eng_i8.predict(in_f, out_f);
        }
        for (int i = 0; i < 50; ++i) {
          eng_i8.predict_batch(batch_in, batch_out, 8U);
        }
      } catch (...) {
        threw = true;
      }
      allocs = g_heap_alloc_count;
      eigen_fail = myelin_zero_alloc_detail::g_eigen_assert_failures;
    }
    escape_ptr(out_f.data());
    escape_ptr(batch_out.data());

    check(!threw && allocs == 0U && eigen_fail == 0U && std::isfinite(out_f[0]),
          "InferenceEngine INT8 (fixture PyTorch) debe ejecutar con 0 allocs");
  }
}

} // namespace

int main(int argc, char **argv) {
  // 1 hilo para ejecución determinista y aislamiento de contadores thread_local
  Eigen::setNbThreads(1);

#if MYELIN_HAS_ASAN
  const int installed =
      __sanitizer_install_malloc_and_free_hooks(asan_malloc_hook, asan_free_hook);
  check(installed == 1,
        "No se pudieron instalar los hooks de malloc/free de ASan");
#endif

  std::string fixtures_dir = std::string(MYELIN_SOURCE_DIR) + "/test/fixtures";
  if (argc > 1) {
    fixtures_dir = argv[1];
  }

  test_positive_controls();
  test_zero_alloc_fp32_and_wide_layers();
  test_zero_alloc_fp64_and_int8(fixtures_dir);

  if (g_failures > 0) {
    std::cerr << "test_zero_alloc: " << g_failures << " fallos.\n";
    return 1;
  }

  std::cout << "test_zero_alloc: OK\n";
  return 0;
}
