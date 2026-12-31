#pragma once

#include <locale>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>

namespace myelin {

// Identificador explícito del formato textual de std::mt19937_64 según la STL
inline constexpr const char *prng_format_id() noexcept {
#if defined(__GLIBCXX__)
  return "mt19937_64_libstdcxx_text_v1";
#elif defined(_LIBCPP_VERSION)
  return "mt19937_64_libcxx_text_v1";
#elif defined(_MSC_VER)
  return "mt19937_64_msvc_text_v1";
#else
  return "mt19937_64_stl_text_v1";
#endif
}

inline std::string serialize_prng(const std::mt19937_64 &rng) {
  std::ostringstream oss;
  oss.imbue(std::locale::classic());
  oss << rng;
  if (!oss.good()) {
    throw std::runtime_error(
        "myelin::serialize_prng: error al serializar el estado de mt19937_64.");
  }
  return oss.str();
}

inline std::mt19937_64 deserialize_prng(const std::string &state) {
  if (state.empty()) {
    throw std::runtime_error(
        "myelin::deserialize_prng: el estado de PRNG está vacío.");
  }
  std::istringstream iss(state);
  iss.imbue(std::locale::classic());
  std::mt19937_64 rng;
  if (!(iss >> rng)) {
    throw std::runtime_error(
        "myelin::deserialize_prng: estado textual de mt19937_64 inválido.");
  }
  iss >> std::ws;
  if (!iss.eof()) {
    throw std::runtime_error(
        "myelin::deserialize_prng: datos sobrantes en el estado de "
        "mt19937_64.");
  }
  return rng;
}

} // namespace myelin
