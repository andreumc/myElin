cmake_minimum_required(VERSION 3.20)
project(myelin VERSION 2.1.0 LANGUAGES CXX)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

if(CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
  set(MYELIN_IS_TOP_LEVEL ON)
else()
  set(MYELIN_IS_TOP_LEVEL OFF)
endif()

option(MYELIN_OPENMP "Habilitar paralelismo con OpenMP en binarios propios" ON)
option(MYELIN_BUILD_APP "Compilar ejecutable demo myelin" ${MYELIN_IS_TOP_LEVEL})
option(MYELIN_BUILD_TESTS "Compilar tests unitarios con CTest" ${MYELIN_IS_TOP_LEVEL})
option(MYELIN_BUILD_EXAMPLES "Compilar ejemplos" ${MYELIN_IS_TOP_LEVEL})
option(MYELIN_BUILD_PROGRESSION "Compilar hitos de progreso histórico" ${MYELIN_IS_TOP_LEVEL})
option(MYELIN_BUILD_BENCHMARKS "Compilar benchmarks" OFF)
option(MYELIN_INSTALL "Generar reglas de instalación CMake (myelinConfig.cmake)" ${MYELIN_IS_TOP_LEVEL})

if(MYELIN_IS_TOP_LEVEL)
  set(CMAKE_CXX_STANDARD 20)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  set(CMAKE_CXX_EXTENSIONS OFF)
  set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

  # Perfiles (Debug, Sanitize, Release, Bench)
  set(CMAKE_CXX_FLAGS_DEBUG "-O0 -g3 -fno-omit-frame-pointer")
  set(CMAKE_CXX_FLAGS_SANITIZE "-O1 -g3 -fno-omit-frame-pointer -fno-optimize-sibling-calls -fsanitize=address,undefined")
  set(CMAKE_EXE_LINKER_FLAGS_SANITIZE "-fsanitize=address,undefined")
  set(CMAKE_CXX_FLAGS_RELEASE "-O3 -march=native -fno-math-errno -DNDEBUG")
  set(CMAKE_CXX_FLAGS_BENCH "-O3 -march=native -fno-math-errno -DNDEBUG")
endif()

find_package(Eigen3 3.4 REQUIRED NO_MODULE)

# --- Targets exportados (100% header-only C++20, sin forzar OpenMP al consumidor) ---

# Capa core (tipos y utilidades)
add_library(myelin_core INTERFACE)
add_library(myelin::core ALIAS myelin_core)
set_target_properties(myelin_core PROPERTIES EXPORT_NAME core)
target_compile_features(myelin_core INTERFACE cxx_std_20)
target_include_directories(myelin_core INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
target_link_libraries(myelin_core INTERFACE Eigen3::Eigen)

# Capa autograd (tensor y grafo dinámico)
add_library(myelin_autograd INTERFACE)
add_library(myelin::autograd ALIAS myelin_autograd)
set_target_properties(myelin_autograd PROPERTIES EXPORT_NAME autograd)
target_link_libraries(myelin_autograd INTERFACE myelin::core)

# Capa optim (optimizadores y schedulers)
add_library(myelin_optim INTERFACE)
add_library(myelin::optim ALIAS myelin_optim)
set_target_properties(myelin_optim PROPERTIES EXPORT_NAME optim)
target_link_libraries(myelin_optim INTERFACE myelin::autograd)

# Capa data (datasets, DataLoader, scalers y CSV)
add_library(myelin_data INTERFACE)
add_library(myelin::data ALIAS myelin_data)
set_target_properties(myelin_data PROPERTIES EXPORT_NAME data)
target_link_libraries(myelin_data INTERFACE myelin::autograd)

# Capa metrics (métricas de evaluación)
add_library(myelin_metrics INTERFACE)
add_library(myelin::metrics ALIAS myelin_metrics)
set_target_properties(myelin_metrics PROPERTIES EXPORT_NAME metrics)
target_link_libraries(myelin_metrics INTERFACE myelin::data)

# Capa nn (módulos diferenciables y Trainer)
add_library(myelin_nn INTERFACE)
add_library(myelin::nn ALIAS myelin_nn)
set_target_properties(myelin_nn PROPERTIES EXPORT_NAME nn)
target_link_libraries(myelin_nn INTERFACE
    myelin::core
    myelin::autograd
    myelin::optim
    myelin::data
    myelin::metrics
)

# Capa io (formato binario .myelin v1 y serialización)
add_library(myelin_io INTERFACE)
add_library(myelin::io ALIAS myelin_io)
set_target_properties(myelin_io PROPERTIES EXPORT_NAME io)
target_link_libraries(myelin_io INTERFACE myelin::nn)

# Capa infer (plegado algebraico, cuantización e inferencia CPU)
add_library(myelin_infer INTERFACE)
add_library(myelin::infer ALIAS myelin_infer)
set_target_properties(myelin_infer PROPERTIES EXPORT_NAME infer)
target_link_libraries(myelin_infer INTERFACE myelin::io)

# Target paraguas
add_library(myelin_lib INTERFACE)
add_library(myelin::myelin ALIAS myelin_lib)
set_target_properties(myelin_lib PROPERTIES EXPORT_NAME myelin)
target_link_libraries(myelin_lib INTERFACE
    myelin::core
    myelin::autograd
    myelin::optim
    myelin::data
    myelin::metrics
    myelin::nn
    myelin::io
    myelin::infer
)

# --- Target interno privado (warnings + OpenMP opcional solo para binarios del repo) ---

if(MYELIN_BUILD_APP OR MYELIN_BUILD_TESTS OR MYELIN_BUILD_EXAMPLES OR MYELIN_BUILD_PROGRESSION OR MYELIN_BUILD_BENCHMARKS)
  add_library(myelin_internal_opts INTERFACE)
  target_compile_options(myelin_internal_opts INTERFACE
      -Wall -Wextra -Wpedantic -Wshadow -Wformat=2
  )

  string(TOLOWER "${CMAKE_BUILD_TYPE}" _myelin_build_type)
  if(MYELIN_OPENMP AND NOT _myelin_build_type STREQUAL "sanitize")
    find_package(OpenMP)
    if(OpenMP_CXX_FOUND)
      target_link_libraries(myelin_internal_opts INTERFACE OpenMP::OpenMP_CXX)
    endif()
  endif()
endif()

if(MYELIN_BUILD_APP)
  add_executable(myelin src/main.cpp)
  target_link_libraries(myelin PRIVATE myelin::myelin myelin_internal_opts)
endif()

if(MYELIN_BUILD_TESTS)
  enable_testing()

  foreach(test_name
      test_smoke
      test_precision
      test_activations
      test_losses
      test_gradcheck
      test_tensor
      test_autograd_ops
      test_autograd_graph
      test_optim
      test_scheduler
      test_nn
      test_norm_data
      test_data_metrics
      test_trainer
      test_io
      test_checkpoint
  )
    add_executable(${test_name} test/${test_name}.cpp)
    target_link_libraries(${test_name} PRIVATE myelin::myelin myelin_internal_opts)
    add_test(NAME ${test_name} COMMAND ${test_name})
  endforeach()

  # Verifica en CI que myelin_format.hpp compila 100 % aislado sin Eigen
  add_executable(test_format_standalone test/test_format_standalone.cpp)
  target_include_directories(test_format_standalone PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/include"
  )
  target_compile_features(test_format_standalone PRIVATE cxx_std_20)
  target_compile_options(test_format_standalone PRIVATE
      -Wall -Wextra -Wpedantic -Wshadow -Wformat=2
  )
  add_test(NAME test_format_standalone COMMAND test_format_standalone)

  add_executable(test_pytorch_parity test/test_pytorch_parity.cpp)
  target_link_libraries(test_pytorch_parity PRIVATE myelin::myelin myelin_internal_opts)
  target_compile_definitions(test_pytorch_parity PRIVATE
      MYELIN_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
  )
  add_test(NAME test_pytorch_parity COMMAND test_pytorch_parity)

  add_executable(test_pytorch_import test/test_pytorch_import.cpp)
  target_link_libraries(test_pytorch_import PRIVATE myelin::myelin myelin_internal_opts)
  target_compile_definitions(test_pytorch_import PRIVATE
      MYELIN_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
  )
  add_test(NAME test_pytorch_import COMMAND test_pytorch_import)

  add_executable(test_folding test/test_folding.cpp)
  target_link_libraries(test_folding PRIVATE myelin::myelin myelin_internal_opts)
  target_compile_definitions(test_folding PRIVATE
      MYELIN_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
  )
  add_test(NAME test_folding COMMAND test_folding)

  add_executable(test_quantization test/test_quantization.cpp)
  target_link_libraries(test_quantization PRIVATE myelin::myelin myelin_internal_opts)
  target_compile_definitions(test_quantization PRIVATE
      MYELIN_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
  )
  add_test(NAME test_quantization COMMAND test_quantization)
endif()

if(MYELIN_BUILD_EXAMPLES)
  add_executable(example_autograd_dot examples/autograd_dot.cpp)
  target_link_libraries(example_autograd_dot PRIVATE myelin::myelin myelin_internal_opts)
endif()

if(MYELIN_BUILD_PROGRESSION)
  foreach(prog_spec
      "prog_01_v1_manual_sgd;progression/01_v1_manual_sgd.cpp"
      "prog_02_core_precision_losses;progression/02_core_precision_losses.cpp"
      "prog_03_autograd_graph;progression/03_autograd_graph.cpp"
      "prog_04_optim_schedulers;progression/04_optim_schedulers.cpp"
      "prog_05_nn_modules;progression/05_nn_modules.cpp"
      "prog_06_norm_and_dataloader;progression/06_norm_and_dataloader.cpp"
      "prog_07_trainer_pipeline;progression/07_trainer_pipeline.cpp"
  )
    list(GET prog_spec 0 prog_target)
    list(GET prog_spec 1 prog_src)
    add_executable(${prog_target} ${prog_src})
    target_link_libraries(${prog_target} PRIVATE myelin::myelin myelin_internal_opts)
  endforeach()
endif()

if(MYELIN_BUILD_BENCHMARKS)
  add_executable(bench_basic bench/bench_basic.cpp)
  target_link_libraries(bench_basic PRIVATE myelin::myelin myelin_internal_opts)
endif()

# --- Instalación y exportación CMake ---

if(MYELIN_INSTALL)
  set(MYELIN_INSTALL_CMAKEDIR "${CMAKE_INSTALL_LIBDIR}/cmake/myelin")

  install(TARGETS
      myelin_core
      myelin_autograd
      myelin_optim
      myelin_data
      myelin_metrics
      myelin_nn
      myelin_io
      myelin_infer
      myelin_lib
      EXPORT myelinTargets
  )

  install(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/include/myelin"
      DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
  )

  install(EXPORT myelinTargets
      FILE myelinTargets.cmake
      NAMESPACE myelin::
      DESTINATION "${MYELIN_INSTALL_CMAKEDIR}"
  )

  configure_package_config_file(
      "${CMAKE_CURRENT_SOURCE_DIR}/cmake/myelinConfig.cmake.in"
      "${CMAKE_CURRENT_BINARY_DIR}/myelinConfig.cmake"
      INSTALL_DESTINATION "${MYELIN_INSTALL_CMAKEDIR}"
  )

  write_basic_package_version_file(
      "${CMAKE_CURRENT_BINARY_DIR}/myelinConfigVersion.cmake"
      VERSION "${PROJECT_VERSION}"
      COMPATIBILITY SameMajorVersion
      ARCH_INDEPENDENT
  )

  install(FILES
      "${CMAKE_CURRENT_BINARY_DIR}/myelinConfig.cmake"
      "${CMAKE_CURRENT_BINARY_DIR}/myelinConfigVersion.cmake"
      DESTINATION "${MYELIN_INSTALL_CMAKEDIR}"
  )
endif()
