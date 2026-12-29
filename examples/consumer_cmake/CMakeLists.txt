cmake_minimum_required(VERSION 3.20)
project(myelin_consumer_demo LANGUAGES CXX)

option(USE_FETCHCONTENT "Consumir myElin vía FetchContent en lugar de find_package" OFF)
set(MYELIN_FETCH_SOURCE_DIR "" CACHE PATH "Ruta local de myElin para FetchContent offline")

if(USE_FETCHCONTENT)
  include(FetchContent)
  if(MYELIN_FETCH_SOURCE_DIR)
    FetchContent_Declare(myelin SOURCE_DIR "${MYELIN_FETCH_SOURCE_DIR}")
  else()
    FetchContent_Declare(
      myelin
      GIT_REPOSITORY https://github.com/andreumc/myElin.git
      GIT_TAG v2.0.0
    )
  endif()
  FetchContent_MakeAvailable(myelin)

  if(TARGET test_smoke OR TARGET prog_01_v1_manual_sgd OR TARGET myelin OR TARGET example_autograd_dot OR TARGET bench_basic)
    message(FATAL_ERROR "FetchContent no debe activar targets top-level de myElin por defecto.")
  endif()
else()
  find_package(myelin 2.0 REQUIRED)
endif()

add_executable(consumer_demo main.cpp)
target_link_libraries(consumer_demo PRIVATE myelin::myelin)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(consumer_demo PRIVATE -Wall -Wextra -Wpedantic)
endif()
