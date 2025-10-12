cmake_minimum_required(VERSION 3.20)
project(boggle_cuda LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Enable device linking and relocatable device code for separate compilation
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_SEPARABLE_COMPILATION ON)

# Default to Release
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# On some toolchains, we need to specify a default arch; allow override via -DCMAKE_CUDA_ARCHITECTURES
if(NOT CMAKE_CUDA_ARCHITECTURES)
  # Common default; adjust as needed
  set(CMAKE_CUDA_ARCHITECTURES 75 80 86)
endif()

add_library(boggle_cuda_lib
  src/trie.cpp
  src/kernels.cu
)

target_include_directories(boggle_cuda_lib PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)

# Fast math can help for bit ops; optional
# target_compile_options(boggle_cuda_lib PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math>)

add_executable(boggle_cuda src/main.cu)

target_include_directories(boggle_cuda PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
target_link_libraries(boggle_cuda PRIVATE boggle_cuda_lib)

# On macOS, CUDA is generally unavailable; warn users clearly
if(APPLE)
  message(WARNING "You are building on macOS. Modern macOS versions do not support NVIDIA CUDA. Build and run this on Linux or Windows with an NVIDIA GPU and CUDA toolkit installed.")
endif()
