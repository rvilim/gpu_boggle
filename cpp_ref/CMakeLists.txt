cmake_minimum_required(VERSION 3.16)
project(boggle_cpu LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(boggle_cpu_lib
    src/trie.cpp
    src/solver.cpp
)

target_include_directories(boggle_cpu_lib PUBLIC include)

add_executable(boggle_cpu src/main.cpp)

# Prefer high optimization for CPU search
if (MSVC)
  target_compile_options(boggle_cpu_lib PRIVATE /O2 /W4)
  target_compile_options(boggle_cpu PRIVATE /O2 /W4)
else()
  target_compile_options(boggle_cpu_lib PRIVATE -O3 -march=native -Wall -Wextra -Wpedantic)
  target_compile_options(boggle_cpu PRIVATE -O3 -march=native -Wall -Wextra -Wpedantic)
endif()

# Link the lib to the executable
target_link_libraries(boggle_cpu PRIVATE boggle_cpu_lib)
