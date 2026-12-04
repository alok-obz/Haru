# libharu_llama: the C ABI of bridge.cpp with a patched llama.cpp linked in.
# Configured by `python -m haru_llama.build`, which also fetches and patches llama.cpp.
cmake_minimum_required(VERSION 3.18)
project(haru_llama C CXX)

set(LLAMA_CPP_DIR "" CACHE PATH "llama.cpp source tree with router_bias.patch applied")
if(NOT EXISTS "${LLAMA_CPP_DIR}/CMakeLists.txt")
    message(FATAL_ERROR "set LLAMA_CPP_DIR to a llama.cpp source tree")
endif()

# One self-contained shared library: llama.cpp and its backends linked statically.
set(BUILD_SHARED_LIBS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(LLAMA_BUILD_COMMON OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
add_subdirectory("${LLAMA_CPP_DIR}" llama.cpp EXCLUDE_FROM_ALL)

add_library(haru_llama SHARED bridge.cpp)
target_compile_features(haru_llama PRIVATE cxx_std_17)
target_link_libraries(haru_llama PRIVATE llama ggml)
