cmake_minimum_required(VERSION 3.10)
project(CudaMatrixMul LANGUAGES CXX CUDA)

# --- FIX: Target the NVIDIA T4 GPU (Compute Capability 7.5) ---
set(CMAKE_CUDA_ARCHITECTURES 75)

# Set C++ Standard
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Optimization Flags
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 -Wall")
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -O3")

# Include directories
include_directories(${CMAKE_SOURCE_DIR}/include)

# Gather source files
file(GLOB SOURCES "src/*.cpp" "src/*.cu")

# Create the executable
add_executable(matmul_bench ${SOURCES})

# Link CUDA runtime libraries
target_link_libraries(matmul_bench ${CUDA_LIBRARIES})
