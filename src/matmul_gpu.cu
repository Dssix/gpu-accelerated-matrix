#include "matmul_gpu.hpp"
#include <cuda_runtime.h>
#include <stdio.h>
#include <iostream>

#define TILE_SIZE 16

// ---------------------------------------------------------
// ERROR HANDLING MACRO
// ---------------------------------------------------------
#define CHECK_CUDA(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            fprintf(stderr, "CUDA Error: %s at line %d\n", cudaGetErrorString(err), __LINE__); \
            exit(EXIT_FAILURE); \
        } \
    } while (0)


// ---------------------------------------------------------
// KERNEL 1: NAIVE IMPLEMENTATION
// ---------------------------------------------------------
__global__ void matmul_naive_kernel(const float* A, const float* B, float* C, int N) {
    // Calculate global row and column for this thread
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    // Boundary check: ensure we don't access outside the matrix
    if (row < N && col < N) {
        float sum = 0.0f;
        // Standard Row * Column dot product
        for (int k = 0; k < N; k++) {
            sum += A[row * N + k] * B[k * N + col];
        }
        C[row * N + col] = sum;
    }
}


// ---------------------------------------------------------
// KERNEL 2: OPTIMIZED TILED IMPLEMENTATION
// ---------------------------------------------------------
__global__ void matmul_tiled_kernel(const float* A, const float* B, float* C, int N) {
    // Shared memory for the sub-blocks (Tiles)
    // All threads in this block can access this memory.
    __shared__ float As[TILE_SIZE][TILE_SIZE];
    __shared__ float Bs[TILE_SIZE][TILE_SIZE];

    // Global row and column index
    int row = blockIdx.y * TILE_SIZE + threadIdx.y;
    int col = blockIdx.x * TILE_SIZE + threadIdx.x;

    float sum = 0.0f;

    // Iterate over the matrix in steps of TILE_SIZE
    // We sweep across the matrix in "phases"
    for (int ph = 0; ph < (N + TILE_SIZE - 1) / TILE_SIZE; ++ph) {

        // 1. COLLABORATIVE LOADING
        // Each thread loads ONE element into shared memory
        // Check bounds to avoid crashing on edges
        if (row < N && (ph * TILE_SIZE + threadIdx.x) < N)
            As[threadIdx.y][threadIdx.x] = A[row * N + ph * TILE_SIZE + threadIdx.x];
        else
            As[threadIdx.y][threadIdx.x] = 0.0f;

        if (col < N && (ph * TILE_SIZE + threadIdx.y) < N)
            Bs[threadIdx.y][threadIdx.x] = B[(ph * TILE_SIZE + threadIdx.y) * N + col];
        else
            Bs[threadIdx.y][threadIdx.x] = 0.0f;

        // 2. SYNCHRONIZE
        // Wait for all threads to finish loading their piece of the tile
        __syncthreads();

        // 3. COMPUTE (using fast shared memory)
        for (int k = 0; k < TILE_SIZE; ++k) {
            sum += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        }

        // 4. SYNCHRONIZE
        // Wait for everyone to finish computing before loading the next tile
        __syncthreads();
    }

    // Write result to global memory
    if (row < N && col < N) {
        C[row * N + col] = sum;
    }
}


// ---------------------------------------------------------
// HOST HELPER FUNCTION (Manages Memory & Launch)
// ---------------------------------------------------------
void run_kernel(const float* A, const float* B, float* C, int N, bool use_tiled) {
    size_t bytes = N * N * sizeof(float);
    float *d_A, *d_B, *d_C;

    // 1. Allocate memory on GPU (Device)
    CHECK_CUDA(cudaMalloc(&d_A, bytes));
    CHECK_CUDA(cudaMalloc(&d_B, bytes));
    CHECK_CUDA(cudaMalloc(&d_C, bytes));

    // 2. Copy data from CPU (Host) to GPU (Device)
    CHECK_CUDA(cudaMemcpy(d_A, A, bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_B, B, bytes, cudaMemcpyHostToDevice));

    // 3. Configure Grid and Block dimensions
    dim3 blockSize(TILE_SIZE, TILE_SIZE); // 16x16 threads per block
    dim3 gridSize((N + TILE_SIZE - 1) / TILE_SIZE, (N + TILE_SIZE - 1) / TILE_SIZE);

    // 4. Launch Kernel
    if (use_tiled) {
        matmul_tiled_kernel<<<gridSize, blockSize>>>(d_A, d_B, d_C, N);
    } else {
        matmul_naive_kernel<<<gridSize, blockSize>>>(d_A, d_B, d_C, N);
    }

    // Check for launch errors
    CHECK_CUDA(cudaGetLastError());
    // Wait for GPU to finish
    CHECK_CUDA(cudaDeviceSynchronize());

    // 5. Copy result back to CPU
    CHECK_CUDA(cudaMemcpy(C, d_C, bytes, cudaMemcpyDeviceToHost));

    // 6. Free GPU memory
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
}

// Wrappers exposed to the header
void matmul_gpu_naive(const float* A, const float* B, float* C, int N) {
    run_kernel(A, B, C, N, false);
}

void matmul_gpu_tiled(const float* A, const float* B, float* C, int N) {
    run_kernel(A, B, C, N, true);
}
