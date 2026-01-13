#pragma once

// Wrapper function to run the Naïve GPU implementation
void matmul_gpu_naive(const float* A, const float* B, float* C, int N);

// Wrapper function to run the Optimized (Tiled) GPU implementation
void matmul_gpu_tiled(const float* A, const float* B, float* C, int N);
