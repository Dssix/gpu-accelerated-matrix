#pragma once

// Computes C = A * B
// A, B, C are square matrices of size N x N
// Matrices are stored in 1D arrays (Row-Major layout)
void matmul_cpu(const float* A, const float* B, float* C, int N);
