#include "matmul_cpu.hpp"

void matmul_cpu(const float* A, const float* B, float* C, int N) {
    // Iterate over every row i of matrix A
    for (int i = 0; i < N; i++) {
        // Iterate over every column j of matrix B
        for (int j = 0; j < N; j++) {

            float sum = 0.0f;

            // Perform the dot product of Row A[i] and Column B[j]
            for (int k = 0; k < N; k++) {
                // Row-major index formula: index = row * Width + col
                float a = A[i * N + k];
                float b = B[k * N + j];
                sum += a * b;
            }

            // Store the result
            C[i * N + j] = sum;
        }
    }
}
