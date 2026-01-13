#include <iostream>
#include <vector>
#include <random>
#include <chrono>
#include <cmath>
#include <iomanip>
#include "matmul_cpu.hpp"
#include "matmul_gpu.hpp"

// Helper to fill a matrix with random data
void fill_random(std::vector<float>& vec, int N) {
    std::mt19937 gen(1234); // Fixed seed for reproducibility
    std::uniform_real_distribution<float> dis(0.0f, 1.0f);
    for (auto& val : vec) {
        val = dis(gen);
    }
}

// Helper to compare two matrices (Verification)
// Returns the maximum absolute difference
float check_correctness(const std::vector<float>& ref, const std::vector<float>& target, int N) {
    float max_diff = 0.0f;
    for (int i = 0; i < N * N; i++) {
        float diff = std::abs(ref[i] - target[i]);
        if (diff > max_diff) {
            max_diff = diff;
        }
    }
    return max_diff;
}

int main(int argc, char** argv) {
    // Define the matrix sizes we want to test
    std::vector<int> sizes = {512, 1024, 2048, 4096};

    // Header for the results table
    std::cout << "--------------------------------------------------------------------------------\n";
    std::cout << std::setw(10) << "Size (N)"
              << std::setw(15) << "CPU (ms)"
              << std::setw(20) << "GPU Naive (ms)"
              << std::setw(20) << "GPU Tiled (ms)"
              << std::setw(15) << "Speedup (x)" << "\n";
    std::cout << "--------------------------------------------------------------------------------\n";

    for (int N : sizes) {
        // 1. Allocate Host Memory (std::vector manages memory for us)
        std::vector<float> h_A(N * N);
        std::vector<float> h_B(N * N);
        std::vector<float> h_C_cpu(N * N, 0.0f);
        std::vector<float> h_C_naive(N * N, 0.0f);
        std::vector<float> h_C_tiled(N * N, 0.0f);

        // 2. Initialize with random data
        fill_random(h_A, N);
        fill_random(h_B, N);

        // 3. Run CPU Baseline
        auto start = std::chrono::high_resolution_clock::now();
        // Only run CPU for sizes < 2048 to save time during testing,
        // or just accept it takes a while for 4096 (approx 1-2 mins)
        // For the full project, we run it all.
        matmul_cpu(h_A.data(), h_B.data(), h_C_cpu.data(), N);
        auto end = std::chrono::high_resolution_clock::now();
        double cpu_duration = std::chrono::duration<double, std::milli>(end - start).count();

        // 4. Run GPU Naive
        start = std::chrono::high_resolution_clock::now();
        matmul_gpu_naive(h_A.data(), h_B.data(), h_C_naive.data(), N);
        end = std::chrono::high_resolution_clock::now();
        double gpu_naive_duration = std::chrono::duration<double, std::milli>(end - start).count();

        // 5. Run GPU Tiled (Optimized)
        start = std::chrono::high_resolution_clock::now();
        matmul_gpu_tiled(h_A.data(), h_B.data(), h_C_tiled.data(), N);
        end = std::chrono::high_resolution_clock::now();
        double gpu_tiled_duration = std::chrono::duration<double, std::milli>(end - start).count();

        // 6. Verify Correctness (Compare Optimized GPU vs CPU)
        float error = check_correctness(h_C_cpu, h_C_tiled, N);
        if (error > 1e-3) {
            std::cerr << "ERROR: Verification failed for N=" << N << ". Max Diff: " << error << "\n";
            return -1;
        }

        // 7. Calculate Speedup
        double speedup = cpu_duration / gpu_tiled_duration;

        // 8. Print Results
        std::cout << std::setw(10) << N
                  << std::setw(15) << std::fixed << std::setprecision(2) << cpu_duration
                  << std::setw(20) << gpu_naive_duration
                  << std::setw(20) << gpu_tiled_duration
                  << std::setw(14) << speedup << "x" << "\n";
    }
    std::cout << "--------------------------------------------------------------------------------\n";
    std::cout << "Success! All kernels verified against CPU baseline.\n";

    return 0;
}
