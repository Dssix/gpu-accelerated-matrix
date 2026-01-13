import matplotlib.pyplot as plt
import numpy as np

# Data from your run
sizes = [512, 1024, 2048, 4096]
cpu_times = [200.71, 3495.47, 64302.17, 712979.44]
gpu_naive_times = [102.95, 13.06, 88.10, 461.99]
gpu_tiled_times = [2.12, 9.41, 59.43, 262.83]

plt.figure(figsize=(10, 6))

# Plot CPU vs GPU (Log Scale is mandatory here)
plt.plot(sizes, cpu_times, 'r-o', label='CPU Baseline (O^3)', linewidth=2)
plt.plot(sizes, gpu_naive_times, 'g--s', label='GPU Naive', linewidth=2)
plt.plot(sizes, gpu_tiled_times, 'b-^', label='GPU Tiled (Shared Mem)', linewidth=2)

plt.yscale('log') # Log scale to show the massive difference
plt.xlabel('Matrix Size (N)')
plt.ylabel('Execution Time (ms) - Log Scale')
plt.title('CPU vs GPU Matrix Multiplication Performance')
plt.grid(True, which="both", ls="-", alpha=0.5)
plt.legend()

plt.savefig('benchmark_plot.png')
print("Plot saved as benchmark_plot.png")
