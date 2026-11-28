# CUDA High-Throughput Batch Image Processing Pipeline

## Project Overview
This project implements a GPU-accelerated batch image processing pipeline in CUDA C++ capable of processing high-resolution grayscale images (`2048x2048` PGM format) in a single execution. The pipeline executes a two-stage spatial filtering workflow directly on NVIDIA GPU hardware:
1. **5x5 Gaussian Smoothing Kernel (`GaussianBlurKernel`)**: Uses CUDA `__constant__` memory for fast, cached broadcast reads of convolution weights to remove high-frequency noise.
2. **Sobel Gradient Magnitude Kernel (`SobelEdgeKernel`)**: Computes horizontal ($G_x$) and vertical ($G_y$) spatial derivatives in parallel across 2D thread blocks (`16x16`) to extract crisp structural edges.

## Repository Structure
- `src/main.cu`: Core CUDA C++ source code adhering to the Google C++ Style Guide.
- `Makefile`: Build configuration using `nvcc` (`-O3 -std=c++17`).
- `run.sh`: Automated build-and-run script that generates a batch of 10 high-resolution images, executes the GPU pipeline, and records kernel execution metrics.

## Prerequisites & Installation
- **Hardware**: NVIDIA GPU (Compute Capability 7.5+ such as Tesla T4, RTX series, or Coursera GPU Lab environment).
- **Software**: NVIDIA CUDA Toolkit (`nvcc` 11.0 or higher) and a C++17 compatible host compiler (`g++`).
- No third-party external image libraries are required; native binary PGM (`P5`) parsing and generation are built directly into the executable.

## Building and Running

### Quick Start (Automated Script)
```bash
chmod +x run.sh
./run.sh
