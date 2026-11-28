// Copyright 2026 Mayank Rajput. All rights reserved.
// CUDA Batch Image Processing Pipeline (Gaussian Blur & Sobel Edge Detection)
// Adheres to Google C++ Style Guide.

#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

#define CUDA_CHECK(call)                                                       \
  do {                                                                         \
    cudaError_t err = call;                                                    \
    if (err != cudaSuccess) {                                                  \
      std::fprintf(stderr, "CUDA Error at %s:%d - %s\n", __FILE__, __LINE__,   \
                   cudaGetErrorString(err));                                   \
      std::exit(EXIT_FAILURE);                                                 \
    }                                                                          \
  } while (0)

__constant__ float kGaussianKernel[25] = {
    1.0f / 273.0f, 4.0f / 273.0f,  7.0f / 273.0f,  4.0f / 273.0f,  1.0f / 273.0f,
    4.0f / 273.0f, 16.0f / 273.0f, 26.0f / 273.0f, 16.0f / 273.0f, 4.0f / 273.0f,
    7.0f / 273.0f, 26.0f / 273.0f, 41.0f / 273.0f, 26.0f / 273.0f, 7.0f / 273.0f,
    4.0f / 273.0f, 16.0f / 273.0f, 26.0f / 273.0f, 16.0f / 273.0f, 4.0f / 273.0f,
    1.0f / 273.0f, 4.0f / 273.0f,  7.0f / 273.0f,  4.0f / 273.0f,  1.0f / 273.0f};

__global__ void GaussianBlurKernel(const unsigned char* __restrict__ input,
                                   unsigned char* __restrict__ output,
                                   int width, int height) {
  int col = blockIdx.x * blockDim.x + threadIdx.x;
  int row = blockIdx.y * blockDim.y + threadIdx.y;

  if (col >= width || row >= height) return;

  float sum = 0.0f;
  for (int ky = -2; ky <= 2; ++ky) {
    int r = min(max(row + ky, 0), height - 1);
    for (int kx = -2; kx <= 2; ++kx) {
      int c = min(max(col + kx, 0), width - 1);
      float weight = kGaussianKernel[(ky + 2) * 5 + (kx + 2)];
      sum += static_cast<float>(input[r * width + c]) * weight;
    }
  }
  output[row * width + col] = static_cast<unsigned char>(min(max(sum, 0.0f), 255.0f));
}

__global__ void SobelEdgeKernel(const unsigned char* __restrict__ input,
                                unsigned char* __restrict__ output,
                                int width, int height) {
  int col = blockIdx.x * blockDim.x + threadIdx.x;
  int row = blockIdx.y * blockDim.y + threadIdx.y;

  if (col >= width || row >= height) return;

  int xm1 = max(col - 1, 0);
  int xp1 = min(col + 1, width - 1);
  int ym1 = max(row - 1, 0);
  int yp1 = min(row + 1, height - 1);

  float tl = input[ym1 * width + xm1];
  float tc = input[ym1 * width + col];
  float tr = input[ym1 * width + xp1];
  float ml = input[row * width + xm1];
  float mr = input[row * width + xp1];
  float bl = input[yp1 * width + xm1];
  float bc = input[yp1 * width + col];
  float br = input[yp1 * width + xp1];

  float gx = -tl + tr - 2.0f * ml + 2.0f * mr - bl + br;
  float gy = -tl - 2.0f * tc - tr + bl + 2.0f * bc + br;
  float mag = sqrtf(gx * gx + gy * gy);

  output[row * width + col] = static_cast<unsigned char>(min(mag, 255.0f));
}

struct ImageData {
  int width = 0;
  int height = 0;
  std::vector<unsigned char> pixels;
};

void GenerateSyntheticBatch(const std::string& input_dir, int count, int width,
                            int height) {
  fs::create_directories(input_dir);
  for (int idx = 0; idx < count; ++idx) {
    std::string filename =
        input_dir + "/sample_image_" + std::to_string(idx + 1) + ".pgm";
    std::ofstream out(filename, std::ios::binary);
    out << "P5\n" << width << " " << height << "\n255\n";
    std::vector<unsigned char> buf(width * height);
    for (int y = 0; y < height; ++y) {
      for (int x = 0; x < width; ++x) {
        int checker = (((x / (32 + idx * 8)) + (y / (32 + idx * 8))) % 2) * 180;
        int wave = static_cast<int>(
            35.0 * std::sin(0.02 * x + idx) * std::cos(0.02 * y));
        buf[y * width + x] =
            static_cast<unsigned char>(std::min(255, std::max(0, checker + wave)));
      }
    }
    out.write(reinterpret_cast<const char*>(buf.data()), buf.size());
  }
}

bool LoadPGM(const std::string& path, ImageData* img) {
  std::ifstream file(path, std::ios::binary);
  if (!file.is_open()) return false;

  std::string magic;
  file >> magic;
  if (magic != "P5") return false;

  char ch;
  file.get(ch);
  while (file.peek() == '#') {
    std::string comment;
    std::getline(file, comment);
  }

  int max_val = 0;
  file >> img->width >> img->height >> max_val;
  file.get(ch);

  img->pixels.resize(static_cast<size_t>(img->width) * img->height);
  file.read(reinterpret_cast<char*>(img->pixels.data()), img->pixels.size());
  return file.good() || file.eof();
}

bool SavePGM(const std::string& path, const ImageData& img) {
  std::ofstream file(path, std::ios::binary);
  if (!file.is_open()) return false;
  file << "P5\n" << img.width << " " << img.height << "\n255\n";
  file.write(reinterpret_cast<const char*>(img.pixels.data()), img.pixels.size());
  return file.good();
}

void PrintUsage(const char* prog_name) {
  std::cout << "Usage: " << prog_name << " [options]\n"
            << "Options:\n"
            << "  --input <dir>      Input directory of .pgm images (default: data/input)\n"
            << "  --output <dir>     Output directory for processed images (default: data/output)\n"
            << "  --filter <type>    Filter mode: blur | sobel | pipeline (default: pipeline)\n"
            << "  --generate <num>   Generate N synthetic 2048x2048 test images before running\n"
            << "  --help             Show this help message\n";
}

int main(int argc, char** argv) {
  std::string input_dir = "data/input";
  std::string output_dir = "data/output";
  std::string filter_mode = "pipeline";
  int generate_count = 0;

  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--input" && i + 1 < argc) {
      input_dir = argv[++i];
    } else if (arg == "--output" && i + 1 < argc) {
      output_dir = argv[++i];
    } else if (arg == "--filter" && i + 1 < argc) {
      filter_mode = argv[++i];
    } else if (arg == "--generate" && i + 1 < argc) {
      generate_count = std::atoi(argv[++i]);
    } else if (arg == "--help") {
      PrintUsage(argv[0]);
      return EXIT_SUCCESS;
    } else {
      std::cerr << "Unknown argument: " << arg << "\n";
      PrintUsage(argv[0]);
      return EXIT_FAILURE;
    }
  }

  cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  std::cout << "=== CUDA Batch Image Processor ===\n";
  std::cout << "Device: " << prop.name << " | SMs: " << prop.multiProcessorCount
            << " | Global Mem: " << (prop.totalGlobalMem / (1024 * 1024)) << " MB\n";
  std::cout << "Filter Mode: " << filter_mode << "\n\n";

  if (generate_count > 0) {
    std::cout << "Generating " << generate_count
              << " high-resolution (2048x2048) PGM images in " << input_dir << "...\n";
    GenerateSyntheticBatch(input_dir, generate_count, 2048, 2048);
  }

  fs::create_directories(output_dir);

  std::vector<fs::path> image_files;
  if (fs::exists(input_dir)) {
    for (const auto& entry : fs::directory_iterator(input_dir)) {
      if (entry.path().extension() == ".pgm") {
        image_files.push_back(entry.path());
      }
    }
  }

  if (image_files.empty()) {
    std::cerr << "No .pgm images found in " << input_dir
              << ". Use --generate <N> to create test data.\n";
    return EXIT_FAILURE;
  }

  int processed_count = 0;
  float total_kernel_ms = 0.0f;
  size_t total_pixels = 0;

  cudaEvent_t start_event, stop_event;
  CUDA_CHECK(cudaEventCreate(&start_event));
  CUDA_CHECK(cudaEventCreate(&stop_event));

  for (const auto& file_path : image_files) {
    ImageData img;
    if (!LoadPGM(file_path.string(), &img)) {
      std::cerr << "Skipping invalid file: " << file_path << "\n";
      continue;
    }

    size_t num_bytes = static_cast<size_t>(img.width) * img.height * sizeof(unsigned char);
    unsigned char* d_input = nullptr;
    unsigned char* d_temp = nullptr;
    unsigned char* d_output = nullptr;

    CUDA_CHECK(cudaMalloc(&d_input, num_bytes));
    CUDA_CHECK(cudaMalloc(&d_temp, num_bytes));
    CUDA_CHECK(cudaMalloc(&d_output, num_bytes));

    CUDA_CHECK(cudaMemcpy(d_input, img.pixels.data(), num_bytes, cudaMemcpyHostToDevice));

    dim3 block_dim(16, 16);
    dim3 grid_dim((img.width + block_dim.x - 1) / block_dim.x,
                  (img.height + block_dim.y - 1) / block_dim.y);

    CUDA_CHECK(cudaEventRecord(start_event));
    if (filter_mode == "blur") {
      GaussianBlurKernel<<<grid_dim, block_dim>>>(d_input, d_output, img.width, img.height);
    } else if (filter_mode == "sobel") {
      SobelEdgeKernel<<<grid_dim, block_dim>>>(d_input, d_output, img.width, img.height);
    } else {
      GaussianBlurKernel<<<grid_dim, block_dim>>>(d_input, d_temp, img.width, img.height);
      SobelEdgeKernel<<<grid_dim, block_dim>>>(d_temp, d_output, img.width, img.height);
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(stop_event));
    CUDA_CHECK(cudaEventSynchronize(stop_event));

    float elapsed_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start_event, stop_event));

    ImageData out_img{img.width, img.height, std::vector<unsigned char>(img.width * img.height)};
    CUDA_CHECK(cudaMemcpy(out_img.pixels.data(), d_output, num_bytes, cudaMemcpyDeviceToHost));

    std::string out_name = output_dir + "/processed_" + file_path.filename().string();
    SavePGM(out_name, out_img);

    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_temp));
    CUDA_CHECK(cudaFree(d_output));

    processed_count++;
    total_kernel_ms += elapsed_ms;
    total_pixels += static_cast<size_t>(img.width) * img.height;

    std::cout << "[OK] " << file_path.filename().string() << " (" << img.width << "x"
              << img.height << ") -> Kernel Time: " << elapsed_ms << " ms\n";
  }

  CUDA_CHECK(cudaEventDestroy(start_event));
  CUDA_CHECK(cudaEventDestroy(stop_event));

  double megapixels = static_cast<double>(total_pixels) / 1e6;
  double throughput = megapixels / (total_kernel_ms / 1000.0);

  std::cout << "\n=== Execution Summary ===\n";
  std::cout << "Images Processed : " << processed_count << "\n";
  std::cout << "Total Pixels     : " << megapixels << " MP\n";
  std::cout << "Total GPU Time   : " << total_kernel_ms << " ms\n";
  std::cout << "GPU Throughput   : " << throughput << " MP/s\n";

  return EXIT_SUCCESS;
}
