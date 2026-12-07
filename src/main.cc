// Command-line entry point for the CUDA batch image-processing pipeline.

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "src/batch_processor.h"

namespace {

void PrintUsage(const char* program) {
  std::printf(
      "Usage: %s [options]\n"
      "\n"
      "Runs blur -> Sobel edge detection and histogram equalisation on every\n"
      ".pgm image in a directory using the GPU.\n"
      "\n"
      "Options:\n"
      "  --input_dir=DIR        Directory of binary PGM (P5) images "
      "[data/input]\n"
      "  --output_dir=DIR       Where result images are written [output]\n"
      "  --csv=FILE             Per-image timing CSV "
      "[logs/per_image_timings.csv]\n"
      "  --streams=N            Number of CUDA streams [4]\n"
      "  --edge_threshold=T     0 = grey-level edge map, 1..255 = binary "
      "edges [0]\n"
      "  --save_limit=N         Write results for the first N images [8]\n"
      "  --verify=N             Compare the first N images with the CPU "
      "reference [4]\n"
      "  --cpu_baseline         Also time the single-thread CPU pipeline\n"
      "  --naive_blur           Use the global-memory blur kernel\n"
      "  --benchmark_kernels    Only time naive vs tiled blur and exit\n"
      "  --help                 Show this message\n",
      program);
}

// Returns true and sets *value if `arg` looks like "--name=<integer>".
bool ParseIntFlag(const char* arg, const char* name, int* value) {
  const std::string prefix = std::string("--") + name + "=";
  if (std::strncmp(arg, prefix.c_str(), prefix.size()) != 0) {
    return false;
  }
  *value = std::atoi(arg + prefix.size());
  return true;
}

bool ParseStringFlag(const char* arg, const char* name, std::string* value) {
  const std::string prefix = std::string("--") + name + "=";
  if (std::strncmp(arg, prefix.c_str(), prefix.size()) != 0) {
    return false;
  }
  *value = arg + prefix.size();
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  capstone::BatchOptions options;
  bool benchmark_kernels = false;
  for (int i = 1; i < argc; ++i) {
    const char* arg = argv[i];
    if (std::strcmp(arg, "--help") == 0 || std::strcmp(arg, "-h") == 0) {
      PrintUsage(argv[0]);
      return 0;
    } else if (std::strcmp(arg, "--cpu_baseline") == 0) {
      options.cpu_baseline = true;
    } else if (std::strcmp(arg, "--naive_blur") == 0) {
      options.use_naive_blur = true;
    } else if (std::strcmp(arg, "--benchmark_kernels") == 0) {
      benchmark_kernels = true;
    } else if (ParseStringFlag(arg, "input_dir", &options.input_dir) ||
               ParseStringFlag(arg, "output_dir", &options.output_dir) ||
               ParseStringFlag(arg, "csv", &options.csv_path) ||
               ParseIntFlag(arg, "streams", &options.num_streams) ||
               ParseIntFlag(arg, "edge_threshold", &options.edge_threshold) ||
               ParseIntFlag(arg, "save_limit", &options.save_limit) ||
               ParseIntFlag(arg, "verify", &options.verify_count)) {
      // Parsed by the flag helpers above.
    } else {
      std::fprintf(stderr, "Unknown argument: %s\n\n", arg);
      PrintUsage(argv[0]);
      return 1;
    }
  }
  if (benchmark_kernels) {
    return capstone::RunKernelBenchmark(options.input_dir, 200);
  }
  return capstone::RunBatch(options);
}
