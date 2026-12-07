// Host-side driver that pushes a whole directory of images through the GPU
// pipeline using several CUDA streams. This header deliberately contains no
// CUDA types so that the CLI can be compiled by a plain C++ compiler.

#ifndef SRC_BATCH_PROCESSOR_H_
#define SRC_BATCH_PROCESSOR_H_

#include <string>

namespace capstone {

struct BatchOptions {
  std::string input_dir = "data/input";
  std::string output_dir = "output";
  std::string csv_path = "logs/per_image_timings.csv";
  int num_streams = 4;     // Concurrent CUDA streams.
  int edge_threshold = 0;  // 0 keeps the grey-level edge magnitude.
  int save_limit = 8;      // How many images get written to output_dir.
  int verify_count = 4;    // How many images are checked against the CPU.
  bool use_naive_blur = false;
  bool cpu_baseline = false;  // Also time the CPU pipeline on every image.
};

// Runs the batch. Returns 0 on success, 1 on input errors and 2 if the GPU
// results disagree with the CPU reference.
int RunBatch(const BatchOptions& options);

// Times the naive and shared-memory blur kernels against each other on the
// largest image in `input_dir`. Returns 0 on success.
int RunKernelBenchmark(const std::string& input_dir, int iterations);

}  // namespace capstone

#endif  // SRC_BATCH_PROCESSOR_H_
