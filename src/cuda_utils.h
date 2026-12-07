// Small CUDA error-checking helper.

#ifndef SRC_CUDA_UTILS_H_
#define SRC_CUDA_UTILS_H_

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

// Aborts with a readable message if a CUDA runtime call fails.
#define CUDA_CHECK(call)                                                    \
  do {                                                                      \
    const cudaError_t cuda_status = (call);                                 \
    if (cuda_status != cudaSuccess) {                                       \
      std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, \
                   cudaGetErrorString(cuda_status));                        \
      std::exit(EXIT_FAILURE);                                              \
    }                                                                       \
  } while (0)

#endif  // SRC_CUDA_UTILS_H_
