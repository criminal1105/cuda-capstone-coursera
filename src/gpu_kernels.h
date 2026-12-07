// Asynchronous launch wrappers for the CUDA kernels. All pointers are device
// pointers and all launches are enqueued on `stream`.

#ifndef SRC_GPU_KERNELS_H_
#define SRC_GPU_KERNELS_H_

#include <cuda_runtime.h>

#include <cstdint>

namespace capstone {

// 5x5 Gaussian blur reading every neighbour straight from global memory.
// Kept as the "before" version for the optimisation comparison.
void LaunchBlurNaive(const uint8_t* d_in, uint8_t* d_out, int width, int height,
                     cudaStream_t stream);

// Same blur, but each thread block first stages its tile (plus halo) in
// shared memory.
void LaunchBlurTiled(const uint8_t* d_in, uint8_t* d_out, int width, int height,
                     cudaStream_t stream);

// 3x3 Sobel edge detector using a shared-memory tile.
void LaunchSobel(const uint8_t* d_in, uint8_t* d_out, int width, int height,
                 int threshold, cudaStream_t stream);

// Histogram equalisation: privatised shared-memory histogram, single-block
// inclusive scan to build the CDF / look-up table, then a table-lookup pass.
// `d_histogram` needs kNumBins unsigned ints and `d_lut` needs kNumBins bytes
// of scratch space.
void LaunchEqualize(const uint8_t* d_in, uint8_t* d_out,
                    unsigned int* d_histogram, uint8_t* d_lut, int width,
                    int height, cudaStream_t stream);

}  // namespace capstone

#endif  // SRC_GPU_KERNELS_H_
