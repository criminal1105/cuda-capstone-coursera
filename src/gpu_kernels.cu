#include <algorithm>

#include "src/common.h"
#include "src/cuda_utils.h"
#include "src/gpu_kernels.h"

namespace capstone {
namespace {

// Thread-block edge length for the 2-D image kernels (16 x 16 = 256 threads).
constexpr int kBlockDim = 16;
// Threads per block for the 1-D kernels (histogram, LUT, apply).
constexpr int kThreads = 256;
// Cap on grid size for the grid-stride 1-D kernels.
constexpr int kMaxBlocks = 256;

__constant__ int kBlurWeightsDevice[2 * kBlurRadius + 1] = {1, 4, 6, 4, 1};

dim3 BlockShape() { return dim3(kBlockDim, kBlockDim); }

dim3 GridShape(int width, int height) {
  return dim3((width + kBlockDim - 1) / kBlockDim,
              (height + kBlockDim - 1) / kBlockDim);
}

// Cooperatively loads a (kBlockDim + 2 * kHalo)^2 tile of `in` into shared
// memory, clamping coordinates at the image border.
template <int kHalo>
__device__ void LoadTile(const uint8_t* in, int width, int height,
                         uint8_t* tile) {
  constexpr int kTileDim = kBlockDim + 2 * kHalo;
  const int origin_x = blockIdx.x * kBlockDim - kHalo;
  const int origin_y = blockIdx.y * kBlockDim - kHalo;
  const int thread_id = threadIdx.y * kBlockDim + threadIdx.x;
  for (int i = thread_id; i < kTileDim * kTileDim; i += kBlockDim * kBlockDim) {
    const int tile_y = i / kTileDim;
    const int tile_x = i % kTileDim;
    const int src_x = ClampInt(origin_x + tile_x, 0, width - 1);
    const int src_y = ClampInt(origin_y + tile_y, 0, height - 1);
    tile[i] = in[src_y * width + src_x];
  }
}

__global__ void BlurNaiveKernel(const uint8_t* in, uint8_t* out, int width,
                                int height) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) {
    return;
  }
  int sum = 0;
  for (int dy = -kBlurRadius; dy <= kBlurRadius; ++dy) {
    const int yy = ClampInt(y + dy, 0, height - 1);
    for (int dx = -kBlurRadius; dx <= kBlurRadius; ++dx) {
      const int xx = ClampInt(x + dx, 0, width - 1);
      sum += kBlurWeightsDevice[dy + kBlurRadius] *
             kBlurWeightsDevice[dx + kBlurRadius] * in[yy * width + xx];
    }
  }
  out[y * width + x] = static_cast<uint8_t>((sum + kBlurRound) >> kBlurShift);
}

__global__ void BlurTiledKernel(const uint8_t* in, uint8_t* out, int width,
                                int height) {
  constexpr int kTileDim = kBlockDim + 2 * kBlurRadius;
  __shared__ uint8_t tile[kTileDim * kTileDim];
  LoadTile<kBlurRadius>(in, width, height, tile);
  __syncthreads();

  const int x = blockIdx.x * kBlockDim + threadIdx.x;
  const int y = blockIdx.y * kBlockDim + threadIdx.y;
  if (x >= width || y >= height) {
    return;
  }
  int sum = 0;
  for (int dy = -kBlurRadius; dy <= kBlurRadius; ++dy) {
    for (int dx = -kBlurRadius; dx <= kBlurRadius; ++dx) {
      const int tile_y = threadIdx.y + dy + kBlurRadius;
      const int tile_x = threadIdx.x + dx + kBlurRadius;
      sum += kBlurWeightsDevice[dy + kBlurRadius] *
             kBlurWeightsDevice[dx + kBlurRadius] *
             tile[tile_y * kTileDim + tile_x];
    }
  }
  out[y * width + x] = static_cast<uint8_t>((sum + kBlurRound) >> kBlurShift);
}

__global__ void SobelKernel(const uint8_t* in, uint8_t* out, int width,
                            int height, int threshold) {
  constexpr int kTileDim = kBlockDim + 2;
  __shared__ uint8_t tile[kTileDim * kTileDim];
  LoadTile<1>(in, width, height, tile);
  __syncthreads();

  const int x = blockIdx.x * kBlockDim + threadIdx.x;
  const int y = blockIdx.y * kBlockDim + threadIdx.y;
  if (x >= width || y >= height) {
    return;
  }
  // (tx, ty) is the centre pixel inside the shared tile.
  const int tx = threadIdx.x + 1;
  const int ty = threadIdx.y + 1;
  const int p00 = tile[(ty - 1) * kTileDim + tx - 1];
  const int p01 = tile[(ty - 1) * kTileDim + tx];
  const int p02 = tile[(ty - 1) * kTileDim + tx + 1];
  const int p10 = tile[ty * kTileDim + tx - 1];
  const int p12 = tile[ty * kTileDim + tx + 1];
  const int p20 = tile[(ty + 1) * kTileDim + tx - 1];
  const int p21 = tile[(ty + 1) * kTileDim + tx];
  const int p22 = tile[(ty + 1) * kTileDim + tx + 1];
  const int gx = (p02 + 2 * p12 + p22) - (p00 + 2 * p10 + p20);
  const int gy = (p20 + 2 * p21 + p22) - (p00 + 2 * p01 + p02);
  out[y * width + x] = SobelOutput(gx, gy, threshold);
}

// Each block builds a private histogram in shared memory (cheap shared-memory
// atomics) and merges it into the global histogram once at the end.
__global__ void HistogramKernel(const uint8_t* in, unsigned int* histogram,
                                int num_pixels) {
  __shared__ unsigned int local[kNumBins];
  for (int i = threadIdx.x; i < kNumBins; i += blockDim.x) {
    local[i] = 0;
  }
  __syncthreads();

  const int stride = blockDim.x * gridDim.x;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < num_pixels;
       i += stride) {
    atomicAdd(&local[in[i]], 1u);
  }
  __syncthreads();

  for (int i = threadIdx.x; i < kNumBins; i += blockDim.x) {
    if (local[i] > 0) {
      atomicAdd(&histogram[i], local[i]);
    }
  }
}

// Single block of kNumBins threads: Hillis-Steele inclusive scan of the
// histogram gives the CDF, then each thread writes one LUT entry.
__global__ void BuildLutKernel(const unsigned int* histogram, uint8_t* lut,
                               unsigned int total) {
  __shared__ unsigned int cdf[kNumBins];
  __shared__ unsigned int cdf_min;
  const int t = threadIdx.x;
  const unsigned int count = histogram[t];
  cdf[t] = count;
  if (t == 0) {
    cdf_min = 0xFFFFFFFFu;
  }
  __syncthreads();

  for (int offset = 1; offset < kNumBins; offset <<= 1) {
    const unsigned int addend = (t >= offset) ? cdf[t - offset] : 0u;
    __syncthreads();
    cdf[t] += addend;
    __syncthreads();
  }

  // The CDF is non-decreasing, so its minimum over non-empty bins is the
  // value at the first non-empty bin.
  if (count > 0) {
    atomicMin(&cdf_min, cdf[t]);
  }
  __syncthreads();
  lut[t] = EqualizedValue(t, cdf[t], cdf_min, total);
}

__global__ void ApplyLutKernel(const uint8_t* in, uint8_t* out,
                               const uint8_t* lut, int num_pixels) {
  __shared__ uint8_t local_lut[kNumBins];
  for (int i = threadIdx.x; i < kNumBins; i += blockDim.x) {
    local_lut[i] = lut[i];
  }
  __syncthreads();

  const int stride = blockDim.x * gridDim.x;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < num_pixels;
       i += stride) {
    out[i] = local_lut[in[i]];
  }
}

int GridBlocks(int num_pixels) {
  return std::min((num_pixels + kThreads - 1) / kThreads, kMaxBlocks);
}

}  // namespace

void LaunchBlurNaive(const uint8_t* d_in, uint8_t* d_out, int width, int height,
                     cudaStream_t stream) {
  BlurNaiveKernel<<<GridShape(width, height), BlockShape(), 0, stream>>>(
      d_in, d_out, width, height);
  CUDA_CHECK(cudaGetLastError());
}

void LaunchBlurTiled(const uint8_t* d_in, uint8_t* d_out, int width, int height,
                     cudaStream_t stream) {
  BlurTiledKernel<<<GridShape(width, height), BlockShape(), 0, stream>>>(
      d_in, d_out, width, height);
  CUDA_CHECK(cudaGetLastError());
}

void LaunchSobel(const uint8_t* d_in, uint8_t* d_out, int width, int height,
                 int threshold, cudaStream_t stream) {
  SobelKernel<<<GridShape(width, height), BlockShape(), 0, stream>>>(
      d_in, d_out, width, height, threshold);
  CUDA_CHECK(cudaGetLastError());
}

void LaunchEqualize(const uint8_t* d_in, uint8_t* d_out,
                    unsigned int* d_histogram, uint8_t* d_lut, int width,
                    int height, cudaStream_t stream) {
  const int num_pixels = width * height;
  CUDA_CHECK(
      cudaMemsetAsync(d_histogram, 0, kNumBins * sizeof(unsigned int), stream));
  HistogramKernel<<<GridBlocks(num_pixels), kThreads, 0, stream>>>(
      d_in, d_histogram, num_pixels);
  BuildLutKernel<<<1, kNumBins, 0, stream>>>(
      d_histogram, d_lut, static_cast<unsigned int>(num_pixels));
  ApplyLutKernel<<<GridBlocks(num_pixels), kThreads, 0, stream>>>(
      d_in, d_out, d_lut, num_pixels);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace capstone
