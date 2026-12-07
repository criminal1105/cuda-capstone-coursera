// Shared constants and tiny helper functions that are compiled for both the
// CPU reference implementation and the CUDA kernels. Sharing the exact same
// integer arithmetic is what lets the GPU output match the CPU output
// bit-for-bit.

#ifndef SRC_COMMON_H_
#define SRC_COMMON_H_

#include <cstdint>

#ifdef __CUDACC__
#define CAPSTONE_HOST_DEVICE __host__ __device__
#else
#define CAPSTONE_HOST_DEVICE
#endif

namespace capstone {

// 5x5 Gaussian approximation built from the binomial row {1, 4, 6, 4, 1}.
// The 1-D weights sum to 16, so the 2-D weights sum to 16 * 16 = 256 and
// normalising is an 8-bit shift (with rounding).
constexpr int kBlurRadius = 2;
constexpr int kBlurShift = 8;
constexpr int kBlurRound = 1 << (kBlurShift - 1);

// Number of grey levels in an 8-bit image.
constexpr int kNumBins = 256;

CAPSTONE_HOST_DEVICE inline int ClampInt(int value, int low, int high) {
  return value < low ? low : (value > high ? high : value);
}

// Sobel gradient magnitude approximated as |gx| + |gy| and clamped to 8 bits.
// If threshold > 0 the result is binarised to 0 / 255.
CAPSTONE_HOST_DEVICE inline uint8_t SobelOutput(int gx, int gy, int threshold) {
  const int abs_gx = gx < 0 ? -gx : gx;
  const int abs_gy = gy < 0 ? -gy : gy;
  int magnitude = abs_gx + abs_gy;
  if (magnitude > 255) {
    magnitude = 255;
  }
  if (threshold > 0) {
    return magnitude >= threshold ? 255 : 0;
  }
  return static_cast<uint8_t>(magnitude);
}

// Histogram-equalisation look-up-table entry for grey level `bin`.
//   cdf     : cumulative pixel count up to and including `bin`
//   cdf_min : cumulative count at the first non-empty bin
//   total   : total pixel count
// A constant image (total == cdf_min) maps to itself.
CAPSTONE_HOST_DEVICE inline uint8_t EqualizedValue(int bin, unsigned int cdf,
                                                   unsigned int cdf_min,
                                                   unsigned int total) {
  const unsigned int denominator = total - cdf_min;
  if (denominator == 0) {
    return static_cast<uint8_t>(bin);
  }
  if (cdf <= cdf_min) {
    return 0;
  }
  const uint64_t numerator =
      static_cast<uint64_t>(cdf - cdf_min) * 255 + denominator / 2;
  return static_cast<uint8_t>(numerator / denominator);
}

}  // namespace capstone

#endif  // SRC_COMMON_H_
