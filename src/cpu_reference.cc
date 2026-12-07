#include "src/cpu_reference.h"

#include <algorithm>

#include "src/common.h"

namespace capstone {
namespace {

constexpr int kBlurWeights[2 * kBlurRadius + 1] = {1, 4, 6, 4, 1};

void ResizeLike(const Image& input, Image* output) {
  output->width = input.width;
  output->height = input.height;
  output->pixels.assign(input.size(), 0);
}

}  // namespace

void BlurCpu(const Image& input, Image* output) {
  ResizeLike(input, output);
  for (int y = 0; y < input.height; ++y) {
    for (int x = 0; x < input.width; ++x) {
      int sum = 0;
      for (int dy = -kBlurRadius; dy <= kBlurRadius; ++dy) {
        const int yy = ClampInt(y + dy, 0, input.height - 1);
        for (int dx = -kBlurRadius; dx <= kBlurRadius; ++dx) {
          const int xx = ClampInt(x + dx, 0, input.width - 1);
          sum += kBlurWeights[dy + kBlurRadius] *
                 kBlurWeights[dx + kBlurRadius] *
                 input.pixels[yy * input.width + xx];
        }
      }
      output->pixels[y * input.width + x] =
          static_cast<uint8_t>((sum + kBlurRound) >> kBlurShift);
    }
  }
}

void SobelCpu(const Image& input, int threshold, Image* output) {
  ResizeLike(input, output);
  const int w = input.width;
  const int h = input.height;
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      int p[3][3];
      for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
          p[dy + 1][dx + 1] = input.pixels[ClampInt(y + dy, 0, h - 1) * w +
                                           ClampInt(x + dx, 0, w - 1)];
        }
      }
      const int gx =
          (p[0][2] + 2 * p[1][2] + p[2][2]) - (p[0][0] + 2 * p[1][0] + p[2][0]);
      const int gy =
          (p[2][0] + 2 * p[2][1] + p[2][2]) - (p[0][0] + 2 * p[0][1] + p[0][2]);
      output->pixels[y * w + x] = SobelOutput(gx, gy, threshold);
    }
  }
}

void EqualizeCpu(const Image& input, Image* output) {
  ResizeLike(input, output);
  unsigned int histogram[kNumBins] = {0};
  for (size_t i = 0; i < input.size(); ++i) {
    ++histogram[input.pixels[i]];
  }
  unsigned int cdf[kNumBins];
  unsigned int running = 0;
  unsigned int cdf_min = 0;
  bool found_first = false;
  for (int bin = 0; bin < kNumBins; ++bin) {
    running += histogram[bin];
    cdf[bin] = running;
    if (!found_first && histogram[bin] > 0) {
      cdf_min = running;
      found_first = true;
    }
  }
  const unsigned int total = static_cast<unsigned int>(input.size());
  uint8_t lut[kNumBins];
  for (int bin = 0; bin < kNumBins; ++bin) {
    lut[bin] = EqualizedValue(bin, cdf[bin], cdf_min, total);
  }
  for (size_t i = 0; i < input.size(); ++i) {
    output->pixels[i] = lut[input.pixels[i]];
  }
}

size_t CountMismatches(const Image& a, const Image& b) {
  if (a.width != b.width || a.height != b.height || a.size() != b.size()) {
    return std::max(a.size(), b.size());
  }
  size_t mismatches = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    if (a.pixels[i] != b.pixels[i]) {
      ++mismatches;
    }
  }
  return mismatches;
}

}  // namespace capstone
