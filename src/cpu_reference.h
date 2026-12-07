// Single-threaded CPU implementation of the pipeline. It is used to verify
// the GPU results pixel-for-pixel and as the baseline for speed-up numbers.

#ifndef SRC_CPU_REFERENCE_H_
#define SRC_CPU_REFERENCE_H_

#include "src/image.h"

namespace capstone {

// 5x5 Gaussian blur with clamp-to-edge borders.
void BlurCpu(const Image& input, Image* output);

// 3x3 Sobel edge detector with clamp-to-edge borders. See SobelOutput().
void SobelCpu(const Image& input, int threshold, Image* output);

// Global histogram equalisation.
void EqualizeCpu(const Image& input, Image* output);

// Number of pixels that differ between two images of identical size.
// Returns the full pixel count if the sizes differ.
size_t CountMismatches(const Image& a, const Image& b);

}  // namespace capstone

#endif  // SRC_CPU_REFERENCE_H_
