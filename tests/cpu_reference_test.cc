// Unit tests for the CPU reference implementation. They need no GPU and
// document the exact behaviour the CUDA kernels must reproduce.

#include "src/cpu_reference.h"

#include <cstdio>
#include <cstdlib>
#include <string>

#include "src/common.h"
#include "src/image.h"

namespace {

int g_failures = 0;

#define EXPECT_TRUE(condition)                                       \
  do {                                                               \
    if (!(condition)) {                                              \
      std::fprintf(stderr, "FAILED %s:%d: %s\n", __FILE__, __LINE__, \
                   #condition);                                      \
      ++g_failures;                                                  \
    }                                                                \
  } while (0)

#define EXPECT_EQ(actual, expected)                                        \
  do {                                                                     \
    if (!((actual) == (expected))) {                                       \
      std::fprintf(stderr, "FAILED %s:%d: %s == %s\n", __FILE__, __LINE__, \
                   #actual, #expected);                                    \
      ++g_failures;                                                        \
    }                                                                      \
  } while (0)

capstone::Image MakeConstant(int width, int height, uint8_t value) {
  capstone::Image image;
  image.width = width;
  image.height = height;
  image.pixels.assign(static_cast<size_t>(width) * height, value);
  return image;
}

void TestBlurKeepsConstantImage() {
  const capstone::Image input = MakeConstant(17, 9, 123);
  capstone::Image output;
  capstone::BlurCpu(input, &output);
  EXPECT_EQ(capstone::CountMismatches(input, output), 0);
}

void TestBlurSpreadsSinglePixel() {
  capstone::Image input = MakeConstant(9, 9, 0);
  input.pixels[4 * 9 + 4] = 255;
  capstone::Image output;
  capstone::BlurCpu(input, &output);
  // Centre weight is 6 * 6 = 36 out of 256, so 255 spreads to
  // (36 * 255 + 128) >> 8 = 36 at the centre; the neighbours get 24 (one
  // step along an axis), 16 (one step diagonally) and 6 (two steps).
  EXPECT_EQ(output.pixels[4 * 9 + 4], 36);
  EXPECT_EQ(output.pixels[4 * 9 + 5], 24);  // 6 * 4 = 24 -> 24
  EXPECT_EQ(output.pixels[5 * 9 + 5], 16);  // 4 * 4 = 16 -> 16
  EXPECT_EQ(output.pixels[4 * 9 + 6], 6);   // 6 * 1 = 6  -> 6
  EXPECT_EQ(output.pixels[4 * 9 + 7], 0);   // Outside the 5x5 support.

  // Total energy is preserved on a flat bright image (no overflow / drift).
  const capstone::Image bright = MakeConstant(9, 9, 255);
  capstone::Image bright_out;
  capstone::BlurCpu(bright, &bright_out);
  EXPECT_EQ(capstone::CountMismatches(bright, bright_out), 0);
}

void TestSobelFindsVerticalStep() {
  capstone::Image input = MakeConstant(8, 8, 0);
  for (int y = 0; y < 8; ++y) {
    for (int x = 4; x < 8; ++x) {
      input.pixels[y * 8 + x] = 100;
    }
  }
  capstone::Image edges;
  capstone::SobelCpu(input, 0, &edges);
  // gx = 4 * 100 = 400 next to the step -> clamped to 255.
  EXPECT_EQ(edges.pixels[3 * 8 + 3], 255);
  EXPECT_EQ(edges.pixels[3 * 8 + 4], 255);
  EXPECT_EQ(edges.pixels[3 * 8 + 0], 0);
  EXPECT_EQ(edges.pixels[3 * 8 + 7], 0);
}

void TestSobelThresholdBinarises() {
  capstone::Image input = MakeConstant(8, 8, 0);
  for (int y = 0; y < 8; ++y) {
    for (int x = 4; x < 8; ++x) {
      input.pixels[y * 8 + x] = 40;
    }
  }
  capstone::Image edges;
  capstone::SobelCpu(input, 100, &edges);
  for (size_t i = 0; i < edges.size(); ++i) {
    EXPECT_TRUE(edges.pixels[i] == 0 || edges.pixels[i] == 255);
  }
}

void TestEqualizeStretchesTwoLevels() {
  capstone::Image input = MakeConstant(4, 4, 100);
  for (int i = 8; i < 16; ++i) {
    input.pixels[i] = 110;
  }
  capstone::Image output;
  capstone::EqualizeCpu(input, &output);
  EXPECT_EQ(output.pixels[0], 0);
  EXPECT_EQ(output.pixels[15], 255);
}

void TestEqualizeKeepsConstantImage() {
  const capstone::Image input = MakeConstant(5, 5, 77);
  capstone::Image output;
  capstone::EqualizeCpu(input, &output);
  EXPECT_EQ(capstone::CountMismatches(input, output), 0);
}

void TestPgmRoundTrip() {
  capstone::Image input = MakeConstant(6, 3, 0);
  for (size_t i = 0; i < input.size(); ++i) {
    input.pixels[i] = static_cast<uint8_t>(i * 13);
  }
  const std::string path = "pgm_round_trip_test.pgm";
  EXPECT_TRUE(capstone::WritePgm(path, input));
  capstone::Image loaded;
  EXPECT_TRUE(capstone::ReadPgm(path, &loaded));
  EXPECT_TRUE(loaded.width == 6 && loaded.height == 3);
  EXPECT_EQ(capstone::CountMismatches(input, loaded), 0);
  std::remove(path.c_str());
}

}  // namespace

int main() {
  TestBlurKeepsConstantImage();
  TestBlurSpreadsSinglePixel();
  TestSobelFindsVerticalStep();
  TestSobelThresholdBinarises();
  TestEqualizeStretchesTwoLevels();
  TestEqualizeKeepsConstantImage();
  TestPgmRoundTrip();
  if (g_failures == 0) {
    std::printf("All CPU reference tests passed.\n");
    return 0;
  }
  std::fprintf(stderr, "%d check(s) failed.\n", g_failures);
  return 1;
}
