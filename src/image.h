// Minimal 8-bit greyscale image type plus binary PGM (P5) file I/O.

#ifndef SRC_IMAGE_H_
#define SRC_IMAGE_H_

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace capstone {

struct Image {
  int width = 0;
  int height = 0;
  std::vector<uint8_t> pixels;

  size_t size() const { return pixels.size(); }
};

// Reads a binary PGM (P5, maxval 255). Returns false on any parse error.
bool ReadPgm(const std::string& path, Image* image);

// Writes a binary PGM (P5, maxval 255). Returns false if the file cannot be
// written.
bool WritePgm(const std::string& path, const Image& image);

// Returns the sorted paths of all *.pgm files directly inside `directory`.
std::vector<std::string> ListPgmFiles(const std::string& directory);

// "a/b/cat.pgm" -> "cat".
std::string FileStem(const std::string& path);

}  // namespace capstone

#endif  // SRC_IMAGE_H_
