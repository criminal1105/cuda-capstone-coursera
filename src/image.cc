#include "src/image.h"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace capstone {
namespace {

// Skips whitespace and '#' comment lines in a PGM header.
void SkipWhitespaceAndComments(std::ifstream* file) {
  while (true) {
    const int next = file->peek();
    if (next == EOF) {
      return;
    }
    if (std::isspace(next)) {
      file->get();
    } else if (next == '#') {
      std::string ignored;
      std::getline(*file, ignored);
    } else {
      return;
    }
  }
}

}  // namespace

bool ReadPgm(const std::string& path, Image* image) {
  std::ifstream file(path, std::ios::binary);
  if (!file) {
    return false;
  }
  std::string magic;
  file >> magic;
  if (magic != "P5") {
    return false;
  }
  int header[3] = {0, 0, 0};  // width, height, maxval
  for (int i = 0; i < 3; ++i) {
    SkipWhitespaceAndComments(&file);
    if (!(file >> header[i])) {
      return false;
    }
  }
  file.get();  // Exactly one whitespace byte separates header and pixels.
  if (header[0] <= 0 || header[1] <= 0 || header[2] != 255) {
    return false;
  }
  image->width = header[0];
  image->height = header[1];
  image->pixels.resize(static_cast<size_t>(header[0]) * header[1]);
  file.read(reinterpret_cast<char*>(image->pixels.data()),
            static_cast<std::streamsize>(image->pixels.size()));
  return static_cast<size_t>(file.gcount()) == image->pixels.size();
}

bool WritePgm(const std::string& path, const Image& image) {
  std::ofstream file(path, std::ios::binary);
  if (!file) {
    return false;
  }
  file << "P5\n" << image.width << " " << image.height << "\n255\n";
  file.write(reinterpret_cast<const char*>(image.pixels.data()),
             static_cast<std::streamsize>(image.pixels.size()));
  return static_cast<bool>(file);
}

std::vector<std::string> ListPgmFiles(const std::string& directory) {
  std::vector<std::string> files;
  std::error_code error;
  std::filesystem::directory_iterator it(directory, error);
  if (error) {
    return files;
  }
  for (const std::filesystem::directory_entry& entry : it) {
    if (entry.is_regular_file() && entry.path().extension() == ".pgm") {
      files.push_back(entry.path().string());
    }
  }
  std::sort(files.begin(), files.end());
  return files;
}

std::string FileStem(const std::string& path) {
  return std::filesystem::path(path).stem().string();
}

}  // namespace capstone
