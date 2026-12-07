#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

#include "src/batch_processor.h"
#include "src/common.h"
#include "src/cpu_reference.h"
#include "src/cuda_utils.h"
#include "src/gpu_kernels.h"
#include "src/image.h"

namespace capstone {
namespace {

// Everything one CUDA stream needs to process one image at a time. Host
// buffers are pinned so cudaMemcpyAsync can overlap with kernel execution.
struct Slot {
  cudaStream_t stream = nullptr;
  cudaEvent_t start = nullptr;
  cudaEvent_t stop = nullptr;
  uint8_t* h_in = nullptr;
  uint8_t* h_blur = nullptr;
  uint8_t* h_edges = nullptr;
  uint8_t* h_equalized = nullptr;
  uint8_t* d_in = nullptr;
  uint8_t* d_blur = nullptr;
  uint8_t* d_edges = nullptr;
  uint8_t* d_equalized = nullptr;
  uint8_t* d_lut = nullptr;
  unsigned int* d_histogram = nullptr;
  int pending = -1;  // Index of the image currently in flight, or -1.
};

struct ImageRecord {
  std::string name;
  int width = 0;
  int height = 0;
  float gpu_ms = 0.0f;
  double edge_mean = 0.0;
};

struct KeptOutputs {
  Image blur;
  Image edges;
  Image equalized;
};

void AllocateSlot(Slot* slot, size_t max_pixels) {
  CUDA_CHECK(cudaStreamCreate(&slot->stream));
  CUDA_CHECK(cudaEventCreate(&slot->start));
  CUDA_CHECK(cudaEventCreate(&slot->stop));
  uint8_t** host_buffers[] = {&slot->h_in, &slot->h_blur, &slot->h_edges,
                              &slot->h_equalized};
  for (int i = 0; i < 4; ++i) {
    CUDA_CHECK(
        cudaMallocHost(reinterpret_cast<void**>(host_buffers[i]), max_pixels));
  }
  uint8_t** device_buffers[] = {&slot->d_in, &slot->d_blur, &slot->d_edges,
                                &slot->d_equalized};
  for (int i = 0; i < 4; ++i) {
    CUDA_CHECK(
        cudaMalloc(reinterpret_cast<void**>(device_buffers[i]), max_pixels));
  }
  CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&slot->d_lut), kNumBins));
  CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&slot->d_histogram),
                        kNumBins * sizeof(unsigned int)));
}

void FreeSlot(Slot* slot) {
  uint8_t* host_buffers[] = {slot->h_in, slot->h_blur, slot->h_edges,
                             slot->h_equalized};
  for (int i = 0; i < 4; ++i) {
    CUDA_CHECK(cudaFreeHost(host_buffers[i]));
  }
  uint8_t* device_buffers[] = {slot->d_in, slot->d_blur, slot->d_edges,
                               slot->d_equalized, slot->d_lut};
  for (int i = 0; i < 5; ++i) {
    CUDA_CHECK(cudaFree(device_buffers[i]));
  }
  CUDA_CHECK(cudaFree(slot->d_histogram));
  CUDA_CHECK(cudaEventDestroy(slot->start));
  CUDA_CHECK(cudaEventDestroy(slot->stop));
  CUDA_CHECK(cudaStreamDestroy(slot->stream));
}

void PrintDeviceInfo() {
  int device = 0;
  CUDA_CHECK(cudaGetDevice(&device));
  cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
  std::printf(
      "GPU: %s (compute capability %d.%d, %d SMs, %.1f GiB)\n", prop.name,
      prop.major, prop.minor, prop.multiProcessorCount,
      static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0));
}

// Enqueues the full pipeline for one image on the slot's stream.
void Submit(const Image& image, int index, bool use_naive_blur,
            int edge_threshold, Slot* slot) {
  const size_t bytes = image.size();
  std::memcpy(slot->h_in, image.pixels.data(), bytes);
  CUDA_CHECK(cudaEventRecord(slot->start, slot->stream));
  CUDA_CHECK(cudaMemcpyAsync(slot->d_in, slot->h_in, bytes,
                             cudaMemcpyHostToDevice, slot->stream));
  if (use_naive_blur) {
    LaunchBlurNaive(slot->d_in, slot->d_blur, image.width, image.height,
                    slot->stream);
  } else {
    LaunchBlurTiled(slot->d_in, slot->d_blur, image.width, image.height,
                    slot->stream);
  }
  LaunchSobel(slot->d_blur, slot->d_edges, image.width, image.height,
              edge_threshold, slot->stream);
  LaunchEqualize(slot->d_in, slot->d_equalized, slot->d_histogram, slot->d_lut,
                 image.width, image.height, slot->stream);
  CUDA_CHECK(cudaMemcpyAsync(slot->h_blur, slot->d_blur, bytes,
                             cudaMemcpyDeviceToHost, slot->stream));
  CUDA_CHECK(cudaMemcpyAsync(slot->h_edges, slot->d_edges, bytes,
                             cudaMemcpyDeviceToHost, slot->stream));
  CUDA_CHECK(cudaMemcpyAsync(slot->h_equalized, slot->d_equalized, bytes,
                             cudaMemcpyDeviceToHost, slot->stream));
  CUDA_CHECK(cudaEventRecord(slot->stop, slot->stream));
  slot->pending = index;
}

Image MakeImage(int width, int height, const uint8_t* pixels) {
  Image image;
  image.width = width;
  image.height = height;
  image.pixels.assign(pixels, pixels + static_cast<size_t>(width) * height);
  return image;
}

void RunCpuPipeline(const Image& image, int edge_threshold, Image* blur,
                    Image* edges, Image* equalized) {
  BlurCpu(image, blur);
  SobelCpu(*blur, edge_threshold, edges);
  EqualizeCpu(image, equalized);
}

bool WriteCsv(const std::string& path,
              const std::vector<ImageRecord>& records) {
  const std::filesystem::path parent =
      std::filesystem::path(path).parent_path();
  if (!parent.empty()) {
    std::filesystem::create_directories(parent);
  }
  std::FILE* file = std::fopen(path.c_str(), "w");
  if (file == nullptr) {
    return false;
  }
  std::fprintf(file, "image,width,height,gpu_latency_ms,edge_mean\n");
  for (size_t i = 0; i < records.size(); ++i) {
    std::fprintf(file, "%s,%d,%d,%.4f,%.4f\n", records[i].name.c_str(),
                 records[i].width, records[i].height, records[i].gpu_ms,
                 records[i].edge_mean);
  }
  std::fclose(file);
  return true;
}

}  // namespace

int RunBatch(const BatchOptions& options) {
  const std::vector<std::string> files = ListPgmFiles(options.input_dir);
  if (files.empty()) {
    std::fprintf(stderr, "No .pgm files found in '%s'.\n",
                 options.input_dir.c_str());
    return 1;
  }

  std::vector<Image> images;
  std::vector<std::string> names;
  size_t max_pixels = 0;
  double total_megapixels = 0.0;
  for (size_t i = 0; i < files.size(); ++i) {
    Image image;
    if (!ReadPgm(files[i], &image)) {
      std::fprintf(stderr, "Skipping unreadable file: %s\n", files[i].c_str());
      continue;
    }
    max_pixels = std::max(max_pixels, image.size());
    total_megapixels += static_cast<double>(image.size()) / 1.0e6;
    names.push_back(FileStem(files[i]));
    images.push_back(std::move(image));
  }
  if (images.empty()) {
    std::fprintf(stderr, "No readable images.\n");
    return 1;
  }

  PrintDeviceInfo();
  CUDA_CHECK(cudaFree(nullptr));  // Create the CUDA context before timing.

  const int num_streams = std::max(1, options.num_streams);
  std::printf("Images: %zu  (%.1f MP total, largest %zu pixels)\n",
              images.size(), total_megapixels, max_pixels);
  std::printf("Streams: %d  Blur kernel: %s  Edge threshold: %d\n", num_streams,
              options.use_naive_blur ? "naive" : "tiled",
              options.edge_threshold);

  std::vector<Slot> slots(num_streams);
  for (size_t s = 0; s < slots.size(); ++s) {
    AllocateSlot(&slots[s], max_pixels);
  }

  const size_t keep_count = std::min(
      images.size(),
      static_cast<size_t>(std::max(options.save_limit, options.verify_count)));
  std::vector<KeptOutputs> kept(keep_count);
  std::vector<ImageRecord> records(images.size());

  // Waits for a slot's in-flight image and harvests its results.
  auto finish = [&](Slot* slot) {
    CUDA_CHECK(cudaEventSynchronize(slot->stop));
    const size_t index = static_cast<size_t>(slot->pending);
    const Image& image = images[index];
    ImageRecord* record = &records[index];
    CUDA_CHECK(cudaEventElapsedTime(&record->gpu_ms, slot->start, slot->stop));
    record->name = names[index];
    record->width = image.width;
    record->height = image.height;
    double edge_sum = 0.0;
    for (size_t p = 0; p < image.size(); ++p) {
      edge_sum += slot->h_edges[p];
    }
    record->edge_mean = edge_sum / static_cast<double>(image.size());
    if (index < keep_count) {
      kept[index].blur = MakeImage(image.width, image.height, slot->h_blur);
      kept[index].edges = MakeImage(image.width, image.height, slot->h_edges);
      kept[index].equalized =
          MakeImage(image.width, image.height, slot->h_equalized);
    }
    slot->pending = -1;
  };

  // ---- Timed region: host->device copy, kernels, device->host copy. ----
  const std::chrono::steady_clock::time_point wall_start =
      std::chrono::steady_clock::now();
  for (size_t i = 0; i < images.size(); ++i) {
    Slot* slot = &slots[i % slots.size()];
    if (slot->pending >= 0) {
      finish(slot);
    }
    Submit(images[i], static_cast<int>(i), options.use_naive_blur,
           options.edge_threshold, slot);
  }
  for (size_t s = 0; s < slots.size(); ++s) {
    if (slots[s].pending >= 0) {
      finish(&slots[s]);
    }
  }
  const std::chrono::steady_clock::time_point wall_stop =
      std::chrono::steady_clock::now();
  const double gpu_wall_ms =
      std::chrono::duration<double, std::milli>(wall_stop - wall_start).count();

  std::printf("\n=== GPU batch result ===\n");
  std::printf("Processed %zu images in %.2f ms  (%.1f images/s, %.1f MP/s)\n",
              images.size(), gpu_wall_ms,
              1000.0 * static_cast<double>(images.size()) / gpu_wall_ms,
              1000.0 * total_megapixels / gpu_wall_ms);

  // ---- Verification against the CPU reference (not timed). ----
  int mismatching_images = 0;
  const size_t verify_count =
      std::min(keep_count, static_cast<size_t>(options.verify_count));
  for (size_t i = 0; i < verify_count; ++i) {
    Image blur_ref;
    Image edges_ref;
    Image equalized_ref;
    RunCpuPipeline(images[i], options.edge_threshold, &blur_ref, &edges_ref,
                   &equalized_ref);
    const size_t blur_bad = CountMismatches(kept[i].blur, blur_ref);
    const size_t edges_bad = CountMismatches(kept[i].edges, edges_ref);
    const size_t equalized_bad =
        CountMismatches(kept[i].equalized, equalized_ref);
    std::printf(
        "verify %-24s blur: %zu  edges: %zu  equalized: %zu mismatching px\n",
        names[i].c_str(), blur_bad, edges_bad, equalized_bad);
    if (blur_bad + edges_bad + equalized_bad > 0) {
      ++mismatching_images;
    }
  }
  if (verify_count > 0) {
    std::printf("Verification: %s (%zu images checked)\n",
                mismatching_images == 0 ? "PASS" : "FAIL", verify_count);
  }

  // ---- Optional CPU baseline over the full batch. ----
  if (options.cpu_baseline) {
    const std::chrono::steady_clock::time_point cpu_start =
        std::chrono::steady_clock::now();
    for (size_t i = 0; i < images.size(); ++i) {
      Image blur;
      Image edges;
      Image equalized;
      RunCpuPipeline(images[i], options.edge_threshold, &blur, &edges,
                     &equalized);
    }
    const double cpu_ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - cpu_start)
                              .count();
    std::printf("CPU baseline (1 thread): %.2f ms  ->  GPU speed-up %.1fx\n",
                cpu_ms, cpu_ms / gpu_wall_ms);
  }

  // ---- Write outputs and the per-image CSV. ----
  const size_t save_count = std::min(
      keep_count, static_cast<size_t>(std::max(0, options.save_limit)));
  if (save_count > 0) {
    std::filesystem::create_directories(options.output_dir);
  }
  for (size_t i = 0; i < save_count; ++i) {
    const std::string base = options.output_dir + "/" + names[i];
    WritePgm(base + "_blur.pgm", kept[i].blur);
    WritePgm(base + "_edges.pgm", kept[i].edges);
    WritePgm(base + "_equalized.pgm", kept[i].equalized);
  }
  std::printf("Saved %zu result sets to '%s'\n", save_count,
              options.output_dir.c_str());
  if (WriteCsv(options.csv_path, records)) {
    std::printf("Per-image timings written to '%s'\n",
                options.csv_path.c_str());
  } else {
    std::fprintf(stderr, "Could not write '%s'\n", options.csv_path.c_str());
  }

  for (size_t s = 0; s < slots.size(); ++s) {
    FreeSlot(&slots[s]);
  }
  return mismatching_images == 0 ? 0 : 2;
}

int RunKernelBenchmark(const std::string& input_dir, int iterations) {
  const std::vector<std::string> files = ListPgmFiles(input_dir);
  Image largest;
  for (size_t i = 0; i < files.size(); ++i) {
    Image image;
    if (ReadPgm(files[i], &image) && image.size() > largest.size()) {
      largest = std::move(image);
    }
  }
  if (largest.size() == 0) {
    std::fprintf(stderr, "No readable images in '%s'.\n", input_dir.c_str());
    return 1;
  }
  PrintDeviceInfo();
  std::printf("Blur kernel benchmark on %dx%d image, %d launches each\n",
              largest.width, largest.height, iterations);

  uint8_t* d_in = nullptr;
  uint8_t* d_naive = nullptr;
  uint8_t* d_tiled = nullptr;
  const size_t bytes = largest.size();
  CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_in), bytes));
  CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_naive), bytes));
  CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_tiled), bytes));
  CUDA_CHECK(
      cudaMemcpy(d_in, largest.pixels.data(), bytes, cudaMemcpyHostToDevice));

  cudaEvent_t start;
  cudaEvent_t stop;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));

  float naive_ms = 0.0f;
  float tiled_ms = 0.0f;
  for (int variant = 0; variant < 2; ++variant) {
    uint8_t* d_out = variant == 0 ? d_naive : d_tiled;
    for (int i = 0; i < 10; ++i) {  // Warm-up.
      if (variant == 0) {
        LaunchBlurNaive(d_in, d_out, largest.width, largest.height, nullptr);
      } else {
        LaunchBlurTiled(d_in, d_out, largest.width, largest.height, nullptr);
      }
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < iterations; ++i) {
      if (variant == 0) {
        LaunchBlurNaive(d_in, d_out, largest.width, largest.height, nullptr);
      } else {
        LaunchBlurTiled(d_in, d_out, largest.width, largest.height, nullptr);
      }
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float total_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&total_ms, start, stop));
    (variant == 0 ? naive_ms : tiled_ms) = total_ms / iterations;
  }

  Image naive_out =
      MakeImage(largest.width, largest.height, largest.pixels.data());
  Image tiled_out = naive_out;
  CUDA_CHECK(cudaMemcpy(naive_out.pixels.data(), d_naive, bytes,
                        cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(tiled_out.pixels.data(), d_tiled, bytes,
                        cudaMemcpyDeviceToHost));
  const size_t mismatches = CountMismatches(naive_out, tiled_out);

  std::printf("naive blur (global memory): %.4f ms / launch\n", naive_ms);
  std::printf("tiled blur (shared memory): %.4f ms / launch\n", tiled_ms);
  std::printf("speed-up: %.2fx   outputs identical: %s\n", naive_ms / tiled_ms,
              mismatches == 0 ? "yes" : "NO");

  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(stop));
  CUDA_CHECK(cudaFree(d_in));
  CUDA_CHECK(cudaFree(d_naive));
  CUDA_CHECK(cudaFree(d_tiled));
  return mismatches == 0 ? 0 : 2;
}

}  // namespace capstone
