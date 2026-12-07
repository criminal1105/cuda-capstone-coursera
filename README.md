# Project Description

## Purpose

Image-processing workloads are a good match for GPUs, but real systems rarely process one image: they process large batches of images, such as camera frames, medical scans, and datasets for machine learning. This project builds a batch pipeline that runs three classic operations on multiple images in one execution and measures what makes it fast on a laptop GPU (NVIDIA GTX 1650 Mobile).

Per image, the pipeline produces:

1. A **5x5 Gaussian-blurred** image.
2. A **Sobel edge map** computed from the blurred image (blur first to reduce noise, as in the first stages of Canny edge detection).
3. A **histogram-equalized** version of the original image (contrast enhancement).

## Algorithms and Kernels

| Step | Kernel | Idea |
|---|---|---|
| Blur | `BlurNaiveKernel` | One thread per pixel, 25 global-memory reads each |
| Blur | `BlurTiledKernel` | 16x16 block loads a 20x20 tile into shared memory; weights in constant memory |
| Edges | `SobelKernel` | 18x18 shared tile; magnitude ≈ \|gx\| + \|gy\|, clamped to 255 |
| Histogram | `HistogramKernel` | Per-block shared-memory histogram, one merge per block into global memory |
| CDF/LUT | `BuildLutKernel` | One 256-thread block, Hillis-Steele inclusive scan, shared-memory min reduction for `cdf_min` |
| Apply | `ApplyLutKernel` | Grid-stride loop, LUT copied into shared memory |

**Batch execution:** Images are distributed round-robin over N CUDA streams. Each stream owns pinned host buffers and device buffers so `cudaMemcpyAsync` transfers can overlap with kernels from other streams. CUDA events time each image (latency, including copies), while a host clock measures the whole batch.

**Correctness:** All arithmetic is integer (binomial weights summing to 256, |gx|+|gy| gradient, integer LUT formula) and shared between the CPU reference and the GPU through `src/common.h`. The program compares GPU and CPU results pixel by pixel for the first `--verify` images and reports the number of mismatches. The CPU reference itself has unit tests (`make test`).

## Data

- 100 synthetic 512x512 images (gradients, circles, rectangles, noise; half are deliberately low-contrast so equalization is visible), processed in a single run.
- 4 synthetic 4096x4096 images (16.7 MP each), processed in a single run.
- Any real photo can be used via `tools/convert_to_pgm.py` (for example, the USC-SIPI database).

## Results

All measurements below were collected on an NVIDIA GeForce GTX 1650 Laptop GPU with CUDA Toolkit 13.4.

| Measurement | Value |
|---|---|
| 100 x 512x512 images, GPU batch time (4 streams) | 36.07 ms (2772.2 images/s) |
| Same batch, single-thread CPU baseline | 1223.63 ms |
| GPU speed-up over CPU | 33.9x |
| 4 x 4096x4096 images, GPU batch time (2 streams) | 154.19 ms (25.9 images/s) |
| Large batch throughput | 435.2 MP/s |
| Large batch CPU baseline | 3354.77 ms |
| Large batch GPU speed-up over CPU | 21.8x |
| Naive vs tiled blur kernel (4096x4096) | 2.1430 ms vs 1.6344 ms (1.31x) |
| Stream sweep: 1 / 2 / 4 / 8 streams | 53.16 / 31.59 / 33.58 / 34.56 ms |
| GPU-vs-CPU mismatching pixels | 0 |

**Verification:** The small-batch run verified 8 images, and the large-batch run verified 1 image. Both passed verification with zero mismatches across blur, edge detection, and histogram equalization.

**Benchmark observations:**

- The tiled blur kernel was approximately 1.31x faster than the naive global-memory implementation.
- Two streams gave the best result in the stream-count sweep. Increasing the stream count beyond two did not improve throughput in this experiment.
- The initial 4-stream small-batch run and the separate stream-sweep measurement were independent runs, so their timings differ slightly.

## Lessons Learned

- **A unit test caught a real bug before the GPU ever ran.** My first version normalised the blur with a 16-bit shift, but the 2-D binomial weights sum to 256 (16 x 16), not 65536. A bright constant image came out dark in the CPU unit test. The fix was an 8-bit shift. Having a CPU reference with tests made this a quick fix instead of a confusing GPU debugging session.
- **Memory traffic matters more than arithmetic.** The blur performs relatively little arithmetic per pixel; shared-memory tiling reduces the cost of repeatedly reading overlapping image regions from global memory. The benchmark showed a 1.31x speed-up for the tiled implementation.
- **Halo handling is the tricky part of tiling.** Threads load more pixels than they compute, so the tile loader needs a strided loop and border clamping.
- **Histogram atomics:** Contention on 256 global counters is expensive; privatising the histogram per block moves the contention to fast shared memory.
- **More streams do not always mean better performance.** Two streams performed best in the measured sweep. Beyond that, additional streams did not improve throughput and were slightly slower in this experiment.
- **Per-image latency is not kernel time.** The CUDA-event latency in the CSV includes copies and waiting behind other streams, so total batch time is the more honest throughput number.
- **Correctness validation matters.** Comparing GPU output against a CPU reference confirmed that the optimised kernels produced identical results for all sampled verification images.

## Next Steps

- Separable blur (two 1-D passes) and compare against the 2-D tile.
- Full Canny (non-maximum suppression + hysteresis).
- Replace the hand-written kernels with NPP / cuDNN calls and compare.
- Process colour images and video frames.
