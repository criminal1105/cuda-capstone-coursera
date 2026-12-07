# Project Description

## Purpose

Image-processing workloads are a good match for GPUs, but real systems rarely
process one image: they process thousands (camera frames, medical scans,
datasets for machine learning). This project builds a small batch pipeline that
runs three classic operations on many images in one execution and measures
what actually makes it fast on a laptop GPU (GTX 1650 Mobile).

Per image the pipeline produces:

1. a **5x5 Gaussian-blurred** image,
2. a **Sobel edge map** computed from the blurred image (blur first to reduce
   noise, as in the first stages of Canny edge detection),
3. a **histogram-equalized** version of the original (contrast enhancement).

## Algorithms and kernels

| Step | Kernel | Idea |
|---|---|---|
| Blur | `BlurNaiveKernel` | One thread per pixel, 25 global-memory reads each |
| Blur | `BlurTiledKernel` | 16x16 block loads a 20x20 tile into shared memory; weights in constant memory |
| Edges | `SobelKernel` | 18x18 shared tile; magnitude ≈ \|gx\| + \|gy\|, clamped to 255 |
| Histogram | `HistogramKernel` | Per-block shared-memory histogram, one merge per block into global memory |
| CDF/LUT | `BuildLutKernel` | One 256-thread block, Hillis-Steele inclusive scan, shared-memory min reduction for `cdf_min` |
| Apply | `ApplyLutKernel` | Grid-stride loop, LUT copied into shared memory |

**Batch execution:** images are distributed round-robin over N CUDA streams.
Each stream owns pinned host buffers and device buffers so `cudaMemcpyAsync`
transfers overlap with kernels from other streams. CUDA events time each image
(latency, including copies) and a host clock times the whole batch.

**Correctness:** all arithmetic is integer (binomial weights summing to 256,
|gx|+|gy| gradient, integer LUT formula) and shared between the CPU reference and the
GPU through `src/common.h`. The program compares GPU and CPU results pixel by
pixel for the first `--verify` images and reports the number of mismatches.
The CPU reference itself has unit tests (`make test`).

## Data

* 100 synthetic 512x512 images (gradients, circles, rectangles, noise; half are
  deliberately low-contrast so equalization is visible), processed in a single run.
* 4 synthetic 4096x4096 images (16.7 MP each), processed in a single run.
* Any real photo can be used via `tools/convert_to_pgm.py`
  (for example the USC-SIPI database).

## Results

Fill in these numbers from `logs/execution_log.txt` after running `./run.sh`
on your machine.

| Measurement | Value |
|---|---|
| 100 x 512x512 images, GPU batch time (4 streams) | _ ms (_ images/s) |
| Same batch, single-thread CPU baseline | _ ms |
| GPU speed-up over CPU | _ x |
| 4 x 4096x4096 images, GPU batch time | _ ms |
| Naive vs tiled blur kernel (4096x4096) | _ ms vs _ ms (_ x) |
| Stream sweep 1 / 2 / 4 / 8 streams | _ / _ / _ / _ ms |
| GPU-vs-CPU mismatching pixels | 0 |

## Lessons learned (edit with what you actually observed)

* **A unit test caught a real bug before the GPU ever ran.** My first version
  normalised the blur with a 16-bit shift, but the 2-D binomial weights sum to
  256 (16 x 16), not 65536. A bright constant image came out dark in the CPU
  unit test. The fix was an 8-bit shift. Having a CPU reference with tests made
  this a two-minute fix instead of a confusing GPU debugging session.
* **Memory traffic matters more than arithmetic.** The blur is tiny arithmetic
  per pixel; the shared-memory tiling attacks the real cost (global reads).
* **Halo handling is the tricky part of tiling.** Threads load more pixels than
  they compute, so the tile loader needs a strided loop and border clamping.
* **Histogram atomics:** contention on 256 global counters is bad; privatising
  the histogram per block moves the contention to fast shared memory.
* **Streams help only when there is something to overlap.** With pinned memory,
  more streams hide copy time, but beyond a few streams the GPU is already busy
  and returns diminish (see the stream sweep).
* **Per-image latency is not kernel time.** The CUDA-event latency in the CSV
  includes copies and waiting behind other streams, so total batch time is the
  more honest throughput number.

## Next steps

* Separable blur (two 1-D passes) and compare against the 2-D tile.
* Full Canny (non-maximum suppression + hysteresis).
* Replace the hand-written kernels with NPP / cuDNN calls and compare.
* Process colour images and video frames.
