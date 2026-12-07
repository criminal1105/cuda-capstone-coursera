#!/usr/bin/env python3
"""Builds PNG figures from the pipeline's outputs for the README / slides.

Produces (in docs/figures/):
  montage.png        input | blur | edges | equalized for the first images
  timing_small.png   per-image GPU latency for the 100-image batch
  stream_sweep.png   total batch time vs number of CUDA streams (if present)

Requires Pillow and matplotlib (pip install pillow matplotlib).
"""

import csv
import glob
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

FIGURES = "docs/figures"


def make_montage(input_dir="data/input", output_dir="output", rows=3):
  stems = sorted(
      os.path.basename(p)[: -len("_blur.pgm")]
      for p in glob.glob(os.path.join(output_dir, "*_blur.pgm")))[:rows]
  if not stems:
    print("No outputs found for montage.")
    return
  fig, axes = plt.subplots(len(stems), 4, figsize=(12, 3 * len(stems)))
  if len(stems) == 1:
    axes = [axes]
  titles = ["input", "blur 5x5", "Sobel edges", "equalized"]
  for r, stem in enumerate(stems):
    paths = [
        os.path.join(input_dir, stem + ".pgm"),
        os.path.join(output_dir, stem + "_blur.pgm"),
        os.path.join(output_dir, stem + "_edges.pgm"),
        os.path.join(output_dir, stem + "_equalized.pgm"),
    ]
    for c, path in enumerate(paths):
      axes[r][c].imshow(Image.open(path), cmap="gray", vmin=0, vmax=255)
      axes[r][c].axis("off")
      if r == 0:
        axes[r][c].set_title(titles[c])
  fig.tight_layout()
  fig.savefig(os.path.join(FIGURES, "montage.png"), dpi=110)
  plt.close(fig)
  print("Wrote montage.png")


def make_timing_plot(csv_path="logs/batch_small_timings.csv"):
  if not os.path.exists(csv_path):
    return
  with open(csv_path, newline="") as f:
    values = [float(row["gpu_latency_ms"]) for row in csv.DictReader(f)]
  fig, ax = plt.subplots(figsize=(8, 3.5))
  ax.plot(values, marker=".", linewidth=1)
  ax.set_xlabel("image index")
  ax.set_ylabel("GPU latency per image (ms)")
  ax.set_title("Per-image latency, 100 x 512x512 images, 4 streams")
  fig.tight_layout()
  fig.savefig(os.path.join(FIGURES, "timing_small.png"), dpi=110)
  plt.close(fig)
  print("Wrote timing_small.png")


def make_stream_sweep(log_path="logs/execution_log.txt"):
  if not os.path.exists(log_path):
    return
  streams, millis = [], []
  current = None
  with open(log_path) as f:
    for line in f:
      m = re.match(r"-- streams=(\d+)", line)
      if m:
        current = int(m.group(1))
        continue
      m = re.match(r"Processed \d+ images in ([\d.]+) ms", line)
      if m and current is not None:
        streams.append(current)
        millis.append(float(m.group(1)))
        current = None
  if not streams:
    return
  fig, ax = plt.subplots(figsize=(5, 3.5))
  ax.bar([str(s) for s in streams], millis)
  ax.set_xlabel("CUDA streams")
  ax.set_ylabel("batch time (ms)")
  ax.set_title("Effect of stream count")
  fig.tight_layout()
  fig.savefig(os.path.join(FIGURES, "stream_sweep.png"), dpi=110)
  plt.close(fig)
  print("Wrote stream_sweep.png")


if __name__ == "__main__":
  os.makedirs(FIGURES, exist_ok=True)
  make_montage()
  make_timing_plot()
  make_stream_sweep()
