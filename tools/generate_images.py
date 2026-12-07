#!/usr/bin/env python3
"""Generates synthetic 8-bit greyscale test images as binary PGM (P5) files.

Each image mixes smooth background gradients, random circles and rectangles
(strong edges for the Sobel stage) and mild noise. Half of the images are
squeezed into a narrow intensity range so histogram equalisation has an
obvious visible effect.

Usage:
  python3 tools/generate_images.py --count 100 --size 512 --out data/input
"""

import argparse
import os

import numpy as np


def make_image(size: int, rng: np.random.Generator, low_contrast: bool):
  ys, xs = np.mgrid[0:size, 0:size].astype(np.float32)
  img = np.zeros((size, size), dtype=np.float32)

  # Smooth background: a few random sinusoids.
  for _ in range(3):
    fx, fy = rng.uniform(0.5, 4.0, size=2) * 2.0 * np.pi / size
    phase = rng.uniform(0, 2 * np.pi)
    img += rng.uniform(20, 60) * np.sin(fx * xs + fy * ys + phase)

  # Random filled circles.
  for _ in range(rng.integers(4, 9)):
    cx, cy = rng.uniform(0, size, size=2)
    radius = rng.uniform(size * 0.03, size * 0.15)
    mask = (xs - cx) ** 2 + (ys - cy) ** 2 < radius**2
    img[mask] += rng.uniform(-90, 90)

  # Random rectangles.
  for _ in range(rng.integers(3, 7)):
    x0, y0 = rng.integers(0, size - 8, size=2)
    w, h = rng.integers(size // 20, size // 5, size=2)
    img[y0:y0 + h, x0:x0 + w] += rng.uniform(-90, 90)

  img += rng.normal(0, 4.0, size=img.shape)

  lo, hi = img.min(), img.max()
  img = (img - lo) / max(hi - lo, 1e-6)  # 0..1
  if low_contrast:
    img = 0.35 + 0.25 * img  # Squeeze into a narrow band.
  return np.clip(img * 255.0 + 0.5, 0, 255).astype(np.uint8)


def write_pgm(path: str, pixels: np.ndarray):
  height, width = pixels.shape
  with open(path, "wb") as f:
    f.write(f"P5\n{width} {height}\n255\n".encode("ascii"))
    f.write(pixels.tobytes())


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--count", type=int, default=100)
  parser.add_argument("--size", type=int, default=512)
  parser.add_argument("--out", default="data/input")
  parser.add_argument("--prefix", default="synthetic")
  parser.add_argument("--seed", type=int, default=1234)
  args = parser.parse_args()

  os.makedirs(args.out, exist_ok=True)
  rng = np.random.default_rng(args.seed)
  for i in range(args.count):
    pixels = make_image(args.size, rng, low_contrast=(i % 2 == 0))
    write_pgm(os.path.join(args.out, f"{args.prefix}_{i:04d}.pgm"), pixels)
  print(f"Wrote {args.count} images ({args.size}x{args.size}) to {args.out}")


if __name__ == "__main__":
  main()
