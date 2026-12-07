#!/usr/bin/env python3
"""Converts any image Pillow can read (PNG, JPEG, TIFF, ...) to greyscale PGM.

Use this to feed real photos, e.g. from the USC-SIPI image database, to the
pipeline:

  python3 tools/convert_to_pgm.py path/to/images/*.tiff --out data/input
"""

import argparse
import os

from PIL import Image


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("inputs", nargs="+", help="Input image files")
  parser.add_argument("--out", default="data/input")
  args = parser.parse_args()

  os.makedirs(args.out, exist_ok=True)
  for path in args.inputs:
    stem = os.path.splitext(os.path.basename(path))[0]
    destination = os.path.join(args.out, stem + ".pgm")
    Image.open(path).convert("L").save(destination)
    print(f"{path} -> {destination}")


if __name__ == "__main__":
  main()
