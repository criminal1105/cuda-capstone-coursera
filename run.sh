#!/usr/bin/env bash
# One-command demo: build, generate data if needed, run the GPU pipeline on a
# big batch of small images AND on a few large images, and collect proof of
# execution (logs, CSVs, figures) under logs/ and docs/figures/.
set -euo pipefail
cd "$(dirname "$0")"

mkdir -p logs output docs/figures

echo "== Building =="
make -j"$(nproc)"

echo "== Preparing input data =="
if ! ls data/input/*.pgm >/dev/null 2>&1; then
  python3 tools/generate_images.py --count 100 --size 512 --out data/input
fi
if ! ls data/large/*.pgm >/dev/null 2>&1; then
  python3 tools/generate_images.py --count 4 --size 4096 --out data/large \
    --prefix large
fi

{
  echo "== System =="
  date
  nvidia-smi || echo "nvidia-smi not available"
  nvcc --version | tail -n 2

  echo
  echo "== Run 1: 100 small images (512x512), 4 streams =="
  ./bin/gpu_image_pipeline --input_dir=data/input --output_dir=output \
    --csv=logs/batch_small_timings.csv --streams=4 --verify=8 \
    --save_limit=8 --cpu_baseline

  echo
  echo "== Run 2: 4 large images (4096x4096), 2 streams =="
  ./bin/gpu_image_pipeline --input_dir=data/large --output_dir=output_large \
    --csv=logs/batch_large_timings.csv --streams=2 --verify=1 \
    --save_limit=2 --cpu_baseline

  echo
  echo "== Kernel benchmark: naive vs shared-memory blur (4096x4096) =="
  ./bin/gpu_image_pipeline --benchmark_kernels --input_dir=data/large

  echo
  echo "== Stream count sweep on the small batch =="
  for streams in 1 2 4 8; do
    echo "-- streams=${streams}"
    ./bin/gpu_image_pipeline --input_dir=data/input --streams="${streams}" \
      --verify=0 --save_limit=0 --csv=logs/sweep_streams_"${streams}".csv \
      | grep "Processed"
  done
} 2>&1 | tee logs/execution_log.txt

echo "== Building report figures =="
python3 tools/make_report.py || echo "(report figures skipped)"

echo "Done. See logs/execution_log.txt, logs/*.csv and docs/figures/."
