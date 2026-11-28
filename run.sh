#!/usr/bin/env bash
set -e

mkdir -p logs data/input data/output

echo "Building CUDA Batch Image Processor..."
make

echo "Running batch pipeline on 10 high-resolution (2048x2048) images..."
./bin/cuda_batch_processor \
  --input data/input \
  --output data/output \
  --filter pipeline \
  --generate 10 | tee logs/execution_output.log

echo "Done! Output images saved in data/output/ and log saved in logs/execution_output.log"
