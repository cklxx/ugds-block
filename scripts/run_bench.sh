#!/usr/bin/env bash
set -euo pipefail

BIN="${BIN:-./build/ugds_bench}"
GPU="${GPU:-0}"
DISKS="${DISKS:-/mnt/nvme0/ugds_vol0.bin,/mnt/nvme1/ugds_vol1.bin,/mnt/nvme2/ugds_vol2.bin,/mnt/nvme3/ugds_vol3.bin}"
SIZE_MB="${SIZE_MB:-2048}"
STRIPE="${STRIPE:-128K}"
DURATION="${DURATION:-3}"

echo "=== 1. GPU PCIe / Zero-Copy / HBM3 Microbench ==="
"$BIN" --mode microbench --gpu "$GPU"

echo "=== 2. Prepare Deterministic Striped Volumes ==="
"$BIN" --mode prep --disks "$DISKS" --size-mb "$SIZE_MB" --stripe "$STRIPE"

echo "=== 3. Bit-Exact End-to-End GPU Verification ==="
for b in ugds_zc_gpu ugds_pipe_h2d cufile posix_h2d; do
  "$BIN" --mode bench --backend "$b" --disks "$DISKS" --size-mb "$SIZE_MB" \
    --stripe "$STRIPE" --bs 1M --qd 16 --threads 4 --gpu "$GPU" --ops 256 --verify
done

echo "=== 4. Block Size Sweep (4K -> 1M) ==="
for bs in 4K 16K 64K 128K 256K 1M; do
  for b in posix_h2d cufile ugds_dma_only ugds_zc_gpu ugds_pipe_h2d; do
    "$BIN" --mode bench --backend "$b" --disks "$DISKS" --size-mb "$SIZE_MB" \
      --stripe "$STRIPE" --bs "$bs" --qd 32 --threads 8 --gpu "$GPU" \
      --pattern seq --duration "$DURATION"
  done
done
