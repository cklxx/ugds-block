# ugds-block

User-space GPUDirect Storage (**UGDS**) block-striped local NVMe engine for GPU direct read.

`ugds-block` implements a 1-hop DMA read engine from local NVMe arrays directly into GPU-accessible buffers with N-disk RAID-0 striping, MDTS-aware sub-I/O splitting, bit-exact GPU verification kernels, and a bare-metal SPDK/BAR1 P2P kernel helper.

## Architecture

```
Upper Compute Layer (vLLM / LMCache / PyTorch / MoE Expert Loader)
        │  ugds::BlockStore (4 KiB – 2 MiB aligned block semantics)
        ▼
N-Disk RAID-0 StripeMapper  (disk_id = (off / S) % N, auto MDTS split)
        │
        ├──► [Live Mounted Disks]  io_uring READ_FIXED (O_DIRECT + SQPOLL)
        │        └─► 1-hop DMA ──► posix_memalign + MADV_HUGEPAGE + cudaHostRegisterMapped
        │                             ├──► Path A: GPU Direct PCIe Read (Zero-Copy UVA)
        │                             └──► Path B: Overlapped Async H2D ──► GPU HBM3
        │
        └──► [Dedicated Raw NVMe]  SPDK / User-Space NVMe SQ/CQ + ugds_bar1_helper.ko
                 └─► 1-hop P2P ──► nvidia_p2p_get_pages() 64 KiB BAR1 -> 16x 4 KiB PRPs ──► HBM3
```

## Key Components

| Path | Role |
|---|---|
| `include/ugds/stripe_mapper.h` | Arbitrary N-disk (`1, 2, 4, 8, ...`) RAID-0 stripe router + NVMe MDTS splitter |
| `include/ugds/io_uring_lite.h` | Zero-dependency Linux `io_uring` wrapper (`READ_FIXED`, `REGISTER_FILES`, `SQPOLL`) |
| `include/ugds/block_store.h` | Minimal C++/CUDA `BlockStore` + `DmaBuffer` API for inference & tensor loaders |
| `src/ugds_uring_zc.cpp` | Multi-worker NUMA-pinned reactor (`ugds_dma_only`, `ugds_zc_gpu`, `ugds_pipe_h2d`) |
| `src/ugds_spdk_p2p.cpp` | SPDK/uGDS NVMe Read SQE + 64 KiB BAR1 → 4 KiB PRP list builder |
| `src/ugds_cufile.cpp` | NVIDIA `libcufile` baseline backend |
| `src/ugds_posix.cpp` | Traditional `O_DIRECT pread` + `cudaMemcpy` H2D baseline |
| `src/gpu_verify.cu` | Hopper/Ampere vectorized `uint4` GPU verification & PCIe/HBM3 microbench kernels |
| `kmod/ugds_bar1_helper.c` | Out-of-tree Linux kernel helper using `nvidia_p2p_get_pages` / `nvidia_p2p_dma_map_pages` |
| `examples/kv_prefetch_demo.cu` | Minimal KV-cache prefetch consumer showing Zero-Copy & Pipelined H2D paths |

## H20 Benchmark Summary (4× Intel P5520 Gen4 x4 + NVIDIA H20 Gen5 x16)

All measurements use `O_DIRECT` (zero page-cache contamination) with bit-exact GPU verification (`err = 0`). Raw CSVs are in `results/`.

| Block Size | POSIX + H2D | cuFile (compat) | UGDS DMA Only | UGDS Zero-Copy | UGDS Pipelined H2D |
|---|---:|---:|---:|---:|---:|
| 4 KiB Rand | 0.36 GB/s | 0.32 GB/s | **8.05 GB/s (1.96M IOPS)** | 1.23 GB/s (301 kIOPS) | 1.07 GB/s |
| 16 KiB Rand | 1.16 GB/s | 1.06 GB/s | **21.05 GB/s (1.29M IOPS)** | 4.93 GB/s (301 kIOPS) | 3.69 GB/s |
| 64 KiB Seq | 2.31 GB/s | 2.24 GB/s | **25.61 GB/s** | 18.76 GB/s | 11.91 GB/s |
| **128 KiB Seq** | 3.01 GB/s | 3.08 GB/s | 26.06 GB/s | **26.07 GB/s (8.5×)** | 19.85 GB/s |
| **256 KiB Seq** | 3.12 GB/s | 3.14 GB/s | 26.02 GB/s | **25.92 GB/s** | **25.86 GB/s** |
| **1 MiB Seq** | 3.19 GB/s | 3.21 GB/s | 25.59 GB/s | **25.64 GB/s** | **25.68 GB/s** |

- **Single-op `1 MiB` p50 latency (`QD=1`)**: `cuFile` **2,383 us** → `ugds_pipe_h2d` **449 us** (**5.3× lower** via parallel stripe fan-out).
- **Multi-disk scaling (`128 KiB` seq)**: 1 disk **6.89 GB/s** → 2 disks **12.69 GB/s** → 4 disks **25.47 GB/s** (**3.78×**) → 8 logical shards **26.27 GB/s** (`err=0`).
- **H20 PCIe hardware boundary**: Copy Engine H2D reaches **55.15 GB/s**; GPU SM Zero-Copy PCIe read caps at **32.0–34.8 GB/s** (non-posted Read TLP credit limit). On **8-physical-NVMe** nodes (~52 GB/s aggregate), switch from Zero-Copy SM Read to either **SPDK BAR1 P2P Write** or **≥256 KiB Pipelined H2D**.

## Block Size Guide

- **128 KiB** (aligned to enterprise NVMe `MDTS=5`): optimal for single-pass GPU Zero-Copy consumption with zero HBM footprint.
- **256 KiB – 1 MiB**: optimal for multi-step reuse (LLM KV-cache / MoE weights), hiding H2D completely behind NVMe I/O while unlocking 3,500 GB/s HBM3 reuse.
- **4 KiB – 16 KiB**: must batch multiple completed blocks per CUDA launch; unbatched per-block launches hit a ~301 kIOPS CUDA host launch ceiling.

## Build & Quick Start

```bash
# Build benchmark & upper-layer example (adjust SM_ARCH as needed, e.g. sm_80/sm_90)
make SM_ARCH=sm_90

# Optional: build BAR1 P2P kernel helper against running kernel & NVIDIA driver
make kmod

# Run minimal KV-cache prefetch demo on GPU 0
./build/kv_prefetch_demo 0 /tmp/ugds_kv_demo.bin

# Run GPU PCIe / Zero-Copy / HBM3 microbench
./build/ugds_bench --mode microbench --gpu 0
```

## License

Dual BSD-3-Clause / GPL-2.0 (kernel module).
