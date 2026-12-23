#pragma once
#include "ugds_types.h"
#include <cuda_runtime.h>

namespace ugds {

// Populate deterministic LBA-tagged test files across N striped disks (O_DIRECT)
bool prep_striped_volumes(const StripeConfig& cfg);

// Run benchmark for any backend
BenchResult run_posix_h2d(const BenchConfig& cfg);
BenchResult run_cufile_compat(const BenchConfig& cfg);
BenchResult run_uring_backend(const BenchConfig& cfg);
BenchResult run_spdk_p2p_plan(const BenchConfig& cfg);

// GPU microbenchmark: PCIe Zero-Copy SM read vs cudaMemcpyAsync H2D vs HBM3 read
void run_gpu_pcie_microbench(int gpu_id);

// GPU verification kernel launcher (works on both Zero-Copy d_zc_ptr and HBM3 d_hbm_ptr)
void launch_gpu_verify(const void* d_buf,
                       size_t num_bytes,
                       uint64_t expected_logical_off, // UINT64_MAX = skip logical_off check (check magic + XOR only)
                       uint64_t* d_error_cnt,
                       uint64_t* d_checksum_acc,
                       cudaStream_t stream);

// Fast GPU touch kernel (reads every 4KB block via vectorized uint4 into registers + accumulates XOR)
void launch_gpu_consume(const void* d_buf,
                        size_t num_bytes,
                        uint64_t* d_checksum_acc,
                        cudaStream_t stream);

} // namespace ugds
