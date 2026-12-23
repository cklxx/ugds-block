#include "ugds_engine.h"
#include <cstdio>
#include <vector>
#include <chrono>

namespace ugds {

// One warp (32 threads) verifies one 4 KiB block using 128-bit vectorized loads.
// Works identically on Zero-Copy PCIe UVA pointers (d_zc_ptr) and HBM3 pointers!
__global__ void verify_blocks_kernel(const uint64_t* __restrict__ base,
                                     size_t num_4k_blocks,
                                     uint64_t expected_start_4k,
                                     uint64_t* __restrict__ d_errors,
                                     uint64_t* __restrict__ d_checksum) {
    size_t warp_id = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    unsigned lane  = threadIdx.x & 31;
    if (warp_id >= num_4k_blocks) return;

    const uint64_t* blk = base + warp_id * (PAGE_4K / sizeof(uint64_t));
    // Each thread loads 16 uint64_t (8 x uint4 = 128 bytes); 32 threads = 4096 bytes
    const uint4* vptr = reinterpret_cast<const uint4*>(blk);

    uint64_t local_xor = 0;
    uint64_t magic = 0, lba = 0, stored_xor = 0;

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int idx = i * 32 + lane; // 0..255 uint4 elements
        uint4 v = vptr[idx];
        uint64_t w0 = static_cast<uint64_t>(v.x) | (static_cast<uint64_t>(v.y) << 32);
        uint64_t w1 = static_cast<uint64_t>(v.z) | (static_cast<uint64_t>(v.w) << 32);
        if (idx == 0) {
            magic = w0;
            lba   = w1;
        } else if (idx == 2) {
            // word 4 = disk_offset, word 5 = payload_xor
            stored_xor = w0;
        } else if (idx >= 4) {
            // words 8..511 are payload
            local_xor ^= (w0 ^ w1);
        }
    }

    // Warp XOR reduction
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_xor ^= __shfl_xor_sync(0xffffffff, local_xor, off);
    }

    uint64_t magic_b   = __shfl_sync(0xffffffff, magic, 0);
    uint64_t lba_b     = __shfl_sync(0xffffffff, lba, 0);
    uint64_t expected_x = __shfl_sync(0xffffffff, stored_xor, 2);

    if (lane == 0) {
        bool ok = (magic_b == BLOCK_MAGIC) && (local_xor == expected_x);
        if (expected_start_4k != UINT64_MAX) {
            ok = ok && (lba_b == expected_start_4k + warp_id);
        }
        if (!ok) {
            atomicAdd(reinterpret_cast<unsigned long long*>(d_errors), 1ULL);
        }
        atomicXor(reinterpret_cast<unsigned long long*>(d_checksum), local_xor);
    }
}

// Pure streaming consumer kernel: reads all bytes via coalesced 128-bit loads
// so we measure true GPU consumption bandwidth without per-block metadata branches.
__global__ void consume_stream_kernel(const uint4* __restrict__ ptr,
                                      size_t num_vec4,
                                      uint64_t* __restrict__ d_sink) {
    size_t tid    = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    uint32_t acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
    for (size_t i = tid; i < num_vec4; i += stride) {
        uint4 v = ptr[i];
        acc0 ^= v.x;
        acc1 ^= v.y;
        acc2 ^= v.z;
        acc3 ^= v.w;
    }
    uint64_t combined = (static_cast<uint64_t>(acc0 ^ acc2) << 32) | (acc1 ^ acc3);
    // Warp reduce before one atomic per warp
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        combined ^= __shfl_xor_sync(0xffffffff, combined, off);
    }
    if ((threadIdx.x & 31) == 0 && combined != 0) {
        atomicXor(reinterpret_cast<unsigned long long*>(d_sink), combined);
    }
}

void launch_gpu_verify(const void* d_buf,
                       size_t num_bytes,
                       uint64_t expected_logical_off,
                       uint64_t* d_error_cnt,
                       uint64_t* d_checksum_acc,
                       cudaStream_t stream) {
    size_t num_4k = num_bytes / PAGE_4K;
    if (num_4k == 0) return;
    int threads = 256; // 8 warps per block
    int warps_per_blk = threads / 32;
    int blocks = static_cast<int>((num_4k + warps_per_blk - 1) / warps_per_blk);
    uint64_t start_4k = (expected_logical_off == UINT64_MAX) ? UINT64_MAX : (expected_logical_off / PAGE_4K);
    verify_blocks_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const uint64_t*>(d_buf), num_4k, start_4k, d_error_cnt, d_checksum_acc);
}

void launch_gpu_consume(const void* d_buf,
                        size_t num_bytes,
                        uint64_t* d_checksum_acc,
                        cudaStream_t stream) {
    size_t num_vec4 = num_bytes / sizeof(uint4);
    if (num_vec4 == 0) return;
    int threads = 256;
    int blocks = static_cast<int>((num_vec4 + threads - 1) / threads);
    if (blocks > 512) blocks = 512;
    consume_stream_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const uint4*>(d_buf), num_vec4, d_checksum_acc);
}

void run_gpu_pcie_microbench(int gpu_id) {
    cudaSetDevice(gpu_id);
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, gpu_id);
    printf("=== GPU %d (%s, PCI %04x:%02x:%02x) PCIe & Memory Microbench ===\n",
           gpu_id, prop.name, prop.pciDomainID, prop.pciBusID, prop.pciDeviceID);

    const size_t max_sz = 64ULL * 1024 * 1024; // 64 MiB
    void* h_pinned = nullptr;
    posix_memalign(&h_pinned, 4096, max_sz);
    memset(h_pinned, 0xA5, max_sz);
    cudaHostRegister(h_pinned, max_sz, cudaHostRegisterMapped);
    void* d_zc = nullptr;
    cudaHostGetDevicePointer(&d_zc, h_pinned, 0);

    void* d_hbm = nullptr;
    cudaMalloc(&d_hbm, max_sz);
    cudaMemset(d_hbm, 0x5A, max_sz);

    uint64_t* d_sink = nullptr;
    cudaMalloc(&d_sink, sizeof(uint64_t));
    cudaMemset(d_sink, 0, sizeof(uint64_t));

    cudaStream_t st;
    cudaStreamCreate(&st);
    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);

    std::vector<size_t> sizes = {4096, 16384, 65536, 131072, 262144, 1048576, 4194304, 16777216, 67108864};
    printf("%-10s | %12s %10s | %12s %10s | %12s\n",
           "Size", "H2D (GB/s)", "H2D (us)", "ZC_SM (GB/s)", "ZC_SM (us)", "HBM3 (GB/s)");
    printf("--------------------------------------------------------------------------------\n");

    for (size_t sz : sizes) {
        int iters = (sz <= 65536) ? 2000 : (sz <= 1048576 ? 500 : 100);

        // Warmup
        cudaMemcpyAsync(d_hbm, h_pinned, sz, cudaMemcpyHostToDevice, st);
        launch_gpu_consume(d_zc, sz, d_sink, st);
        launch_gpu_consume(d_hbm, sz, d_sink, st);
        cudaStreamSynchronize(st);

        // 1. H2D cudaMemcpyAsync
        cudaEventRecord(ev0, st);
        for (int i = 0; i < iters; ++i)
            cudaMemcpyAsync(d_hbm, h_pinned, sz, cudaMemcpyHostToDevice, st);
        cudaEventRecord(ev1, st);
        cudaEventSynchronize(ev1);
        float ms_h2d = 0;
        cudaEventElapsedTime(&ms_h2d, ev0, ev1);
        double h2d_gbs = (static_cast<double>(sz) * iters) / (ms_h2d * 1e6);
        double h2d_us  = (ms_h2d * 1000.0) / iters;

        // 2. GPU Zero-Copy direct PCIe SM Read
        cudaEventRecord(ev0, st);
        for (int i = 0; i < iters; ++i)
            launch_gpu_consume(d_zc, sz, d_sink, st);
        cudaEventRecord(ev1, st);
        cudaEventSynchronize(ev1);
        float ms_zc = 0;
        cudaEventElapsedTime(&ms_zc, ev0, ev1);
        double zc_gbs = (static_cast<double>(sz) * iters) / (ms_zc * 1e6);
        double zc_us  = (ms_zc * 1000.0) / iters;

        // 3. HBM3 native read
        cudaEventRecord(ev0, st);
        for (int i = 0; i < iters; ++i)
            launch_gpu_consume(d_hbm, sz, d_sink, st);
        cudaEventRecord(ev1, st);
        cudaEventSynchronize(ev1);
        float ms_hbm = 0;
        cudaEventElapsedTime(&ms_hbm, ev0, ev1);
        double hbm_gbs = (static_cast<double>(sz) * iters) / (ms_hbm * 1e6);

        char sbuf[16];
        if (sz >= 1048576) snprintf(sbuf, sizeof(sbuf), "%zu MiB", sz / 1048576);
        else snprintf(sbuf, sizeof(sbuf), "%zu KiB", sz / 1024);
        printf("%-10s | %12.2f %10.2f | %12.2f %10.2f | %12.2f\n",
               sbuf, h2d_gbs, h2d_us, zc_gbs, zc_us, hbm_gbs);
    }

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaStreamDestroy(st);
    cudaFree(d_sink);
    cudaFree(d_hbm);
    cudaHostUnregister(h_pinned);
    free(h_pinned);
}

} // namespace ugds
