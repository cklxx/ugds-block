// Minimal upper-layer compute example:
// Demonstrates how an LLM inference / KV-cache engine uses ugds::BlockStore
// to fetch a striped 1 MiB KV-cache chunk in 1 DMA hop and either:
//   (A) consume it directly from the GPU over PCIe Zero-Copy (single-pass)
//   (B) overlap H2D copy into HBM3 on a dedicated CUDA stream (multi-step decode reuse)

#include "ugds/block_store.h"
#include "ugds/ugds_engine.h"
#include <cstdio>
#include <string>
#include <vector>

__global__ void kv_dot_preview_kernel(const float* __restrict__ kv_ptr,
                                      size_t n_elems,
                                      float* __restrict__ out_sum) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    float acc = 0.0f;
    for (size_t i = tid; i < n_elems; i += stride) {
        acc += kv_ptr[i] * 1e-9f;
    }
    if (tid == 0) *out_sum = acc;
}

int main(int argc, char** argv) {
    int gpu_id = (argc > 1) ? std::stoi(argv[1]) : 0;
    std::string path = (argc > 2) ? argv[2] : "/tmp/ugds_kv_demo.bin";

    ugds::StripeConfig cfg;
    cfg.disk_paths = { path };
    cfg.stripe_unit_bytes = 128 * 1024;
    cfg.per_disk_bytes = 16ULL * 1024 * 1024;

    if (!ugds::prep_striped_volumes(cfg)) {
        fprintf(stderr, "Failed to prepare demo volume at %s\n", path.c_str());
        return 1;
    }

    ugds::BlockStore store;
    if (!store.open_store(cfg, gpu_id)) {
        fprintf(stderr, "Failed to open BlockStore\n");
        return 1;
    }

    const size_t chunk_bytes = 1024 * 1024; // 1 MiB KV block
    ugds::DmaBuffer dma_buf;
    if (!dma_buf.allocate(chunk_bytes) || !store.register_dma_buffer(dma_buf)) {
        fprintf(stderr, "Failed to allocate/register DMA buffer\n");
        return 1;
    }

    cudaStream_t io_stream;
    cudaStreamCreateWithFlags(&io_stream, cudaStreamNonBlocking);

    float* d_hbm_kv = nullptr;
    float* d_out = nullptr;
    cudaMalloc(&d_hbm_kv, chunk_bytes);
    cudaMalloc(&d_out, sizeof(float));

    // Path A: 1-hop Zero-Copy direct GPU read (no HBM allocation needed)
    if (!store.read_blocks(0, chunk_bytes, dma_buf)) {
        fprintf(stderr, "Zero-Copy read failed\n");
        return 1;
    }
    kv_dot_preview_kernel<<<128, 256, 0, io_stream>>>(
        reinterpret_cast<const float*>(dma_buf.device_ptr),
        chunk_bytes / sizeof(float), d_out);
    cudaStreamSynchronize(io_stream);
    printf("[OK] Path A: 1-hop NVMe -> Zero-Copy DMA buffer -> GPU direct read\n");

    // Path B: 1-hop NVMe -> DMA buffer -> Async H2D -> HBM3 reuse
    if (!store.read_blocks(chunk_bytes, chunk_bytes, dma_buf, 0, d_hbm_kv, io_stream)) {
        fprintf(stderr, "Pipelined H2D read failed\n");
        return 1;
    }
    kv_dot_preview_kernel<<<128, 256, 0, io_stream>>>(
        d_hbm_kv, chunk_bytes / sizeof(float), d_out);
    cudaStreamSynchronize(io_stream);
    printf("[OK] Path B: 1-hop NVMe -> DMA buffer -> async H2D -> HBM3 kernel\n");

    cudaFree(d_out);
    cudaFree(d_hbm_kv);
    cudaStreamDestroy(io_stream);
    dma_buf.release();
    store.close_store();
    unlink(path.c_str());
    return 0;
}
