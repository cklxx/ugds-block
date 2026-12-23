#pragma once
#include <cstdint>
#include <cstddef>
#include <string>
#include <vector>

namespace ugds {

static constexpr uint64_t BLOCK_MAGIC = 0x554744535F4C4241ULL; // "UGDS_LBA"
static constexpr size_t   PAGE_4K     = 4096;
static constexpr size_t   P5520_MDTS  = 128 * 1024; // Intel P5520 MDTS=5 => 2^5 * 4KB = 128KB

// Embedded at the start of every 4KB atomic block for end-to-end GPU verification
struct alignas(64) BlockHeader {
    uint64_t magic;
    uint64_t logical_4k_idx;
    uint32_t disk_id;
    uint32_t reserved;
    uint64_t disk_offset;
    uint64_t payload_xor; // XOR of all uint64_t words [8..511] in this 4KB block
    uint64_t pad[3];
};
static_assert(sizeof(BlockHeader) == 64, "BlockHeader must be 64 bytes");

enum class BackendType {
    POSIX_H2D,      // O_DIRECT pread -> pageable host buf -> cudaMemcpy H2D -> HBM
    CUFILE_COMPAT,  // NVIDIA libcufile (compat mode when nvidia-fs absent) -> HBM
    URING_DMA_ONLY, // 1-hop io_uring READ_FIXED O_DIRECT -> CUDA registered DMA buf (no GPU read)
    URING_ZC_GPU,   // 1-hop io_uring READ_FIXED O_DIRECT -> CUDA Zero-Copy DMA buf -> GPU direct PCIe read
    URING_PIPE_H2D, // 1-hop io_uring READ_FIXED O_DIRECT -> double-buf DMA -> async H2D -> HBM -> GPU read
    SPDK_P2P_DRYRUN // SPDK/uGDS 1-hop NVMe -> GPU BAR1 P2P PRP/stripe planner & validation
};

struct StripeConfig {
    std::vector<std::string> disk_paths; // N backing files or raw NVMe PCIe addrs (N=1,2,4,8...)
    size_t stripe_unit_bytes = 128 * 1024;
    size_t mdts_bytes        = P5520_MDTS; // 0 = no MDTS clamp
    size_t per_disk_bytes    = 2ULL * 1024 * 1024 * 1024; // 2 GiB per shard
};

struct SubIo {
    uint32_t disk_id;
    uint64_t disk_offset;
    uint64_t buf_offset;
    uint32_t length;
};

struct BenchConfig {
    BackendType backend      = BackendType::URING_ZC_GPU;
    StripeConfig stripe;
    size_t block_size        = 4096;
    int    qd                = 32;
    int    num_threads       = 4;
    int    gpu_id            = 1;
    bool   random_io         = false;
    bool   use_sqpoll        = false;
    bool   verify_gpu        = false;
    double duration_sec      = 5.0;
    size_t total_io_ops      = 0; // if >0, overrides duration
};

struct BenchResult {
    std::string backend_name;
    int    gpu_id         = 1;
    int    num_disks      = 1;
    size_t stripe_unit    = 0;
    size_t block_size     = 0;
    int    qd             = 0;
    int    threads        = 0;
    bool   random_io      = false;
    bool   sqpoll         = false;
    uint64_t total_ops    = 0;
    uint64_t total_bytes  = 0;
    double elapsed_sec    = 0.0;
    double bw_gbps        = 0.0; // GiB/s (1024^3)
    double bw_gbs         = 0.0; // GB/s (1000^3)
    double iops_k         = 0.0;
    double lat_avg_us     = 0.0;
    double lat_p50_us     = 0.0;
    double lat_p99_us     = 0.0;
    uint64_t gpu_errors   = 0;
    uint64_t gpu_checksum = 0;
};

inline const char* backend_name(BackendType t) {
    switch (t) {
        case BackendType::POSIX_H2D:      return "posix_h2d";
        case BackendType::CUFILE_COMPAT:  return "cufile";
        case BackendType::URING_DMA_ONLY: return "ugds_dma_only";
        case BackendType::URING_ZC_GPU:   return "ugds_zc_gpu";
        case BackendType::URING_PIPE_H2D: return "ugds_pipe_h2d";
        case BackendType::SPDK_P2P_DRYRUN:return "spdk_p2p_plan";
    }
    return "unknown";
}

} // namespace ugds
