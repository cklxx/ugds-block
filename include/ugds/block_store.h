#pragma once
#include "ugds_types.h"
#include "stripe_mapper.h"
#include "io_uring_lite.h"

#include <cuda_runtime.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

namespace ugds {

// GPU-visible DMA buffer allocated with posix_memalign + MADV_HUGEPAGE +
// cudaHostRegister(cudaHostRegisterMapped).
// Avoids the Linux io_uring EOPNOTSUPP pitfall seen with cudaHostAlloc VMAs.
struct DmaBuffer {
    void*  host_ptr   = nullptr;
    void*  device_ptr = nullptr; // UVA Zero-Copy pointer directly readable by CUDA kernels
    size_t size_bytes = 0;

    bool allocate(size_t bytes) {
        size_bytes = (bytes + PAGE_4K - 1) & ~(PAGE_4K - 1);
        if (posix_memalign(&host_ptr, PAGE_4K, size_bytes) != 0) return false;
        madvise(host_ptr, size_bytes, MADV_HUGEPAGE);
        std::memset(host_ptr, 0, size_bytes); // fault pages on caller's NUMA node
        if (cudaHostRegister(host_ptr, size_bytes, cudaHostRegisterMapped) != cudaSuccess) {
            free(host_ptr);
            host_ptr = nullptr;
            return false;
        }
        if (cudaHostGetDevicePointer(&device_ptr, host_ptr, 0) != cudaSuccess) {
            cudaHostUnregister(host_ptr);
            free(host_ptr);
            host_ptr = nullptr;
            return false;
        }
        return true;
    }

    void release() {
        if (host_ptr) {
            cudaHostUnregister(host_ptr);
            free(host_ptr);
            host_ptr = nullptr;
            device_ptr = nullptr;
            size_bytes = 0;
        }
    }
};

// Lightweight upper-layer BlockStore API for AI compute engines
// (KV-cache offloading, MoE expert paging, checkpoint/tensor streaming).
class BlockStore {
public:
    BlockStore() = default;
    ~BlockStore() { close_store(); }

    bool open_store(const StripeConfig& cfg, int gpu_id, bool use_sqpoll = false) {
        cfg_ = cfg;
        gpu_id_ = gpu_id;
        cudaSetDevice(gpu_id_);
        mapper_ = std::make_unique<StripeMapper>(cfg_);

        fds_.resize(cfg_.disk_paths.size(), -1);
        for (size_t i = 0; i < cfg_.disk_paths.size(); ++i) {
            fds_[i] = open(cfg_.disk_paths[i].c_str(), O_RDONLY | O_DIRECT);
            if (fds_[i] < 0) return false;
        }
        if (!ring_.init(1024, use_sqpoll)) return false;
        ring_.register_files(fds_.data(), static_cast<unsigned>(fds_.size()));
        return true;
    }

    bool register_dma_buffer(const DmaBuffer& buf) {
        return ring_.register_buffer(buf.host_ptr, buf.size_bytes);
    }

    // 1-hop striped read from N NVMe drives into GPU-visible DMA buffer.
    // Optionally enqueues overlapped async H2D copy into HBM3 when d_hbm_dst != nullptr.
    bool read_blocks(uint64_t logical_offset,
                     size_t length,
                     const DmaBuffer& dma_buf,
                     size_t dma_offset = 0,
                     void* d_hbm_dst = nullptr,
                     cudaStream_t stream = nullptr) {
        std::vector<SubIo> subs;
        mapper_->split(logical_offset, length, subs);
        uint8_t* dst = static_cast<uint8_t*>(dma_buf.host_ptr) + dma_offset;

        for (size_t i = 0; i < subs.size(); ++i) {
            int fd_arg = ring_.has_fixed_files() ? static_cast<int>(subs[i].disk_id) : fds_[subs[i].disk_id];
            while (!ring_.prep_read(fd_arg, dst + subs[i].buf_offset,
                                    subs[i].length, subs[i].disk_offset, i)) {
                ring_.submit(0);
            }
        }
        ring_.submit(static_cast<uint32_t>(subs.size()));

        size_t done = 0;
        struct io_uring_cqe cqes[64];
        while (done < subs.size()) {
            int n = ring_.peek_cqes(cqes, 64);
            if (n == 0) {
                ring_.submit(1);
                continue;
            }
            for (int i = 0; i < n; ++i) {
                if (cqes[i].res < 0) return false;
            }
            done += static_cast<size_t>(n);
        }

        if (d_hbm_dst != nullptr) {
            cudaMemcpyAsync(d_hbm_dst, dst, length, cudaMemcpyHostToDevice, stream);
        }
        return true;
    }

    void close_store() {
        ring_.destroy();
        for (int fd : fds_) {
            if (fd >= 0) close(fd);
        }
        fds_.clear();
    }

private:
    StripeConfig cfg_;
    int gpu_id_ = 0;
    std::unique_ptr<StripeMapper> mapper_;
    std::vector<int> fds_;
    IoUringLite ring_;
};

} // namespace ugds
