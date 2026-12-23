#pragma once
#ifdef __KERNEL__
#include <linux/types.h>
#include <linux/ioctl.h>
#else
#include <stdint.h>
#include <sys/ioctl.h>
#endif

#define UGDS_BAR1_IOC_MAGIC 'U'
#define UGDS_GPU_PAGE_SHIFT 16
#define UGDS_GPU_PAGE_SIZE  (1ULL << UGDS_GPU_PAGE_SHIFT) // 64 KiB NVIDIA P2P page

struct ugds_pin_req {
    uint64_t gpu_vaddr;      // 64KB-aligned cudaMalloc device pointer
    uint64_t length;         // multiple of 64KB
    uint32_t nvme_domain;    // PCI domain of target NVMe (for dma_map_pages)
    uint32_t nvme_bus;
    uint32_t nvme_devfn;
    uint32_t max_pages;      // capacity of dma_addrs user array
    uint64_t handle_out;     // opaque handle for unpin
    uint32_t num_pages_out;  // actual 64KB BAR1 pages pinned
    uint32_t pad;
    uint64_t dma_addrs_uptr; // user pointer to uint64_t[max_pages]
};

struct ugds_unpin_req {
    uint64_t handle;
};

#define UGDS_IOC_PIN_GPU_BAR1   _IOWR(UGDS_BAR1_IOC_MAGIC, 1, struct ugds_pin_req)
#define UGDS_IOC_UNPIN_GPU_BAR1 _IOW(UGDS_BAR1_IOC_MAGIC,  2, struct ugds_unpin_req)
