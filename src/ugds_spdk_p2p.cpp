// SPDK / uGDS 1-Hop NVMe -> GPU BAR1 P2P DMA Backend
// Demonstrates exact NVMe SQE + PRP1/PRP2 construction targeting GPU BAR1
// 64 KiB physical pages pinned via ugds_bar1_helper.ko (nvidia_p2p_get_pages),
// with RAID-0 N-disk striping and NVMe MDTS splitting.
//
// In bare-metal / raw-NVMe environments (NVMe bound to vfio-pci/uio_pci_generic):
//   1. Pin cudaMalloc buffer via /dev/ugds_bar1 -> receive 64 KiB BAR1 DMA addresses
//   2. Register BAR1 range with SPDK via spdk_mem_register() (or custom vtophys hook)
//   3. For each striped sub-IO (clamped to MDTS=128 KiB on Intel P5520):
//      build NVMe Read SQE with PRP1/PRP2 pointing directly to 4 KiB sub-pages inside BAR1
//   4. Ring per-disk NVMe SQ doorbell & busy-poll CQ phase bit in user space.

#include "ugds_engine.h"
#include "stripe_mapper.h"
#include "ugds_bar1_uapi.h"
#include <cstdio>
#include <cstring>
#include <vector>
#include <chrono>

namespace ugds {

// NVMe 64-byte Submission Queue Entry (NVMe 1.4 Spec, Section 4.2)
struct alignas(64) NvmeReadSqe {
    uint8_t  opc;       // 0x02 = NVM Read
    uint8_t  flags;     // FUSE + PSDT (0 = PRP)
    uint16_t cid;       // Command Identifier
    uint32_t nsid;      // Namespace ID (1)
    uint64_t rsvd2;
    uint64_t mptr;
    uint64_t prp1;      // Direct GPU BAR1 4 KiB DMA physical address!
    uint64_t prp2;      // Second BAR1 4 KiB page OR host DMA address of PRP list
    uint64_t slba;      // Starting LBA (512B or 4KB sectors)
    uint16_t nlb;       // Number of Logical Blocks (0-based)
    uint16_t control;
    uint32_t dsmgmt;
    uint32_t reftag;
    uint16_t apptag;
    uint16_t appmask;
};
static_assert(sizeof(NvmeReadSqe) == 64, "NVMe SQE must be 64 bytes");

// Translate a byte offset inside a GPU buffer into its 4 KiB-aligned BAR1 DMA address.
// Key pitfall handled here: NVIDIA P2P pages are 64 KiB (16 x 4 KiB NVMe PRP pages).
static inline uint64_t bar1_dma_for_offset(const std::vector<uint64_t>& bar1_64k_pages,
                                           uint64_t buf_offset) {
    size_t   gpu_page_idx = buf_offset >> UGDS_GPU_PAGE_SHIFT;
    uint64_t in_page_off  = buf_offset & (UGDS_GPU_PAGE_SIZE - 1);
    return bar1_64k_pages[gpu_page_idx] + in_page_off;
}

// Build an NVMe Read SQE + PRP list targeting GPU BAR1 physical pages directly.
static size_t build_nvme_bar1_read_cmd(const SubIo& sub,
                                       const std::vector<uint64_t>& bar1_64k_pages,
                                       uint16_t cid,
                                       uint32_t lba_shift, // 9 for 512B, 12 for 4KB
                                       NvmeReadSqe& sqe,
                                       uint64_t* prp_list_buf,
                                       uint64_t prp_list_dma_addr) {
    std::memset(&sqe, 0, sizeof(sqe));
    sqe.opc  = 0x02; // NVMe Read
    sqe.cid  = cid;
    sqe.nsid = 1;
    sqe.slba = sub.disk_offset >> lba_shift;
    sqe.nlb  = static_cast<uint16_t>((sub.length >> lba_shift) - 1);

    size_t num_4k_pages = (sub.length + PAGE_4K - 1) / PAGE_4K;
    sqe.prp1 = bar1_dma_for_offset(bar1_64k_pages, sub.buf_offset);

    if (num_4k_pages == 1) {
        sqe.prp2 = 0;
        return 0; // 0 PRP list entries needed (4 KiB fast path)
    } else if (num_4k_pages == 2) {
        sqe.prp2 = bar1_dma_for_offset(bar1_64k_pages, sub.buf_offset + PAGE_4K);
        return 0; // 8 KiB fast path (PRP1 + PRP2 direct, no PRP list DMA fetch)
    } else {
        // >= 12 KiB: NVMe controller fetches PRP list from host coherent DMA memory
        // Each entry points directly into GPU BAR1!
        for (size_t i = 1; i < num_4k_pages; ++i) {
            prp_list_buf[i - 1] = bar1_dma_for_offset(
                bar1_64k_pages, sub.buf_offset + i * PAGE_4K);
        }
        sqe.prp2 = prp_list_dma_addr;
        return num_4k_pages - 1;
    }
}

BenchResult run_spdk_p2p_plan(const BenchConfig& cfg) {
    StripeMapper mapper(cfg.stripe);
    // Simulate H20 GPU 1 BAR1 base address from /proc/iomem (0x112000000000)
    const uint64_t sim_bar1_base = 0x112000000000ULL;
    size_t buf_sz = std::max<size_t>(cfg.block_size, UGDS_GPU_PAGE_SIZE);
    size_t num_64k = (buf_sz + UGDS_GPU_PAGE_SIZE - 1) / UGDS_GPU_PAGE_SIZE;
    std::vector<uint64_t> bar1_pages(num_64k);
    for (size_t i = 0; i < num_64k; ++i) {
        bar1_pages[i] = sim_bar1_base + i * UGDS_GPU_PAGE_SIZE;
    }

    std::vector<SubIo> subs;
    uint64_t prp_list[512];
    NvmeReadSqe sqe;

    uint64_t total_sqes = 0;
    uint64_t total_prp_entries = 0;
    uint64_t ops = cfg.total_io_ops ? cfg.total_io_ops : 100000ULL;
    std::vector<uint64_t> per_disk_cmds(mapper.num_disks(), 0);

    auto t0 = std::chrono::steady_clock::now();
    uint64_t cap = mapper.total_capacity();
    for (uint64_t i = 0; i < ops; ++i) {
        uint64_t off = (i * cfg.block_size) % (cap - cfg.block_size);
        mapper.split(off, cfg.block_size, subs);
        for (const auto& s : subs) {
            total_prp_entries += build_nvme_bar1_read_cmd(
                s, bar1_pages, static_cast<uint16_t>(total_sqes & 0xffff),
                9, sqe, prp_list, 0x80000000ULL);
            per_disk_cmds[s.disk_id]++;
            total_sqes++;
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count();

    printf("[SPDK/uGDS P2P Plan] disks=%u stripe=%zuKB mdts=%zuKB bs=%zuKB -> "
           "%.2f SQEs/op, %.2f PRP-list-entries/SQE, plan_rate=%.2fM SQEs/s\n",
           mapper.num_disks(), cfg.stripe.stripe_unit_bytes / 1024,
           cfg.stripe.mdts_bytes / 1024, cfg.block_size / 1024,
           static_cast<double>(total_sqes) / ops,
           static_cast<double>(total_prp_entries) / total_sqes,
           (total_sqes / sec) / 1e6);

    BenchResult res;
    res.backend_name = backend_name(cfg.backend);
    res.gpu_id       = cfg.gpu_id;
    res.num_disks    = static_cast<int>(mapper.num_disks());
    res.stripe_unit  = cfg.stripe.stripe_unit_bytes;
    res.block_size   = cfg.block_size;
    res.qd           = cfg.qd;
    res.threads      = 1;
    res.total_ops    = ops;
    res.total_bytes  = ops * cfg.block_size;
    res.elapsed_sec  = sec;
    res.iops_k       = (ops / sec) / 1e3;
    return res;
}

} // namespace ugds
