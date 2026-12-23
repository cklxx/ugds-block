#include <immintrin.h>
#include "ugds_engine.h"
#include "stripe_mapper.h"
#include "io_uring_lite.h"

#include <fcntl.h>
#include <unistd.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/stat.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

namespace ugds {

static void pin_thread_numa0(int cpu_idx) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu_idx % 88, &set); // Pin worker threads to local NUMA 0 CPUs matching NVMe and GPU
    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
}

static unsigned next_pow2(unsigned v) {
    unsigned p = 64;
    while (p < v && p < 4096) p <<= 1;
    return p;
}

// Fill a buffer with deterministic LBA-tagged 4KB blocks for end-to-end GPU verification
static void fill_striped_chunk(uint8_t* buf,
                               size_t len,
                               uint32_t disk_id,
                               uint64_t disk_off,
                               uint32_t num_disks,
                               size_t stripe_unit) {
    size_t num_4k = len / PAGE_4K;
    for (size_t b = 0; b < num_4k; ++b) {
        uint64_t cur_disk_off = disk_off + b * PAGE_4K;
        uint64_t stripe_idx   = cur_disk_off / stripe_unit;
        uint64_t off_in_unit  = cur_disk_off % stripe_unit;
        uint64_t logical_off  = (stripe_idx * num_disks + disk_id) * stripe_unit + off_in_unit;
        uint64_t logical_4k   = logical_off / PAGE_4K;

        uint8_t* blk = buf + b * PAGE_4K;
        auto* hdr = reinterpret_cast<BlockHeader*>(blk);
        auto* words = reinterpret_cast<uint64_t*>(blk);

        uint64_t xor_acc = 0;
        uint64_t seed = (logical_4k + 1) * 0x9E3779B97F4A7C15ULL ^ (static_cast<uint64_t>(disk_id) << 48);
        for (size_t w = 8; w < PAGE_4K / sizeof(uint64_t); ++w) {
            seed ^= seed >> 12;
            seed ^= seed << 25;
            seed ^= seed >> 27;
            uint64_t val = seed * 0x2545F4914F6CDD1DULL;
            words[w] = val;
            xor_acc ^= val;
        }
        hdr->magic          = BLOCK_MAGIC;
        hdr->logical_4k_idx = logical_4k;
        hdr->disk_id        = disk_id;
        hdr->reserved       = 0;
        hdr->disk_offset    = cur_disk_off;
        hdr->payload_xor    = xor_acc;
        hdr->pad[0] = hdr->pad[1] = hdr->pad[2] = 0;
    }
}

bool prep_striped_volumes(const StripeConfig& cfg) {
    uint32_t ndisks = static_cast<uint32_t>(cfg.disk_paths.size());
    printf("[Prep] Writing %u striped volume(s), %.2f GiB/disk (total %.2f GiB), stripe_unit=%zu KiB...\n",
           ndisks,
           static_cast<double>(cfg.per_disk_bytes) / (1024.0 * 1024 * 1024),
           static_cast<double>(cfg.per_disk_bytes) * ndisks / (1024.0 * 1024 * 1024),
           cfg.stripe_unit_bytes / 1024);

    auto t0 = std::chrono::steady_clock::now();
    std::atomic<bool> ok{true};
    std::vector<std::thread> workers;

    for (uint32_t d = 0; d < ndisks; ++d) {
        workers.emplace_back([&, d]() {
            pin_thread_numa0(d * 2);
            int fd = open(cfg.disk_paths[d].c_str(), O_CREAT | O_RDWR | O_DIRECT | O_TRUNC, 0644);
            if (fd < 0) {
                perror(cfg.disk_paths[d].c_str());
                ok.store(false);
                return;
            }
            if (fallocate(fd, 0, 0, static_cast<off_t>(cfg.per_disk_bytes)) != 0) {
                // fallback if fallocate unsupported
            }
            const size_t chunk = 4ULL * 1024 * 1024; // 4 MiB write buffer
            void* buf = nullptr;
            if (posix_memalign(&buf, PAGE_4K, chunk) != 0) {
                ok.store(false);
                close(fd);
                return;
            }
            for (uint64_t off = 0; off < cfg.per_disk_bytes; off += chunk) {
                size_t len = static_cast<size_t>(std::min<uint64_t>(chunk, cfg.per_disk_bytes - off));
                fill_striped_chunk(static_cast<uint8_t*>(buf), len, d, off, ndisks, cfg.stripe_unit_bytes);
                ssize_t w = pwrite(fd, buf, len, static_cast<off_t>(off));
                if (w != static_cast<ssize_t>(len)) {
                    perror("pwrite prep");
                    ok.store(false);
                    break;
                }
            }
            fsync(fd);
            free(buf);
            close(fd);
        });
    }
    for (auto& th : workers) th.join();
    auto t1 = std::chrono::steady_clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count();
    double total_gb = static_cast<double>(cfg.per_disk_bytes) * ndisks / 1e9;
    printf("[Prep] Done in %.2f s (%.2f GB/s aggregate write)\n", sec, total_gb / sec);
    return ok.load();
}

static void finalize_stats(BenchResult& res,
                           const BenchConfig& cfg,
                           uint64_t total_ops,
                           double elapsed_sec,
                           std::vector<double>& lats_us,
                           uint64_t gpu_errors,
                           uint64_t gpu_checksum) {
    res.backend_name = backend_name(cfg.backend);
    res.gpu_id       = cfg.gpu_id;
    res.num_disks    = static_cast<int>(cfg.stripe.disk_paths.size());
    res.stripe_unit  = cfg.stripe.stripe_unit_bytes;
    res.block_size   = cfg.block_size;
    res.qd           = cfg.qd;
    res.threads      = cfg.num_threads;
    res.random_io    = cfg.random_io;
    res.sqpoll       = cfg.use_sqpoll;
    res.total_ops    = total_ops;
    res.total_bytes  = total_ops * cfg.block_size;
    res.elapsed_sec  = elapsed_sec;
    res.bw_gbps      = static_cast<double>(res.total_bytes) / (elapsed_sec * 1024.0 * 1024.0 * 1024.0);
    res.bw_gbs       = static_cast<double>(res.total_bytes) / (elapsed_sec * 1e9);
    res.iops_k       = (static_cast<double>(total_ops) / elapsed_sec) / 1e3;
    res.gpu_errors   = gpu_errors;
    res.gpu_checksum = gpu_checksum;

    if (!lats_us.empty()) {
        std::sort(lats_us.begin(), lats_us.end());
        double sum = 0.0;
        for (double v : lats_us) sum += v;
        res.lat_avg_us = sum / lats_us.size();
        res.lat_p50_us = lats_us[lats_us.size() / 2];
        res.lat_p99_us = lats_us[static_cast<size_t>(lats_us.size() * 0.99)];
    }
}

struct SlotState {
    enum State { FREE, IO_INFLIGHT, GPU_INFLIGHT } state = FREE;
    int      pending_subs = 0;
    uint64_t logical_off  = 0;
    std::chrono::steady_clock::time_point t_start;
    cudaEvent_t ev = nullptr;
};

BenchResult run_uring_backend(const BenchConfig& cfg) {
    cudaSetDevice(cfg.gpu_id);
    StripeMapper mapper(cfg.stripe);
    const uint32_t ndisks = mapper.num_disks();
    const uint64_t total_cap = mapper.total_capacity();
    const uint64_t num_blocks = total_cap / cfg.block_size;

    // Shared GPU error/checksum counters
    uint64_t* d_errors = nullptr;
    uint64_t* d_checksum = nullptr;
    cudaMalloc(&d_errors, sizeof(uint64_t));
    cudaMalloc(&d_checksum, sizeof(uint64_t));
    cudaMemset(d_errors, 0, sizeof(uint64_t));
    cudaMemset(d_checksum, 0, sizeof(uint64_t));

    // Per-thread stats
    std::vector<uint64_t> thr_ops(cfg.num_threads, 0);
    std::vector<std::vector<double>> thr_lats(cfg.num_threads);
    std::atomic<bool> stop_flag{false};
    std::atomic<int>  ready_cnt{0};
    std::atomic<bool> start_go{false};
    std::atomic<int>  done_cnt{0};

    const bool need_gpu_zc   = (cfg.backend == BackendType::URING_ZC_GPU);
    const bool need_gpu_pipe = (cfg.backend == BackendType::URING_PIPE_H2D);

    // Estimate max sub-IOs per logical block for ring sizing
    std::vector<SubIo> probe_subs;
    mapper.split(0, cfg.block_size, probe_subs);
    unsigned max_subs = static_cast<unsigned>(probe_subs.size()) + 2;
    unsigned ring_entries = next_pow2(static_cast<unsigned>(cfg.qd) * max_subs * 2);

    std::vector<std::thread> workers;
    for (int t = 0; t < cfg.num_threads; ++t) {
        workers.emplace_back([&, t]() {
            pin_thread_numa0(t * 2 + 1);
            cudaSetDevice(cfg.gpu_id);

            // Open all N striped disk fds with O_DIRECT
            std::vector<int> fds(ndisks, -1);
            for (uint32_t d = 0; d < ndisks; ++d) {
                fds[d] = open(cfg.stripe.disk_paths[d].c_str(), O_RDONLY | O_DIRECT);
                if (fds[d] < 0) {
                    perror("open O_DIRECT");
                    return;
                }
            }

            // Allocate NUMA-0 aligned DMA ring buffer and register with BOTH CUDA and io_uring!
            // Key finding: posix_memalign + cudaHostRegister(Mapped) succeeds with
            // IORING_REGISTER_BUFFERS, whereas cudaHostAlloc fails with EOPNOTSUPP!
            size_t slot_stride = cfg.block_size;
            size_t dma_buf_sz  = static_cast<size_t>(cfg.qd) * slot_stride;
            void* h_dma = nullptr;
            if (posix_memalign(&h_dma, PAGE_4K, dma_buf_sz) != 0) {
                perror("posix_memalign");
                return;
            }
            madvise(h_dma, dma_buf_sz, MADV_HUGEPAGE);
            std::memset(h_dma, 0, dma_buf_sz); // fault pages locally on NUMA 0

            cudaError_t ce = cudaHostRegister(h_dma, dma_buf_sz, cudaHostRegisterMapped);
            if (ce != cudaSuccess) {
                fprintf(stderr, "cudaHostRegister failed: %s\n", cudaGetErrorString(ce));
                free(h_dma);
                return;
            }
            void* d_zc_base = nullptr;
            cudaHostGetDevicePointer(&d_zc_base, h_dma, 0);

            void* d_hbm_base = nullptr;
            if (need_gpu_pipe) {
                cudaMalloc(&d_hbm_base, dma_buf_sz);
            }

            cudaStream_t stream = nullptr;
            if (need_gpu_zc || need_gpu_pipe) {
                cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
            }

            // Setup io_uring
            IoUringLite ring;
            if (!ring.init(ring_entries, cfg.use_sqpoll, cfg.use_sqpoll ? (40 + t) : -1)) {
                fprintf(stderr, "Worker %d: io_uring init failed\n", t);
                return;
            }
            ring.register_buffer(h_dma, dma_buf_sz);
            ring.register_files(fds.data(), ndisks);

            std::vector<SlotState> slots(cfg.qd);
            for (int s = 0; s < cfg.qd; ++s) {
                if (need_gpu_zc || need_gpu_pipe) {
                    cudaEventCreateWithFlags(&slots[s].ev, cudaEventDisableTiming);
                }
            }

            std::mt19937_64 rng(0x123456789ABCDEFULL ^ (static_cast<uint64_t>(t) << 32));
            uint64_t seq_idx = (num_blocks / cfg.num_threads) * t;
            uint64_t my_op_limit = (cfg.total_io_ops > 0)
                ? (cfg.total_io_ops / cfg.num_threads + (t < (int)(cfg.total_io_ops % cfg.num_threads) ? 1 : 0))
                : UINT64_MAX;
            uint64_t submitted_ops = 0;
            uint64_t completed_ops = 0;
            int inflight_io_slots = 0;
            int inflight_gpu_slots = 0;

            std::vector<SubIo> subs;
            subs.reserve(max_subs);
            struct io_uring_cqe cqes[64];

            auto& lats = thr_lats[t];
            lats.reserve(65536);

            // Barrier so all workers start cleanly together
            ready_cnt.fetch_add(1, std::memory_order_release);
            while (!start_go.load(std::memory_order_acquire)) {
                _mm_pause();
            }

            auto submit_slot = [&](int s) -> bool {
                uint64_t blk_idx = cfg.random_io ? (rng() % num_blocks) : (seq_idx++ % num_blocks);
                uint64_t loff = blk_idx * cfg.block_size;
                mapper.split(loff, cfg.block_size, subs);

                uint8_t* slot_buf = static_cast<uint8_t*>(h_dma) + static_cast<size_t>(s) * slot_stride;
                for (const auto& sub : subs) {
                    int fd_arg = ring.has_fixed_files() ? static_cast<int>(sub.disk_id) : fds[sub.disk_id];
                    while (!ring.prep_read(fd_arg, slot_buf + sub.buf_offset, sub.length,
                                           sub.disk_offset, static_cast<uint64_t>(s))) {
                        ring.submit(0);
                    }
                }
                slots[s].state        = SlotState::IO_INFLIGHT;
                slots[s].pending_subs = static_cast<int>(subs.size());
                slots[s].logical_off  = loff;
                slots[s].t_start      = std::chrono::steady_clock::now();
                inflight_io_slots++;
                submitted_ops++;
                return true;
            };

            // Main SPDK-style polling reactor loop
            while (true) {
                bool can_issue = !stop_flag.load(std::memory_order_relaxed) && (submitted_ops < my_op_limit);
                if (can_issue) {
                    for (int s = 0; s < cfg.qd; ++s) {
                        if (slots[s].state == SlotState::FREE) {
                            submit_slot(s);
                            if (submitted_ops >= my_op_limit) break;
                        }
                    }
                }
                ring.submit(0);

                // Reap io_uring CQEs (zero-syscall ring peek)
                int ncqe = ring.peek_cqes(cqes, 64);
                for (int i = 0; i < ncqe; ++i) {
                    int s = static_cast<int>(cqes[i].user_data);
                    if (cqes[i].res < 0) {
                        fprintf(stderr, "io_uring CQE error: %d\n", cqes[i].res);
                    }
                    if (--slots[s].pending_subs == 0) {
                        inflight_io_slots--;
                        if (!need_gpu_zc && !need_gpu_pipe) {
                            auto t_end = std::chrono::steady_clock::now();
                            double us = std::chrono::duration<double, std::micro>(t_end - slots[s].t_start).count();
                            if (lats.size() < 200000) lats.push_back(us);
                            slots[s].state = SlotState::FREE;
                            completed_ops++;
                        } else if (need_gpu_zc) {
                            const uint8_t* d_slot = static_cast<const uint8_t*>(d_zc_base)
                                                    + static_cast<size_t>(s) * slot_stride;
                            if (cfg.verify_gpu) {
                                launch_gpu_verify(d_slot, cfg.block_size, slots[s].logical_off,
                                                  d_errors, d_checksum, stream);
                            } else {
                                launch_gpu_consume(d_slot, cfg.block_size, d_checksum, stream);
                            }
                            cudaEventRecord(slots[s].ev, stream);
                            slots[s].state = SlotState::GPU_INFLIGHT;
                            inflight_gpu_slots++;
                        } else { // URING_PIPE_H2D
                            const uint8_t* h_slot = static_cast<const uint8_t*>(h_dma)
                                                    + static_cast<size_t>(s) * slot_stride;
                            uint8_t* d_slot = static_cast<uint8_t*>(d_hbm_base)
                                              + static_cast<size_t>(s) * slot_stride;
                            cudaMemcpyAsync(d_slot, h_slot, cfg.block_size,
                                            cudaMemcpyHostToDevice, stream);
                            if (cfg.verify_gpu) {
                                launch_gpu_verify(d_slot, cfg.block_size, slots[s].logical_off,
                                                  d_errors, d_checksum, stream);
                            } else {
                                launch_gpu_consume(d_slot, cfg.block_size, d_checksum, stream);
                            }
                            cudaEventRecord(slots[s].ev, stream);
                            slots[s].state = SlotState::GPU_INFLIGHT;
                            inflight_gpu_slots++;
                        }
                    }
                }

                // Poll GPU completion events (non-blocking)
                if (inflight_gpu_slots > 0) {
                    for (int s = 0; s < cfg.qd; ++s) {
                        if (slots[s].state == SlotState::GPU_INFLIGHT) {
                            if (cudaEventQuery(slots[s].ev) == cudaSuccess) {
                                auto t_end = std::chrono::steady_clock::now();
                                double us = std::chrono::duration<double, std::micro>(t_end - slots[s].t_start).count();
                                if (lats.size() < 200000) lats.push_back(us);
                                slots[s].state = SlotState::FREE;
                                inflight_gpu_slots--;
                                completed_ops++;
                            }
                        }
                    }
                }

                if (!can_issue && inflight_io_slots == 0 && inflight_gpu_slots == 0) {
                    break;
                }
                if (ncqe == 0 && inflight_gpu_slots == 0 && inflight_io_slots > 0 && !cfg.use_sqpoll) {
                    ring.submit(1); // wait for at least 1 CQE when nothing else to poll
                } else if (ncqe == 0) {
                    _mm_pause();
                }
            }

            thr_ops[t] = completed_ops;
            done_cnt.fetch_add(1, std::memory_order_release);

            for (int s = 0; s < cfg.qd; ++s) {
                if (slots[s].ev) cudaEventDestroy(slots[s].ev);
            }
            if (stream) cudaStreamDestroy(stream);
            if (d_hbm_base) cudaFree(d_hbm_base);
            ring.destroy();
            cudaHostUnregister(h_dma);
            free(h_dma);
            for (int fd : fds) close(fd);
        });
    }

    while (ready_cnt.load(std::memory_order_acquire) < cfg.num_threads) {
        usleep(100);
    }
    auto t0 = std::chrono::steady_clock::now();
    start_go.store(true, std::memory_order_release);

    if (cfg.total_io_ops == 0) {
        usleep(static_cast<useconds_t>(cfg.duration_sec * 1e6));
        stop_flag.store(true, std::memory_order_release);
    }
    while (done_cnt.load(std::memory_order_acquire) < cfg.num_threads) {
        usleep(50);
    }
    auto t1 = std::chrono::steady_clock::now();
    for (auto& th : workers) th.join();
    double elapsed = std::chrono::duration<double>(t1 - t0).count();

    uint64_t h_err = 0, h_chk = 0;
    cudaMemcpy(&h_err, d_errors, sizeof(uint64_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(&h_chk, d_checksum, sizeof(uint64_t), cudaMemcpyDeviceToHost);
    cudaFree(d_errors);
    cudaFree(d_checksum);

    uint64_t total_ops = 0;
    std::vector<double> all_lats;
    for (int t = 0; t < cfg.num_threads; ++t) {
        total_ops += thr_ops[t];
        all_lats.insert(all_lats.end(), thr_lats[t].begin(), thr_lats[t].end());
    }

    BenchResult res;
    finalize_stats(res, cfg, total_ops, elapsed, all_lats, h_err, h_chk);
    return res;
}

} // namespace ugds
