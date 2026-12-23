#include <immintrin.h>
#include "ugds_engine.h"
#include "stripe_mapper.h"

#include <fcntl.h>
#include <unistd.h>
#include <pthread.h>
#include <sched.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <thread>
#include <vector>

namespace ugds {

static void pin_cpu_px(int idx) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(idx % 88, &set);
    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
}

// Traditional 2-hop baseline: O_DIRECT pread -> pageable host buffer -> cudaMemcpy(H2D) -> HBM3
BenchResult run_posix_h2d(const BenchConfig& cfg) {
    cudaSetDevice(cfg.gpu_id);
    StripeMapper mapper(cfg.stripe);
    const uint32_t ndisks = mapper.num_disks();
    const uint64_t num_blocks = mapper.total_capacity() / cfg.block_size;

    uint64_t* d_errors = nullptr;
    uint64_t* d_checksum = nullptr;
    cudaMalloc(&d_errors, sizeof(uint64_t));
    cudaMalloc(&d_checksum, sizeof(uint64_t));
    cudaMemset(d_errors, 0, sizeof(uint64_t));
    cudaMemset(d_checksum, 0, sizeof(uint64_t));

    std::vector<uint64_t> thr_ops(cfg.num_threads, 0);
    std::vector<std::vector<double>> thr_lats(cfg.num_threads);
    std::atomic<bool> stop_flag{false};
    std::atomic<int>  ready_cnt{0};
    std::atomic<bool> start_go{false};
    std::atomic<int>  done_cnt{0};

    std::vector<std::thread> workers;
    for (int t = 0; t < cfg.num_threads; ++t) {
        workers.emplace_back([&, t]() {
            pin_cpu_px(t * 2 + 1);
            cudaSetDevice(cfg.gpu_id);

            std::vector<int> fds(ndisks, -1);
            for (uint32_t d = 0; d < ndisks; ++d) {
                fds[d] = open(cfg.stripe.disk_paths[d].c_str(), O_RDONLY | O_DIRECT);
            }

            void* h_buf = nullptr;
            posix_memalign(&h_buf, PAGE_4K, cfg.block_size);
            void* d_buf = nullptr;
            cudaMalloc(&d_buf, cfg.block_size);
            cudaStream_t stream;
            cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);

            std::mt19937_64 rng(0xDEADBEEF12345678ULL ^ (static_cast<uint64_t>(t) << 32));
            uint64_t seq_idx = (num_blocks / cfg.num_threads) * t;
            uint64_t my_limit = (cfg.total_io_ops > 0)
                ? (cfg.total_io_ops / cfg.num_threads + (t < (int)(cfg.total_io_ops % cfg.num_threads) ? 1 : 0))
                : UINT64_MAX;
            std::vector<SubIo> subs;
            auto& lats = thr_lats[t];
            lats.reserve(65536);

            ready_cnt.fetch_add(1, std::memory_order_release);
            while (!start_go.load(std::memory_order_acquire)) _mm_pause();

            uint64_t ops = 0;
            while (!stop_flag.load(std::memory_order_relaxed) && ops < my_limit) {
                uint64_t blk_idx = cfg.random_io ? (rng() % num_blocks) : (seq_idx++ % num_blocks);
                uint64_t loff = blk_idx * cfg.block_size;
                mapper.split(loff, cfg.block_size, subs);

                auto ts0 = std::chrono::steady_clock::now();
                for (const auto& sub : subs) {
                    ssize_t r = pread(fds[sub.disk_id],
                                      static_cast<uint8_t*>(h_buf) + sub.buf_offset,
                                      sub.length, static_cast<off_t>(sub.disk_offset));
                    if (r != static_cast<ssize_t>(sub.length)) {
                        perror("pread");
                        break;
                    }
                }
                cudaMemcpyAsync(d_buf, h_buf, cfg.block_size, cudaMemcpyHostToDevice, stream);
                if (cfg.verify_gpu) {
                    launch_gpu_verify(d_buf, cfg.block_size, loff, d_errors, d_checksum, stream);
                } else {
                    launch_gpu_consume(d_buf, cfg.block_size, d_checksum, stream);
                }
                cudaStreamSynchronize(stream);
                auto ts1 = std::chrono::steady_clock::now();
                if (lats.size() < 200000) {
                    lats.push_back(std::chrono::duration<double, std::micro>(ts1 - ts0).count());
                }
                ops++;
            }

            thr_ops[t] = ops;
            done_cnt.fetch_add(1, std::memory_order_release);
            cudaStreamDestroy(stream);
            cudaFree(d_buf);
            free(h_buf);
            for (int fd : fds) close(fd);
        });
    }

    while (ready_cnt.load(std::memory_order_acquire) < cfg.num_threads) usleep(100);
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
    res.backend_name = backend_name(cfg.backend);
    res.gpu_id       = cfg.gpu_id;
    res.num_disks    = static_cast<int>(ndisks);
    res.stripe_unit  = cfg.stripe.stripe_unit_bytes;
    res.block_size   = cfg.block_size;
    res.qd           = 1;
    res.threads      = cfg.num_threads;
    res.random_io    = cfg.random_io;
    res.sqpoll       = false;
    res.total_ops    = total_ops;
    res.total_bytes  = total_ops * cfg.block_size;
    res.elapsed_sec  = elapsed;
    res.bw_gbps      = static_cast<double>(res.total_bytes) / (elapsed * 1024.0 * 1024.0 * 1024.0);
    res.bw_gbs       = static_cast<double>(res.total_bytes) / (elapsed * 1e9);
    res.iops_k       = (static_cast<double>(total_ops) / elapsed) / 1e3;
    res.gpu_errors   = h_err;
    res.gpu_checksum = h_chk;
    if (!all_lats.empty()) {
        std::sort(all_lats.begin(), all_lats.end());
        double sum = 0;
        for (double v : all_lats) sum += v;
        res.lat_avg_us = sum / all_lats.size();
        res.lat_p50_us = all_lats[all_lats.size() / 2];
        res.lat_p99_us = all_lats[static_cast<size_t>(all_lats.size() * 0.99)];
    }
    return res;
}

} // namespace ugds
