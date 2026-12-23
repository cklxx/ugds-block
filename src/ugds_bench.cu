#include "ugds_engine.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

using namespace ugds;

static std::vector<std::string> split_csv(const std::string& s) {
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) out.push_back(item);
    }
    return out;
}

static size_t parse_size_kb(const std::string& s) {
    if (s.empty()) return 4096;
    char unit = s.back();
    size_t val = std::stoull(s);
    if (unit == 'K' || unit == 'k') return val * 1024ULL;
    if (unit == 'M' || unit == 'm') return val * 1024ULL * 1024ULL;
    if (unit == 'G' || unit == 'g') return val * 1024ULL * 1024ULL * 1024ULL;
    return val;
}

static void print_result_line(const BenchResult& r, bool csv) {
    if (csv) {
        printf("%s,%d,%d,%zu,%zu,%d,%d,%s,%d,%.3f,%.3f,%.2f,%.2f,%.2f,%.2f,%lu\n",
               r.backend_name.c_str(), r.gpu_id, r.num_disks,
               r.stripe_unit / 1024, r.block_size / 1024,
               r.qd, r.threads, r.random_io ? "rand" : "seq", r.sqpoll ? 1 : 0,
               r.bw_gbs, r.bw_gbps, r.iops_k,
               r.lat_avg_us, r.lat_p50_us, r.lat_p99_us,
               static_cast<unsigned long>(r.gpu_errors));
    } else {
        printf("%-14s | gpu=%d disks=%d stripe=%4zuK bs=%4zuK qd=%3d thr=%2d %-4s sqp=%d | "
               "%6.2f GB/s (%6.2f GiB/s) | %7.2f kIOPS | avg=%7.1f p50=%7.1f p99=%7.1f us | err=%lu\n",
               r.backend_name.c_str(), r.gpu_id, r.num_disks,
               r.stripe_unit / 1024, r.block_size / 1024,
               r.qd, r.threads, r.random_io ? "rand" : "seq", r.sqpoll ? 1 : 0,
               r.bw_gbs, r.bw_gbps, r.iops_k,
               r.lat_avg_us, r.lat_p50_us, r.lat_p99_us,
               static_cast<unsigned long>(r.gpu_errors));
    }
}

int main(int argc, char** argv) {
    std::string mode = "bench";
    std::string backend_str = "ugds_zc_gpu";
    std::string disks_csv = "/tmp/ugds_vol0.bin";
    size_t per_disk_mb = 2048;
    size_t stripe_bytes = 128 * 1024;
    size_t mdts_bytes = P5520_MDTS;
    size_t bs = 4096;
    int qd = 32;
    int threads = 4;
    int gpu_id = 1;
    bool random_io = false;
    bool sqpoll = false;
    bool verify_gpu = false;
    bool csv = false;
    double duration = 4.0;
    size_t ops = 0;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--mode") mode = next();
        else if (a == "--backend") backend_str = next();
        else if (a == "--disks") disks_csv = next();
        else if (a == "--size-mb") per_disk_mb = std::stoull(next());
        else if (a == "--stripe") stripe_bytes = parse_size_kb(next());
        else if (a == "--mdts") mdts_bytes = parse_size_kb(next());
        else if (a == "--bs") bs = parse_size_kb(next());
        else if (a == "--qd") qd = std::stoi(next());
        else if (a == "--threads") threads = std::stoi(next());
        else if (a == "--gpu") gpu_id = std::stoi(next());
        else if (a == "--pattern") random_io = (next() == "rand");
        else if (a == "--sqpoll") sqpoll = (std::stoi(next()) != 0);
        else if (a == "--verify") verify_gpu = true;
        else if (a == "--csv") csv = true;
        else if (a == "--duration") duration = std::stod(next());
        else if (a == "--ops") ops = std::stoull(next());
    }

    if (mode == "microbench") {
        run_gpu_pcie_microbench(gpu_id);
        return 0;
    }

    BenchConfig cfg;
    cfg.stripe.disk_paths        = split_csv(disks_csv);
    cfg.stripe.stripe_unit_bytes = stripe_bytes;
    cfg.stripe.mdts_bytes        = mdts_bytes;
    cfg.stripe.per_disk_bytes    = per_disk_mb * 1024ULL * 1024ULL;
    cfg.block_size               = bs;
    cfg.qd                       = qd;
    cfg.num_threads              = threads;
    cfg.gpu_id                   = gpu_id;
    cfg.random_io                = random_io;
    cfg.use_sqpoll               = sqpoll;
    cfg.verify_gpu               = verify_gpu;
    cfg.duration_sec             = duration;
    cfg.total_io_ops             = ops;

    if (mode == "prep") {
        return prep_striped_volumes(cfg.stripe) ? 0 : 1;
    }

    if (backend_str == "posix_h2d") cfg.backend = BackendType::POSIX_H2D;
    else if (backend_str == "cufile") cfg.backend = BackendType::CUFILE_COMPAT;
    else if (backend_str == "ugds_dma_only") cfg.backend = BackendType::URING_DMA_ONLY;
    else if (backend_str == "ugds_zc_gpu") cfg.backend = BackendType::URING_ZC_GPU;
    else if (backend_str == "ugds_pipe_h2d") cfg.backend = BackendType::URING_PIPE_H2D;
    else if (backend_str == "spdk_p2p_plan") cfg.backend = BackendType::SPDK_P2P_DRYRUN;
    else {
        fprintf(stderr, "Unknown backend: %s\n", backend_str.c_str());
        return 1;
    }

    BenchResult res;
    switch (cfg.backend) {
        case BackendType::POSIX_H2D:      res = run_posix_h2d(cfg); break;
        case BackendType::CUFILE_COMPAT:  res = run_cufile_compat(cfg); break;
        case BackendType::URING_DMA_ONLY:
        case BackendType::URING_ZC_GPU:
        case BackendType::URING_PIPE_H2D: res = run_uring_backend(cfg); break;
        case BackendType::SPDK_P2P_DRYRUN:res = run_spdk_p2p_plan(cfg); break;
    }

    print_result_line(res, csv);
    return (verify_gpu && res.gpu_errors > 0) ? 2 : 0;
}
