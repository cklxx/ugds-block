#pragma once
#include <linux/io_uring.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <unistd.h>
#include <cstdint>
#include <cstring>
#include <cerrno>
#include <cstdio>

namespace ugds {

// Minimal zero-dependency Linux 5.4 io_uring wrapper supporting:
// - IORING_REGISTER_BUFFERS + IORING_OP_READ_FIXED (zero per-IO GUP pinning)
// - IORING_SETUP_SQPOLL (kernel-side polling thread, avoids enter syscalls)
// - Batched submit + busy-poll CQE reaping (SPDK-style poll loop)
class IoUringLite {
public:
    IoUringLite() = default;
    ~IoUringLite() { destroy(); }

    IoUringLite(const IoUringLite&) = delete;
    IoUringLite& operator=(const IoUringLite&) = delete;

    bool init(unsigned entries, bool sqpoll, int sq_cpu = -1) {
        struct io_uring_params p;
        std::memset(&p, 0, sizeof(p));
        if (sqpoll) {
            p.flags |= IORING_SETUP_SQPOLL;
            p.sq_thread_idle = 2000; // 2s idle before kernel poller sleeps
            if (sq_cpu >= 0) {
                p.flags |= IORING_SETUP_SQ_AFF;
                p.sq_thread_cpu = static_cast<uint32_t>(sq_cpu);
            }
        }
        ring_fd_ = static_cast<int>(syscall(__NR_io_uring_setup, entries, &p));
        if (ring_fd_ < 0) {
            std::perror("io_uring_setup");
            return false;
        }
        sqpoll_ = sqpoll;
        sq_ring_sz_ = p.sq_off.array + p.sq_entries * sizeof(uint32_t);
        cq_ring_sz_ = p.cq_off.cqes + p.cq_entries * sizeof(struct io_uring_cqe);
        if (p.features & IORING_FEAT_SINGLE_MMAP) {
            if (cq_ring_sz_ > sq_ring_sz_) sq_ring_sz_ = cq_ring_sz_;
            cq_ring_sz_ = sq_ring_sz_;
        }
        sq_ptr_ = mmap(nullptr, sq_ring_sz_, PROT_READ | PROT_WRITE,
                       MAP_SHARED | MAP_POPULATE, ring_fd_, IORING_OFF_SQ_RING);
        if (sq_ptr_ == MAP_FAILED) { sq_ptr_ = nullptr; destroy(); return false; }

        if (p.features & IORING_FEAT_SINGLE_MMAP) {
            cq_ptr_ = sq_ptr_;
        } else {
            cq_ptr_ = mmap(nullptr, cq_ring_sz_, PROT_READ | PROT_WRITE,
                           MAP_SHARED | MAP_POPULATE, ring_fd_, IORING_OFF_CQ_RING);
            if (cq_ptr_ == MAP_FAILED) { cq_ptr_ = nullptr; destroy(); return false; }
        }

        sqes_sz_ = p.sq_entries * sizeof(struct io_uring_sqe);
        sqes_ = static_cast<struct io_uring_sqe*>(
            mmap(nullptr, sqes_sz_, PROT_READ | PROT_WRITE,
                 MAP_SHARED | MAP_POPULATE, ring_fd_, IORING_OFF_SQES));
        if (sqes_ == MAP_FAILED) { sqes_ = nullptr; destroy(); return false; }

        auto* sbase = static_cast<uint8_t*>(sq_ptr_);
        auto* cbase = static_cast<uint8_t*>(cq_ptr_);
        sq_head_  = reinterpret_cast<uint32_t*>(sbase + p.sq_off.head);
        sq_tail_  = reinterpret_cast<uint32_t*>(sbase + p.sq_off.tail);
        sq_mask_  = reinterpret_cast<uint32_t*>(sbase + p.sq_off.ring_mask);
        sq_flags_ = reinterpret_cast<uint32_t*>(sbase + p.sq_off.flags);
        sq_array_ = reinterpret_cast<uint32_t*>(sbase + p.sq_off.array);

        cq_head_  = reinterpret_cast<uint32_t*>(cbase + p.cq_off.head);
        cq_tail_  = reinterpret_cast<uint32_t*>(cbase + p.cq_off.tail);
        cq_mask_  = reinterpret_cast<uint32_t*>(cbase + p.cq_off.ring_mask);
        cqes_     = reinterpret_cast<struct io_uring_cqe*>(cbase + p.cq_off.cqes);

        local_sq_tail_ = *sq_tail_;
        return true;
    }

    bool register_buffer(void* buf, size_t len) {
        struct iovec iov { buf, len };
        int r = static_cast<int>(syscall(__NR_io_uring_register, ring_fd_,
                                         IORING_REGISTER_BUFFERS, &iov, 1));
        if (r < 0) return false;
        has_fixed_buf_ = true;
        return true;
    }

    bool register_files(const int* fds, unsigned count) {
        int r = static_cast<int>(syscall(__NR_io_uring_register, ring_fd_,
                                         IORING_REGISTER_FILES, fds, count));
        if (r < 0) return false;
        has_fixed_files_ = true;
        return true;
    }

    bool has_fixed_buf() const { return has_fixed_buf_; }
    bool has_fixed_files() const { return has_fixed_files_; }

    // Queue a READ_FIXED (or READ) SQE
    bool prep_read(int fd_or_idx, void* buf, uint32_t len, uint64_t off, uint64_t user_data) {
        uint32_t head = __atomic_load_n(sq_head_, __ATOMIC_ACQUIRE);
        uint32_t mask = *sq_mask_;
        if (local_sq_tail_ - head >= mask + 1) return false;

        uint32_t idx = local_sq_tail_ & mask;
        struct io_uring_sqe* sqe = &sqes_[idx];
        std::memset(sqe, 0, sizeof(*sqe));
        if (has_fixed_buf_) {
            sqe->opcode    = IORING_OP_READ_FIXED;
            sqe->buf_index = 0;
        } else {
            sqe->opcode = IORING_OP_READ;
        }
        if (has_fixed_files_) {
            sqe->flags |= IOSQE_FIXED_FILE;
        }
        sqe->fd        = fd_or_idx;
        sqe->off       = off;
        sqe->addr      = reinterpret_cast<uint64_t>(buf);
        sqe->len       = len;
        sqe->user_data = user_data;

        sq_array_[idx] = idx;
        local_sq_tail_++;
        pending_submit_++;
        return true;
    }

    int submit(uint32_t min_complete = 0) {
        uint32_t to_submit = pending_submit_;
        if (to_submit > 0) {
            __atomic_store_n(sq_tail_, local_sq_tail_, __ATOMIC_RELEASE);
            pending_submit_ = 0;
        }
        if (sqpoll_) {
            uint32_t flags = __atomic_load_n(sq_flags_, __ATOMIC_ACQUIRE);
            if (!(flags & IORING_SQ_NEED_WAKEUP) && min_complete == 0) {
                return static_cast<int>(to_submit); // Zero syscall!
            }
            unsigned enter_flags = 0;
            if (flags & IORING_SQ_NEED_WAKEUP) enter_flags |= IORING_ENTER_SQ_WAKEUP;
            if (min_complete > 0) enter_flags |= IORING_ENTER_GETEVENTS;
            return static_cast<int>(syscall(__NR_io_uring_enter, ring_fd_,
                                            to_submit, min_complete, enter_flags, nullptr, 0));
        }
        if (to_submit == 0 && min_complete == 0) return 0;
        unsigned enter_flags = (min_complete > 0) ? IORING_ENTER_GETEVENTS : 0;
        int ret;
        do {
            ret = static_cast<int>(syscall(__NR_io_uring_enter, ring_fd_,
                                           to_submit, min_complete, enter_flags, nullptr, 0));
        } while (ret < 0 && errno == EINTR);
        return ret;
    }

    // Pop up to max_cnt CQEs without syscall (busy-poll friendly)
    int peek_cqes(struct io_uring_cqe* out, int max_cnt) {
        uint32_t head = *cq_head_;
        uint32_t tail = __atomic_load_n(cq_tail_, __ATOMIC_ACQUIRE);
        uint32_t mask = *cq_mask_;
        int cnt = 0;
        while (head != tail && cnt < max_cnt) {
            out[cnt++] = cqes_[head & mask];
            head++;
        }
        if (cnt > 0) {
            __atomic_store_n(cq_head_, head, __ATOMIC_RELEASE);
        }
        return cnt;
    }

    void destroy() {
        if (ring_fd_ >= 0) {
            if (has_fixed_buf_) {
                syscall(__NR_io_uring_register, ring_fd_, IORING_UNREGISTER_BUFFERS, nullptr, 0);
                has_fixed_buf_ = false;
            }
            if (has_fixed_files_) {
                syscall(__NR_io_uring_register, ring_fd_, IORING_UNREGISTER_FILES, nullptr, 0);
                has_fixed_files_ = false;
            }
        }
        if (sqes_) { munmap(sqes_, sqes_sz_); sqes_ = nullptr; }
        if (cq_ptr_ && cq_ptr_ != sq_ptr_) { munmap(cq_ptr_, cq_ring_sz_); cq_ptr_ = nullptr; }
        if (sq_ptr_) { munmap(sq_ptr_, sq_ring_sz_); sq_ptr_ = nullptr; cq_ptr_ = nullptr; }
        if (ring_fd_ >= 0) { close(ring_fd_); ring_fd_ = -1; }
    }

private:
    int ring_fd_ = -1;
    bool sqpoll_ = false;
    bool has_fixed_buf_ = false;
    bool has_fixed_files_ = false;
    void* sq_ptr_ = nullptr;
    void* cq_ptr_ = nullptr;
    size_t sq_ring_sz_ = 0;
    size_t cq_ring_sz_ = 0;
    struct io_uring_sqe* sqes_ = nullptr;
    size_t sqes_sz_ = 0;

    uint32_t* sq_head_  = nullptr;
    uint32_t* sq_tail_  = nullptr;
    uint32_t* sq_mask_  = nullptr;
    uint32_t* sq_flags_ = nullptr;
    uint32_t* sq_array_ = nullptr;
    uint32_t  local_sq_tail_ = 0;
    uint32_t  pending_submit_ = 0;

    uint32_t* cq_head_ = nullptr;
    uint32_t* cq_tail_ = nullptr;
    uint32_t* cq_mask_ = nullptr;
    struct io_uring_cqe* cqes_ = nullptr;
};

} // namespace ugds
