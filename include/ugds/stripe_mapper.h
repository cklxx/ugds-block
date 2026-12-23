#pragma once
#include "ugds_types.h"
#include <algorithm>
#include <cassert>
#include <vector>

namespace ugds {

// RAID-0 N-disk block stripe mapper with optional NVMe MDTS splitting.
// Supports arbitrary N (1, 2, 4, 8, 16...) and arbitrary block sizes (4K..4M).
class StripeMapper {
public:
    explicit StripeMapper(const StripeConfig& cfg)
        : num_disks_(static_cast<uint32_t>(cfg.disk_paths.size())),
          stripe_unit_(cfg.stripe_unit_bytes),
          mdts_(cfg.mdts_bytes),
          per_disk_bytes_(cfg.per_disk_bytes) {
        assert(num_disks_ >= 1);
        assert(stripe_unit_ >= PAGE_4K && (stripe_unit_ % PAGE_4K) == 0);
    }

    uint64_t total_capacity() const {
        return static_cast<uint64_t>(num_disks_) * per_disk_bytes_;
    }

    uint32_t num_disks() const { return num_disks_; }
    size_t   stripe_unit() const { return stripe_unit_; }
    size_t   mdts() const { return mdts_; }

    // Decompose a logical read [logical_off, logical_off + length) into
    // disk-local sub-IOs respecting stripe boundaries and NVMe MDTS.
    void split(uint64_t logical_off, size_t length, std::vector<SubIo>& out) const {
        out.clear();
        size_t rem = length;
        uint64_t cur_off = logical_off;
        uint64_t buf_off = 0;

        while (rem > 0) {
            uint64_t chunk_idx   = cur_off / stripe_unit_;
            uint64_t off_in_unit = cur_off % stripe_unit_;
            uint64_t stripe_idx  = chunk_idx / num_disks_;
            uint32_t disk_id     = static_cast<uint32_t>(chunk_idx % num_disks_);
            uint64_t disk_off    = stripe_idx * stripe_unit_ + off_in_unit;

            size_t avail_in_unit = stripe_unit_ - off_in_unit;
            size_t piece = std::min(rem, avail_in_unit);
            if (mdts_ > 0 && piece > mdts_) {
                piece = mdts_;
            }

            out.push_back(SubIo{disk_id, disk_off, buf_off, static_cast<uint32_t>(piece)});
            cur_off += piece;
            buf_off += piece;
            rem     -= piece;
        }
    }

    // Fast path for single aligned block within one stripe unit and <= MDTS
    bool map_single(uint64_t logical_off, size_t length, SubIo& out) const {
        uint64_t off_in_unit = logical_off % stripe_unit_;
        if (off_in_unit + length > stripe_unit_) return false;
        if (mdts_ > 0 && length > mdts_) return false;
        uint64_t chunk_idx  = logical_off / stripe_unit_;
        uint64_t stripe_idx = chunk_idx / num_disks_;
        out.disk_id     = static_cast<uint32_t>(chunk_idx % num_disks_);
        out.disk_offset = stripe_idx * stripe_unit_ + off_in_unit;
        out.buf_offset  = 0;
        out.length      = static_cast<uint32_t>(length);
        return true;
    }

private:
    uint32_t num_disks_;
    size_t   stripe_unit_;
    size_t   mdts_;
    size_t   per_disk_bytes_;
};

} // namespace ugds
