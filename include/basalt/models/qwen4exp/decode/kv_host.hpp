// include/basalt/models/qwen4exp/decode/kv_host.hpp - a streamed layer's K/V in pinned RAM that grows with its use.
//
// Each pool array has the address range of the whole context, which the graphs bake in, and only the part a sequence has
// reached is backed. Reading or writing past `cells()` faults on the GPU, so every path that writes cells backs them first
// (core::session_host_back).
#pragma once

#include "basalt/core/vmm.hpp"
#include "basalt/platform/memory.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core {

class KvHost {
public:
    /// Pinned RAM every KvHost of the process has backed.
    static inline std::atomic<uint64_t> total{0};
    /// RAM a grow leaves to the rest of the system.
    static constexpr uint64_t kKeepFree = 3ull << 30;

    KvHost() = default;
    KvHost(const KvHost&) = delete;
    KvHost& operator=(const KvHost&) = delete;
    ~KvHost() {
        unmap(0);
        for (const Array& a : arrays_) vmm::release_range(a.base, a.range);
    }

    /// Reserves the arrays, `page_bytes[i]` bytes a page of `page_size` cells. Nothing is backed yet.
    bool open(const std::vector<uint64_t>& page_bytes, int64_t pages, int64_t page_size) {
        // host pieces are mapped in ranges the device's reservation lays out, so both granularities have to hold
        const uint64_t h = vmm::host_granularity(), d = vmm::granularity();
        if (h == 0 || d == 0) return false;
        piece_ = std::max(h, d);
        if (piece_ % h != 0 || piece_ % d != 0) return false;
        pages_ = pages;
        page_size_ = page_size;
        for (const uint64_t b : page_bytes) {
            const uint64_t range = up(b * (uint64_t) pages);
            uint8_t* p = vmm::reserve(range);
            if (p == nullptr) return false;
            arrays_.push_back({p, range, b, 0});
        }
        return true;
    }
    uint8_t* array(size_t i) const { return arrays_[i].base; }
    int64_t cells() const { return cells_; }
    /// What backing `cells` cells would add, and what keeping only `cells` would give back.
    uint64_t grow_bytes(int64_t cells) const {
        uint64_t n = 0;
        for (const Array& a : arrays_) n += std::max(want(a, cells), a.backed) - a.backed;
        return n;
    }
    uint64_t spare_bytes(int64_t cells) const {
        uint64_t n = 0;
        for (const Array& a : arrays_) n += a.backed - std::min(want(a, cells), a.backed);
        return n;
    }
    /// Backs the first `cells` cells of every array. Safe beside GPU work: what is backed does not move.
    bool map(int64_t cells) {
        cells = std::min(cells, pages_ * page_size_);
        if (cells <= cells_) return true;
        for (Array& a : arrays_)
            for (const uint64_t to = want(a, cells); a.backed < to; a.backed += piece_, total += piece_)
                if (!vmm::map_host(a.base + a.backed, piece_)) return false;
        cells_ = cells;
        return true;
    }
    /// Gives back what lies past `cells`. The caller has made sure no work reads or writes it.
    bool unmap(int64_t cells) {
        cells_ = std::min(cells_, std::max<int64_t>(cells, 0));
        for (Array& a : arrays_)
            for (const uint64_t to = want(a, cells_); a.backed > to; a.backed -= piece_, total -= piece_)
                if (!vmm::unmap_only(a.base + a.backed - piece_, piece_)) return false;
        return true;
    }

private:
    struct Array {
        uint8_t* base;
        uint64_t range, page, backed;
    };
    uint64_t up(uint64_t n) const { return (n + piece_ - 1) / piece_ * piece_; }
    uint64_t want(const Array& a, int64_t cells) const {
        return std::min(a.range, up((uint64_t) ((cells + page_size_ - 1) / page_size_) * a.page));
    }
    std::vector<Array> arrays_;
    uint64_t piece_ = 0;
    int64_t pages_ = 0, page_size_ = 1, cells_ = 0;
};

}  // namespace basalt::core
