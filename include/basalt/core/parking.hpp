// Large private CUDA allocations whose addresses survive a managed image handoff.
// Ordinary launches keep the original allocator. Only single-card managed workers
// opt in. The owner of a segmented allocation retains its original token, while
// this table owns the current physical handle until the segment is removed.
#pragma once
#include "basalt/core/vmm.hpp"
#include "basalt/platform/memory.hpp"
#include <algorithm>
#include <cstdlib>
#include <map>
#include <chrono>
#include <future>
#include <functional>
#include <vector>
#include <mutex>

namespace basalt::core::parking {
using Handle = unsigned long long;
struct Range {
    uint64_t bytes;
    Handle token, backing;
};
inline std::map<uint8_t*, Range> ranges;
inline std::mutex lock;
inline bool enabled() {
    static const bool on = std::getenv("STAGEHAND_KV_CHANNEL") && std::getenv("STAGEHAND_PARK");
    return on;
}

inline Handle map(uint8_t* p, uint64_t n) {
    const Handle h = vmm::map(p, n);
    if (h && enabled()) {
        std::lock_guard guard(lock);
        ranges.emplace(p, Range{n, h, h});
    }
    return h;
}
inline bool unmap(uint8_t* p, uint64_t n, Handle token) {
    if (!enabled()) return vmm::unmap(p, n, token);
    std::lock_guard guard(lock);
    auto it = ranges.find(p);
    if (it == ranges.end() || it->second.token != token || it->second.bytes != n ||
        !vmm::unmap(p, n, it->second.backing)) return false;
    ranges.erase(it);
    return true;
}

inline cudaError_t allocate(void** dst, size_t bytes) {
    if (enabled() && bytes >= (2u << 20)) {
        const auto g = vmm::granularity();
        if (g && bytes <= SIZE_MAX - (g - 1)) {
            const auto n = (bytes + g - 1) / g * g;
            if (auto* p = vmm::reserve(n)) {
                if (map(p, n)) {
                    *dst = p;
                    return cudaSuccess;
                }
                vmm::release_range(p, n);
            }
        }
    }
    return cudaMalloc(dst, bytes);
}
inline void free_device(void* ptr) {
    if (enabled()) {
        std::lock_guard guard(lock);
        auto* p = static_cast<uint8_t*>(ptr);
        auto it = ranges.find(p);
        if (it != ranges.end()) {
            const auto r = it->second;
            if (vmm::unmap(p, r.bytes, r.backing)) vmm::release_range(p, r.bytes);
            ranges.erase(it);
            return;
        }
    }
    cudaFree(ptr);
}

// Keep the expensive page lock across switches, but never rely on old
// contents. Expert slots and scratch can change between two image batches.
constexpr uint64_t GiB = 1ull << 30;
struct Buffer {
    uint8_t* data = nullptr;
    uint64_t capacity = 0;
};
inline Buffer host;
inline std::future<Buffer> pending;
inline uint64_t footprint() {
    uint64_t total = 0;
    for (const auto& [p, r] : ranges) total += r.bytes;
    return total;
}
// Some immutable weights already have a resident source. Re-evaluate the
// slot table at each barrier, since prompt loans can change the assignment.
// A source without data marks bytes nobody will read again: they are not
// copied and come back zeroed.
struct Source {
    const uint8_t* data;
    uint64_t bytes;
};
using Sources = std::map<uintptr_t, Source>;
inline std::function<void(Sources&)> resident;
// Runs once every address is backed again, before any request.
inline std::function<bool()> woken;
// The tokens each slot still holds. A slot missing here keeps everything.
inline std::vector<int64_t> held;
struct Copy {
    uint8_t* device;
    const uint8_t* existing;
    uint64_t bytes;
    bool dropped = false;
};
struct Plan {
    std::vector<Copy> copies;
    uint64_t needed = 0;
    Plan() {
        Sources sources;
        if (resident) resident(sources);
        for (auto& [p, r] : ranges) {
            auto at = reinterpret_cast<uintptr_t>(p);
            const auto end = at + r.bytes;
            auto save = [&](uintptr_t limit) {
                if (at < limit) {
                    copies.push_back({reinterpret_cast<uint8_t*>(at), nullptr, limit - at});
                    needed += limit - at;
                    at = limit;
                }
            };
            // An elastic cache maps segments smaller than a few blobs. Take the
            // part of each source inside this range, including one that began
            // in the range before it. Every range is mapped before any copy.
            auto it = sources.upper_bound(at);
            if (it != sources.begin()) --it;
            for (; it != sources.end() && it->first < end; ++it) {
                const auto& [addr, src] = *it;
                const auto from = std::max(at, addr), to = std::min<uintptr_t>(end, addr + src.bytes);
                if (from >= to) continue;
                save(from);
                copies.push_back({reinterpret_cast<uint8_t*>(from), src.data ? src.data + (from - addr) : nullptr,
                                  to - from, !src.data});
                at = to;
            }
            save(end);
        }
    }
};
inline Buffer pin(uint64_t total) {
    uint8_t* p = nullptr;
    if (total && platform::pinnable_memory() >= total + 12 * GiB &&
        cudaSetDevice(0) == cudaSuccess && cudaMallocHost((void**)&p, total) == cudaSuccess)
        return {p, total};
    (void) cudaGetLastError();
    return {};
}
// Only the idle reader accesses host and pending. The allocation task gets
// just the size, never the model, control channel or device pointers.
inline uint64_t requested() {
    std::lock_guard guard(lock);
    if (footprint() < 12 * GiB) return 0;
    const auto n = Plan().needed;
    return resident ? std::min(footprint(), n + GiB) : n;
}
inline void prepare(uint64_t limit = UINT64_MAX) {
    if (!enabled() || pending.valid() || host.data) return;
    std::lock_guard guard(lock);
    if (footprint() < 12 * GiB) return;
    auto n = Plan().needed;
    // Leave some room for changes in which expert slots have a resident
    // twin after the first real prompt. Never spend the admission margin.
    if (n && resident && platform::pinnable_memory() >= n + 13 * GiB)
        n = std::min(footprint(), n + GiB);
    if (!n || n > limit || platform::pinnable_memory() < n + 12 * GiB) return;
    try { pending = std::async(std::launch::async, pin, n); }
    catch (const std::system_error&) {}  // optional optimization
}
inline void discard() {
    if (host.data) cudaFreeHost(host.data);
    host = {};
}
inline void idle(uint64_t limit = UINT64_MAX) {
    if (pending.valid() && pending.wait_for(std::chrono::seconds(0)) == std::future_status::ready)
        host = pending.get();
    if (host.data && (host.capacity > limit || platform::available_memory() < 12 * GiB)) discard();
}

// Called only at the managed idle barrier. No request can observe missing
// mappings. After the first unmap a failure must retire the entire worker.
// Its independently committed checkpoint is still owned by the host.
template<class Wait>
bool park(Wait wait, uint64_t limit = UINT64_MAX) {
    if (!enabled()) return false;
    std::lock_guard guard(lock);
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    auto millis = [&] { return uint64_t(std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - start).count()); };
    const auto total = footprint();
    if (pending.valid()) host = pending.get();
    if (total < 12 * GiB || platform::available_memory() < 12 * GiB) return false;
    const auto before = host.capacity;
    const Plan plan;
    if (!limit || plan.needed > limit) return false;
    if (host.capacity < plan.needed) {
        discard();
        host = pin(plan.needed);
    }
    if (host.capacity < plan.needed || platform::available_memory() < 12 * GiB) return false;
    int device = -1;
    cudaStream_t stream = nullptr;
    if (cudaGetDevice(&device) != cudaSuccess || device != 0 || cudaDeviceSynchronize() != cudaSuccess ||
        cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) return false;
    const auto setup = millis();
    uint64_t off = 0;
    for (const auto& c : plan.copies) {
        if (c.existing || c.dropped) continue;
        if (cudaMemcpyAsync(host.data + off, c.device, c.bytes, cudaMemcpyDeviceToHost, stream) != cudaSuccess)
            std::_Exit(70);
        off += c.bytes;
    }
    if (cudaStreamSynchronize(stream) != cudaSuccess) std::_Exit(70);
    const auto copied = millis();
    for (auto& [p, r] : ranges) {
        if (!vmm::unmap(p, r.bytes, r.backing)) std::_Exit(71);
        r.backing = 0;
    }
    size_t available = 0, capacity = 0;
    if (cudaMemGetInfo(&available, &capacity) != cudaSuccess || available < 18 * GiB) std::_Exit(72);
    wait(total, available, before, setup, copied - setup, millis() - copied);
    off = 0;
    for (auto& [p, r] : ranges) {
        r.backing = vmm::map(p, r.bytes);
        if (!r.backing) std::_Exit(73);
    }
    for (const auto& c : plan.copies) {
        if (c.dropped) {
            if (cudaMemsetAsync(c.device, 0, c.bytes, stream) != cudaSuccess) std::_Exit(73);
            continue;
        }
        const auto* src = c.existing ? c.existing : host.data + off;
        if (cudaMemcpyAsync(c.device, src, c.bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess)
            std::_Exit(73);
        if (!c.existing) off += c.bytes;
    }
    if (cudaStreamSynchronize(stream) != cudaSuccess || cudaStreamDestroy(stream) != cudaSuccess) std::_Exit(74);
    if (woken && !woken()) std::_Exit(74);
    return true;
}
}
