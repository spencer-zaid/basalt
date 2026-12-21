#pragma once
#include <cstdlib>
#include <new>
#include <cstring>
#include "basalt/platform/memory.hpp"

namespace basalt::core {
inline bool stagehand() {
    static bool enabled = std::getenv("STAGEHAND_KV_CHANNEL") != nullptr;
    return enabled;
}
// Dedicated pages. Never unlock a neighbouring allocation or fill an unpinned range.
inline void* kv_alloc(size_t n) {
    if (n > size_t(-1) - 4095) throw std::bad_alloc();
    n = (n + 4095) & ~size_t(4095);
    void* p = ::operator new(n, std::align_val_t(4096));
    auto r = basalt::platform::lock_resident(p, n);
    if (r.locked_bytes != n) {
        if (r.locked_bytes) basalt::platform::unlock_resident(p, r.locked_bytes);
        ::operator delete(p, std::align_val_t(4096));
        throw std::bad_alloc();
    }
    return p;
}
inline void kv_free(void* p, size_t n) noexcept {
    n = (n + 4095) & ~size_t(4095);
    for (volatile unsigned char* q = (volatile unsigned char*)p; q < (unsigned char*)p+n; ++q) *q = 0;
    basalt::platform::unlock_resident(p, n);
    ::operator delete(p, std::align_val_t(4096));
}
}
