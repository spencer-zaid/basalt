// Exercise streamed pool accounting and allocation failures without a GPU.
#include "basalt/models/qwen4exp/decode/kv_host.hpp"
#include <cstdlib>
#include <set>

using basalt::core::KvHost;
static std::set<uint8_t*> mapped;
static int left = 100;
static void check(bool ok) { if (!ok) std::abort(); }

namespace basalt::core::vmm {
uint64_t granularity() { return 64; }
uint64_t host_granularity() { return 32; }
uint8_t* reserve(uint64_t bytes, uint64_t) { return new uint8_t[bytes]; }
bool release_range(uint8_t* p, uint64_t) { delete[] p; return true; }
bool map_host(uint8_t* p, uint64_t bytes) {
    if (!left) return false;
    --left;
    check(bytes == 64 && mapped.insert(p).second);
    return true;
}
bool unmap_only(uint8_t* p, uint64_t bytes) {
    check(bytes == 64 && mapped.erase(p) == 1);
    return true;
}
}  // namespace basalt::core::vmm

int main() {
    {
        KvHost h;
        check(h.open({16, 32}, 9, 4));
        auto* base = h.array(0);
        check(h.cells() == 0 && KvHost::total == 0);
        check(h.grow_bytes(8) == 128 && h.map(8));
        check(h.grow_bytes(9) == 64 && h.map(9));
        check(h.map(1) && h.cells() == 9 && KvHost::total == 192);
        left = 1;
        check(!h.map(36) && h.cells() == 9 && KvHost::total == 256);
        left = 10;
        check(h.map(36) && h.cells() == 36 && KvHost::total == 512);
        check(h.spare_bytes(8) == 384 && h.unmap(8));
        check(KvHost::total == 128 && h.array(0) == base);
        check(h.unmap(0) && mapped.empty() && h.map(17));
    }
    check(mapped.empty() && KvHost::total == 0);
}
