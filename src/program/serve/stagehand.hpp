// Private, same-build, single-GPU interchange. Host allocates and locks every
// destination before publishing its name. Nothing is a file or a public route.
#pragma once
#include "basalt/core/parking.hpp"
#include "session_runtime.hpp"
#include <windows.h>
#include <atomic>
#include <stdexcept>
namespace basalt::program::serve {
namespace stagehand {
using namespace basalt::core;
inline void require(bool ok) { if (!ok) throw std::runtime_error("checkpoint refused"); }
struct View {
    HANDLE h{};
    void* p{};
    View(const char* name, size_t n, DWORD access) {
        h = OpenFileMappingA(access,FALSE,name);
        if (h) p = MapViewOfFile(h,access,0,0,n);
    }
    ~View(){ if(p) UnmapViewOfFile(p); if(h) CloseHandle(h); }
};
struct Control {
    std::atomic<unsigned> phase;
    unsigned count;
    uint64_t bytes;
    char name[80];
};
static_assert(sizeof(Control)==96);
// Only the versioned host maps this suffix. The first 96 bytes and KV
// phases stay compatible with hosts that do not negotiate a RAM budget.
struct Managed {
    Control kv;
    std::atomic<uint64_t> requested, held, budget, preparing;
};
static_assert(sizeof(Managed) == 128 && std::atomic<uint64_t>::is_always_lock_free);
struct Codec {
    unsigned char* base;
    size_t cap, offset=0;
    bool read=false;
    void raw(void* p,size_t n) {
        require(n<=cap-offset);
        if (base && n) {
            if(read) std::memcpy(p,base+offset,n);
            else std::memcpy(base+offset,p,n);
        }
        offset+=n;
    }
    template<class T> void field(T& t) { raw(&t,sizeof(t)); }
    template<class V> void vec(V& v) {
        size_t n=v.size(); field(n);
        require(n<=(cap-offset)/sizeof(*v.data()));
        if(read) v.resize(n);
        raw(v.data(),n*sizeof(*v.data()));
    }
    void checkpoint(ConversationCheckpoint& c) {
        require(c.stage_parts.empty());
        field(c.source); field(c.used); field(c.anchor);
        vec(c.ids); vec(c.imgs);
        vec(c.state_a); vec(c.state_b); vec(c.state_c); vec(c.state_d); vec(c.state_e);
    }
    void image(SavedConversation& s) {
        require(s.stage_images.empty());
        uint64_t magic=0x53484b5600000001ull; field(magic); require(magic==0x53484b5600000001ull);
        field(s.geometry); field(s.layer_lo); field(s.layer_hi); field(s.cvec);
        checkpoint(s.live);
        size_t n=s.checkpoints.size(); field(n); require(n<=128);
        if(read) s.checkpoints.resize(n);
        for(auto& c:s.checkpoints) checkpoint(c);
        n=s.kv.size(); field(n); require(n>0 && n<=256);
        if(read) s.kv.resize(n);
        for(auto& k:s.kv) {
            field(k.format); field(k.cells); field(k.heads); field(k.head_dim);
            field(k.page_size); field(k.pooled_rows); field(k.idx_dim); field(k.held_from);
            for(auto b:{&k.k,&k.v,&k.k_scale,&k.v_scale,&k.pooled}) {
                size_t len=b->size(); field(len); require(len<=cap-offset);
                if(read) b->resize_for_overwrite(len);
                require(b->visit(0,len,[&](uint8_t* p,size_t bytes,size_t){raw(p,bytes);return true;}));
            }
        }
    }
};
inline void send(Control& ctl,SavedConversation& image) {
    Codec sizing{nullptr,SIZE_MAX};
    sizing.image(image);
    ctl.bytes=sizing.offset;
    ctl.phase.store(2);
    for(int i=0;ctl.phase.load()==2 && i<30000;++i) Sleep(1);
    require(ctl.phase.load()==3);
    View dest(ctl.name,sizing.offset,FILE_MAP_WRITE);
    require(dest.p!=nullptr);
    Codec out{(unsigned char*)dest.p,sizing.offset};
    out.image(image);
    require(out.offset==sizing.offset);
    ++ctl.count;
}
}

void SessionRuntime::stagehand_poll() {
    using namespace stagehand;
    static const bool managed = std::getenv("STAGEHAND_RESIDENCY_V1") && core::parking::enabled();
    static View channel(std::getenv("STAGEHAND_KV_CHANNEL"), managed ? sizeof(Managed) : sizeof(Control), FILE_MAP_ALL_ACCESS);
    auto* c=(Control*)channel.p;
    if(!c) return;
    unsigned op=c->phase.load();
    auto* policy = managed ? static_cast<Managed*>(channel.p) : nullptr;
    const auto budget = policy ? policy->budget.load() : UINT64_MAX;
    if (core::parking::enabled()) core::parking::idle(budget);
    if (policy) {
        using namespace core::parking;
        using Clock = std::chrono::steady_clock;
        static Clock::time_point retry;
        // Publish a finished buffer before clearing its mark. The host would
        // otherwise see the memory gone and withdraw the grant it came from.
        policy->held.store(host.capacity);
        if (!pending.valid()) policy->preparing.store(0);
        // A grant can arrive after startup or return after a pressure event.
        // Only prepare from idle, never in a save or while the model is asleep.
        if (!budget) retry = {};
        if (op == 5 && budget && !host.data && !pending.valid() && Clock::now() >= retry) {
            retry = Clock::now() + std::chrono::seconds(30);
            policy->preparing.store(budget);
            prepare(budget);
            if (!pending.valid()) policy->preparing.store(0);
        }
    }
    // How much of each slot a sleep must keep. The live conversation is slot 0's.
    auto measure = [&] {
        auto& held = core::parking::held;
        held.assign(std::max<size_t>(bs.size(), 1), 0);
        for (size_t i = 0; i < bs.size(); ++i)
            held[i] = bs[i].active || bs[i].partial ? INT64_MAX : bs[i].cached ? (int64_t) bs[i].ids.size() : 0;
        if (live_ok) held[0] = std::max(held[0], (int64_t) live.size());
    };
    // Park only once settled. Block the idle reader itself so
    // HTTP work cannot reach CUDA while the address ranges are unbacked.
    if (op == 8) {
        measure();
        const bool ok = core::parking::park([&](uint64_t bytes, uint64_t free, uint64_t before, uint64_t setup, uint64_t copy, uint64_t release) {
            c->bytes = bytes;
            // The name is unused after export. Publish only numeric diagnostics.
            const uint64_t stats[] = {core::parking::host.capacity, before, setup, copy, release};
            std::memcpy(c->name, stats, sizeof(stats));
            c->count = unsigned(free >> 20);
            if (policy) policy->held.store(core::parking::host.capacity);
            c->phase.store(9);
            while (c->phase.load() == 9) {
                if (platform::available_memory() < (6ull << 30)) {
                    c->phase.store(6);
                    std::_Exit(75);
                }
                Sleep(50);
            }
            if (c->phase.load() != 10) std::_Exit(76);
        }, budget);
        if (!ok) {
            std::lock_guard guard(core::parking::lock);
            c->bytes = core::parking::footprint();
            c->count = unsigned(platform::pinnable_memory() >> 20);
        }
        c->phase.store(ok ? 5 : 6);
        return;
    }
    if(op!=1 && op!=4 && op!=7 && op!=11) return;
    int prev=active_slot();
    try {
        require(!disk.enabled() && conversations.has_value() && !batch_on());
        finish_park_prefault(true);
        ckd_finish();
        if(op==1) {
            c->count=0;
            for(auto& x:conversations->retained()) send(*c,x);
            auto save=[&](int i,auto& ids,auto& history,bool cv){
                if(ids.empty()) return;
                set_active(i);
                SavedConversation image;
                // The completed reply may contain private reasoning. Resume at
                // its prompt checkpoint and feed only the next eligible suffix.
                const ConvCheckpoint* end=nullptr;
                for(auto& k:history) if(k.source==ConvCheckpoint::kTurnEnd &&
                    (!end || k.ids.size()>end->ids.size())) end=&k;
                require(end!=nullptr);
                require(end->ids.size()<=ids.size() && std::equal(end->ids.begin(),end->ids.end(),ids.begin()));
                image.live=*end;
                image.cvec=cv;
                for(auto& k:history) if(k.ids.size()<end->ids.size()) image.checkpoints.push_back(k);
                require(session().save_cells(image.kv,(int64_t)end->ids.size()).ok());
                send(*c,image);
            };
            if(live_ok && (bs.empty() || !bs.front().cached)) save(0,live,checks,cvec_cached);
            for(size_t i=0;i<bs.size();++i) {
                auto& b=bs[i]; require(!b.active && !b.partial);
                if(b.cached) save((int)i,b.ids,b.checks,b.cvec);
            }
        } else if(op==4) {
            View src(c->name,c->bytes,FILE_MAP_READ);
            require(src.p!=nullptr);
            Codec in{(unsigned char*)src.p,c->bytes,0,true};
            SavedConversation s;
            in.image(s); require(in.offset==c->bytes);
            // Exercise the actual device importer before the host releases its
            // last independent copy. Only use a spare slot on the new worker.
            size_t slot=1;
            while(slot<bs.size() && (bs[slot].cached || bs[slot].active || bs[slot].partial)) ++slot;
            require(slot<bs.size());
            set_active((int)slot);
            const auto n=(int64_t)s.live.ids.size();
            require(n>0 && n<=o.max_context && running_state_fits(n, s.live.state_a.size()));
            for(auto& k:s.checkpoints) {
                require(k.ids.size()<=s.live.ids.size() &&
                    std::equal(k.ids.begin(),k.ids.end(),s.live.ids.begin()) &&
                    running_state_fits((int64_t)k.ids.size(), k.state_a.size()));
            }
            require(session().restore_cells(s.kv,n).ok());
            require(restore_running_from(s.live.state_a,n).ok());
            require(session().set_history(s.live.ids.data(),n).ok());
            session().kv_trim(0);
            conversations->import_retained(std::move(s));
        }
        else if (op == 11) {
            // Sleep keeps every conversation in this process, so nothing is
            // exported. Only make sure no slot is still working.
            for (auto& b : bs) require(!b.active && !b.partial);
        }
        set_active(prev);
        if ((op == 1 || op == 11) && core::parking::enabled()) c->bytes = 0x5041524b;
        // Startup tells the host that this engine knows phase 11.
        if ((op == 4 || op == 7) && policy) c->bytes = 0x5041524c;
        measure();
        if (policy && op != 4) policy->requested.store(core::parking::requested());
        c->phase.store(5);
        if (!policy && op == 7) core::parking::prepare();
    } catch(...) { set_active(prev); c->phase.store(6); }
}
}
