#ifndef LSYM_CPU_SHADER_TEST
#include <metal_stdlib>
using namespace metal;
#endif

// These layouts are checked by MetalExecutor.mm. A uniform draw is a 53-bit
// integer, stored as two 32-bit halves, high half first. No float rounding.
struct Particle { int site, species; uint2 id; };
struct Work { int src, dst; uint2 draw; };
struct Move { int src, dst, slot; };
struct Diffusion { int count, vacant; };
struct Channel { int partner, product; uint2 threshold; };
struct Parameters {
    int selected; uint event_id; int count; int channels;
    uint2 move; int location[32]; Channel rules[64];
};
inline bool accepts(uint2 draw, uint2 limit) {
    return draw.x<limit.x || (draw.x==limit.x && draw.y<=limit.y);
}

// Sources are unique and disjoint from the initially vacant destinations.
// Reserve only destinations, always by original slot, never by arrival.
kernel void reserve_volume(device const Move* moves [[buffer(0)]],
                           device atomic_uint* locks [[buffer(1)]],
                           constant Diffusion& cfg [[buffer(2)]],
                           uint i [[thread_position_in_grid]]) {
    if(i>=uint(cfg.count))return;
    Move job=moves[i];
    atomic_fetch_min_explicit(locks+job.dst,uint(job.slot),memory_order_relaxed);
}

kernel void apply_volume(device const Move* moves [[buffer(0)]],
                         device atomic_uint* locks [[buffer(1)]],
                         constant Diffusion& cfg [[buffer(2)]],
                         device Particle* particles [[buffer(3)]],
                         device int* owner [[buffer(4)]],
                         uint i [[thread_position_in_grid]]) {
    if(i>=uint(cfg.count))return;
    Move job=moves[i];
    if(atomic_load_explicit(locks+job.dst,memory_order_relaxed)!=uint(job.slot))return;
    owner[job.src]=cfg.vacant;
    owner[job.dst]=job.slot;
    particles[job.slot].site=job.dst;
    // The reserve encoder has completed. A losing lane can observe either
    // the winner or this sentinel, neither of which equals its own slot.
    atomic_store_explicit(locks+job.dst,~0u,memory_order_relaxed);
}

kernel void reserve_sites(device const Work* work [[buffer(0)]],
                          device atomic_uint* locks [[buffer(1)]],
                          constant Parameters& cfg [[buffer(2)]],
                          uint i [[thread_position_in_grid]]) {
    if (i>=uint(cfg.count) || work[i].src<0) return;
    atomic_fetch_min_explicit(locks+work[i].src,i,memory_order_relaxed);
    atomic_fetch_min_explicit(locks+work[i].dst,i,memory_order_relaxed);
}

// A separate compute encoder establishes the reservation/apply boundary.
// A winner has exclusive access to both sites. Other attempts keep their
// original slot and draw for ordered completion on the shared buffers.
kernel void apply_sites(device Work* work [[buffer(0)]],
                        device atomic_uint* locks [[buffer(1)]],
                        constant Parameters& cfg [[buffer(2)]],
                        device Particle* particles [[buffer(3)]],
                        device int* owner [[buffer(4)]],
                        uint i [[thread_position_in_grid]]) {
    if (i>=uint(cfg.count)) return;
    Work job=work[i];
    if (job.src<0 || atomic_load_explicit(locks+job.src,memory_order_relaxed)!=i ||
        atomic_load_explicit(locks+job.dst,memory_order_relaxed)!=i) return;
    work[i].src=-1;
    if (job.src==job.dst) return;
    int a=cfg.selected, j=owner[job.dst];
    int b=j<0 ? -j-1 : particles[j].species;
    if (b==cfg.location[a]) {
        if (accepts(job.draw,cfg.move)) {
            owner[job.src]=-b-1;
            owner[job.dst]=int(i);
            particles[i].site=job.dst;
        }
        return;
    }
    for (int k=0;k<cfg.channels;++k) {
        Channel ch=cfg.rules[k];
        if (ch.partner!=b || !accepts(job.draw,ch.threshold)) continue;
        int target=-1;
        if (ch.product>=0) {
            int loc=cfg.location[ch.product];
            if (b==loc || cfg.location[b]==loc) target=job.dst;
            else if (a==loc || cfg.location[a]==loc) target=job.src;
            if (target<0) return;
        }
        // Identical clear/product semantics to ResidentCore::bimolecular.
        int support=ch.product<0 ? -1 : cfg.location[ch.product];
        if (a!=support || target!=job.src) {
            particles[i].species=-1;
            owner[job.src]=-cfg.location[a]-1;
        }
        if (b!=support || target!=job.dst) {
            if (j>=0) particles[j].species=-1;
            owner[job.dst]=-cfg.location[b]-1;
        }
        if (ch.product>=0) {
            particles[i].site=target;
            particles[i].species=ch.product;
            particles[i].id=uint2(i+1u,cfg.event_id);
            owner[target]=int(i);
        }
        return;
    }
}
