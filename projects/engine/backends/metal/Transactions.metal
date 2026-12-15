#ifndef LSYM_CPU_SHADER_TEST
#include <metal_stdlib>
using namespace metal;
#endif

// These layouts are checked by MetalExecutor.mm. A uniform draw is a 53-bit
// integer, stored as two 32-bit halves, high half first. No float rounding.
struct Particle { int site, species; uint2 id; };
struct Work { int src, dst; uint2 draw, id; };
struct Move { int src, dst, slot; };
struct Diffusion { int count, vacant; };
struct VolumeStep {
    int count, selected; uint last, event_id;
    int vacant, pad; uint2 seed, move;
};
struct Channel { int partner, product; uint2 threshold; };
struct Parameters {
    int selected; uint event_id; int count; int channels;
    uint2 move, seed; uint last, generate;
    int location[32]; Channel rules[64];
};
inline bool accepts(uint2 draw, uint2 limit) {
    return draw.x<limit.x || (draw.x==limit.x && draw.y<=limit.y);
}

// Philox4x32-10. The scheduler checks the 32-bit event limit before launch.
// The seed is (high, low). Never map randomness to a hardware lane.
struct Words { uint x,y,z,w; };
inline Words philox(uint2 seed,uint event_id,uint slot,uint block) {
    uint a=event_id,b=0,c=slot,d=block;
    uint k0=seed.y,k1=seed.x;
    for(int r=0;r<10;++r) {
        uint x=mulhi(0xCD9E8D57u,c)^b^k0;
        uint z=mulhi(0xD2511F53u,a)^d^k1;
        b=0xCD9E8D57u*c;d=0xD2511F53u*a;
        a=x;c=z;k0+=0x9E3779B9u;k1+=0xBB67AE85u;
    }
    return Words{a,b,c,d};
}
inline uint2 draw53(uint a,uint b) {
    uint high=a>>5;
    return uint2(high>>6,(high<<26)|(b>>6));
}
struct Sample { uint direction; uint2 draw; };
inline Sample walk_index(uint2 seed,uint event_id,uint i,uint n) {
    // Preserve unbiased rejection, including across Philox block boundaries.
    uint minimum=(0u-n)%n;
    uint block=0;
    Words w=philox(seed,event_id,i,block);
    for(;;) {
        if(w.x>=minimum)return Sample{w.x%n,draw53(w.y,w.z)};
        if(w.y>=minimum)return Sample{w.y%n,draw53(w.z,w.w)};
        Words next=philox(seed,event_id,i,++block);
        if(w.z>=minimum)return Sample{w.z%n,draw53(w.w,next.x)};
        if(w.w>=minimum)return Sample{w.w%n,draw53(next.x,next.y)};
        w=next;
    }
}
inline Sample walk_sample(uint2 seed,uint event_id,uint i) {
    return walk_index(seed,event_id,i,12u);
}

struct DrawBatch { int count,stride; uint2 seed; uint first,pad; };
struct Proposal { uint small,large; uint2 draw; };

// A 4-bit direction rank per neighbor count. For all n <= 12, the rejection
// threshold (2^32 mod n) is < 12. Mark the rare ambiguous word for an exact
// replay by the ordered resolver. Skipped events never consume stream state.
kernel void propose_batch(device Proposal* proposals [[buffer(0)]],
                          constant DrawBatch& cfg [[buffer(1)]],
                          uint i [[thread_position_in_grid]]) {
    if(i>=uint(cfg.count))return;
    const uint stride=uint(cfg.stride);
    Words w=philox(cfg.seed,cfg.first+i/stride,i%stride,0);
    uint lo=0u,hi=0u;
#ifndef LSYM_CPU_SHADER_TEST
#pragma unroll
#endif
    for(uint n=2;n<=8;++n)lo|=(w.x%n)<<(4u*(n-1u));
#ifndef LSYM_CPU_SHADER_TEST
#pragma unroll
#endif
    for(uint n=9;n<=12;++n)hi|=(w.x%n)<<(4u*(n-9u));
    proposals[i]=Proposal{lo,w.x<12u?~0u:hi,draw53(w.y,w.z)};
}

// Each dispatch gets a fresh interval of priorities. Larger tickets win,
// so every older dispatch loses and the lowest slot wins within a step.
struct Path { int src,dst,prior; };
kernel void propose_chain(device Path* paths [[buffer(0)]],
                          device atomic_uint* locks [[buffer(1)]],
                          constant VolumeStep& cfg [[buffer(2)]],
                          device const Particle* particles [[buffer(3)]],
                          device const int* owner [[buffer(4)]],
                          device const int* neighbors [[buffer(5)]],
                          uint i [[thread_position_in_grid]]) {
    if(i>=uint(cfg.count))return;
    if(particles[i].species!=cfg.selected) {paths[i].prior=-2;return;}
    int src=particles[i].site;
    Sample sample=walk_sample(cfg.seed,cfg.event_id,i);
    int dst=neighbors[12*src+int(sample.direction)];
    int j=owner[dst];
    if(dst==src || !accepts(sample.draw,cfg.move) ||
       !(j==cfg.vacant || (j>=0 && j<int(i) && particles[j].species==cfg.selected))) {
        paths[i].prior=-2;
        return;
    }
    paths[i]=Path{src,dst,j<0?-1:j};
    atomic_fetch_max_explicit(locks+dst,cfg.last-i,memory_order_relaxed);
}

// Dependencies strictly descend. The first accepted arrival after the old
// occupant wins iff that occupant vacates the site. No concurrent reads of
// particles or occupancy are needed to follow a chain. A predecessor only
// clears its source when there is no successor that will write it.
kernel void apply_chain(device const Path* paths [[buffer(0)]],
                        device atomic_uint* locks [[buffer(1)]],
                        constant VolumeStep& cfg [[buffer(2)]],
                        device Particle* particles [[buffer(3)]],
                        device int* owner [[buffer(4)]],
                        uint i [[thread_position_in_grid]]) {
    if(i>=uint(cfg.count))return;
    int j=int(i);
    while(j>=0) {
        int next=paths[j].prior;
        if(next==-2 || atomic_load_explicit(locks+paths[j].dst,memory_order_relaxed)!=cfg.last-uint(j))
            return;
        j=next;
    }
    Path p=paths[i];
    if(atomic_load_explicit(locks+p.src,memory_order_relaxed)<=cfg.last-uint(cfg.count))
        owner[p.src]=cfg.vacant;
    owner[p.dst]=int(i);
    particles[i].site=p.dst;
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

kernel void reserve_sites(device Work* work [[buffer(0)]],
                          device atomic_uint* locks [[buffer(1)]],
                          constant Parameters& cfg [[buffer(2)]],
                          device const Particle* particles [[buffer(3)]],
                          device const int* neighbors [[buffer(5)]],
                          device const ushort* masks [[buffer(6)]],
                          uint i [[thread_position_in_grid]]) {
    if(i>=uint(cfg.count))return;
    if(cfg.generate) {
        Particle p=particles[i];
        if(p.species!=cfg.selected){work[i].src=-1;return;}
        Sample sample;
        int target=p.site;
        if(cfg.generate & 2u) {
            uint bits=masks[p.site];
            uint n=popcount(bits);
            if(n) {
                sample=walk_index(cfg.seed,cfg.event_id,i,n);
                // Same ascending direction order as prepare_attempt.
                for(uint k=0;k<sample.direction;++k)bits&=bits-1u;
                target=neighbors[12*p.site+int(ctz(bits))];
            } else {
                Words w=philox(cfg.seed,cfg.event_id,i,0);
                sample=Sample{0u,draw53(w.x,w.y)};
            }
        } else {
            sample=walk_sample(cfg.seed,cfg.event_id,i);
            target=neighbors[12*p.site+int(sample.direction)];
            if((cfg.generate & 4u) && ((cfg.generate & 8u) || (masks[p.site] & (1u<<sample.direction))))
                target=-1-target;
        }
        work[i]=Work{p.site,target,sample.draw,p.id};
    }
    if(work[i].src<0)return;
    uint key=cfg.last-i;
    int dst=work[i].dst;
    atomic_fetch_max_explicit(locks+work[i].src,key,memory_order_relaxed);
    if(dst<0){
        dst=-1-dst;
        for(int d=0;d<12;++d)
            atomic_fetch_max_explicit(locks+neighbors[12*dst+d],key,memory_order_relaxed);
    }
    atomic_fetch_max_explicit(locks+dst,key,memory_order_relaxed);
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
    if (job.src<0 || job.dst<0 ||
        atomic_load_explicit(locks+job.src,memory_order_relaxed)!=cfg.last-i ||
        atomic_load_explicit(locks+job.dst,memory_order_relaxed)!=cfg.last-i) return;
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
