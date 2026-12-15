#pragma once
#include "MetalExecutor.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace resident {
namespace metal_abi {
struct alignas(8) Pair { uint32_t high,low; };
struct alignas(8) SlotId { uint32_t low,high; };
struct Work { int src,dst; Pair draw; SlotId id; };
struct Move { int src,dst,slot; };
struct Diffusion { int count,vacant; };
struct VolumeStep {
    int count,selected; uint32_t last,event;
    int vacant,pad; Pair seed,move;
};
struct DrawBatch { int count,stride; Pair seed; uint32_t first,pad; };
struct Proposal { uint32_t small,large; Pair draw; };
static_assert(sizeof(DrawBatch)==24 && offsetof(DrawBatch,first)==16 && sizeof(Proposal)==16,
              "Metal proposal batch ABI");
struct Channel { int partner,product; Pair threshold; };
struct Parameters {
    int selected; uint32_t event; int count,channels;
    Pair move,seed; uint32_t last,generate;
    int location[MAX_SP]; Channel rules[MAX_RR];
};
static_assert(sizeof(Particle)==16 && offsetof(Particle,id)==8,"Metal particle ABI");
static_assert(sizeof(Work)==24 && sizeof(Channel)==16 && sizeof(Parameters)==1192,"Metal dispatch ABI");
static_assert(sizeof(VolumeStep)==40 && offsetof(VolumeStep,seed)==24,"Metal batch ABI");
static_assert(sizeof(Move)==12 && sizeof(Diffusion)==8,"Metal diffusion ABI");

// Only a model with no rules and exclusively volume walkers can assume that
// a particle has one source, a fixed identity and at most one move per event.
inline bool volume_only(const Model& m) {
    if(m.rules)return false;
    for(int s=0;s<m.species;++s)
        if(std::isfinite(m.sp[s].dt) && m.sp[s].dimension!=3)return false;
    return true;
}

// Partition the initial snapshot, before any write. Every initially vacant
// destination has exactly one winner: its first accepted incoming slot.
// A molecule cannot leave its new site again in this event. Only an earlier
// walker can vacate an initially occupied destination for a later walker.
inline Diffusion prepare_volume(View v, Move* jobs, std::vector<int>& deferred) {
    const int location=v.m->sp[v.s->selected].location;
    Diffusion cfg{0,-location-1};
    deferred.clear();
    for(int i=0;i<v.s->high;++i) {
        const Attempt& a=v.a[i];
        if(!a.pending || a.draw>v.s->alpha || a.source==a.target)continue;
        const int j=v.owner[a.target];
        if(j==cfg.vacant)jobs[cfg.count++]={a.source,a.target,i};
        else if(j>=0 && j<i && v.a[j].pending)deferred.push_back(i);
    }
    return cfg;
}

inline void finish_volume(View v, const std::vector<int>& deferred) {
    for(int i:deferred)apply_attempt<true>(v,i);
}

// The CPU evaluates the original binary64 sums in their original order.
// For x = k / 2^53, x <= p iff k <= floor(p * 2^53). Saturating p above
// one is exact. This avoids dependence on GPU floating-point precision.
inline Pair limit(double p) {
    auto x=uint64_t(std::ldexp(std::min(1.0,p),53));
    return {uint32_t(x>>32),uint32_t(x)};
}

inline Pair seed_words(uint64_t seed) {
    return {uint32_t(seed>>32),uint32_t(seed)};
}

inline VolumeStep volume_step(View v,uint32_t last) {
    return {v.s->high,v.s->selected,last,uint32_t(v.s->event),
            -1-v.m->sp[v.s->selected].location,0,seed_words(v.s->seed),limit(v.s->alpha)};
}

// Each packet contains an unbiased direction rank for every possible degree
// (1..12) and the original 53-bit acceptance draw. No future membership,
// diffusion clock, eligible voxel or reaction outcome is predicted.
inline void decode_proposal(const View& v,int slot,const Proposal& proposal,Attempt& a) {
    const auto& walker=v.m->sp[v.s->selected];
    const int src=v.p[slot].site;
    uint32_t bits=0;
    int n=12;
    if(walker.dimension!=3) {
        if(!v.surface){prepare_attempt(v,slot,a);return;}
        bits=v.surface[src];
        n=bit_count(bits);
    }
    // A small first word may require rejection for this degree. Recreate
    // its local Philox stream, including the zero-neighbor convention.
    if(!n || proposal.large==UINT32_MAX){prepare_attempt(v,slot,a);return;}
    int d=int(((n<=8 ? proposal.small : proposal.large)>>(4*((n-1)&7)))&15u);
    if(walker.dimension!=3) {
        for(int k=0;k<12;++k)if((bits&(1u<<k)) && !d--){d=k;break;}
    }
    const uint64_t draw=(uint64_t(proposal.draw.high)<<32)|proposal.draw.low;
    const bool shell=walker.dimension==3 && walker.recruits &&
        (!v.surface || (v.surface[src]&(1u<<d)));
    a={src,v.neighbors[src*12+d],1,shell?14:2,v.p[slot].id,std::ldexp(double(draw),-53)};
}

inline int commit_proposals(const View& v,const Proposal* proposals) {
    // Snapshot particle identities before committing in ascending slot order.
    // A product created by another slot cannot use the old molecule's draw.
    const int high=v.s->high,selected=v.s->selected;
    int used=0;
    for(int i=0;i<high;++i) {
        if(v.p[i].species==selected)decode_proposal(v,i,proposals[i],v.a[i]);
        else v.a[i].pending=0;
    }
    for(int i=0;i<high;++i)if(v.a[i].pending) {
        apply_attempt(v,i);
        v.a[i].pending=0;
        ++used;
    }
    return used;
}

inline Parameters prepare(View v, Work* jobs, bool generate=false) {
    Parameters cfg{};
    cfg.selected=v.s->selected;cfg.event=uint32_t(v.s->event);
    cfg.count=v.s->high;cfg.move=limit(v.s->alpha);
    cfg.seed=seed_words(v.s->seed);cfg.last=uint32_t(cfg.count);
    // Bit 0 generates proposals, 1 selects a surface direction, 2 tests
    // recruitment, 3 conservatively reserves every target without a mask.
    const Species& walker=v.m->sp[cfg.selected];
    if(generate)cfg.generate=1u | (walker.dimension==3 ? 0u : 2u) |
        (walker.recruits ? (v.surface ? 4u : 12u) : 0u);
    double sum[MAX_SP]={};
    for(int i=0;i<v.m->species;++i)cfg.location[i]=v.m->sp[i].location;
    for(int j=0;j<v.m->rules;++j) {
        const Rule& r=v.m->rr[j];
        if(r.order!=2 || (r.a!=cfg.selected && r.b!=cfg.selected))continue;
        int partner=r.a==cfg.selected?r.b:r.a;
        sum[partner]+=r.probability*v.s->alpha;
        cfg.rules[cfg.channels++]={partner,r.p,limit(sum[partner])};
    }
    if(!generate)for(int i=0;i<cfg.count;++i) {
        const Attempt& a=v.a[i];
        // A two-product contact reads the target's 12 neighbors. Mark it
        // for ordered host placement, reserving its entire footprint first.
        jobs[i]=a.pending ? Work{a.source,a.span==14 ? -1-a.target : a.target,
                                limit(a.draw),{uint32_t(a.id),uint32_t(a.id>>32)}} : Work{-1,-1,{},{}};
    }
    return cfg;
}

inline void ordered_retry(View v,int slot,const Work& job) {
    const uint64_t draw=(uint64_t(job.draw.high)<<32)|job.draw.low;
    const uint64_t id=(uint64_t(job.id.high)<<32)|job.id.low;
    const Attempt a{job.src,job.dst<0?-1-job.dst:job.dst,1,job.dst<0?14:2,id,
                    std::ldexp(double(draw),-53)};
    apply_attempt(v,slot,a);
}
}
}
