#pragma once
#include "MetalExecutor.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace resident {
namespace metal_abi {
struct alignas(8) Pair { uint32_t high,low; };
struct Work { int src,dst; Pair draw; };
struct Move { int src,dst,slot; };
struct Diffusion { int count,vacant; };
struct Channel { int partner,product; Pair threshold; };
struct Parameters {
    int selected; uint32_t event; int count,channels;
    Pair move; int location[MAX_SP]; Channel rules[MAX_RR];
};
static_assert(sizeof(Particle)==16 && offsetof(Particle,id)==8,"Metal particle ABI");
static_assert(sizeof(Work)==16 && sizeof(Channel)==16 && sizeof(Parameters)==1176,"Metal dispatch ABI");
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

inline Parameters prepare(View v, Work* jobs) {
    Parameters cfg{};
    cfg.selected=v.s->selected;cfg.event=uint32_t(v.s->event);
    cfg.count=v.s->high;cfg.move=limit(v.s->alpha);
    double sum[MAX_SP]={};
    for(int i=0;i<v.m->species;++i)cfg.location[i]=v.m->sp[i].location;
    for(int j=0;j<v.m->rules;++j) {
        const Rule& r=v.m->rr[j];
        if(r.order!=2 || (r.a!=cfg.selected && r.b!=cfg.selected))continue;
        int partner=r.a==cfg.selected?r.b:r.a;
        sum[partner]+=r.probability*v.s->alpha;
        cfg.rules[cfg.channels++]={partner,r.p,limit(sum[partner])};
    }
    for(int i=0;i<cfg.count;++i) {
        const Attempt& a=v.a[i];
        jobs[i]=a.pending ? Work{a.source,a.target,limit(a.draw)} : Work{-1,-1,{}};
    }
    return cfg;
}
}
}
