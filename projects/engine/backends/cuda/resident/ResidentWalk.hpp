#pragma once
#include "ResidentCore.hpp"

namespace resident {
// A local block and a cooperative grid use the same transaction protocol.
// All lanes (including padding) participate in ballots and every barrier.
__device__ inline void append_slots(int* queue,int* count,int slot,bool keep) {
    unsigned mask=__ballot_sync(0xffffffffu,keep);
    if(!mask)return;
    unsigned lane=threadIdx.x%32;
    int start=lane==0 ? atomicAdd(count,__popc(mask)) : 0;
    start=__shfl_sync(0xffffffffu,start,0);
    if(keep)queue[start+__popc(mask&((1u<<lane)-1))]=slot;
}

// The newest round dominates every earlier round. Within that round the
// smallest logical slot wins, irrespective of CUDA arrival order.
__device__ inline Ticket priority(unsigned round,int i){
    return (Ticket(round)<<32)|~unsigned(i);
}
__device__ inline void reserve(View v,unsigned round,int i){
    for(int d=0;d<v.a[i].span;++d)
        atomicMax(v.locks+footprint(v,i,d),priority(round,i));
}
__device__ inline bool ready(View v,unsigned round,int i){
    for(int d=0;d<v.a[i].span;++d)
        if(v.locks[footprint(v,i,d)]!=priority(round,i))return false;
    return true;
}
template<class Group>
__device__ inline void next_round(View v,Group group,int rank,int width,unsigned& round){
    if(++round)return;
    // At wraparound nobody may retain an earlier priority. All participants
    // have finished reading the previous round before entering this function.
    for(int i=rank;i<v.m->sites;i+=width)v.locks[i]=0;
    group.sync();
    round=1;
}

template<class Group>
__device__ inline void walk(View v,Group group,int rank,int width) {
    int* sizes=v.active+2*v.m->capacity;
    unsigned round=unsigned(v.locks[v.m->sites]);
    const int groups=groups_for(v.s->high);
    if(rank<2)sizes[rank]=0;
    // counts already belong to this world, including after a checkpoint.
    // Rebuild only the transient index once per launch, not on every walk.
    for(int i=rank;i<groups*(v.m->species+1);i+=width)
        totals(v,i/groups)[i%groups]=0;
    group.sync();
    for(int i=rank;i<words_for(v.s->high)*32;i+=width){
        int sp=i<v.s->high?v.p[i].species:-2;
        if(sp==-1)sp=v.m->species;
        for(int s=0;s<=v.m->species;++s){
            unsigned bits=__ballot_sync(0xffffffffu,sp==s);
            if(!(i%32)){
                bitmap(v,s)[i/32]=bits;
                if(bits)atomicAdd(totals(v,s)+i/(32*GROUP_WORDS),__popc(bits));
            }
        }
    }
    group.sync();
    for(;;){
        if(!rank){
            register_species(v);
            // Empty walks still consume their normal calendar event. No
            // particle draws or transactions exist for those events.
            do { select_event(v); }
            while(!v.s->done && (v.s->selected<0 || !v.s->counts[v.s->selected]));
        }
        group.sync();
        if(v.s->done){
            if(!rank)v.locks[v.m->sites]=round;
            return;
        }
        next_round(v,group,rank,width,round);
        int size=v.s->counts[v.s->selected];
        const uint32_t* selected=bitmap(v,v.s->selected);
        for(int i=rank;i<words_for(v.s->high)*32;i+=width){
            const bool take=(selected[i/32]&(1u<<(i%32)))!=0;
            if(take){initialize_attempt(v,i);reserve(v,round,i);}
            append_slots(v.active,sizes,i,take);
        }
        for(int pass=0;;pass^=1){
            int* pending=v.active+pass*v.m->capacity;
            int* retry=v.active+(1-pass)*v.m->capacity;
            group.sync();
            if(!rank){++v.s->rounds;sizes[pass]=0;}
            for(int j=rank;j<((size+31)&~31);j+=width){
                const int i=j<size ? pending[j] : -1;
                const bool won=i>=0 && ready(v,round,i);
                if(won)apply_attempt(v,i);
                // Only conflicts keep their original slots, IDs, draws and destinations.
                append_slots(retry,sizes+1-pass,i,i>=0 && !won);
            }
            group.sync();
            // The controller may now change the calendar. Queue sizes stay
            // zero until every lane has passed the next controller barrier.
            size=sizes[1-pass];
            if(!size)break;
            next_round(v,group,rank,width,round);
            for(int j=rank;j<size;j+=width)reserve(v,round,retry[j]);
        }
    }
}
}
