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
template<bool diffusion=false>
__device__ inline void reserve(View v,unsigned round,int i,const Attempt& a){
    const Ticket key=priority(round,i);
    if(diffusion || a.span==2){
        atomicMax(v.locks+a.source,key);
        atomicMax(v.locks+a.target,key);
        return;
    }
    if(a.span==3){
        // A physical contact is a third read/write site, even when it
        // was vacant at proposal time. Retries reuse its original index.
        atomicMax(v.locks+a.source,key);
        atomicMax(v.locks+a.target,key);
        atomicMax(v.locks+v.partner[i],key);
        return;
    }
    // A mobile surface reads the source neighborhood (13 sites). A
    // possible recruitment also needs the target and its shell (14 sites).
    atomicMax(v.locks+a.source,key);
    if(a.span==14)atomicMax(v.locks+a.target,key);
    const int* shell=v.neighbors+12*(a.span==14?a.target:a.source);
#pragma unroll
    for(int d=0;d<12;++d)atomicMax(v.locks+shell[d],key);
}
template<bool diffusion=false>
__device__ inline bool ready(View v,unsigned round,int i,const Attempt& a){
    const Ticket key=priority(round,i);
    if(diffusion || a.span==2){
        const Ticket src=v.locks[a.source],dst=v.locks[a.target];
        return src==key && dst==key;
    }
    if(a.span==3){
        const Ticket src=v.locks[a.source],dst=v.locks[a.target],contact=v.locks[v.partner[i]];
        return src==key && dst==key && contact==key;
    }
    bool owned=v.locks[a.source]==key;
    if(a.span==14)owned&=v.locks[a.target]==key;
    const int* shell=v.neighbors+12*(a.span==14?a.target:a.source);
#pragma unroll
    for(int d=0;d<12;++d)owned&=v.locks[shell[d]]==key;
    return owned;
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

// A retry stays in the same lane until it commits. No queue compaction
// or grid-wide barrier is needed while one warp or one block owns the tail.
// Use the original slot, never the lane number, to decide each conflict.
template<bool warp,bool diffusion>
__device__ inline void drain_retries(View v,int rank,const int* queue,int size,unsigned ticket){
    int i=rank<size ? queue[rank] : -1;
    int live=size;
    do {
        ++ticket;
        if(!rank)++v.s->rounds;
        if(i>=0 && live>1)reserve<diffusion>(v,ticket,i,v.a[i]);
        if(warp)__syncwarp();
        else __syncthreads();
        if(i>=0 && (live==1 || ready<diffusion>(v,ticket,i,v.a[i]))){
            apply_attempt<diffusion>(v,i);
            i=-1;
        }
        // Completed lanes still participate. Publish all writes before
        // any survivor reads the world in its next attempt.
        if(warp){
            __syncwarp();
            live=__popc(__ballot_sync(0xffffffffu,i>=0));
        }else live=__syncthreads_count(i>=0);
    }while(live);
}

// The first warp prepares only quantities independent of future reactions.
// Each lane retains one event's log(1-U). The event number, not a cursor
// into the buffer, chooses the value after empty walks or unary reactions.
struct WarpCalendar {
    uint64_t base=0;
    double future=0;

    __device__ CalendarHint prepare(const View& v,int lane){
        static_assert(MAX_SP<=32,"One calendar lane per species");
        const uint64_t event=v.s->event+1;
        if(!base || event-base>=32){
            base=event;
            Random rng(v.s->seed,base+lane,0xffffffffu);
            future=log(1-rng.uniform());
        }
        const double sample=__shfl_sync(0xffffffffu,future,int(event-base));
        const double next=lane<v.m->species?v.s->next[lane]:INFINITY;
        double earliest=next;
#pragma unroll
        for(int delta=16;delta;delta>>=1){
            const double other=__shfl_xor_sync(0xffffffffu,earliest,delta);
            if(other<earliest)earliest=other;
        }
        // The scalar scan uses strict less-than. Equal times therefore go
        // to the lowest species index. All-infinite times give step -1.
        const unsigned winners=__ballot_sync(0xffffffffu,next==earliest && isfinite(next));
        __syncwarp(); // all reads finish before lane zero changes the calendar
        return {__ffs(winners)-1,earliest,sample,true};
    }
};

// A failed single-particle relocation has no possible destination. The
// failure remains certain only until another rule or a walk can change
// the world. Speculate on clock draws, never on particle updates.
__device__ inline void reject_run(View v,int lane,int rejected,double rate){
    __shared__ double delays[32];
    State& s=*v.s;
    double lo=0;
    for(int r=0;r<rejected;++r){
        const Rule& q=v.m->rr[r];
        if(q.order==1)lo+=q.k*s.counts[q.a];
    }
    // Same channel interval as select_event (one reactant). Philox
    // starts from a fresh counter per event. Unused draws are local.
    const double hi=lo+v.m->rr[rejected].k;
    double limit=INFINITY;
    for(int i=0;i<v.m->species;++i)if(s.next[i]<limit)limit=s.next[i];
    // A birth can change both propensities and vacant destinations.
    if(v.births && v.births->due<limit)limit=v.births->due;
    for(;;){
        const uint64_t base=s.event;
        if(base>0xffffffffULL-32)return;
        Random rng(s.seed,base+lane+1,0xffffffffu);
        delays[lane]=log(1-rng.uniform())/rate;
        const double x=rng.uniform()*rate;
        const unsigned other=__ballot_sync(0xffffffffu,!(lo<=x && x<hi));
        __syncwarp();
        if(!lane){
            const int n=other?__ffs(other)-1:32;
            for(int i=0;i<n;++i){
                // The exact sequential recurrence preserves rounding and
                // the tie between diffusion and a unary reaction.
                const double t=s.time-delays[i];
                if(!(t<limit && t<=s.end))break;
                s.time=t;
                ++s.event;
            }
        }
        __syncwarp();
        if(other || s.event!=base+32)break;
    }
}

// Only the controller warp chooses events. A membership change, including
// a reaction that preserves the population count, invalidates the slot cache.
__device__ __forceinline__ void schedule(View v,int rank,WarpCalendar& calendar,
                                        double& total,int* changed,unsigned* valid){
    CalendarHint candidate=calendar.prepare(v,rank);
    if(!rank && *changed){
        if(valid)*valid=0;
        *changed=0;
        register_species(v);
        candidate.valid_step=false;
        total=total_propensity(v);
    }
    const CalendarHint* hint=&candidate;
    for(;;){
        int rejected=-1;
        if(!rank){
            for(;;){
                select_event(v,&total,hint,&rejected);
                hint=nullptr;
                if(v.s->done)break;
                if(v.s->selected<0){
                    if(rejected>=0)break;
                    if(valid)*valid=0;
                    total=total_propensity(v);
                }else if(v.s->counts[v.s->selected])break;
            }
        }
        rejected=__shfl_sync(0xffffffffu,rejected,0);
        if(rejected<0)return;
        const double rate=__shfl_sync(0xffffffffu,total,0);
        __syncwarp();
        reject_run(v,rank,rejected,rate);
        __syncwarp();
    }
}

// Limit the scratch index to 16 KiB per block. Bound the bitmap scan to
// 256 words. Larger walks and worlds use the full cooperative grid.
constexpr int LOCAL_SLOTS=256, LOCAL_HIGH=8192;
static_assert(LOCAL_HIGH<=USHRT_MAX && MAX_SP<=32,"Shared slot index and validity mask");

__device__ __forceinline__ void local_walk(View v,int rank,int size,unsigned& round,
        unsigned short (&cache)[MAX_SP][LOCAL_SLOTS],unsigned& valid,int& used){
    const int sp=v.s->selected;
    const unsigned tag=1u<<sp;
    auto* slots=cache[sp];
    if(!(valid&tag)){
        const uint32_t* selected=bitmap(v,sp);
        for(int w=rank;w<words_for(v.s->high);w+=blockDim.x){
            unsigned bits=selected[w];
            if(bits){
                int start=atomicAdd(&used,__popc(bits));
                while(bits){
                    slots[start++]=32*w+__ffs(bits)-1;
                    bits&=bits-1;
                }
            }
        }
        __syncthreads();
        if(!rank)valid|=tag;
    }

    // Only slot identity determines draws, reservations and priority.
    // Keep the original proposal until it commits or becomes obsolete.
    int i=rank<size ? slots[rank] : -1;
    Attempt a;
    if(i>=0)prepare_attempt(v,i,a);
    int live=size;
    do {
        ++round;
        if(!rank)++v.s->rounds;
        if(i>=0 && live>1)reserve(v,round,i,a);
        __syncthreads();
        if(i>=0 && (live==1 || ready(v,round,i,a))){
            apply_attempt(v,i,a);
            i=-1;
        }
        live=__syncthreads_count(i>=0);
    }while(live);
}

// In a rule-free volume walk, an initially empty site has one winner.
// For an occupied site j, only attempts after j can ever enter, and only
// if j itself moved. Follow those dependencies in strictly decreasing slot
// order. All lookups during commit use the immutable proposals, never the
// partially updated lattice. A successful predecessor with a successor
// leaves its source to that successor (one writer for each owner cell).
template<class Group>
__device__ __forceinline__ void volume_chains(View v,Group group,int rank,int width,
                                              unsigned round,int kind) {
    const int selected=v.s->selected,high=v.s->high;
    const int vacant=-1-v.m->sp[selected].location;
    const Ticket epoch=Ticket(round)<<32;
    for(int i=rank;i<high;i+=width){
        const int species=high<=width ? kind : v.p[i].species;
        if(species!=selected)continue;
        Attempt a;
        prepare_attempt<true>(v,i,a);
        const int j=v.owner[a.target];
        const bool possible=a.source!=a.target && a.draw<=v.s->alpha &&
            (j==vacant || (j>=0 && j<i && v.p[j].species==selected));
        if(possible)atomicMax(v.locks+a.target,priority(round,i));
        // -2 is a blocked proposal, -1 is the end of a dependency chain.
        Attempt& out=v.a[i];
        out.source=a.source;
        out.target=a.target;
        out.pending=possible ? (j<0 ? -1 : j) : -2;
    }
    group.sync();
    for(int i=rank;i<high;i+=width){
        const int species=high<=width ? kind : v.p[i].species;
        if(species!=selected)continue;
        const Attempt& a=v.a[i];
        int j=a.pending;
        if(j==-2 || v.locks[a.target]!=priority(round,i))continue;
        while(j>=0){
            const Attempt& previous=v.a[j];
            if(v.locks[previous.target]!=priority(round,j)){j=-2;break;}
            j=previous.pending;
        }
        if(j!=-1)continue;
        if(v.locks[a.source]<epoch)v.owner[a.source]=vacant;
        v.owner[a.target]=i;
        v.p[i].site=a.target;
    }
    // The following grid barrier (after select_event) publishes all moves.
    // Protect the per-block clock and the shared model until the last read.
    __syncthreads();
    if(!rank)++v.s->rounds;
}

template<bool localSteps=false,bool grid=false,bool diffusion=false,class Group>
__device__ __forceinline__ void walk(View v,Group group,int rank,int width) {
    static_assert(!diffusion || (grid && !localSteps),"Pure diffusion uses the cooperative calendar");
    // Each real cumulative threshold is a subsequence of this sum of
    // non-negative terms in rule order, at the same or a smaller alpha.
    // Preserve the arithmetic of apply_attempt (--fmad=false). Overestimates
    // cost extra reservations only. Source and target always stay locked.
    if(!diffusion && threadIdx.x<v.m->species && v.m->sp[threadIdx.x].recruits){
        const int walker=threadIdx.x;
        double ceiling=0;
        for(int r=0;r<v.m->rules;++r) {
            const Rule& rule=v.m->rr[r];
            if(rule.order==2 && (rule.a==walker || rule.b==walker))
                ceiling+=rule.probability*v.m->sp[walker].alpha;
        }
        recruitment_ceiling()[walker]=ceiling;
    }
    int* sizes=v.active+2*v.m->capacity;
    unsigned round=unsigned(v.locks[v.m->sites]);
    const int groups=groups_for(v.s->high);
    if(rank<2)sizes[rank]=0;
    // counts already belong to this world, including after a checkpoint.
    // Rebuild only the transient index once per launch, not on every walk.
    // With no reactions, rank lookup and vacancy totals are never used.
    // Wide launches can also keep each lane's immutable species in a register.
    if(!diffusion)for(int i=rank;i<groups*(v.m->species+1);i+=width)
        totals(v,i/groups)[i%groups]=0;
    group.sync();
    if(!diffusion)for(int i=rank;i<words_for(v.s->high)*32;i+=width){
        int sp=i<v.s->high?v.p[i].species:-2;
        if(sp==-1)sp=v.m->species;
        for(int s=0;s<=v.m->species;++s){
            unsigned bits=__ballot_sync(0xffffffffu,sp==s);
            if(!(i%32)){
                bitmap(v,s)[i/32]=bits;
                if(!diffusion && bits)atomicAdd(totals(v,s)+i/(32*GROUP_WORDS),__popc(bits));
            }
        }
    }
    group.sync();
    WarpCalendar calendar;
    double total=0;
    int* changed=populations_changed(v);
    if(!rank)*changed=1; // also rebuild on every launch after a restore
    __shared__ State staged;
    __shared__ unsigned short cache[MAX_SP][LOCAL_SLOTS];
    __shared__ unsigned valid;
    State* world=v.s;
    const int kind=diffusion && world->high<=width && rank<world->high ? v.p[rank].species : -1;
    if(diffusion){
        // No walk can change counts or activate another species. Every
        // block can advance the same clock locally, including partial steps.
        // Only block zero accounts for retry rounds and publishes the state.
        if(!threadIdx.x)staged=*world;
        v.s=&staged;
        group.sync();
    }
    if(localSteps && !rank){
        staged=*world;
        staged.rounds=0; // add local diagnostics to the grid total only on exit
        valid=0;
    }
    for(;;){
        if(diffusion){
            // The previous commit barrier (or the local retry drain) has
            // finished all reads of this block's private clock. The following
            // grid barrier publishes retry writes before any new proposals.
            if(!threadIdx.x){
                const double zero=0;
                do{select_event<false>(v,&zero);}
                while(!staged.done && (staged.selected<0 || !staged.counts[staged.selected]));
            }
            group.sync();
            if(staged.done){
                if(!rank){
                    *world=staged;
                    v.locks[v.m->sites]=round;
                }
                return;
            }
        }else if(localSteps){
            // The rest of the grid waits at the calendar barrier. Block zero
            // owns the world until the next large walk or observation.
            __shared__ int used,population;
            if(rank<int(blockDim.x)){
                v.s=&staged;
                if(rank<32){
                    // Wait for lane zero to finish the last direct retry.
                    // All counts must be visible before updating the calendar.
                    __syncwarp();
                    if(rank<v.m->species && *changed)staged.counts[rank]=world->counts[rank];
                    __syncwarp();
                }
                for(;;){
                    if(rank<32)schedule(v,rank,calendar,total,changed,&valid);
                    if(!rank){
                        const int n=v.s->done ? 0 : v.s->counts[v.s->selected];
                        // At least one slot wins each round. Leave wraparound
                        // to next_round(), which clears locks with the full grid.
                        population=v.s->high<=LOCAL_HIGH && n<=LOCAL_SLOTS &&
                            n<=int(blockDim.x) && round<=UINT_MAX-unsigned(n) ? n : 0;
                        used=0;
                    }
                    __syncthreads();
                    const int size=population;
                    if(!size)break;
                    local_walk(v,rank,size,round,cache,valid,used);
                }
                // During a grid walk only collisions can change counts.
                // Publish its inputs and keep the calendar in block zero.
                if(!rank){
                    v.locks[v.m->sites]=round;
                    if(staged.done){
                        staged.rounds+=world->rounds;
                        *world=staged;
                    }else{
                        world->event=staged.event;
                        world->selected=staged.selected;
                        world->high=staged.high;
                        world->alpha=staged.alpha;
                    }
                }
                if(!staged.done && rank<v.m->species)world->counts[rank]=staged.counts[rank];
                v.s=world;
            }
            group.sync();
            if(v.s->done)return;
            round=unsigned(v.locks[v.m->sites]);
        }else{
            if(rank<32)schedule(v,rank,calendar,total,changed,nullptr);
            group.sync();
            if(v.s->done){
                if(!rank)v.locks[v.m->sites]=round;
                return;
            }
        }
        next_round(v,group,rank,width,round);
        if(diffusion){
            volume_chains(v,group,rank,width,round,kind);
            continue;
        }
        // Queue 1 receives the first retries. Clear it only after the
        // calendar barrier, when all lanes have read the preceding size.
        if(!rank)sizes[1]=0;
        int size=v.s->counts[v.s->selected];
        const uint32_t* selected=bitmap(v,v.s->selected);
        // A lane can retain its own proposal across the barrier when all
        // slots fit. Only a losing proposal ever needs global scratch.
        const bool direct=v.s->high<=width;
        Attempt local;
        bool take=false;
        if(direct){
            take=diffusion ? kind==v.s->selected : rank<v.s->high && (selected[rank/32]&(1u<<(rank%32)));
            if(take){
                prepare_attempt<diffusion>(v,rank,local);
                reserve<diffusion>(v,round,rank,local);
            }
        }else{
            for(int i=rank;i<words_for(v.s->high)*32;i+=width){
                const unsigned mask=selected[i/32];
                const bool active=(mask&(1u<<(i%32)))!=0;
                if(grid){
                    // Freeze membership before any reaction changes a bit.
                    // Queue 0 stores one word per warp until the first commit.
                    if(!diffusion && !(i%32))v.active[i/32]=int(mask);
                    if(active){
                        prepare_attempt<diffusion>(v,i,v.a[i]);
                        reserve<diffusion>(v,round,i,v.a[i]);
                    }
                }else{
                    if(active){initialize_attempt(v,i);reserve(v,round,i,v.a[i]);}
                    append_slots(v.active,sizes,i,active);
                }
            }
        }
        bool first=true;
        for(int pass=0;;pass^=1,first=false){
            int* pending=v.active+pass*v.m->capacity;
            int* retry=v.active+(1-pass)*v.m->capacity;
            group.sync();
            if(!rank){++v.s->rounds;sizes[pass]=0;}
            if(first && direct){
                const bool won=take && ready<diffusion>(v,round,rank,local);
                if(won)apply_attempt<diffusion>(v,rank,local);
                if(take && !won)v.a[rank]=local;
                append_slots(retry,sizes+1,rank,take && !won);
            }else{
                const int limit=grid && first ? v.s->high : size;
                // The live bitmap is already the snapshot when species never change.
                const int* words=diffusion ? reinterpret_cast<const int*>(selected) : pending;
                for(int j=rank;j<((limit+31)&~31);j+=width){
                    const int i=grid && first ? ((unsigned(words[j/32])&(1u<<(j%32))) ? j : -1)
                                              : (j<size ? pending[j] : -1);
                    const bool won=i>=0 && ready<diffusion>(v,round,i,v.a[i]);
                    if(won)apply_attempt<diffusion>(v,i);
                    append_slots(retry,sizes+1-pass,i,i>=0 && !won);
                }
            }
            group.sync();
            // All lanes must see this queue size before its next reset.
            size=sizes[1-pass];
            if(!size)break;
            // The grid starts from registers or a bitmap. It resets size 0
            // at the first reserve barrier before appending any new retries
            // to queue 0. Single-block worlds still append their initial
            // list to queue 0, so they may only finish queue 1 locally.
            if((grid || !pass) && size==1){
                if(!rank){++v.s->rounds;apply_attempt<diffusion>(v,retry[0]);}
                break; // no contention, no reservation or ticket consumed
            }
            if((grid || !pass) && size<=int(blockDim.x) && round<=UINT_MAX-unsigned(size)){
                if(size<=32){
                    if(rank<32)drain_retries<true,diffusion>(v,rank,retry,size,round);
                }else if(rank<int(blockDim.x)){
                    drain_retries<false,diffusion>(v,rank,retry,size,round);
                }
                // The smallest pending slot always wins. Skip the same
                // upper bound in every block without a global reduction.
                round+=unsigned(size);
                break;
            }
            next_round(v,group,rank,width,round);
            for(int j=rank;j<size;j+=width)reserve<diffusion>(v,round,retry[j],v.a[retry[j]]);
        }
    }
}
}
