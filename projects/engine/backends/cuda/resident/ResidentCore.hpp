#pragma once
// Flat, explicit reaction-diffusion state. Shared physics, independent executors.
// No PBD forces, relaxation, hardware-winner arbitration or resampled conflicts.
#include <stdint.h>
#include <math.h>
#include <float.h>
#include <limits.h>
#ifdef __CUDACC__
#define RH __host__ __device__
#else
#define RH
#endif
namespace resident {
constexpr int MAX_SP=32, MAX_RR=64;
struct Species { int location, dimension, structure, recruits; double dt, alpha; };
struct Rule { int order,a,b,p,q,pad; double k, probability; };
struct Model { int sites, species, rules, capacity; Species sp[MAX_SP]; Rule rr[MAX_RR]; };
struct Particle { int site, species; uint64_t id; };
struct Attempt { int source,target,pending,span; uint64_t id; double draw; };
struct State {
    uint64_t seed,event; double time,end,alpha;
    int high,selected,partial,done,error,rounds;
    int counts[MAX_SP],active[MAX_SP]; double next[MAX_SP];
};
using Ticket=unsigned long long;
// Only models with order-zero channels allocate this additional calendar.
// The superposition of constant-rate Poisson processes has a single next
// arrival. Its channel is drawn at that arrival, in model order.
struct SourceClock { uint64_t attempts,rejected; double due; };
struct View {
    Model* m; State* s; Particle* p; int* owner; int* neighbors;
    Ticket* locks; Attempt* a; uint32_t* masks; int* active; const uint16_t* surface;
    const int* contacts; int* partner; uint32_t capture_mask;
    const int* sources; SourceClock* births; double source_rate;
};

// Philox4x32-10, Random123 algorithm; counter = event, attempt, draw block.
// Logical identities, never CUDA lane / std::thread identity, address randomness.
struct Random {
    uint64_t seed,event; uint32_t attempt,draw,words[4];
    RH Random(uint64_t seed_,uint64_t event_,uint32_t attempt_):seed(seed_),event(event_),attempt(attempt_),draw(0) {}
    RH uint32_t next() {
        if (!(draw&3)) {
            uint32_t c0=uint32_t(event),c1=uint32_t(event>>32),c2=attempt,c3=draw/4;
            uint32_t k0=uint32_t(seed),k1=uint32_t(seed>>32);
            for(int r=0;r<10;++r) {
                uint64_t a=uint64_t(0xD2511F53u)*c0,b=uint64_t(0xCD9E8D57u)*c2;
                uint32_t n0=uint32_t(b>>32)^c1^k0,n2=uint32_t(a>>32)^c3^k1;
                c0=n0;c1=uint32_t(b);c2=n2;c3=uint32_t(a);
                k0+=0x9E3779B9u;k1+=0xBB67AE85u;
            }
            words[0]=c0;words[1]=c1;words[2]=c2;words[3]=c3;
        }
        return words[(draw++)&3];
    }
    RH double uniform() { uint32_t a=next()>>5,b=next()>>6; return (double(a)*67108864.0+b)/9007199254740992.0; }
    RH int index(int n) { uint32_t bound=uint32_t(n),threshold=uint32_t(-bound)%bound,x; do{x=next();}while(x<threshold);return int(x%bound); }
};
RH inline int species_at(const View& v,int site) { int i=v.owner[site];return i<0?-i-1:v.p[i].species; }
RH inline int location_at(const View& v,int site) { return v.m->sp[species_at(v,site)].location; }

// GPU scratch index. Each group covers eight consecutive membership words.
// The extra row tracks holes below high. Never use append order to select
// a molecule or a vacancy: the scalar contract orders both by slot.
constexpr int GROUP_WORDS=8;
RH inline int words_for(int slots){return (slots+31)/32;}
RH inline int groups_for(int slots){return (words_for(slots)+GROUP_WORDS-1)/GROUP_WORDS;}
RH inline uint32_t* bitmap(const View& v,int sp){
    return v.masks+sp*words_for(v.m->capacity);
}
RH inline uint32_t* totals(const View& v,int sp){
    return bitmap(v,v.m->species+1)+sp*groups_for(v.m->capacity);
}
#ifdef __CUDACC__
__device__ inline void index_change(const View& v,int sp,int i,bool add){
    uint32_t* bits=bitmap(v,sp)+i/32;
    uint32_t* count=totals(v,sp)+i/(32*GROUP_WORDS);
    const uint32_t mask=1u<<(i%32);
    // Distinct reservations can update different bits in the same word.
    // Only the serial controller reads the index, after all commits finish.
    if(v.s->selected<0){
        if(add){*bits|=mask;++*count;}else{*bits&=~mask;--*count;}
        if(sp<v.m->species)v.s->counts[sp]+=add?1:-1;
    }else{
        if(add)atomicOr(bits,mask);else atomicAnd(bits,~mask);
        atomicAdd(count,add?1u:~0u);
        if(sp<v.m->species)atomicAdd(v.s->counts+sp,add?1:-1);
    }
}
__device__ inline int slot_by_rank(const View& v,int sp,int pick){
    const uint32_t* group=totals(v,sp);
    const int n=groups_for(v.s->high);
    // Load independent counts together. Locate the exact rank in slot
    // order within the chosen chunk, including a short final chunk.
    int g=0;
    for(;g+16<=n;g+=16){
        unsigned sum=0;
#pragma unroll
        for(int k=0;k<16;++k)sum+=group[g+k];
        if(pick<int(sum))break;
        pick-=int(sum);
    }
    for(;g<n;++g){
        const int size=group[g];
        if(pick>=size){pick-=size;continue;}
        const uint32_t* masks=bitmap(v,sp);
        for(int w=g*GROUP_WORDS;w<(g+1)*GROUP_WORDS && w<words_for(v.s->high);++w){
            uint32_t bits=masks[w];
            int count=__popc(bits);
            if(pick>=count){pick-=count;continue;}
            while(pick-->0)bits&=bits-1;
            return w*32+__ffs(bits)-1;
        }
        break;
    }
    return -1;
}
#endif
RH inline void clear(const View& v,int site) {
    int i=v.owner[site],sp=species_at(v,site);
    if(i>=0){
        v.p[i].species=-1;
#ifdef __CUDA_ARCH__
        index_change(v,sp,i,false);
        index_change(v,v.m->species,i,true);
#else
        if(v.s->selected<0)--v.s->counts[sp];
#endif
    }
    v.owner[site]=-v.m->sp[sp].location-1;
}
RH inline void product(const View& v,int slot,int sp,int site,uint64_t id) {
    v.p[slot]={site,sp,id};v.owner[site]=slot;
#ifdef __CUDA_ARCH__
    index_change(v,v.m->species,slot,false);
    index_change(v,sp,slot,true);
#else
    if(v.s->selected<0)++v.s->counts[sp];
#endif
}
RH inline int empty_slot(const View& v,bool dense=false) {
    if(!dense){
#ifdef __CUDA_ARCH__
        const int hole=slot_by_rank(v,v.m->species,0);
        if(hole>=0)return hole;
#else
        for(int i=0;i<v.s->high;++i) if(v.p[i].species<0) return i;
#endif
    }
    if(v.s->high>=v.m->capacity){v.s->error=2;return -1;}
#ifdef __CUDA_ARCH__
    const int i=v.s->high;
    if(!(i%32))for(int sp=0;sp<=v.m->species;++sp){
        bitmap(v,sp)[i/32]=0;
        if(!(i%(32*GROUP_WORDS)))totals(v,sp)[i/(32*GROUP_WORDS)]=0;
    }
    index_change(v,v.m->species,i,true);
#endif
    return v.s->high++;
}
RH inline void recount(const View& v) {
    for(int s=0;s<v.m->species;++s) v.s->counts[s]=0;
    for(int i=0;i<v.s->high;++i) if(v.p[i].species>=0) ++v.s->counts[v.p[i].species];
}
RH inline void register_species(const View& v){for(int sp=0;sp<v.m->species;++sp)if(!v.s->active[sp]&&v.s->counts[sp]){v.s->active[sp]=1;v.s->next[sp]=v.s->time+v.m->sp[sp].dt;}}
RH inline int neighbor_location(const View& v,int site,int loc,Random& rng) {
    int candidates[12],n=0;
    for(int d=0;d<12;++d){int t=v.neighbors[site*12+d];if(t!=site&&species_at(v,t)==loc)candidates[n++]=t;}
    return n?candidates[rng.index(n)]:-1;
}
RH inline bool fits_after_clear(const View& v,int sp,int site) { return v.m->sp[sp].location==location_at(v,site); }
RH inline int bit_count(uint32_t x){
#ifdef __CUDA_ARCH__
    return __popc(x);
#else
    x=x-((x>>1)&0x55555555u);x=(x&0x33333333u)+((x>>2)&0x33333333u);return int((((x+(x>>4))&0x0f0f0f0fu)*0x01010101u)>>24);
#endif
}

// Independent counter domains for the arrival process and the marked event.
// Rejected batches and extra observations never resample a pending arrival.
RH inline void next_source(const View& v) {
    if(v.source_rate==0){v.births->due=INFINITY;return;}
    Random clock(v.s->seed,v.births->attempts,0xfffffffeu);
    double u;
    do { u=clock.uniform(); } while(u==0);
    const double t=v.s->time;
    const double due=t-log(1-u)/v.source_rate;
    v.births->due=due>t?due:nextafter(t,DBL_MAX);
}

// Propose from the immutable support, never from a queue whose order depends
// on GPU completion. Rejection and the fallback are both exactly uniform
// over current vacancies. The rank scan guarantees progress near saturation.
RH inline int vacant_site(const View& v,int loc,int free_sites,Random& rng) {
    const int first=v.sources[loc],end=v.sources[loc+1];
    for(int j=0;j<16;++j){
        const int site=v.sources[first+rng.index(end-first)];
        if(v.owner[site]==-loc-1)return site;
    }
    int rank=rng.index(free_sites);
    for(int j=first;j<end;++j){
        const int site=v.sources[j];
        if(v.owner[site]==-loc-1 && !rank--)return site;
    }
    return -1;
}

RH inline int vacancy_count(const View& v,int loc) {
    int n=v.sources[loc+1]-v.sources[loc];
    for(int p=0;p<v.m->species;++p)
        if(v.m->sp[p].location==loc)n-=v.s->counts[p];
    return n;
}

// The controller is the sole writer between walks. Each row is a sequence
// of [support, total needed, number of terms, (species, multiplicity)...].
// The first pass is read-only so a failed multi-support batch is atomic.
#ifdef __CUDACC__
RH __noinline__ inline
#else
inline
#endif
void source_arrival(const View& v) {
    auto& clock=*v.births;
    Random rng(v.s->seed,clock.attempts,0xfffffffdu);
    ++clock.attempts;
    next_source(v);
    const double choice=rng.uniform()*v.source_rate;
    double acc=0;
    int channel=-1;
    for(int j=0;j<v.m->rules;++j){
        const Rule& rule=v.m->rr[j];
        if(rule.order || !rule.k)continue;
        // Fall through to the last positive channel on upper-end rounding.
        channel=j;
        acc+=rule.k;
        if(choice<acc)break;
    }
    if(channel<0){v.s->error=5;return;}
    const int* offsets=v.sources+v.m->species+1;
    const int* first=v.sources+offsets[channel],*end=v.sources+offsets[channel+1];
    for(const int* group=first;group<end;group+=3+2*group[2]){
        if(vacancy_count(v,group[0])<group[1]){++clock.rejected;return;}
    }
    int holes=v.s->high;
    for(int p=0;p<v.m->species;++p)holes-=v.s->counts[p];
    for(const int* group=first;group<end;group+=3+2*group[2]){
        const int loc=group[0];
        int available=vacancy_count(v,loc);
        for(int j=0;j<group[2];++j){
            const int sp=group[3+2*j],n=group[4+2*j];
            for(int k=0;k<n;++k){
                const int site=vacant_site(v,loc,available--,rng);
                if(site<0){v.s->error=5;return;}
                const int slot=empty_slot(v,holes==0);
                if(slot<0)return;
                if(holes)--holes;
                product(v,slot,sp,site,(v.s->event<<32)|uint64_t(slot+1));
            }
        }
    }
    register_species(v);
}
RH inline void unimolecular(const View& v,const Rule& r,Random& rng) {
    if(!v.s->counts[r.a])return;
    int pick=rng.index(v.s->counts[r.a]),i=-1;
#ifdef __CUDA_ARCH__
    i=slot_by_rank(v,r.a,pick);
#else
    for(int j=0;j<v.s->high;++j)if(v.p[j].species==r.a&&!pick--){i=j;break;}
#endif
    if(i<0){v.s->error=3;return;}
    int src=v.p[i].site;
    uint64_t id=(v.s->event<<32)|1;
    if(r.p<0){clear(v,src);return;}
    if(r.q<0){
        if(fits_after_clear(v,r.p,src)){clear(v,src);product(v,i,r.p,src,id);}
        else {int dst=neighbor_location(v,src,v.m->sp[r.p].location,rng);if(dst>=0){clear(v,src);product(v,i,r.p,dst,id);}}
        return;
    }
    int p=r.p,q=r.q,dst=-1;
    for(int pass=0;pass<2;++pass){
        if(fits_after_clear(v,p,src))dst=neighbor_location(v,src,v.m->sp[q].location,rng);
        if(dst>=0)break;
        int t=p;p=q;q=t;
    }
    if(dst<0)return;
    int j=empty_slot(v);if(j<0)return;
    clear(v,src);product(v,i,p,src,id);product(v,j,q,dst,id+1);
}
#ifdef __CUDACC__
__device__ inline int* populations_changed(const View& v){
    return v.active+2*v.m->capacity+2;
}
#endif
RH inline void bimolecular(const View& v,int slot,int src,int dst,const Rule& rule) {
#ifdef __CUDA_ARCH__
    // A collision is the only way a parallel walk can change counts. Mark
    // even failed encounters. Concurrent notifications are idempotent.
    atomicExch(populations_changed(v),1);
#endif
    const int p=rule.p;
    if(rule.q>=0){
        // A(3D) + B(2D) -> 2 B(2D). Only a volume walker can hit
        // the other dimension. The bound B and the vacant neighbor
        // must both be available before changing either reactant.
        int bound=v.owner[dst];
        if(bound<0 || species_at(v,dst)!=p)return;
        // The high bit separates the placement draw from the walk stream
        // (slots < 10^8) and the controller (0xffffffff).
        Random rng(v.s->seed,v.s->event,uint32_t(slot)|0x80000000u);
        int adjacent=neighbor_location(v,dst,v.m->sp[p].location,rng);
        if(adjacent<0)return;
        clear(v,src);clear(v,dst);
        product(v,bound,p,dst,(v.s->event<<32)|uint64_t(bound+1));
        product(v,slot,p,adjacent,(v.s->event<<32)|uint64_t(slot+1));
        return;
    }
    if(p<0){clear(v,src);clear(v,dst);return;}
    int location=v.m->sp[p].location;
    int s0=species_at(v,src),s1=species_at(v,dst),out=-1;
    if(s1==location || v.m->sp[s1].location==location)out=dst;
    else if(s0==location || v.m->sp[s0].location==location)out=src;
    if(out<0)return;
    // Product pools are mobile only. Structures serve as support, not particles.
    if(s0!=location || out!=src)clear(v,src);
    if(s1!=location || out!=dst)clear(v,dst);
    product(v,slot,p,out,(v.s->event<<32)|uint64_t(slot+1));
}
#ifdef __CUDACC__
// Per block, populated once per walk() launch, before the first barrier.
__device__ __forceinline__ double* recruitment_ceiling() {
    __shared__ double ceiling[MAX_SP];
    return ceiling;
}
#endif
// The CUDA volume specialization is dispatched only for rule-free models
// with exclusively 3D walkers. Slots, identities and species stay fixed.
template<bool diffusion=false>
RH inline void prepare_attempt(const View& v,int i,Attempt& a) {
    a.source=v.p[i].site;a.id=diffusion?0:v.p[i].id;a.pending=1;
    Random rng(v.s->seed,v.s->event,uint32_t(i));
    a.target=a.source;a.draw=0;a.span=2;
    const Species& walker=v.m->sp[v.s->selected];
    if(diffusion || walker.dimension==3){
        int d=rng.index(12);
        a.target=v.neighbors[a.source*12+d];
        // Reserve the entire read set on possible recruitment contacts.
        // Use immutable geometry only: the occupant can change on retry.
        if(!diffusion && walker.recruits && (!v.surface || (v.surface[a.source]&(1u<<d))))a.span=14;
    }
    else if(v.surface){
        uint32_t bits=v.surface[a.source];int n=bit_count(bits);
        if(n){int pick=rng.index(n);for(int d=0;d<12;++d)if((bits&(1u<<d))&&!pick--){a.target=v.neighbors[a.source*12+d];break;}}
    }else a.span=13;
    // This attempt owns a counter-addressed random stream. Preparing the draw
    // consumes precisely the same words after index(), including rejection.
    // Unused draws cannot advance another attempt or the event controller.
    // At full acceptance the rule-free walk never consults this variate.
    // A partial observation still uses the original counter and draw.
    if(diffusion ? v.s->alpha<1 : (v.m->sp[v.s->selected].dimension==3||v.surface))
        a.draw=rng.uniform();
    if(!diffusion && (v.capture_mask & (1u<<v.s->selected))) {
        const int first=v.contacts[a.source], n=v.contacts[a.source+1]-first;
        // The entire proposal is immutable across retries. A vacant contact
        // site is just as likely to be selected as an occupied one.
        v.partner[i]=n ? v.contacts[first+rng.index(n)] : a.source;
        a.span=3;
    }
#ifdef __CUDA_ARCH__
    // A competing contact may change the partner on retry. Only the draw
    // and the upper bound across ALL potential partners are immutable.
    // Keep the 14-site footprint for a tie or oversized partial step.
    if(!diffusion && a.span==14 && v.s->alpha<=walker.alpha &&
            a.draw>recruitment_ceiling()[v.s->selected])a.span=2;
#endif
}
RH inline void initialize_attempt(const View& v,int i) {
    v.a[i].pending=0;
    if(v.p[i].species==v.s->selected)prepare_attempt(v,i,v.a[i]);
}
RH inline int footprint(const View& v,int i,int d) {
    const Attempt& a=v.a[i];
    if(!d)return a.source;
    if(a.span==3 && d==2)return v.partner[i];
    if(a.span==13)return v.neighbors[a.source*12+d-1];
    return d==1?a.target:v.neighbors[a.target*12+d-2];
}
RH inline bool try_reaction(const View& v,int i,int src,int dst,int a_sp,int b_sp,double draw){
    double acc=0;
    for(int j=0;j<v.m->rules;++j){const Rule& r=v.m->rr[j];
        if(r.order!=2 || !((r.a==a_sp&&r.b==b_sp)||(r.a==b_sp&&r.b==a_sp)))continue;
        acc+=r.probability*v.s->alpha;
        if(acc>=draw){bimolecular(v,i,src,dst,r);return true;}
    }
    return false;
}
template<bool diffusion=false>
RH inline void apply_attempt(const View& v,int i,const Attempt& a) {
    if(!diffusion && (v.p[i].id!=a.id || v.p[i].species!=v.s->selected))return;
    int src=a.source,dst=a.target;
    double draw=a.draw;
    if(!diffusion && a.span==13) {
        Random rng(v.s->seed,v.s->event,uint32_t(i));
        int candidates[12],n=0;
        for(int d=0;d<12;++d){int t=v.neighbors[src*12+d];if(v.m->sp[species_at(v,t)].dimension<=2)candidates[n++]=t;}
        if(!n)return;
        dst=candidates[rng.index(n)];
        draw=rng.uniform();
    }
    if(!diffusion && a.span==3){
        const int other=v.partner[i];
        if(other!=src && v.owner[other]>=0){
            // Separate Philox stream from the hop, recruitment and calendar.
            Random reaction(v.s->seed,v.s->event,uint32_t(i)|0x40000000u);
            if(try_reaction(v,i,src,other,v.s->selected,species_at(v,other),reaction.uniform()))return;
        }
    }
    if(src==dst)return;
    int a_sp=v.s->selected,b_sp=species_at(v,dst);
    if(b_sp==v.m->sp[a_sp].location){
        if(draw<=v.s->alpha){v.owner[src]=-b_sp-1;v.owner[dst]=i;v.p[i].site=dst;}
        return;
    }
    if(diffusion)return;
    if(a.span==3 && !v.m->sp[b_sp].structure &&
            v.m->sp[b_sp].location==v.m->sp[a_sp].location)return;
    try_reaction(v,i,src,dst,a_sp,b_sp,draw);
}
template<bool diffusion=false>
RH inline void apply_attempt(const View& v,int i) {
    apply_attempt<diffusion>(v,i,v.a[i]);
}
// The scalar reference sums in rule order. Even the cached path uses this
// exact reduction, never a reassociated tree or a running floating delta.
RH inline double total_propensity(const View& v) {
    double total=0;
    for(int r=0;r<v.m->rules;++r){
        const Rule& rule=v.m->rr[r];
        if(rule.order==1)total+=rule.k*v.s->counts[rule.a];
    }
    return total;
}
struct CalendarHint {
    int step;
    double earliest,log_survival;
    bool valid_step;
};
// Controller executes on the CPU owner or GPU lane zero. Actual reaction
// application remains on that executor; no event or neighbor round trips.
template<bool sources=true>
RH inline void select_event(const View& v,const double* cached_total=nullptr,
                            const CalendarHint* hint=nullptr,int* rejected=nullptr) {
    State& s=*v.s;const Model& m=*v.m;s.selected=-1;
    if(s.error || s.event>=0xffffffffULL){s.error=s.error?s.error:4;s.done=1;return;}
    ++s.event;
    Random rng(s.seed,s.event,0xffffffffu);
    if(s.partial<0){
        int step=-1;double t=INFINITY;
        if(hint && hint->valid_step){
            step=hint->step;
            t=hint->earliest;
        }else{
            for(int p=0;p<m.species;++p)if(s.next[p]<t){step=p;t=s.next[p];}
        }
        const double total=cached_total?*cached_total:total_propensity(v);
        const double reaction=total>0?s.time-(hint?hint->log_survival:log(1-rng.uniform()))/total:INFINITY;
        if(sources && v.births){
            if(v.births->due==0)next_source(v);
            const double due=v.births->due;
            if(due<t && due<=s.end && due<=reaction){
                s.time=due;
                source_arrival(v);
                return;
            }
        }
        if(reaction<t&&reaction<=s.end){
            // The prefetched clock used words 0 and 1 of this event. Replay
            // them only when we need the subsequent channel/particle draws.
            if(hint)rng.uniform();
            s.time=reaction;double x=rng.uniform()*total,acc=0;
            for(int r=0;r<m.rules;++r)if(m.rr[r].order==1){
                acc+=m.rr[r].k*s.counts[m.rr[r].a];
                if(!(x<acc))continue;
                const Rule& rule=m.rr[r];
                // For a single A -> B, success must consume A. A failed
                // placement has scanned all neighbors and changed no slots.
                const int before=rejected?s.counts[rule.a]:0;
                unimolecular(v,rule,rng);
                if(rejected && before==1 && rule.p>=0 && rule.q<0 && rule.p!=rule.a &&
                   s.counts[rule.a]==1 && !s.error)*rejected=r;
                break;
            }
            register_species(v);return;
        }
        if(step>=0 && t<=s.end){s.time=t;s.selected=step;s.alpha=m.sp[step].alpha;s.next[step]+=m.sp[step].dt;return;}
        s.time=s.end;s.partial=0;
    }
    while(s.partial<m.species){int p=s.partial++;double dt=m.sp[p].dt;
        if(s.active[p]&&isfinite(dt)&&dt>0){double fraction=(s.end-(s.next[p]-dt))/dt;
            if(fraction>0){s.selected=p;s.alpha=m.sp[p].alpha*fraction;return;}}
    }
    s.time=s.end;s.partial=-1;s.done=1;
    for(int p=0;p<m.species;++p)s.next[p]=s.active[p]?s.end+m.sp[p].dt:INFINITY;
}
}
