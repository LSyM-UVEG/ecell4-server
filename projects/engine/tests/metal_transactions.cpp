// Host-only semantic test. Run the literal shader functions in adversarial
// orders. This does not test the Apple compiler, synchronization or hardware.
#include "../backends/metal/MetalArguments.hpp"
#include <array>
#include <cassert>
#include <cstring>
#include <cstdio>
#include <numeric>
#include <random>

namespace shader {
using uint=unsigned;
using ushort=uint16_t;
inline uint popcount(uint bits){return resident::bit_count(bits);}
inline uint ctz(uint bits){assert(bits);return popcount((bits&(-bits))-1u);}
using atomic_uint=unsigned;
constexpr int memory_order_relaxed=0;
inline uint atomic_load_explicit(uint* p,int){return *p;}
inline void atomic_fetch_min_explicit(uint* p,uint i,int){*p=std::min(*p,i);}
inline void atomic_fetch_max_explicit(uint* p,uint i,int){*p=std::max(*p,i);}
inline uint mulhi(uint a,uint b){return uint((uint64_t(a)*b)>>32);}
inline void atomic_store_explicit(uint* p,uint i,int){*p=i;}
struct alignas(8) uint2 {
    uint x,y;
    uint2()=default;
    uint2(uint a,uint b):x(a),y(b){}
};
#define LSYM_CPU_SHADER_TEST
#define kernel
#define device
#define constant const
#include "../backends/metal/Transactions.metal"
#undef kernel
#undef device
#undef constant
}

// Execute the literal volume kernels in different orders, keeping locks alive
// across events. The reference uses the generic, ordered CPU implementation.
template<int n,int sites>
void volume_test(std::mt19937& rng, bool exhaustive, int trials) {
    using namespace resident;
    static_assert(sizeof(shader::Diffusion)==sizeof(metal_abi::Diffusion),"diffusion ABI");
    static_assert(sizeof(shader::Move)==sizeof(metal_abi::Move),"move ABI");
    Model m{};m.species=5;m.capacity=sites;m.sites=sites;
    for(auto& sp:m.sp){sp.dimension=3;sp.dt=INFINITY;}
    m.sp[2].dt=.125;m.sp[3].dt=.25;m.sp[4].dimension=2;
    assert(metal_abi::volume_only(m));
    m.rules=1;
    assert(!metal_abi::volume_only(m)); // Even a dormant rule excludes it.
    m.rules=0;m.sp[4].dt=.5;
    assert(!metal_abi::volume_only(m));
    m.sp[4].dt=INFINITY;
    State s{};s.high=n;s.seed=UINT64_MAX;
    std::array<Particle,n> p{};
    std::array<Attempt,n> a{};
    std::array<int,sites> owner{};
    std::array<unsigned,sites> locks;locks.fill(~0u);
    std::array<metal_abi::Move,n> jobs{};
    std::array<shader::Move,n> moves{};
    std::array<shader::Particle,n> slots{};
    std::vector<int> deferred;
    std::array<unsigned,n+7> order;
    std::iota(order.begin(),order.end(),0);
    int proposed=0,compact=0,retries=0,skips=0;
    for(int trial=0;trial<trials;++trial) {
        s.selected=exhaustive?2:2+trial%2;s.event=trial+1;
        s.alpha=exhaustive?.5:trial%3==0?1.:trial%3==1?.625:.0003;
        if(exhaustive || trial==0) {
            for(int j=0;j<sites;++j)owner[j]=j<n?j:!exhaustive && j%7==0?-5:-1;
            for(int i=0;i<n;++i)p[i]={i,exhaustive?2:i%5==0?1:2+i%2,uint64_t(i+1)};
        }
        int pattern=trial;
        for(int i=0;i<n;++i) {
            Random random(s.seed,s.event,i);
            int target=exhaustive?pattern%sites:random.index(sites);
            if(exhaustive)pattern/=sites;
            const bool active=p[i].species==s.selected;
            a[i]={p[i].site,target,active,2,p[i].id,random.uniform()};
            proposed+=active;
        }
        if(exhaustive)for(int i=0;i<n;++i)
            a[i].draw=(pattern&(1<<i)) ? .5 : .5+0x1p-53;
        View v{};v.m=&m;v.s=&s;v.p=p.data();v.owner=owner.data();v.a=a.data();
        const auto host=metal_abi::prepare_volume(v,jobs.data(),deferred);
        compact+=host.count;retries+=int(deferred.size());skips+=host.count==0;
        shader::Diffusion cfg{host.count,host.vacant};
        std::memcpy(moves.data(),jobs.data(),sizeof(moves));
        std::memcpy(slots.data(),p.data(),sizeof(slots));
        auto gpu_owner=owner;
        for(int i=0;i<n;++i)if(a[i].pending)apply_attempt(v,i);
        std::shuffle(order.begin(),order.end(),rng);
        for(auto i:order)shader::reserve_volume(moves.data(),locks.data(),cfg,i);
        std::shuffle(order.begin(),order.end(),rng);
        for(auto i:order)shader::apply_volume(moves.data(),locks.data(),cfg,slots.data(),gpu_owner.data(),i);
        std::array<Particle,n> result;
        std::memcpy(result.data(),slots.data(),sizeof(result));
        v.p=result.data();v.owner=gpu_owner.data();
        metal_abi::finish_volume(v,deferred);
        assert(owner==gpu_owner && std::memcmp(result.data(),p.data(),sizeof(p))==0);
        for(auto lock:locks)assert(lock==~0u);
    }
    assert(compact>0 && retries>0 && skips>0);
    std::printf("PASS volume n=%d trials=%d proposed=%d compact=%d deferred=%d skipped=%d\n",
                n,trials,proposed,compact,retries,skips);
}

// Run both encoders on the same buffers for many successive events in
// different lane orders. Exercise raw 64-bit seeds and partial walks.
void chain_test(std::mt19937& rng) {
    using namespace resident;
    static_assert(sizeof(shader::VolumeStep)==sizeof(metal_abi::VolumeStep),"batch ABI");
    const int n=513,sites=1024;
    Model m{};m.species=5;m.sites=m.capacity=sites;
    for(auto& sp:m.sp){sp.dimension=3;sp.dt=INFINITY;}
    State s{};s.high=n;
    std::array<Particle,n> p{};
    std::array<Attempt,n> a{};
    std::array<int,sites> owner{};
    std::array<int,sites*12> neighbors;
    std::array<shader::Particle,n> gpu{};
    std::array<shader::Path,n> paths{};
    std::array<unsigned,sites> locks{};
    std::array<unsigned,n+7> order;
    std::iota(order.begin(),order.end(),0);
    for(int j=0;j<sites;++j)owner[j]=j<n?j:j%11==0?-5:-1;
    for(int i=0;i<n;++i)p[i]={i,2,uint64_t(i+1)};
    for(int i=0;i<sites;++i)
        std::fill_n(&neighbors[12*i],12,i?i-1:n);
    View v{};v.m=&m;v.s=&s;v.p=p.data();v.owner=owner.data();v.a=a.data();v.neighbors=neighbors.data();
    auto other=owner;
    std::memcpy(gpu.data(),p.data(),sizeof(p));
    for(unsigned t=1;t<=2048;++t) {
        s.seed=(uint64_t(rng())<<32)|rng();s.event=0xffffffffu-t;
        s.selected=t==1?2:2+int(t&1);s.alpha=t%3==1?1.:t%3==0?.5:.001;
        if(t==2)for(int i=0;i<n;++i)p[i].species=gpu[i].species=i%5?2+i%2:1;
        if(t!=1)for(int& x:neighbors)x=int(rng()%sites);
        const auto host=metal_abi::volume_step(v,t*n);
        shader::VolumeStep cfg{};
        std::memcpy(&cfg,&host,sizeof(cfg));
        for(int i=0;i<n;++i) {
            initialize_attempt(v,i);
            const auto sample=shader::walk_sample(cfg.seed,cfg.event_id,i);
            Random random(s.seed,s.event,i);
            assert(int(sample.direction)==random.index(12));
            const auto draw=metal_abi::limit(random.uniform());
            assert(sample.draw.x==draw.high && sample.draw.y==draw.low);
        }
        auto copy=p;
        auto occupants=owner;
        std::array<Attempt,n> attempts{};
        View packet=v;packet.p=copy.data();packet.owner=occupants.data();packet.a=attempts.data();
        shader::DrawBatch b{n,n,cfg.seed,cfg.event_id,0};
        std::array<shader::Proposal,n> out{};
        std::array<metal_abi::Proposal,n> props{};
        for(unsigned i=0;i<n+5;++i)shader::propose_batch(out.data(),b,i);
        std::memcpy(props.data(),out.data(),sizeof(props));
        const int used=metal_abi::commit_proposals(packet,props.data());
        assert(used>0);
        for(int i=0;i<n;++i)if(a[i].pending)apply_attempt(v,i);
        assert(occupants==owner && std::memcmp(copy.data(),p.data(),sizeof(p))==0);
        std::shuffle(order.begin(),order.end(),rng);
        for(auto i:order)shader::propose_chain(paths.data(),locks.data(),cfg,gpu.data(),other.data(),neighbors.data(),i);
        std::shuffle(order.begin(),order.end(),rng);
        for(auto i:order)shader::apply_chain(paths.data(),locks.data(),cfg,gpu.data(),other.data(),i);
        assert(other==owner && std::memcmp(gpu.data(),p.data(),sizeof(p))==0);
        if(t==1)assert(owner[n]==0 && owner[n-1]==-1 && owner[0]==1);
    }
    std::printf("PASS Philox and batched volume: 2048 steps including a 513-slot chain\n");
}

int main(){
    using namespace resident;
    static_assert(sizeof(shader::DrawBatch)==sizeof(metal_abi::DrawBatch),"header ABI");
    static_assert(sizeof(shader::Proposal)==sizeof(metal_abi::Proposal),"rank ABI");
    static_assert(sizeof(shader::Parameters)==sizeof(metal_abi::Parameters),"parameters");
    static_assert(sizeof(shader::Work)==sizeof(metal_abi::Work),"work");
    static_assert(sizeof(shader::Particle)==sizeof(Particle),"particle");
    constexpr int n=128,sites=192;
    std::mt19937 rng(12345);
    std::array<unsigned,n> order;
    std::iota(order.begin(),order.end(),0);
    int retries=0,recruitments=0;
    std::array<unsigned,sites> locks{};
    for(int trial=0;trial<8192;++trial) {
        Model m{};m.species=7;m.rules=5;m.capacity=n;m.sites=sites;
        // Competition for the same partner, annihilation, same-species
        // collisions and adsorption on support 5. Species 6 lives on 5.
        m.sp[2].dimension=3;m.sp[6].location=5;
        m.rr[0]={2,2,3,4,-1,0,0,0.25};
        m.rr[1]={2,3,2,-1,-1,0,0,0.50};
        m.rr[2]={2,2,2,3,-1,0,0,0.90};
        m.rr[3]={2,2,5,6,-1,0,0,0.95};
        m.rr[4]={2,2,6,6,-1,0,0,0.45};
        const bool generated=(trial>=4096 && trial<6144) || trial>=6656,recruit=trial>=6144;
        if(recruit){
            m.sp[2].recruits=1;m.sp[6].dimension=2;
            m.rr[4]={2,2,6,6,6,0,0,1.};
        }
        State s{};s.selected=2;s.event=trial+1;s.high=n;
        s.alpha=trial%3==0?1.:trial%3==1?0.25:0.37481923521;
        std::array<Particle,n> p{};
        std::array<Attempt,n> a{};
        std::array<int,sites> owner{};
        std::array<int,sites*12> neighbors{};
        for(auto& d:neighbors)d=int(rng()%sites);
        for(int i=0;i<sites;++i)owner[i]=i<n?i:(i%4?-1:-6);
        for(int i=0;i<n;++i) {
            int sp=i%7==0?6:i%5==0?3:2;
            p[i]={i,sp,uint64_t(0x80000000u+i)};
            double draw=Random(72,trial,i).uniform();
            if(i%8==0)draw=0.25;
            if(i%8==1)draw=0.25+0x1p-53; // next possible Philox draw
            if(i%8==2)draw=0.;
            a[i]={i,int(rng()%sites),sp==2,0,p[i].id,draw};
        }
        auto initial=p;auto gpu_owner=owner;
        View v{};v.m=&m;v.s=&s;v.p=p.data();v.owner=owner.data();v.a=a.data();v.neighbors=neighbors.data();
        std::array<uint16_t,sites> mask{};
        if(trial>=7168) {
            // 3D walkers can only recruit at a surface contact. Bound
            // walkers use the same static bits for their 2D hop.
            for(int i=0;i<sites;++i)for(int d=0;d<12;++d) {
                int j=owner[neighbors[12*i+d]];
                if(j==-6 || (j>=0 && p[j].species==6))mask[i]|=uint16_t(1u<<d);
            }
            v.surface=mask.data();
            if(trial>=7680)s.selected=6;
        }
        if(generated || recruit) {
            s.seed=trial==8191?UINT64_MAX:uint64_t(trial)*0x9e3779b97f4a7c15ull;
            if(trial==8191)s.event=UINT32_MAX;
            if(trial>=7680)for(int i=0;i<n;i+=7) {
                // Every set bit must lead to a surface site, including
                // when testing all degrees 0..12 of the synthetic lattice.
                const int degree=(trial+i)%13;
                mask[i]=uint16_t((1u<<degree)-1u);
                for(int d=0;d<12;++d)
                    neighbors[12*i+d]=d>=degree ? 1 : d%2 ? 128+4*d : 7*d;
            }
            for(int i=0;i<n;++i)initialize_attempt(v,i);
        }
        std::array<metal_abi::Work,n> jobs{};
        auto host=metal_abi::prepare(v,jobs.data(),generated);
        host.last=(trial+1)*n;
        shader::Parameters cfg{};
        std::array<shader::Work,n> w{};
        std::array<shader::Particle,n> slots{};
        std::memcpy(&cfg,&host,sizeof(cfg));
        std::memcpy(w.data(),jobs.data(),sizeof(w));
        std::memcpy(slots.data(),p.data(),sizeof(slots));
        for(int i=0;i<n;++i)if(a[i].pending)apply_attempt(v,i);
        if(generated || recruit) {
            // Read only the second row, including a final event at UINT32_MAX.
            shader::DrawBatch b{2*n,n,shader::uint2(unsigned(s.seed>>32),unsigned(s.seed)),
                                unsigned(s.event-1),0};
            std::array<shader::Proposal,2*n> out{};
            for(unsigned k=0;k<2*n+3;++k)shader::propose_batch(out.data(),b,k);
            std::array<metal_abi::Proposal,n> props{};
            std::memcpy(props.data(),out.data()+n,sizeof(props));
            props[trial%n].large=UINT32_MAX; // exercise exact rejection fallback
            std::array<Attempt,n> attempts{};
            auto copy=initial;
            auto occupants=gpu_owner;
            View packet=v;packet.p=copy.data();packet.a=attempts.data();packet.owner=occupants.data();
            int used=metal_abi::commit_proposals(packet,props.data());
            assert(used>0 && occupants==owner && std::memcmp(copy.data(),p.data(),sizeof(p))==0);
            for(int i=0;i<n;++i)if(a[i].pending) {
                assert(attempts[i].source==a[i].source && attempts[i].target==a[i].target);
                assert(attempts[i].draw==a[i].draw && attempts[i].id==a[i].id && attempts[i].span==a[i].span);
                --used;
            }
            assert(!used);
        }
        if(recruit)for(int i=0;i<n;++i)if(initial[i].species==2 && p[i].species==6 && p[i].site!=a[i].target)++recruitments;
        std::shuffle(order.begin(),order.end(),rng);
        for(unsigned i:order)shader::reserve_sites(w.data(),locks.data(),cfg,slots.data(),neighbors.data(),mask.data(),i);
        if(generated)for(int i=0;i<n;++i)if(a[i].pending) {
            assert(w[i].src==a[i].source);
            assert(w[i].dst==(a[i].span==14?-1-a[i].target:a[i].target));
            const auto draw=metal_abi::limit(a[i].draw);
            assert(w[i].draw.x==draw.high && w[i].draw.y==draw.low);
        }
        std::shuffle(order.begin(),order.end(),rng);
        for(unsigned i:order)shader::apply_sites(w.data(),locks.data(),cfg,slots.data(),gpu_owner.data(),i);
        std::memcpy(initial.data(),slots.data(),sizeof(initial));
        v.p=initial.data();v.owner=gpu_owner.data();
        std::memcpy(jobs.data(),w.data(),sizeof(w));
        for(int i=0;i<n;++i)if(w[i].src>=0){metal_abi::ordered_retry(v,i,jobs[i]);++retries;}
        assert(gpu_owner==owner);
        assert(std::memcmp(initial.data(),p.data(),sizeof(p))==0);
    }
    assert(recruitments>0);
    std::printf("PASS host shader semantics: 8192 permutations, %d ordered retries, %d recruitments\n",retries,recruitments);
    chain_test(rng);
    volume_test<4,6>(rng,true,6*6*6*6*16);
    volume_test<513,1024>(rng,false,4096);
}
