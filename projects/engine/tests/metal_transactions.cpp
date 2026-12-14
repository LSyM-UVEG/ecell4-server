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
using atomic_uint=unsigned;
constexpr int memory_order_relaxed=0;
inline uint atomic_load_explicit(uint* p,int){return *p;}
inline void atomic_fetch_min_explicit(uint* p,uint i,int){*p=std::min(*p,i);}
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

int main(){
    using namespace resident;
    static_assert(sizeof(shader::Parameters)==sizeof(metal_abi::Parameters),"parameters");
    static_assert(sizeof(shader::Work)==sizeof(metal_abi::Work),"work");
    static_assert(sizeof(shader::Particle)==sizeof(Particle),"particle");
    constexpr int n=128,sites=192;
    std::mt19937 rng(12345);
    std::array<unsigned,n> order;
    std::iota(order.begin(),order.end(),0);
    int retries=0;
    for(int trial=0;trial<4096;++trial) {
        Model m{};m.species=7;m.rules=5;m.capacity=n;m.sites=sites;
        // Competition for the same partner, annihilation, same-species
        // collisions and adsorption on support 5. Species 6 lives on 5.
        m.sp[2].dimension=3;m.sp[6].location=5;
        m.rr[0]={2,2,3,4,-1,0,0,0.25};
        m.rr[1]={2,3,2,-1,-1,0,0,0.50};
        m.rr[2]={2,2,2,3,-1,0,0,0.90};
        m.rr[3]={2,2,5,6,-1,0,0,0.95};
        m.rr[4]={2,2,6,6,-1,0,0,0.45};
        State s{};s.selected=2;s.event=trial+1;s.high=n;
        s.alpha=trial%3==0?1.:trial%3==1?0.25:0.37481923521;
        std::array<Particle,n> p{};
        std::array<Attempt,n> a{};
        std::array<int,sites> owner{};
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
        View v{};v.m=&m;v.s=&s;v.p=p.data();v.owner=owner.data();v.a=a.data();
        std::array<metal_abi::Work,n> jobs{};
        auto host=metal_abi::prepare(v,jobs.data());
        shader::Parameters cfg{};
        std::array<shader::Work,n> w{};
        std::array<shader::Particle,n> slots{};
        std::memcpy(&cfg,&host,sizeof(cfg));
        std::memcpy(w.data(),jobs.data(),sizeof(w));
        std::memcpy(slots.data(),p.data(),sizeof(slots));
        for(int i=0;i<n;++i)if(a[i].pending)apply_attempt(v,i);
        std::array<unsigned,sites> locks;locks.fill(~0u);
        std::shuffle(order.begin(),order.end(),rng);
        for(unsigned i:order)shader::reserve_sites(w.data(),locks.data(),cfg,i);
        std::shuffle(order.begin(),order.end(),rng);
        for(unsigned i:order)shader::apply_sites(w.data(),locks.data(),cfg,slots.data(),gpu_owner.data(),i);
        std::memcpy(initial.data(),slots.data(),sizeof(initial));
        v.p=initial.data();v.owner=gpu_owner.data();
        for(int i=0;i<n;++i)if(w[i].src>=0){apply_attempt(v,i);++retries;}
        assert(gpu_owner==owner);
        assert(std::memcmp(initial.data(),p.data(),sizeof(p))==0);
    }
    std::printf("PASS host shader semantics: 4096 permutations, %d ordered retries\n",retries);
}
