#include "ResidentWalk.hpp"
using namespace resident;
namespace {
struct Block {
    __device__ void sync() const { __syncthreads(); }
};
}

// One independent simulation per block. The calendar and immutable model
// live in shared memory. The membership index has a private row per species.
extern "C" __global__ void resident_run(View single,const View* worlds,State* observed,double until) {
    View v=worlds?worlds[blockIdx.x]:single;
    State* output=v.s;
    __shared__ State state;
    __shared__ Model model;
    for(int i=threadIdx.x;i<sizeof(Model)/sizeof(int);i+=blockDim.x)
        ((int*)&model)[i]=((const int*)v.m)[i];
    if(!threadIdx.x){state=*output;state.end=until;state.done=0;}
    __syncthreads();
    v.m=&model;v.s=&state;
    walk(v,Block{},threadIdx.x,blockDim.x);
    if(!threadIdx.x){
        *output=state;
        if(observed)observed[blockIdx.x]=state;
    }
}
