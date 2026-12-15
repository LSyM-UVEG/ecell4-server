#include "ResidentWalk.hpp"
#include <cooperative_groups.h>
using namespace resident;

// Cooperative launch only. Occupancy is checked for the compiled kernel and
// requested block size. The entire grid shares a single calendar and queues.
template<bool local,bool diffusion=false>
__device__ __forceinline__ void run_grid(View v,double until) {
    const int rank=blockIdx.x*blockDim.x+threadIdx.x;
    if(!rank){v.s->end=until;v.s->done=0;}
    __shared__ Model model;
    for(int i=threadIdx.x;i<sizeof(Model)/sizeof(int);i+=blockDim.x)
        ((int*)&model)[i]=((const int*)v.m)[i];
    __syncthreads();
    v.m=&model;
    walk<local,true,diffusion>(v,cooperative_groups::this_grid(),rank,gridDim.x*blockDim.x);
}

// Keep the general launch available for wide blocks. Limiting the local
// kernel to 512 lanes leaves room for the controller and its cached index.
extern "C" __global__ void __launch_bounds__(1024) resident_grid(View v,double until){
    run_grid<false>(v,until);
}
extern "C" __global__ void resident_grid_local(View v,double until){
    run_grid<true>(v,until);
}

// Separate entry point keeps the smaller schedule out of reactive walks.
extern "C" __global__ void __launch_bounds__(1024) resident_grid_diffusion(View v,double until){
    run_grid<false,true>(v,until);
}
