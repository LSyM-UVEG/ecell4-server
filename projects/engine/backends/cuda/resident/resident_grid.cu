#include "ResidentWalk.hpp"
#include <cooperative_groups.h>
using namespace resident;

// Cooperative launch only. Occupancy is checked for the compiled kernel and
// requested block size. The entire grid shares a single calendar and queues.
extern "C" __global__ void resident_grid(View v,double until) {
    const int rank=blockIdx.x*blockDim.x+threadIdx.x;
    if(!rank){v.s->end=until;v.s->done=0;}
    __shared__ Model model;
    for(int i=threadIdx.x;i<sizeof(Model)/sizeof(int);i+=blockDim.x)
        ((int*)&model)[i]=((const int*)v.m)[i];
    __syncthreads();
    v.m=&model;
    walk(v,cooperative_groups::this_grid(),rank,gridDim.x*blockDim.x);
}
