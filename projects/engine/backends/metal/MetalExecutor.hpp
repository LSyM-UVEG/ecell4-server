#pragma once
#include "../cuda/resident/ResidentCore.hpp"
#include <memory>

namespace resident {
// Metal owns shared buffers. Only a completed command may hand them back to
// the C++ scheduler. Philox uses the same event/slot counters on both sides.
struct MetalExecutor {
    virtual ~MetalExecutor()=default;
    virtual Particle* particles()=0;
    virtual int* owners()=0;
    virtual bool advance_volume(View v)=0;
    virtual bool generates(View v) const=0;
    virtual void dispatch(View v)=0;
    unsigned long long steps=0;
    uint64_t submissions=0,generated=0,ordered=0,wait_ns=0,gpu_ns=0;
};
#ifdef __APPLE__
std::unique_ptr<MetalExecutor> create_metal(View v);
#endif
}
