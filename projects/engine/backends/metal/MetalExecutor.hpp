#pragma once
#include "../cuda/resident/ResidentCore.hpp"
#include <memory>

namespace resident {
// Metal owns shared buffers. Only a completed command may hand them back to
// the C++ scheduler, which also owns the event calendar and Philox streams.
struct MetalExecutor {
    virtual ~MetalExecutor()=default;
    virtual Particle* particles()=0;
    virtual int* owners()=0;
    virtual void dispatch(View v)=0;
    unsigned long long steps=0;
};
#ifdef __APPLE__
std::unique_ptr<MetalExecutor> create_metal(View v);
#endif
}
