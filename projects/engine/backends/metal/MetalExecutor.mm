#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "MetalArguments.hpp"
#include "MetalSource.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <string>

namespace resident {
namespace {
using namespace metal_abi;
void checkMetal(bool ok, const char* message, NSError* detail=nil) {
    if(!ok)throw std::runtime_error(std::string(message)+(detail?detail.localizedDescription.UTF8String:""));
}
class Dispatch final : public MetalExecutor {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> reserve,apply,volumeReserve=nil,volumeApply=nil;
    id<MTLBuffer> slots,occupancy,locks,work;
    std::vector<int> deferred;
    bool cleanLocks=false;
    id<MTLBuffer> allocate(size_t size) {
        id<MTLBuffer> buffer=[device newBufferWithLength:size options:MTLResourceStorageModeShared];
        checkMetal(buffer!=nil,"Metal shared buffer unavailable");
        return buffer;
    }
public:
    explicit Dispatch(View v) {
        @autoreleasepool {
            device=MTLCreateSystemDefaultDevice();
            checkMetal(device!=nil,"Metal device unavailable");
            queue=[device newCommandQueue];
            checkMetal(queue!=nil,"Metal command queue unavailable");
            NSError* failure=nil;
            NSString* source=[NSString stringWithUTF8String:metal_source];
            id<MTLLibrary> library=[device newLibraryWithSource:source options:nil error:&failure];
            checkMetal(library!=nil,"Metal compilation failed: ",failure);
            reserve=[device newComputePipelineStateWithFunction:[library newFunctionWithName:@"reserve_sites"] error:&failure];
            checkMetal(reserve!=nil,"Metal reservation pipeline: ",failure);
            apply=[device newComputePipelineStateWithFunction:[library newFunctionWithName:@"apply_sites"] error:&failure];
            checkMetal(apply!=nil,"Metal application pipeline: ",failure);
            if(volume_only(*v.m)) {
                volumeReserve=[device newComputePipelineStateWithFunction:[library newFunctionWithName:@"reserve_volume"] error:&failure];
                checkMetal(volumeReserve!=nil,"Metal volume reservation pipeline: ",failure);
                volumeApply=[device newComputePipelineStateWithFunction:[library newFunctionWithName:@"apply_volume"] error:&failure];
                checkMetal(volumeApply!=nil,"Metal volume application pipeline: ",failure);
            }
            slots=allocate(size_t(v.m->capacity)*sizeof(Particle));
            occupancy=allocate(size_t(v.m->sites)*sizeof(int));
            locks=allocate(occupancy.length);
            work=allocate(size_t(v.m->capacity)*sizeof(Work));
            std::memcpy(slots.contents,v.p,slots.length);
            std::memcpy(occupancy.contents,v.owner,occupancy.length);
        }
    }
    Particle* particles() override {return static_cast<Particle*>(slots.contents);}
    int* owners() override {return static_cast<int*>(occupancy.contents);}
private:
    template<class Config>
    void submit(const Config& cfg, bool volume) {
        id<MTLCommandBuffer> command=[queue commandBuffer];
        checkMetal(command!=nil,"Metal command buffer unavailable");
        if(!cleanLocks) {
            id<MTLBlitCommandEncoder> reset=[command blitCommandEncoder];
            checkMetal(reset!=nil,"Metal reset unavailable");
            [reset fillBuffer:locks range:NSMakeRange(0,locks.length) value:255];
            [reset endEncoding];
        }
        cleanLocks=false;
        for(int stage=0;stage<2;++stage) {
            id<MTLComputePipelineState> pipeline=volume ? (stage?volumeApply:volumeReserve) : (stage?apply:reserve);
            id<MTLComputeCommandEncoder> encoder=[command computeCommandEncoder];
            checkMetal(encoder!=nil,"Metal encoder unavailable");
            [encoder setComputePipelineState:pipeline];
            [encoder setBuffer:work offset:0 atIndex:0];
            [encoder setBuffer:locks offset:0 atIndex:1];
            [encoder setBytes:&cfg length:sizeof(cfg) atIndex:2];
            if(stage) {
                [encoder setBuffer:slots offset:0 atIndex:3];
                [encoder setBuffer:occupancy offset:0 atIndex:4];
            }
            NSUInteger width=std::min<NSUInteger>(256,pipeline.maxTotalThreadsPerThreadgroup);
            [encoder dispatchThreadgroups:MTLSizeMake((cfg.count+width-1)/width,1,1)
                    threadsPerThreadgroup:MTLSizeMake(width,1,1)];
            [encoder endEncoding];
        }
        [command commit];
        [command waitUntilCompleted];
        checkMetal(command.status==MTLCommandBufferStatusCompleted,"Metal execution failed: ",command.error);
        cleanLocks=volume;
        ++steps;
    }
public:
    void dispatch(View v) override {
        @autoreleasepool {
            // A support represented by a live slot needs the general semantics.
            if(volumeReserve && !v.s->counts[v.m->sp[v.s->selected].location]) {
                auto moves=static_cast<Move*>(work.contents);
                const Diffusion cfg=prepare_volume(v,moves,deferred);
                if(cfg.count)submit(cfg,true);
                finish_volume(v,deferred);
                return;
            }
            auto jobs=static_cast<Work*>(work.contents);
            const Parameters cfg=prepare(v,jobs);
            if(!cfg.count)return;
            submit(cfg,false);
            // Winners commute with all earlier attempts. Complete the pending
            // suffix in logical order, checking original identities even when
            // an earlier reaction has consumed the attempted molecule.
            for(int i=0;i<cfg.count;++i)if(jobs[i].src>=0)apply_attempt(v,i);
        }
    }
};
}
std::unique_ptr<MetalExecutor> create_metal(View v) {
    return std::unique_ptr<MetalExecutor>(new Dispatch(v));
}
}
