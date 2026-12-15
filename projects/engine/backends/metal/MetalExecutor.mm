#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "MetalArguments.hpp"
#include "MetalSource.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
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
    id<MTLComputePipelineState> proposeChain=nil,applyChain=nil;
    id<MTLComputePipelineState> batch=nil;
    id<MTLBuffer> slots,occupancy,locks,work,geometry=nil,masks=nil;
    id<MTLBuffer> proposals=nil;
    uint64_t batchSeed=0,batchFirst=0,batchEnd=0;
    int batchStride=0;
    static constexpr int minVolumeSlots=128, maxSlots=32768, maxDraws=262144;
    std::vector<int> deferred;
    uint32_t last=0;
    bool cleanLocks=false;
    const bool profile=std::getenv("LSYM_METAL_PROFILE")!=nullptr;
    id<MTLBuffer> allocate(size_t size) {
        id<MTLBuffer> buffer=[device newBufferWithLength:size options:MTLResourceStorageModeShared];
        checkMetal(buffer!=nil,"Metal shared buffer unavailable");
        return buffer;
    }
    id<MTLComputePipelineState> compile(id<MTLLibrary> library,NSString* name) {
        NSError* failure=nil;
        id<MTLFunction> fn=[library newFunctionWithName:name];
        checkMetal(fn!=nil,"Metal kernel unavailable");
        id<MTLComputePipelineState> pipeline=[device newComputePipelineStateWithFunction:fn error:&failure];
        checkMetal(pipeline!=nil,"Metal pipeline: ",failure);
        return pipeline;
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
            reserve=compile(library,@"reserve_sites");
            apply=compile(library,@"apply_sites");
            slots=allocate(size_t(v.m->capacity)*sizeof(Particle));
            occupancy=allocate(size_t(v.m->sites)*sizeof(int));
            locks=allocate(occupancy.length);
            work=allocate(size_t(v.m->capacity)*sizeof(Work));
            std::memcpy(slots.contents,v.p,slots.length);
            std::memcpy(occupancy.contents,v.owner,occupancy.length);
            // This table never changes. If one buffer cannot hold it, retain
            // the CPU proposal path and the original shared-buffer semantics.
            const size_t bytes=size_t(v.m->sites)*12*sizeof(int);
            // Both Intel runners regressed with large chains of encoders.
            // Group draws on Intel too, retaining compact lists as fallback.
#if defined(__x86_64__)
            const bool chainDevice=false;
#else
            const bool chainDevice=true;
#endif
            if((chainDevice || !volume_only(*v.m)) && bytes<=device.maxBufferLength)
                geometry=[device newBufferWithBytes:v.neighbors length:bytes options:MTLResourceStorageModeShared];
            // Only immutable surface eligibility from the C++ validator.
            if(geometry && v.surface)
                masks=[device newBufferWithBytes:v.surface length:size_t(v.m->sites)*sizeof(*v.surface)
                      options:MTLResourceStorageModeShared];
            if(volume_only(*v.m)) {
                volumeReserve=compile(library,@"reserve_volume");
                volumeApply=compile(library,@"apply_volume");
                if(geometry){
                    proposeChain=compile(library,@"propose_chain");
                    applyChain=compile(library,@"apply_chain");
                }
            }
            // Below the volume threshold the compact path can reject an
            // entirely blocked row without any Metal submission. A rule-free
            // model has a fixed high water mark for the whole run.
            if((!volumeReserve || (!chainDevice && v.s->high>=minVolumeSlots && v.s->high<=maxSlots))
               && !std::getenv("LSYM_METAL_DIRECT")) {
                // A fixed 4 MiB working set. Retain the direct encoder when
                // the allocation fails or the live slot range grows too far.
                proposals=[device newBufferWithLength:size_t(maxDraws)*sizeof(Proposal)
                           options:MTLResourceStorageModeShared];
                if(proposals)batch=compile(library,@"propose_batch");
            }
        }
    }
    Particle* particles() override {return static_cast<Particle*>(slots.contents);}
    int* owners() override {return static_cast<int*>(occupancy.contents);}
private:
    id<MTLCommandBuffer> begin() {
        id<MTLCommandBuffer> command=[queue commandBuffer];
        checkMetal(command!=nil,"Metal command buffer unavailable");
        return command;
    }
    void reset(id<MTLCommandBuffer> command,uint8_t value) {
        id<MTLBlitCommandEncoder> blit=[command blitCommandEncoder];
        checkMetal(blit!=nil,"Metal reset unavailable");
        [blit fillBuffer:locks range:NSMakeRange(0,locks.length) value:value];
        [blit endEncoding];
    }
    uint32_t tickets(id<MTLCommandBuffer> command,uint32_t count) {
        // Reinitialize once, at wraparound, or after the small-volume path.
        if(!last || last>UINT32_MAX-count) {
            reset(command,0);
            last=0;
        }
        cleanLocks=false;
        last+=count;
        return last;
    }
    template<class Config>
    void encode(id<MTLCommandBuffer> command,id<MTLComputePipelineState> pipeline,const Config& cfg) {
        id<MTLComputeCommandEncoder> encoder=[command computeCommandEncoder];
        checkMetal(encoder!=nil,"Metal encoder unavailable");
        [encoder setComputePipelineState:pipeline];
        [encoder setBuffer:work offset:0 atIndex:0];
        [encoder setBuffer:locks offset:0 atIndex:1];
        [encoder setBytes:&cfg length:sizeof(cfg) atIndex:2];
        [encoder setBuffer:slots offset:0 atIndex:3];
        [encoder setBuffer:occupancy offset:0 atIndex:4];
        [encoder setBuffer:(geometry ? geometry : occupancy) offset:0 atIndex:5];
        if(pipeline==reserve)[encoder setBuffer:(masks ? masks : occupancy) offset:0 atIndex:6];
        NSUInteger width=std::min<NSUInteger>(256,pipeline.maxTotalThreadsPerThreadgroup);
        [encoder dispatchThreadgroups:MTLSizeMake((cfg.count+width-1)/width,1,1)
                threadsPerThreadgroup:MTLSizeMake(width,1,1)];
        [encoder endEncoding];
    }
    void complete(id<MTLCommandBuffer> command,unsigned count) {
        using Clock=std::chrono::steady_clock;
        const auto start=profile?Clock::now():Clock::time_point{};
        [command commit];
        [command waitUntilCompleted];
        checkMetal(command.status==MTLCommandBufferStatusCompleted,"Metal execution failed: ",command.error);
        if(profile){
            wait_ns+=std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
            if(command.GPUStartTime>0 && command.GPUEndTime>=command.GPUStartTime)
                gpu_ns+=uint64_t((command.GPUEndTime-command.GPUStartTime)*1.e9);
        }
        ++submissions;
        steps+=count;
    }
    bool usesBatch(const View& v) const {
        return batch && v.s->high>0 && v.s->high<=maxSlots;
    }
    void batched_walk(View v) {
        // The entire key is the seed, absolute event and logical slot. The
        // calendar may skip events, stop at a frame, or increase the high
        // water mark after a reaction. Never index a stale or short packet.
        const uint64_t event=v.s->event;
        if(v.s->seed!=batchSeed || event<batchFirst || event>=batchEnd || v.s->high>batchStride) {
            const int stride=std::min(maxSlots,(v.s->high+v.s->high/8+255)&~255);
            const int rows=int(std::min<uint64_t>(std::min(64,maxDraws/stride),(1ULL<<32)-event));
            const DrawBatch cfg{stride*rows,stride,seed_words(v.s->seed),uint32_t(event),0};
            auto command=begin();
            id<MTLComputeCommandEncoder> encoder=[command computeCommandEncoder];
            checkMetal(encoder!=nil,"Metal proposal encoder unavailable");
            [encoder setComputePipelineState:batch];
            [encoder setBuffer:proposals offset:0 atIndex:0];
            [encoder setBytes:&cfg length:sizeof(cfg) atIndex:1];
            NSUInteger width=std::min<NSUInteger>(256,batch.maxTotalThreadsPerThreadgroup);
            [encoder dispatchThreadgroups:MTLSizeMake((cfg.count+width-1)/width,1,1)
                    threadsPerThreadgroup:MTLSizeMake(width,1,1)];
            [encoder endEncoding];
            complete(command,0);
            batchSeed=v.s->seed;batchFirst=event;batchEnd=event+rows;batchStride=stride;
        }
        auto* base=static_cast<const Proposal*>(proposals.contents);
        ordered+=commit_proposals(v,base+(event-batchFirst)*batchStride);
        ++generated;
        ++steps;
    }
public:
    bool advance_volume(View v) override {
        // Counts and clocks do not depend on the displacements in this case.
        // Never pre-schedule across a reaction, observation or live support.
        if(!proposeChain || v.s->high<minVolumeSlots)return false;
        for(int s=0;s<v.m->species;++s)
            if(std::isfinite(v.m->sp[s].dt) && v.s->counts[v.m->sp[s].location])return false;
        const int limit=std::max(1,std::min(64,4194304/v.s->high));
        while(!v.s->done) {
            @autoreleasepool {
                id<MTLCommandBuffer> command=nil;
                int count=0;
                while(count<limit) {
                    select_event(v);
                    if(v.s->done)break;
                    if(v.s->selected<0 || !v.s->counts[v.s->selected])continue;
                    if(!command)command=begin();
                    const auto cfg=volume_step(v,tickets(command,v.s->high));
                    encode(command,proposeChain,cfg);
                    encode(command,applyChain,cfg);
                    ++count;
                    ++v.s->rounds;
                }
                if(count){complete(command,count);generated+=count;}
            }
        }
        return true;
    }
    bool generates(View v) const override {
        if(usesBatch(v))return true;
        const auto& walker=v.m->sp[v.s->selected];
        if(!geometry || volumeReserve)return false;
        if(walker.dimension!=3)return masks!=nil;
        return !walker.recruits || !v.surface || masks!=nil;
    }
    void dispatch(View v) override {
        @autoreleasepool {
            const int selected=v.s->selected;
            if(!v.s->counts[selected])return;
            if(usesBatch(v)){batched_walk(v);return;}
            if(volumeReserve && !v.s->counts[v.m->sp[selected].location]) {
                auto moves=static_cast<Move*>(work.contents);
                const Diffusion cfg=prepare_volume(v,moves,deferred);
                if(cfg.count){
                    auto command=begin();
                    if(!cleanLocks)reset(command,255);
                    encode(command,volumeReserve,cfg);
                    encode(command,volumeApply,cfg);
                    complete(command,1);
                    last=0;
                    cleanLocks=true;
                }
                finish_volume(v,deferred);
                ordered+=deferred.size();
                return;
            }
            if(!geometry && v.m->sp[selected].recruits){
                for(int i=0;i<v.s->high;++i)if(v.a[i].pending){apply_attempt(v,i);++ordered;}
                return;
            }
            auto jobs=static_cast<Work*>(work.contents);
            Parameters cfg=prepare(v,jobs,generates(v));
            auto command=begin();
            cfg.last=tickets(command,cfg.count);
            encode(command,reserve,cfg);
            encode(command,apply,cfg);
            complete(command,1);
            generated+=cfg.generate & 1u;
            // Conflicts and possible recruitment contacts keep their original
            // identity, draw and priority. Recheck all live neighbors in order.
            for(int i=0;i<cfg.count;++i)if(jobs[i].src>=0){
                ordered_retry(v,i,jobs[i]);
                ++ordered;
            }
        }
    }
};
}
std::unique_ptr<MetalExecutor> create_metal(View v) {
    return std::unique_ptr<MetalExecutor>(new Dispatch(v));
}
}
