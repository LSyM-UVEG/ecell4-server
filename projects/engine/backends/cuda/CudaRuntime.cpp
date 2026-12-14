#include "CudaRuntime.hpp"
#include "SurfacePtx.hpp"
#include <atomic>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <cstdint>
#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace lsym { namespace {
// Small, private subset of the public CUDA Driver ABI. No dependency on
// cudart/NVRTC at runtime and no toolkit required on CPU-only build hosts.
using Ptr=unsigned long long;
struct Driver {
    void* library=nullptr;
#define API(name, signature) using name##_type=int (*) signature; name##_type name=nullptr
    API(cuInit,(unsigned)); API(cuDeviceGet,(int*,int));
    API(cuDeviceGetName,(char*,int,int)); API(cuDeviceGetAttribute,(int*,int,int));
    API(cuCtxCreate_v2,(void**,unsigned,int)); API(cuCtxDestroy_v2,(void*));
    API(cuCtxPushCurrent_v2,(void*)); API(cuCtxPopCurrent_v2,(void**));
    API(cuModuleLoadData,(void**,const void*)); API(cuModuleGetFunction,(void**,void*,const char*));
    API(cuMemAlloc_v2,(Ptr*,std::size_t)); API(cuMemFree_v2,(Ptr));
    API(cuMemcpyHtoD_v2,(Ptr,const void*,std::size_t)); API(cuMemcpyDtoH_v2,(void*,Ptr,std::size_t));
    API(cuLaunchKernel,(void*,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,void*,void**,void**));
    API(cuCtxSynchronize,()); API(cuGetErrorString,(int,const char**));
#undef API
    void* symbol(const char* name) {
#ifdef _WIN32
        return reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(library),name));
#else
        return dlsym(library,name);
#endif
    }
    Driver() {
#ifdef _WIN32
        library=LoadLibraryExW(L"nvcuda.dll",nullptr,LOAD_LIBRARY_SEARCH_SYSTEM32);
#else
        library=dlopen("libcuda.so.1",RTLD_NOW|RTLD_LOCAL);
#endif
        if (!library) throw std::runtime_error("NVIDIA CUDA driver library unavailable");
        try {
#define LOAD(name) name=reinterpret_cast<name##_type>(symbol(#name)); if(!name) throw std::runtime_error("CUDA driver missing " #name)
            LOAD(cuInit); LOAD(cuDeviceGet); LOAD(cuDeviceGetName); LOAD(cuDeviceGetAttribute);
            LOAD(cuCtxCreate_v2); LOAD(cuCtxDestroy_v2); LOAD(cuCtxPushCurrent_v2); LOAD(cuCtxPopCurrent_v2);
            LOAD(cuModuleLoadData); LOAD(cuModuleGetFunction); LOAD(cuMemAlloc_v2); LOAD(cuMemFree_v2);
            LOAD(cuMemcpyHtoD_v2); LOAD(cuMemcpyDtoH_v2); LOAD(cuLaunchKernel); LOAD(cuCtxSynchronize); LOAD(cuGetErrorString);
#undef LOAD
        } catch (...) { close(); throw; }
    }
    void close() {
        if (!library) return;
#ifdef _WIN32
        FreeLibrary(static_cast<HMODULE>(library));
#else
        dlclose(library);
#endif
        library=nullptr;
    }
    ~Driver(){close();}
    void check(int result,const char* operation) {
        if (!result) return;
        const char* message=nullptr; cuGetErrorString(result,&message);
        throw std::runtime_error(std::string(operation)+": "+(message?message:"CUDA error")+" ("+std::to_string(result)+")");
    }
};
struct ContextGuard {
    Driver& d;
    ContextGuard(Driver& driver,void* context):d(driver){d.check(d.cuCtxPushCurrent_v2(context),"push CUDA context");}
    ~ContextGuard(){void* old=nullptr; d.cuCtxPopCurrent_v2(&old);}
};
struct Buffer { Ptr pointer=0; std::size_t capacity=0; };
int device_ordinal() {
    const char* value=std::getenv("ECELL_SPATIOCYTE_CUDA_DEVICE");
    if (!value) return 0;
    char* end=nullptr; long number=std::strtol(value,&end,10);
    if(!*value||*end||number<0||number>65535) throw std::invalid_argument("ECELL_SPATIOCYTE_CUDA_DEVICE must be in [0,65535]");
    return static_cast<int>(number);
}
void validate_mode(const std::string& mode) {
    if(mode!="auto"&&mode!="off"&&mode!="required") throw std::invalid_argument("CUDA mode must be auto, off or required");
}

}

struct CudaRuntime::Impl {
    std::string mode,device_name,error;
    bool failed=false;
    int ordinal;
    std::unique_ptr<Driver> driver;
    void *context=nullptr,*module=nullptr,*mask_kernel=nullptr,*update_kernel=nullptr;
    void *volume_kernel=nullptr,*reaction_kernel=nullptr;
    Buffer periodic,volume_coords,volume_rows,reaction_offsets,reaction_rates,reaction_factors,reaction_results;
    std::shared_ptr<ecell4::LatticeSpaceVectorImpl> volume_space;
    std::uint64_t volume_revision=0,volume_batches=0,volume_count=0,reaction_batches=0,reaction_count=0;
    Buffer flags,coords,masks,delta_sites,delta_values;
    std::shared_ptr<ecell4::LatticeSpaceVectorImpl> space;
    ecell4::spatiocyte::SurfaceDimensions dimensions;
    std::vector<unsigned char> host_flags;
    std::vector<std::int64_t> host_coords,changed;
    std::vector<unsigned char> values;
    std::uint64_t epoch=0;
    std::uint64_t batches=0,rows=0,uploads=0,downloads=0,full_uploads=0,delta_uploads=0;
    explicit Impl(std::string value):mode(std::move(value)),ordinal(device_ordinal()){validate_mode(mode);}
    ~Impl() { if(context && driver) driver->cuCtxDestroy_v2(context); }
    void init() {
        if(context) return;
        driver.reset(new Driver());
        auto& d=*driver; d.check(d.cuInit(0),"cuInit");
        int device; d.check(d.cuDeviceGet(&device,ordinal),"cuDeviceGet");
        int major=0,minor=0;
        d.check(d.cuDeviceGetAttribute(&major,75,device),"compute capability major");
        d.check(d.cuDeviceGetAttribute(&minor,76,device),"compute capability minor");
        if(major<5||(major==5&&minor<2)) throw std::runtime_error("CUDA backend needs compute capability >= 5.2");
        char name[256]={}; d.check(d.cuDeviceGetName(name,256,device),"device name"); device_name=name;
        d.check(d.cuCtxCreate_v2(&context,0,device),"create CUDA context");
        // Creation pushes the new context. Restore the caller's context first.
        void* popped=nullptr; d.check(d.cuCtxPopCurrent_v2(&popped),"pop created context");
        ContextGuard guard(d,context);
        d.check(d.cuModuleLoadData(&module,surface_ptx),"load embedded PTX");
        d.check(d.cuModuleGetFunction(&mask_kernel,module,"surface_masks"),"surface kernel");
        d.check(d.cuModuleGetFunction(&update_kernel,module,"update_flags"),"delta kernel");
        d.check(d.cuModuleGetFunction(&volume_kernel,module,"volume_neighbors"),"volume kernel");
        d.check(d.cuModuleGetFunction(&reaction_kernel,module,"reaction_thresholds"),"reaction kernel");
    }
    void reserve(Buffer& b,std::size_t n) {
        if(n<=b.capacity) return;
        Ptr fresh=0; driver->check(driver->cuMemAlloc_v2(&fresh,n),"allocate CUDA buffer");
        if(b.pointer) driver->cuMemFree_v2(b.pointer);
        b.pointer=fresh; b.capacity=n;
    }
    void upload(Buffer& b,const void* data,std::size_t n) {
        if(!n) return;
        reserve(b,n); driver->check(driver->cuMemcpyHtoD_v2(b.pointer,data,n),"upload CUDA buffer"); uploads+=n;
    }
    void launch(void* kernel,std::size_t n,void** args) {
        if(!n) return;
        if(n>std::size_t(std::numeric_limits<int>::max())) throw std::length_error("CUDA batch too large");
        driver->check(driver->cuLaunchKernel(kernel,static_cast<unsigned>((n+127)/128),1,1,128,1,1,0,nullptr,args,nullptr),"launch CUDA kernel");
    }
    bool failure(const std::exception& e) {
        failed=true; error=e.what();
        if(mode=="required") throw std::runtime_error("Required CUDA backend failed: "+error);
        static std::atomic<bool> warned{false};
        if(!warned.exchange(true)) std::cerr<<"Spatiocyte CUDA fallback: "<<error<<std::endl;
        return false;
    }
};

CudaRuntime::CudaRuntime() {
    const char* mode=std::getenv("ECELL_SPATIOCYTE_CUDA");
    impl_.reset(new Impl(mode?mode:"auto"));
    if(impl_->mode=="required") { try{impl_->init();}catch(const std::exception& e){impl_->failure(e);} }
}
CudaRuntime::~CudaRuntime()=default;
void CudaRuntime::set_mode(const std::string& mode) {
    std::unique_ptr<Impl> next(new Impl(mode));
    if(mode=="required") next->init(); // Keep existing resources if validation fails.
    impl_=std::move(next);
}
std::map<std::string,std::string> CudaRuntime::status() const {
    const auto& p=*impl_;
    return {{"mode",p.mode},{"state",p.failed?"failed":p.context?"ready":p.mode=="off"?"off":"not_initialized"},
            {"device",p.device_name},{"error",p.error},{"batches",std::to_string(p.batches)},
            {"rows",std::to_string(p.rows)},{"upload_bytes",std::to_string(p.uploads)},
            {"download_bytes",std::to_string(p.downloads)},{"full_uploads",std::to_string(p.full_uploads)},
            {"delta_updates",std::to_string(p.delta_uploads)},
            {"volume_batches",std::to_string(p.volume_batches)},{"volume_rows",std::to_string(p.volume_count)},
            {"reaction_batches",std::to_string(p.reaction_batches)},{"reaction_channels",std::to_string(p.reaction_count)},
            {"scope","surface-and-volume-neighbors;ordered-reaction-thresholds"}};
}
bool CudaRuntime::prepare(const std::shared_ptr<ecell4::LatticeSpaceVectorImpl>& lattice,
        const ecell4::MoleculePool::container_type& molecules,
        const ecell4::spatiocyte::SurfaceDimensions& dimensions,
        std::vector<ecell4::spatiocyte::SurfaceMask>& result) {
    auto& p=*impl_;
    if(p.mode=="off") return false;
    if(p.failed) {if(p.mode=="required") throw std::runtime_error(p.error); return false;}
    try {
        p.init(); ContextGuard guard(*p.driver,p.context);
        auto eligibility=[&](ecell4::Integer coord) {
            // Match get_neighbor's actual marker, including bulk writes to
            // border sites. A global periodic flag alone is insufficient.
            if(lattice->cuda_periodic_site(coord)) return static_cast<unsigned char>(3);
            const auto found=dimensions.find(lattice->read_only_voxel_pool(coord));
            return static_cast<unsigned char>(found==dimensions.end()?2:found->second?1:0);
        };
        const bool full=p.space!=lattice || p.dimensions!=dimensions || lattice->cuda_requires_full() || p.epoch!=lattice->cuda_epoch() ||
                        p.host_flags.size()!=static_cast<std::size_t>(lattice->size());
        if(full) {
            p.host_flags.resize(lattice->size());
            for(ecell4::Integer i=0;i<lattice->size();++i) p.host_flags[i]=eligibility(i);
            p.upload(p.flags,p.host_flags.data(),p.host_flags.size()); ++p.full_uploads;
            p.space=lattice; p.dimensions=dimensions;
        } else {
            p.changed.clear(); p.values.clear();
            // Repeated coordinates are deduplicated by updating the host mirror
            // immediately. Only eligibility changes cross PCIe; ordinary hops
            // of a surface species over its surface leave the flags unchanged.
            for(auto coord:lattice->cuda_changes()) {
                const auto value=eligibility(coord);
                if(value!=p.host_flags[coord]) {
                    p.host_flags[coord]=value; p.changed.push_back(coord); p.values.push_back(value);
                }
            }
            if(!p.changed.empty()) {
                p.upload(p.delta_sites,p.changed.data(),p.changed.size()*sizeof(std::int64_t));
                p.upload(p.delta_values,p.values.data(),p.values.size());
                std::int64_t n=p.changed.size();
                void* args[]={&p.flags.pointer,&p.delta_sites.pointer,&p.delta_values.pointer,&n};
                p.launch(p.update_kernel,p.changed.size(),args); ++p.delta_uploads;
            }
        }
        p.host_coords.resize(molecules.size());
        for(std::size_t i=0;i<molecules.size();++i) p.host_coords[i]=molecules[i].coordinate;
        p.upload(p.coords,p.host_coords.data(),p.host_coords.size()*sizeof(std::int64_t));
        result.resize(molecules.size()); p.reserve(p.masks,result.size()*sizeof(result[0]));
        const auto shape=lattice->shape();
        std::int64_t n=molecules.size(),cols=shape.col,rows=shape.row,layers=shape.layer;
        void* args[]={&p.flags.pointer,&p.coords.pointer,&p.masks.pointer,&n,&cols,&rows,&layers};
        p.launch(p.mask_kernel,molecules.size(),args);
        p.driver->check(p.driver->cuCtxSynchronize(),"complete CUDA preparation");
        p.driver->check(p.driver->cuMemcpyDtoH_v2(result.data(),p.masks.pointer,result.size()*sizeof(result[0])),"download masks");
        p.downloads+=result.size()*sizeof(result[0]); ++p.batches; p.rows+=molecules.size();
        lattice->cuda_acknowledge_changes(); p.epoch=lattice->cuda_epoch();
        return true;
    } catch(const std::exception& e) {return p.failure(e);}
}
bool CudaRuntime::prepare_volume(const std::shared_ptr<ecell4::LatticeSpaceVectorImpl>& lattice,
        const ecell4::MoleculePool::container_type& molecules,
        std::vector<ecell4::spatiocyte::VolumeRow>& result) {
    auto& p=*impl_;
    if(p.mode=="off") return false;
    if(p.failed) {if(p.mode=="required") throw std::runtime_error(p.error); return false;}
    try {
        static_assert(sizeof(ecell4::Integer)==sizeof(std::int64_t),"CUDA coordinates need 64-bit Integer");
        p.init(); ContextGuard guard(*p.driver,p.context);
        if(p.volume_space!=lattice || p.volume_revision!=lattice->neighbor_revision()) {
            std::vector<unsigned char> flags(lattice->size());
            for(ecell4::Integer i=0;i<lattice->size();++i) flags[i]=lattice->cuda_periodic_site(i);
            p.upload(p.periodic,flags.data(),flags.size());
            p.volume_space=lattice; p.volume_revision=lattice->neighbor_revision();
        }
        p.host_coords.resize(molecules.size());
        for(std::size_t i=0;i<molecules.size();++i) p.host_coords[i]=molecules[i].coordinate;
        p.upload(p.volume_coords,p.host_coords.data(),p.host_coords.size()*sizeof(std::int64_t));
        result.resize(molecules.size()); p.reserve(p.volume_rows,result.size()*sizeof(result[0]));
        const auto shape=lattice->shape();
        std::int64_t n=molecules.size(),cols=shape.col,rows=shape.row,layers=shape.layer;
        void* args[]={&p.periodic.pointer,&p.volume_coords.pointer,&p.volume_rows.pointer,&n,&cols,&rows,&layers};
        p.launch(p.volume_kernel,molecules.size(),args);
        p.driver->check(p.driver->cuCtxSynchronize(),"complete CUDA 3D neighbors");
        p.driver->check(p.driver->cuMemcpyDtoH_v2(result.data(),p.volume_rows.pointer,result.size()*sizeof(result[0])),"download 3D neighbors");
        p.downloads+=result.size()*sizeof(result[0]); ++p.volume_batches; p.volume_count+=molecules.size();
        return true;
    } catch(const std::exception& e) {return p.failure(e);}
}
bool CudaRuntime::reaction_thresholds(const std::vector<std::int64_t>& offsets,
        const std::vector<double>& rates,const std::vector<double>& factors,
        double alpha,std::vector<double>& result) {
    auto& p=*impl_;
    if(p.mode=="off" || rates.empty()) return false;
    if(p.failed) {if(p.mode=="required") throw std::runtime_error(p.error); return false;}
    try {
        if(offsets.size()!=factors.size()+1 || offsets.front()!=0 || offsets.back()!=static_cast<std::int64_t>(rates.size()))
            throw std::invalid_argument("Invalid reaction CSR dimensions");
        for(std::size_t i=1;i<offsets.size();++i)
            if(offsets[i]<offsets[i-1]) throw std::invalid_argument("Unordered reaction CSR offsets");
        p.init(); ContextGuard guard(*p.driver,p.context);
        p.upload(p.reaction_offsets,offsets.data(),offsets.size()*sizeof(offsets[0]));
        p.upload(p.reaction_rates,rates.data(),rates.size()*sizeof(rates[0]));
        p.upload(p.reaction_factors,factors.data(),factors.size()*sizeof(factors[0]));
        result.resize(rates.size()); p.reserve(p.reaction_results,result.size()*sizeof(result[0]));
        std::int64_t n=factors.size();
        void* args[]={&p.reaction_offsets.pointer,&p.reaction_rates.pointer,&p.reaction_factors.pointer,
                      &alpha,&p.reaction_results.pointer,&n};
        p.launch(p.reaction_kernel,factors.size(),args);
        p.driver->check(p.driver->cuCtxSynchronize(),"complete CUDA reaction thresholds");
        p.driver->check(p.driver->cuMemcpyDtoH_v2(result.data(),p.reaction_results.pointer,result.size()*sizeof(result[0])),"download reaction thresholds");
        p.downloads+=result.size()*sizeof(result[0]); ++p.reaction_batches; p.reaction_count+=rates.size();
        return true;
    } catch(const std::exception& e) {return p.failure(e);}
}
}
