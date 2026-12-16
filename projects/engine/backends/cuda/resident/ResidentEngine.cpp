#include "ResidentCore.hpp"
#include "ResidentArrays.hpp"
#include "ResidentFilament.hpp"
#include "../../metal/MetalExecutor.hpp"
#include "ResidentPtx.hpp"
#include "../../threads/ThreadPool.hpp"
#include <memory>
#include <string>
#include <cstring>
#include <mutex>
#include <stdexcept>
#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#define API extern "C" __declspec(dllexport)
#define CC __stdcall
#else
#include <dlfcn.h>
#define API extern "C" __attribute__((visibility("default")))
#define CC
#endif
using namespace resident;
namespace {
thread_local std::string error;
using DevicePtr=unsigned long long;
struct Driver {
    void* library=nullptr;void* context=nullptr;void* module=nullptr;void* kernel=nullptr;
    void* grid_module=nullptr;void* grid_kernel=nullptr;void* local_kernel=nullptr;void* diffusion_kernel=nullptr;
    std::once_flag grid_loaded;
    int cooperative=0, multiprocessors=0;
    int (CC *attribute)(int*,int,int);
    int (CC *occupancy)(int*,void*,int,size_t);
    int (CC *launch_grid)(void*,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,void*,void**);
    int (CC *init)(unsigned);
    int (CC *getdevice)(int*,int);
    int (CC *create)(void**,unsigned,int);
    int (CC *push)(void*);
    int (CC *pop)(void**);
    int (CC *load)(void**,const void*);
    int (CC *function)(void**,void*,const char*);
    int (CC *alloc)(DevicePtr*,size_t);
    int (CC *free)(DevicePtr);
    int (CC *fill)(DevicePtr,unsigned char,size_t);
    int (CC *upload)(DevicePtr,const void*,size_t);
    int (CC *download)(void*,DevicePtr,size_t);
    int (CC *streamcreate)(void**,unsigned);
    int (CC *streamdestroy)(void*);
    int (CC *sync)(void*);
    int (CC *launch)(void*,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,void*,void**,void**);
    static void check(int e){if(e)throw std::runtime_error("CUDA driver error "+std::to_string(e));}
    template<class T> void symbol(T& p,const char* name){
#ifdef _WIN32
        p=reinterpret_cast<T>(GetProcAddress((HMODULE)library,name));
#else
        p=reinterpret_cast<T>(dlsym(library,name));
#endif
        if(!p)throw std::runtime_error(std::string("Missing CUDA API ")+name);
    }
    Driver(){
#ifdef _WIN32
        library=LoadLibraryExW(L"nvcuda.dll",nullptr,LOAD_LIBRARY_SEARCH_SYSTEM32);
#else
        library=dlopen("libcuda.so.1",RTLD_NOW|RTLD_LOCAL);
#endif
        if(!library)throw std::runtime_error("NVIDIA driver unavailable; resident CUDA cannot run");
        symbol(init,"cuInit");symbol(getdevice,"cuDeviceGet");symbol(create,"cuCtxCreate_v2");
        symbol(push,"cuCtxPushCurrent_v2");symbol(pop,"cuCtxPopCurrent_v2");
        symbol(load,"cuModuleLoadData");symbol(function,"cuModuleGetFunction");
        symbol(alloc,"cuMemAlloc_v2");symbol(free,"cuMemFree_v2");
        symbol(fill,"cuMemsetD8_v2");
        symbol(upload,"cuMemcpyHtoD_v2");symbol(download,"cuMemcpyDtoH_v2");
        symbol(streamcreate,"cuStreamCreate");symbol(streamdestroy,"cuStreamDestroy_v2");
        symbol(sync,"cuStreamSynchronize");symbol(launch,"cuLaunchKernel");
        check(init(0));int device;check(getdevice(&device,0));check(create(&context,0,device));
        symbol(attribute,"cuDeviceGetAttribute");
        check(attribute(&multiprocessors,16,device)); // CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT
        check(attribute(&cooperative,95,device)); // CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH
        if(cooperative){
            symbol(occupancy,"cuOccupancyMaxActiveBlocksPerMultiprocessor");
            symbol(launch_grid,"cuLaunchCooperativeKernel");
        }
        check(load(&module,resident_ptx));check(function(&kernel,module,"resident_run"));
        void* previous;check(pop(&previous));
    }
    int grid_limit(int lanes,int requested,void*& selected,bool diffusion){
        if(!cooperative)return 0;
        std::call_once(grid_loaded,[this]{
            check(load(&grid_module,resident_grid_ptx));
            check(function(&grid_kernel,grid_module,"resident_grid"));
            check(function(&diffusion_kernel,grid_module,"resident_grid_diffusion"));
            check(function(&local_kernel,grid_module,"resident_grid_local"));
        });
        selected=diffusion ? diffusion_kernel : (lanes<=512 ? local_kernel : grid_kernel);
        int per_sm=0;check(occupancy(&per_sm,selected,lanes,0));
        // Specialization can lower occupancy. Preserve
        // explicit grid sizes whenever the general kernel can fit them.
        if(selected!=grid_kernel && requested>per_sm*multiprocessors){
            int general=0;
            check(occupancy(&general,grid_kernel,lanes,0));
            if(general>per_sm){selected=grid_kernel;per_sm=general;}
        }
        return per_sm*multiprocessors;
    }
};
Driver& driver(){static Driver d;return d;}
struct Context {Driver& d;Context():d(driver()){Driver::check(d.push(d.context));}~Context(){void* p;d.pop(&p);}};
struct Engine {
    Model model;State state{};std::vector<Particle> particles;std::vector<int> owners,neighbors;
    std::vector<Attempt> attempts;std::unique_ptr<std::atomic<int>[]> locks;lsym::ThreadPool pool;
    std::unique_ptr<lsym::ThreadPool> hosts;
    std::vector<uint16_t> surface;
    std::vector<int> contacts,partner;
    uint32_t capture_mask=0;
    std::vector<int> sources;
    SourceClock births{};
    double source_rate=0;
    DevicePtr batch_views=0;size_t batch_capacity=0;void* stream=nullptr;
    bool gpu;View device{};std::vector<DevicePtr> allocations;
    int last_blocks=0;
    std::unique_ptr<MetalExecutor> metal;

    // Compile multiplicities once. Products of the same support share a
    // capacity check even when they are different species. Retain only the
    // immutable site lists needed by sources, ordered by lattice coordinate.
    void prepare_sources(const int* products,int length) {
        const auto& m=model;
        if(!products || length!=m.rules*m.species)
            throw std::invalid_argument("Invalid source product table");
        const int offset=m.species+1;
        sources.resize(offset+m.rules+1);
        bool used[MAX_SP]={};
        for(int r=0;r<m.rules;++r){
            sources[offset+r]=int(sources.size());
            if(m.rr[r].order)continue;
            source_rate+=m.rr[r].k;
            if(!std::isfinite(source_rate))throw std::invalid_argument("Invalid total source propensity");
            const int* row=products+r*m.species;
            for(int p=0;p<m.species;++p)
                if(row[p]<0 || (row[p] && (m.sp[p].structure || !m.sp[m.sp[p].location].structure ||
                                         m.sp[p].location==1)))
                    throw std::invalid_argument("Source products require fixed supports");
            for(int s=0;s<m.species;++s){
                int64_t total=0;
                int terms=0;
                for(int p=0;p<m.species;++p)if(row[p] && m.sp[p].location==s){
                    total+=row[p];++terms;
                }
                if(!terms)continue;
                used[s]=true;
                // More than the entire lattice can never fit. Do not
                // allocate memory proportional to a reaction coefficient.
                sources.push_back(s);
                sources.push_back(total>m.sites?m.sites+1:int(total));
                sources.push_back(terms);
                for(int p=0;p<m.species;++p)if(row[p] && m.sp[p].location==s){
                    sources.push_back(p);
                    sources.push_back(row[p]);
                }
            }
            if(int(sources.size())==sources[offset+r])
                throw std::invalid_argument("Empty source batch");
        }
        sources[offset+m.rules]=int(sources.size());
        int cursor[MAX_SP]={};
        auto support=[&](int site){
            const int slot=owners[site];
            return slot<0?-slot-1:m.sp[particles[slot].species].location;
        };
        for(int site=0;site<m.sites;++site){
            const int s=support(site);
            if(used[s])++cursor[s];
        }
        int end=int(sources.size());
        for(int s=0;s<m.species;++s){
            sources[s]=end;
            end+=cursor[s];
            cursor[s]=sources[s];
        }
        sources[m.species]=end;
        sources.resize(end);
        for(int site=0;site<m.sites;++site){
            const int s=support(site);
            if(used[s])sources[cursor[s]++]=site;
        }
    }

    Engine(const Model& m,const int* o,const int* n,const Particle* p,int count,uint64_t seed,int backend,int threads,
           const int* table=nullptr,int length=0,const int* products=nullptr,int product_size=0):
      model(m),particles(m.capacity),owners(o,o+m.sites),neighbors(n,n+m.sites*12),
      attempts(backend==1?0:m.capacity),locks(backend==1||threads==1?nullptr:new std::atomic<int>[m.sites]),pool(backend==1?1:threads),gpu(backend==1) {
        if(backend<0||backend>2)throw std::invalid_argument("Unknown resident backend");
        for(auto& part:particles)part.species=-1;
        std::copy(p,p+count,particles.begin());state.seed=seed;state.high=count;state.partial=-1;
        // Surface eligibility may be cached only when occupancy cannot change
        // dimension and no reaction destroys a structural support. Otherwise
        // retain the full 13-site read/write footprint and live neighbor scan.
        bool fixed=true,has_surface=false,has_source=false;
        // Derive this flag here as well for direct callers of the C ABI.
        for(int s=0;s<m.species;++s)model.sp[s].recruits=0;
        for(int r=0;r<m.rules;++r){
            const Rule& q=m.rr[r];
            if(q.order==0)has_source=true;
            if(q.order==2 && q.q>=0){
                model.sp[q.a==q.p?q.b:q.a].recruits=1;
                has_surface=true;
            }
        }
        for(int s=0;s<m.species;++s)if(!m.sp[s].structure&&m.sp[s].dimension!=3&&std::isfinite(m.sp[s].dt))has_surface=true;
        for(int s=0;s<m.species;++s)if(!m.sp[s].structure&&m.sp[s].dimension!=m.sp[m.sp[s].location].dimension)fixed=false;
        for(int r=0;r<m.rules;++r){const auto& q=m.rr[r];if(q.order==2)for(int s:{q.a,q.b})if(m.sp[s].structure&&(q.p<0||m.sp[q.p].location!=s))fixed=false;}
        if(fixed&&has_surface){surface.resize(m.sites);View v=view();for(int site=0;site<m.sites;++site)for(int d=0;d<12;++d)if(m.sp[species_at(v,n[site*12+d])].dimension<=2)surface[site]|=uint16_t(1u<<d);}
        if(table){
            if(!fixed || surface.empty())
                throw std::invalid_argument("Surface capture requires fixed surface supports");
            if(backend==2)throw std::invalid_argument("Extended surface capture is unavailable on Metal");
            if(length<m.sites+1 || table[0]!=m.sites+1 || table[m.sites]!=length)
                throw std::invalid_argument("Invalid surface capture table length");
            const auto v=view();
            auto support_at=[&](int site){
                const int sp=species_at(v,site);
                return m.sp[sp].structure?sp:m.sp[sp].location;
            };
            for(int i=0;i<m.sites;++i){
                if(table[i]>table[i+1] || table[i+1]>length)
                    throw std::invalid_argument("Invalid surface capture offset");
                for(int j=table[i];j<table[i+1];++j){
                    const int dst=table[j];
                    if(dst<0 || dst>=m.sites || dst==i || support_at(i)!=support_at(dst)
                            || m.sp[support_at(i)].dimension!=2)
                        throw std::invalid_argument("Invalid surface capture target");
                }
            }
            for(int r=0;r<m.rules;++r){
                const auto& q=m.rr[r];
                if(q.order!=2)continue;
                const auto& a=m.sp[q.a];const auto& b=m.sp[q.b];
                if(!a.structure && !b.structure && a.dimension==2 && b.dimension==2 && a.location==b.location)
                    capture_mask|=(1u<<q.a)|(1u<<q.b);
            }
            if(!gpu){
                contacts.assign(table,table+length);
                partner.resize(m.capacity);
            }
        }
        if(has_source){
            for(int r=0;r<m.rules;++r){
                const auto& q=m.rr[r];
                if(q.order==2)for(int s:{q.a,q.b})
                    if(m.sp[s].structure && (q.p<0 || m.sp[q.p].location!=s))
                        throw std::invalid_argument("Sources cannot use mutable structural supports");
            }
            prepare_sources(products,product_size);
        }else if(products || product_size)throw std::invalid_argument("Unexpected source product table");
        for(int s=0;s<m.species;++s)state.next[s]=INFINITY;
        recount(view());
        register_species(view());
        if(backend==2){
#ifdef __APPLE__
            metal=create_metal(view());
            // From here on CPU and GPU operate on the same Metal buffers.
            std::vector<Particle>().swap(particles);std::vector<int>().swap(owners);
#else
            throw std::invalid_argument("Metal requires macOS");
#endif
        }
        if(gpu){Context c;
            try {
                device.m=upload(&model,sizeof(model));device.s=upload(&state,sizeof(state));
                device.p=upload(particles.data(),particles.size()*sizeof(Particle));
                device.owner=upload(owners.data(),owners.size()*sizeof(int));
                device.neighbors=upload(neighbors.data(),neighbors.size()*sizeof(int));
                const size_t lock_bytes=(size_t(m.sites)+1)*sizeof(Ticket);
                device.locks=upload<Ticket>(nullptr,lock_bytes);
                Driver::check(c.d.fill((DevicePtr)device.locks,0,lock_bytes));
                device.a=upload<Attempt>(nullptr,m.capacity*sizeof(Attempt));
                const size_t index_words=(m.species+1)*(words_for(m.capacity)+groups_for(m.capacity));
                device.masks=upload<uint32_t>(nullptr,index_words*sizeof(uint32_t));
                // Two queues, two lengths and the controller invalidation flag.
                device.active=upload<int>(nullptr,(2*size_t(m.capacity)+3)*sizeof(int));
                if(!surface.empty())device.surface=upload(surface.data(),surface.size()*sizeof(uint16_t));
                if(has_source){
                    device.sources=upload(sources.data(),sources.size()*sizeof(int));
                    device.births=upload(&births,sizeof(births));
                    device.source_rate=source_rate;
                }
                if(capture_mask){
                    device.contacts=upload(table,size_t(length)*sizeof(int));
                    device.partner=upload<int>(nullptr,size_t(m.capacity)*sizeof(int));
                    device.capture_mask=capture_mask;
                }
                Driver::check(c.d.sync(nullptr)); // initialization precedes nonblocking streams
            } catch(...) {for(auto ptr:allocations)c.d.free(ptr);throw;}
        }
    }
    ~Engine(){if(gpu){Context c;if(stream)c.d.streamdestroy(stream);if(batch_views)c.d.free(batch_views);for(auto ptr:allocations)c.d.free(ptr);}}
    template<class T> T* upload(const T* src,size_t size){DevicePtr ptr;Driver::check(driver().alloc(&ptr,size));allocations.push_back(ptr);if(src)Driver::check(driver().upload(ptr,src,size));return reinterpret_cast<T*>(ptr);}
    View view(){return {&model,&state,metal?metal->particles():particles.data(),metal?metal->owners():owners.data(),neighbors.data(),nullptr,attempts.data(),nullptr,nullptr,surface.empty()?nullptr:surface.data(),contacts.data(),partner.data(),capture_mask,
                        sources.data(),sources.empty()?nullptr:&births,source_rate};}
    void prepare_batch(size_t count){
        // Descriptors are refreshed for every call: no cached peer lifetime or
        // batch ordering. Only allocation and stream lifetime are persistent.
        if(count>batch_capacity){
            DevicePtr fresh;
            Driver::check(driver().alloc(&fresh,count*(sizeof(View)+sizeof(State))));
            if(batch_views)driver().free(batch_views);
            batch_views=fresh;
            batch_capacity=count;
        }
        if(!stream)Driver::check(driver().streamcreate(&stream,1));
    }
    template<class F> void parallel(F f){pool.parallel_for(state.high,128,[&](size_t a,size_t b){for(size_t i=a;i<b;++i)f(int(i));});}
    lsym::ThreadPool& host_pool(int requested,int worlds){
        if(requested<1||requested>256)throw std::invalid_argument("host threads must be in [1,256]");
        unsigned count=unsigned(std::min(requested,worlds));
        // One owner per world/batch. Persist workers across observations and do
        // not create idle workers when the batch has only one independent job.
        if(!hosts||hosts->size()!=count)hosts.reset(new lsym::ThreadPool(count));
        return *hosts;
    }
    void run_cpu(){View v=view();
        if(metal && metal->advance_volume(v))return;
        while(true){select_event(v);if(state.done)break;if(state.selected<0)continue;
            // Dynamic surface eligibility needs a live 13-site read set.
            // Use the shared CPU scheduler for that case and Metal otherwise.
            if(metal && (model.sp[state.selected].dimension==3 || v.surface)){
                if(!metal->generates(v))parallel([&](int i){initialize_attempt(v,i);});
                metal->dispatch(v);
                ++state.rounds;recount(v);register_species(v);continue;
            }
            if(pool.size()==1){
                // Ascending logical order is the serial reference of the
                // conflict scheduler. Snapshot all identities before applying
                // any event, so products never inherit a consumed attempt.
                for(int i=0;i<state.high;++i)initialize_attempt(v,i);
                for(int i=0;i<state.high;++i)if(attempts[i].pending){apply_attempt(v,i);attempts[i].pending=0;}
                ++state.rounds;recount(v);register_species(v);continue;
            }
            parallel([&](int i){initialize_attempt(v,i);});
            while(true){
                bool any=false;for(int i=0;i<state.high;++i)any=any||attempts[i].pending;
                if(!any)break;
                parallel([&](int i){if(attempts[i].pending)for(int d=0;d<attempts[i].span;++d)locks[footprint(v,i,d)].store(INT_MAX,std::memory_order_relaxed);});
                parallel([&](int i){if(attempts[i].pending)for(int d=0;d<attempts[i].span;++d){auto& a=locks[footprint(v,i,d)];int x=a.load();while(x>i&&!a.compare_exchange_weak(x,i)){} }});
                parallel([&](int i){if(!attempts[i].pending)return;for(int d=0;d<attempts[i].span;++d)if(locks[footprint(v,i,d)].load()!=i)return;apply_attempt(v,i);attempts[i].pending=0;});
                ++state.rounds;
            }recount(v);register_species(v);
        }
    }
    void download_all(){if(gpu){Context c;Driver::check(c.d.download(particles.data(),(DevicePtr)device.p,particles.size()*sizeof(Particle)));Driver::check(c.d.download(owners.data(),(DevicePtr)device.owner,owners.size()*sizeof(int)));}}
};
void validate(const Model& m,const int* o,const int* n,const Particle* p,int count){
    if(m.sites<1||m.sites>100000000||m.capacity!=m.sites||m.species<2||m.species>MAX_SP||m.rules<0||m.rules>MAX_RR||count<0||count>m.capacity)throw std::invalid_argument("Invalid resident dimensions");
    for(int s=0;s<m.species;++s){auto& sp=m.sp[s];if(sp.location<0||sp.location>=m.species||!(sp.dt>0)||!(sp.alpha>0&&sp.alpha<=1))throw std::invalid_argument("Invalid species kinetics/location");}
    for(int r=0;r<m.rules;++r){auto& q=m.rr[r];if(q.order<0||q.order>2||(q.order && q.a<0)||q.a>=m.species||q.b>=m.species||q.p>=m.species||q.q>=m.species||q.k<0||!std::isfinite(q.k)||q.probability<0||!std::isfinite(q.probability))throw std::invalid_argument("Invalid rule");
        if(q.order==0 && (q.a!=-1 || q.b!=-1 || q.p!=-1 || q.q!=-1))
            throw std::invalid_argument("Source terms must use the product table");
        if((q.order==2 && q.b<0) || (q.order==1 && m.sp[q.a].structure) ||
           (q.p>=0 && m.sp[q.p].structure) || (q.q>=0 && (q.p<0 || m.sp[q.q].structure)))
            throw std::invalid_argument("Unsupported reaction stoichiometry/structure product");
        if(q.order==2 && q.q>=0){
            int volume=q.a==q.p?q.b:q.a;
            if(q.p!=q.q || (q.a!=q.p && q.b!=q.p) || m.sp[q.p].dimension!=2 ||
               m.sp[volume].dimension!=3 || m.sp[volume].structure)
                throw std::invalid_argument("Unsupported two-product collision");
        }
    }
    for(int i=0;i<m.sites;++i){if(o[i]>=count||o[i]<-m.species||(o[i]>=0 && p[o[i]].site!=i))throw std::invalid_argument("Invalid occupancy");for(int d=0;d<12;++d)if(n[i*12+d]<0||n[i*12+d]>=m.sites)throw std::invalid_argument("Invalid neighbor");}
    for(int i=0;i<count;++i)if(p[i].site<0||p[i].site>=m.sites||p[i].species<0||p[i].species>=m.species||o[p[i].site]!=i||!p[i].id)throw std::invalid_argument("Invalid particle");
}
}
API const char* resident_error(){return error.c_str();}
API int resident_abi(int what){int sizes[]={sizeof(Model),sizeof(State),sizeof(Particle),sizeof(Species),sizeof(Rule),sizeof(SourceClock)};return what>=0&&what<6?sizes[what]:-1;}
API uint32_t resident_random_zero(int i){Random r(0,0,0);uint32_t x=0;for(int j=0;j<=i;++j)x=r.next();return x;}
API void* resident_create(const Model* m,const int* owner,const int* neighbors,const Particle* p,int count,uint64_t seed,int backend,int threads){try{validate(*m,owner,neighbors,p,count);return new Engine(*m,owner,neighbors,p,count,seed,backend,threads);}catch(const std::exception& e){error=e.what();return nullptr;}}
API void* resident_create_surface(const Model* m,const int* owner,const int* neighbors,const Particle* p,
        int count,uint64_t seed,int backend,int threads,const int* table,int length){
    try{
        if(!table)throw std::invalid_argument("Missing surface capture table");
        validate(*m,owner,neighbors,p,count);
        return new Engine(*m,owner,neighbors,p,count,seed,backend,threads,table,length);
    }catch(const std::exception& e){error=e.what();return nullptr;}
}
API void* resident_create_sources(const Model* m,const int* owner,const int* neighbors,const Particle* p,
        int count,uint64_t seed,int backend,int threads,const int* table,int length,const int* products,int size){
    try{
        if(!products || (!table && length))throw std::invalid_argument("Missing source or contact table");
        validate(*m,owner,neighbors,p,count);
        return new Engine(*m,owner,neighbors,p,count,seed,backend,threads,table,length,products,size);
    }catch(const std::exception& e){error=e.what();return nullptr;}
}
API uint64_t resident_metal_steps(void* handle){auto& e=*static_cast<Engine*>(handle);return e.metal?e.metal->steps:0;}
API int resident_metal_metrics(void* handle,uint64_t* out,int capacity){
    if(!handle || !out || capacity<5)return -1;
    auto& m=static_cast<Engine*>(handle)->metal;
    if(!m)return -1;
    out[0]=m->submissions;out[1]=m->generated;out[2]=m->ordered;
    out[3]=m->wait_ns;out[4]=m->gpu_ns;
    return 0;
}
API void resident_destroy(void* engine){delete static_cast<Engine*>(engine);}
API int resident_last_blocks(void* handle){return static_cast<Engine*>(handle)->last_blocks;}
API int resident_run_blocks(void** handles,int count,double until,int lanes,int host_threads,int blocks){try{
    if(count<1||count>1024||!std::isfinite(until)||lanes<32||lanes>1024||lanes%32||blocks<0||host_threads<1||host_threads>256)throw std::invalid_argument("Invalid batch/launch/boundary");
    bool gpu=static_cast<Engine*>(handles[0])->gpu;
    if(blocks>1&&(!gpu||count!=1))throw std::invalid_argument("Cooperative blocks require one CUDA world");
    for(int i=0;i<count;++i){auto& e=*static_cast<Engine*>(handles[i]);if(e.gpu!=gpu||until<=e.state.time)throw std::invalid_argument("Mixed backend or non-increasing boundary");}
    if(gpu){Context c;
        auto& first=*static_cast<Engine*>(handles[0]);
        void* grid_kernel=nullptr;
        const bool automatic=blocks==0;
        // Recruitment redistributes mobile particles between volume,
        // membrane and complexes. A single species can drop below a band
        // even as the number of active molecules and contact work stay high.
        if(automatic){
            int largest=0,mobile=0;
            bool recruitment=false;
            for(int s=0;s<first.model.species;++s){
                const auto& sp=first.model.sp[s];
                if(!std::isfinite(sp.dt))continue;
                recruitment=recruitment||sp.recruits;
                mobile+=first.state.counts[s];
                largest=std::max(largest,first.state.counts[s]);
            }
            const int population=recruitment?mobile:largest;
            const int target=population>=4096?32:population>=2048?16:population>=1024?8:1;
            blocks=count==1?std::min(target,c.d.multiprocessors):1;
            // Keep each proposal in registers if the entire dense world
            // fits in a resident grid. Leave explicit launch shapes alone.
            if(count==1 && population>8192 && 4LL*population>=first.state.high)
                blocks=std::max(blocks,(first.state.high+lanes-1)/lanes);
        }
        if(blocks>1){
            // Test the immutable model, never just the current number of
            // reactions. Dormant rules still require the general scheduler.
            bool diffusion=first.model.rules==0;
            for(int s=0;diffusion && s<first.model.species;++s){
                const auto& sp=first.model.sp[s];
                // A live support can itself participate in a move. Only
                // implicit (negative owner) vacancies admit independent chains.
                if(std::isfinite(sp.dt) && (sp.dimension!=3 || first.state.counts[sp.location]))
                    diffusion=false;
            }
            int limit=c.d.grid_limit(lanes,blocks,grid_kernel,diffusion);
            if(automatic && blocks>limit && blocks>c.d.multiprocessors){
                // Otherwise limit barrier traffic while scanning the bitmap.
                blocks=c.d.multiprocessors;
                limit=c.d.grid_limit(lanes,blocks,grid_kernel,diffusion);
            }
            if(automatic)blocks=std::max(1,std::min(blocks,limit));
            else if(blocks>limit)throw std::invalid_argument("Requested cooperative CUDA grid exceeds resident block limit "+std::to_string(limit));
        }
        // The device owns the calendar between launches. Only creation and
        // restore upload State. Pass the next physical boundary by value.
        first.prepare_batch(count>1?count:0);
        DevicePtr dv=0,observed=0;
        std::vector<View> views;
        std::vector<State> states;
        if(count>1){
            views.resize(count);
            states.resize(count);
            auto& hosts=first.host_pool(host_threads,count);
            hosts.parallel_for(count,32,[&](size_t a,size_t b){
                for(size_t i=a;i<b;++i)views[i]=static_cast<Engine*>(handles[i])->device;
            });
            dv=first.batch_views;
            observed=dv+count*sizeof(View);
            Driver::check(c.d.upload(dv,views.data(),count*sizeof(View)));
            Driver::check(c.d.sync(nullptr));
        }
        if(blocks>1){
            void* args[]={&first.device,&until};
            Driver::check(c.d.launch_grid(grid_kernel,blocks,1,1,lanes,1,1,0,first.stream,args));
        }else{
            void* args[]={&first.device,&dv,&observed,&until};
            Driver::check(c.d.launch(c.d.kernel,count,1,1,lanes,1,1,0,first.stream,args,nullptr));
        }
        Driver::check(c.d.sync(first.stream));
        // One contiguous download for the whole ensemble, even if the caller
        // has reordered, removed or added worlds since the previous call.
        if(count==1){
            Driver::check(c.d.download(&first.state,(DevicePtr)first.device.s,sizeof(State)));
            first.last_blocks=blocks;
        }else{
            Driver::check(c.d.download(states.data(),observed,count*sizeof(State)));
            for(int i=0;i<count;++i){
                auto& e=*static_cast<Engine*>(handles[i]);
                e.state=states[i];
                e.last_blocks=blocks;
            }
        }
    }else{
        for(int i=0;i<count;++i){auto& e=*static_cast<Engine*>(handles[i]);e.state.end=until;e.state.done=0;}
        auto& hosts=static_cast<Engine*>(handles[0])->host_pool(host_threads,count);hosts.parallel_for(count,1,[&](size_t a,size_t b){for(size_t i=a;i<b;++i)static_cast<Engine*>(handles[i])->run_cpu();});
    }
    for(int i=0;i<count;++i)if(static_cast<Engine*>(handles[i])->state.error)throw std::runtime_error("Resident state error "+std::to_string(static_cast<Engine*>(handles[i])->state.error));
    return 0;
}catch(const std::exception& e){error=e.what();return -1;}}
API int resident_run(void** handles,int count,double until,int lanes,int host_threads){
    return resident_run_blocks(handles,count,until,lanes,host_threads,1);
}
// Cross the Python boundary once per group of samples. Each time remains a
// physical observation, with the original partial walks and scheduling.
API int resident_samples(void* handle,const double* times,int n,int* counts){
    if(!handle || !times || !counts || n<1 || n>256){error="Invalid count buffer";return -1;}
    auto& e=*static_cast<Engine*>(handle);
    for(int j=0;j<n;++j){
        if(!std::isfinite(times[j]) || times[j]<=(j?times[j-1]:e.state.time)){
            error="Non-increasing sampling time";
            return -1;
        }
    }
    for(int j=0;j<n;++j){
        if(resident_run_blocks(&handle,1,times[j],256,1,0))return -1;
        std::copy_n(e.state.counts,e.model.species,counts+j*e.model.species);
    }
    return 0;
}
API int resident_filament(const double* parts,int count,double radius,const int* box,
                          int size,int threads,unsigned char* mask){
    try {filament::classify(parts,count,radius,box,size,threads,mask);return 0;}
    catch(const std::exception& e){error=e.what();return -1;}
}
API int resident_geometry(int sites,int col,int row,int lay,int periodic,int threads,int* base,int* neighbors){
    try {geometry(sites,col,row,lay,periodic!=0,threads,base,neighbors);return 0;}
    catch(const std::exception& e){error=e.what();return -1;}
}
API int resident_unpack(const int64_t* rows,int n,int species,int sites,Particle* out){
    try {unpack_pool(rows,n,species,sites,out);return 0;}
    catch(const std::exception& e){error=e.what();return -1;}
}
API int resident_supports(int sites,int col,int row,int lay,double radius,const double* xyz,int n,int species,int* base){
    try {supports(sites,col,row,lay,radius,xyz,n,species,base);return 0;}
    catch(const std::exception& e){error=e.what();return -1;}
}
API int resident_place(const Model* model,Particle* parts,int n,int* owner){
    try {place(*model,parts,n,owner);return 0;}
    catch(const std::exception& e){error=e.what();return -1;}
}
API int resident_export(void* handle,int col,int row,int lay,double radius,int capacity,Particle* parts,double* xyz){
    try {
        auto& e=*static_cast<Engine*>(handle);
        check_shape(e.model.sites,col,row,lay);
        if(capacity<e.state.high||!(radius>0)||!std::isfinite(radius))throw std::invalid_argument("Invalid export parameters");
        if(e.gpu && e.state.high){
            Context c;Driver::check(c.d.download(e.particles.data(),(DevicePtr)e.device.p,e.state.high*sizeof(Particle)));
        }
        return export_positions(e.view().p,e.state.high,col,row,radius,parts,xyz);
    }catch(const std::exception& e){error=e.what();return -1;}
}
API int resident_read(void* handle,State* state,Particle* particles,int* owner){try{auto& e=*static_cast<Engine*>(handle);*state=e.state;if(particles||owner){e.download_all();auto v=e.view();if(particles)std::copy_n(v.p,e.model.capacity,particles);if(owner)std::copy_n(v.owner,e.model.sites,owner);}return 0;}catch(const std::exception& e){error=e.what();return -1;}}
// Source clocks stay on device during ordinary observations. Fetch them only
// for an explicit snapshot. The legacy State layout and restore ABI are intact.
static_assert(sizeof(SourceClock)==24,"Unexpected source clock layout");
API int resident_source_clock(void* handle,SourceClock* out){
    try{
        auto& e=*static_cast<Engine*>(handle);
        if(!out || e.sources.empty())throw std::invalid_argument("No source clock");
        if(e.gpu){
            Context c;
            Driver::check(c.d.download(out,(DevicePtr)e.device.births,sizeof(*out)));
        }else *out=e.births;
        return 0;
    }catch(const std::exception& e){error=e.what();return -1;}
}
API int resident_restore_sources(void* handle,const State* s,const Particle* p,const int* o,
                                 const SourceClock* births){
    try{
        auto& e=*static_cast<Engine*>(handle);
        if(s->high<0||s->high>e.model.capacity||s->partial!=-1||!s->done)
            throw std::invalid_argument("Checkpoint is not at an observation boundary");
        if(bool(births)!=!e.sources.empty())
            throw std::invalid_argument("Missing or unexpected source clock");
        if(births){
            const auto& b=*births;
            if(b.rejected>b.attempts || b.attempts>s->event ||
               (s->time==0 ? (b.due!=0 || b.attempts) : !(b.due>s->time)) ||
               (!e.source_rate && (b.attempts || (s->time>0 && std::isfinite(b.due)))))
                throw std::invalid_argument("Invalid source clock");
            e.births=b;
        }
        e.state=*s;
        auto v=e.view();
        std::copy_n(p,e.model.capacity,v.p);
        std::copy_n(o,e.model.sites,v.owner);
        if(e.gpu){
            Context c;
            Driver::check(c.d.upload((DevicePtr)e.device.s,&e.state,sizeof(State)));
            Driver::check(c.d.upload((DevicePtr)e.device.p,e.particles.data(),e.particles.size()*sizeof(Particle)));
            Driver::check(c.d.upload((DevicePtr)e.device.owner,e.owners.data(),e.owners.size()*sizeof(int)));
            if(births)Driver::check(c.d.upload((DevicePtr)e.device.births,births,sizeof(*births)));
            Driver::check(c.d.sync(nullptr));
        }
        return 0;
    }catch(const std::exception& e){error=e.what();return -1;}
}
API int resident_restore(void* handle,const State* s,const Particle* p,const int* o){
    return resident_restore_sources(handle,s,p,o,nullptr);
}
