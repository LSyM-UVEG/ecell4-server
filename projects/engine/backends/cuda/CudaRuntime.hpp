#ifndef LSYM_CUDA_RUNTIME_HPP
#define LSYM_CUDA_RUNTIME_HPP
#include <memory>
#include <map>
#include <string>
#include <ecell4/spatiocyte/SurfaceStencil.hpp>
#include <ecell4/spatiocyte/BulkCompute.hpp>

namespace lsym {
// Per-world resources; one submitting simulation owner, just like ThreadPool.
// CPU state is authoritative. Device mirrors are disposable and not checkpointed.
class CudaRuntime {
public:
    CudaRuntime();
    ~CudaRuntime();
    CudaRuntime(const CudaRuntime&) = delete;
    CudaRuntime& operator=(const CudaRuntime&) = delete;
    void set_mode(const std::string& mode);
    std::map<std::string,std::string> status() const;
    bool prepare(const std::shared_ptr<ecell4::LatticeSpaceVectorImpl>& space,
                 const ecell4::MoleculePool::container_type& molecules,
                 const ecell4::spatiocyte::SurfaceDimensions& dimensions,
                 std::vector<ecell4::spatiocyte::SurfaceMask>& result);
    bool prepare_volume(const std::shared_ptr<ecell4::LatticeSpaceVectorImpl>& space,
                 const ecell4::MoleculePool::container_type& molecules,
                 std::vector<ecell4::spatiocyte::VolumeRow>& result);
    bool reaction_thresholds(const std::vector<std::int64_t>& offsets,
                 const std::vector<double>& rates,const std::vector<double>& factors,
                 double alpha,std::vector<double>& result);
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}
#endif
