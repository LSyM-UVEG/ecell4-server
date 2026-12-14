#include <lsym/cuda/CudaRuntime.hpp>
#include <ecell4/core/SerialIDGenerator.hpp>
#include <iostream>
#include <stdexcept>
#include <cmath>
#include <limits>
using namespace ecell4;
using namespace ecell4::spatiocyte;
static void check(bool value, const char* message) {
    if (!value) throw std::runtime_error(message); // also active in Release
}
int main() {
    try {
        std::size_t comparisons=0;
        for (bool periodic : {false,true}) {
            auto space=std::make_shared<LatticeSpaceVectorImpl>(Real3(.8,.7,.6),.02,periodic);
            lsym::CudaRuntime cuda; cuda.set_mode("required");
            Species a("A",.02,.1), b("B",.02,.1), unknown("Unknown",.02,0);
            space->make_molecular_type(a,""); space->make_molecular_type(b,"");
            space->make_molecular_type(unknown,"");
            SurfaceDimensions dims{{space->vacant().get(),true},
                {space->find_voxel_pool(a).get(),false},{space->find_voxel_pool(b).get(),true}};
            SerialIDGenerator<ParticleID> ids;
            MoleculePool::container_type input;
            std::vector<Integer> inside;
            for(Integer c=0;c<space->size();++c) {
                input.emplace_back(ParticleID(),c);
                if(space->is_inside(c)) inside.push_back(c);
            }
            auto verify=[&](lsym::CudaRuntime& runtime) {
                std::vector<SurfaceMask> actual;
                check(runtime.prepare(space,input,dims,actual),"CUDA did not execute");
                check(actual.size()==input.size(),"result length");
                for(std::size_t i=0;i<input.size();++i) {
                    check(actual[i]==collect_surface_mask(*space,input[i].coordinate,dims),"CUDA stencil mismatch");
                    ++comparisons;
                }
                std::vector<VolumeRow> volume;
                check(runtime.prepare_volume(space,input,volume),"CUDA 3D did not execute");
                for(std::size_t i=0;i<input.size();++i) {
                    check(volume[i]==collect_volume_neighbors(*space,input[i].coordinate),"CUDA 3D neighbor mismatch");
                    comparisons+=12;
                }
            };
            for(std::size_t i=0;i<inside.size();++i) {
                if(i%17==0) space->add_voxel(a,ids(),inside[i]);
                else if(i%29==0) space->add_voxel(b,ids(),inside[i]);
                else if(i%53==0) space->add_voxel(unknown,ids(),inside[i]);
            }
            verify(cuda); verify(cuda);
            check(cuda.status().at("full_uploads")=="1","unchanged lattice reuploaded");
            const Integer c=inside[1]; const ParticleID pid=ids();
            space->add_voxel(a,pid,c); verify(cuda);
            check(cuda.status().at("delta_updates")=="1","missing sparse update");
            space->remove_voxel(pid); verify(cuda);
            space->add_voxel(a,ids(),c);
            check(space->move(c,inside[2]),"test move failed"); verify(cuda);
            space->remove_voxel(inside[2]); verify(cuda);
            space->update_voxel(ids(),a,c); verify(cuda); space->remove_voxel(c);
            // Acknowledgement by another mirror must not hide writes.
            lsym::CudaRuntime other; other.set_mode("required"); verify(other);
            space->add_voxel(a,ids(),c); verify(other); verify(cuda);
            space->remove_voxel(c);
            for(int i=0;i<33000;++i) {space->add_voxel(a,ids(),c);space->remove_voxel(c);}
            check(space->cuda_requires_full(),"journal did not bound memory"); verify(cuda);
            dims[space->find_voxel_pool(a).get()]=true; verify(cuda);
            // Bulk insertion can replace a boundary marker. Follow the actual
            // marker like get_neighbor, not merely the space's periodic setting.
            dims[space->find_voxel_pool(unknown).get()]=true; verify(cuda);
            const Species marker("ChangedBoundary",.02,0);
            space->make_molecular_type(marker,""); // intentionally absent from dims
            const auto boundary=space->global2coordinate(Integer3(0,-1,0));
            space->add_voxels(marker,{{ids(),boundary}}); verify(cuda);
            cuda.set_mode("off"); std::vector<SurfaceMask> ignored;
            check(!cuda.prepare(space,input,dims,ignored),"off mode executed GPU");
            cuda.set_mode("required"); verify(cuda);
            // Reset changes occupancy even when dimensions/shape are unchanged.
            space->reset(Real3(.8,.7,.6),.02,periodic);
            dims={{space->vacant().get(),true}}; verify(cuda);
            std::cout << "boundary=" << (periodic?"periodic":"reflecting")
                      << " device=" << cuda.status().at("device") << '\n';
        }
        lsym::CudaRuntime cuda; cuda.set_mode("required");
        const std::vector<std::int64_t> offsets{0,0,1,3,6,9};
        const std::vector<double> rates{0.,.03,.03,1e-300,1e-308,1e-200,1.,2.,std::numeric_limits<double>::infinity()};
        const std::vector<double> factors{0.,1.,3.141592653589793,1e-20,.123456789};
        for(double alpha:{1.,.25,.9999999999999999,1e-200}) {
            std::vector<double> actual,expected(rates.size());
            check(cuda.reaction_thresholds(offsets,rates,factors,alpha,actual),"CUDA reaction thresholds did not execute");
            for(std::size_t i=0;i<factors.size();++i) reaction_threshold_row(offsets,rates,factors,alpha,i,expected);
            check(actual==expected,"CUDA reaction thresholds differ from strict CPU arithmetic");
            comparisons+=actual.size();
        }
        bool rejected=false;
        try {std::vector<double> ignored; cuda.reaction_thresholds({0,2,1,3},{1.,2.,3.},{1.,1.,1.},1.,ignored);}
        catch(const std::exception&) {rejected=true;}
        check(rejected,"Malformed reaction CSR was accepted");
        std::cout << "CUDA_STENCILS_VERIFIED " << comparisons << '\n';
        return 0;
    } catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
