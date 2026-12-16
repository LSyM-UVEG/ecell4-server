#ifndef ECELL4_LATTICE_SPACE_VECTOR_IMPL_HPP
#define ECELL4_LATTICE_SPACE_VECTOR_IMPL_HPP

#include "HCPLatticeSpace.hpp"
#include <cstdint>
#include <array>

namespace ecell4
{

class LatticeSpaceVectorImpl : public HCPLatticeSpace
{
public:
    typedef HCPLatticeSpace base_type;
    typedef std::vector<std::shared_ptr<VoxelPool>> voxel_container;

public:
    LatticeSpaceVectorImpl(const Real3 &edge_lengths, const Real &voxel_radius,
                           const bool is_periodic = true);
    ~LatticeSpaceVectorImpl();

    /*
     * Space APIs
     *
     * using ParticleID, Species and Posision3
     */

    Integer num_species() const;

    bool remove_voxel(const ParticleID &pid);
    bool remove_voxel(const coordinate_type &coord);

    bool update_structure(const Particle &p);

    /*
     * for Simulator
     *
     * using Species and coordinate_type
     */
    std::vector<VoxelView> list_voxels() const;
    std::vector<VoxelView> list_voxels(const Species &sp) const;
    std::vector<VoxelView> list_voxels_exact(const Species &sp) const;

    bool update_voxel(const ParticleID &pid, const Species &species,
                      const coordinate_type coordinate);
    bool add_voxel(const Species &species, const ParticleID &pid,
                   const coordinate_type &coord);

    bool add_voxels(const Species &species,
                    std::vector<std::pair<ParticleID, coordinate_type>> voxels);

    const Species &find_species(std::string name) const;
    std::vector<coordinate_type> list_coords(const Species &sp) const;
    std::vector<coordinate_type> list_coords_exact(const Species &sp) const;

    std::shared_ptr<VoxelPool>
    get_voxel_pool_at(const coordinate_type &coord) const
    {
        return voxels_.at(coord);
    }

    bool move(const coordinate_type &src, const coordinate_type &dest,
              const std::size_t candidate = 0);
    bool can_move(const coordinate_type &src,
                  const coordinate_type &dest) const;

    coordinate_type get_neighbor(const coordinate_type &coord,
                                 const Integer &nrand) const
    {
        coordinate_type const dest = get_neighbor_(coord, nrand);

        if (voxels_.at(dest) != periodic_)
        {
            return dest;
        }
        else
        {
            return periodic_transpose(dest);
        }
    }

    bool is_periodic() const { return is_periodic_; }
    // Read phase only. Caller must keep this space alive and prohibit writes
    // until all workers have joined the phase barrier.
    const VoxelPool* read_only_voxel_pool(coordinate_type coord) const {
        return voxels_.at(coord).get();
    }
    // Short, bounded probe owned by the submitting simulation thread. It
    // observes writes during one reaction, not during the whole diffusion walk.
    struct WriteProbe {
        std::array<std::pair<coordinate_type,const VoxelPool*>,64> before;
        std::size_t count=0;
        bool overflow=false;
    };
    void begin_write_probe(WriteProbe& probe) {
        if (write_probe_) throw std::logic_error("Nested lattice write probe");
        probe.count=0; probe.overflow=false; write_probe_=&probe;
    }
    void end_write_probe() { write_probe_=nullptr; }
    std::uint64_t neighbor_revision() const { return neighbor_revision_; }
    // Surface encounter lists depend on the underlying supports. An ordinary
    // molecular hop exchanges occupancies without changing these supports.
    std::uint64_t support_revision() const { return support_revision_; }
    void track_supports() { track_supports_ = true; }
#ifdef ECELL4_CUDA
    bool cuda_periodic_site(coordinate_type coord) const { return voxels_.at(coord) == periodic_; }
    // Bounded journal of occupancy writes. Device mirrors acknowledge only
    // after a completed batch; a second consumer forces a complete refresh.
    bool cuda_requires_full() const { return cuda_full_; }
    std::uint64_t cuda_epoch() const { return cuda_epoch_; }
    const std::vector<coordinate_type>& cuda_changes() const { return cuda_changes_; }
    void cuda_acknowledge_changes() {
        cuda_changes_.reserve(65536);
        cuda_changes_.clear(); cuda_full_ = false; cuda_tracking_ = true;
        ++cuda_epoch_;
    }
#endif
#ifdef WITH_HDF5
    /*
     * HDF5 Save
     */
    void save_hdf5(H5::Group *root) const
    {
        save_lattice_space(*this, root, "LatticeSpaceVectorImpl");
    }

    void load_hdf5(const H5::Group &root) { load_lattice_space(root, this); }
#endif

    void reset(const Real3 &edge_lengths, const Real &voxel_radius,
               const bool is_periodic)
    {
        base_type::reset(edge_lengths, voxel_radius, is_periodic);

        is_periodic_ = is_periodic;
        initialize_voxels(is_periodic_);
    }

protected:
    coordinate_type apply_boundary_(const coordinate_type &coord) const
    {
        return periodic_transpose(coord);
    }

    void initialize_voxels(const bool is_periodic);

    std::pair<coordinate_type, bool> move_(coordinate_type from,
                                           coordinate_type to,
                                           const std::size_t candidate = 0);

    std::pair<coordinate_type, bool> move_(coordinate_id_pair_type &info,
                                           coordinate_type to);

    coordinate_type get_coord(const ParticleID &pid) const;

protected:
    void note_cuda_change(coordinate_type coord) {
        if (write_probe_) {
            if (write_probe_->count < write_probe_->before.size())
                write_probe_->before[write_probe_->count++]={coord,voxels_.at(coord).get()};
            else write_probe_->overflow=true;
        }
        // A periodic marker can be removed or moved through low-level APIs.
        // Ordinary molecular hops do not change lattice topology.
        if (voxels_.at(coord)==periodic_) ++neighbor_revision_;
#ifdef ECELL4_CUDA
        if (!cuda_tracking_ || cuda_full_) return;
        if (cuda_changes_.size() == 65536) {
            cuda_full_ = true; cuda_changes_.clear();
        } else cuda_changes_.push_back(coord);
#endif
    }
    void invalidate_cuda() {
        ++neighbor_revision_;
        ++support_revision_;
#ifdef ECELL4_CUDA
        cuda_full_ = true; cuda_changes_.clear();
#endif
    }
#ifdef ECELL4_CUDA
    std::vector<coordinate_type> cuda_changes_;
    bool cuda_tracking_ = false, cuda_full_ = true;
    std::uint64_t cuda_epoch_ = 0;
#endif
    bool is_periodic_;
    WriteProbe* write_probe_=nullptr;
    std::uint64_t neighbor_revision_=0;
    std::uint64_t support_revision_=0;
    bool track_supports_=false;

    voxel_container voxels_;

    std::shared_ptr<VoxelPool> border_;
    std::shared_ptr<VoxelPool> periodic_;
};

} // namespace ecell4

#endif
