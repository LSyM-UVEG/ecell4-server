#ifndef ECELL4_SPATIOCYTE_OFFLATTICE_HPP
#define ECELL4_SPATIOCYTE_OFFLATTICE_HPP

#include <limits>
#include <ecell4/core/OffLatticeSpace.hpp>
#include <ecell4/core/SpatialNeighborIndex.hpp>

namespace ecell4
{

namespace spatiocyte {

class OffLattice {
public:
    using positions_type = OffLatticeSpace::position_container;
    using adjoining_pairs_type = OffLatticeSpace::coordinate_pair_list_type;

    OffLattice(const Real voxel_radius, const positions_type positions, const adjoining_pairs_type adjoining_pairs)
        : voxel_radius_(voxel_radius), positions_(positions), adjoining_pairs_(adjoining_pairs) {}

    OffLattice(const Real voxel_radius, const positions_type positions)
        : voxel_radius_(voxel_radius), positions_(positions)
    {
        constexpr Real epsilon = std::numeric_limits<Real>::epsilon();

        adjoining_pairs_ = radius_neighbor_pairs(positions_, voxel_radius_ + epsilon);
    }

    inline const Real& voxel_radius() const
    {
        return voxel_radius_;
    }

    inline const positions_type& positions() const
    {
        return positions_;
    }

    inline const adjoining_pairs_type& adjoining_pairs() const
    {
        return adjoining_pairs_;
    }

    std::unique_ptr<OffLatticeSpace> generate_space(const Species& species) const
    {
        return std::unique_ptr<OffLatticeSpace>(
                new OffLatticeSpace(voxel_radius_, species, positions_, adjoining_pairs_));
    }

protected:

    Real voxel_radius_;
    positions_type positions_;
    adjoining_pairs_type adjoining_pairs_;
};

} // spatiocyte

} // ecell4

#endif /* ECELL4_SPATIOCYTE_OFFLATTICE_HPP */
