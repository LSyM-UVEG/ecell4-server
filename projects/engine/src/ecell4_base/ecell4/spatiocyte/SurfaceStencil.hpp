#ifndef ECELL4_SURFACE_STENCIL_HPP
#define ECELL4_SURFACE_STENCIL_HPP
#include <cstdint>
#include <unordered_map>
#include <ecell4/core/LatticeSpaceVectorImpl.hpp>

namespace ecell4 { namespace spatiocyte {
// Compact geometry query result: twelve direction bits, independent of RNG
// and occupancy updates. Contiguous 16-bit masks replace 104-byte rows.
using SurfaceMask = std::uint16_t;
constexpr SurfaceMask invalid_surface_mask = SurfaceMask(1) << 15;
using SurfaceDimensions = std::unordered_map<const VoxelPool*, bool>;

inline unsigned surface_neighbor_count(SurfaceMask mask) {
    unsigned n = 0;
    for (; mask; mask &= SurfaceMask(mask - 1)) ++n;
    return n;
}

inline SurfaceMask collect_surface_mask(const LatticeSpaceVectorImpl& space,
                                       Integer source, const SurfaceDimensions& dimensions) {
    if (space.num_neighbors(source) != 12) return invalid_surface_mask;
    SurfaceMask mask = 0;
    for (Integer direction = 0; direction < 12; ++direction) {
        const auto neighbor = space.get_neighbor(source, direction);
        const auto found = dimensions.find(space.read_only_voxel_pool(neighbor));
        if (found == dimensions.end()) return invalid_surface_mask;
        if (found->second) mask |= SurfaceMask(1) << direction;
    }
    return mask;
}
}}
#endif
