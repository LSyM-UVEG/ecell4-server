#include "SpatiocyteWorld.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <unordered_set>

namespace ecell4 { namespace spatiocyte {
namespace {
using Index = std::int32_t;

// Squared HCP displacement in units of r^2/3. Evaluate the parity offsets
// before wrapping, so even the outer shell has the same membership everywhere.
double separation(const LatticeSpaceVectorImpl& lattice,
                  const Integer3& a, const Integer3& b) {
    double x = std::abs(a.col - b.col);
    double y = std::abs(3 * (a.layer - b.layer) + (a.col & 1) - (b.col & 1));
    double z = std::abs(2 * (a.row - b.row) + ((a.layer + a.col) & 1)
                         - ((b.layer + b.col) & 1));
    if (lattice.is_periodic()) {
        x = std::min(x, lattice.col_size() - x);
        y = std::min(y, 3 * lattice.layer_size() - y);
        z = std::min(z, 2 * lattice.row_size() - z);
    }
    return 8 * x * x + y * y + 3 * z * z;
}

const VoxelPool* support(const VoxelPool* pool) {
    return pool->is_structure() ? pool : pool->location().get();
}

// A chord shorter than the cutoff can cross an empty gap. Also require a
// local path on this support. Allow one last edge from the closed ball:
// in an AB stack some sites at sqrt(11/3) spacings need THREE hops.
// Every intermediate site lies within the cutoff from both endpoints.
// The resulting contact graph is symmetric and excludes the source itself.
void collect_row(const LatticeSpaceVectorImpl& lattice, Index source,
                 const VoxelPool* membrane, double maximum, double hops,
                 std::vector<Index>& row) {
    const auto origin = lattice.coordinate2global(source);
    row.clear();
    row.push_back(source);
    std::size_t next = 0;
    for (std::size_t depth = 0; depth < hops && next < row.size(); ++depth) {
        const auto end = row.size();
        while (next < end) {
            const auto site = row[next++];
            for (int d = 0; d < 12; ++d) {
                const auto t = static_cast<Index>(lattice.get_neighbor(site, d));
                if (!lattice.is_inside(t) ||
                    support(lattice.read_only_voxel_pool(t)) != membrane ||
                    std::find(row.begin(), row.end(), t) != row.end()) continue;
                if (separation(lattice, origin, lattice.coordinate2global(t)) <= maximum)
                    row.push_back(t);
            }
        }
    }
}
} // namespace

void SpatiocyteWorld::set_surface_capture_distance(Real distance) {
    if (!std::isfinite(distance) || distance < 0 ||
            (distance > 0 && distance < 2 * voxel_radius()))
        throw std::invalid_argument("Surface capture distance must be zero or at least one voxel diameter");
    if (distance > 0 && (spaces_.size() != 1 || typeid(*get_root()) != typeid(LatticeSpaceVectorImpl)))
        throw std::invalid_argument("Surface capture requires one vector HCP lattice");
    if (distance != surface_capture_distance_) {
        surface_capture_distance_ = distance;
        surface_contacts_.clear();
    }
}

bool SpatiocyteWorld::uses_surface_contacts(const Species& walker, const Model& model) {
    if (!extended_surface_capture()) return false;
    const auto loc = get_molecule_info(walker).loc;
    for (const auto& rule : model.reaction_rules()) {
        const auto& pair = rule.reactants();
        if (pair.size() != 2 || (pair[0] != walker && pair[1] != walker)) continue;
        const auto& partner = pair[pair[0] == walker ? 1 : 0];
        const auto info = get_molecule_info(partner);
        if (info.dimension != Shape::TWO || info.loc != loc) continue;
        if (loc.empty() || !get_root()->find_voxel_pool(Species(loc))->is_structure())
            throw std::invalid_argument("Surface capture requires a fixed membrane support");
        return true;
    }
    return false;
}

const std::vector<Index>& SpatiocyteWorld::surface_contacts() {
    if (!extended_surface_capture()) return surface_contacts_;
    const auto lattice = std::dynamic_pointer_cast<LatticeSpaceVectorImpl>(get_root());
    if (!lattice || spaces_.size() != 1)
        throw std::invalid_argument("Surface capture requires one vector HCP lattice");
    if (!surface_contacts_.empty() && capture_revision_ == lattice->support_revision()
            && capture_neighbors_ == lattice->neighbor_revision()) return surface_contacts_;

    // Absolute CSR offsets occupy [0, sites]. Empty and occupied sites of
    // the same membrane are equally eligible. No particle IDs are cached.
    const std::size_t sites = lattice->size();
    constexpr auto limit = std::numeric_limits<Index>::max();
    if (sites >= limit) throw std::length_error("Surface capture lattice exceeds index range");
    std::unordered_set<const VoxelPool*> membranes;
    for (const auto& sp : lattice->list_species()) {
        const auto pool = lattice->find_voxel_pool(sp);
        if (pool->is_structure() && get_dimension(sp) == Shape::TWO)
            membranes.insert(pool.get());
    }
    const double ratio = surface_capture_distance_ / lattice->voxel_radius();
    const double maximum = 3 * ratio * ratio * (1 + 8 * std::numeric_limits<double>::epsilon());
    const double hops = std::floor(ratio / 2) + 1;
    std::vector<Index> table(sites + 1);
    auto visit = [&](std::size_t site, std::vector<Index>& row) {
        row.clear();
        if (!lattice->is_inside(site)) return;
        const auto* membrane = support(lattice->read_only_voxel_pool(site));
        if (membranes.count(membrane))
            collect_row(*lattice, static_cast<Index>(site), membrane, maximum, hops, row);
    };
#ifdef ECELL4_THREADS
    if (num_threads() > 1 && sites > 4096) {
        lsym::prepare_surface_contacts(thread_runtime.pool(), sites, visit, table);
    } else
#endif
    {
        std::vector<Index> row;
        for (std::size_t site = 0; site < sites; ++site) {
            table[site] = static_cast<Index>(table.size());
            visit(site, row);
            if (row.empty()) continue;
            if (row.size() - 1 > limit - table.size())
                throw std::length_error("Surface capture table exceeds index range");
            table.insert(table.end(), row.begin() + 1, row.end());
        }
    }
    table[sites] = static_cast<Index>(table.size());
    surface_contacts_.swap(table);
    lattice->track_supports();
    capture_revision_ = lattice->support_revision();
    capture_neighbors_ = lattice->neighbor_revision();
    return surface_contacts_;
}
}} // namespace ecell4::spatiocyte
