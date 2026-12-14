#ifndef ECELL4_SPATIAL_NEIGHBOR_INDEX_HPP
#define ECELL4_SPATIAL_NEIGHBOR_INDEX_HPP
#include "Real3.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <unordered_map>
#include <vector>

namespace ecell4 {
using SpatialCell = std::array<Integer, 3>;
struct SpatialCellHash {
    std::size_t operator()(const SpatialCell& cell) const {
        std::size_t seed = 0;
        for (auto v : cell) seed ^= std::hash<Integer>()(v) + std::size_t(0x9e3779b9) + (seed << 6) + (seed >> 2);
        return seed;
    }
};

// Broad phase: a uniform spatial grid. Narrow phase: the original distance
// predicate. Keep original (i,j) order so adjoining lists and RNG choices do
// not change. Integer IDs and contiguous candidate lists can be reused by a
// parallel builder without changing the externally visible order.
inline std::vector<std::pair<Integer, Integer>> radius_neighbor_pairs(
        const std::vector<Real3>& positions, Real cutoff) {
    std::vector<std::pair<Integer, Integer>> pairs;
    const auto brute_force = [&] {
        for (std::size_t i = 0; i < positions.size(); ++i)
            for (std::size_t j = i + 1; j < positions.size(); ++j)
                if (length(positions[j] - positions[i]) <= cutoff) pairs.emplace_back(i, j);
    };
    // Two cutoff widths per cell leave margin against floating division
    // rounding; extreme coordinate/radius ratios use the original predicate.
    const Real width = 2 * cutoff;
    if (positions.size() < 64 || !(width > 0) || !std::isfinite(width)) {
        brute_force(); return pairs;
    }
    std::vector<SpatialCell> cells(positions.size());
    for (std::size_t i = 0; i < positions.size(); ++i) {
        for (unsigned axis = 0; axis < 3; ++axis) {
            const Real scaled = positions[i][axis] / width;
            if (!std::isfinite(scaled) || std::abs(scaled) > Real(Integer(1) << 40)) {
                brute_force(); return pairs;
            }
            cells[i][axis] = static_cast<Integer>(std::floor(scaled));
        }
    }
    std::unordered_map<SpatialCell, std::vector<Integer>, SpatialCellHash> grid;
    grid.reserve(positions.size());
    for (std::size_t i = 0; i < cells.size(); ++i) grid[cells[i]].push_back(i);
    std::vector<Integer> candidates;
    for (std::size_t i = 0; i < positions.size(); ++i) {
        candidates.clear();
        const auto& cell = cells[i];
        for (Integer x = -1; x <= 1; ++x)
            for (Integer y = -1; y <= 1; ++y)
                for (Integer z = -1; z <= 1; ++z) {
                    const auto found = grid.find(SpatialCell{{cell[0]+x,cell[1]+y,cell[2]+z}});
                    if (found != grid.end())
                        for (auto j : found->second)
                            if (j > static_cast<Integer>(i)) candidates.push_back(j);
                }
        std::sort(candidates.begin(), candidates.end());
        for (auto j : candidates)
            if (length(positions[j] - positions[i]) <= cutoff) pairs.emplace_back(i, j);
    }
    return pairs;
}
}
#endif
