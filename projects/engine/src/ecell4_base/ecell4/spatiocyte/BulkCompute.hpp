#ifndef ECELL4_BULK_COMPUTE_HPP
#define ECELL4_BULK_COMPUTE_HPP
#include <array>
#include <cstdint>
#include <vector>
#include <cstdlib>
#include <string>
#include <stdexcept>
#include <ecell4/core/LatticeSpaceVectorImpl.hpp>

namespace ecell4 { namespace spatiocyte {
enum class BulkMode { Auto, Off, Force };
inline BulkMode bulk_mode_from_environment() {
    const char* text=std::getenv("ECELL_SPATIOCYTE_BULK");
    const std::string mode=text?text:"auto";
    if(mode=="auto") return BulkMode::Auto;
    if(mode=="off") return BulkMode::Off;
    if(mode=="force") return BulkMode::Force;
    throw std::invalid_argument("ECELL_SPATIOCYTE_BULK must be auto, off or force");
}
using VolumeRow = std::array<Integer, 12>;
inline VolumeRow collect_volume_neighbors(const LatticeSpaceVectorImpl& space, Integer source) {
    VolumeRow row;
    if (space.num_neighbors(source) != 12) { row.fill(-1); return row; }
    for (Integer d=0; d<12; ++d) row[d]=space.get_neighbor(source,d);
    return row;
}
// CSR channels: each row is an ordered reactant pair, never a reduction of
// independent reactions. Preserve both multiplies and left-to-right addition.
inline void reaction_threshold_row(const std::vector<std::int64_t>& offsets,
        const std::vector<double>& rates, const std::vector<double>& factors,
        double alpha, std::size_t row, std::vector<double>& output) {
    double accumulated=0.;
    for (auto k=offsets[row]; k<offsets[row+1]; ++k) {
        const double probability=(rates[k]*factors[row])*alpha;
        accumulated+=probability;
        output[k]=accumulated;
    }
}
}}
#endif
