#ifndef LSYM_SURFACE_NEIGHBORS_HPP
#define LSYM_SURFACE_NEIGHBORS_HPP
#include "ThreadPool.hpp"
#include <cstdlib>
#include <limits>
#include <memory>
#include <ecell4/spatiocyte/SurfaceStencil.hpp>
#include <ecell4/spatiocyte/BulkCompute.hpp>

namespace lsym {
class ThreadRuntime {
public:
    ThreadRuntime() {
        if (const char* value = std::getenv("ECELL_SPATIOCYTE_THREADS")) {
            char* end = nullptr;
            const long n = std::strtol(value, &end, 10);
            if (!*value || *end || n < 1 || n > 256)
                throw std::invalid_argument("ECELL_SPATIOCYTE_THREADS must be in [1, 256]");
            count_ = static_cast<unsigned>(n);
        }
    }
    void set_count(unsigned n) {
        if (n < 1 || n > 256) throw std::invalid_argument("threads must be in [1, 256]");
        if (n != count_) { pool_.reset(); count_ = n; }
    }
    unsigned count() const { return count_; }
    ThreadPool& pool() {
        if (!pool_) pool_.reset(new ThreadPool(count_));
        return *pool_;
    }
private:
    unsigned count_ = 1;
    std::unique_ptr<ThreadPool> pool_;
};

// Quiescent read phase: no world, pool, RNG or model mutation. Raw pool
// pointers remain owned by space for the complete call. Every result occupies
// a distinct vector element. Preserve upstream neighbor enumeration order.
inline void prepare_surface_neighbors(
        ThreadPool& pool, const ecell4::LatticeSpaceVectorImpl& space,
        const ecell4::MoleculePool::container_type& molecules,
        const ecell4::spatiocyte::SurfaceDimensions& dimensions,
        std::vector<ecell4::spatiocyte::SurfaceMask>& result) {
    pool.parallel_for(molecules.size(), 256, [&](std::size_t begin, std::size_t end) {
        for (auto i = begin; i < end; ++i)
            result[i] = ecell4::spatiocyte::collect_surface_mask(space, molecules[i].coordinate, dimensions);
    });
}

// The canonical visitor enumerates every row. Each worker writes only its
// own relative offsets and tail. Flatten in site order, not completion order.
template<class Visitor>
void prepare_surface_contacts(ThreadPool& pool, std::size_t sites, Visitor visit,
                              std::vector<std::int32_t>& table) {
    using Index = std::int32_t;
    constexpr std::size_t chunk = 4096;
    constexpr std::size_t limit = std::numeric_limits<Index>::max();
    const auto blocks = (sites + chunk - 1) / chunk;
    std::vector<std::vector<Index>> tails(blocks);
    pool.parallel_for(blocks, 1, [&](std::size_t begin, std::size_t end) {
        std::vector<Index> row;
        for (auto block = begin; block < end; ++block) {
            auto& tail = tails[block];
            const auto stop = std::min(sites, (block + 1) * chunk);
            for (auto i = block * chunk; i < stop; ++i) {
                table[i] = static_cast<Index>(tail.size());
                visit(i, row);
                if (row.empty()) continue;
                if (row.size() - 1 > limit - tail.size())
                    throw std::length_error("Surface capture block exceeds index range");
                tail.insert(tail.end(), row.begin() + 1, row.end());
            }
        }
    });
    std::size_t size = sites + 1;
    for (const auto& tail : tails) {
        if (tail.size() > limit - size)
            throw std::length_error("Surface capture table exceeds index range");
        size += tail.size();
    }
    table.reserve(size);
    for (std::size_t block = 0; block < blocks; ++block) {
        const auto stop = std::min(sites, (block + 1) * chunk);
        for (auto i = block * chunk; i < stop; ++i)
            table[i] += static_cast<Index>(table.size());
        table.insert(table.end(), tails[block].begin(), tails[block].end());
    }
}

inline void prepare_volume_neighbors(ThreadPool& pool,
        const ecell4::LatticeSpaceVectorImpl& space,
        const ecell4::MoleculePool::container_type& molecules,
        std::vector<ecell4::spatiocyte::VolumeRow>& result) {
    result.resize(molecules.size());
    pool.parallel_for(molecules.size(),128,[&](std::size_t begin,std::size_t end) {
        for(auto i=begin;i<end;++i)
            result[i]=ecell4::spatiocyte::collect_volume_neighbors(space,molecules[i].coordinate);
    });
}
inline void prepare_reaction_thresholds(ThreadPool& pool,
        const std::vector<std::int64_t>& offsets,const std::vector<double>& rates,
        const std::vector<double>& factors,double alpha,std::vector<double>& output) {
    output.resize(rates.size());
    pool.parallel_for(factors.size(),1,[&](std::size_t begin,std::size_t end) {
        for(auto i=begin;i<end;++i)
            ecell4::spatiocyte::reaction_threshold_row(offsets,rates,factors,alpha,i,output);
    });
}
}
#endif
