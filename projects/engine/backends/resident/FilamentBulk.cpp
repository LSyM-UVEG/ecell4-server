// Companion to the maintained ecell4_base bindings. Both modules must use
// matching pybind11 internals, C++ runtime, core headers and WITH_HDF5.
#include <pybind11/pybind11.h>
#include <ecell4/spatiocyte/Voxel.hpp>
#include <cmath>
#include <cstdint>
#include <vector>

namespace py = pybind11;

namespace {
using Coord = ecell4::VoxelSpaceBase::coordinate_type;

std::size_t insert(const ecell4::spatiocyte::Voxel& anchor,
                   const ecell4::Species& volume, const ecell4::Species& surface,
                   const py::buffer& points, const py::buffer& flags, double radius)
{
    // Keep the GIL. This world belongs to the current initializer. Resolve
    // the space through the registered Voxel type, never a Python address.
    auto space = anchor.space.lock();
    const auto p = points.request();
    const auto f = flags.request();
    if (!space || !std::isfinite(radius) || radius <= 0 ||
        radius != space->voxel_radius() || p.ndim != 2 || f.ndim != 1 ||
        p.shape[1] != 3 || p.shape[0] != f.shape[0] || f.size > 8*1024*1024 ||
        p.format != "d" || p.itemsize != 8 || p.strides[0] != 24 || p.strides[1] != 8 ||
        f.format != "B" || f.itemsize != 1 || f.strides[0] != 1 ||
        reinterpret_cast<std::uintptr_t>(p.ptr) % alignof(double))
        throw py::value_error("Invalid filament space, radius or array layout");

    const auto size = space->size();
    if (size <= 0 || size > 100000000 || anchor.coordinate < 0 ||
        anchor.coordinate >= size || !space->is_inside(anchor.coordinate))
        throw py::value_error("Invalid filament anchor");
    const auto parent = space->get_voxel_pool_at(anchor.coordinate);
    const auto edges = space->edge_lengths();
    const auto* xyz = static_cast<const double*>(p.ptr);
    const auto* kinds = static_cast<const std::uint8_t*>(f.ptr);
    std::vector<Coord> coords;
    std::vector<bool> used(static_cast<std::size_t>(size));
    coords.reserve(f.size);
    std::size_t membrane = 0;
    for (py::ssize_t i = 0; i < f.size; ++i) {
        if (kinds[i] != 1 && kinds[i] != 2)
            throw py::value_error("Unresolved filament boundary");
        membrane += kinds[i] == 2;
        const ecell4::Real3 pos(xyz[3*i], xyz[3*i+1], xyz[3*i+2]);
        for (int d = 0; d < 3; ++d)
            if (!std::isfinite(pos[d]) || pos[d] < 0 || pos[d] > edges[d] + 2*radius)
                throw py::value_error("Filament position outside the lattice");
        const Coord c = space->position2coordinate(pos);
        if (c < 0 || c >= size || !space->is_inside(c) || used[c] ||
            space->get_voxel_pool_at(c) != parent)
            throw py::value_error("filament overlaps another region or lies outside its parent");
        const auto actual = space->coordinate2position(c);
        for (int d = 0; d < 3; ++d)
            if (!(std::abs(actual[d] - pos[d]) <= radius * 1e-6))
                throw std::runtime_error("The engine HCP lattice does not match the filament sampler");
        used[c] = true;
        coords.push_back(c);
    }
    if (!membrane || membrane == coords.size())
        throw py::value_error("voxel size leaves no cytoplasm or membrane");

    // Both structure types were registered by add_to_world. Match
    // SpatiocyteWorld::new_voxel_structure, including the empty particle ID,
    // removal from the parent pool and the backend's occupancy notifications.
    const ecell4::ParticleID id{};
    for (const auto c : coords)
        if (!space->add_voxel(volume, id, c))
            throw py::value_error("filament overlaps another region or lies outside its parent");
    for (std::size_t i = 0; i < coords.size(); ++i)
        if (kinds[i] == 2 && !space->add_voxel(surface, id, coords[i]))
            throw std::runtime_error("could not construct the membrane");
    return membrane;
}
}

PYBIND11_MODULE(_lsym_filament, m)
{
    m.def("insert", &insert, py::arg("anchor"), py::arg("volume"), py::arg("surface"),
          py::arg("points").noconvert(), py::arg("flags").noconvert(), py::arg("radius"));
}
