// Native continuation state for the three solvers exposed by the web editor.
// Only primitive, validated JSON data crosses the Python boundary. No pointers,
// pickle bytecode, HDF5 input, or user-selected C++ types are deserialized.
#pragma once
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <ecell4/gillespie/GillespieSimulator.hpp>
#include <ecell4/spatiocyte/SpatiocyteSimulator.hpp>
#include <ecell4/ode/ODESimulator.hpp>
#include <cmath>
#include <set>
#include <map>

namespace ecell4 {
namespace cp = pybind11;

struct ExactCheckpointAccess {
    static void require(bool test, const char* message) {
        if (!test) throw cp::value_error(message);
    }
    static cp::object real(Real value) {
        require(!std::isnan(value), "NaN in native checkpoint");
        return std::isinf(value) ? cp::object(cp::none()) : cp::object(cp::float_(value));
    }
    static Real read_real(cp::handle value, bool infinity = false, bool nonnegative = true) {
        if (value.is_none()) {
            require(infinity, "Unexpected infinite checkpoint value");
            return std::numeric_limits<Real>::infinity();
        }
        require(!PyBool_Check(value.ptr()) && (PyFloat_Check(value.ptr()) || PyLong_Check(value.ptr())),
                "Invalid native checkpoint number");
        Real result = cp::cast<Real>(value);
        require(std::isfinite(result) && (!nonnegative || result >= 0), "Invalid native checkpoint number");
        return result;
    }
    static std::size_t integer(cp::handle value, std::size_t maximum) {
        require(PyLong_Check(value.ptr()) && !PyBool_Check(value.ptr()), "Invalid checkpoint integer");
        auto result = cp::cast<unsigned long long>(value);
        require(result <= maximum, "Checkpoint integer out of range");
        return static_cast<std::size_t>(result);
    }
    static unsigned long long uid(cp::handle value) {
        require(PyUnicode_Check(value.ptr()), "Checkpoint identifiers must be decimal strings");
        auto str = cp::cast<std::string>(value);
        require(!str.empty() && str.size() <= 20 &&
                str.find_first_not_of("0123456789") == std::string::npos, "Invalid checkpoint identifier");
        return std::stoull(str);
    }
    static cp::list names(const std::vector<Species>& species) {
        cp::list out;
        for (const auto& sp : species) out.append(sp.serial());
        return out;
    }
    static std::vector<Species> read_names(cp::handle data, const std::vector<Species>& allowed) {
        auto list = cp::cast<cp::list>(data);
        std::map<std::string, Species> lookup;
        for (const auto& sp : allowed) lookup.emplace(sp.serial(), sp);
        std::set<std::string> seen;
        std::vector<Species> result;
        for (auto item : list) {
            auto name = cp::cast<std::string>(item);
            require(lookup.count(name) && seen.insert(name).second, "Unknown or duplicate checkpoint species");
            result.push_back(lookup.at(name));
        }
        return result;
    }
    template<class S> static cp::dict base(const S& sim, const char* solver) {
        require(sim.model()->is_static(), "Exact checkpoints require a static NetworkModel");
        for (const auto& rule : sim.model()->reaction_rules())
            require(!rule.has_descriptor(), "Exact checkpoints do not support custom reaction descriptors");
        cp::dict out;
        out["format"] = "ecell4-native-exact-v1";
        out["solver"] = solver;
        out["time"] = sim.t();
        out["num_steps"] = sim.num_steps();
        return out;
    }
    template<class S> static Integer read_base(S& sim, cp::dict data, const char* solver) {
        base(sim, solver); // Also checks that the current model is supported.
        require(cp::cast<std::string>(data["format"]) == "ecell4-native-exact-v1" &&
                cp::cast<std::string>(data["solver"]) == solver, "Incompatible native checkpoint");
        require(read_real(data["time"]) == sim.t(), "Native checkpoint time differs from the restored world");
        return static_cast<Integer>(integer(data["num_steps"], std::numeric_limits<Integer>::max()));
    }
    template<class W> static void order_world(W& world, cp::handle order) {
        auto species = read_names(order, world.species_);
        decltype(world.num_molecules_) values;
        decltype(world.index_map_) indices;
        for (const auto& sp : species) {
            indices.emplace(sp, values.size());
            values.push_back(world.num_molecules_.at(world.index_map_.at(sp)));
        }
        for (const auto& sp : world.species_)
            require(indices.count(sp) || world.num_molecules_.at(world.index_map_.at(sp)) == 0,
                    "Checkpoint species list omits nonempty species");
        world.species_ = species;
        world.num_molecules_ = values;
        world.index_map_ = indices;
    }
    static int rule_index(const std::shared_ptr<Model>& model, const ReactionRule& rule) {
        const auto& rules = model->reaction_rules();
        for (std::size_t i = 0; i < rules.size(); ++i)
            if (rules[i] == rule && rules[i].k() == rule.k()) return static_cast<int>(i);
        throw cp::value_error("Checkpoint reaction is not in the static model");
    }
    static ReactionRule rule_at(const std::shared_ptr<Model>& model, cp::handle value) {
        const auto& rules = model->reaction_rules();
        require(!rules.empty(), "Checkpoint refers to a reaction in an empty model");
        return rules.at(integer(value, rules.size() - 1));
    }

    static cp::dict capture(const gillespie::GillespieSimulator& sim) {
        auto out = base(sim, "gillespie");
        out["species_order"] = names(sim.world()->list_species());
        out["dt"] = real(sim.dt_);
        out["pending_rule"] = std::isfinite(sim.dt_) ? cp::object(cp::int_(rule_index(sim.model(), sim.next_reaction_rule_))) : cp::object(cp::none());
        out["pending_reaction"] = std::isfinite(sim.dt_) ? cp::object(cp::int_(rule_index(sim.model(), sim.next_reaction_))) : cp::object(cp::none());
        return out;
    }
    static void restore(gillespie::GillespieSimulator& sim, cp::dict data) {
        auto steps = read_base(sim, data, "gillespie");
        auto space = dynamic_cast<CompartmentSpaceVectorImpl*>(sim.world()->cs_.get());
        require(space != nullptr, "Unsupported Gillespie world implementation");
        Real dt = read_real(data["dt"], true);
        ReactionRule rule, reaction;
        if (std::isfinite(dt)) {
            rule = rule_at(sim.model(), data["pending_rule"]);
            reaction = rule_at(sim.model(), data["pending_reaction"]);
        } else require(data["pending_rule"].is_none() && data["pending_reaction"].is_none(), "Invalid idle checkpoint");
        order_world(*space, data["species_order"]);
        // Rebuild integer propensity caches from the restored populations. The
        // caller restores the RNG after this initialization and all event setup.
        sim.initialize();
        sim.dt_ = dt;
        sim.next_reaction_rule_ = rule;
        sim.next_reaction_ = reaction;
        sim.num_steps_ = steps;
        sim.last_reactions_.clear();
    }

    static cp::dict capture(const ode::ODESimulator& sim) {
        auto out = base(sim, "ode");
        out["species_order"] = names(sim.world()->list_species());
        out["dt"] = real(sim.dt_);
        out["absolute_tolerance"] = sim.abs_tol_;
        out["relative_tolerance"] = sim.rel_tol_;
        out["maximum_dt"] = sim.max_dt_;
        out["integrator"] = static_cast<int>(sim.solver_type_);
        return out;
    }
    static void restore(ode::ODESimulator& sim, cp::dict data) {
        auto steps = read_base(sim, data, "ode");
        Real dt = read_real(data["dt"], true);
        Real abs = read_real(data["absolute_tolerance"]), rel = read_real(data["relative_tolerance"]);
        Real maximum = read_real(data["maximum_dt"]);
        auto integrator = integer(data["integrator"], 2);
        require(dt > 0 && abs > 0 && rel > 0, "Invalid ODE checkpoint settings");
        order_world(*sim.world(), data["species_order"]);
        sim.dt_ = dt; sim.abs_tol_ = abs; sim.rel_tol_ = rel; sim.max_dt_ = maximum;
        sim.solver_type_ = static_cast<ode::ODESolverType>(integrator);
        sim.num_steps_ = steps;
    }

    static cp::dict execution_identity(const spatiocyte::SpatiocyteSimulator& sim) {
        cp::dict out;
#ifdef ECELL4_CUDA
        out["execution_backend"] = "cuda-volume-reaction-v2";
        out["execution_threads"] = sim.world()->num_threads();
#elif defined(ECELL4_THREADS)
        out["execution_backend"] = "std-thread-volume-reaction-v3";
        out["execution_threads"] = sim.world()->num_threads();
#else
        out["execution_backend"] = "canonical-v1";
        out["execution_threads"] = 1;
#endif
#ifdef VERSION_INFO
        out["native_build"] = VERSION_INFO;
#else
        out["native_build"] = "unversioned";
#endif
        out["native_platform"] = Py_GetPlatform();
        return out;
    }
    static cp::dict capture(const spatiocyte::SpatiocyteSimulator& sim) {
        using namespace spatiocyte;
        auto out = base(sim, "spatiocyte");
        for (auto item : execution_identity(sim)) out[item.first] = item.second;
        auto& world = *sim.world();
        if (world.surface_capture_distance() > 0)
            out["surface_capture_distance"] = world.surface_capture_distance();
        out["particle_id_lot"] = std::to_string(world.sidgen_.next_.lot());
        out["particle_id_serial"] = std::to_string(world.sidgen_.next_.serial());
        cp::list spaces;
        for (const auto& space : world.spaces_) {
            cp::list pools;
            auto species = space->list_species();
            std::sort(species.begin(), species.end(), [](const Species& a, const Species& b) { return a.serial() < b.serial(); });
            for (const auto& sp : species) {
                if (!space->has_molecule_pool(sp)) continue;
                cp::dict pool; cp::list particles;
                pool["species"] = sp.serial();
                pool["location"] = world.get_molecule_info(sp).loc;
                for (const auto& item : *space->find_molecule_pool(sp)) {
                    cp::list row;
                    row.append(item.coordinate); row.append(std::to_string(item.pid.lot())); row.append(std::to_string(item.pid.serial()));
                    particles.append(row);
                }
                pool["particles"] = particles; pools.append(pool);
            }
            spaces.append(pools);
        }
        out["spaces"] = spaces;
        out["species_order"] = names(sim.species_list_);
        out["dt"] = real(sim.dt_);
        out["scheduler_time"] = sim.scheduler_.time_;
        const auto& queue = sim.scheduler_.eventPriorityQueue_;
        cp::list events;
        for (const auto& item : queue.items_) {
            cp::dict event;
            auto* pointer = item.second.get();
            event["id"] = std::to_string(item.first);
            event["time"] = real(pointer->time());
            if (auto* step = dynamic_cast<StepEvent<3>*>(pointer)) {
                event["type"] = "diffusion3"; event["species"] = step->species().serial();
                event["alpha"] = step->alpha(); event["dt"] = real(step->dt());
            } else if (auto* step = dynamic_cast<StepEvent<2>*>(pointer)) {
                event["type"] = "diffusion2"; event["species"] = step->species().serial();
                event["alpha"] = step->alpha(); event["dt"] = real(step->dt());
            } else if (auto* reaction = dynamic_cast<FirstOrderReactionEvent*>(pointer)) {
                event["type"] = "first"; event["rule"] = rule_index(sim.model(), reaction->rule_);
            } else if (auto* reaction = dynamic_cast<ZerothOrderReactionEvent*>(pointer)) {
                event["type"] = "zeroth"; event["rule"] = rule_index(sim.model(), reaction->rule_);
            } else throw cp::value_error("Unsupported native checkpoint event type");
            events.append(event);
        }
        out["events"] = events;
        out["heap"] = cp::cast(queue.heap_);
        out["next_event_id"] = std::to_string(queue.idgen_.next_);
        cp::dict alphas;
        for (const auto& value : sim.alpha_map_) alphas[cp::str(value.first.serial())] = value.second;
        out["alphas"] = alphas;
        return out;
    }

    static void restore(spatiocyte::SpatiocyteSimulator& sim, cp::dict data,
                        const std::vector<std::string>& frame_species = {}) {
        using namespace spatiocyte;
        auto steps = read_base(sim, data, "spatiocyte");
        const auto identity = execution_identity(sim);
        for (const char* key : {"execution_backend", "native_build", "native_platform"}) {
            require(data.contains(key) && cp::cast<std::string>(data[key]) == cp::cast<std::string>(identity[key]),
                    "Checkpoint belongs to another native backend, build or platform");
        }
        require(data.contains("execution_threads") && integer(data["execution_threads"], 256) >= 1,
                "Invalid checkpoint thread count");
        auto& world = *sim.world();
        const auto capture_distance = data.contains("surface_capture_distance")
            ? cp::cast<double>(data["surface_capture_distance"]) : 0.;
        require(capture_distance == world.surface_capture_distance(),
                "Checkpoint surface capture distance changed");
        auto spaces = cp::cast<cp::list>(data["spaces"]);
        auto known = world.list_species();
        for (const auto& sp : sim.model()->list_species())
            if (std::find(known.begin(), known.end(), sp) == known.end()) known.push_back(sp);
        require(spaces.size() == world.spaces_.size(), "Checkpoint space count changed");
        auto serial = uid(data["particle_id_serial"]), lot = uid(data["particle_id_lot"]);
        require(lot <= std::numeric_limits<int>::max(), "Particle lot out of range");
        using PoolData = std::pair<Species, MoleculePool::container_type>;
        std::vector<std::vector<PoolData>> parsed;
        std::set<std::pair<int, unsigned long long>> particle_ids;
        for (std::size_t i = 0; i < spaces.size(); ++i) {
            auto& space = *world.spaces_.at(i);
            auto pools = cp::cast<cp::list>(spaces[i]);
            std::vector<PoolData> values;
            std::set<std::string> species_seen;
            std::set<Integer> coords;
            for (auto item : pools) {
                auto pool = cp::cast<cp::dict>(item);
                Species sp(cp::cast<std::string>(pool["species"]));
                require(species_seen.insert(sp.serial()).second && std::find(known.begin(), known.end(), sp) != known.end(), "Invalid checkpoint molecular pool");
                auto info = world.get_molecule_info(sp);
                require(info.loc == cp::cast<std::string>(pool["location"]), "Checkpoint molecular location changed");
                MoleculePool::container_type particles;
                for (auto row_value : cp::cast<cp::list>(pool["particles"])) {
                    auto row = cp::cast<cp::list>(row_value);
                    require(row.size() == 3, "Invalid checkpoint particle");
                    auto coord = static_cast<Integer>(integer(row[0], space.size() - 1));
                    auto pl = uid(row[1]), ps = uid(row[2]);
                    require(pl <= std::numeric_limits<int>::max() && pl == lot && ps <= serial && ps > 0,
                            "Checkpoint particle identifier out of range");
                    require(coords.insert(coord).second && particle_ids.emplace(static_cast<int>(pl), ps).second,
                            "Duplicate checkpoint particle or occupied voxel");
                    require(space.is_inside(coord), "Checkpoint particle outside lattice");
                    particles.emplace_back(ParticleID(std::make_pair(static_cast<int>(pl), ps)), coord);
                }
                // The normal frame validator already restored the same physical
                // state. Check it before altering any native storage.
                std::set<Integer> expected;
                if (space.has_molecule_pool(sp))
                    for (const auto& p : *space.find_molecule_pool(sp)) expected.insert(p.coordinate);
                std::set<Integer> received;
                for (const auto& p : particles) received.insert(p.coordinate);
                // Generated reaction intermediates are absent from public result
                // frames. Their complete coordinates live in this native state.
                if (frame_species.empty() || std::find(frame_species.begin(), frame_species.end(), sp.serial()) != frame_species.end())
                    require(expected == received, "Native coordinates differ from the checkpoint frame");
                values.emplace_back(sp, particles);
            }
            for (const auto& existing : space.molecule_pools_)
                require(species_seen.count(existing.first.serial()) || existing.second->size() == 0,
                        "Checkpoint omits a nonempty molecular pool");
            parsed.push_back(values);
        }
        auto species = read_names(data["species_order"], known);
        auto events = cp::cast<cp::list>(data["events"]);
        auto heap = cp::cast<std::vector<std::size_t>>(data["heap"]);
        require(heap.size() == events.size(), "Invalid native event heap size");
        auto next_id = uid(data["next_event_id"]);
        std::set<unsigned long long> ids;
        std::set<std::size_t> heap_indices;
        std::vector<Real> times;
        for (auto item : events) {
            auto event = cp::cast<cp::dict>(item);
            auto id = uid(event["id"]);
            require(id > 0 && id <= next_id && ids.insert(id).second, "Invalid native event identifier");
            auto time = read_real(event["time"], true);
            require(time >= sim.t(), "Pending event precedes the checkpoint");
            times.push_back(time);
        }
        for (std::size_t i = 0; i < heap.size(); ++i) {
            require(heap[i] < heap.size() && heap_indices.insert(heap[i]).second, "Invalid event heap permutation");
            if (i) require(times[heap[(i - 1) / 2]] <= times[heap[i]], "Invalid event heap order");
        }
        Real scheduler_time = read_real(data["scheduler_time"]);
        require(scheduler_time <= sim.t(), "Invalid scheduler time");
        Real dt = read_real(data["dt"], true);
        auto alphas = cp::cast<cp::dict>(data["alphas"]);
        decltype(sim.alpha_map_) alpha_map;
        for (auto entry : alphas) {
            Species sp(cp::cast<std::string>(entry.first));
            require(std::find(known.begin(), known.end(), sp) != known.end(), "Unknown alpha-map species");
            alpha_map.emplace(sp, read_real(entry.second));
        }
        // Recreate exactly the saved pools (including empty ones), their particle
        // identifiers, and their iteration order. Static structures stay bound.
        for (std::size_t i = 0; i < parsed.size(); ++i) {
            auto& space = *world.spaces_.at(i);
            std::vector<Integer> remove;
            for (const auto& pool : space.molecule_pools_)
                for (const auto& p : *pool.second) remove.push_back(p.coordinate);
            for (auto coord : remove) space.remove_voxel(coord);
            space.molecule_pools_.clear();
            for (const auto& pool : parsed[i]) {
                space.make_molecular_type(pool.first, world.get_molecule_info(pool.first).loc);
                for (const auto& p : pool.second)
                    require(space.add_voxel(pool.first, p.pid, p.coordinate), "Cannot restore checkpoint voxel");
            }
        }
        world.sidgen_.next_ = ParticleID(std::make_pair(static_cast<int>(lot), serial));
        sim.scheduler_.clear();
        auto& queue = sim.scheduler_.eventPriorityQueue_;
        for (auto item : events) {
            auto data_event = cp::cast<cp::dict>(item);
            auto type = cp::cast<std::string>(data_event["type"]);
            std::shared_ptr<SpatiocyteEvent> event;
            if (type == "diffusion3" || type == "diffusion2") {
                Species sp(cp::cast<std::string>(data_event["species"]));
                require(world.has_molecule_pool(sp), "Diffusion event has no molecular pool");
                Real alpha = read_real(data_event["alpha"]);
                require(alpha <= 1, "Invalid diffusion alpha");
                event = sim.create_step_event(sp, sim.t(), alpha);
                require((type == "diffusion3") == (dynamic_cast<StepEvent<3>*>(event.get()) != nullptr),
                        "Diffusion dimension changed");
                event->dt_ = read_real(data_event["dt"], true);
                require(event->dt_ > 0, "Invalid diffusion interval");
            } else if (type == "first" || type == "zeroth") {
                auto rule = rule_at(sim.model(), data_event["rule"]);
                require(rule.reactants().size() == (type == "first" ? 1 : 0), "Invalid reaction event order");
                event = type == "first" ? sim.create_first_order_reaction_event(rule, sim.t())
                                        : sim.create_zeroth_order_reaction_event(rule, sim.t());
            } else throw cp::value_error("Unknown native checkpoint event");
            event->time_ = read_real(data_event["time"], true);
            auto id = uid(data_event["id"]);
            queue.index_map_[id] = queue.items_.size();
            queue.items_.emplace_back(id, event);
        }
        queue.heap_ = heap;
        queue.position_vector_.resize(heap.size());
        for (std::size_t i = 0; i < heap.size(); ++i) queue.position_vector_[heap[i]] = i;
        queue.idgen_.next_ = next_id;
        sim.scheduler_.time_ = scheduler_time;
        sim.species_list_ = species;
        sim.alpha_map_ = alpha_map;
        sim.dt_ = dt;
        sim.num_steps_ = steps;
        sim.last_event_.reset(); sim.last_reactions_.clear();
    }
};

// Stops only after an existing native step. Unlike a scheduled observation,
// this does not add integration boundaries or redraw the pending reaction.
class CheckpointDeadlineObserver : public Observer {
    Real deadline_, segment_end_;
    bool wall_;
    std::chrono::steady_clock::time_point started_;
public:
    CheckpointDeadlineObserver(Real deadline, Real segment_end, bool wall)
        : Observer(true), deadline_(deadline), segment_end_(segment_end), wall_(wall), started_(std::chrono::steady_clock::now()) {
        ExactCheckpointAccess::require(std::isfinite(deadline) && deadline >= 0 &&
                                       std::isfinite(segment_end) && segment_end >= 0, "Invalid checkpoint deadline");
    }
    bool fire(const Simulator*, const std::shared_ptr<WorldInterface>& world) override {
        // Let run() complete its normal terminal step(upto), even when a count
        // observation already reached upto. Spatiocyte finalizes there again.
        if (world->t() >= segment_end_) return true;
        if (wall_) return std::chrono::duration<double>(std::chrono::steady_clock::now() - started_).count() < deadline_;
        return world->t() < deadline_;
    }
};

inline void define_exact_checkpoint(cp::module& m) {
    m.attr("__lsym_checkpoint__") = "ecell4-native-exact-v1";
    m.def("capture_checkpoint", [](const gillespie::GillespieSimulator& s) { return ExactCheckpointAccess::capture(s); });
    m.def("capture_checkpoint", [](const spatiocyte::SpatiocyteSimulator& s) { return ExactCheckpointAccess::capture(s); });
    m.def("capture_checkpoint", [](const ode::ODESimulator& s) { return ExactCheckpointAccess::capture(s); });
    m.def("restore_checkpoint", [](gillespie::GillespieSimulator& s, cp::dict d) { ExactCheckpointAccess::restore(s, d); });
    m.def("restore_checkpoint", [](spatiocyte::SpatiocyteSimulator& s, cp::dict d, const std::vector<std::string>& names) {
        ExactCheckpointAccess::restore(s, d, names);
    }, cp::arg("simulator"), cp::arg("state"), cp::arg("frame_species") = std::vector<std::string>{});
    m.def("restore_checkpoint", [](ode::ODESimulator& s, cp::dict d) { ExactCheckpointAccess::restore(s, d); });
    cp::class_<CheckpointDeadlineObserver, Observer, std::shared_ptr<CheckpointDeadlineObserver>>(m, "CheckpointDeadlineObserver")
        .def(cp::init<Real, Real, bool>());
}
} // namespace ecell4
