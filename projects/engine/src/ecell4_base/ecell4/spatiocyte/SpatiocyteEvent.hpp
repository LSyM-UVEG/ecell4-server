#ifndef ECELL4_SPATIOCYTE_EVENT_HPP
#define ECELL4_SPATIOCYTE_EVENT_HPP

#include "SpatiocyteReactions.hpp"
#include "SpatiocyteWorld.hpp"
#include "utils.hpp"
#include <ecell4/core/EventScheduler.hpp>
#include <ecell4/core/Model.hpp>
#include <ecell4/core/NetworkModel.hpp>
#include <ecell4/core/ReactionRule.hpp>
#include <unordered_set>

namespace ecell4
{
struct ExactCheckpointAccess;

namespace spatiocyte
{

struct SpatiocyteEvent : public Event
{
public:
    typedef std::pair<ReactionRule, ReactionInfo> reaction_type;

    SpatiocyteEvent(Real const &time) : Event(time) {}
    virtual ~SpatiocyteEvent() {}

    const std::vector<reaction_type> &reactions() const { return reactions_; }
    void clear_reactions() { reactions_.clear(); }

    virtual void fire()
    {
        reactions_.clear();
        fire_();
    }

protected:
    friend struct ::ecell4::ExactCheckpointAccess;
    virtual void fire_() = 0;

    void push_reaction(const reaction_type &reaction)
    {
        reactions_.push_back(reaction);
    }

    std::vector<reaction_type> reactions_;
};

template <int Dimension>
const Real calc_dt(const Real R, const Real D);

template <int Dimension>
struct StepEvent : SpatiocyteEvent
{
    StepEvent(std::shared_ptr<Model> model,
              std::shared_ptr<SpatiocyteWorld> world, const Species &species,
              const Real &t, const Real alpha = 1.0)
        : SpatiocyteEvent(t), model_(model), world_(world), alpha_(alpha)
    {
        if (const auto space_and_molecule_pool =
                world_->find_space_and_molecule_pool(species))
        {
            space_ = space_and_molecule_pool->first;
            mpool_ = space_and_molecule_pool->second;
        }
        else
        {
            throw "MoleculePool is not found";
        }

        const MoleculeInfo minfo(world_->get_molecule_info(species));
        const Real D(minfo.D);
        const Real R(world_->voxel_radius());

        if (D <= 0)
            dt_ = std::numeric_limits<Real>::infinity();
        else
            dt_ = calc_dt<Dimension>(R, D) * alpha_;

        time_ = t + dt_;
    }

    Species const &species() const { return mpool_->species(); }

    Real const &alpha() const { return alpha_; }

    void fire_()
    {
        walk(alpha_);
        time_ += dt_;
    }

    void walk(const Real &alpha)
    {
#ifdef ECELL4_LSYM_RUNTIME
        lsym::RuntimeProfile::Scope walk_scope(world_->runtime_profile, lsym::RuntimeProfile::Walk);
        lsym::RuntimeProfile::Scope dimension_scope(world_->runtime_profile,
            Dimension==2?lsym::RuntimeProfile::Walk2:lsym::RuntimeProfile::Walk3);
#endif
        if (alpha <= 0 || alpha > 1)
        {
            return; // INVALID ALPHA VALUE
        }

        MoleculePool::container_type voxels;
        {
#ifdef ECELL4_LSYM_RUNTIME
            lsym::RuntimeProfile::Scope copy_scope(world_->runtime_profile, lsym::RuntimeProfile::Copy);
#endif
            voxels.assign(mpool_->begin(), mpool_->end());
        }

        std::vector<SurfaceMask> prepared;
        std::vector<VolumeRow> volume_prepared;
        SurfaceDimensions dimensions;
        const auto shared_space = space_.lock();
        // Restrict the first backend to the built-in HCP vector space. Custom
        // spaces and small pools keep the canonical implementation.
        const auto lattice = std::dynamic_pointer_cast<LatticeSpaceVectorImpl>(shared_space);
        if (Dimension == 2 && voxels.size() >= 64 && lattice &&
            typeid(*lattice) == typeid(LatticeSpaceVectorImpl)) {
#ifdef ECELL4_LSYM_RUNTIME
            lsym::RuntimeProfile::Scope prepare_scope(world_->runtime_profile, lsym::RuntimeProfile::Prepare);
#endif
            for (const auto& species : lattice->list_species()) {
                const auto pool = lattice->find_voxel_pool(species);
                dimensions.emplace(pool.get(), world_->get_dimension(pool->species()) <= Shape::TWO);
            }
            dimensions.emplace(lattice->vacant().get(),
                world_->get_dimension(lattice->vacant()->species()) <= Shape::TWO);
            const auto location = mpool_->location();
            // A successful hop swaps this species with its location. Their
            // eligibility must be equal, so hops cannot change the stencil.
            if (location && dimensions.count(location.get()) && dimensions.count(mpool_.get()) &&
                dimensions.at(location.get()) == dimensions.at(mpool_.get())) {
                // CPU variants share the query; CUDA uses its independently
                // validated integer implementation of the same HCP stencil.
                prepared.resize(voxels.size());
#ifdef ECELL4_CUDA
                if (voxels.size()<512 || !world_->cuda_runtime.prepare(lattice, voxels, dimensions, prepared))
#endif
                {
#ifdef ECELL4_THREADS
                    if (world_->num_threads() > 1) {
                        lsym::prepare_surface_neighbors(world_->thread_runtime.pool(),
                            *lattice, voxels, dimensions, prepared);
                    } else
#endif
                    {
                        for (std::size_t i = 0; i < voxels.size(); ++i)
                            prepared[i] = collect_surface_mask(*lattice, voxels[i].coordinate, dimensions);
                    }
                }
            }
        }
        const auto topology_revision=lattice?lattice->neighbor_revision():0;
#ifdef ECELL4_THREADS
        const bool force_bulk=world_->bulk_mode==BulkMode::Force;
        if(Dimension==3 && world_->bulk_mode!=BulkMode::Off &&
                (force_bulk || (world_->num_threads()>1 && voxels.size()>=4096)) &&
                !voxels.empty() && lattice &&
                typeid(*lattice)==typeid(LatticeSpaceVectorImpl)) {
#ifdef ECELL4_LSYM_RUNTIME
            lsym::RuntimeProfile::Scope prepare_scope(world_->runtime_profile,lsym::RuntimeProfile::VolumePrepare);
#endif
#ifdef ECELL4_CUDA
            if((!force_bulk && voxels.size()<8192) || !world_->cuda_runtime.prepare_volume(lattice,voxels,volume_prepared))
#endif
            {
                if(world_->num_threads()>1)
                    lsym::prepare_volume_neighbors(world_->thread_runtime.pool(),*lattice,voxels,volume_prepared);
                else {
                    volume_prepared.resize(voxels.size());
                    for(std::size_t i=0;i<voxels.size();++i)
                        volume_prepared[i]=collect_volume_neighbors(*lattice,voxels[i].coordinate);
                }
            }
        }
#endif
        prepare_reactions_(alpha,shared_space);
        const bool capture = Dimension == 2 && world_->extended_surface_capture() &&
            world_->uses_surface_contacts(mpool_->species(), *model_);
        const auto* contacts = capture ? &world_->surface_contacts() : nullptr;
        auto support_revision = contacts ? lattice->support_revision() : 0;
        auto contact_revision = topology_revision;
        bool prepared_valid = !prepared.empty();
        std::size_t prepared_index = 0;
        // A snapshot entry identifies a particle, not just an occupied site.
        // Reactions can replace a future entry with a newborn of the same
        // species, or allow another particle to hop into its vacated site.
        std::unordered_set<ParticleID> consumed;
        std::size_t idx(0);
        for (const auto &info : voxels)
        {
            const auto row = prepared_index++;
            if (!consumed.empty() && consumed.count(info.pid)) continue;
            const Voxel voxel(space_, info.coordinate);

            if (voxel.get_voxel_pool() != mpool_)
            {
                // should skip if a voxel is not the target species.
                // when reaction has occured before, a voxel can be changed.
                continue;
            }

            const auto encounter = [&](const Voxel& target) {
                const auto previous_reactions = reactions_.size();
                LatticeSpaceVectorImpl::WriteProbe writes;
                const bool probe=prepared_valid;
                if(probe) lattice->begin_write_probe(writes);
                try { attempt_reaction_(info, target, alpha); }
                catch(...) { if(probe) lattice->end_write_probe(); throw; }
                if(probe) {
                    lattice->end_write_probe();
                    if(writes.overflow) prepared_valid=false;
                    for(std::size_t i=0;prepared_valid && i<writes.count;++i) {
                        const auto before=dimensions.find(writes.before[i].second);
                        const auto after=dimensions.find(lattice->read_only_voxel_pool(writes.before[i].first));
                        if(before==dimensions.end() || after==dimensions.end() || before->second!=after->second)
                            prepared_valid=false;
                    }
                    if(lattice->neighbor_revision()!=topology_revision) prepared_valid=false;
                }
                if (reactions_.size() != previous_reactions)
                    for (const auto& reactant : reactions_.back().second.reactants())
                        if (reactant.pid != ParticleID()) consumed.insert(reactant.pid);
                return reactions_.size() != previous_reactions;
            };

            if (contacts) {
                if (support_revision != lattice->support_revision() ||
                        contact_revision != lattice->neighbor_revision()) {
                    contacts = &world_->surface_contacts();
                    support_revision = lattice->support_revision();
                    contact_revision = lattice->neighbor_revision();
                }
                // One proposal per walker and substep, independent of the
                // diffusion direction. Never select only occupied sites:
                // that would make the per-pair hazard depend on neighbours.
                const auto first = (*contacts)[info.coordinate];
                const auto stop = (*contacts)[info.coordinate + 1];
                if (first < stop) {
                    const auto pick = world_->rng()->uniform_int(first, stop - 1);
                    const Voxel target(shared_space, (*contacts)[pick]);
                    const auto other = target.get_voxel_pool();
                    if (!other->is_structure() && other->location() == mpool_->location() &&
                            encounter(target)) {
                        ++idx;
                        continue;
                    }
                }
            }

            const Voxel neighbor =
                (!volume_prepared.empty() && volume_prepared[row][0]>=0 &&
                    lattice->neighbor_revision()==topology_revision)
                ? world_->select_volume_neighbor(shared_space,info.coordinate,volume_prepared[row]) :
                (prepared_valid && prepared[row] != invalid_surface_mask)
                ? world_->select_surface_neighbor(shared_space, info.coordinate, prepared[row]) :
                world_->get_neighbor_randomly<Dimension>(voxel);

            // An isolated site is immobile. It must not react with itself.
            if (neighbor.coordinate == voxel.coordinate &&
                !neighbor.space.owner_before(voxel.space) &&
                !voxel.space.owner_before(neighbor.space)) { ++idx; continue; }

            if (world_->can_move(voxel, neighbor))
            {
                if (world_->rng()->uniform(0, 1) <= alpha)
                    world_->move(voxel, neighbor, /*candidate=*/idx);
            }
            else if (!contacts || neighbor.get_voxel_pool()->is_structure() ||
                     neighbor.get_voxel_pool()->location() != mpool_->location())
            {
                // Never give a molecular surface pair a second trial when
                // the one-hop diffusion proposal happens to hit it.
                encounter(neighbor);
            }

            ++idx;
        }
    }

protected:
    friend struct ::ecell4::ExactCheckpointAccess;
    struct ReactionRow {
        std::shared_ptr<VoxelPool> pool;
        std::vector<ReactionRule> rules;
        double factor=0.;
    };
    void prepare_reactions_(double alpha,const std::shared_ptr<VoxelSpaceBase>& space) {
        // Only the concrete, read-only NetworkModel contract is cached. Rule-
        // based/custom models retain the live query at every encounter.
        const auto network=dynamic_cast<const NetworkModel*>(model_.get());
        if(!network || typeid(*network)!=typeid(NetworkModel)) { reaction_rows_.clear(); return; }
#ifdef ECELL4_LSYM_RUNTIME
        lsym::RuntimeProfile::Scope scope(world_->runtime_profile,lsym::RuntimeProfile::ReactionPrepare);
#endif
        const auto species=space->list_species();
        const auto revision=network->revision();
        const bool changed=reaction_rows_.empty() || reaction_revision_!=revision || reaction_species_count_!=species.size();
        if(changed) {
            reaction_rows_.clear(); reaction_entries_.clear(); reaction_offsets_.clear();
            reaction_rates_.clear(); reaction_factors_.clear(); reaction_offsets_.push_back(0);
            std::vector<std::shared_ptr<VoxelPool>> pools;
            for(const auto& sp:species) pools.push_back(space->find_voxel_pool(sp));
            pools.push_back(space->vacant());
            for(const auto& pool:pools) {
                if(reaction_rows_.count(pool.get())) continue;
                ReactionRow row; row.pool=pool;
                row.rules=model_->query_reaction_rules(mpool_->species(),pool->species());
                if(!row.rules.empty()) {
                    // Preserve lazy errors for unsupported pairs: a rule for
                    // an unreachable structure must not fail just by caching.
                    const auto a=world_->get_dimension(mpool_->species());
                    const auto b=world_->get_dimension(pool->species());
                    if((a!=Shape::TWO && a!=Shape::THREE) ||
                       (b!=Shape::TWO && b!=Shape::THREE)) continue;
                    row.factor=calculate_dimensional_factor(mpool_,world_->get_molecule_info(mpool_->species()).D,
                        pool,world_->get_molecule_info(pool->species()).D,world_);
                }
                reaction_rows_.emplace(pool.get(),reaction_entries_.size());
                for(const auto& rule:row.rules) reaction_rates_.push_back(rule.k());
                reaction_offsets_.push_back(reaction_rates_.size());
                reaction_factors_.push_back(row.factor);
                reaction_entries_.push_back(std::move(row));
            }
            reaction_revision_=revision; reaction_species_count_=species.size();
        }
        if(!changed && reaction_alpha_==alpha) return;
        reaction_thresholds_.resize(reaction_rates_.size());
#ifdef ECELL4_CUDA
        if(world_->bulk_mode==BulkMode::Off ||
                (world_->bulk_mode!=BulkMode::Force && reaction_rates_.size()<1024) ||
                !world_->cuda_runtime.reaction_thresholds(reaction_offsets_,reaction_rates_,reaction_factors_,alpha,reaction_thresholds_))
#endif
        {
#ifdef ECELL4_THREADS
            if(world_->bulk_mode!=BulkMode::Off && world_->num_threads()>1 && !reaction_rates_.empty() &&
                    (world_->bulk_mode==BulkMode::Force || reaction_rates_.size()>=256))
                lsym::prepare_reaction_thresholds(world_->thread_runtime.pool(),reaction_offsets_,reaction_rates_,reaction_factors_,alpha,reaction_thresholds_);
            else
#endif
            for(std::size_t i=0;i<reaction_factors_.size();++i)
                reaction_threshold_row(reaction_offsets_,reaction_rates_,reaction_factors_,alpha,i,reaction_thresholds_);
        }
        reaction_alpha_=alpha;
    }
    bool attempt_reaction_(const SpatiocyteWorld::coordinate_id_pair_type &info,
                           const Voxel &dst, const Real &alpha)
    {
#ifdef ECELL4_LSYM_RUNTIME
        lsym::RuntimeProfile::Scope reaction_scope(world_->runtime_profile, lsym::RuntimeProfile::Reaction);
#endif
        const Voxel voxel(space_, info.coordinate);
        std::shared_ptr<const VoxelPool> from_mt(voxel.get_voxel_pool());
        std::shared_ptr<const VoxelPool> to_mt(dst.get_voxel_pool());

        const Species &speciesA(from_mt->species());
        const Species &speciesB(to_mt->species());

        const auto cached=reaction_rows_.find(to_mt.get());
        const bool use_cached=cached!=reaction_rows_.end();
        const std::vector<ReactionRule> live_rules=use_cached?std::vector<ReactionRule>():model_->query_reaction_rules(speciesA,speciesB);
        const auto& rules=use_cached?reaction_entries_[cached->second].rules:live_rules;

        if (rules.empty())
        {
            return false;
        }

        const Real factor=use_cached?reaction_entries_[cached->second].factor:
            calculate_dimensional_factor(from_mt,world_->get_molecule_info(speciesA).D,
                                        to_mt,world_->get_molecule_info(speciesB).D,world_);
        const Real rnd(world_->rng()->uniform(0, 1));
        Real accp(0.0);

        std::size_t channel=0;
        for (const auto &rule : rules)
        {
            const Real k(rule.k());
            if(use_cached) accp=reaction_thresholds_[reaction_offsets_[cached->second]+channel];
            else { const Real P(k*factor*alpha); accp+=P; }
            ++channel;
            if (accp > 1 && k != std::numeric_limits<Real>::infinity())
            {
                std::cerr << "The total acceptance probability [" << accp
                          << "] exceeds 1 for '" << speciesA.serial()
                          << "' and '" << speciesB.serial() << "'."
                          << std::endl;
            }
            if (accp >= rnd)
            {
                ReactionInfo rinfo(apply_second_order_reaction(
                    world_, rule,
                    ReactionInfo::Item(info.pid, from_mt->species(), voxel),
                    ReactionInfo::Item(to_mt->get_particle_id(dst.coordinate),
                                       to_mt->species(), dst)));
                if (rinfo.has_occurred())
                {
                    reaction_type reaction(std::make_pair(rule, rinfo));
                    push_reaction(reaction);
                }
                return true;
            }
        }
        return false;
    }

protected:
    friend struct ::ecell4::ExactCheckpointAccess;
    std::shared_ptr<Model> model_;
    std::shared_ptr<SpatiocyteWorld> world_;
    std::weak_ptr<VoxelSpaceBase> space_;
    std::shared_ptr<MoleculePool> mpool_;

    const Real alpha_;
    std::unordered_map<const VoxelPool*,std::size_t> reaction_rows_;
    std::vector<ReactionRow> reaction_entries_;
    std::vector<std::int64_t> reaction_offsets_;
    std::vector<double> reaction_rates_,reaction_factors_,reaction_thresholds_;
    std::uint64_t reaction_revision_=0;
    std::size_t reaction_species_count_=0;
    double reaction_alpha_=-1.;
};

struct ZerothOrderReactionEvent : SpatiocyteEvent
{
    ZerothOrderReactionEvent(std::shared_ptr<SpatiocyteWorld> world,
                             const ReactionRule &rule, const Real &t);

    virtual ~ZerothOrderReactionEvent() {}
    virtual void fire_();

    Real draw_dt();
    virtual void interrupt(Real const &t) { time_ = t + draw_dt(); }

protected:
    friend struct ::ecell4::ExactCheckpointAccess;
    std::shared_ptr<SpatiocyteWorld> world_;
    ReactionRule rule_;
};

struct FirstOrderReactionEvent : SpatiocyteEvent
{
    FirstOrderReactionEvent(std::shared_ptr<SpatiocyteWorld> world,
                            const ReactionRule &rule, const Real &t);

    virtual ~FirstOrderReactionEvent() {}
    virtual void fire_();

    Real draw_dt();
    virtual void interrupt(Real const &t) { time_ = t + draw_dt(); }

protected:
    friend struct ::ecell4::ExactCheckpointAccess;
    ReactionInfo::Item choice()
    {
        const Species &species(rule_.reactants().at(0));
        if (const auto space_and_molecule_pool =
                world_->find_space_and_molecule_pool(species))
        {
            const auto space = space_and_molecule_pool->first;
            const auto molecule_pool = space_and_molecule_pool->second;

            const auto i =
                rng_.lock()->uniform_int(0, molecule_pool->size() - 1);
            const auto &info = molecule_pool->at(i);

            return ReactionInfo::Item(info.pid, species,
                                      Voxel(space, info.coordinate));
        }
        throw "MoleculePool is not found";
    }

    std::shared_ptr<SpatiocyteWorld> world_;
    std::weak_ptr<RandomNumberGenerator> rng_;
    ReactionRule rule_;
};

} // namespace spatiocyte

} // namespace ecell4

#endif /* ECELL4_SPATIOCYTE_EVENT_HPP */
